"""Masked three-dimensional U-Net and tiled inference over hidden bone regions."""
from itertools import product
from math import ceil

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy import ndimage

from bonehealthypet.anatomy import BONE, BONE_LOOKUP, CONNECTIVITY, HOLE, VALID, input_flags


CONFIG = {"patch_size": 48, "tile_context": 8, "channels": [24, 48, 96]}
PET_SCALE = 10.0


def window(start, size):
    return tuple(slice(s, s + size) for s in start)


def extract(array, start, size, dtype, fill=0):
    values = np.array(array[window(start, size)], dtype=dtype, copy=True)
    if values.shape != (size, size, size):
        values = np.pad(values, [(0, size - n) for n in values.shape], constant_values=fill)
    return values


def network_input(pet, ct, flags, hole):
    valid = flags & VALID != 0
    visible = valid & ~hole
    return np.stack((np.where(visible, pet / PET_SCALE, 0),
                     np.clip(ct, -1000, 1000) / 1000, hole, valid)).astype(np.float32, copy=False)


class PartialConv(nn.Module):
    def __init__(self, channels_in, channels_out):
        super().__init__()
        self.conv = nn.Conv3d(channels_in, channels_out, kernel_size=3, padding=1, bias=False)
        self.bias = nn.Parameter(torch.zeros(channels_out))

    def forward(self, values, observed, valid):
        # The same scalar observation mask applies to all PET feature channels.
        fraction = F.avg_pool3d(observed.float(), kernel_size=3, stride=1, padding=1)
        support = (fraction > 0) & valid
        features = self.conv(values * observed)
        normalization = fraction.clamp_min(1 / 27).reciprocal().to(features.dtype)
        features = features * normalization + self.bias.view(1, -1, 1, 1, 1).to(features.dtype)
        return features * support, support


class ResidualBlock(nn.Module):
    def __init__(self, channels_in, channels_out):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv3d(channels_in, channels_out, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels_out),
            nn.SiLU(),
            nn.Conv3d(channels_out, channels_out, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels_out),
        )
        self.skip = (nn.Identity() if channels_in == channels_out
                     else nn.Conv3d(channels_in, channels_out, 1, bias=False))

    def forward(self, values):
        return F.silu(self.layers(values) + self.skip(values))


class LocalUNet(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.pet_first = PartialConv(1, 8)
        self.pet_second = PartialConv(8, 8)
        self.ct = nn.Sequential(nn.Conv3d(1, 8, 3, padding=1), nn.SiLU())
        self.stem = ResidualBlock(18, channels[0])
        self.down = nn.ModuleList(nn.Sequential(
            nn.Conv3d(left, right, 2, stride=2), ResidualBlock(right, right)
        ) for left, right in zip(channels, channels[1:]))
        self.up = nn.ModuleList(
            nn.ConvTranspose3d(right, left, 2, stride=2)
            for left, right in reversed(list(zip(channels, channels[1:])))
        )
        self.decode = nn.ModuleList(ResidualBlock(2 * width, width)
                                    for width in reversed(channels[:-1]))
        self.output = nn.Conv3d(channels[0], 1, 1)
        nn.init.constant_(self.output.bias, 0.2)

    def forward(self, inputs):
        pet, ct, hole, coverage = inputs[:, :4].split(1, dim=1)
        valid = coverage > 0
        if inputs.shape[1] == 4:
            observed = valid & (hole == 0)
        elif inputs.shape[1] == 5:
            # The reconstruction guard can also contain measured nonbone PET.
            observed = valid & (inputs[:, 4:5] > 0)
        else:
            raise ValueError("Expected four imaging channels and an optional PET observation mask.")
        pet, support = self.pet_first(pet, observed, valid)
        pet, _ = self.pet_second(F.silu(pet), support, valid)
        features = self.stem(torch.cat((F.silu(pet), self.ct(ct), hole, coverage), dim=1))
        skips = []
        for down in self.down:
            skips.append(features)
            features = down(features)
        for up, decode, skip in zip(self.up, self.decode, reversed(skips)):
            features = decode(torch.cat((up(features), skip), dim=1))
        return self.output(features)


def axis_tiles(low, high, length, size, context):
    last_start = max(0, length - size)
    if high - low + 2 * context <= size:
        return [int(np.clip((low + high - size) // 2, 0, last_start))]
    left = int(np.clip(low - context, 0, last_start))
    right = int(np.clip(high + context - size, left, last_start))
    intervals = ceil((right - left) / (size - 2 * context))
    return np.rint(np.linspace(left, right, intervals + 1)).astype(int).tolist()


def tiles_for_boxes(boxes, shape, size, context):
    if not 0 <= 2 * context < size:
        raise ValueError("Tile context must leave space for a positive inference stride.")
    result = {}
    by_size = sorted(boxes, key=lambda box: int(np.prod(box[3:] - box[:3])), reverse=True)
    for box in by_size:
        # Reuse a tile when its interior already contains this entire smaller candidate.
        if any(all(start[i] + context <= box[i] and box[i + 3] <= start[i] + size - context
                   for i in range(3)) for start in result):
            continue
        axes = [axis_tiles(a, b, length, size, context) for a, b, length in zip(box[:3], box[3:], shape)]
        result.update(dict.fromkeys(product(*axes)))
    return list(result)


def blend_weights(size):
    axis = np.linspace(-1, 1, size, dtype=np.float32)
    weights = sum(value ** 2 for value in np.ix_(axis, axis, axis))
    return np.exp(-2 * weights)


@torch.inference_mode()
def predict_masked(network, ct, pet, flags, boxes, config, device, batch_size,
                   input_builder=network_input):
    size = config["patch_size"]
    hole = flags & HOLE != 0
    coordinates = np.flatnonzero(hole)
    if not len(coordinates):
        return coordinates.astype(np.int32), np.empty(0, dtype=np.float32), 0
    total = np.zeros(pet.shape, dtype=np.float32)
    normalization = np.zeros_like(total)
    weights = blend_weights(size)
    tiles = tiles_for_boxes(boxes, pet.shape, size, config["tile_context"])
    for first in range(0, len(tiles), batch_size):
        starts = tiles[first:first + batch_size]
        batch = []
        for start in starts:
            local_flags = extract(flags, start, size, np.uint8)
            batch.append(input_builder(extract(pet, start, size, np.float32),
                                       extract(ct, start, size, np.float32, fill=-1024),
                                       local_flags, local_flags & HOLE != 0))
        inputs = torch.from_numpy(np.stack(batch)).to(device, memory_format=torch.channels_last_3d)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            predicted = network(inputs)
        predicted = (predicted[:, 0].float() * PET_SCALE).clamp(0, 30).cpu().numpy()
        for start, output in zip(starts, predicted):
            local = window(start, size)
            tile_shape = total[local].shape
            crop = tuple(slice(0, length) for length in tile_shape)
            local_weight = weights[crop] * hole[local]
            total[local] += output[crop] * local_weight
            normalization[local] += local_weight
    scaling = normalization.ravel()[coordinates]
    if np.any(scaling == 0):
        raise RuntimeError("Some masked PET voxels were not covered by local inference tiles.")
    return coordinates.astype(np.int32), total.ravel()[coordinates] / scaling, len(tiles)


def boxes_for(hole):
    regions = ndimage.find_objects(ndimage.label(hole, structure=CONNECTIVITY)[0])
    return np.asarray([[s.start for s in item] + [s.stop for s in item] for item in regions],
                      dtype=np.int32).reshape(-1, 6)


def lookup(indices, wanted):
    positions=np.searchsorted(indices, wanted)
    if np.any(positions==len(indices)) or not np.array_equal(indices[positions], wanted):
        raise ValueError("The sparse whole output did not reconstruct every required high trigger or high core voxel.")
    return positions


def load_unet(path, device):
    checkpoint=torch.load(path,weights_only=True,map_location="cpu")
    net=LocalUNet(CONFIG["channels"])
    net.load_state_dict(checkpoint["model"])
    return net.eval().to(device=device,memory_format=torch.channels_last_3d)


def estimate(net,device,pet,ct,valid,bone,known,wanted):
    hole=valid&~known
    flags=valid.astype(np.uint8)*VALID | hole.astype(np.uint8)*HOLE | bone.astype(np.uint8)*BONE
    if known.ravel()[wanted].any() or not bone.ravel()[wanted].all():
        raise ValueError("Requested PET target lies outside blind in-bone support")
    # Explicitly scrub all hidden source values before constructing model inputs.
    safe=np.where(known,pet,0.)
    ix,values,_=predict_masked(net,ct,safe,flags,boxes_for(hole),CONFIG,device,8)
    return values[lookup(ix,wanted)].astype(np.float16)


def restore_nonbone(inputs, measured, allowed):
    inputs[0, allowed] = measured[allowed] / PET_SCALE
    observed = (inputs[3] != 0) & ((inputs[2] == 0) | allowed)
    return np.concatenate((inputs, observed[None]), axis=0, dtype=np.float32)


def open_input(pet, ct, flags, hole):
    allowed = hole & ((flags & VALID) != 0) & ((flags & BONE) == 0)
    return restore_nonbone(network_input(pet, ct, flags, hole), pet, allowed)


class PETPredictor:
    def __init__(self, net, device):
        self.net = net
        self.device = torch.device(device)
        torch.backends.cudnn.allow_tf32 = True

    def infer(self, images, known, ix, cid=None):
        ct, pet, valid, labels = images
        result = estimate(self.net,self.device,pet,ct,valid,BONE_LOOKUP[labels] & valid,known,ix)
        if len(result) != len(ix) or not np.isfinite(result).all():
            raise ValueError("Invalid reconstructed uptake")
        return result

    def whole(self, cid, images=None, threshold=2.0):
        ct, pet, valid, labels = images
        valid = np.asarray(valid, dtype=bool)
        flags, _ = input_flags(pet, valid, BONE_LOOKUP[labels] & valid, threshold)
        hole = (flags & HOLE) != 0
        ix = np.flatnonzero(hole & ((flags & BONE) != 0)).astype(np.int32)
        out = dict(shape=np.array(pet.shape), indices=ix,
                   normal=self.infer((ct, pet, valid, labels), valid & ~hole, ix, cid))
        return out


class OpenPETPredictor(PETPredictor):
    def infer(self, images, known, ix, cid=None):
        ct, pet, valid, labels = images
        bone = BONE_LOOKUP[labels] & valid
        hole = valid & ~known
        if not (hole & bone).ravel()[ix].all():
            raise ValueError("Requested voxel outside masked bone")
        flags = valid.astype(np.uint8)*VALID | hole.astype(np.uint8)*HOLE | bone.astype(np.uint8)*BONE
        safe = np.where(known | (valid & ~bone), pet, 0)
        coords, values, _ = predict_masked(self.net, ct, safe, flags, boxes_for(hole), CONFIG,
                                           self.device, 8, input_builder=open_input)
        values = values[lookup(coords, ix)].astype(np.float16)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite reconstructed SUV")
        return values


class ThresholdPredictor:
    def __init__(self, net, device):
        self.net = net
        self.device = torch.device(device)
        torch.backends.cudnn.allow_tf32 = True

    @torch.inference_mode()
    def infer(self,images,known,ix,scale=1.):
        ct,pet,valid,atlas=images;known=np.asarray(known,bool)&valid;bone=BONE_LOOKUP[atlas]&valid
        if scale not in (1.,.8) or not np.all((bone&~known).ravel()[ix]):raise ValueError('Unregistered gain or nonhidden target')
        if len(ix)==0:return np.empty(0,np.float16)
        h=valid&~known
        # Scrub before scaling, including the PET surrounding the target and outside the FOV.
        safe=np.zeros(pet.shape,np.float32);np.multiply(pet,np.float32(scale),out=safe,where=known,dtype=np.float32)
        flags=valid.astype(np.uint8)*VALID|h.astype(np.uint8)*HOLE|bone.astype(np.uint8)*BONE
        pos,suv,_=predict_masked(self.net,ct,safe,flags,boxes_for(h),CONFIG,self.device,8)
        return (suv[lookup(pos,ix)]/np.float32(scale)).astype(np.float16)

    def whole(self,cid,images=None,threshold=2.):
        ct,pet,valid,atlas=images
        if threshold not in (2.,2.5):raise ValueError('Unsupported native trigger threshold')
        flags,_=input_flags(pet,valid,BONE_LOOKUP[atlas]&valid,threshold)
        h=(flags&HOLE)!=0;ix=np.flatnonzero(h&((flags&BONE)!=0)).astype(np.int32)
        return dict(shape=np.asarray(pet.shape),indices=ix,normal=self.infer(images,valid&~h,ix,2.0/threshold))
