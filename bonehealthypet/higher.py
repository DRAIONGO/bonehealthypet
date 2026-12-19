"""Pre-calibration higher estimate: network 1 combined with the regional predictor and the context tree."""
from types import SimpleNamespace

import numpy as np
from scipy import ndimage

from bonehealthypet.anatomy import BONE_LOOKUP, CONNECTIVITY, DILATION, HOLE, input_flags
from bonehealthypet.regional import compose, interface_zone
from bonehealthypet.unet import estimate


DIRECTIONS = np.asarray([v for v in np.ndindex(3,3,3) if v!=(1,1,1)])-1
FACES = DIRECTIONS[np.abs(DIRECTIONS).sum(1)==1]


def guard_mask(pet,valid,bone,threshold):
    return (input_flags(pet,valid,bone,threshold)[0]&HOLE)!=0


def feature_pair(image,guard,indices,threshold):
    ct,pet,valid,atlas = image
    shape = np.asarray(pet.shape)
    xyz = np.column_stack(np.unravel_index(indices,shape))
    bone = BONE_LOOKUP[atlas.ravel()[indices]]
    if not np.all(guard.ravel()[indices] & valid.ravel()[indices] & bone):
        raise ValueError('Every target bone voxel must be hidden')
    common = [atlas.ravel()[indices],ct.ravel()[indices],*(xyz/shape).T,np.full(len(indices),threshold)]
    both = [list(common),list(common)]
    for step,offsets in ((1,DIRECTIONS),(2,DIRECTIONS),(4,FACES)):
        pos = xyz[:,None,:]+step*offsets[None,:,:]
        inside = np.all((pos>=0)&(pos<shape),axis=2)
        flat = np.ravel_multi_index(np.clip(pos,0,shape-1).transpose(2,0,1),shape)
        skeleton = BONE_LOOKUP[atlas.ravel()[flat]]
        valid_at = inside & valid.ravel()[flat]
        hole_at = guard.ravel()[flat]
        raw = pet.ravel()[flat].astype(np.float32)
        # Both arms receive identical CT, anatomical classes and trigger geometry.
        for out,allow_soft in zip(both,(False,True)):
            out.extend((np.mean(valid_at & skeleton,axis=1),np.mean(valid_at & hole_at,axis=1)))
            known = valid_at & (~hole_at | (allow_soft & ~skeleton))
            for tissue in (skeleton,~skeleton):
                use = known&tissue
                values = np.where(use,raw,0)
                count = use.sum(1)
                mean = values.sum(1)/count.clip(1)
                out.extend((count,mean,np.sqrt(np.maximum(0,(values*values).sum(1)/count.clip(1)-mean**2)),
                            values.max(1)))
            # Retain the direction of strong neighboring uptake along the six principal axes.
            axes = np.abs(offsets).sum(1)==1
            out.extend(np.where(known[:,axes],raw[:,axes],-1).T)
    return [np.column_stack(cols).astype(np.float32) for cols in both]


def soft_ct(ct,valid,atlas,ix):
    coords = np.column_stack(np.unravel_index(ix,ct.shape))
    cols = []
    dims = np.array(ct.shape)
    for step,offsets in ((1,DIRECTIONS),(2,DIRECTIONS),(4,FACES)):
        points = coords[:,None,:] + step*offsets
        inside = np.all((points>=0)&(points<dims),axis=2)
        at = tuple(np.clip(points,0,dims-1).transpose(2,0,1))
        use = inside & valid[at] & ~BONE_LOOKUP[atlas[at]]
        hu = np.clip(ct[at].astype(np.float32),-1000,1000)
        n = use.sum(1)
        data = np.where(use,hu,0.)
        mean = data.sum(1)/n.clip(1)
        sd = np.sqrt(np.maximum(0,(data**2).sum(1)/n.clip(1)-mean**2))
        cols.extend((n,mean,sd,((hu>=-190)&(hu< -30)&use).sum(1)/n.clip(1),
                     ((hu< -190)&use).sum(1)/n.clip(1),((hu>=100)&use).sum(1)/n.clip(1)))
        axes = np.abs(offsets).sum(axis=1)==1
        cols.extend(np.where(use[:,axes],hu[:,axes],-1200).T)
    return np.column_stack(cols).astype(np.float32)


MIN_VOXELS = 10


class RawGenerator:
    def __init__(self, mix, local, tree):
        self.net = SimpleNamespace(mix=mix, local=local, tree=tree)

    def __call__(self, case, image):
        ct, pet, valid, atlas = image
        bone = BONE_LOOKUP[atlas] & valid
        zone = interface_zone(atlas, valid)
        guard = guard_mask(pet, valid, bone, 2.)
        ix = np.flatnonzero(bone & guard).astype(np.int32)
        local_net = self.net.local
        plain = estimate(local_net.baseline, local_net.device, pet, ct, valid, bone, valid & ~guard, ix) if len(ix) else np.empty(0, np.float16)
        reg, (_, near) = local_net(case, image)
        sites, local = compose(zone, (ix, plain), (reg, near))
        outside = np.flatnonzero(~zone.ravel()[sites])
        for start in range(0, len(outside), 6144):
            take = outside[start:start+6144]
            _, x = feature_pair(image, guard, sites[take], 2.)
            hu = soft_ct(ct, valid, atlas, sites[take])
            local[take] = .25*local[take] + .75*self.net.tree.predict(np.column_stack((x, hu))).clip(0, 30)

        labels, count = ndimage.label(bone & (pet >= 2.), structure=CONNECTIVITY)
        substantial = np.bincount(labels.ravel(), minlength=count+1) >= MIN_VOXELS
        substantial[0] = False
        hole = ndimage.binary_dilation(substantial[labels], DILATION) & valid
        mixed_sites = np.flatnonzero(hole & bone)
        all_sites = np.union1d(ix, sites)
        values = pet.ravel()[all_sites].astype(np.float32)
        reconstructed = np.zeros(len(values), bool)
        if len(mixed_sites):
            at = np.searchsorted(all_sites, mixed_sites)
            np.testing.assert_array_equal(all_sites[at], mixed_sites)
            values[at] = self.net.mix.infer(image, valid & ~hole, mixed_sites, case)
            reconstructed[at] = True
        at = np.searchsorted(all_sites, sites)
        shared = reconstructed[at] & ~zone.ravel()[sites]
        local[shared] = .5*(local[shared]+values[at[shared]])
        reconstructed[at] = True
        values[at] = local
        fields = dict(indices=all_sites, normal=values, reconstructed=reconstructed, shape=np.array(pet.shape))
        return fields
