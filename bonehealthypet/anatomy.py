"""Bone labels, voxel flags and the hidden-region masks shared by all estimators."""

import numpy as np
from totalsegmentator.map_to_binary import class_map
from scipy import ndimage
from scipy import ndimage as ndi


BONE_REGIONS = {
    'cervical_spine': ('vertebrae_C',),
    'thoracic_spine': ('vertebrae_T',),
    'lumbar_spine': ('vertebrae_L',),
    'sacrum': ('sacrum', 'vertebrae_S'),
    'pelvis': ('hip_',),
    'ribs': ('rib_',),
    'sternum': ('sternum',),
    'skull': ('skull',),
    'femur': ('femur_',),
    'humerus': ('humerus_',),
    'scapula': ('scapula_',),
    'clavicle': ('clavicula_',),
}
BONE_CLASS = {
    code: region
    for code, name in class_map['total'].items()
    for region, prefixes in BONE_REGIONS.items()
    if name.startswith(prefixes)
}
BONE_LOOKUP = np.zeros(256, dtype=bool)
BONE_LOOKUP[list(BONE_CLASS)] = True


def group(name):
    if name=='skull':
        return 0
    if name in ('pelvis','sacrum'):
        return 1
    if 'spine' in name:
        return 2
    if name in ('ribs','sternum'):
        return 3
    if name in ('humerus','femur','clavicle','scapula','radius','ulna','tibia','fibula','patella'):
        return 4
    raise ValueError('Unknown bone region '+name)


REGIONS = np.full(256, -1, np.int8)
for label, region in BONE_CLASS.items():
    REGIONS[label] = group(region)
CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)
VALID = 1
HOLE = 2
BONE = 4
OFFSETS = np.arange(-2, 3)
DILATION = sum(axis**2 for axis in np.ix_(OFFSETS, OFFSETS, OFFSETS)) <= 4


def input_flags(pet, valid, bone, threshold):
    high = (pet >= threshold) & bone
    hole = ndimage.binary_dilation(high, DILATION) & valid
    return valid.astype(np.uint8) | (hole.astype(np.uint8) * HOLE) | (bone.astype(np.uint8) * BONE), high


ORGANS = ((90, (91,), 800), (21, (25, 26, 77, 78), 480))


def bounds(hidden, bone, valid):
    # A possible seed cannot have a visible valid voxel inside its 6-mm dilation.
    possible = bone & hidden & ~ndi.binary_dilation(valid & ~hidden, DILATION)
    covers = ndi.convolve(possible.astype(np.uint8), DILATION.astype(np.uint8), mode='constant', cval=0)
    necessary = possible & ndi.binary_dilation(hidden & (covers == 1), DILATION)
    return possible, necessary


def masks(image):
    _,pet,valid,atlas=image
    bone=BONE_LOOKUP[atlas]&valid
    guard=(input_flags(pet,valid,bone,2.5)[0]&HOLE)!=0
    may,must=bounds(guard,bone,valid)
    return guard,may,must


THRESHOLD=2.5


def project(prior,possible,necessary):
    if np.any(necessary & ~possible):
        raise ValueError('A required seed must be possible')
    out=prior.astype(np.float32).copy()
    out[~possible]=np.minimum(out[~possible],THRESHOLD)
    out[necessary]=np.maximum(out[necessary],THRESHOLD)
    return out
