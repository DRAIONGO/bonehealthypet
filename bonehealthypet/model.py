"""Expected and residual SUV maps for one examination on the 3 mm grid."""
import json
import pickle

import nibabel as nib
import numpy as np
from totalsegmentator.map_to_binary import class_map

from bonehealthypet.anatomy import BONE_LOOKUP
from bonehealthypet.checkpoints import blind_predictor, fixed_tree, regional_predictor, registered
from bonehealthypet.fusion import context, corrected
from bonehealthypet.higher import RawGenerator
from bonehealthypet.skull import skull_predictor
from bonehealthypet.spine import vertebral_predictor
from bonehealthypet.unet import OpenPETPredictor, load_unet


def read_case(directory):
    arrays = {}
    reference = None
    for name in ('pet','ct','atlas','valid'):
        path, = directory.glob(name+'.nii*')
        image = nib.load(path)
        if reference is None:
            reference = image
        if (len(image.shape) != 3 or image.shape != reference.shape or
                not np.allclose(image.affine, reference.affine, rtol=0, atol=1e-4) or
                not np.allclose(image.affine[:3,:3], 3*np.eye(3), rtol=0, atol=1e-4) or
                image.header.get_xyzt_units()[0] not in ('mm','unknown')):
            raise ValueError(f'{name} must use the same 3 mm RAS grid as PET')
        data = np.asanyarray(image.dataobj).T
        if not np.isfinite(data).all():
            raise ValueError(f'Nonfinite values in {name}')
        arrays[name] = data
    pet, ct, valid, atlas = (arrays[k] for k in ('pet','ct','valid','atlas'))
    if not np.all((valid==0)|(valid==1)):
        raise ValueError('The coverage mask must be binary')
    if not set(np.unique(atlas)) <= ({0} | class_map['total'].keys()):
        raise ValueError('Use TotalSegmentator total anatomical labels on the PET grid')
    ct = np.rint(ct).clip(-32768,32767).astype(np.int16)
    measured = np.ascontiguousarray(pet, dtype=np.float32)
    if not np.isfinite(measured).all():
        raise ValueError('Measured SUVbw must fit the output float32 image')
    aligned = (ct, np.clip(measured, 0, 30).astype(np.float16), valid.astype(bool), atlas.astype(np.uint8))
    if not np.any(aligned[2] & BONE_LOOKUP[aligned[3]]):
        raise ValueError('The valid field of view contains no labeled bone')
    return reference, measured, aligned


class HealthyBoneModel:
    def __init__(self, directory, device):
        weights = json.loads((directory/'sha256.json').read_bytes())

        def fitted(name):
            return registered(directory/name/'checkpoint.pt', weights[name])

        self.blind = blind_predictor(device)
        local = regional_predictor(device, self.blind.net)
        with fitted('expanded_center_unet') as stream:
            mixed = OpenPETPredictor(load_unet(stream, device), device)
        self.raw = RawGenerator(mixed, local, fixed_tree('skeleton_context_nonbone_ct'))
        def calibration(name):
            with fitted(name) as stream:
                return pickle.load(stream)
        self.skull = skull_predictor(calibration('skull_reference'), calibration('brain_reference'))
        self.spine = vertebral_predictor(calibration('vertebral_reference'))
        self.mixture = calibration('blind_reference_mixture')

    def predict(self, image):
        raw = self.raw(None, image)
        regional = self.spine(image, self.skull(image, raw))
        blind = self.blind.whole(None, image, 2.)
        field = corrected(image, regional, blind, self.mixture, context(image))
        return field, blind


def write_volume(folder, name, array, reference):
    out = nib.Nifti1Image(array.T, reference.affine)
    out.header.set_xyzt_units('mm')
    nib.save(out, folder/(name+'.nii.gz'))
