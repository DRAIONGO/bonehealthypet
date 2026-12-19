"""Resampling of co-registered CT and PET to the 3 mm grid and anatomical labelling."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os
import tempfile

import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to
from nibabel.processing import resample_to_output


def read_json(path):
    return json.loads(Path(path).read_bytes())


def write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        pending = Path(stream.name)
        json.dump(content, stream, indent=2, allow_nan=False)
        stream.write("\n")
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def make_segmenter(run, shard, atlas):
    settings = run / "atlas_settings" / str(shard)
    config = read_json(atlas / "config.json")
    config.update(send_usage_stats=False, statistics_disclaimer_shown=True)
    write_json(settings / "config.json", config)
    os.environ.update(TOTALSEG_HOME_DIR=str(settings), TOTALSEG_WEIGHTS_PATH=str(atlas / "weights"),
                      nnUNet_compile="false", nnUNet_def_n_proc="1")
    import nibabel as nib
    import torch
    from totalsegmentator.python_api import totalsegmentator

    torch.set_num_threads(2)

    def segment(ct, case):
        affine = np.asarray(case["image_affine_xyz_to_ras_mm"])
        image = nib.Nifti1Image(np.asarray(ct.T), affine)
        labels = totalsegmentator(image, None, ml=True, task="total", fast=True,
                                  quiet=True, device="gpu", nr_thr_resamp=1, nr_thr_saving=1)
        if labels.shape != image.shape or not np.allclose(labels.affine, affine, atol=0.01, rtol=0):
            raise ValueError(f"CT atlas returned a different grid for {case['case_id']}")
        return np.ascontiguousarray(np.asarray(labels.dataobj).T, dtype=np.uint8)

    return segment


def read_image(folder, name):
    path, = folder.glob(name + '.nii*')
    img = nib.load(path)
    if (len(img.shape) != 3 or min(img.shape) < 2 or
            img.header.get_xyzt_units()[0] not in ('mm', 'unknown') or
            not np.isfinite(img.affine).all() or abs(np.linalg.det(img.affine[:3, :3])) < 1e-8):
        raise ValueError(f'Expected a three-dimensional {name} with a nonsingular affine in mm')
    data = img.get_fdata(dtype=np.float32, caching='unchanged')
    if not np.isfinite(data).all():
        raise ValueError(f'Nonfinite input in {name}')
    return nib.Nifti1Image(data, img.affine)


def align(ct, pet):
    grid = ct if np.allclose(ct.affine[:3,:3], 3*np.eye(3), atol=1e-5, rtol=0) else resample_to_output(
        ct, voxel_sizes=(3., 3., 3.), order=1, cval=-1024)
    target = grid.shape, grid.affine
    def on_grid(source):
        return source.shape == grid.shape and np.allclose(source.affine, grid.affine, atol=1e-5, rtol=0)

    coverage = np.ones(grid.shape, dtype=bool)
    for source in (ct, pet):
        if on_grid(source):
            continue
        native = nib.Nifti1Image(np.ones(source.shape, dtype=np.uint8), source.affine)
        coverage &= np.asanyarray(resample_from_to(native, target, order=0).dataobj).astype(bool)
    if not coverage.any():
        raise ValueError('CT and PET have no overlapping field of view in physical coordinates')
    aligned_pet = pet if on_grid(pet) else resample_from_to(pet, target, order=1)
    suv = np.asarray(aligned_pet.dataobj, dtype=np.float32)
    if suv[coverage].max() <= 0:
        raise ValueError('No positive SUVbw in the common field of view')
    hu = np.rint(np.asanyarray(grid.dataobj)).clip(-32768, 32767).astype(np.int16)
    return grid.affine, hu, suv, coverage.astype(np.uint8)


def prepare(inputs, weights, output):
    for path, expected in json.loads((weights/'sha256.json').read_bytes()).items():
        with (weights/path).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != expected:
                raise ValueError(f'Changed anatomical checkpoint component: {path}')
    affine, ct, pet, valid = align(read_image(inputs, 'ct'), read_image(inputs, 'pet'))
    with TemporaryDirectory() as temp:
        segment = make_segmenter(Path(temp), 0, weights)
        atlas = segment(ct.T, {'image_affine_xyz_to_ras_mm':affine, 'case_id':'single_case'}).T
    for name, values in [('ct', ct), ('pet', pet), ('valid', valid), ('atlas', atlas)]:
        img = nib.Nifti1Image(values, affine)
        img.header.set_xyzt_units('mm')
        nib.save(img, output/(name+'.nii.gz'))
