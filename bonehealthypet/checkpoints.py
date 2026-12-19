"""Checkpoint locations and SHA-256 verification."""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import hashlib
import io
import json
import pickle

from bonehealthypet.regional import RegionalPredictor
from bonehealthypet.unet import PETPredictor, ThresholdPredictor, load_unet


def digest(p):return sha256(p.read_bytes()).hexdigest()


def registered(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Source digest mismatch in {path}")
    return io.BytesIO(data)


INITIALIZATION = Path(__file__).resolve().parents[1]/'weights'/'initialization'


@lru_cache(maxsize=None)
def fixed_path(name):
    spec = json.loads((INITIALIZATION/'manifest.json').read_bytes())[name]
    path = INITIALIZATION/spec['file']
    if digest(path) != spec['sha256']:
        raise ValueError(f'Fixed model checksum mismatch: {name}')
    return path


def fixed_tree(name):
    with fixed_path(name).open('rb') as stream:
        return pickle.load(stream)


def blind_predictor(device):
    return PETPredictor(load_unet(fixed_path('autopet_only'), device), device)


def regional_predictor(device, baseline=None):
    if baseline is None:
        baseline = load_unet(fixed_path('autopet_only'), device)
    scaled = ThresholdPredictor(load_unet(fixed_path('autopet_copenhagen_native_threshold25'), device), device)
    return RegionalPredictor(device, baseline, scaled, fixed_tree('autopet_mask_geometry'),
                             [fixed_tree(name) for name in ('nonbone_suv_q70','nonbone_suv_q85')])
