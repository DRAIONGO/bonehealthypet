"""Single-examination stages, each run in its own process by infer.py.

    python -m bonehealthypet.run preprocess CASE ANATOMY_WEIGHTS ALIGNED
    python -m bonehealthypet.run predict CASE STAGE1_WEIGHTS PREDICTION
"""
import sys
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits

from bonehealthypet.model import HealthyBoneModel, read_case, write_volume
from bonehealthypet.preprocess import prepare


@torch.inference_mode()
def predict(case, weights, destination):
    reference, measured, image = read_case(case)
    stage1 = HealthyBoneModel(weights, torch.device('cuda'))
    field, _ = stage1.predict(image)
    expected = measured.copy()
    targets = field['reconstructed']
    expected.ravel()[field['indices'][targets]] = field['normal'][targets]
    write_volume(destination, 'expected_suv', expected, reference)
    write_volume(destination, 'residual_suv', measured-expected, reference)


if __name__ == '__main__':
    stage, case, weights, destination = sys.argv[1], *map(Path, sys.argv[2:5])
    if stage == 'preprocess':
        prepare(case, weights, destination)
    elif stage == 'predict':
        torch.set_num_threads(1)
        with threadpool_limits(1):
            predict(case, weights, destination)
    else:
        raise SystemExit(f'Unknown stage: {stage}')
