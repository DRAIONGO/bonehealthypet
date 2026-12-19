"""Write the expected and residual bone SUV maps for one co-registered FDG PET/CT examination."""
import argparse
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT/'weights'
OUTPUTS = ('expected_suv', 'residual_suv')


def stage(name, case, weights, destination, gpu):
    env = dict(os.environ)
    env.update(PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu))
    command = [sys.executable, '-m', 'bonehealthypet.run', name, case, weights, destination]
    result = subprocess.run(list(map(str, command)), env=env, cwd=ROOT)
    if result.returncode:
        raise SystemExit(result.returncode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path,
                        help='Directory with pet and ct NIfTI files (SUVbw and HU); '
                             'add valid and atlas on the 3 mm PET grid to skip preprocessing')
    parser.add_argument('--output', required=True, type=Path, help='New or empty directory for the two maps')
    parser.add_argument('--gpu', default=0, type=int, help='CUDA device index (default 0)')
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error('Specify a nonnegative GPU index')
    for required in (WEIGHTS/'stage1/sha256.json', WEIGHTS/'initialization/manifest.json',
                     WEIGHTS/'anatomy/sha256.json'):
        if not required.is_file():
            parser.error(f'Missing model component: {required}')
    files = {}
    for name in ('pet', 'ct', 'valid', 'atlas'):
        matches = [path for ext in ('.nii', '.nii.gz') if (path := args.input/(name+ext)).is_file()]
        if not matches and name in ('valid', 'atlas'):
            continue
        if len(matches) != 1:
            parser.error(f'Expected one {name}.nii or {name}.nii.gz in {args.input}')
        files[matches[0].name] = matches[0].resolve(strict=True)
    if len(files) == 3:
        parser.error('Supply valid and atlas together, or pet and ct alone')
    output = args.output.resolve()
    if output == args.input.resolve():
        parser.error('Choose an output directory different from the input directory')
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f'Output directory must be empty: {output}')
    with TemporaryDirectory(prefix='.bonehealthypet-', dir=output.parent) as temporary:
        scratch = Path(temporary)
        case = scratch/'case'
        case.mkdir()
        for name, path in files.items():
            (case/name).symlink_to(path)
        if len(files) == 2:
            aligned = scratch/'aligned'
            aligned.mkdir()
            stage('preprocess', case, WEIGHTS/'anatomy', aligned, args.gpu)
            case = aligned
        prediction = scratch/'prediction'
        prediction.mkdir()
        stage('predict', case, WEIGHTS/'stage1', prediction, args.gpu)
        if sorted(path.name for path in prediction.iterdir()) != sorted(name+'.nii.gz' for name in OUTPUTS):
            raise SystemExit('Inference did not produce the expected and residual maps')
        prediction.rename(output)


if __name__ == '__main__':
    main()
