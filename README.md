# BoneHealthyPet

BoneHealthyPet estimates the FDG uptake that bone would show without disease on a PET/CT examination. For one co-registered PET/CT examination it writes two images on a 3 mm grid:

- `expected_suv.nii.gz`: the expected map. Bone voxels inside the estimation domain hold the expected SUV. All other voxels hold the measured SUV.
- `residual_suv.nii.gz`: the residual map. It holds the signed difference between measured and expected SUV, and is zero outside the estimation domain.

## Requirements

- Linux x86-64 with an NVIDIA GPU and a driver that supports CUDA 12.4
- Python 3.12

## Installation

```bash
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```

The preprocessing step labels the anatomy with TotalSegmentator 2.18.0 (task `total`, fast mode, Dataset297, fold 0). Download the [original checkpoint archive](https://github.com/wasserth/TotalSegmentator/releases/download/v2.0.0-weights/Dataset297_TotalSegmentator_total_3mm_1559subj.zip) and extract it into `weights/anatomy/weights/`:

```bash
mkdir -p weights/anatomy/weights
unzip Dataset297_TotalSegmentator_total_3mm_1559subj.zip -d weights/anatomy/weights
```

The program checks the extracted files against `weights/anatomy/sha256.json` before use. The upstream project lists the `total` task under Apache 2.0 ([TotalSegmentator](https://github.com/wasserth/TotalSegmentator#subtasks)).

## Usage

Place two co-registered NIfTI images of the same examination in one directory: `pet` (FDG SUVbw) and `ct` (HU), each as `.nii` or `.nii.gz`.

```bash
python infer.py --input /path/to/examination --output /path/to/prediction --gpu 0
```

The program resamples both images to a 3 mm RAS grid referenced to the CT, keeps the common field of view of PET and CT, and labels the anatomy with TotalSegmentator. It then writes the two maps to the output directory, which must be new or empty.

If the examination is already on a 3 mm RAS grid, also supply `valid` (binary coverage mask) and `atlas` (TotalSegmentator `total` labels) on the same grid. The program then uses that grid and labelling directly.

The network input clips SUVbw to 0–30. Both output maps use the unclipped measured SUV.

## Model components

All checkpoints are verified by SHA-256 before loading (`weights/initialization/manifest.json`, `weights/stage1/sha256.json`).

| Component | Role |
|---|---|
| `stage1/expanded_center_unet` | Network 1, the three-dimensional U-Net of the higher estimate |
| `initialization/autopet_only` | Network 2, the three-dimensional U-Net of the lower estimate; also part of the regional predictor |
| `initialization/autopet_copenhagen_native_threshold25` | Auxiliary three-dimensional U-Net of the regional predictor |
| `initialization/autopet_mask_geometry`, `initialization/nonbone_suv_q70`, `initialization/nonbone_suv_q85` | Tree models of the regional predictor (bone-region geometry and non-bone SUV quantiles) |
| `initialization/skeleton_context_nonbone_ct` | Skeleton-context tree model, combined with network 2 outside the bone next to the brain and the bladder |
| `stage1/skull_reference`, `stage1/brain_reference` | Anatomical calibration of the skull, separately for bone next to the brain and the remaining skull |
| `stage1/vertebral_reference` | Anatomical calibration of the vertebrae against other vertebrae of the same examination |
| `stage1/blind_reference_mixture` | Fusion model that combines the higher and the lower estimate into the expected map |

## Version

The current version is 1.0.0, the first public release. The git tag `v1.0.0` and the [GitHub release v1.0.0](https://github.com/DRAIONGO/bonehealthypet/releases/tag/v1.0.0) built from it point to the commit that contains this section, so they identify one fixed state of the code and the model weights.

## License

The code is released under the [PolyForm Noncommercial License 1.0.0](LICENSE). The model weights in `weights/` are released under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](weights/LICENSE) (CC BY-NC-SA 4.0). Both licenses permit use for research, education and other noncommercial purposes. Adaptations of the weights must be shared under the same license.
