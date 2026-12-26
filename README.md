![BIM — Bridging Inverse and Metric Depth: Self-Supervised Depth Completion](assets/bim-overview.png)

<details>
<summary><strong>View the BIM network architecture</strong></summary>

Bridging Inverse Depth and Metric Depth through Prior Knowledge-based Self-Supervised Depth Completion

![BIM architecture: prior alignment, dual encoders, hyperbolic feature fusion and frequency-enhanced decoding](https://github.com/user-attachments/assets/2eafb34f-00f4-4e2e-8d0a-3650f68542f5)

</details>

## NYU Depth V2: BIM checkpoints and results

**[Download both checkpoints from Google Drive](https://drive.google.com/file/d/1V8EQF1VuqHJTvgZDMv2nT6ZWSGFWLErv/view?usp=sharing)** · `weights.zip` (133 MiB)

| BIM checkpoint | Epoch | RGB prior | RMSE ↓ (mm) | MAE ↓ (mm) |
| --- | ---: | --- | ---: | ---: |
| DA2 ViT-L | 50 | Relative inverse depth | 115.30 | 51.07 |
| DA3Metric-Large | 35 | Raw single-view depth | 114.77 | 51.25 |

These are **individual checkpoint results** on all 654 NYU-V2 test images with 500 input locations per image. The files come from separate runs trained on the same 20% subset (9,516 images). DA2 is the final checkpoint; DA3 was selected at epoch 35 after inspecting the evaluation curve. The table reports the fixed-mask evaluation, not the eight-mask training monitor.

The ZIP contains the BIM completion networks, not the frozen depth estimators. You also need the NYU-V2 H5 files and the matching RGB priors. **Choose DA2 or DA3** below; you do not need both. If you already have the correct priors, skip step 3. No training is required.

### 1. Set up the environment and unpack BIM

Run all commands from the directory containing `infer_nyu.py`. The reference setup used Linux, Python 3.12 and PyTorch 2.8 with CUDA 12.8. The commands below assume Python 3.12 and an NVIDIA GPU. For CPU evaluation, use a compatible PyTorch build and change the device flag.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0
python -m pip install numpy scipy matplotlib pillow h5py opencv-python-headless einops tqdm safetensors "huggingface_hub==0.36.2"
python -m zipfile -e weights.zip .
python infer_nyu.py --help
```

If you received the files separately, put the downloaded checkpoint(s) directly in `weights/` and skip the extraction command:

```text
weights/
  BIM_DA2InverseL_inverseFit_NYU20_e050.safetensors
  BIM_DA3MetricL_noFocal_NYU20_e035.safetensors
```

### 2. Prepare the 654 test images

Use the preprocessed NYU-V2 H5 split from `zuoym15/OGNI-DC-NYUv2` on Hugging Face. The archive contains training data too (about 34 GB total). Extract only the test split, named `val` in this archive. Skip the download if you already have these files.

```bash
hf download zuoym15/OGNI-DC-NYUv2 nyudepthv2.zip --repo-type dataset --local-dir data
unzip -n data/nyudepthv2.zip 'nyudepthv2_h5/val/official/*.h5' -d data
python -c "from pathlib import Path; print(len(list(Path('data/nyudepthv2_h5/val').rglob('*.h5'))))"
```

Expect `654`. Each H5 file contains `rgb` (uint8, 3 × 480 × 640, RGB order) and `depth` (480 × 640, **metres**). Keep the original paths and filenames. Pass the folder **above** `val/` to `--data`.

### 3. Generate the matching priors from RGB

`prepare_nyu_priors.py` does not read the depth labels or modify the H5 files. It verifies the foundation checkpoint, writes one float32 array per frame and skips existing valid arrays on restart. For the source downloads below, use Git and GitHub CLI (`gh`). Alternatively, download the specified revision from GitHub and unpack it into the indicated `third_party` folder. No full installation of the upstream repositories is needed.

#### Option A — DA2 ViT-L

Use the **relative** Depth Anything V2 ViT-L model, not its indoor metric variant. The RGB prediction is a relative inverse-depth map. BIM fits it to reciprocal sparse depth and then converts it to metres.

```bash
gh repo clone DepthAnything/Depth-Anything-V2 third_party/Depth-Anything-V2
git -C third_party/Depth-Anything-V2 checkout --detach a561b849ebae10a6f5ef49e26c83cbbcd36c71bf
hf download depth-anything/Depth-Anything-V2-Large depth_anything_v2_vitl.pth --local-dir pretrained/da2
python prepare_nyu_priors.py --prior da2 --data data/nyudepthv2_h5 --device cuda
python prepare_nyu_priors.py --prior da2 --data data/nyudepthv2_h5 --check-only
```

Expected cache: `priors/nyu_v2/da2_inverse/val/official/<stem>.npy`, shape `(480, 640)`. Do not invert or min-max normalize these arrays.

#### Option B — DA3Metric-Large

Use the single-view `DA3METRIC-LARGE` model. Keep the raw prediction without focal-length rescaling or inversion. BIM fits this prior directly to the sparse depths.

```bash
python -m pip install addict imageio omegaconf timm rich termcolor
gh repo clone ByteDance-Seed/Depth-Anything-3 third_party/Depth-Anything-3
git -C third_party/Depth-Anything-3 checkout --detach 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
hf download depth-anything/DA3METRIC-LARGE config.json model.safetensors --local-dir pretrained/da3
python prepare_nyu_priors.py --prior da3 --data data/nyudepthv2_h5 --device cuda
python prepare_nyu_priors.py --prior da3 --data data/nyudepthv2_h5 --check-only
```

Expected cache: `priors/nyu_v2/da3_raw/val/official/<stem>.npy`, shape `(378, 504)`. The evaluator upsamples it to 480 × 640. Keep the original `val/official/<stem>.h5` paths because DA3 uses a per-frame seed derived from the relative path.

Both checks should report `654 priors ready` for the selected model. The check covers file presence, shape, type and numerical range. Use separate cache directories: the check cannot identify which model produced an existing array.

### 4. Evaluate the BIM checkpoint

Pass the cache directory **above** `val/` to `--priors`. The evaluator recognizes the two released files by SHA-256, selects the matching calibration and strictly loads the network. Both models use 5% spatial Poincaré modulation, a residual depth head and a linear auxiliary output. No manual `--prior` setting is needed.

**DA2 ViT-L**

```bash
python infer_nyu.py --weights weights/BIM_DA2InverseL_inverseFit_NYU20_e050.safetensors --data data/nyudepthv2_h5 --priors priors/nyu_v2/da2_inverse --device cuda --batch-size 4
```

**DA3Metric-Large**

```bash
python infer_nyu.py --weights weights/BIM_DA3MetricL_noFocal_NYU20_e035.safetensors --data data/nyudepthv2_h5 --priors priors/nyu_v2/da3_raw --device cuda --batch-size 4
```

### 5. Check the results

Compare the **`all`** line for your checkpoint to the table at the top. The reference outputs are from reloading the source checkpoints. The released tensors were checked against those checkpoints. Small numerical differences can occur across devices and kernels.

```text
DA2 | 654 images | 500 input points
all: RMSE 115.30 mm, MAE 51.07 mm
non_input: RMSE 115.64 mm, MAE 51.25 mm
```

```text
DA3 | 654 images | 500 input points
all: RMSE 114.77 mm, MAE 51.25 mm
non_input: RMSE 115.12 mm, MAE 51.46 mm
```

- `all` includes every valid pixel. `non_input` excludes pixels with positive sparse inputs.
- The evaluator resizes the short side to 240, center-crops to 228 × 304 and pads to 256 × 320. It samples one fixed set of 500 locations with NumPy `RandomState(0)` and reuses that mask for every image.
- Calibration uses only visible measurements. Each image gets its own Theil–Sen fit with up to 20 pairs, seeded by `10000019 + index` in sorted file order.
- The valid range is `0.2 < ground truth < 5.0` metres. The evaluator computes RMSE and MAE per image in millimetres, then averages each metric over the 654 images.
- For a **different diagnostic**, append `--holdout`. This leaves 400 inputs and reports `held_out` on valid locations among the 100 withheld before calibration. Omit this flag for the table above.

### Troubleshooting

| Symptom | What to check |
| --- | --- |
| No H5 files or missing `.npy` | Both roots should contain `val/official/`. Each cache file must share its H5 file's relative path and stem. |
| H5 already contains priors | Omit `--priors` only if the correct raw predictions are stored as `est_r` (DA2) or `da3_raw` (DA3). The metric `est` field is not the DA2 input here. |
| Unknown checkpoint | Use the original BIM `.safetensors` file rather than the foundation checkpoint. Do not re-export it or force `--prior` to bypass a failed checksum. |
| Limited GPU memory | For BIM evaluation reduce `--batch-size` to 1, or use `--device cpu --batch-size 1`. MMCV is optional; a PyTorch fallback is included. |
| Scores differ substantially | Check the model variant, units, file order, cache and image count. Use the fixed 500-point evaluation, not the eight-mask monitor or `--holdout`. |

### Other entry points

`train_nyu.py` is a training entry point, not a prerequisite for these evaluations. The [VOID Dataset](https://drive.google.com/open?id=1rzTFD35OCxMIguxLDcBxuIdhh5T2G7h4) uses separate scripts (`Process_est/void-relative.py`, `train_void.py` and `infer_void.py`). Neither NYU-V2 checkpoint above is a VOID checkpoint.
