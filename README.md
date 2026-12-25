# Bridging Inverse Depth and Metric Depth through Prior Knowledge-based Self-Supervised Depth Completion

Bridging Inverse and Metric Depth Model

![fig2](https://github.com/user-attachments/assets/2eafb34f-00f4-4e2e-8d0a-3650f68542f5)

## NYU Depth V2: BIM checkpoints and results

**[Download both checkpoints from Google Drive](https://drive.google.com/file/d/1V8EQF1VuqHJTvgZDMv2nT6ZWSGFWLErv/view?usp=sharing)** · `weights.zip` (133 MiB)

The archive contains the BIM depth-completion weights, a loading example, and SHA-256 checksums. The pretrained depth priors are not included.

| Depth prior | Epoch | RMSE ↓ (mm) | MAE ↓ (mm) |
| --- | ---: | ---: | ---: |
| DA2 ViT-L (relative inverse depth) | 50 | 115.30 | 51.07 |
| DA3Metric-Large (raw depth) | 35 | 114.77 | 51.25 |

Both runs used the same 20% of the NYU-V2 training set (9,516 frames, seed 17). We evaluated each checkpoint on 654 test images with 500 fixed sparse measurements per image. We calibrated each image separately and averaged per-image errors over valid ground-truth depths in (0.2, 5) m.

DA2 is the final checkpoint (epoch 50). DA3 is an intermediate checkpoint (epoch 35) selected after inspecting the evaluation curve. The rows describe the downloadable weights, not a matched-epoch comparison.

**DA2 calibration ablation.** With the same DA2 prior and training budget, fitting inverse depth instead of metric depth reduced the final RMSE from 124.41 to 115.30 mm and MAE from 55.81 to 51.07 mm. The download includes the inverse-depth variant.

### Choose the matching calibration

- **DA2** — `weights/BIM_DA2InverseL_inverseFit_NYU20_e050.safetensors`<br>
  Fit the relative inverse-depth prior to the reciprocals of the sparse measurements using Theil–Sen, then invert the fitted map to recover depth in metres.
- **DA3** — `weights/BIM_DA3MetricL_noFocal_NYU20_e035.safetensors`<br>
  Fit the raw depth prior directly to sparse metric depth using Theil–Sen, without focal-length rescaling.

Both checkpoints use 5% spatial Poincaré weighting, ResHead, and a linear auxiliary head. The weights do not select the calibration method. See `weights/README.md` in the archive for loading instructions. The current `infer_nyu.py` expects a legacy PyTorch checkpoint and cannot load these `.safetensors` files directly.

<details>
<summary>Non-input and held-out results (RMSE / MAE in mm)</summary>

| Checkpoint | Non-input pixels (500 inputs) | Held-out points (400 inputs) |
| --- | ---: | ---: |
| DA2 · epoch 50 | 115.64 / 51.25 | 113.28 / 54.82 |
| DA3 · epoch 35 | 115.12 / 51.46 | 113.07 / 54.92 |

The non-input evaluation excludes the 500 measured pixels. For the held-out evaluation, we remove 100 of those 500 measurements before both calibration and prediction, then score only the valid withheld locations.

</details>

### 1.Pre-Execution Setup  

Before running the program:  
1. Download the official [DepthAnythingV2](https://github.com/DepthAnything/Depth-Anything-V2) library and [Checkpoints](https://github.com/DepthAnything/Depth-Anything-V2/tree/main/metric_depth#pre-trained-models).  
2. Place them in the `Process_est/ `  
3. Rename the DepthAnythingv2 folder to `da2`.  

### 2.Dataset Processing Instructions

You can easily download and process the following datasets:

1. [KITTI Dataset](http://www.cvlibs.net/datasets/kitti/eval_depth.php?benchmark=depth_completion)  
2. [NYUV2 Dataset-H5](http://datasets.lids.mit.edu/sparse-to-dense/data/nyudepthv2.tar.gz)
3. [VOID Dataset](https://drive.google.com/open?id=1rzTFD35OCxMIguxLDcBxuIdhh5T2G7h4)  

To process the data, run the following scripts:  
- `Process_est/kitti.py`  
- `Process_est/nyuv2.py`
- `Process_est/void-relative.py`  
- `Process_est/nyu-relative.py`
- For KITTI: We have processed the train, val, saval and test of the KITTI dataset, you can also download it directly [Google Driver](https://drive.google.com/drive/folders/1MM3gwcAIz6JAED2PLrvwGRLGO8yYT5l5?usp=sharing).
- For NYUv2：We provide two scripts that can directly insert the processed data into the h5 file with keys('est','est_r'). You can do this easily.
- For VOID：We provide a script that can directly insert the processed data into raw datasets. You can do this easily.

- ### 3.Run
You can easily run our demo:

For train:
- `python train_nyu.py`
- `python train_void.py`
  
For test:
- `python infer_nyu.py`
- `python infer_void.py`


