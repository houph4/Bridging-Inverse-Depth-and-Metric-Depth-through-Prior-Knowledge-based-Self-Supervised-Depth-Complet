"""Evaluate the released BIM completion models on NYU Depth V2."""

import argparse
import hashlib
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF
from tqdm import tqdm

from foundationdc import Foundationdc


# The released files have identical tensor names but require different priors.
RELEASES = {
    "fa8d77478040e1542539a62ebf42ac203bc46f2eabfb4eaedacf1ad58c4079be": "da2",
    "0fbad37aa365b91c6656c2e94edf04b0fcef722ba1f28d04d4120ff2f4693230": "da3",
}


def checkpoint_prior(path, prior=None):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    detected = RELEASES.get(digest.hexdigest())
    if detected and prior and detected != prior:
        raise ValueError(f"Checkpoint requires {detected}, not {prior}")
    if not detected and not prior:
        raise ValueError("Unknown checkpoint. Check the download or specify --prior for custom weights.")
    return detected or prior


def load_trained_model(model_path, device="cpu", prior=None):
    path = Path(model_path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        prior = checkpoint_prior(path, prior)
        state = load_file(str(path), device="cpu")
    else:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if prior and prior != checkpoint.get("prior"):
            raise ValueError("Prior does not match the .pt checkpoint")
        prior = checkpoint.get("prior")
        state = checkpoint["model_state_dict"]
    model = Foundationdc(prior=prior)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


class NYUValidation(Dataset):
    """H5 depth in metres, plus raw RGB-only predictions from H5 or .npy."""

    def __init__(self, root, prior, priors=None, holdout=False):
        self.root = Path(root)
        self.paths = sorted((self.root / "val").rglob("*.h5"), key=lambda p: p.as_posix())
        if not self.paths:
            raise FileNotFoundError(f"No validation H5 files under {self.root / 'val'}")
        self.prior = prior
        self.priors = Path(priors) if priors else None
        self.count = 400 if holdout else 500
        self.indices = np.random.RandomState(0).choice(228 * 304, 500, replace=False)

    def __len__(self):
        return len(self.paths)

    @staticmethod
    def crop(array):
        image = TF.resize(Image.fromarray(array), 240)
        return np.asarray(TF.center_crop(image, (228, 304)), dtype=np.float32)

    def __getitem__(self, index):
        path = self.paths[index]
        with h5py.File(path, "r") as h5:
            depth = h5["depth"][()].astype(np.float32)
            if self.priors is None:
                key = "est_r" if self.prior == "da2" else "da3_raw"
                if key not in h5:
                    raise KeyError(f"{path} lacks {key}; supply --priors for external .npy files")
                raw = h5[key][()].astype(np.float32)
            else:
                rel = path.relative_to(self.root).with_suffix(".npy")
                raw = np.load(self.priors / rel, allow_pickle=False).astype(np.float32)

        if self.prior == "da3" and raw.shape == (378, 504):
            raw = cv2.resize(raw, (640, 480), interpolation=cv2.INTER_LINEAR)
        if depth.shape != (480, 640) or raw.shape != depth.shape:
            raise ValueError(f"Unexpected depth/prior dimensions in {path}: {depth.shape}, {raw.shape}")
        if not np.isfinite(raw).all() or np.ptp(raw) == 0 or raw.min() < 0:
            raise ValueError(f"Invalid prior for {path}")

        gt, raw = self.crop(depth), self.crop(raw)
        sparse = np.zeros_like(gt)
        visible = self.indices[:self.count]
        sparse.flat[visible] = gt.flat[visible]
        held = np.zeros_like(gt, dtype=bool)
        held.flat[self.indices[self.count:]] = True

        def pad(x):
            return np.pad(x, ((14, 14), (8, 8)))[None]

        return index, pad(sparse), pad(raw), pad(gt), pad(held)


def frame_errors(pred, gt, sparse, held):
    """Compute errors in mm. Prediction values never determine the valid mask."""
    valid = (gt > 0.2) & (gt < 5.0)
    masks = {"all": valid, "non_input": valid & (sparse <= 0)}
    if held.any():
        masks["held_out"] = valid & held
    scores = {}
    for name, mask in masks.items():
        delta = (pred[mask].astype(np.float64) - gt[mask]) * 1000
        if not delta.size or not np.isfinite(delta).all():
            raise ValueError(f"Empty mask or non-finite prediction: {name}")
        scores[name] = (np.sqrt(np.mean(delta**2)), np.mean(np.abs(delta)))
    return scores


@torch.inference_mode()
def evaluate(model, data_loader, device):
    rows = []
    for indices, sparse, prior, gt, held in tqdm(data_loader, desc="NYU-V2"):
        prediction, _ = model(sparse.to(device), prior.to(device), indices.tolist())
        for inputs in zip(prediction.cpu().numpy(), gt.numpy(), sparse.numpy(), held.numpy()):
            rows.append(frame_errors(*inputs))
    return {key: np.mean([row[key] for row in rows], axis=0) for key in rows[0]}


def infer(model, data_loader, output_pred_dir, output_real_dir, output_metric_dir, output_sp_dir, device='cuda'):
    """
    Inference function: Use the trained model for inference.
    
    Args:
        model: The trained model.
        data_loader: Data loader providing inference data.
        output_pred_dir: Directory to save predicted depth results.
        output_real_dir: Directory to save real depth results.
        output_metric_dir: Directory to save metric depth results.
        output_sp_dir: Directory to save sparsely sampled depth results.
        device: The device to use (CPU or GPU).
    """
    from eavl import compute_errors
    model.eval()  # Set model to evaluation mode
    output_pred_dir.mkdir(parents=True, exist_ok=True)  # Create output directory
    output_real_dir.mkdir(parents=True, exist_ok=True)  # Create output real depth directory
    output_metric_dir.mkdir(parents=True, exist_ok=True)  # Create output metric depth directory
    output_sp_dir.mkdir(parents=True, exist_ok=True)  # Create output sparsely sampled depth directory
    errors = []

    with torch.no_grad():  # Disable gradient calculation
        progress_bar = tqdm(data_loader, desc="Inference Progress")
        for idx, (rgb, lidar, metric_depth, depth,_) in enumerate(progress_bar):
            # Move data to device
            rgb = rgb.to(device)
            lidar = lidar.to(device)
            metric_depth = metric_depth.to(device)
            depth = depth.to(device)

            # Forward inference
            output, uncertainty = model(lidar, metric_depth)
            predicted_depth_np = output.squeeze().cpu().numpy()
            real_depth_np = depth.squeeze().cpu().numpy()
            knn_valid_mask_np_real = (depth > 0.1) & (depth < 5) & (output > 0)
            knn_valid_mask_np_real = knn_valid_mask_np_real.squeeze().cpu().numpy().astype(bool)

            # Compute errors
            metrics_with_mask = compute_errors(real_depth_np, predicted_depth_np, knn_valid_mask_np_real)
            errors.append(metrics_with_mask)

            # Handle and save results
            for i in range(rgb.size(0)):  # Iterate through each image in the batch
                # Save predicted depth map
                pred_depth_np = output[i].squeeze().cpu().numpy()
                pred_depth_path = output_pred_dir / f"pred_depth_{idx}_{i}.png"
                cv2.imwrite(str(pred_depth_path), (pred_depth_np / pred_depth_np.max() * 255).astype(np.uint8))

                # Save real depth map
                real_depth_np = depth[i].squeeze().cpu().numpy()
                real_depth_path = output_real_dir / f"real_depth_{idx}_{i}.png"
                cv2.imwrite(str(real_depth_path), (real_depth_np / real_depth_np.max() * 255).astype(np.uint8))

                # Save metric depth map
                metric_depth_np = metric_depth[i].squeeze().cpu().numpy()
                metric_depth_path = output_metric_dir / f"metric_depth_{idx}_{i}.png"
                cv2.imwrite(str(metric_depth_path), (metric_depth_np / metric_depth_np.max() * 255).astype(np.uint8))

                # Save sparsely sampled depth map
                sp_depth_np = lidar[i].squeeze().cpu().numpy()
                sp_depth_path = output_sp_dir / f"sp_depth_{idx}_{i}.png"
                cv2.imwrite(str(sp_depth_path), (sp_depth_np / sp_depth_np.max() * 255).astype(np.uint8))

                progress_bar.set_postfix({"Processed": f"{idx * rgb.size(0) + i + 1}/{len(data_loader.dataset)}"})

    mean_errors = np.array(errors).mean(0)

    # Print results
    print("\n  " + ("{:>11} | " * 10).format("abs_rel", "sq_rel", "rmse", "logrmse", "irmse", "imae", "a1", "a2", "a3", "mae"))
    print(("&{: 11.3f}  " * 10).format(*mean_errors.tolist()) + "\\\\")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Example: python infer_nyu.py --weights weights/BIM_DA2InverseL_inverseFit_NYU20_e050.safetensors "
               "--data data/nyudepthv2 --priors priors/nyu_v2/da2_inverse"
    )
    parser.add_argument("--weights", type=Path, required=True,
                        help="BIM .safetensors (pip install safetensors) or a legacy .pt file")
    parser.add_argument("--data", type=Path, default=Path("data/nyudepthv2"),
                        help="Root containing val/<scene>/*.h5 with depth in metres")
    parser.add_argument("--priors", type=Path,
                        help="Root containing val/<scene>/*.npy with DA2 inverse (480x640) or raw "
                             "DA3Metric (378x504) predictions. Default: H5 key est_r or da3_raw.")
    parser.add_argument("--prior", choices=("da2", "da3"),
                        help="Only needed for custom weights; released files are auto-detected")
    parser.add_argument("--holdout", action="store_true",
                        help="Withhold 100 of the 500 measurements before alignment and inference")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    model = load_trained_model(args.weights, args.device, args.prior)
    if model.prior is None:
        if args.holdout or args.priors:
            parser.error("--holdout and --priors require a DA2 or DA3 checkpoint")
        from datasets.nyu import NYU
        dataset = NYU(path=str(args.data), mode="val")
        loader = DataLoader(dataset, batch_size=2, shuffle=False)
        folders = [Path("output_inference_" + name) for name in ("pred", "real", "metric", "sp")]
        infer(model, loader, *folders, device=args.device)
        return

    dataset = NYUValidation(args.data, model.prior, args.priors, args.holdout)
    print(f"{model.prior.upper()} | {len(dataset)} images | {dataset.count} input points")
    scores = evaluate(model, DataLoader(dataset, batch_size=args.batch_size), args.device)
    for name, (rmse, mae) in scores.items():
        print(f"{name}: RMSE {rmse:.2f} mm, MAE {mae:.2f} mm")


if __name__ == "__main__":
    main()
