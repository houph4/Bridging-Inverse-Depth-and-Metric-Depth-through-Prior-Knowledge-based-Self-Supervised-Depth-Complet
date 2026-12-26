"""Cache RGB-only NYU-V2 validation priors for infer_nyu.py."""

import argparse
import hashlib
import json
import sys
from functools import partial
from pathlib import Path
from unittest.mock import patch

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
SPECS = {
    "da2": ("da2_inverse", (480, 640)),
    "da3": ("da3_raw", (378, 504)),
}
FILES = {
    "da2": ("depth_anything_v2_vitl.pth",
            "a7ea19fa0ed99244e67b624c72b8580b7e9553043245905be58796a608eb9345"),
    "da3": ("model.safetensors",
            "bbea5b0b3ee389849cffa7ddae89de064a90abd2b055fc5aa99aac68db324776"),
}


def load_prior(name, folder, device):
    filename, expected = FILES[name]
    path = folder / filename
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"Unexpected {filename}. Check the foundation model in the README.")

    if name == "da2":
        sys.path.insert(0, str(ROOT / "third_party" / "Depth-Anything-V2"))
        from depth_anything_v2.dinov2_layers import attention
        from depth_anything_v2.dpt import DepthAnythingV2
        from depth_anything_v2.util.transform import NormalizeImage, PrepareForNet, Resize

        # Use the PyTorch attention path even if an optional CUDA kernel is installed.
        attention.XFORMERS_AVAILABLE = False
        build = partial(DepthAnythingV2, encoder="vitl", features=256,
                        out_channels=[256, 512, 1024, 1024])
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        resize = Resize(width=518, height=518, resize_target=False,
                        keep_aspect_ratio=True, ensure_multiple_of=14,
                        resize_method="lower_bound", image_interpolation_method=cv2.INTER_CUBIC)
        normalize = NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        layout = PrepareForNet()

        def prepare(rgb):
            return torch.from_numpy(layout(normalize(resize({"image": rgb / 255.0})))["image"])
    else:
        sys.path.insert(0, str(ROOT / "third_party" / "Depth-Anything-3" / "src"))
        from depth_anything_3.cfg import create_object
        from depth_anything_3.utils.io.input_processor import InputProcessor
        from omegaconf import OmegaConf
        from safetensors.torch import load_file

        config_bytes = (folder / "config.json").read_bytes()
        config_sha = "a336f3e76fe375aaae17a9aed9130c9f2aa061535d317ec57dcb2f1f02e1dd53"
        if hashlib.sha256(config_bytes).hexdigest() != config_sha:
            raise ValueError("Unexpected DA3METRIC-LARGE config.json; check the original download")
        config = json.loads(config_bytes)
        if config["model_name"] != "da3metric-large":
            raise ValueError("Expected the DA3METRIC-LARGE config")
        build = partial(create_object, OmegaConf.create(config["config"]))
        state = {k.removeprefix("model."): v for k, v in load_file(str(path)).items()}
        processor = InputProcessor()

        def prepare(rgb):
            return processor._process_one(rgb, process_res=504,
                                          process_res_method="upper_bound_resize")[0]

    # Avoid a second full-size set of parameters. DINO reads a CPU drop-path schedule.
    schedule = partial(torch.linspace, device="cpu")
    with torch.device("meta"), patch.object(torch, "linspace", schedule):
        model = build()
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval().requires_grad_(False).to(device), prepare


def read_rgb(path):
    with h5py.File(path, "r") as h5:
        rgb = h5["rgb"][()]
    if rgb.dtype != np.uint8 or rgb.shape != (3, 480, 640):
        raise ValueError(f"Expected RGB uint8 [3,480,640] in {path}")
    return np.ascontiguousarray(rgb.transpose(1, 2, 0))


@torch.inference_mode()
def predict(model, name, x, relpath):
    if name == "da2":
        y = F.interpolate(model(x)[:, None], (480, 640), mode="bilinear", align_corners=True)[:, 0]
    else:
        # One independent view, without focal rescaling or conversion to inverse depth.
        key = relpath.as_posix().encode("utf-8")
        torch.manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:4], "big"))
        y = model(x[:, None])["depth"]
        if y.ndim == 5 and y.shape[-1] == 1:
            y = y.squeeze(-1)
        y = y[:, 0]
    return y.float().cpu().numpy()


def check(array, name):
    if (array.dtype != np.float32 or array.shape != SPECS[name][1]
            or not np.isfinite(array).all() or np.ptp(array) == 0
            or array.min() < 0 or (name == "da3" and array.min() == 0)):
        raise ValueError(f"Invalid {name} prior: {array.shape}, {array.dtype}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", required=True, choices=SPECS)
    parser.add_argument("--data", type=Path, default=Path("data/nyudepthv2_h5"))
    parser.add_argument("--model-dir", type=Path, help="Defaults to pretrained/da2 or pretrained/da3")
    parser.add_argument("--output", type=Path, help="Cache root for this prior, above val/")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--check-only", action="store_true", help="Validate the cache without loading a model")
    args = parser.parse_args()
    name = args.prior
    output = args.output or Path("priors/nyu_v2") / SPECS[name][0]
    paths = sorted((args.data / "val").rglob("*.h5"), key=lambda p: p.as_posix())
    if len(paths) != 654:
        raise SystemExit(f"Expected 654 NYU-V2 H5 files under {args.data / 'val'}, found {len(paths)}")

    pending = []
    for path in paths:
        dest = output / path.relative_to(args.data).with_suffix(".npy")
        if dest.exists():
            try:
                check(np.load(dest, allow_pickle=False), name)
            except (ValueError, EOFError) as exc:
                raise ValueError(f"Invalid cached file: {dest}. Move it aside before retrying.") from exc
        else:
            pending.append((path, dest))
    if args.check_only and pending:
        raise SystemExit(f"Missing {len(pending)} priors, starting with {pending[0][1]}")
    if pending:
        torch.manual_seed(17)
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
        folder = args.model_dir or Path("pretrained") / name
        model, prepare = load_prior(name, folder, args.device)
        size = 4 if name == "da2" else 1
        for i in tqdm(range(0, len(pending), size), desc=name):
            batch = pending[i:i + size]
            x = torch.stack([prepare(read_rgb(p)) for p, _ in batch]).to(args.device)
            priors = predict(model, name, x, batch[0][0].relative_to(args.data))
            if len(priors) != len(batch):
                raise RuntimeError(f"Unexpected batch shape: {priors.shape}")
            for (_, dest), array in zip(batch, priors):
                check(array, name)
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open("xb") as stream:
                    np.save(stream, array, allow_pickle=False)
    print(f"{name}: {len(paths)} priors ready in {output}")


if __name__ == "__main__":
    main()
