"""Light-weight inference helpers used by the Gradio app (CPU friendly, no
dataset or Inception needed)."""
from __future__ import annotations

import glob
import json
import os
import time
import zipfile

import numpy as np
import torch
from PIL import Image

from .models import Generator


def list_checkpoints(ckpt_dir: str = "checkpoints") -> dict[str, str]:
    """name -> path for every *.pt in ckpt_dir (e.g. baseline_N500, improved_N500)."""
    paths = sorted(glob.glob(os.path.join(ckpt_dir, "*.pt")))
    return {os.path.splitext(os.path.basename(p))[0]: p for p in paths}


def load_generator(path: str, device: str = "cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    G = Generator(ck["z_dim"], ck.get("base", 32)).to(device)
    G.load_state_dict(ck["state_dict"])
    G.eval()
    meta = dict(ck.get("meta", {}))
    side = path.replace(".pt", ".json")
    if os.path.exists(side):
        meta.update({k: v for k, v in json.load(open(side)).items() if v is not None})
    return G, ck["z_dim"], meta


@torch.no_grad()
def generate_uint8(G, z_dim: int, n: int, seed: int, device: str = "cpu"):
    """Returns (images uint8 (n,64,64), ms_per_image)."""
    g = torch.Generator().manual_seed(int(seed))
    z = torch.randn(n, z_dim, generator=g).to(device)
    G(z[:1])  # warm-up so the timing excludes one-off start-up cost
    t0 = time.perf_counter()
    x = G(z)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / n
    img = ((x.cpu().squeeze(1) + 1) * 127.5).clamp(0, 255).round().byte().numpy()
    return img, ms


def to_pil(arr: np.ndarray, scale: int = 4) -> Image.Image:
    im = Image.fromarray(arr, mode="L")
    return im.resize((arr.shape[1] * scale, arr.shape[0] * scale), Image.BICUBIC)


def zip_images(images: np.ndarray, path: str, prefix: str = "synthetic") -> str:
    """Write PNGs into a zip (for enlarging a classifier's training set)."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for i, a in enumerate(images):
            tmp = f"{path}.{i}.png"
            Image.fromarray(a, mode="L").save(tmp)
            z.write(tmp, f"{prefix}_{i:04d}.png")
            os.remove(tmp)
    return path
