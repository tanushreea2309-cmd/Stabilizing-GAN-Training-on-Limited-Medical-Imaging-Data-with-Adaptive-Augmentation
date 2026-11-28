"""Data loading and the limited-data split (Report Section 10).

Split protocol (deterministic, controlled by `data_seed`):
  1. Pool every image of the dataset (all MedMNIST splits, or a folder).
  2. Shuffle once with `data_seed`.
  3. The first `ref_size` images form the REFERENCE POOL used for FID.
  4. Training subsets are taken from the REMAINING images and are NESTED:
     the N=250 set is contained in the N=500 set, which is contained in N=1000.
The reference pool is therefore identical for every N and every configuration,
and it never overlaps with any training subset.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import torch

IMG_SIZE = 64


@dataclass
class SplitData:
    train: torch.Tensor      # (N, 1, 64, 64) float in [-1, 1]
    reference: torch.Tensor  # (R, 1, 64, 64) float in [-1, 1]
    info: dict


def _to_tensor(u8: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(u8.astype(np.float32) / 127.5 - 1.0)
    return x.unsqueeze(1)


def _load_medmnist(name: str, root: str, label: int | None) -> np.ndarray:
    import medmnist
    from medmnist import INFO

    key = name.lower()
    if key not in INFO:
        raise ValueError(f"Unknown MedMNIST dataset '{name}'. Try pneumoniamnist or chestmnist.")
    cls = getattr(medmnist, INFO[key]["python_class"])
    os.makedirs(root, exist_ok=True)
    imgs, labels = [], []
    for split in ("train", "val", "test"):
        ds = cls(split=split, download=True, size=IMG_SIZE, root=root)
        imgs.append(ds.imgs)
        labels.append(ds.labels)
    imgs = np.concatenate(imgs)
    labels = np.concatenate(labels)
    if imgs.ndim == 4:  # RGB -> gray
        imgs = imgs.mean(-1).astype(np.uint8)
    # label filter only makes sense for single-label datasets (e.g. PneumoniaMNIST)
    if label is not None and labels.shape[1] == 1:
        imgs = imgs[labels[:, 0] == label]
    return imgs


def _load_folder(path: str) -> np.ndarray:
    from PIL import Image

    files = []
    for ext in ("png", "jpg", "jpeg", "bmp", "tif", "tiff"):
        files += glob.glob(os.path.join(path, "**", f"*.{ext}"), recursive=True)
        files += glob.glob(os.path.join(path, "**", f"*.{ext.upper()}"), recursive=True)
    files = sorted(set(files))
    if not files:
        raise FileNotFoundError(f"No images found under {path}")
    out = []
    for f in files:
        im = Image.open(f).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
        out.append(np.asarray(im, dtype=np.uint8))
    return np.stack(out)


def _make_synthetic(n: int = 6000, seed: int = 123) -> np.ndarray:
    """Cheap fake 'chest-like' images (two dark lung ellipses on a bright
    background). ONLY for smoke tests / CI when no real data is available.
    Never use it for reported results."""
    rng = np.random.RandomState(seed)
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE].astype(np.float32)
    out = np.zeros((n, IMG_SIZE, IMG_SIZE), np.uint8)
    for i in range(n):
        img = np.full((IMG_SIZE, IMG_SIZE), rng.uniform(150, 200), np.float32)
        for cx in (rng.uniform(18, 24), rng.uniform(40, 46)):
            cy = rng.uniform(28, 36)
            ax, ay = rng.uniform(8, 12), rng.uniform(14, 20)
            mask = ((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2 < 1
            img[mask] = rng.uniform(40, 90)
        img += rng.normal(0, 6, img.shape)
        out[i] = np.clip(img, 0, 255).astype(np.uint8)
    return out


def load_split(
    dataset: str = "pneumoniamnist",
    n_train: int = 500,
    ref_size: int = 4000,
    data_dir: str = "data",
    data_seed: int = 0,
    label: int | None = None,
    max_n: int | None = None,
) -> SplitData:
    """Return the training subset (n_train images) and the FID reference pool."""
    if dataset == "synthetic":
        u8 = _make_synthetic()
    elif dataset == "folder":
        u8 = _load_folder(data_dir)
    else:
        u8 = _load_medmnist(dataset, os.path.join(data_dir, "medmnist"), label)

    total = len(u8)
    need = max(n_train, max_n or 0)
    if total < need + 100:
        raise ValueError(f"Dataset has only {total} images, need at least {need + 100}.")
    ref_size = min(ref_size, total - need)

    perm = np.random.RandomState(data_seed).permutation(total)
    ref_idx = perm[:ref_size]
    train_idx = perm[ref_size : ref_size + n_train]  # nested across n_train
    info = dict(
        dataset=dataset, total=total, n_train=len(train_idx), ref_size=len(ref_idx),
        data_seed=data_seed, label=label,
    )
    return SplitData(_to_tensor(u8[train_idx]), _to_tensor(u8[ref_idx]), info)
