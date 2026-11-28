"""Quantitative metrics (Report Section 10): FID, inference latency, plus the
loss-smoothness / diversity / memorization diagnostics used for H2 and the
Section 12 risk checks.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

_INCEPTION = None


def _get_inception(device):
    """Standard FID Inception weights from the `pytorch-fid` package (downloaded
    once on first use)."""
    global _INCEPTION
    if _INCEPTION is None:
        from pytorch_fid.inception import InceptionV3

        _INCEPTION = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).eval()
    return _INCEPTION.to(device)


@torch.no_grad()
def inception_features(x: torch.Tensor, device, batch_size: int = 100) -> np.ndarray:
    """x: (N, 1, H, W) in [-1, 1] -> (N, 2048) pool3 features.
    Grayscale is repeated to 3 channels; pytorch-fid resizes to 299 and
    normalizes internally (expects [0, 1])."""
    net = _get_inception(device)
    feats = []
    for i in range(0, len(x), batch_size):
        b = x[i : i + batch_size].to(device)
        b = ((b + 1) / 2).clamp(0, 1).repeat(1, 3, 1, 1)
        feats.append(net(b)[0].squeeze(-1).squeeze(-1).cpu())
    return torch.cat(feats).numpy().astype(np.float64)


def feature_stats(feats: np.ndarray):
    return feats.mean(0), np.cov(feats, rowvar=False)


def fid_from_stats(mu1, s1, mu2, s2, eps: float = 1e-6) -> float:
    """Frechet distance between two Gaussians (same formula as pytorch-fid; written
    here so it does not break when SciPy changes the sqrtm signature)."""
    from scipy import linalg

    diff = mu1 - mu2
    covmean = linalg.sqrtm(s1.dot(s2))
    if not np.isfinite(covmean).all():  # singular product: add a small offset
        off = np.eye(s1.shape[0]) * eps
        covmean = linalg.sqrtm((s1 + off).dot(s2 + off))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2.0 * np.trace(covmean))


@torch.no_grad()
def generate(G, n: int, device, z_dim: int, seed: int = 0, batch_size: int = 250) -> torch.Tensor:
    """Generate n images on CPU tensor, deterministic given seed."""
    was_training = G.training
    G.eval()
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = []
    for i in range(0, n, batch_size):
        m = min(batch_size, n - i)
        z = torch.randn(m, z_dim, generator=g).to(device)
        out.append(G(z).cpu())
    G.train(was_training)
    return torch.cat(out)


@torch.no_grad()
def diversity(x: torch.Tensor, n_pairs: int = 5000, seed: int = 0) -> float:
    """Mean pixel-space L2 distance between random pairs of images (mode-collapse
    proxy: a collapsed generator has a much lower value than real data)."""
    g = torch.Generator().manual_seed(seed)
    i = torch.randint(0, len(x), (n_pairs,), generator=g)
    j = torch.randint(0, len(x), (n_pairs,), generator=g)
    keep = i != j
    d = (x[i[keep]] - x[j[keep]]).flatten(1).norm(dim=1) / np.sqrt(x[0].numel())
    return float(d.mean())


@torch.no_grad()
def nearest_neighbour(gen: torch.Tensor, train: torch.Tensor, chunk: int = 250):
    """Pixel-space nearest training image for each generated image.
    Returns (distances, indices); distance is RMS difference in [-1,1] units."""
    t = train.flatten(1)
    dists, idxs = [], []
    for i in range(0, len(gen), chunk):
        g = gen[i : i + chunk].flatten(1)
        d = torch.cdist(g, t) / np.sqrt(t.shape[1])
        m, k = d.min(dim=1)
        dists.append(m)
        idxs.append(k)
    return torch.cat(dists), torch.cat(idxs)


def memorization_report(gen: torch.Tensor, train: torch.Tensor, heldout: torch.Tensor) -> dict:
    """Section 12 check. Compares how close generated images are to the training
    set against how close genuinely unseen real images are. A ratio far below 1
    means the generator reproduces training images (memorization)."""
    n = min(len(gen), len(heldout), 1000)
    d_gen, _ = nearest_neighbour(gen[:n], train)
    d_real, _ = nearest_neighbour(heldout[:n], train)
    return dict(
        nn_dist_generated=float(d_gen.mean()),
        nn_dist_heldout_real=float(d_real.mean()),
        memorization_ratio=float(d_gen.mean() / max(d_real.mean(), 1e-8)),
        frac_gen_closer_than_p5_heldout=float((d_gen < torch.quantile(d_real, 0.05)).float().mean()),
    )


@torch.no_grad()
def measure_latency(G, device, z_dim: int, batch_sizes=(1, 64), warmup: int = 20, reps: int = 100) -> dict:
    """Milliseconds per generated image at several batch sizes."""
    G.eval()
    out = {}
    for bs in batch_sizes:
        z = torch.randn(bs, z_dim, device=device)
        for _ in range(warmup):
            G(z)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            G(z)
            if str(device).startswith("cuda"):
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0 / bs)
        out[f"bs{bs}"] = dict(mean_ms_per_image=float(np.mean(times)), std_ms=float(np.std(times)))
    return out


def loss_roughness(losses: np.ndarray, window: int = 20) -> float:
    """H2 proxy: standard deviation of the loss around its own moving average.
    Lower = smoother curve. `window` is in logged points."""
    losses = np.asarray(losses, dtype=np.float64)
    if len(losses) < window * 2 or not np.isfinite(losses).all():
        return float("nan")
    k = np.ones(window) / window
    ma = np.convolve(losses, k, mode="valid")
    return float(np.std(losses[window - 1 :] - ma))
