"""Differentiable augmentation pipeline T_p (Report Section 8.1) and the
adaptive probability controller (Report Section 8.2).

T_p applies each operation independently, per image, with probability p:
    horizontal flip, isotropic scale, small rotation, translation   (geometric,
    fused into ONE affine warp via grid_sample -> differentiable)
    brightness, contrast                                            (colour)

Non-leaking design rules (Report Section 8.1):
  1. T_p is applied ONLY on the discriminator's input path, to both real and
     generated images. It is never applied to the generator's output that the
     user sees.
  2. T_p is differentiable, so gradients flow through it back into G.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def augment(x: torch.Tensor, p: float) -> torch.Tensor:
    """Apply T_p to a batch x of shape (B, C, H, W), values in [-1, 1]."""
    if p <= 0.0:
        return x
    B, dev, dt = x.size(0), x.device, x.dtype

    def coin() -> torch.Tensor:  # one Bernoulli(p) per image
        return (torch.rand(B, device=dev) < p).to(dt)

    # ---- geometric ops, composed into one 2x3 affine matrix -----------------
    flip = coin()
    sx = 1.0 - 2.0 * flip  # -1 where flipped (horizontal flip)

    scale_on = coin()
    s = torch.exp(torch.randn(B, device=dev, dtype=dt) * 0.2 * scale_on)  # lognormal, sigma=0.2

    rot_on = coin()
    theta = (torch.rand(B, device=dev, dtype=dt) * 2 - 1) * math.radians(15.0) * rot_on  # +-15 deg

    trans_on = coin()
    tx = (torch.rand(B, device=dev, dtype=dt) * 2 - 1) * 0.125 * trans_on  # +-6.25 % of width
    ty = (torch.rand(B, device=dev, dtype=dt) * 2 - 1) * 0.125 * trans_on

    cos, sin = torch.cos(theta), torch.sin(theta)
    # A = R(theta) @ diag(s*sx, s)
    a11 = cos * s * sx
    a12 = -sin * s
    a21 = sin * s * sx
    a22 = cos * s
    theta_mat = torch.stack(
        [torch.stack([a11, a12, tx], 1), torch.stack([a21, a22, ty], 1)], 1
    )  # (B, 2, 3)
    grid = F.affine_grid(theta_mat, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)

    # ---- colour ops ----------------------------------------------------------
    bright_on = coin()
    x = x + (torch.randn(B, 1, 1, 1, device=dev, dtype=dt) * 0.2 * bright_on.view(B, 1, 1, 1))

    contrast_on = coin()
    c = torch.exp(torch.randn(B, 1, 1, 1, device=dev, dtype=dt) * 0.2 * contrast_on.view(B, 1, 1, 1))
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * c + mean
    return x


class AdaptiveAugment:
    """Adjusts p every `interval` iterations from the overfitting signal

        r_t = E_x~train[ sign(D(x)) ]

    using   p <- clip(p + sign(r_t - tau) * (B * I) / (K * 1000), 0, p_max)

    Report defaults: tau = 0.6, I = 4, K = 100 (thousand images for p to travel
    from 0 to 1), p starts at 0.

    Notes
    -----
    * r_t is computed from the logits D already produced on the (augmented) real
      batch of the current step, so no extra forward pass is needed (as in
      Karras et al., 2020). While p = 0 this is exactly E[sign(D(x))].
    * `p_max` is the cap on p mentioned in Report Section 12. Default 1.0 keeps the
      report's clip(., 0, 1); pass e.g. 0.8 to enforce a stricter cap.
    * Accumulation stays on the GPU; the only host sync happens every I steps.
    """

    def __init__(
        self,
        batch_size: int,
        target: float = 0.6,
        interval: int = 4,
        kimg: float = 100.0,
        p_init: float = 0.0,
        p_max: float = 1.0,
        enabled: bool = True,
        device: str | torch.device = "cpu",
    ):
        self.batch_size = batch_size
        self.target = target
        self.interval = interval
        self.kimg = kimg
        self.p = float(p_init)
        self.p_max = float(p_max)
        self.enabled = enabled
        self.r_t = 0.0
        self._sum = torch.zeros((), device=device)
        self._n = 0
        self._calls = 0

    @property
    def step_size(self) -> float:
        return (self.batch_size * self.interval) / (self.kimg * 1000.0)

    @torch.no_grad()
    def accumulate(self, d_real_logits: torch.Tensor) -> None:
        if not self.enabled:
            return
        self._sum += torch.sign(d_real_logits).sum()
        self._n += d_real_logits.numel()

    @torch.no_grad()
    def step(self) -> None:
        """Call once per training iteration after `accumulate`."""
        if not self.enabled:
            return
        self._calls += 1
        if self._calls % self.interval != 0:
            return
        self.r_t = float(self._sum.item() / max(self._n, 1))
        sign = 1.0 if self.r_t > self.target else -1.0
        self.p = min(max(self.p + sign * self.step_size, 0.0), self.p_max)
        self._sum.zero_()
        self._n = 0
