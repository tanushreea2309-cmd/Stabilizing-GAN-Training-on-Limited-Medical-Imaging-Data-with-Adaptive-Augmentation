"""Generator and discriminator (64x64, single channel).

The architecture is IDENTICAL for the baseline and the improved model.
The only architectural switch is spectral normalization on the discriminator
(Report Section 8.3). The generator is never changed (Report Section 8.4), so
inference cost is the same by construction.

GroupNorm (not BatchNorm) is used in G so that the output of a sample does not
depend on the other samples in the batch, EMA weight averaging has no
running-statistics buffers to worry about, and single-image latency is
well defined.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


def _init_weights(m: nn.Module) -> None:
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class UpBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm = nn.GroupNorm(8, cout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return F.relu(self.norm(self.conv(x)))


class Generator(nn.Module):
    """z (B, z_dim) -> image (B, 1, 64, 64) in [-1, 1]."""

    def __init__(self, z_dim: int = 128, base: int = 32, img_channels: int = 1):
        super().__init__()
        self.z_dim = z_dim
        self.base = base
        self.fc = nn.Linear(z_dim, base * 16 * 4 * 4)
        self.fc_norm = nn.GroupNorm(8, base * 16)
        # 4 -> 8 -> 16 -> 32 -> 64
        self.blocks = nn.Sequential(
            UpBlock(base * 16, base * 8),
            UpBlock(base * 8, base * 4),
            UpBlock(base * 4, base * 2),
            UpBlock(base * 2, base),
        )
        self.to_img = nn.Conv2d(base, img_channels, 3, padding=1)
        self.apply(_init_weights)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z).view(z.size(0), self.base * 16, 4, 4)
        x = F.relu(self.fc_norm(x))
        x = self.blocks(x)
        return torch.tanh(self.to_img(x))


class Discriminator(nn.Module):
    """image (B, 1, 64, 64) -> raw logit (B,). No normalization layers, so the
    R1 penalty and spectral normalization behave as described in the report."""

    def __init__(self, base: int = 64, img_channels: int = 1, use_sn: bool = False):
        super().__init__()
        wrap = spectral_norm if use_sn else (lambda m: m)
        self.use_sn = use_sn
        # 64 -> 32 -> 16 -> 8 -> 4
        self.convs = nn.ModuleList(
            [
                wrap(nn.Conv2d(img_channels, base, 4, 2, 1)),
                wrap(nn.Conv2d(base, base * 2, 4, 2, 1)),
                wrap(nn.Conv2d(base * 2, base * 4, 4, 2, 1)),
                wrap(nn.Conv2d(base * 4, base * 8, 4, 2, 1)),
            ]
        )
        self.fc = wrap(nn.Linear(base * 8 * 4 * 4, 1))
        # initialise BEFORE spectral norm wrapping would be cleaner, but SN
        # re-normalizes the weight anyway, so this only affects the raw scale.
        for c in self.convs:
            _init_weights(c)
        _init_weights(self.fc)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c in self.convs:
            x = F.leaky_relu(c(x), 0.2)
        return self.fc(x.flatten(1)).squeeze(1)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
