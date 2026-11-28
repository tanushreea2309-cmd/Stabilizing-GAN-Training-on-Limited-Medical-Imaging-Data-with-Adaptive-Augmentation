import copy
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.augment import AdaptiveAugment, augment  # noqa: E402
from src.models import Discriminator, Generator  # noqa: E402
from src.train import ema_update, r1_penalty  # noqa: E402


def test_shapes():
    G, D = Generator(32), Discriminator()
    x = G(torch.randn(4, 32))
    assert x.shape == (4, 1, 64, 64) and x.abs().max() <= 1
    assert D(x).shape == (4,)


def test_augment_identity_at_p0_and_changes_at_p1():
    x = torch.rand(8, 1, 64, 64) * 2 - 1
    assert torch.equal(augment(x, 0.0), x)
    assert not torch.allclose(augment(x, 1.0), x)
    assert augment(x, 1.0).shape == x.shape


def test_augment_is_differentiable():
    x = (torch.rand(4, 1, 64, 64) * 2 - 1).requires_grad_(True)
    augment(x, 1.0).sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0


def test_ada_controller_moves_p_in_right_direction():
    ada = AdaptiveAugment(batch_size=64, target=0.6, interval=4, kimg=100)
    for _ in range(4):  # D very confident on reals -> r_t = 1 > tau -> p grows
        ada.accumulate(torch.ones(64)); ada.step()
    assert ada.r_t == 1.0
    assert ada.p == pytest.approx(64 * 4 / 100000)
    for _ in range(40):  # D unsure -> r_t = -1 < tau -> p shrinks, clipped at 0
        ada.accumulate(-torch.ones(64)); ada.step()
    assert ada.p == 0.0


def test_ada_cap_and_disabled():
    ada = AdaptiveAugment(64, kimg=0.256, p_max=0.5)  # step = 1.0 per update
    for _ in range(4):
        ada.accumulate(torch.ones(64)); ada.step()
    assert ada.p == 0.5
    off = AdaptiveAugment(64, enabled=False)
    off.accumulate(torch.ones(64)); off.step()
    assert off.p == 0.0


def test_spectral_norm_bounds_weight():
    D = Discriminator(use_sn=True)
    for _ in range(100):
        D(torch.randn(2, 1, 64, 64))  # power iterations
    W = D.convs[0].weight.detach().flatten(1)
    assert torch.linalg.matrix_norm(W, 2) <= 1.05


def test_r1_penalty_backward_through_augment():
    D = Discriminator()
    real = torch.rand(4, 1, 64, 64) * 2 - 1
    for p in (0.0, 0.7):
        pen = r1_penalty(D, real, p)
        pen.backward()
        assert pen.item() >= 0
        assert any(q.grad is not None and q.grad.abs().sum() > 0 for q in D.parameters())


def test_ema_moves_towards_generator():
    G = Generator(16); Ge = copy.deepcopy(G)
    with torch.no_grad():
        for p in G.parameters():
            p.add_(1.0)
    before = next(Ge.parameters()).clone()
    ema_update(Ge, G, step=10_000, beta=0.999)
    after = next(Ge.parameters())
    assert not torch.equal(before, after)
    assert torch.allclose(after, before + 0.001, atol=1e-5)


def test_short_training_run_without_fid(tmp_path):
    from src.train import get_args, train
    a = get_args(["--config", "improved", "--dataset", "synthetic", "--n_train", "250", "--max_n", "250",
                  "--iters", "40", "--log_every", "10", "--no_fid", "--device", "cpu",
                  "--batch_size", "16", "--r1_interval", "4", "--out_dir", str(tmp_path)])
    s = train(a)
    assert not s["diverged"]
    assert os.path.exists(tmp_path / "N250_improved_seed0" / "generator.pt")
