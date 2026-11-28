"""Train ONE run: baseline GAN, the improved GAN, or a single-component ablation.

    python -m src.train --config baseline --n_train 500 --dataset pneumoniamnist
    python -m src.train --config improved --n_train 500 --dataset pneumoniamnist

Configurations (Report Table 4):
    baseline  plain GAN, no augmentation / SN / R1 / EMA
    improved  ADA + spectral norm + R1 + EMA
    ada | sn | r1 | ema   baseline + exactly one component
Everything else (seed, architecture, batch size, lr, iterations, data) is
identical across configurations so differences come from the modification.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.utils as vutils

from . import metrics as M
from .augment import AdaptiveAugment, augment
from .data import load_split
from .models import Discriminator, Generator, count_params

CONFIGS = {
    "baseline": dict(ada=False, sn=False, r1=False, ema=False),
    "improved": dict(ada=True, sn=True, r1=True, ema=True),
    "ada": dict(ada=True, sn=False, r1=False, ema=False),
    "sn": dict(ada=False, sn=True, r1=False, ema=False),
    "r1": dict(ada=False, sn=False, r1=True, ema=False),
    "ema": dict(ada=False, sn=False, r1=False, ema=True),
}


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", choices=list(CONFIGS), default="improved")
    p.add_argument("--dataset", default="pneumoniamnist",
                   help="pneumoniamnist | chestmnist | any MedMNIST 2D key | folder | synthetic")
    p.add_argument("--data_dir", default="data")
    p.add_argument("--label", type=int, default=None, help="optional class filter (single-label datasets)")
    p.add_argument("--n_train", type=int, default=500, help="size of the limited training subset")
    p.add_argument("--max_n", type=int, default=1000, help="largest N in the study (keeps reference pool fixed)")
    p.add_argument("--ref_size", type=int, default=4000, help="size of the FID reference pool")
    p.add_argument("--data_seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=10000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--z_dim", type=int, default=128)
    # ADA (Report 8.2)
    p.add_argument("--ada_target", type=float, default=0.6, help="tau")
    p.add_argument("--ada_interval", type=int, default=4, help="I")
    p.add_argument("--ada_kimg", type=float, default=100.0, help="K (thousand images for p: 0 -> 1)")
    p.add_argument("--p_max", type=float, default=1.0, help="cap on p (Section 12 mentions a cap)")
    # R1 (Report 8.3)
    p.add_argument("--r1_gamma", type=float, default=10.0)
    p.add_argument("--r1_interval", type=int, default=16)
    # EMA (Report 8.3)
    p.add_argument("--ema_beta", type=float, default=0.999)
    # evaluation
    p.add_argument("--eval_every", type=int, default=1000)
    p.add_argument("--fid_n_eval", type=int, default=2000, help="generated images for in-training FID")
    p.add_argument("--fid_n_final", type=int, default=4000, help="generated images for final FID")
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--no_fid", action="store_true", help="skip FID (smoke tests only)")
    p.add_argument("--out_dir", default="results")
    p.add_argument("--run_name", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def softplus_d_loss(d_real, d_fake):
    """L_D = E[f(-D(T(x)))] + E[f(D(T(G(z))))], f = softplus (Report 8.1)."""
    return F.softplus(-d_real).mean() + F.softplus(d_fake).mean()


def softplus_g_loss(d_fake):
    """L_G = E[f(-D(T(G(z))))] (non-saturating)."""
    return F.softplus(-d_fake).mean()


def r1_penalty(D, real, p):
    """(1/2)-less R1 term E||grad_x D(T_p(x))||^2 (Report 8.4: gradient w.r.t. x)."""
    real = real.detach().requires_grad_(True)
    out = D(augment(real, p))
    (grad,) = torch.autograd.grad(out.sum(), real, create_graph=True)
    return grad.pow(2).sum(dim=(1, 2, 3)).mean()


@torch.no_grad()
def ema_update(G_ema, G, step: int, beta: float):
    """theta_ema <- beta*theta_ema + (1-beta)*theta, with a warm-up so the EMA
    is not dominated by the random initial weights in short runs."""
    b = min(beta, (1 + step) / (10 + step))
    for pe, p in zip(G_ema.parameters(), G.parameters()):
        pe.lerp_(p, 1.0 - b)


def _ref_stats(split, cfg_key, device, cache_dir=".cache"):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"fid_ref_{cfg_key}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["mu"], z["sigma"]
    feats = M.inception_features(split.reference, device)
    mu, sigma = M.feature_stats(feats)
    np.savez(path, mu=mu, sigma=sigma)
    return mu, sigma


def compute_fid(G, n, ref, device, z_dim, seed=1234):
    x = M.generate(G, n, device, z_dim, seed=seed)
    mu, sigma = M.feature_stats(M.inception_features(x, device))
    return M.fid_from_stats(mu, sigma, *ref)


def train(args) -> dict:
    flags = CONFIGS[args.config]
    device = torch.device(args.device)
    run_name = args.run_name or f"N{args.n_train}_{args.config}_seed{args.seed}"
    run_dir = os.path.join(args.out_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    split = load_split(args.dataset, args.n_train, args.ref_size, args.data_dir,
                       args.data_seed, args.label, max_n=max(args.max_n, args.n_train))
    real_all = split.train.to(device)
    N = len(real_all)

    ref = None
    if not args.no_fid:
        key = f"{args.dataset}_{args.label}_{args.data_seed}_{split.info['ref_size']}_{split.info['total']}"
        ref = _ref_stats(split, key, device)

    # ---- models (same init for every config under the same seed) ------------
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    G = Generator(args.z_dim).to(device)
    D = Discriminator(use_sn=flags["sn"]).to(device)
    G_ema = copy.deepcopy(G).eval().requires_grad_(False) if flags["ema"] else None
    opt_g = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))
    ada = AdaptiveAugment(args.batch_size, args.ada_target, args.ada_interval, args.ada_kimg,
                          p_init=0.0, p_max=args.p_max, enabled=flags["ada"], device=device)

    # identical data order / noise stream regardless of config-specific RNG use
    torch.manual_seed(args.seed + 1)
    sampler_G = G_ema if flags["ema"] else G

    cfg = dict(vars(args), flags=flags, run_name=run_name, data=split.info,
               params_G=count_params(G), params_D=count_params(D))
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    log_path = os.path.join(run_dir, "log.csv")
    fields = ["iter", "loss_D", "loss_G", "d_real", "d_fake", "p", "r_t", "fid", "sec"]
    logf = open(log_path, "w", newline="")
    log = csv.DictWriter(logf, fieldnames=fields)
    log.writeheader()

    B = args.batch_size
    perm, ptr = torch.randperm(N, device=device), 0
    t0 = time.time()
    fid_hist, diverged = [], False
    last_fid = float("nan")

    for it in range(1, args.iters + 1):
        if ptr + B > N:
            perm, ptr = torch.randperm(N, device=device), 0
        real = real_all[perm[ptr : ptr + B]]
        ptr += B
        p = ada.p if flags["ada"] else 0.0

        # ---------------- discriminator step ----------------
        z = torch.randn(B, args.z_dim, device=device)
        with torch.no_grad():
            fake = G(z)
        d_real = D(augment(real, p))
        d_fake = D(augment(fake, p))
        loss_d = softplus_d_loss(d_real, d_fake)
        if flags["r1"] and it % args.r1_interval == 0:
            # lazy regularization: scale by the interval to keep the expected strength
            loss_d = loss_d + (args.r1_gamma / 2) * r1_penalty(D, real, p) * args.r1_interval
        opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        opt_d.step()
        ada.accumulate(d_real.detach())
        ada.step()

        # ---------------- generator step ----------------
        z = torch.randn(B, args.z_dim, device=device)
        d_gen = D(augment(G(z), p))
        loss_g = softplus_g_loss(d_gen)
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        opt_g.step()
        if flags["ema"]:
            ema_update(G_ema, G, it, args.ema_beta)

        # ---------------- logging ----------------
        if it % args.log_every == 0 or it == args.iters:
            ld, lg = loss_d.item(), loss_g.item()
            if not (np.isfinite(ld) and np.isfinite(lg)):
                diverged = True
            row = dict(iter=it, loss_D=ld, loss_G=lg, d_real=d_real.mean().item(),
                       d_fake=d_fake.mean().item(), p=ada.p if flags["ada"] else 0.0,
                       r_t=ada.r_t, fid="", sec=time.time() - t0)
            if ref is not None and (it % args.eval_every == 0) and it != args.iters:
                last_fid = compute_fid(sampler_G, args.fid_n_eval, ref, device, args.z_dim)
                row["fid"] = last_fid
                fid_hist.append((it, last_fid))
            log.writerow(row)
            logf.flush()
            if it % (args.log_every * 50) == 0:
                print(f"[{run_name}] it {it}/{args.iters} lossD {ld:.3f} lossG {lg:.3f} "
                      f"p {row['p']:.3f} r_t {ada.r_t:.2f} fid {last_fid:.1f}", flush=True)
            if diverged:
                print(f"[{run_name}] diverged (non-finite loss) at iter {it}; stopping.")
                break
    train_sec = time.time() - t0

    # ---------------- final evaluation ----------------
    summary = dict(run_name=run_name, config=args.config, n_train=N, seed=args.seed,
                   iters_done=it, diverged=diverged, train_seconds=train_sec,
                   params_G=count_params(G), params_D=count_params(D))
    if not diverged:
        gen = M.generate(sampler_G, 1000, device, args.z_dim, seed=99)
        summary["diversity_generated"] = M.diversity(gen)
        summary["diversity_real"] = M.diversity(split.reference[:1000])
        summary["diversity_ratio"] = summary["diversity_generated"] / max(summary["diversity_real"], 1e-8)
        summary.update(M.memorization_report(gen, split.train, split.reference))
        if ref is not None:
            summary["fid_final"] = compute_fid(sampler_G, args.fid_n_final, ref, device, args.z_dim)
            fid_hist.append((args.iters, summary["fid_final"]))
            # context: FID of the N real training images themselves (the "floor"
            # a perfect memorizer would reach; high for tiny N because of the
            # low-rank covariance estimate)
            mu, sg = M.feature_stats(M.inception_features(split.train, device))
            summary["fid_train_subset_vs_ref"] = M.fid_from_stats(mu, sg, *ref)
        summary["loss_roughness_D"] = M.loss_roughness(np.array(_col(log_path, "loss_D")))
        summary["loss_roughness_G"] = M.loss_roughness(np.array(_col(log_path, "loss_G")))
    if fid_hist:
        fids = [f for _, f in fid_hist]
        summary["fid_best"] = float(np.min(fids))
        summary["fid_best_iter"] = int(fid_hist[int(np.argmin(fids))][0])
        if "fid_final" in summary:
            summary["fid_degradation"] = summary["fid_final"] - summary["fid_best"]

    # latency: same generator architecture, report on the active device and CPU
    lat = {str(device): M.measure_latency(sampler_G, device, args.z_dim)}
    if device.type != "cpu":
        lat["cpu"] = M.measure_latency(copy.deepcopy(sampler_G).cpu(), "cpu", args.z_dim, reps=30)
    summary["latency"] = lat
    summary["latency_ms_bs1"] = lat[str(device)]["bs1"]["mean_ms_per_image"]
    summary["latency_ms_bs64"] = lat[str(device)]["bs64"]["mean_ms_per_image"]
    logf.close()

    # ---------------- artefacts ----------------
    if not diverged:
        grid = M.generate(sampler_G, 64, device, args.z_dim, seed=7)
        vutils.save_image((grid + 1) / 2, os.path.join(run_dir, "samples.png"), nrow=8, padding=2)
        vutils.save_image((split.train[:64] + 1) / 2, os.path.join(run_dir, "real_train.png"), nrow=8, padding=2)
        _save_nn_figure(gen[:16], split.train, os.path.join(run_dir, "nearest_neighbours.png"))
    torch.save(
        dict(state_dict={k: v.cpu() for k, v in sampler_G.state_dict().items()},
             z_dim=args.z_dim, base=G.base,
             meta=dict(config=args.config, n_train=N, dataset=args.dataset, seed=args.seed,
                       fid=summary.get("fid_final"), latency_ms_bs1=summary["latency_ms_bs1"],
                       latency_ms_bs64=summary["latency_ms_bs64"], diverged=diverged,
                       iters=args.iters)),
        os.path.join(run_dir, "generator.pt"),
    )
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{run_name}] done in {train_sec/60:.1f} min  FID={summary.get('fid_final', float('nan')):.2f}  "
          f"latency={summary['latency_ms_bs1']:.3f} ms/img (bs1)")
    return summary


def _col(path, name):
    with open(path) as f:
        return [float(r[name]) for r in csv.DictReader(f)]


def _save_nn_figure(gen, train, path):
    """Row 1: generated images, row 2: their nearest training image (Section 12)."""
    _, idx = M.nearest_neighbour(gen, train)
    top = (gen + 1) / 2
    bottom = (train[idx] + 1) / 2
    vutils.save_image(torch.cat([top, bottom]), path, nrow=len(gen), padding=2)


if __name__ == "__main__":
    train(get_args())
