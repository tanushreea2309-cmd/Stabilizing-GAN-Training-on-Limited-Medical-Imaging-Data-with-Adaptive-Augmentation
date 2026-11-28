"""Aggregate every run in results/ into tables, figures and a hypothesis check
(H1-H5 from Report Table 3). Writes:
    results/summary.csv              one row per run
    results/report.md                tables + hypothesis verdicts
    results/figures/*.png            FID vs N, ablation, p & r_t, losses, samples
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_runs(res):
    rows = []
    for f in sorted(glob.glob(os.path.join(res, "N*_*_seed*", "summary.json"))):
        s = json.load(open(f))
        s["dir"] = os.path.dirname(f)
        rows.append(s)
    if not rows:
        sys.exit(f"No finished runs found under {res}/. Run scripts/run_all.py first.")
    return pd.DataFrame(rows)


def agg(df, col):
    g = df.groupby(["n_train", "config"])[col]
    return g.mean().unstack("config"), g.std().unstack("config")


def fig_fid_vs_n(df, out):
    m, s = agg(df, "fid_final")
    fig, ax = plt.subplots(figsize=(6, 4))
    for cfg, c in (("baseline", "tab:red"), ("improved", "tab:green")):
        if cfg in m:
            ax.errorbar(m.index, m[cfg], yerr=s[cfg].fillna(0), marker="o", label=cfg, color=c, capsize=3)
    ax.set_xscale("log"); ax.set_xticks(m.index); ax.set_xticklabels(m.index)
    ax.set_xlabel("training images N"); ax.set_ylabel("FID (lower is better)")
    ax.set_title("Baseline vs improved GAN"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def fig_ablation(df, out):
    m, _ = agg(df, "fid_final")
    order = [c for c in ["baseline", "ada", "sn", "r1", "ema", "improved"] if c in m]
    m[order].plot.bar(figsize=(8, 4), rot=0)
    plt.ylabel("FID"); plt.xlabel("training images N"); plt.title("Ablation: one component at a time")
    plt.grid(alpha=.3, axis="y"); plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()


def fig_ada_dynamics(df, out):
    d = df[(df.config == "improved")]
    if d.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for _, r in d[d.seed == d.seed.min()].sort_values("n_train").iterrows():
        log = pd.read_csv(os.path.join(r["dir"], "log.csv"))
        axes[0].plot(log["iter"], log["p"], label=f"N={r['n_train']}")
        axes[1].plot(log["iter"], log["r_t"].rolling(10, min_periods=1).mean(), label=f"N={r['n_train']}")
    axes[1].axhline(0.6, ls="--", c="k", lw=.8, label="target tau")
    axes[0].set_title("augmentation probability p (H3)"); axes[1].set_title("overfitting signal r_t")
    for a in axes: a.set_xlabel("iteration"); a.grid(alpha=.3); a.legend()
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def fig_losses(df, n, out):
    d = df[(df.n_train == n) & df.config.isin(["baseline", "improved"])]
    d = d[d.seed == d.seed.min()]
    if len(d) < 2:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for _, r in d.iterrows():
        log = pd.read_csv(os.path.join(r["dir"], "log.csv"))
        for ax, col in zip(axes, ("loss_D", "loss_G")):
            ax.plot(log["iter"], log[col].rolling(10, min_periods=1).mean(), label=r["config"], lw=1)
    for ax, t in zip(axes, ("discriminator loss", "generator loss")):
        ax.set_title(f"{t} (N={n})"); ax.set_xlabel("iteration"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def fig_fid_curves(df, n, out):
    d = df[(df.n_train == n) & df.config.isin(["baseline", "improved"])]
    d = d[d.seed == d.seed.min()]
    if len(d) < 2:
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for _, r in d.iterrows():
        log = pd.read_csv(os.path.join(r["dir"], "log.csv")).dropna(subset=["fid"])
        ax.plot(log["iter"], log["fid"], marker="o", ms=3, label=r["config"])
    ax.set_xlabel("iteration"); ax.set_ylabel("FID"); ax.set_title(f"FID during training (N={n})")
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def fig_samples(df, n, out):
    d = df[(df.n_train == n) & df.config.isin(["baseline", "improved"]) & (df.seed == df.seed.min())]
    if len(d) < 2:
        return
    ims, titles = [], []
    real = os.path.join(d.iloc[0]["dir"], "real_train.png")
    for p, t in ((real, f"real train (N={n})"),) + tuple(
        (os.path.join(r["dir"], "samples.png"), r["config"]) for _, r in d.sort_values("config").iterrows()
    ):
        if os.path.exists(p):
            ims.append(Image.open(p)); titles.append(t)
    fig, axes = plt.subplots(1, len(ims), figsize=(4 * len(ims), 4.2))
    for a, im, t in zip(np.atleast_1d(axes), ims, titles):
        a.imshow(im, cmap="gray"); a.set_title(t); a.axis("off")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def md_table(df, cols, fmt="{:.2f}"):
    out = df[cols].copy()
    for c in cols:
        if out[c].dtype.kind == "f":
            out[c] = out[c].map(lambda v: "-" if pd.isna(v) else fmt.format(v))
    head = "| " + " | ".join(map(str, out.columns)) + " |\n|" + "---|" * len(out.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in out.values) + "\n"


def hypotheses(df):
    """Mechanical, documented checks of H1-H5. Verdicts are only as good as the
    number of seeds you ran; with one seed treat them as indicative."""
    res = []
    m_fid, _ = agg(df, "fid_final")
    have = "baseline" in m_fid and "improved" in m_fid
    # H1
    if have:
        wins = (m_fid["improved"] < m_fid["baseline"])
        res.append(("H1", "Improved FID < baseline FID (same N)", bool(wins.all()),
                    "; ".join(f"N={n}: {m_fid.loc[n,'baseline']:.1f} -> {m_fid.loc[n,'improved']:.1f}" for n in m_fid.index)))
    # H2
    div = df[df.config.isin(["baseline", "improved"])].groupby("config")["diverged"].sum()
    ro, _ = agg(df, "loss_roughness_D")
    deg, _ = agg(df, "fid_degradation")
    if have:
        smoother = (ro["improved"] < ro["baseline"]).mean() if "improved" in ro else float("nan")
        ok = div.get("improved", 0) == 0 and smoother >= 0.5
        res.append(("H2", "Improved trains without divergence; D-loss smoother than baseline", bool(ok),
                    f"diverged runs: {dict(div)}; smoother D-loss in {smoother*100:.0f}% of N; "
                    f"mean FID degradation best->final baseline={deg['baseline'].mean():.1f}, improved={deg['improved'].mean():.1f}"))
    # H3
    d = df[df.config == "improved"]
    if not d.empty:
        early, late_std, peak = [], [], []
        for _, r in d.iterrows():
            log = pd.read_csv(os.path.join(r["dir"], "log.csv"))
            k = max(1, len(log) // 20)
            early.append(log["p"].iloc[:k].mean()); peak.append(log["p"].max())
            late_std.append(log["p"].iloc[-len(log) // 5:].std())
        ok = np.mean(early) < 0.1 and np.mean(peak) > 0.1
        res.append(("H3", "p starts near 0, rises with overfitting, then settles", bool(ok),
                    f"mean p over first 5% iters={np.mean(early):.3f}; mean peak p={np.mean(peak):.3f}; "
                    f"mean std of p over last 20%={np.mean(late_std):.3f} (small = settled)"))
    # H4
    lat = df.groupby("config")[["latency_ms_bs1", "latency_ms_bs64"]].mean()
    if "baseline" in lat.index and "improved" in lat.index:
        r1 = lat.loc["improved", "latency_ms_bs1"] / lat.loc["baseline", "latency_ms_bs1"]
        r64 = lat.loc["improved", "latency_ms_bs64"] / lat.loc["baseline", "latency_ms_bs64"]
        pg = df.groupby("config")["params_G"].first()
        res.append(("H4", "Inference latency ~ same (within 15%)", bool(abs(r1 - 1) < .15 and abs(r64 - 1) < .15),
                    f"improved/baseline latency ratio: bs1={r1:.2f}, bs64={r64:.2f}; generator params equal: "
                    f"{pg['baseline'] == pg['improved']}"))
    # H5
    if have and len(m_fid) >= 2:
        gap = (m_fid["baseline"] - m_fid["improved"]).sort_index(ascending=False)  # large N -> small N
        ok = bool(all(np.diff(gap.values) > 0))
        res.append(("H5", "Gap (baseline - improved FID) widens as N shrinks", ok,
                    "; ".join(f"N={n}: {g:.1f}" for n, g in gap.sort_index().items())))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    df = load_runs(a.results)
    fig_dir = os.path.join(a.results, "figures"); os.makedirs(fig_dir, exist_ok=True)
    df.drop(columns=["latency"], errors="ignore").to_csv(os.path.join(a.results, "summary.csv"), index=False)

    fig_fid_vs_n(df, f"{fig_dir}/fid_vs_n.png"); fig_ablation(df, f"{fig_dir}/ablation.png")
    fig_ada_dynamics(df, f"{fig_dir}/ada_dynamics.png")
    for n in sorted(df.n_train.unique()):
        fig_losses(df, n, f"{fig_dir}/losses_N{n}.png"); fig_fid_curves(df, n, f"{fig_dir}/fid_curve_N{n}.png")
        fig_samples(df, n, f"{fig_dir}/samples_N{n}.png")

    L = ["# Phase 3 results\n", f"{len(df)} runs, seeds: {[int(s) for s in sorted(df.seed.unique())]}\n"]
    m, s = agg(df, "fid_final")
    cols = [c for c in ["baseline", "ada", "sn", "r1", "ema", "improved"] if c in m]
    t = m[cols].round(2).astype(str)
    if df.seed.nunique() > 1:
        t = m[cols].round(2).astype(str) + " ± " + s[cols].round(2).astype(str)
    L += ["## Final FID (lower is better)\n", "| N | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1) + "\n"]
    L += [f"| {n} | " + " | ".join(t.loc[n, cols]) + " |\n" for n in t.index]
    L += ["\n## Per-run diagnostics\n",
          md_table(df.sort_values(["n_train", "config", "seed"]),
                   [c for c in ["n_train", "config", "seed", "fid_final", "fid_best", "fid_degradation",
                                "fid_train_subset_vs_ref", "diversity_ratio", "memorization_ratio",
                                "loss_roughness_D", "latency_ms_bs1", "latency_ms_bs64", "diverged"] if c in df]),
          "\n## Hypotheses (Report Table 3)\n", "| ID | Statement | Supported? | Evidence |\n|---|---|---|---|\n"]
    for hid, stmt, ok, ev in hypotheses(df):
        L.append(f"| {hid} | {stmt} | {'yes' if ok else 'NO'} | {ev} |\n")
    L.append("\nFigures are in `results/figures/`. `memorization_ratio` << 1 means generated images sit closer to "
             "the training set than unseen real images do (memorization risk, Report Section 12). "
             "`fid_train_subset_vs_ref` is the FID of the N real training images themselves, for context.\n")
    open(os.path.join(a.results, "report.md"), "w").write("".join(L))
    print("".join(L))


if __name__ == "__main__":
    main()
