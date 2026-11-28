"""Copy the generators the Gradio app should serve into checkpoints/.

    python scripts/export_checkpoints.py --n 500 --seed 0

Creates checkpoints/baseline_N500.pt and checkpoints/improved_N500.pt (plus a
small .json with the metrics shown in the app).
"""
import argparse
import json
import os
import shutil

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=500)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--results", default="results")
ap.add_argument("--out", default="checkpoints")
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)
for cfg in ("baseline", "improved"):
    run = f"N{a.n}_{cfg}_seed{a.seed}"
    src = os.path.join(a.results, run, "generator.pt")
    if not os.path.exists(src):
        raise SystemExit(f"Missing {src}. Train it first (see README).")
    dst = os.path.join(a.out, f"{cfg}_N{a.n}.pt")
    shutil.copy(src, dst)
    summ = json.load(open(os.path.join(a.results, run, "summary.json")))
    meta = {k: summ.get(k) for k in ("fid_final", "latency_ms_bs1", "latency_ms_bs64", "memorization_ratio",
                                      "diversity_ratio", "n_train", "config")}
    json.dump(meta, open(dst.replace(".pt", ".json"), "w"), indent=2)
    print("exported", dst)
