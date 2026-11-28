"""Run the full Phase 3 experiment grid (Report Table 4):
    sizes  x  configs  x  seeds
Skips runs that already have a summary.json, so it can be re-started safely.

    python scripts/run_all.py                      # 3 sizes x 6 configs x seed 0
    python scripts/run_all.py --seeds 0 1 2        # recommended for error bars
    python scripts/run_all.py --sizes 500 --configs baseline improved --iters 2000   # quick look
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.train import CONFIGS, get_args, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[250, 500, 1000])
    ap.add_argument("--configs", nargs="+", default=["baseline", "improved", "ada", "sn", "r1", "ema"],
                    choices=list(CONFIGS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out_dir", default="results")
    known, rest = ap.parse_known_args()  # everything else is forwarded to src.train

    for seed in known.seeds:
        for n in known.sizes:
            for cfg in known.configs:
                name = f"N{n}_{cfg}_seed{seed}"
                if os.path.exists(os.path.join(known.out_dir, name, "summary.json")):
                    print(f"skip {name} (done)")
                    continue
                args = get_args(["--config", cfg, "--n_train", str(n), "--seed", str(seed),
                                 "--max_n", str(max(known.sizes)), "--out_dir", known.out_dir] + rest)
                train(args)


if __name__ == "__main__":
    main()
