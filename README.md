# Stabilizing GAN Training on Limited Medical Imaging Data with Adaptive Augmentation

Phase 3 (implementation and benchmarking) and Phase 4 (real-world demo) of the
architecture assignment. The architecture studied is the **GAN**; the limitation
tackled is **unstable training and discriminator overfitting when only a few hundred
medical images are available**. Phases 1 and 2 (comparative study and proposal) are in
the accompanying report (`docs/Phase1_and_2_Report.docx`); section numbers below refer to it.

**Modification (Report Section 8).** Adaptive discriminator augmentation (ADA) plus spectral
normalization, lazy R1 regularization and an EMA copy of the generator. The generator
architecture is untouched, so inference cost should equal the baseline.

## Repository layout

```
src/models.py       generator / discriminator (identical for all runs; SN is the only switch)
src/augment.py      differentiable augmentation T_p and the adaptive-p controller (8.1, 8.2)
src/train.py        one training run: baseline | improved | ada | sn | r1 | ema   (8, 10)
src/data.py         MedMNIST / image-folder loader, nested limited-data subsets (10)
src/metrics.py      FID, latency, loss roughness, diversity, memorization check (10, 12)
src/inference.py    helpers for the demo
scripts/run_all.py  full experiment grid (sizes x configs x seeds), resumable
scripts/analyze.py  tables, figures and H1-H5 verdicts -> results/report.md
scripts/export_checkpoints.py   copy generators into checkpoints/ for the app
app/app.py          Phase 4 Gradio demo (online and offline modes)
notebooks/run_on_colab.ipynb    one-click GPU run
tests/test_core.py  unit tests
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests        # about 2 min on CPU
```

## Phase 3: train and benchmark

Dataset: **PneumoniaMNIST at 64x64** (chest X-rays, downloaded automatically by `medmnist`).
For your own images use `--dataset folder --data_dir path/to/images`.

Data protocol: all images are pooled and shuffled once; 4000 form a fixed **FID reference pool**;
training subsets of **N = 250 / 500 / 1000** are nested and drawn from the remaining images, so
the reference never overlaps training data and is the same for every run.

```bash
# one run
python -m src.train --config baseline --n_train 500
python -m src.train --config improved --n_train 500

# full grid: 3 sizes x 6 configs (baseline, improved, ADA, SN, R1, EMA); use 3 seeds for error bars
python scripts/run_all.py --seeds 0 1 2

# aggregate -> results/summary.csv, results/report.md, results/figures/*.png
python scripts/analyze.py
```

Everything except the listed component is identical between runs (seed, init, architecture, batch
size 64, Adam lr 2e-4, iterations, data). Defaults: ADA tau=0.6, I=4, K=100; R1 gamma=10 every 16
steps; EMA beta=0.999; 10,000 iterations (`--iters`).

### Metrics logged (per run, in `results/<run>/`)

| Metric | Where | Purpose |
|---|---|---|
| FID (final, best, during training) | `summary.json`, `log.csv` | quality (H1, H5) |
| FID degradation (final minus best) | `summary.json` | late-training collapse (H2) |
| Roughness of D and G loss curves, divergence flag | `summary.json` | stability (H2) |
| p and r_t over time | `log.csv`, `figures/ada_dynamics.png` | ADA behaviour (H3) |
| Latency, ms/image at batch 1 and 64, GPU and CPU; parameter counts | `summary.json` | cost (H4) |
| Diversity ratio, nearest-neighbour memorization ratio, NN image grid | `summary.json`, `nearest_neighbours.png` | mode collapse and memorization risks (Section 12) |
| FID of the N real training images vs reference | `summary.json` | context for how low FID can go at small N |

`scripts/analyze.py` also tests H1-H5 mechanically and writes the verdicts with evidence.

### Results

> Not yet filled in. After running the grid, paste the tables from `results/report.md` here and
> embed `results/figures/fid_vs_n.png`, `ablation.png`, `ada_dynamics.png`, `samples_N500.png`.
> Do not report numbers produced with `--dataset synthetic` or `--no_fid`; those are smoke tests.

## Phase 4: real-world use case

**Use case:** synthetic chest X-rays for small or class-imbalanced datasets (e.g. enlarging the
minority class for a classifier), and sharing data without releasing real scans (after the
memorization check).

```bash
python scripts/export_checkpoints.py --n 500      # puts baseline_N500.pt / improved_N500.pt in checkpoints/
python app/app.py                                 # local
python app/app.py --share                         # online: public gradio.live link
python app/app.py --offline                       # offline: local checkpoint, no network
```

The app lets you choose the model, number of images and seed, shows the model's FID and latency,
offers a side-by-side baseline vs improved tab, and downloads the images as a ZIP. It carries a
visible "synthetic, not for diagnosis" notice. To host permanently, create a Hugging Face Space
(Gradio SDK), upload the repo plus `checkpoints/`, and set `app_file: app/app.py`.

## Limitations (Report Section 12)

- 64x64 greyscale images; results do not transfer to full-resolution clinical imaging.
- FID with Inception features is noisy for small samples and unsuitable as a clinical quality
  measure; use several seeds and read it together with the diagnostics above.
- Horizontal flip is used as augmentation; this is not appropriate if left/right anatomy matters.
- Small training sets can be memorized; check `memorization_ratio` and `nearest_neighbours.png`.
- Generated images are research material, not for diagnosis.

## Implementation notes

- r_t is computed from the discriminator logits on the augmented real batch (as in Karras et al.,
  2020); identical to E[sign D(x)] while p = 0.
- The generator uses GroupNorm so outputs do not depend on batch composition and EMA has no
  running statistics.
- FID uses `pytorch-fid` Inception weights with a self-contained Frechet distance.
- `--p_max` caps p (default 1.0, i.e. the plain clip to [0, 1]).

## License
MIT
