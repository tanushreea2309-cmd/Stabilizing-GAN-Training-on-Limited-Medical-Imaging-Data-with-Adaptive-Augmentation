"""Phase 4: Gradio demo - synthetic chest X-ray generator.

Online  :  python app/app.py --share          (public gradio.live link)
Offline :  python app/app.py --offline        (local checkpoint, no internet needed)

The user picks a model, the number of images and a random seed; the app returns
the generated images with the model's FID (measured in Phase 3) and latency
(measured live for this request, and in Phase 3).
"""
import argparse
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt_dir", default=os.path.join(ROOT, "checkpoints"))
ap.add_argument("--share", action="store_true", help="create a public share link (online mode)")
ap.add_argument("--offline", action="store_true", help="disable all network use (local checkpoint only)")
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=7860)
ap.add_argument("--device", default="cpu", help="cpu is fine: the generator is tiny")
args, _ = ap.parse_known_args()

if args.offline:
    # Nothing in this app needs the network. These variables make sure no
    # library tries to phone home.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", GRADIO_ANALYTICS_ENABLED="False")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402

from src.inference import generate_uint8, list_checkpoints, load_generator, to_pil, zip_images  # noqa: E402

DISCLAIMER = (
    "**Synthetic images - not for diagnosis.** These X-ray-like images are produced by a GAN "
    "trained on a small public dataset. They are not real patients and must not be used for "
    "clinical decisions. Intended use: enlarging small or class-imbalanced training sets for "
    "research and sharing data without releasing real scans (after a memorization check)."
)

_cache = {}


def get_model(name):
    paths = list_checkpoints(args.ckpt_dir)
    if name not in paths:
        raise gr.Error(f"Checkpoint '{name}' not found in {args.ckpt_dir}.")
    if name not in _cache:
        _cache[name] = load_generator(paths[name], args.device)
    return _cache[name]


def fmt_meta(name, meta, live_ms):
    fid = meta.get("fid_final", meta.get("fid"))
    lat = meta.get("latency_ms_bs1")
    rows = [f"| Model | `{name}` |", "|---|---|"]
    rows.append(f"| Training images (N) | {meta.get('n_train', '?')} |")
    rows.append(f"| FID on reference pool (Phase 3, lower is better) | {fid:.2f} |" if fid else "| FID | n/a |")
    rows.append(f"| Latency, Phase 3 (ms/image, batch 1) | {lat:.3f} |" if lat else "| Latency (Phase 3) | n/a |")
    rows.append(f"| Latency, this request (ms/image on {args.device}) | {live_ms:.3f} |")
    mr = meta.get("memorization_ratio")
    if mr:
        rows.append(f"| Memorization ratio (1 = like unseen data, << 1 = copies) | {mr:.2f} |")
    return "\n".join(rows)


def generate(name, n, seed):
    G, z_dim, meta = get_model(name)
    imgs, ms = generate_uint8(G, z_dim, int(n), int(seed), args.device)
    gallery = [(to_pil(a), f"#{i}") for i, a in enumerate(imgs)]
    zpath = os.path.join(tempfile.mkdtemp(), "synthetic_xrays.zip")
    zip_images(imgs, zpath)
    return gallery, fmt_meta(name, meta, ms), zpath


def compare(n, seed, size):
    names = [f"baseline_N{size}", f"improved_N{size}"]
    out = []
    for nm in names:
        G, z_dim, meta = get_model(nm)
        imgs, ms = generate_uint8(G, z_dim, int(n), int(seed), args.device)
        out += [[(to_pil(a), f"#{i}") for i, a in enumerate(imgs)], fmt_meta(nm, meta, ms)]
    return out


def build():
    names = list(list_checkpoints(args.ckpt_dir))
    with gr.Blocks(title="Synthetic chest X-ray generator") as demo:
        gr.Markdown("# Synthetic chest X-ray generator\n"
                    "GAN with adaptive discriminator augmentation, spectral norm, R1 and EMA, "
                    "trained on a small subset of MedMNIST.")
        gr.Markdown(DISCLAIMER)
        mode = "OFFLINE (local checkpoint, no internet)" if args.offline else "ONLINE"
        gr.Markdown(f"_Mode: {mode}_")
        if not names:
            gr.Markdown(f"### No checkpoints found in `{args.ckpt_dir}`\n"
                        "Train the models and export them first:\n"
                        "```\npython scripts/run_all.py --sizes 500 --configs baseline improved\n"
                        "python scripts/export_checkpoints.py --n 500\n```")
            return demo
        default = next((n for n in names if n.startswith("improved")), names[0])
        with gr.Tab("Generate"):
            with gr.Row():
                with gr.Column(scale=1):
                    model = gr.Dropdown(names, value=default, label="Model")
                    n = gr.Slider(1, 64, value=16, step=1, label="Number of images")
                    seed = gr.Number(value=42, precision=0, label="Random seed")
                    btn = gr.Button("Generate", variant="primary")
                    info = gr.Markdown()
                    zfile = gr.File(label="Download all as ZIP")
                with gr.Column(scale=2):
                    gal = gr.Gallery(label="Generated (synthetic) images", columns=4, height=560)
            btn.click(generate, [model, n, seed], [gal, info, zfile])
        sizes = sorted({nm.split("_N")[-1] for nm in names if nm.startswith(("baseline_N", "improved_N"))})
        pairs = [s for s in sizes if f"baseline_N{s}" in names and f"improved_N{s}" in names]
        if pairs:
            with gr.Tab("Compare baseline vs improved"):
                with gr.Row():
                    size = gr.Dropdown(pairs, value=pairs[0], label="Training-set size N")
                    n2 = gr.Slider(1, 32, value=8, step=1, label="Number of images")
                    seed2 = gr.Number(value=42, precision=0, label="Same random seed for both")
                    btn2 = gr.Button("Compare", variant="primary")
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### Baseline GAN")
                        g1 = gr.Gallery(columns=4, height=380); i1 = gr.Markdown()
                    with gr.Column():
                        gr.Markdown("### Improved GAN")
                        g2 = gr.Gallery(columns=4, height=380); i2 = gr.Markdown()
                btn2.click(compare, [n2, seed2, size], [g1, i1, g2, i2])
        with gr.Tab("About"):
            gr.Markdown(
                "**Method.** Adaptive discriminator augmentation (probability p tuned from "
                "r_t = E[sign D(x)] towards 0.6), spectral normalization, lazy R1 (gamma=10, every 16 steps) "
                "and an EMA copy of the generator (beta=0.999). The generator architecture is unchanged, "
                "so inference cost equals the baseline.\n\n"
                "**Metrics shown.** FID is measured against a held-out reference pool with Inception features "
                "(noisy for small samples and greyscale images). Memorization ratio compares the distance of "
                "generated images to the training set against that of unseen real images.\n\n" + DISCLAIMER)
    return demo


if __name__ == "__main__":
    build().launch(server_name=args.host, server_port=args.port, share=args.share and not args.offline)
