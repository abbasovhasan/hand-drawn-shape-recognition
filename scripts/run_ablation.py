"""Controlled scientific ablation (Option 4): synthetic ratios and cVAE loss/diversity tuning.

Uses the exact same sheet-grouped train/val/test split (224/48/48) and classifier seeds
(42, 43, 44) as the primary experiment. Test labels are untouched until each variant's
validation-selected checkpoints are frozen.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shape_lab import IMAGE_SIZE, LABELS, LABEL_NAMES  # noqa: E402
from shape_lab.dataset import read_csv, validate_prepared, write_csv, write_json  # noqa: E402
from shape_lab.models import ShapeCNN, ShapeCVAE  # noqa: E402
from shape_lab.train import _augment, _validation, load_images, read_checkpoint, save_checkpoint  # noqa: E402

SEEDS = (42, 43, 44)
STEPS = 400
VAL_INTERVAL = 40
BATCH_SIZE = 32
LR = 0.001
SPEC = {"rotation_degrees": 12, "translation_pixels": 2}


def _anisotropic_augment(images: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Mild training-only aspect-ratio and angle jitter for diverse cVAE training."""
    n = len(images)
    params = torch.rand((n, 6), generator=generator) * 2 - 1
    angle = params[:, 0] * np.deg2rad(8.0)
    sx = 1.0 + params[:, 1] * 0.12  # covers narrow ovals without smearing thin strokes
    sy = 1.0 + params[:, 2] * 0.12
    c, s = angle.cos(), angle.sin()
    tx = params[:, 3] * 2 * 1.0 / IMAGE_SIZE
    ty = params[:, 4] * 2 * 1.0 / IMAGE_SIZE
    transform = torch.stack((c * sx, -s * sy, tx, s * sx, c * sy, ty), dim=1).reshape(-1, 2, 3)
    grid = F.affine_grid(transform, images.shape, align_corners=False)
    warped = F.grid_sample(images, grid, align_corners=False)
    return (warped * (1.0 + params[:, 5, None, None, None] * 0.08)).clamp(0, 1)


def _soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    probs = logits.sigmoid()
    inter = (probs * targets).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + 1e-5
    return (1.0 - (2.0 * inter + 1e-5) / denom).mean()


def train_cvae_variant(
    train: tuple[torch.Tensor, torch.Tensor],
    out_dir: Path,
    *,
    name: str,
    kl_weight: float,
    epochs: int,
    use_dice: bool,
    aspect_augment: bool,
    device: str,
) -> ShapeCVAE:
    ckpt = out_dir / f"cvae_{name}.pt"
    model = ShapeCVAE().to(device)
    if ckpt.exists():
        model.load_state_dict(read_checkpoint(ckpt, device)["model"])
        return model.eval()
    torch.manual_seed(429)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    images, classes = train
    curve = []
    for epoch in range(1, epochs + 1):
        torch.manual_seed(429 + epoch)
        gen = torch.Generator().manual_seed(42900 + epoch)
        totals = np.zeros(3)
        model.train()
        for indices in torch.randperm(len(images)).split(BATCH_SIZE):
            batch_x = images[indices]
            if aspect_augment:
                batch_x = _anisotropic_augment(batch_x, gen)
            x, y = batch_x.to(device), classes[indices].to(device)
            logits, mean, log_var = model(x, y)
            recon = F.binary_cross_entropy_with_logits(logits, x, pos_weight=x.new_tensor(2.5))
            if use_dice:
                recon = recon + 0.35 * _soft_dice_loss(logits, x)
            kl = -0.5 * (1 + log_var - mean.square() - log_var.exp()).sum(dim=1).mean()
            loss = recon + kl_weight * min(1.0, epoch / 15) * kl
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals += np.array([loss.item(), recon.item(), kl.item()]) * len(indices)
        vals = (totals / len(images)).tolist()
        curve.append({"epoch": epoch, "loss": vals[0], "reconstruction": vals[1], "kl": vals[2]})
    write_csv(out_dir / f"cvae_{name}_curve.csv", ("epoch", "loss", "reconstruction", "kl"), curve)
    save_checkpoint(ckpt, {"model": model.state_dict(), "name": name})
    return model.eval()


def sample_filtered(model: ShapeCVAE, per_class: int, seed: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample class-conditioned crops and apply the contrast/coverage quality screen."""
    model.eval()
    rng = torch.Generator().manual_seed(seed)
    xs, ys = [], []
    with torch.inference_mode():
        for cls_idx in range(len(LABELS)):
            accepted = []
            attempts = 0
            while len(accepted) < per_class and attempts < 20:
                attempts += 1
                n = max(64, per_class * 2)
                codes = torch.randn((n, model.latent_size), generator=rng)
                decoded = model.decode(codes.to(device), torch.full((n,), cls_idx, device=device)).sigmoid()[:, 0].cpu()
                scaled = ((decoded - 0.08) / 0.92).clamp(0, 1)
                for img in scaled:
                    pixels = (img * 255).round().numpy().astype(np.uint8)
                    frac = float((pixels >= 53).mean())
                    if 0.020 <= frac <= 0.55 and pixels.max() >= 95:
                        accepted.append(torch.tensor(pixels, dtype=torch.float32) / 255.0)
                        if len(accepted) == per_class:
                            break
            if len(accepted) < per_class:
                # Fallback: top-contrast samples if a variant produces softer strokes
                codes = torch.randn((per_class * 4, model.latent_size), generator=rng)
                decoded = model.decode(codes.to(device), torch.full((per_class * 4,), cls_idx, device=device)).sigmoid()[:, 0].cpu()
                scaled = ((decoded - 0.08) / 0.92).clamp(0, 1)
                order = scaled.amax(dim=(1, 2)).argsort(descending=True)
                for i in order:
                    accepted.append(scaled[int(i)])
                    if len(accepted) >= per_class:
                        break
            xs.append(torch.stack(accepted[:per_class])[:, None])
            ys.append(torch.full((per_class,), cls_idx, dtype=torch.long))
    return torch.cat(xs), torch.cat(ys)


def train_and_eval_arm(
    train: tuple[torch.Tensor, torch.Tensor],
    val: tuple[torch.Tensor, torch.Tensor],
    test: tuple[torch.Tensor, torch.Tensor],
    device: str,
    save_dir: Path | None = None,
) -> dict:
    x_train, y_train = train
    x_test, y_test = test
    truth = y_test.numpy()
    by_seed = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = ShapeCNN().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        best_f1, best_state = -1.0, None
        for step in range(1, STEPS + 1):
            rng = torch.Generator().manual_seed(seed * 1_000_000 + step)
            idx = torch.randint(len(x_train), (BATCH_SIZE,), generator=rng)
            imgs = _augment(x_train[idx], rng, SPEC).to(device)
            tgts = y_train[idx].to(device)
            torch.manual_seed(seed * 100_000 + step)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(imgs), tgts)
            loss.backward()
            optimizer.step()
            if step % VAL_INTERVAL != 0 and step != STEPS:
                continue
            _, _, macro = _validation(model, val, device)
            if macro > best_f1:
                best_f1 = macro
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        model.eval()
        if save_dir is not None:
            save_checkpoint(save_dir / f"seed_{seed}.pt", {"model": best_state, "val_macro_f1": best_f1})
        with torch.inference_mode():
            logits = model(x_test.to(device)).cpu()
            preds = logits.argmax(1).numpy()
        prec, rec, f1s, _ = precision_recall_fscore_support(truth, preds, labels=range(len(LABELS)), zero_division=0)
        by_seed[str(seed)] = {
            "accuracy": float(accuracy_score(truth, preds)),
            "macro_f1": float(f1_score(truth, preds, labels=range(len(LABELS)), average="macro", zero_division=0)),
            "circle_recall": float(rec[LABELS.index("circle")]),
            "val_macro_f1": float(best_f1),
            "per_class_f1": {name: float(f1s[i]) for i, name in enumerate(LABELS)},
            "preds": preds.tolist(),
        }
    return {
        "by_seed": by_seed,
        "mean_accuracy": float(np.mean([v["accuracy"] for v in by_seed.values()])),
        "std_accuracy": float(np.std([v["accuracy"] for v in by_seed.values()])),
        "mean_macro_f1": float(np.mean([v["macro_f1"] for v in by_seed.values()])),
        "std_macro_f1": float(np.std([v["macro_f1"] for v in by_seed.values()])),
        "mean_circle_recall": float(np.mean([v["circle_recall"] for v in by_seed.values()])),
    }


def _plot_ablation(summary: dict, out_dir: Path, samples: dict[str, torch.Tensor]) -> None:
    plt.rcParams.update({"font.size": 10, "text.color": "#172542", "axes.labelcolor": "#172542"})

    # 1. Ratio sweep chart
    ratios = summary["ratio_sweep"]
    xs = [r["ratio"] for r in ratios]
    f1s = [r["mean_macro_f1"] for r in ratios]
    stds = [r["std_macro_f1"] for r in ratios]
    crec = [r["mean_circle_recall"] for r in ratios]

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.7), layout="constrained")
    axes[0].errorbar(xs, f1s, yerr=stds, marker="o", linewidth=2.2, capsize=4, color="#3158bd", label="Macro F1 (3 seeds)")
    axes[0].plot(xs, crec, marker="s", linestyle="--", linewidth=1.8, color="#bc4a24", label="Circle recall")
    axes[0].set(xlabel="Synthetic-to-real ratio (default cVAE)", ylabel="Held-out score",
                title="Effect of synthetic ratio on test performance", ylim=(0.72, 1.03), xticks=xs)
    axes[0].grid(alpha=0.2)
    axes[0].legend(frameon=False, loc="lower left")

    # 2. cVAE variant comparison chart
    variants = summary["cvae_variants"]
    short_labels = {
        "real_only": "Real only\n(0×)",
        "default_cvae_1x": "Default cVAE\n(1×)",
        "sharp_low_beta_1x": "Sharp+Dice\n(1×)",
        "aspect_diverse_1x": "Aspect-Div\n(1×)",
        "aspect_diverse_0.5x": "Aspect-Div\n(0.5×)",
    }
    names = [short_labels.get(v["id"], v["label"]) for v in variants]
    vf1 = [v["mean_macro_f1"] for v in variants]
    vcrec = [v["mean_circle_recall"] for v in variants]
    pos = np.arange(len(names))
    w = 0.36
    bars1 = axes[1].bar(pos - w / 2, vf1, width=w, color="#3158bd", label="Mean Macro F1")
    bars2 = axes[1].bar(pos + w / 2, vcrec, width=w, color="#068272", label="Circle Recall")
    for bars in (bars1, bars2):
        for bar in bars:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}",
                         ha="center", va="bottom", fontsize=8.0)
    axes[1].set(xticks=pos, xticklabels=names, ylabel="Held-out score",
                title="cVAE loss & diversity ablation (3 seeds)", ylim=(0.72, 1.11))
    axes[1].tick_params(axis="x", labelsize=8.5)
    axes[1].grid(axis="y", alpha=0.2)
    axes[1].legend(frameon=False, loc="upper center", ncol=2, fontsize=8.5)
    fig.savefig(out_dir / "ablation_comparison.png", dpi=170)
    plt.close(fig)

    # 3. Sample quality comparison strip (Default vs Sharp+Dice vs Aspect-Diverse)
    variant_keys = list(samples.keys())
    fig, axes = plt.subplots(len(variant_keys), 8, figsize=(9.2, 1.25 * len(variant_keys) + 0.5), layout="constrained")
    for r_idx, key in enumerate(variant_keys):
        imgs = samples[key]
        for c_idx in range(8):
            ax = axes[r_idx, c_idx]
            tile = 1.0 - imgs[c_idx, 0].numpy()
            ax.imshow(tile, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(LABEL_NAMES[LABELS[c_idx // 2]], fontsize=9)
            if c_idx == 0:
                ax.set_ylabel(key, fontsize=8.5, rotation=0, labelpad=58, va="center")
    fig.suptitle("Generated 32 × 32 samples across cVAE variants (2 per class)")
    fig.savefig(out_dir / "ablation_samples.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pilot-run", type=Path, default=ROOT / "runs" / "grid-pilot")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "ablation")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    print(f"Running Option 4 ablation on {device}...", flush=True)
    info, rows = validate_prepared(args.data)
    train = load_images(args.data, [r for r in rows if r["split"] == "train"])
    val = load_images(args.data, [r for r in rows if r["split"] == "val"])
    test = load_images(args.data, [r for r in rows if r["split"] == "test"])
    args.output.mkdir(parents=True, exist_ok=True)

    # Load frozen default cVAE and its human-accepted candidates
    default_cvae = ShapeCVAE().to(device)
    default_cvae.load_state_dict(read_checkpoint(args.pilot_run / "generator" / "cvae.pt", device)["model"])
    default_cvae.eval()
    accepted_rows = read_csv(args.pilot_run / "accepted.csv")
    by_class = {label: [r for r in accepted_rows if r["label"] == label] for label in LABELS}

    # --- Experiment A: Synthetic-to-Real Ratio Sweep (0x, 0.5x, 1.0x, 2.0x) ---
    ratio_results = []
    # 0.0x (Real only)
    res_0 = train_and_eval_arm(train, val, test, device)
    ratio_results.append({"ratio": 0.0, "synthetic_per_class": 0, "selection": "real only", **res_0})
    print(f"Ratio 0.0x: acc={res_0['mean_accuracy']:.3f} f1={res_0['mean_macro_f1']:.3f} circle_rec={res_0['mean_circle_recall']:.3f}", flush=True)

    # 0.5x (28/class from human-accepted set)
    rows_half = [row for label in LABELS for row in by_class[label][:28]]
    syn_half = load_images(args.pilot_run / "candidates", rows_half, "sha256")
    res_half = train_and_eval_arm((torch.cat((train[0], syn_half[0])), torch.cat((train[1], syn_half[1]))), val, test, device)
    ratio_results.append({"ratio": 0.5, "synthetic_per_class": 28, "selection": "human review (first 28/class)", **res_half})
    print(f"Ratio 0.5x: acc={res_half['mean_accuracy']:.3f} f1={res_half['mean_macro_f1']:.3f} circle_rec={res_half['mean_circle_recall']:.3f}", flush=True)

    # 1.0x (56/class from human-accepted set — canonical pilot arm)
    syn_1x = load_images(args.pilot_run / "candidates", accepted_rows, "sha256")
    res_1x = train_and_eval_arm((torch.cat((train[0], syn_1x[0])), torch.cat((train[1], syn_1x[1]))), val, test, device)
    ratio_results.append({"ratio": 1.0, "synthetic_per_class": 56, "selection": "human review (56/class)", **res_1x})
    print(f"Ratio 1.0x: acc={res_1x['mean_accuracy']:.3f} f1={res_1x['mean_macro_f1']:.3f} circle_rec={res_1x['mean_circle_recall']:.3f}", flush=True)

    # 2.0x (56 human-reviewed + 56 additional contrast-screened from same frozen cVAE)
    extra_2x = sample_filtered(default_cvae, 56, seed=9429, device=device)
    syn_2x_x = torch.cat((syn_1x[0], extra_2x[0]))
    syn_2x_y = torch.cat((syn_1x[1], extra_2x[1]))
    res_2x = train_and_eval_arm((torch.cat((train[0], syn_2x_x)), torch.cat((train[1], syn_2x_y))), val, test, device)
    ratio_results.append({"ratio": 2.0, "synthetic_per_class": 112, "selection": "56 human + 56 screened", **res_2x})
    print(f"Ratio 2.0x: acc={res_2x['mean_accuracy']:.3f} f1={res_2x['mean_macro_f1']:.3f} circle_rec={res_2x['mean_circle_recall']:.3f}", flush=True)

    # --- Experiment B: cVAE Sharpness & Aspect-Diversity Ablation (1.0x = 56/class) ---
    sharp_cvae = train_cvae_variant(
        train, args.output, name="sharp_low_beta", kl_weight=0.0004, epochs=100,
        use_dice=True, aspect_augment=False, device=device,
    )
    syn_sharp = sample_filtered(sharp_cvae, 56, seed=7101, device=device)
    res_sharp = train_and_eval_arm(
        (torch.cat((train[0], syn_sharp[0])), torch.cat((train[1], syn_sharp[1]))),
        val, test, device, save_dir=args.output / "sharp_low_beta",
    )
    print(f"Sharp Low-Beta cVAE (1x): acc={res_sharp['mean_accuracy']:.3f} f1={res_sharp['mean_macro_f1']:.3f} circle_rec={res_sharp['mean_circle_recall']:.3f}", flush=True)

    diverse_cvae = train_cvae_variant(
        train, args.output, name="aspect_diverse", kl_weight=0.0005, epochs=100,
        use_dice=True, aspect_augment=True, device=device,
    )
    syn_div = sample_filtered(diverse_cvae, 56, seed=7202, device=device)
    res_div = train_and_eval_arm(
        (torch.cat((train[0], syn_div[0])), torch.cat((train[1], syn_div[1]))),
        val, test, device, save_dir=args.output / "aspect_diverse",
    )
    print(f"Aspect-Diverse cVAE (1x): acc={res_div['mean_accuracy']:.3f} f1={res_div['mean_macro_f1']:.3f} circle_rec={res_div['mean_circle_recall']:.3f}", flush=True)

    # Also check 0.5x on Aspect-Diverse cVAE
    syn_div_half = sample_filtered(diverse_cvae, 28, seed=7203, device=device)
    res_div_half = train_and_eval_arm(
        (torch.cat((train[0], syn_div_half[0])), torch.cat((train[1], syn_div_half[1]))),
        val, test, device, save_dir=args.output / "aspect_diverse_half",
    )
    print(f"Aspect-Diverse cVAE (0.5x): acc={res_div_half['mean_accuracy']:.3f} f1={res_div_half['mean_macro_f1']:.3f} circle_rec={res_div_half['mean_circle_recall']:.3f}", flush=True)

    variants = [
        {"id": "real_only", "label": "Real only\n(0x)", "description": "Baseline CNN trained on 224 real crops", **res_0},
        {"id": "default_cvae_1x", "label": "Default cVAE\n(1x, β=1.5e-3)", "description": "Standard BCE cVAE, 60 epochs, no aspect aug", **res_1x},
        {"id": "sharp_low_beta_1x", "label": "Sharp+Dice\n(1x, β=4e-4)", "description": "BCE+Dice loss, low KL, 100 epochs", **res_sharp},
        {"id": "aspect_diverse_1x", "label": "Aspect-Diverse\n(1x, β=5e-4)", "description": "BCE+Dice + anisotropic oval/angle jitter", **res_div},
        {"id": "aspect_diverse_0.5x", "label": "Aspect-Diverse\n(0.5x)", "description": "Aspect-diverse cVAE at 0.5x ratio (28/class)", **res_div_half},
    ]

    summary = {
        "dataset_id": info["id"],
        "seeds": list(SEEDS),
        "test_size": sum(info["counts"]["test"].values()),
        "ratio_sweep": ratio_results,
        "cvae_variants": variants,
    }
    write_json(args.output / "ablation_summary.json", summary)
    csv_rows = []
    for r in ratio_results:
        csv_rows.append({
            "experiment": "ratio_sweep", "variant": f"default_{r['ratio']}x",
            "synthetic_per_class": r["synthetic_per_class"],
            "mean_accuracy": f"{r['mean_accuracy']:.4f}", "mean_macro_f1": f"{r['mean_macro_f1']:.4f}",
            "std_macro_f1": f"{r['std_macro_f1']:.4f}", "mean_circle_recall": f"{r['mean_circle_recall']:.4f}",
        })
    for v in variants[2:]:
        csv_rows.append({
            "experiment": "cvae_variant", "variant": v["id"],
            "synthetic_per_class": 28 if "0.5x" in v["id"] else 56,
            "mean_accuracy": f"{v['mean_accuracy']:.4f}", "mean_macro_f1": f"{v['mean_macro_f1']:.4f}",
            "std_macro_f1": f"{v['std_macro_f1']:.4f}", "mean_circle_recall": f"{v['mean_circle_recall']:.4f}",
        })
    write_csv(args.output / "ablation_summary.csv", tuple(csv_rows[0]), csv_rows)

    # Visual comparison samples (2 per class = 8 tiles per row)
    sample_strips = {}
    for label_text, tensor_pair in (
        ("Default cVAE", syn_1x),
        ("Sharp + Dice", syn_sharp),
        ("Aspect-Diverse", syn_div),
    ):
        picks = []
        for cls_idx in range(len(LABELS)):
            idx = (tensor_pair[1] == cls_idx).nonzero(as_tuple=True)[0][:2]
            picks.append(tensor_pair[0][idx])
        sample_strips[label_text] = torch.cat(picks)
    _plot_ablation(summary, args.output, sample_strips)
    print(f"Saved ablation summary and plots to {args.output}", flush=True)


if __name__ == "__main__":
    main()
