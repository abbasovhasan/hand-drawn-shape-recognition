"""Benchmark the 3-signal Hybrid Unknown-Shape (OOD) Guard on real test + 22 OOD classes.

Evaluates:
1. In-distribution recall on the 48 untouched real held-out test crops (must stay high).
2. In-distribution recall on 80 synthetic hand-drawn known shapes (20 per class).
3. Out-of-distribution rejection rate on 440 unknown hand-drawn shapes across 22 classes
   (trapezoid/trapesiya, right trapezoid, parallelogram, rhombus, long rectangle, pentagon,
   hexagon, star, heart, arrow, crescent, semicircle, zigzag, spiral, scribble, T/L shapes,
   figure-eight, flat ellipse, open square, house, asterisk).

Produces ``ood_benchmark.json`` and a crisp visual comparison strip ``ood_examples.png``.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shape_lab import LABELS, LABEL_NAMES  # noqa: E402
from shape_lab.dataset import read_csv, write_json  # noqa: E402
from shape_lab.inference import ModelPair  # noqa: E402
from shape_lab.preprocess import ImageInputError, prepare_shape  # noqa: E402
from shape_lab.sketch import KNOWN, UNKNOWN, render  # noqa: E402


def _eval_image(models: ModelPair, src: Path | Image.Image) -> tuple[bool, str, str, dict]:
    try:
        prepared = prepare_shape(src)
    except ImageInputError as err:
        return False, "rejected_preproc", str(err), {}
    preds = models.predict(prepared)
    ood = models.assess_ood(prepared, preds)
    reason = ood.reasons[0] if ood.reasons else "Passed geometry + cVAE + CNN feature checks"
    return ood.known, ood.label, reason, {
        "confidence": float(preds["real_only"].confidence),
        "recon": ood.signals.get("reconstruction", {}).get("value"),
        "feat_dist": ood.signals.get("feature_distance", {}).get("value"),
    }


def _render_examples(models: ModelPair, out_path: Path) -> None:
    rng = np.random.default_rng(2026)
    showcase = [
        ("square", "Known: Square", True),
        ("circle", "Known: Circle", True),
        ("trapezoid", "OOD: Trapezoid (Trapesiya)", False),
        ("star", "OOD: 5-Point Star", False),
        ("heart", "OOD: Heart", False),
        ("pentagon", "OOD: Pentagon", False),
    ]
    plt.rcParams.update({"font.size": 9, "text.color": "#172542"})
    fig, axes = plt.subplots(1, len(showcase), figsize=(10.5, 2.55), layout="constrained")
    for ax, (kind, title, expected_known) in zip(axes, showcase):
        img = render(kind, rng, size=320, rotation=0.05 if kind == "trapezoid" else None, photo=False)
        known, raw_label, reason, _ = _eval_image(models, img)
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        status = f"KNOWN: {LABEL_NAMES[raw_label]}" if known else f"UNKNOWN\n(raw CNN: {raw_label})"
        color = "#068272" if (known == expected_known) else "#bc4a24"
        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.2)
        ax.set_title(title, fontsize=8.5, fontweight="bold")
        ax.set_xlabel(status, fontsize=8, color=color, fontweight="bold")
    fig.suptitle("Hybrid Unknown-Shape Guard: accepts the 4 course shapes, rejects trapezoids & unseen shapes", fontsize=10)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "grid-pilot" / "prepared" / "0e479226e50d8364")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "ood")
    parser.add_argument("--per-class", type=int, default=20)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    models = ModelPair(args.bundle)
    originals = args.data.parent.parent / "originals"
    manifest = read_csv(args.data / "manifest.csv")
    test_rows = [r for r in manifest if r["split"] == "test"]

    # 1. Real held-out test crops (n=48)
    real_known, real_correct = 0, 0
    real_per_class = {label: {"total": 0, "accepted": 0, "correct": 0} for label in LABELS}
    for row in test_rows:
        known, pred_label, _, _ = _eval_image(models, originals / row["source"])
        lbl = row["label"]
        real_per_class[lbl]["total"] += 1
        if known:
            real_known += 1
            real_per_class[lbl]["accepted"] += 1
            if pred_label == lbl:
                real_correct += 1
                real_per_class[lbl]["correct"] += 1

    # 2. Synthetic hand-drawn known shapes (20 per class = 80)
    rng = np.random.default_rng(777)
    syn_known_ok, syn_known_total = 0, 0
    for kind in KNOWN:
        for i in range(args.per_class):
            known, _, _, _ = _eval_image(models, render(kind, rng, photo=(i % 2 == 0)))
            syn_known_total += 1
            if known:
                syn_known_ok += 1

    # 3. Unknown OOD shapes (22 classes x 20 = 440)
    ood_rejected, ood_total = 0, 0
    ood_by_kind = {}
    for kind in UNKNOWN:
        rej, n = 0, 0
        raw_preds = {}
        for i in range(args.per_class):
            known, raw_label, _, _ = _eval_image(models, render(kind, rng, photo=(i % 2 == 0)))
            n += 1
            ood_total += 1
            raw_preds[raw_label] = raw_preds.get(raw_label, 0) + 1
            if not known:
                rej += 1
                ood_rejected += 1
        ood_by_kind[kind] = {"rejected": rej, "total": n, "rejection_rate": rej / n, "raw_cnn_guesses": raw_preds}

    summary = {
        "real_test_total": len(test_rows),
        "real_test_accepted": real_known,
        "real_test_retention": real_known / len(test_rows),
        "real_test_accepted_and_correct": real_correct,
        "real_test_per_class": real_per_class,
        "synthetic_known_retention": syn_known_ok / syn_known_total,
        "ood_total": ood_total,
        "ood_rejected": ood_rejected,
        "ood_rejection_rate": ood_rejected / ood_total,
        "trapezoid_rejection_rate": ood_by_kind["trapezoid"]["rejection_rate"],
        "right_trapezoid_rejection_rate": ood_by_kind["right_trapezoid"]["rejection_rate"],
        "ood_by_kind": ood_by_kind,
    }
    write_json(args.output / "ood_benchmark.json", summary)
    _render_examples(models, args.output / "ood_examples.png")
    print(f"Real test retention: {real_known}/{len(test_rows)} ({summary['real_test_retention']:.1%})")
    print(f"Synthetic known retention: {syn_known_ok}/{syn_known_total} ({summary['synthetic_known_retention']:.1%})")
    print(f"OOD rejection (22 classes, n={ood_total}): {ood_rejected}/{ood_total} ({summary['ood_rejection_rate']:.1%})")
    print(f"Trapezoid rejection: {summary['trapezoid_rejection_rate']:.1%}, Right trapezoid: {summary['right_trapezoid_rejection_rate']:.1%}")


if __name__ == "__main__":
    main()
