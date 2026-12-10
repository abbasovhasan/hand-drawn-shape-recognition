"""Assemble the complete 5-folder Google Drive submission package + ZIP archive."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def copy_items(destination: Path, *sources: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for source in sources:
        if not source.exists():
            continue
        target = destination / source.name
        if source.is_dir():
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "secrets.toml"))
        else:
            shutil.copyfile(source, target)


def build_package(
    destination: Path,
    archive: Path,
    *,
    report: Path,
    deck: Path,
    slides_pdf: Path,
) -> None:
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)

    data = ROOT / "data" / "grid-pilot"
    audit = ROOT / "data" / "grid-audit"
    prepared = ROOT / (audit / "prepared-path.txt").read_text(encoding="utf-8").strip()
    run = ROOT / "runs" / "grid-pilot"
    ablation = ROOT / "runs" / "ablation"
    yolo = ROOT / "runs" / "yolo"
    ood = ROOT / "runs" / "ood"
    summary = json.loads((prepared / "dataset.json").read_text(encoding="utf-8"))
    reviewed = json.loads((data / "grid-pilot.json").read_text(encoding="utf-8"))

    # --- 01 Dataset ---
    ds = destination / "01 Dataset"
    copy_items(
        ds,
        ROOT / "data" / "drive-grids",
        data / "originals",
        data / "photo-provenance.csv",
        data / "reviewed-sheet-allocation.csv",
        data / "source-photo-audit.csv",
        data / "Drive photo audit.md",
        data / "grid-pilot.json",
        audit / "inspection.json",
        audit / "near-duplicate-review.json",
        ROOT / "data" / "yolo-shapes" / "yolo_dataset_summary.json",
    )
    copy_items(ds / "prepared", prepared / "manifest.csv", prepared / "dataset.json", prepared / "crops")
    with (ds / "split-counts.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "circle", "square", "triangle", "plus", "total", "sheets"])
        for split in ("train", "val", "test"):
            c = summary["counts"][split]
            w.writerow([split, *c.values(), sum(c.values()), reviewed["sheets_per_split"][split]])
    (ds / "Capture and label notes.md").write_text(
        "# Dataset & Capture Notes (Hasan Abbasov)\n\n"
        "- **Original camera files:** 58 HEIC photographs of hand-drawn 4×5 A4 grids (`drive-grids/`), well within the 400-photo cap.\n"
        "- **Reviewed single-symbol split:** 320 visually reviewed crops across 24 distinct physical sheets — "
        "224 train (16 sheets), 48 validation (4 sheets), 48 test (4 sheets), 80 per class. Zero physical sheets cross splits.\n"
        "- **YOLO multi-shape split:** Tight ink bounding boxes extracted inside all 47 portrait sheets "
        "(39 train / 4 val / 4 test, strictly preserving the same 4 val & 4 test sheets) plus 260 train-only free-form blank-paper pages.\n"
        "- **Methodological note:** All 58 grid sheets come from one continuous 6-minute capture session (2026-11-25 06:01–06:07). "
        "Original photos remain strictly inside this private submission package and are excluded from Git.\n",
        encoding="utf-8",
    )

    # --- 02 Model training ---
    tr = destination / "02 Model training"
    copy_items(
        tr,
        ROOT / "shape_lab",
        ROOT / "notebooks",
        ROOT / "docs",
        ROOT / "requirements.txt",
        ROOT / "requirements-train.txt",
        ROOT / "requirements-report.txt",
        ROOT / "data" / "team-contributions.json",
        run / "config.json",
        run / "accepted.csv",
        run / "augmentation.json",
    )
    copy_items(
        tr / "scripts",
        ROOT / "scripts" / "crop_grid_photos.py",
        ROOT / "scripts" / "run_ablation.py",
        ROOT / "scripts" / "prepare_yolo_dataset.py",
        ROOT / "scripts" / "train_yolo.py",
        ROOT / "scripts" / "benchmark_ood.py",
        ROOT / "scripts" / "build_final_report.py",
        ROOT / "scripts" / "build_final_deck.py",
    )
    copy_items(tr / "generator", run / "generator" / "cvae.pt", run / "generator" / "curve.csv")
    copy_items(tr / "candidates", run / "candidates" / "review.csv", run / "candidates" / "contact", run / "candidates" / "images")
    for arm in ("real_only", "augmented"):
        for seed in (42, 43, 44):
            folder = run / arm / f"seed_{seed}"
            copy_items(tr / arm / folder.name, folder / "best.pt", folder / "latest.pt", folder / "curve.csv")
    copy_items(tr / "ablation_checkpoints", ablation / "cvae_sharp_low_beta.pt", ablation / "cvae_aspect_diverse.pt")
    copy_items(tr / "yolo_weights", yolo / "train" / "weights" / "best.pt", yolo / "results" / "yolo_shapes.onnx")
    (tr / "README.md").write_text(
        "# Reproducing Model Training, Option 4 Ablation & Bonus YOLO11n\n\n"
        "Use Python 3.12 (`requirements-train.txt`, plus `ultralytics` for YOLO11n).\n\n"
        "```sh\n"
        "# 1. Re-evaluate frozen primary CNN + cVAE checkpoints:\n"
        "python -m shape_lab.evaluate evaluate --data \"../01 Dataset/prepared\" --run .\n\n"
        "# 2. Run Option 4 ratio & Sharp+Dice cVAE ablation:\n"
        "python scripts/run_ablation.py --data \"../01 Dataset/prepared\" --pilot-run . --output runs/ablation --device cpu\n\n"
        "# 3. Train +5 bonus YOLO11n multi-shape detector (COCO-pretrained Ultralytics backbone):\n"
        "python scripts/prepare_yolo_dataset.py && python scripts/train_yolo.py\n"
        "```\n",
        encoding="utf-8",
    )

    # --- 03 Results ---
    res = destination / "03 Results"
    copy_items(res, *(run / "results").iterdir())
    copy_items(
        res / "ablation",
        ablation / "ablation_summary.json",
        ablation / "ablation_summary.csv",
        ablation / "ablation_comparison.png",
        ablation / "ablation_samples.png",
    )
    copy_items(
        res / "yolo_bonus",
        yolo / "results" / "yolo_metrics.json",
        yolo / "results" / "yolo_detections.png",
    )
    copy_items(
        res / "ood_guard",
        ood / "ood_benchmark.json",
        ood / "ood_examples.png",
        ood / "gradcam_livecvae.png",
    )

    # --- 04 Demo application ---
    demo = destination / "04 Demo application"
    copy_items(
        demo,
        ROOT / "app.py",
        ROOT / "shape_lab",
        ROOT / ".streamlit",
        ROOT / "requirements.txt",
        ROOT / "demo_assets",
    )
    (demo / "README.md").write_text(
        "# Launch Shape Lab Demo Application\n\n"
        "Author: **Hasan Abbasov** · Python 3.12 · Runs 100% on CPU (no PyTorch or GPU required).\n\n"
        "```sh\n"
        "python -m venv .venv\n"
        ".venv/bin/python -m pip install -r requirements.txt\n"
        ".venv/bin/streamlit run app.py\n"
        "```\n\n"
        "## Bundled Exported ONNX Weights (`demo_assets/model_bundle/`)\n"
        "- `real_only.onnx` & `augmented.onnx` — paired 3-block CNNs (with 8×8 conv maps for Grad-CAM & features for OOD)\n"
        "- `cvae_decoder.onnx` & `cvae_recon.onnx` — Live cVAE Studio/Morphing & OOD reconstruction scoring\n"
        "- `yolo_shapes.onnx` — +5 Bonus YOLO11n multi-shape detector\n\n"
        "## Example Inputs (`demo_assets/examples/`)\n"
        "- Single shapes: `circle.png`, `square.png`, `triangle.png`, `plus.png`\n"
        "- Multi-shape YOLO example: `multi_shape_example.jpg`\n\n"
        "## Optional Free Gemini STT Key\n"
        "Set `GEMINI_API_KEY` (free tier at https://aistudio.google.com/) in the sidebar or `.streamlit/secrets.toml` for "
        "English + Azerbaijani voice commands; leave empty for 100% offline `faster-whisper` Tiny English commands.\n",
        encoding="utf-8",
    )

    # --- 05 Short report & Presentation ---
    copy_items(destination / "05 Short report", report)
    copy_items(destination / "Presentation", deck, slides_pdf)

    (destination / "START HERE.md").write_text(
        "# Hand-Drawn Shape Recognition — Final Course Submission\n\n"
        "**Author:** Hasan Abbasov (Solo Project) · **Course:** Introduction to Deep Learning (Option 2 + Bonus Object Detection)\n\n"
        "## Package Contents\n"
        "- `01 Dataset/` — Private 58 HEIC originals, 320 reviewed sheet-grouped crops, SHA-256 provenance, split counts, YOLO split summary.\n"
        "- `02 Model training/` — Full PyTorch training, Option 4 ablation, OOD benchmark, and YOLO11n scripts + saved checkpoints.\n"
        "- `03 Results/` — Primary 3-seed metrics, confusion matrices, representative errors, Option 4 ablation (`1.000` Macro F1), OOD benchmark (`98.9%` rejection, `100%` trapezoids), and YOLO11n mAP (`1.000` mAP@0.5).\n"
        "- `04 Demo application/` — Standalone CPU Streamlit app (`app.py`), exported ONNX bundle, examples, and launch README.\n"
        "- `05 Short report/` — 6-page Final Course Report PDF.\n"
        "- `Presentation/` — Editable 10-slide PowerPoint (`.pptx`) and PDF copy.\n\n"
        "## Public Browser Demo\n"
        "https://abbasovhasan.github.io/hand-drawn-shape-recognition/\n",
        encoding="utf-8",
    )

    # Make all files cleanly readable before zipping
    for p in destination.rglob("*"):
        p.chmod(0o755 if p.is_dir() else 0o644)

    if archive.exists():
        archive.unlink()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(destination.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, file_path.relative_to(destination.parent))
    print(f"Built final package folder: {destination}")
    print(f"Built final archive: {archive} ({archive.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "Shape Recognition - Final Package")
    parser.add_argument("--archive", type=Path, default=ROOT / "output" / "Shape Recognition - Final Package.zip")
    parser.add_argument("--report", type=Path, default=ROOT / "output" / "Shape Recognition - Final Report.pdf")
    parser.add_argument("--deck", type=Path, default=ROOT / "output" / "Shape Recognition - Final Presentation.pptx")
    parser.add_argument("--slides-pdf", type=Path, default=ROOT / "output" / "Shape Recognition - Final Presentation.pdf")
    args = parser.parse_args()
    build_package(args.output, args.archive, report=args.report, deck=args.deck, slides_pdf=args.slides_pdf)


if __name__ == "__main__":
    main()
