"""Assemble the course folder structure for the private grid-crop pilot."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def copy_items(destination: Path, *sources: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for source in sources:
        target = destination / source.name
        if source.is_dir():
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copyfile(source, target)


def describe_capture(destination: Path, summary: dict, audited: dict) -> None:
    with (destination / "split-counts.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "circle", "square", "triangle", "plus", "total", "sheets"])
        for split in ("train", "val", "test"):
            counts = summary["counts"][split]
            writer.writerow([split, *counts.values(), sum(counts.values()), audited["sheets_per_split"][split]])
    (destination / "Capture and label notes.md").write_text("""# Grid-crop pilot dataset

The folder held 58 original HEIC photographs of sheets with multiple symbols. File hashes were
distinct. Camera timestamps spanned six minutes and nineteen seconds, which we treated as one
apparent camera session. Grid detection identified 20 printed cells on each of the 47 portrait
photos. The 11 landscape photos remain in reserve.

The pilot uses 320 visually selected cells from 24 sheets. Each class has 80 examples. The split
contains 224 training crops, 48 validation crops, and 48 test crops. Each split receives a distinct
set of physical sheets. These sets contain 16, four, and four sheets respectively. The shared
camera session limits what the pilot can show about new capture conditions.

The drive-grids folder contains the source photos. The originals folder follows the training
pipeline's naming convention and contains derived crop PNGs. The prepared folder contains the
32 by 32 inputs. Photo provenance records the source name, source hash, capture session, sheet,
crop coordinates, class, and split. The prepared manifest checks the precise model inputs.

The course asks for exactly one symbol per captured photograph. Use these grid-derived results
as a pilot. Submit eligible individual photographs or obtain the instructor's approval to use
grid crops. Keep the camera originals private.
""", encoding="utf-8")


def package(destination: Path, report: Path, deck: Path, slides_pdf: Path) -> None:
    if destination.exists():
        raise ValueError("Choose a new folder for the handoff.")
    data = ROOT / "data" / "grid-pilot"
    audit = ROOT / "data" / "grid-audit"
    prepared = ROOT / (audit / "prepared-path.txt").read_text(encoding="utf-8").strip()
    run = ROOT / "runs" / "grid-pilot"
    summary = json.loads((prepared / "dataset.json").read_text(encoding="utf-8"))
    reviewed = json.loads((data / "grid-pilot.json").read_text(encoding="utf-8"))
    destination.mkdir(parents=True)
    dataset = destination / "01 Dataset"
    copy_items(dataset, ROOT / "data" / "drive-grids", data / "originals", data / "photo-provenance.csv",
               data / "reviewed-sheet-allocation.csv", data / "grid-pilot.json",
               audit / "inspection.json", audit / "near-duplicate-review.json")
    copy_items(dataset / "prepared", prepared / "manifest.csv", prepared / "dataset.json", prepared / "crops")
    describe_capture(dataset, summary, reviewed)

    models = destination / "02 Model training"
    copy_items(models, ROOT / "shape_lab", ROOT / "notebooks", ROOT / "docs", ROOT / "requirements.txt",
               ROOT / "requirements-train.txt", run / "config.json", run / "accepted.csv", run / "augmentation.json")
    copy_items(models / "scripts", ROOT / "scripts" / "crop_grid_photos.py", ROOT / "scripts" / "make_preview_data.py")
    copy_items(models / "generator", run / "generator" / "cvae.pt", run / "generator" / "curve.csv")
    candidates = run / "candidates"
    copy_items(models / "candidates", candidates / "review.csv", candidates / "contact", candidates / "images")
    for arm in ("real_only", "augmented"):
        for seed in (42, 43, 44):
            folder = run / arm / f"seed_{seed}"
            copy_items(models / arm / folder.name, folder / "best.pt", folder / "latest.pt", folder / "curve.csv")
    (models / "README.md").write_text("""# Reproduce the grid-crop comparison

Use Python 3.12 and install requirements-train.txt from this directory. The saved checkpoints
and candidate review support running the same evaluation on the saved inputs.

    python -m shape_lab.evaluate evaluate --data "../01 Dataset/prepared" --run .

The generated report appears in a new results directory. The delivered comparison is also
in the sibling 03 Results folder.

To fit another run, use the baseline, generate, and augment stages of shape_lab.train with
a new output path. The Colab notebook supports collecting eligible photos and fitting the
course run from a new dataset. Recheck the generated candidates before training on them.
""", encoding="utf-8")
    copy_items(destination / "03 Results", *(run / "results").iterdir())

    demo = destination / "04 Demo application"
    copy_items(demo, ROOT / "app.py", ROOT / "shape_lab", ROOT / ".streamlit", ROOT / "requirements.txt")
    copy_items(demo / "demo_assets", ROOT / "data" / "grid-pilot-release" / "model_bundle",
               ROOT / "demo_assets" / "examples")
    (demo / "README.md").write_text("""# Run the private photo pilot demo

Use Python 3.12. Run these commands from this directory.

    python -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/streamlit run app.py

Find the exported models in demo_assets/model_bundle. Open a practice sketch in
demo_assets/examples, upload a single-shape photo, or draw in the canvas. Cache the
Whisper Tiny weights ahead of the presentation with .venv/bin/python -m shape_lab.voice.
""", encoding="utf-8")
    copy_items(destination / "05 Short report", report)
    copy_items(destination / "Presentation", deck, slides_pdf)
    (destination / "START HERE.md").write_text("""# Hand-drawn shape recognition

This private handoff contains the full grid-crop pilot and draft course materials.
Open the dataset folder for camera originals, grouped splits, and crop provenance.
Use the training and results folders to inspect and reproduce the comparison.
The demo folder contains the working local pilot with saved weights and launch instructions.
The report and presentation summarize the pilot evidence.

The [public browser preview](https://abbasovhasan.github.io/hand-drawn-shape-recognition/)
uses the exported photo-pilot models and generated examples. Keep the original grid photos private.

The course submission needs photographs containing one symbol each, or approval to use
grid crops. The final report also needs the two students' actual contributions.
""", encoding="utf-8")
    print(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--deck", required=True, type=Path)
    parser.add_argument("--slides-pdf", required=True, type=Path)
    arguments = parser.parse_args()
    package(arguments.output, arguments.report, arguments.deck, arguments.slides_pdf)
