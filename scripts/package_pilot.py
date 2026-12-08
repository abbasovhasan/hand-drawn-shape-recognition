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
apparent camera session. Grid detection identified 20 grid cells on each of the 47 portrait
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


def describe_source_audit(destination: Path) -> None:
    data = ROOT / "data" / "grid-pilot"
    audit = ROOT / "data" / "grid-audit"
    sheets = json.loads((audit / "inspection.json").read_text(encoding="utf-8"))["sheets"]
    with (data / "photo-provenance.csv").open(newline="", encoding="utf-8-sig") as file:
        provenance = list(csv.DictReader(file))
    split_by_sheet = {row["sheet"]: row["split"] for row in provenance}
    crops_by_source = {}
    for row in provenance:
        crops_by_source[row["grid_file"]] = crops_by_source.get(row["grid_file"], 0) + 1
    with (destination / "source-photo-audit.csv").open("w", encoding="utf-8", newline="") as file:
        fields = ("source_file", "sha256", "capture_time_exif", "session", "width", "height",
                  "inspection_status", "pilot_status", "pilot_split", "selected_crops",
                  "course_eligibility", "note")
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for sheet in sheets:
            selected = crops_by_source.get(sheet["file"], 0)
            split = split_by_sheet.get(sheet["sheet"], "")
            if selected:
                status, note = "selected_grid_crops", f"{selected} reviewed crops assigned to {split}."
            elif sheet["status"] == "landscape_reserve":
                status, note = "landscape_reserve", "Kept in private archive; not allocated to the grid pilot."
            else:
                status, note = "not_allocated", "Not selected for this pilot; not marked unusable."
            writer.writerow({
                "source_file": sheet["file"], "sha256": sheet["sha256"],
                "capture_time_exif": sheet["capture_time_exif"], "session": sheet["session"],
                "width": sheet["dimensions"][0], "height": sheet["dimensions"][1],
                "inspection_status": sheet["status"], "pilot_status": status, "pilot_split": split,
                "selected_crops": selected,
                "course_eligibility": "grid-crop pilot only; instructor approval required", "note": note,
            })

    statuses = {}
    for sheet in sheets:
        statuses[sheet["status"]] = statuses.get(sheet["status"], 0) + 1
    split_sheets = {
        split: len({row["sheet"] for row in provenance if row["split"] == split})
        for split in ("train", "val", "test")
    }
    split_sessions = {
        split: sorted({row["session"] for row in provenance if row["split"] == split})
        for split in ("train", "val", "test")
    }
    labels = ("circle", "square", "triangle", "plus")
    label_counts = {
        split: {label: sum(row["split"] == split and row["label"] == label for row in provenance)
                for label in labels}
        for split in ("train", "val", "test")
    }
    total_counts = {label: sum(row["label"] == label for row in provenance) for label in labels}
    summary_text = "\n".join(
        f"| {split.title()} | {counts['circle']} | {counts['square']} | {counts['triangle']} | {counts['plus']} | {sum(counts.values())} | {split_sheets[split]} |"
        for split, counts in label_counts.items()
    )
    source_count = len(list((ROOT / "data" / "drive-grids").glob("*.HEIC")))
    selected_sheets = len({row["sheet"] for row in provenance})
    times = sorted(sheet["capture_time_exif"] for sheet in sheets)
    sessions = sorted({session for values in split_sessions.values() for session in values})
    (destination / "Drive photo audit.md").write_text(f"""# Drive photo audit and grouped pilot dataset

## Photo inventory

The shared Drive folder contains **{source_count} original HEIC photographs**. Their EXIF capture times run from {times[0]} to {times[-1]}, a single apparent session on 25 November 2026. The Drive listing shows the files modified on 5 December 2026. Inspection classified {statuses.get('grid_detected', 0)} portrait sheets as usable grids and held {statuses.get('landscape_reserve', 0)} landscape shots in reserve. All selected source photos remain in this private package; none are included in the public demo repository.

The pilot selects **{len(provenance)} visually reviewed drawing crops** from **{selected_sheets} physical sheets**. The other {source_count-selected_sheets} source photos remain in the audit package but are not used in this pilot split. Each crop is assigned one of the four labels and records its cell location, source filename and SHA-256, EXIF time, session, physical sheet, split, crop coordinates and crop hash in `photo-provenance.csv`. The model-input `prepared/manifest.csv` records the normalized 32 by 32 PNGs.

## Grouped split counts

| Split | Circle | Square | Triangle | Plus | Total | Physical sheets |
|---|---:|---:|---:|---:|---:|---:|
{summary_text}
| **Total** | **{total_counts['circle']}** | **{total_counts['square']}** | **{total_counts['triangle']}** | **{total_counts['plus']}** | **{len(provenance)}** | **{selected_sheets}** |

No physical sheet appears in more than one split. The 16 training, four validation and four test sheets are distinct. All three splits nevertheless share the same camera session ({', '.join(sessions)}); the pilot therefore does not measure generalization to a separately collected photo session.

## Assignment constraint

Option 2 requires every captured image to contain exactly one symbol and recommends roughly 250–400 original photographed drawings, with approximately 80–100 per class (assignment PDF, page 4). The common requirements cap the group at 400 captured photographs and ask that distinct paper drawings and capture sessions stay separated across splits where feasible (page 6).

The 58 originals are multi-symbol A4 sheet photos. The 320 PNGs in `originals/` and `prepared/crops/` are crops derived from those photos, not individually captured images. The current CNN and cVAE measurements are therefore **grid-crop pilot results**, not eligible final course evaluation, unless the instructor explicitly approves crops. The split keeps drawings from the same sheet together, but its one shared photo session is a recorded limitation.

The private capture checklist plans 224 training, 48 validation and 48 test one-symbol photographs. If all 320 are captured in addition to the 58 existing photos, the total will be **378**, leaving **22** within the 400-photo cap for retakes. Record actual filenames, capture sessions and photographers in the checklist. Keep capture sheets and sessions within their assigned split, and reserve the test photos until both classifier arms are frozen.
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
    dataset_sources = [ROOT / "data" / "drive-grids", data / "originals", data / "photo-provenance.csv",
                       data / "reviewed-sheet-allocation.csv", data / "grid-pilot.json",
                       audit / "inspection.json", audit / "near-duplicate-review.json"]
    capture_plan = ROOT / "outputs" / "01a242e2-35ba-7c72-b30c-b27dc6900c74" / "Individual photo capture checklist.xlsx"
    if capture_plan.exists():
        dataset.mkdir(parents=True, exist_ok=True)
        dataset_sources.append(capture_plan)
        (dataset / "Photo capture plan.md").write_text("""# Single-symbol photo checklist

Use Individual photo capture checklist.xlsx to photograph one symbol per new camera image. It names each drawing by class, original sheet, row and column, links to the source grid photo, assigns a dataset split and batch, and leaves fields for the actual filename, camera session and photographer.

The plan covers 224 training images, 48 validation images and 48 test images, with 56 training and 12 validation or test images per class. Validation and test use eight physical sheets that were not used in the grid pilot. Keep each sheet and camera session in its assigned split. Photograph the test rows only after both classifier arms are frozen.

The assignment limits the group to 400 original photographs in total. The 58 existing grid photos plus the 320 planned individual photos use 378. Count discarded retakes in the yellow input on the checklist. The remaining allowance is 22.

The photographed A4 grids contain multiple symbols, so their pilot scores remain separate from the final course evaluation unless the instructor approves grid crops. Use the checklist’s new individual photos for course evaluation.
""", encoding="utf-8")
    copy_items(dataset, *dataset_sources)
    copy_items(dataset / "prepared", prepared / "manifest.csv", prepared / "dataset.json", prepared / "crops")
    describe_capture(dataset, summary, reviewed)
    describe_source_audit(dataset)

    models = destination / "02 Model training"
    copy_items(models, ROOT / "shape_lab", ROOT / "notebooks", ROOT / "docs", ROOT / "requirements.txt",
               ROOT / "requirements-train.txt", ROOT / "requirements-report.txt",
               run / "config.json", run / "accepted.csv", run / "augmentation.json")
    copy_items(
        models / "scripts", ROOT / "scripts" / "crop_grid_photos.py",
        ROOT / "scripts" / "make_preview_data.py", ROOT / "scripts" / "import_capture_checklist.py",
    )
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

## Import the course photo set

Complete `../01 Dataset/Individual photo capture checklist.xlsx` with each camera filename,
the actual capture session, and photographer. Capture train, validation, and test in separate
sessions; keep every physical sheet and session within its assigned split. Put exactly the
listed 320 original photos in a flat folder. Install requirements-report.txt, then run from
this directory:

    python scripts/import_capture_checklist.py --checklist "../01 Dataset/Individual photo capture checklist.xlsx" --photos data/course-intake --dataset-root data/course
    python -m shape_lab.dataset prepare --root data/course --kind course --prior-captures 58

The importer preserves the originals, records photographer and source metadata, and refuses
missing, extra, repeated, or cross-split files. Inspect each generated `photo-review.csv` and
mark a row eligible only after confirming the original is one complete symbol with acceptable
focus and no neighboring mark or grid line. The current multi-symbol grid results remain a
pilot unless the instructor explicitly approves them.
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
Read 01 Dataset/Drive photo audit.md for the source counts, grouped split, and assignment constraint.
Use the individual photo capture checklist and `02 Model training/scripts/import_capture_checklist.py` to record, group, and prepare each new one-symbol photograph. Capture train, validation, and test in separate sessions.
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
