"""Assemble the private course submission from an eligible, evaluated photo dataset."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shape_lab import LABELS, SPLITS  # noqa: E402
from shape_lab.dataset import file_digest, read_json, validate_prepared  # noqa: E402


def copy_item(destination: Path, source: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        shutil.copytree(source, destination, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    else:
        shutil.copy2(source, destination)


def read_team(path: Path) -> dict:
    team = json.loads(path.read_text(encoding="utf-8"))
    members = team.get("members", []) if isinstance(team, dict) else []
    if not isinstance(members, list) or len(members) != 2:
        raise ValueError("The assignment requires exactly two students in the team file.")
    if any(
        not isinstance(member, dict)
        or not isinstance(member.get("name"), str)
        or not member["name"].strip()
        or not isinstance(member.get("contributions"), list)
        or not member["contributions"]
        or any(not isinstance(item, str) or not item.strip() for item in member["contributions"])
        for member in members
    ):
        raise ValueError("List each student's actual name and one or more specific contributions.")
    return team


def verify_course(dataset_root: Path, data: Path, run: Path, release: Path) -> tuple[dict, list[dict], dict]:
    dataset_root = dataset_root.resolve()
    data = data.resolve()
    originals = dataset_root / "originals"
    if not data.is_relative_to(dataset_root) or not originals.is_dir():
        raise ValueError("--data must be a prepared version under --dataset-root, which must contain originals/.")
    info, rows = validate_prepared(data)
    if info["kind"] != "course":
        raise ValueError("Only an eligible course dataset can enter the final submission package.")
    if len(rows) + int(info.get("previous_captures", 0)) > 400:
        raise ValueError("The course photo total exceeds the 400-photo group cap.")
    for row in rows:
        source = originals / row["source"]
        if source.is_symlink() or not source.resolve().is_relative_to(originals.resolve()):
            raise ValueError(f"Original source path is not a private dataset file: {row['source']}")
        if not source.is_file() or file_digest(source) != row["source_sha256"]:
            raise ValueError(f"Original source photo changed or is missing: {row['source']}")

    config = read_json(run / "config.json")
    metrics = read_json(run / "results" / "metrics.json")
    if config.get("kind") != "course" or metrics.get("kind") != "course":
        raise ValueError("The training and evaluation outputs must be a course run, not a pilot or preview.")
    seeds = config.get("seeds")
    if not isinstance(seeds, list) or not seeds or any(not isinstance(seed, int) for seed in seeds):
        raise ValueError("The course run config must record the classifier seeds used for training.")
    expected_weights = {f"{arm}/{seed}" for arm in ("real_only", "augmented") for seed in seeds}
    recorded_weights = metrics.get("weights", {})
    if not isinstance(recorded_weights, dict) or not expected_weights.issubset(recorded_weights):
        missing = sorted(expected_weights - set(recorded_weights if isinstance(recorded_weights, dict) else {}))
        raise ValueError("The evaluation is missing frozen baseline or augmented checkpoints: " + ", ".join(missing))
    if config.get("dataset_id") != info["id"] or metrics.get("dataset_id") != info["id"]:
        raise ValueError("The training and evaluation outputs do not match this prepared dataset.")
    if metrics.get("split_counts") != info["counts"] or metrics.get("test_size") != sum(info["counts"]["test"].values()):
        raise ValueError("The evaluation counts disagree with the course manifest.")
    for name, digest in recorded_weights.items():
        arm, seed = name.split("/", 1)
        checkpoint = run / arm / f"seed_{seed}" / "best.pt"
        if not checkpoint.is_file() or file_digest(checkpoint) != digest:
            raise ValueError(f"A frozen classifier checkpoint is missing or changed: {name}")
    for filename in ("cvae.pt", "curve.csv"):
        if not (run / "generator" / filename).is_file():
            raise ValueError(f"The saved cVAE training evidence is missing: generator/{filename}")

    bundle_path = release / "model_bundle"
    bundle = read_json(bundle_path / "bundle.json")
    release_metrics = read_json(bundle_path / "metrics.json")
    if bundle.get("kind") != "course" or release_metrics.get("dataset_id") != info["id"]:
        raise ValueError("The browser model bundle is not exported from this course evaluation.")
    for model in bundle["models"].values():
        path = bundle_path / model["file"]
        if not path.is_file() or file_digest(path) != model["sha256"]:
            raise ValueError(f"The exported model is missing or fails its hash: {model['file']}")
    for label in LABELS:
        if not (release / "examples" / f"{label}.png").is_file():
            raise ValueError(f"Missing demo example for {label}.")
    return info, rows, metrics


def write_dataset_audit(destination: Path, info: dict, rows: list[dict]) -> None:
    counts = info["counts"]
    lines = [
        "# Course photo dataset audit", "",
        f"This final dataset contains **{info['images']} original course photographs** and "
        f"{info.get('previous_captures', 0)} previous or excluded captures, for "
        f"{info['images'] + int(info.get('previous_captures', 0))} counted against the group cap of 400.", "",
        f"The earlier grid photographs are excluded from course training. Their source files and audit records "
        f"are included in `prior-grid-pilot/` when available; they account for "
        f"{info.get('previous_captures', 0)} of the counted captures.", "",
        "Every row in `photo-review.csv` was marked eligible after checking the original and crop for one "
        "complete symbol, no second symbol or grid line, and acceptable focus. Training and evaluation refuse "
        "a course manifest until this visual review is complete.", "",
        "| Split | Circle | Square | Triangle | Plus | Total | Sheets | Sessions |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in SPLITS:
        split_rows = [row for row in rows if row["split"] == split]
        class_counts = counts[split]
        lines.append(
            f"| {split.title()} | {class_counts['circle']} | {class_counts['square']} | "
            f"{class_counts['triangle']} | {class_counts['plus']} | {sum(class_counts.values())} | "
            f"{len({row['sheet'] for row in split_rows})} | {len({row['session'] for row in split_rows})} |"
        )
    lines.extend([
        "", "The manifest records each original filename and SHA-256, class, sheet, capture session, "
        "split, prepared image path, and prepared-image SHA-256. No group identifier crosses splits.",
        "The camera originals are part of this private handoff; do not upload this package to a public repository.",
        "",
    ])
    (destination / "Photo dataset audit.md").write_text("\n".join(lines), encoding="utf-8")


def build_package(
    output: Path, archive: Path, dataset_root: Path, data: Path, run: Path,
    release: Path, report: Path, deck: Path, slides_pdf: Path, team: Path,
) -> None:
    output, archive = output.resolve(), archive.resolve()
    if output.exists() or archive.exists():
        raise ValueError("Choose new output and archive paths; existing pilot files are preserved.")
    if output.parent != archive.parent:
        raise ValueError("Put the package folder and archive in the same output directory.")
    for path in (report, deck, slides_pdf, team):
        if not path.is_file():
            raise ValueError(f"Required submission input is missing: {path}")
    info, rows, metrics = verify_course(dataset_root, data, run, release)
    team_data = read_team(team)

    output.parent.mkdir(parents=True, exist_ok=True)
    archive.parent.mkdir(parents=True, exist_ok=True)
    staging_root = Path(tempfile.mkdtemp(prefix=".course-package-", dir=output.parent))
    staged_package = staging_root / output.name
    staged_archive = staging_root / archive.name
    try:
        dataset_dir = staged_package / "01 Dataset"
        copy_item(dataset_dir / "originals", dataset_root / "originals")
        copy_item(dataset_dir / "prepared" / data.name, data)
        copy_item(dataset_dir / "team-contributions.json", team)
        capture_metadata = dataset_root / "capture-metadata.csv"
        if capture_metadata.is_file():
            copy_item(dataset_dir / capture_metadata.name, capture_metadata)
        prior_photos = ROOT / "data" / "drive-grids"
        if prior_photos.is_dir():
            prior_files = sorted(path for path in prior_photos.iterdir() if path.is_file())
            if len(prior_files) != int(info.get("previous_captures", 0)):
                raise ValueError(
                    "The private prior-photo archive count does not match dataset.json previous_captures."
                )
            prior_dir = dataset_dir / "prior-grid-pilot"
            copy_item(prior_dir / "drive-grids", prior_photos)
            for source in (
                ROOT / "data" / "grid-pilot" / "source-photo-audit.csv",
                ROOT / "data" / "grid-pilot" / "photo-provenance.csv",
                ROOT / "data" / "grid-pilot" / "reviewed-sheet-allocation.csv",
                ROOT / "data" / "grid-pilot" / "grid-pilot.json",
                ROOT / "data" / "grid-pilot" / "split-counts.json",
                ROOT / "data" / "grid-audit" / "near-duplicate-review.json",
            ):
                if source.is_file():
                    copy_item(prior_dir / source.name, source)
            (prior_dir / "README.md").write_text(
                "# Earlier grid-crop pilot captures\n\n"
                "These multi-symbol camera photos are archived to document the group's capture count and pilot. "
                "They are excluded from the eligible one-symbol course dataset and are not used for final "
                "course evaluation. The source-photo audit includes capture dates, hashes, pilot selection, "
                "split groups, and crop provenance. Keep this folder private.\n",
                encoding="utf-8",
            )
        checklist = ROOT / "outputs" / "01a242e2-35ba-7c72-b30c-b27dc6900c74" / "Individual photo capture checklist.xlsx"
        if checklist.is_file():
            copy_item(dataset_dir / checklist.name, checklist)
        write_dataset_audit(dataset_dir, info, rows)

        model_dir = staged_package / "02 Model training"
        for name in ("shape_lab", "notebooks", "docs", "requirements.txt", "requirements-train.txt", "requirements-report.txt"):
            source = ROOT / name
            if source.exists():
                copy_item(model_dir / name, source)
        for name in (
            "dataset.py", "train.py", "evaluate.py", "build_preview_report.py",
            "package_course.py", "build_deck.mjs", "import_capture_checklist.py",
        ):
            source = ROOT / "scripts" / name if name.endswith(".py") or name.endswith(".mjs") else ROOT / name
            if source.is_file():
                copy_item(model_dir / "scripts" / name, source)
        for name in ("config.json", "accepted.csv", "augmentation.json", "generator", "real_only", "augmented", "candidates"):
            source = run / name
            if source.exists():
                copy_item(model_dir / "run" / name, source)
        (model_dir / "README.md").write_text(
            "# Reproduce the course comparison\n\n"
            "For future captures, first complete `../01 Dataset/Individual photo capture checklist.xlsx`. "
            "Install requirements-report.txt, then run the included `scripts/import_capture_checklist.py` "
            "with that checklist and a flat folder containing exactly the listed original photos. The importer "
            "groups images by split, actual camera session, physical sheet, and class, and records photographer "
            "and source metadata. From this directory, use `python scripts/import_capture_checklist.py "
            "--checklist '../01 Dataset/Individual photo capture checklist.xlsx' --photos data/course-intake "
            "--dataset-root data/course`.\n\n"
            "Install requirements-train.txt, review 01 Dataset/prepared/*/photo-review.csv, then run "
            "the baseline, generate, and augment stages in shape_lab.train. Evaluate only after the "
            "test set is frozen and both classifier arms finish. The saved run and Results folder contain "
            "the exact checkpoints and evaluation outputs used for this submission.\n",
            encoding="utf-8",
        )

        copy_item(staged_package / "03 Results", run / "results")
        demo_dir = staged_package / "04 Demo application"
        for name in ("app.py", "shape_lab", ".streamlit", "requirements.txt"):
            copy_item(demo_dir / name, ROOT / name)
        copy_item(demo_dir / "demo_assets" / "model_bundle", release / "model_bundle")
        copy_item(demo_dir / "demo_assets" / "examples", release / "examples")
        (demo_dir / "README.md").write_text(
            "# Run the private course demo\n\n"
            "Use Python 3.12. Install requirements.txt and run `streamlit run app.py`. The browser-facing "
            "models and example sketches are in demo_assets. Original course photos are stored only in "
            "01 Dataset and remain private.\n",
            encoding="utf-8",
        )

        copy_item(staged_package / "05 Short report" / report.name, report)
        copy_item(staged_package / "Presentation" / deck.name, deck)
        copy_item(staged_package / "Presentation" / slides_pdf.name, slides_pdf)
        (staged_package / "START HERE.md").write_text(
            "# Hand-drawn shape recognition course submission\n\n"
            "This package contains the final course photo evaluation. The private originals and reviewed "
            "grouped manifest are in 01 Dataset; model checkpoints and training code are in 02 Model training; "
            "evaluation outputs are in 03 Results; the runnable Streamlit demo is in 04 Demo application; "
            "and the final report is in 05 Short report. Editable slides and the slide PDF are in Presentation.\n\n"
            "The public browser demo uses only approved examples and exported models. Do not publish this "
            "private package or the original camera photos.\n",
            encoding="utf-8",
        )

        with zipfile.ZipFile(staged_archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for path in sorted(staged_package.rglob("*")):
                if path.is_file():
                    z.write(path, path.relative_to(staging_root))
        with zipfile.ZipFile(staged_archive) as z:
            bad = z.testzip()
            if bad:
                raise ValueError(f"The generated submission archive failed integrity at {bad}.")
        staged_package.rename(output)
        staged_archive.rename(archive)
    finally:
        if staging_root.exists():
            shutil.rmtree(staging_root)
    print(f"Package: {output}")
    print(f"Archive: {archive}")
    print(f"Course photos: {info['images']}  /  Held-out test photos: {metrics['test_size']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True, help="Prepared version returned by dataset prepare")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True, help="Folder containing model_bundle/ and examples/")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--deck", type=Path, required=True)
    parser.add_argument("--slides-pdf", type=Path, required=True)
    parser.add_argument("--team", type=Path, required=True, help="JSON with actual student names and contributions")
    args = parser.parse_args()
    try:
        build_package(args.output, args.archive, args.dataset_root, args.data, args.run,
                      args.release, args.report, args.deck, args.slides_pdf, args.team)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
