"""Prepare versioned crops and a grouped, reproducible split manifest."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image

from shape_lab import LABELS, SPLITS
from shape_lab.preprocess import IMAGE_SUFFIXES, PREPROCESS_VERSION, ImageInputError, prepare_shape

FIELDS = ("id", "label", "split", "session", "sheet", "source", "source_sha256", "image", "image_sha256")
REVIEW_FIELDS = ("id", "label", "split", "session", "sheet", "source", "image", "decision", "note")


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
        temporary = Path(stream.name)
    os.chmod(temporary, 0o644)
    os.replace(temporary, path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, fields: tuple, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", newline="", delete=False
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        temporary = Path(stream.name)
    os.chmod(temporary, 0o644)
    os.replace(temporary, path)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked_file(root: Path, relative: str, description: str) -> Path:
    root = root.resolve()
    relative_path = Path(relative)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"{description} path is not a dataset-relative file: {relative}")
    path = root / relative_path
    if any((root / Path(*relative_path.parts[:index])).is_symlink()
           for index in range(1, len(relative_path.parts) + 1)):
        raise ValueError(f"{description} path must not contain a symlink: {relative}")
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"{description} path escapes its dataset directory: {relative}")
    if not path.is_file():
        raise ValueError(f"{description} file is missing: {relative}")
    return path


def validate_groups(rows: list[dict], *, by_session: bool = True) -> None:
    ownership = {}
    seen_drawings = set()
    seen_photos = set()
    for row in rows:
        if row["label"] not in LABELS or row["split"] not in SPLITS:
            raise ValueError(f"Unknown class or split in {row['source']}")
        keys = ("session", "sheet") if by_session else ("sheet",)
        for key in keys:
            group = (key, row[key])
            original_split = ownership.setdefault(group, row["split"])
            if original_split != row["split"]:
                raise ValueError(f"{key.title()} {row[key]} crosses {original_split} and {row['split']}.")
        if row["id"] in seen_drawings or row["source_sha256"] in seen_photos:
            raise ValueError(f"Duplicate drawing ID or identical original photo in {row['source']}.")
        seen_drawings.add(row["id"])
        seen_photos.add(row["source_sha256"])


def split_counts(rows: list[dict]) -> dict:
    counts = Counter((row["split"], row["label"]) for row in rows)
    return {split: {label: counts[split, label] for label in LABELS} for split in SPLITS}


def write_photo_review(path: Path, rows: list[dict]) -> None:
    review = [{key: row[key] for key in REVIEW_FIELDS if key in row} for row in rows]
    for row in review:
        row["decision"] = ""
        row["note"] = ""
    write_csv(path, REVIEW_FIELDS, review)


def validate_photo_review(path: Path, rows: list[dict]) -> None:
    if not path.is_file():
        raise ValueError(f"Complete the visual eligibility review at {path} before training.")
    reviews = read_csv(path)
    by_id = {row["id"]: row for row in reviews}
    if len(by_id) != len(reviews) or set(by_id) != {row["id"] for row in rows}:
        raise ValueError("The visual review must have exactly one row for every photo in manifest.csv.")
    pending, rejected = [], []
    for row in rows:
        review = by_id[row["id"]]
        for key in ("label", "split", "session", "sheet", "source", "image"):
            if review.get(key) != row[key]:
                raise ValueError(f"The visual review metadata changed for {row['source']}.")
        decision = review.get("decision", "").strip().lower()
        if decision == "eligible":
            continue
        if decision == "retake":
            rejected.append(row["source"])
        else:
            pending.append(row["source"])
    if rejected:
        raise ValueError(
            "Retake or remove ineligible photos, prepare a new dataset version, and review again: "
            + ", ".join(rejected[:12])
        )
    if pending:
        raise ValueError(
            f"Visual eligibility review is incomplete for {len(pending)} photos. "
            "Set decision=eligible only after confirming one complete symbol, no second symbol or grid line, "
            "and acceptable focus in the original and crop."
        )


def find_originals(root: Path, *, by_session: bool = True) -> list[dict]:
    originals = root / "originals"
    rows = []
    for path in sorted(originals.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        relative = path.relative_to(originals)
        if len(relative.parts) != 5:
            raise ValueError(f"Expected split/session/sheet/class/photo, found {relative}")
        split, session, sheet, label, _ = relative.parts
        if path.is_symlink() or not path.resolve().is_relative_to(originals.resolve()):
            raise ValueError(f"Copy the original into the dataset instead of linking it: {relative}")
        source = relative.as_posix()
        drawing = f"{sheet.casefold()}/{label}/{path.stem.casefold()}"
        image_id = hashlib.sha256(drawing.encode()).hexdigest()[:16]
        rows.append({
            "id": image_id, "label": label, "split": split, "session": session.casefold(),
            "sheet": sheet.casefold(), "source": source, "source_sha256": file_digest(path),
            "image": f"crops/{split}/{label}/{image_id}.png", "image_sha256": "",
        })
    validate_groups(rows, by_session=by_session)
    return rows


def prepare_dataset(root: Path, kind: str, prior_captures: int) -> Path:
    if prior_captures < 0:
        raise ValueError("The previous capture count must be zero or greater.")
    if kind == "course" and (root / "procedural-preview.txt").exists():
        raise ValueError("This directory contains procedural development fixtures. Use --kind preview.")
    if kind == "course" and (root / "grid-pilot.json").exists():
        raise ValueError("A grid crop is a derived pilot image. Use --kind grid-pilot.")
    by_session = kind != "grid-pilot"
    rows = find_originals(root, by_session=by_session)
    if not rows:
        raise ValueError("No original photos found. Place them in originals/<split>/<session>/<sheet>/<class>/.")
    if kind == "course" and len(rows) + prior_captures > 400:
        raise ValueError(f"{len(rows)} originals plus {prior_captures} previous photos exceed the 400-photo cap.")
    counts = split_counts(rows)
    missing = [f"{split}/{label}" for split in SPLITS for label in LABELS if counts[split][label] == 0]
    if missing:
        raise ValueError("Add originals for " + ", ".join(missing))
    if kind == "course":
        class_totals = {label: sum(counts[split][label] for split in SPLITS) for label in LABELS}
        outside_target = {label: count for label, count in class_totals.items() if not 80 <= count <= 100}
        if outside_target:
            detail = ", ".join(f"{label}={count}" for label, count in outside_target.items())
            raise ValueError(f"The course target is 80–100 original photos per class; current counts: {detail}.")

    identity = hashlib.sha256(json.dumps([PREPROCESS_VERSION, kind, prior_captures, rows]).encode()).hexdigest()
    versions = root / "prepared"
    versions.mkdir(parents=True, exist_ok=True)
    destination = versions / identity[:16]
    if destination.exists():
        validate_prepared(destination)
        return destination

    staging = Path(tempfile.mkdtemp(prefix=".prepare-", dir=versions))
    try:
        errors = []
        for row in rows:
            try:
                crop = prepare_shape(root / "originals" / row["source"]).crop
            except (ImageInputError, OSError) as error:
                errors.append(f"{row['source']}: {error}")
                continue
            target = staging / row["image"]
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(crop).save(target)
            row["image_sha256"] = file_digest(target)
        if errors:
            raise ValueError("Review or retake these photos:\n" + "\n".join(errors))
        write_csv(staging / "manifest.csv", FIELDS, rows)
        if kind == "course":
            write_photo_review(staging / "photo-review.csv", rows)
        write_json(staging / "dataset.json", {
            "id": identity, "kind": kind, "preprocess_version": PREPROCESS_VERSION,
            "images": len(rows), "counts": counts,
            "originals": 0 if kind == "grid-pilot" else len(rows), "previous_captures": prior_captures,
            "split_unit": "sheet and session" if by_session else "sheet",
            "manual_photo_review_required": kind == "course",
            "manifest_sha256": file_digest(staging / "manifest.csv"),
        })
        try:
            staging.rename(destination)
        except FileExistsError:
            validate_prepared(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination


def validate_prepared(path: Path) -> tuple[dict, list[dict]]:
    path = path.resolve()
    info = read_json(path / "dataset.json")
    if info["preprocess_version"] != PREPROCESS_VERSION:
        raise ValueError("Prepare the originals again for the current image preprocessing version.")
    if file_digest(path / "manifest.csv") != info["manifest_sha256"]:
        raise ValueError("The dataset manifest changed. Prepare a new dataset version.")
    rows = read_csv(path / "manifest.csv")
    validate_groups(rows, by_session=info["kind"] != "grid-pilot")
    if split_counts(rows) != info["counts"]:
        raise ValueError("The manifest counts disagree with the recorded dataset metadata.")
    originals = path.parent.parent / "originals"
    for row in rows:
        source = checked_file(originals, row["source"], "Original photo")
        if file_digest(source) != row["source_sha256"]:
            raise ValueError(f"An original photo changed after preparation: {row['source']}")
        image = checked_file(path, row["image"], "Prepared crop")
        if file_digest(image) != row["image_sha256"]:
            raise ValueError(f"A prepared crop changed after preparation: {row['image']}")
    if info["kind"] == "course":
        class_totals = {label: sum(info["counts"][split][label] for split in SPLITS) for label in LABELS}
        if any(not 80 <= count <= 100 for count in class_totals.values()):
            raise ValueError("The course dataset needs 80–100 original photographs per class.")
        if info["images"] + int(info.get("previous_captures", 0)) > 400:
            raise ValueError("The course dataset exceeds the 400-photo group cap.")
        validate_photo_review(path / "photo-review.csv", rows)
    return info, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["init", "prepare"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--kind", choices=["course", "preview", "grid-pilot"], default="course")
    parser.add_argument("--prior-captures", type=int, default=0)
    args = parser.parse_args()
    try:
        if args.command == "init":
            for split in SPLITS:
                for label in LABELS:
                    (args.root / "originals" / split / f"{split}-session-01" / f"{split}-sheet-01" / label).mkdir(
                        parents=True, exist_ok=True
                    )
            print(args.root / "originals")
        else:
            print(prepare_dataset(args.root, args.kind, args.prior_captures))
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
