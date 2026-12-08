"""Import one-symbol photos using the project's completed Excel capture log."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
from pathlib import Path
from pathlib import PureWindowsPath
import re
import shutil
import sys
import tempfile

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shape_lab import LABELS, SPLITS
from shape_lab.preprocess import IMAGE_SUFFIXES

HEADERS = (
    "Suggested batch", "Split", "Grid photo", "Row", "Column", "Shape",
    "New photo filename", "Actual session", "Photographer",
)
EXPECTED_PER_CLASS = 80
EXPECTED_SPLIT_COUNTS = {"train": 224, "val": 48, "test": 48}
SESSION_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
HYPERLINK_DISPLAY = re.compile(r'^=HYPERLINK\(.*?,\s*"((?:[^"]|"")*)"\)$', re.IGNORECASE)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def is_plain_filename(value: str) -> bool:
    return (
        bool(value)
        and Path(value).name == value
        and PureWindowsPath(value).name == value
        and value not in {".", ".."}
    )


def read_capture_log(path: Path) -> list[dict[str, str]]:
    workbook = load_workbook(path, read_only=True, data_only=False)
    try:
        if "Photo log" not in workbook.sheetnames:
            raise ValueError("The checklist must contain a worksheet named 'Photo log'.")
        sheet = workbook["Photo log"]
        headers = tuple(str(value or "").strip() for value in next(
            sheet.iter_rows(min_row=7, max_row=7, min_col=2, max_col=10, values_only=True)
        ))
        if headers != HEADERS:
            raise ValueError("The Photo log columns do not match the current capture checklist.")
        records = []
        for cells in sheet.iter_rows(min_row=8, max_col=10, min_col=2, values_only=True):
            values = []
            for header, value in zip(HEADERS, cells):
                if header == "Grid photo" and isinstance(value, str) and value.startswith("="):
                    match = HYPERLINK_DISPLAY.fullmatch(value)
                    if not match:
                        raise ValueError("A grid-photo hyperlink has an unsupported formula in the capture checklist.")
                    value = match.group(1).replace('""', '"')
                values.append("" if value is None else str(value).strip())
            if not any(values):
                continue
            record = dict(zip(HEADERS, values))
            records.append(record)
        return records
    finally:
        workbook.close()


def validate_plan(records: list[dict[str, str]]) -> None:
    if len(records) != sum(EXPECTED_SPLIT_COUNTS.values()):
        raise ValueError(
            f"The capture log must contain exactly {sum(EXPECTED_SPLIT_COUNTS.values())} planned rows."
        )
    class_counts = {label: 0 for label in LABELS}
    split_counts = {split: 0 for split in SPLITS}
    sheet_splits: dict[str, str] = {}
    session_splits: dict[str, str] = {}
    seen_names: set[str] = set()
    for row_number, record in enumerate(records, start=8):
        split = record["Split"].lower()
        label = record["Shape"].lower()
        grid_photo = record["Grid photo"]
        filename = record["New photo filename"]
        session = record["Actual session"]
        photographer = record["Photographer"]
        if split not in SPLITS or label not in LABELS:
            raise ValueError(f"Photo log row {row_number} has an unknown split or shape.")
        if not is_plain_filename(grid_photo):
            raise ValueError(f"Photo log row {row_number} needs its original grid-photo filename.")
        if not record["Row"].isdigit() or not record["Column"].isdigit():
            raise ValueError(f"Photo log row {row_number} needs a numeric grid row and column.")
        if not is_plain_filename(filename) or Path(filename).suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Photo log row {row_number} needs a plain image filename with a supported extension.")
        if not session or not SESSION_ID.fullmatch(session):
            raise ValueError(
                f"Photo log row {row_number} needs a session ID using letters, digits, dots, dashes, or underscores."
            )
        if not photographer:
            raise ValueError(f"Photo log row {row_number} needs the photographer's actual name.")
        filename_key = filename.casefold()
        if filename_key in seen_names:
            raise ValueError(f"The capture log repeats the photo filename {filename}.")
        seen_names.add(filename_key)
        sheet = Path(grid_photo).stem.casefold()
        if sheet in sheet_splits and sheet_splits[sheet] != split:
            raise ValueError(f"Physical sheet {sheet} crosses dataset splits.")
        sheet_splits[sheet] = split
        session_key = session.casefold()
        if session_key in session_splits and session_splits[session_key] != split:
            raise ValueError(f"Capture session {session} crosses dataset splits.")
        session_splits[session_key] = split
        class_counts[label] += 1
        split_counts[split] += 1
    outside_target = {label: count for label, count in class_counts.items() if count != EXPECTED_PER_CLASS}
    if outside_target:
        raise ValueError("The checklist must plan 80 photos per class: " + ", ".join(
            f"{label}={count}" for label, count in outside_target.items()
        ))
    if split_counts != EXPECTED_SPLIT_COUNTS:
        raise ValueError(f"The checklist split totals must be {EXPECTED_SPLIT_COUNTS}; got {split_counts}.")


def import_photos(checklist: Path, photos: Path, dataset_root: Path) -> Path:
    records = read_capture_log(checklist)
    validate_plan(records)
    if not photos.is_dir():
        raise ValueError(f"The flat photo folder does not exist: {photos}")
    entries = list(photos.iterdir())
    if any(path.is_symlink() for path in entries):
        raise ValueError("Copy the source photos into the intake folder; symbolic links are not accepted.")
    if any(not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES for path in entries):
        raise ValueError("The intake folder must be flat and contain only supported image files.")
    files = sorted(entries)
    by_name = {}
    for path in files:
        name = path.name.casefold()
        if name in by_name:
            raise ValueError(f"The intake folder has case-insensitive duplicate filenames: {path.name}")
        by_name[name] = path
    wanted = {row["New photo filename"].casefold() for row in records}
    missing = sorted(wanted - set(by_name))
    extra = sorted(set(by_name) - wanted)
    if missing or extra:
        details = []
        if missing:
            details.append(f"missing {len(missing)} planned files (for example {missing[0]})")
        if extra:
            details.append(f"found {len(extra)} unlisted images (for example {extra[0]})")
        raise ValueError("The intake folder must match the completed log exactly: " + "; ".join(details) + ".")

    digest_owners: dict[str, str] = {}
    metadata = []
    for record in records:
        source = by_name[record["New photo filename"].casefold()]
        digest = sha256(source)
        if digest in digest_owners:
            raise ValueError(f"Identical camera photos are recorded as {digest_owners[digest]} and {source.name}.")
        digest_owners[digest] = source.name
        sheet = Path(record["Grid photo"]).stem
        relative = Path(record["Split"].lower()) / record["Actual session"] / sheet / record["Shape"].lower() / source.name
        metadata.append({
            "batch": record["Suggested batch"], "split": record["Split"].lower(),
            "grid_photo": record["Grid photo"], "grid_row": record["Row"],
            "grid_column": record["Column"], "label": record["Shape"].lower(),
            "filename": source.name, "session": record["Actual session"],
            "photographer": record["Photographer"], "original_sha256": digest,
            "dataset_path": relative.as_posix(),
        })

    dataset_root.mkdir(parents=True, exist_ok=True)
    originals = dataset_root / "originals"
    capture_metadata = dataset_root / "capture-metadata.csv"
    if originals.is_symlink() or capture_metadata.exists() or capture_metadata.is_symlink():
        raise ValueError("The dataset already contains imported data. Use a new dataset root to avoid overwriting it.")
    if originals.exists() and (
        not originals.is_dir()
        or any(path.is_symlink() or path.is_file() for path in originals.rglob("*"))
    ):
        raise ValueError("The dataset already contains original photos. Use a new dataset root to avoid overwriting them.")

    with tempfile.TemporaryDirectory(prefix=".capture-import-", dir=dataset_root) as temp:
        stage = Path(temp)
        staged_originals = stage / "originals"
        for row in metadata:
            source = by_name[row["filename"].casefold()]
            destination = staged_originals / row["dataset_path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            if sha256(destination) != row["original_sha256"]:
                raise ValueError(f"A source photo changed while it was being copied: {source.name}")
        staged_metadata = stage / "capture-metadata.csv"
        with staged_metadata.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(metadata[0]))
            writer.writeheader()
            writer.writerows(metadata)
        if originals.exists():
            shutil.rmtree(originals)
        os.replace(staged_originals, originals)
        os.replace(staged_metadata, capture_metadata)
    return originals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checklist", type=Path, required=True)
    parser.add_argument("--photos", type=Path, required=True, help="Flat folder of the 320 captured image files")
    parser.add_argument("--dataset-root", type=Path, required=True)
    args = parser.parse_args()
    try:
        originals = import_photos(args.checklist, args.photos, args.dataset_root)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{error}\n")
    print(f"Imported {sum(EXPECTED_SPLIT_COUNTS.values())} original photos into {originals}")
    print(f"Capture notes: {args.dataset_root / 'capture-metadata.csv'}")


if __name__ == "__main__":
    main()
