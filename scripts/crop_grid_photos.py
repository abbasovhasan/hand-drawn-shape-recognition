"""Inspect printed drawing grids and build a sheet-grouped photo pilot."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shape_lab import LABELS, SPLITS  # noqa: E402
from shape_lab.dataset import file_digest, prepare_dataset, read_csv, read_json, write_csv, write_json  # noqa: E402
from shape_lab.preprocess import IMAGE_SUFFIXES, ImageInputError, prepare_shape, read_image  # noqa: E402

PORTRAIT_ORDER = ("square", "triangle", "circle", "plus")
ALLOCATION = {"train": 56, "val": 12, "test": 12}
CELL_FIELDS = ("cell", "sheet", "proposed_label", "status", "issue", "image")
TRACE_FIELDS = ("cell", "split", "label", "sheet", "session", "grid_file", "grid_sha256",
                "capture_time_exif", "row", "column", "detection_width", "detection_height",
                "box_corners_xy", "file", "file_sha256")
SOURCE_AUDIT_FIELDS = (
    "source_file", "sha256", "capture_time_exif", "session", "width", "height",
    "inspection_status", "pilot_status", "pilot_split", "selected_crops", "course_eligibility", "note",
)


def _arrange(boxes: list[tuple]) -> list[tuple] | None:
    for typical in sorted((box[0] for box in boxes), reverse=True):
        plausible = [box for box in boxes if 0.76 * typical <= box[0] <= 1.25 * typical]
        if len(plausible) < 20:
            continue
        plausible.sort(key=lambda box: box[1][1])
        for start in range(len(plausible) - 19):
            window = plausible[start:start + 20]
            layout = [sorted(window[i:i + 4], key=lambda box: box[1][0]) for i in range(0, 20, 4)]
            y = np.array([[point[1][1] for point in row] for row in layout])
            x = np.array([[point[1][0] for point in row] for row in layout])
            if (np.ptp(y, axis=1).max() <= typical * 0.51
                and np.all((np.diff(x, axis=1) > typical * 0.77) & (np.diff(x, axis=1) < typical * 1.52))
                and np.all((np.diff(y, axis=0) > typical * 0.77) & (np.diff(y, axis=0) < typical * 1.52))
                and np.abs(np.diff(x, axis=0)).max() <= typical * 0.45):
                return [entry for row in layout for entry in row]
    return None


def detect_boxes(image: Image.Image) -> list[tuple] | None:
    gray = np.ascontiguousarray(image.convert("L"))
    for neighborhood, contrast in ((31, 9), (37, 6), (51, 8), (31, 13)):
        mask = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, neighborhood, contrast,
        )
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            box = cv2.minAreaRect(contour)
            center, (w, h), _ = box
            area = w * h
            if not gray.size * 0.0075 < area < gray.size * 0.039:
                continue
            if min(w, h) / max(w, h) < 0.68 or cv2.contourArea(contour) / area < 0.78:
                continue
            candidates.append((area**0.5, center, cv2.boxPoints(box)))
        distinct = []
        for item in sorted(candidates, key=lambda box: box[0], reverse=True):
            if all(np.linalg.norm(np.subtract(item[1], current[1])) > current[0] * 0.41 for current in distinct):
                distinct.append(item)
        if layout := _arrange(distinct):
            return layout
    return None


def _crop(image: np.ndarray, points: np.ndarray) -> Image.Image:
    sums = points.sum(axis=1)
    difference = np.diff(points, axis=1).ravel()
    ordered = points[[sums.argmin(), difference.argmin(), sums.argmax(), difference.argmax()]]
    square = np.array([[0, 0], [159, 0], [159, 159], [0, 159]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(ordered.astype(np.float32), square)
    straight = cv2.warpPerspective(image, matrix, (160, 160), borderValue=(245, 245, 245))
    return Image.fromarray(straight[13:-13, 13:-13])


def _timestamp(path: Path) -> str:
    with Image.open(path) as photo:
        exif = photo.getexif()
        return str(exif.get_ifd(ExifTags.IFD.Exif).get(36867) or exif.get(306) or "")


def _sessions(sources: list[dict]) -> None:
    same_session = 0
    previous = None
    for item in sorted(sources, key=lambda row: row["capture_time_exif"]):
        value = item["capture_time_exif"]
        if not value:
            item["session"] = "exif-unknown"
            continue
        stamp = datetime.strptime(value, "%Y:%m:%d %H:%M:%S")
        if previous is None or stamp - previous > timedelta(minutes=20):
            same_session += 1
        item["session"] = f"{stamp:%Y%m%d}-capture-{same_session:02d}"
        previous = stamp


def _contact(review: Path, sources: list[dict], normal: bool = False) -> None:
    inspected = [item for item in sources if item["status"] == "grid_detected"]
    width = 1380
    font = ImageFont.load_default(size=16)
    for start in range(0, len(inspected), 7):
        page = inspected[start:start + 7]
        sheet = Image.new("RGB", (width, 78 * len(page) + 35), "#eaf0f8")
        draw = ImageDraw.Draw(sheet)
        draw.text((10, 7), "Five rows, each in left-to-right drawing order", font=font, fill="#172542")
        for i, item in enumerate(page):
            y = 35 + i * 78
            draw.text((10, y + 14), item["sheet"], font=font, fill="#172542")
            for j, cell in enumerate(item["cells"]):
                x = 105 + j * 63
                source = review / cell["image"]
                if normal and cell["status"] == "ready":
                    source = review / "normalized" / f"{cell['cell']}.png"
                with Image.open(source) as tile:
                    sheet.paste(tile.resize((56, 56)), (x, y))
                if cell["status"] != "ready":
                    draw.rectangle((x, y, x + 55, y + 55), outline="#bc4a24", width=3)
                draw.text((x, y + 56), cell["cell"].rsplit("_", 1)[1], font=font, fill="#172542")
        suffix = "normalized" if normal else "crops"
        sheet.save(review / f"{suffix}_{1 + start // 7:02d}.jpg", quality=89)


def inspect(photos: Path, review: Path) -> None:
    cv2.setNumThreads(2)
    directory = review / "chips"
    normalized = review / "normalized"
    directory.mkdir(parents=True, exist_ok=True)
    normalized.mkdir(exist_ok=True)
    sources = []
    for path in sorted(photos.iterdir()):
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file():
            continue
        item = {"sheet": path.stem, "file": path.name, "sha256": file_digest(path),
                "capture_time_exif": _timestamp(path), "status": "grid_unresolved", "cells": []}
        sources.append(item)
        with Image.open(path) as raw:
            item["dimensions"] = list(raw.size)
        image = read_image(path)
        if image.width > image.height:
            item["status"] = "landscape_reserve"
            continue
        image.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        item["detection_dimensions"] = list(image.size)
        boxes = detect_boxes(image)
        if not boxes:
            continue
        item["status"] = "grid_detected"
        rgb = np.asarray(image)
        for index, (_, _, points) in enumerate(boxes):
            row, column = divmod(index, 4)
            cell_id = f"{path.stem}_r{row + 1}c{column + 1}"
            relative = f"chips/{cell_id}.png"
            chip = _crop(rgb, points)
            chip.save(review / relative)
            cell = {"cell": cell_id, "sheet": path.stem, "proposed_label": PORTRAIT_ORDER[column],
                    "status": "ready", "issue": "", "image": relative, "row": row + 1, "column": column + 1,
                    "corners": points.round(2).tolist()}
            try:
                crop = prepare_shape(chip).crop
                Image.fromarray(255 - crop).save(normalized / f"{cell_id}.png")
            except ImageInputError as error:
                cell["status"] = "excluded"
                cell["issue"] = str(error)
            item["cells"].append(cell)
    _sessions(sources)
    write_json(review / "inspection.json", {"sheets": sources})
    write_csv(review / "cell-review.csv", CELL_FIELDS, [
        {key: cell[key] for key in CELL_FIELDS} for item in sources for cell in item["cells"]
    ])
    _contact(review, sources)
    _contact(review, sources, normal=True)
    print("Source sheets", Counter(item["status"] for item in sources), flush=True)
    print("Camera sessions", Counter(item["session"] for item in sources), flush=True)
    print("Cells", Counter(cell["status"] for item in sources for cell in item["cells"]), flush=True)


def build(review: Path, decisions: Path, destination: Path) -> None:
    sources = {item["sheet"]: item for item in read_json(review / "inspection.json")["sheets"]}
    choices = read_csv(decisions)
    if len({row["sheet"] for row in choices}) != len(choices):
        raise ValueError("Use one split row per physical sheet in the allocation.")
    if (destination / "originals").exists():
        raise ValueError("Choose a new destination for this pilot.")
    exclusions = Counter()
    candidates = {split: {label: [] for label in LABELS} for split in SPLITS}
    for row in choices:
        split = row["split"]
        if split not in SPLITS:
            raise ValueError("Use train, val, or test in the reviewed allocation.")
        info = sources[row["sheet"]]
        order = tuple(row["column_order"].split()) if row.get("column_order", "").strip() else PORTRAIT_ORDER
        if sorted(order) != sorted(LABELS):
            raise ValueError(f"Provide all four class labels for {row['sheet']}.")
        skipped = set(row.get("excluded_cells", "").split())
        for cell in info["cells"]:
            if cell["status"] != "ready" or cell["cell"].rsplit("_", 1)[1] in skipped:
                exclusions[split] += 1
                continue
            label = order[cell["column"] - 1]
            candidates[split][label].append((info, cell))
    for split, n in ALLOCATION.items():
        for label in LABELS:
            if len(candidates[split][label]) < n:
                raise ValueError(f"{split}/{label} has {len(candidates[split][label])} accepted cells. Need {n}.")

    trace = []
    for split, count in ALLOCATION.items():
        for label in LABELS:
            # Round robin by sheet so the tail of the allocation is represented.
            pool = candidates[split][label]
            pool.sort(key=lambda group: group[1]["row"])
            for item, cell in pool[:count]:
                relative = Path(split, item["session"], item["sheet"], label, f"{cell['cell']}.png")
                target = destination / "originals" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(review / cell["image"], target)
                dims = item["detection_dimensions"]
                trace.append({
                    "cell": cell["cell"], "split": split, "label": label, "sheet": item["sheet"],
                    "session": item["session"], "grid_file": item["file"], "grid_sha256": item["sha256"],
                    "capture_time_exif": item["capture_time_exif"], "row": cell["row"], "column": cell["column"],
                    "detection_width": dims[0], "detection_height": dims[1],
                    "box_corners_xy": json.dumps(cell["corners"], separators=(",", ":")),
                    "file": relative.as_posix(), "file_sha256": file_digest(target),
                })
    write_csv(destination / "photo-provenance.csv", TRACE_FIELDS, trace)
    shutil.copyfile(decisions, destination / "reviewed-sheet-allocation.csv")
    split_by_sheet = {row["sheet"]: row["split"] for row in choices}
    crops_by_source = Counter(row["grid_file"] for row in trace)
    audit_rows = []
    for item in read_json(review / "inspection.json")["sheets"]:
        used = crops_by_source.get(item["file"], 0)
        split = split_by_sheet.get(item["sheet"], "")
        if used:
            pilot_status = "selected_grid_crops"
            note = f"{used} visually reviewed crops assigned to {split}."
        elif item["status"] == "landscape_reserve":
            pilot_status = "landscape_reserve"
            note = "Kept in the private source archive; not allocated to this grid pilot."
        else:
            pilot_status = "not_allocated"
            note = "Not allocated to this pilot; this does not mark the source photo as unusable."
        audit_rows.append({
            "source_file": item["file"], "sha256": item["sha256"],
            "capture_time_exif": item["capture_time_exif"], "session": item["session"],
            "width": item["dimensions"][0], "height": item["dimensions"][1],
            "inspection_status": item["status"], "pilot_status": pilot_status,
            "pilot_split": split, "selected_crops": used,
            "course_eligibility": "grid-crop pilot only; instructor approval required",
            "note": note,
        })
    write_csv(destination / "source-photo-audit.csv", SOURCE_AUDIT_FIELDS, audit_rows)
    write_json(destination / "grid-pilot.json", {
        "kind": "grid-pilot", "source_photos_audited": len(sources), "derived_images": len(trace),
        "preparation": "Perspective-corrected printed box with borders trimmed. Visual review preceded split.",
        "sessions": sorted({row["session"] for row in trace}), "split_unit": "physical sheet",
        "sheets_per_split": {split: len({row["sheet"] for row in trace if row["split"] == split}) for split in SPLITS},
        "manual_or_automatic_rejections": dict(exclusions),
        "official_photo_eligibility": "Requires the instructor's approval for original multi-symbol grid photos.",
    })
    path = prepare_dataset(destination, "grid-pilot", len(sources))
    print(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.photos and not args.decisions:
        inspect(args.photos, args.review)
    elif args.decisions and args.output:
        build(args.review, args.decisions, args.output)
    else:
        parser.error("Pass --photos for inspection, or --decisions and --output to build the pilot.")


if __name__ == "__main__":
    main()
