"""Build a sheet-grouped YOLO multi-shape dataset from the audited A4 grid photos.

Uses the 47 portrait sheets in ``data/grid-audit/inspection.json``:
- val: the exact 4 validation sheets from ``reviewed-sheet-allocation.csv`` (zero leakage)
- test: the exact 4 held-out test sheets from ``reviewed-sheet-allocation.csv`` (zero leakage)
- train: the remaining 39 portrait sheets (16 pilot-train + 23 extra portrait sheets)

Tight symbol bounding boxes are extracted *inside* each cell's corners (excluding the
printed grid border) so YOLO learns the hand-drawn symbols themselves. To ensure the
detector also generalizes to free-form multi-shape drawings without grid lines (blank
paper, webcam snapshots, multi-shape canvas), we additionally synthesize blank-paper
multi-shape pages exclusively from the ``train`` split crops (plus a separate synthetic
free-form evaluation set built exclusively from ``test`` split crops).
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shape_lab import LABELS  # noqa: E402
from shape_lab.dataset import read_csv, read_json, write_json  # noqa: E402
from shape_lab.preprocess import _foreground, read_image  # noqa: E402

LABEL_TO_ID = {label: idx for idx, label in enumerate(LABELS)}


def _tight_symbol_box_in_cell(
    gray_full: np.ndarray,
    corners: list[list[float]],
    det_w: int,
    det_h: int,
) -> tuple[float, float, float, float] | None:
    """Find the tight symbol bbox in normalized [xc, yc, w, h] coords inside a grid cell."""
    img_h, img_w = gray_full.shape[:2]
    sx, sy = img_w / det_w, img_h / det_h
    pts = np.array([[p[0] * sx, p[1] * sy] for p in corners], dtype=np.float32)
    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    cw, ch = x1 - x0, y1 - y0
    # Inset by 11% to strip the printed square grid border cleanly
    ix0 = max(0, int(round(x0 + 0.11 * cw)))
    iy0 = max(0, int(round(y0 + 0.11 * ch)))
    ix1 = min(img_w, int(round(x1 - 0.11 * cw)))
    iy1 = min(img_h, int(round(y1 - 0.11 * ch)))
    if ix1 - ix0 < 20 or iy1 - iy0 < 20:
        return None
    patch = gray_full[iy0:iy1, ix0:ix1]
    sigma = min(18.0, max(3.0, min(patch.shape) * 0.05))
    smooth = cv2.GaussianBlur(patch, (3, 3), 0)
    bg = cv2.GaussianBlur(smooth, (0, 0), sigma)
    signal = cv2.subtract(bg, smooth)
    otsu, _ = cv2.threshold(signal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (signal >= max(8, min(32, otsu))).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    # Remove any border-touching speckles from residual grid lines
    n_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    ph, pw = mask.shape
    keep = np.zeros_like(mask)
    min_area = max(12, int(mask.size * 0.0005))
    for i in range(1, n_cc):
        bx, by, bw, bh, area = map(int, stats[i])
        if area < min_area:
            continue
        # Ignore thin lines right on the outer edge of the inset patch
        if (bx <= 1 or by <= 1 or bx + bw >= pw - 1 or by + bh >= ph - 1) and min(bw, bh) < 5:
            continue
        keep[cc_labels == i] = 1
    if int(keep.sum()) < min_area:
        # Fallback to slightly tighter cell center box
        return ((x0 + x1) / 2 / img_w, (y0 + y1) / 2 / img_h, (cw * 0.65) / img_w, (ch * 0.65) / img_h)
    rx, ry, rw, rh = cv2.boundingRect(keep)
    # Add small 6% padding around tight ink box
    pad = max(4.0, 0.06 * max(rw, rh))
    fx0 = max(0.0, ix0 + rx - pad)
    fy0 = max(0.0, iy0 + ry - pad)
    fx1 = min(float(img_w), ix0 + rx + rw + pad)
    fy1 = min(float(img_h), iy0 + ry + rh + pad)
    return ((fx0 + fx1) / 2 / img_w, (fy0 + fy1) / 2 / img_h, (fx1 - fx0) / img_w, (fy1 - fy0) / img_h)


def _extract_isolated_symbols(pilot_originals: Path, split: str) -> list[tuple[str, np.ndarray]]:
    """Load real ink cutouts from a specific split (zero cross-split leakage)."""
    items = []
    for label in LABELS:
        for path in sorted((pilot_originals / split).rglob(f"{label}/*.png")):
            img = read_image(path)
            gray = np.asarray(img.convert("L"))
            try:
                ink = _foreground(gray)
            except Exception:
                continue
            x, y, w, h = cv2.boundingRect(ink)
            if min(w, h) < 10:
                continue
            items.append((label, ink[y:y + h, x:x + w].copy()))
    return items


def _compose_blank_pages(
    symbols: list[tuple[str, np.ndarray]],
    out_images: Path,
    out_labels: Path,
    *,
    prefix: str,
    count: int,
    seed: int,
) -> int:
    """Synthesize blank-paper multi-shape pages (2-8 shapes, no grid lines)."""
    rng = np.random.default_rng(seed)
    written = 0
    for idx in range(count):
        W = int(rng.integers(640, 860))
        H = int(rng.integers(640, 960))
        # Realistic paper or clean white canvas (35% clean canvas for drawing-pad transfer)
        if rng.random() < 0.35:
            canvas = np.full((H, W, 3), 255.0, dtype=np.float32)
            ink_rgb = np.array([21.0, 39.0, 68.0])
        else:
            base = rng.uniform(210, 248)
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            grad = rng.uniform(-18, 18) * (xx / W - 0.5) + rng.uniform(-18, 18) * (yy / H - 0.5)
            tint = rng.uniform(-5, 5, size=(1, 1, 3))
            noise = rng.normal(0, rng.uniform(0.5, 2.2), (H, W, 1))
            canvas = np.clip(base + grad[:, :, None] + tint + noise, 120, 255)
            ink_rgb = rng.uniform(15, 75, size=3)

        target_n = int(rng.integers(2, 9))
        placed: list[tuple[int, float, float, float, float]] = []
        boxes_px: list[tuple[int, int, int, int]] = []
        for _ in range(target_n * 8):
            if len(placed) >= target_n:
                break
            label, ink = symbols[int(rng.integers(0, len(symbols)))]
            # Mild random scale and rotation
            side = int(rng.uniform(0.11, 0.28) * min(W, H))
            ih, iw = ink.shape
            scale = side / max(ih, iw)
            nw, nh = max(18, int(round(iw * scale))), max(18, int(round(ih * scale)))
            resized = cv2.resize(ink, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
            angle = float(rng.uniform(-18, 18))
            pad = max(nw, nh) // 3 + 4
            padded = cv2.copyMakeBorder(resized, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
            rot_m = cv2.getRotationMatrix2D((padded.shape[1] / 2, padded.shape[0] / 2), angle, 1.0)
            rotated = cv2.warpAffine(padded, rot_m, (padded.shape[1], padded.shape[0]))
            rx, ry, rw, rh = cv2.boundingRect((rotated > 25).astype(np.uint8))
            if min(rw, rh) < 16 or rw >= W - 40 or rh >= H - 40:
                continue
            patch = rotated[ry:ry + rh, rx:rx + rw]
            x0 = int(rng.integers(16, W - rw - 16))
            y0 = int(rng.integers(16, H - rh - 16))
            x1, y1 = x0 + rw, y0 + rh
            margin = 16
            if any(not (x1 + margin < ox0 or ox1 + margin < x0 or y1 + margin < oy0 or oy1 + margin < y0)
                   for ox0, oy0, ox1, oy1 in boxes_px):
                continue
            alpha = (patch.astype(np.float32) / 255.0) * float(rng.uniform(0.65, 1.0))
            alpha = np.clip(alpha, 0, 1)[:, :, None]
            region = canvas[y0:y1, x0:x1]
            canvas[y0:y1, x0:x1] = region * (1.0 - alpha) + ink_rgb * alpha
            boxes_px.append((x0, y0, x1, y1))
            bp = max(3.0, 0.05 * max(rw, rh))
            bx0, by0 = max(0.0, x0 - bp), max(0.0, y0 - bp)
            bx1, by1 = min(float(W), x1 + bp), min(float(H), y1 + bp)
            placed.append((LABEL_TO_ID[label], (bx0 + bx1) / 2 / W, (by0 + by1) / 2 / H,
                           (bx1 - bx0) / W, (by1 - by0) / H))
        if not placed:
            continue
        img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
        if rng.random() < 0.4:
            img = img.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.2, 0.8))))
        stem = f"{prefix}_{idx + 1:03d}"
        img.save(out_images / f"{stem}.jpg", quality=90)
        lines = [f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for cid, xc, yc, bw, bh in placed]
        (out_labels / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        written += 1
    return written


def _transform_symbol(
    ink: np.ndarray,
    side: int,
    angle: float,
    aspect_x: float = 1.0,
    dilate_px: int = 0,
) -> np.ndarray | None:
    """Resize, optionally stretch/thicken, and rotate a real ink cutout."""
    ih, iw = ink.shape
    scale = side / max(ih, iw)
    nw = max(18, int(round(iw * scale * aspect_x)))
    nh = max(18, int(round(ih * scale)))
    resized = cv2.resize(ink, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        resized = cv2.dilate(resized, k)
    pad = max(nw, nh) // 2 + 6
    padded = cv2.copyMakeBorder(resized, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    rot_m = cv2.getRotationMatrix2D((padded.shape[1] / 2, padded.shape[0] / 2), angle, 1.0)
    rotated = cv2.warpAffine(padded, rot_m, (padded.shape[1], padded.shape[0]))
    rx, ry, rw, rh = cv2.boundingRect((rotated > 25).astype(np.uint8))
    if min(rw, rh) < 16:
        return None
    return rotated[ry:ry + rh, rx:rx + rw]


def _compose_multiscale_nested_pages(
    symbols: list[tuple[str, np.ndarray]],
    out_images: Path,
    out_labels: Path,
    *,
    prefix: str,
    count: int,
    seed: int,
) -> int:
    """Train-only multi-scale + nested-shape pages (giant circles/squares with inner shapes, wide canvases)."""
    rng = np.random.default_rng(seed)
    by_label = {lbl: [ink for l, ink in symbols if l == lbl] for lbl in LABELS}
    outer_classes = ("circle", "square", "triangle")
    written = 0
    for idx in range(count):
        # 60% wide drawing-pad aspect (like 560x360), 40% square/portrait
        if rng.random() < 0.60:
            W = int(rng.integers(560, 840))
            H = int(rng.integers(360, 560))
        else:
            W = int(rng.integers(640, 860))
            H = int(rng.integers(640, 900))
        if rng.random() < 0.60:
            canvas = np.full((H, W, 3), 255.0, dtype=np.float32)
            ink_rgb = np.array([23.0, 37.0, 66.0])
        else:
            base = rng.uniform(212, 248)
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            grad = rng.uniform(-16, 16) * (xx / W - 0.5) + rng.uniform(-16, 16) * (yy / H - 0.5)
            tint = rng.uniform(-5, 5, size=(1, 1, 3))
            noise = rng.normal(0, rng.uniform(0.5, 2.0), (H, W, 1))
            canvas = np.clip(base + grad[:, :, None] + tint + noise, 130, 255)
            ink_rgb = rng.uniform(15, 70, size=3)

        placed: list[tuple[int, float, float, float, float]] = []
        boxes_px: list[tuple[int, int, int, int]] = []
        min_dim = min(W, H)

        def paste_patch(patch: np.ndarray, label: str, x0: int, y0: int, record_block: bool = True) -> None:
            rh, rw = patch.shape
            alpha = np.clip((patch.astype(np.float32) / 255.0) * float(rng.uniform(0.75, 1.0)), 0, 1)[:, :, None]
            region = canvas[y0:y0 + rh, x0:x0 + rw]
            canvas[y0:y0 + rh, x0:x0 + rw] = region * (1.0 - alpha) + ink_rgb * alpha
            if record_block:
                boxes_px.append((x0, y0, x0 + rw, y0 + rh))
            bp = max(3.0, 0.04 * max(rw, rh))
            bx0, by0 = max(0.0, x0 - bp), max(0.0, y0 - bp)
            bx1, by1 = min(float(W), x0 + rw + bp), min(float(H), y0 + rh + bp)
            placed.append((LABEL_TO_ID[label], (bx0 + bx1) / 2 / W, (by0 + by1) / 2 / H,
                           (bx1 - bx0) / W, (by1 - by0) / H))

        # 1. Place 1 (or occasionally 2) large/giant shapes, 75% with a nested inner shape!
        n_large = 1 if rng.random() < 0.78 else 2
        for _ in range(n_large * 6):
            if len(boxes_px) >= n_large:
                break
            outer_lbl = outer_classes[int(rng.integers(0, len(outer_classes)))]
            ink = by_label[outer_lbl][int(rng.integers(0, len(by_label[outer_lbl])))]
            side = int(rng.uniform(0.38, 0.64) * min_dim)
            aspect_x = float(rng.uniform(0.80, 1.38)) if outer_lbl == "circle" else float(rng.uniform(0.88, 1.15))
            angle = float(rng.uniform(-45, 45)) if outer_lbl != "triangle" else float(rng.uniform(-35, 35))
            dilate_px = int(rng.integers(0, 3))
            patch = _transform_symbol(ink, side, angle, aspect_x=aspect_x, dilate_px=dilate_px)
            if patch is None:
                continue
            rh, rw = patch.shape
            if rw >= W - 28 or rh >= H - 28:
                continue
            x0 = int(rng.integers(14, W - rw - 14))
            y0 = int(rng.integers(14, H - rh - 14))
            margin = 12
            if any(not (x0 + rw + margin < ox0 or ox1 + margin < x0 or y0 + rh + margin < oy0 or oy1 + margin < y0)
                   for ox0, oy0, ox1, oy1 in boxes_px):
                continue
            paste_patch(patch, outer_lbl, x0, y0, record_block=True)

            # Nest a smaller shape cleanly inside the large outer shape
            if rng.random() < 0.78:
                inner_lbl = LABELS[int(rng.integers(0, len(LABELS)))]
                inner_ink = by_label[inner_lbl][int(rng.integers(0, len(by_label[inner_lbl])))]
                inner_side = int(rng.uniform(0.24, 0.42) * min(rw, rh))
                inner_angle = float(rng.uniform(-40, 40))
                inner_patch = _transform_symbol(inner_ink, inner_side, inner_angle, dilate_px=int(rng.integers(0, 2)))
                if inner_patch is not None:
                    irh, irw = inner_patch.shape
                    if irw < rw * 0.62 and irh < rh * 0.62:
                        cx = x0 + rw // 2 + int(rng.integers(-max(1, rw // 12), max(2, rw // 12)))
                        cy = y0 + rh // 2 + int(rng.integers(-max(1, rh // 12), max(2, rh // 12)))
                        ix0 = max(x0 + 6, min(x0 + rw - irw - 6, cx - irw // 2))
                        iy0 = max(y0 + 6, min(y0 + rh - irh - 6, cy - irh // 2))
                        paste_patch(inner_patch, inner_lbl, ix0, iy0, record_block=False)

        # 2. Fill remaining canvas space with 2-5 varied small/medium shapes (including rotated/tilted)
        extra_target = len(boxes_px) + int(rng.integers(2, 6))
        for _ in range(36):
            if len(boxes_px) >= extra_target:
                break
            lbl, ink = symbols[int(rng.integers(0, len(symbols)))]
            side = int(rng.uniform(0.14, 0.34) * min_dim)
            angle = float(rng.uniform(-55, 55))
            aspect_x = float(rng.uniform(0.82, 1.22)) if lbl == "circle" else 1.0
            patch = _transform_symbol(ink, side, angle, aspect_x=aspect_x, dilate_px=int(rng.integers(0, 2)))
            if patch is None:
                continue
            rh, rw = patch.shape
            if rw >= W - 28 or rh >= H - 28:
                continue
            x0 = int(rng.integers(14, W - rw - 14))
            y0 = int(rng.integers(14, H - rh - 14))
            margin = 12
            if any(not (x0 + rw + margin < ox0 or ox1 + margin < x0 or y0 + rh + margin < oy0 or oy1 + margin < y0)
                   for ox0, oy0, ox1, oy1 in boxes_px):
                continue
            paste_patch(patch, lbl, x0, y0, record_block=True)

        if not placed:
            continue
        img = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
        if rng.random() < 0.35:
            img = img.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.2, 0.7))))
        stem = f"{prefix}_{idx + 1:03d}"
        img.save(out_images / f"{stem}.jpg", quality=90)
        lines = [f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for cid, xc, yc, bw, bh in placed]
        (out_labels / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--photos", type=Path, default=ROOT / "data" / "drive-grids")
    parser.add_argument("--audit", type=Path, default=ROOT / "data" / "grid-audit")
    parser.add_argument("--pilot", type=Path, default=ROOT / "data" / "grid-pilot")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "yolo-shapes")
    parser.add_argument("--synth-train", type=int, default=260)
    parser.add_argument("--synth-multiscale", type=int, default=160)
    parser.add_argument("--synth-val", type=int, default=30)
    parser.add_argument("--synth-test", type=int, default=40)
    args = parser.parse_args()

    if args.output.exists():
        shutil.rmtree(args.output)
    for split in ("train", "val", "test", "test_freeform"):
        (args.output / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.output / "labels" / split).mkdir(parents=True, exist_ok=True)

    inspection = read_json(args.audit / "inspection.json")
    allocation = {row["sheet"]: row for row in read_csv(args.pilot / "reviewed-sheet-allocation.csv")}

    val_sheets = {s for s, r in allocation.items() if r["split"] == "val"}
    test_sheets = {s for s, r in allocation.items() if r["split"] == "test"}
    assert not (val_sheets & test_sheets), "Val and test sheets must be disjoint."

    stats = Counter()
    sheet_splits: dict[str, str] = {}
    for sheet_info in inspection["sheets"]:
        if sheet_info["status"] != "grid_detected":
            continue
        sheet = sheet_info["sheet"]
        if sheet in test_sheets:
            split = "test"
        elif sheet in val_sheets:
            split = "val"
        else:
            split = "train"
        sheet_splits[sheet] = split

        img = read_image(args.photos / sheet_info["file"])
        img.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        gray = np.asarray(img.convert("L"))
        det_w, det_h = sheet_info["detection_dimensions"]

        excluded = set()
        if sheet in allocation and allocation[sheet].get("excluded_cells"):
            excluded = set(allocation[sheet]["excluded_cells"].split())

        label_lines = []
        for cell in sheet_info["cells"]:
            cell_pos = cell["cell"].rsplit("_", 1)[1]
            if cell["status"] != "ready" or cell_pos in excluded:
                continue
            box = _tight_symbol_box_in_cell(gray, cell["corners"], det_w, det_h)
            if box is None:
                continue
            cid = LABEL_TO_ID[cell["proposed_label"]]
            xc, yc, bw, bh = box
            label_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
            stats[f"real_{split}_boxes"] += 1
            stats[f"real_{split}_{cell['proposed_label']}"] += 1

        if not label_lines:
            continue
        img.save(args.output / "images" / split / f"{sheet}.jpg", quality=92)
        (args.output / "labels" / split / f"{sheet}.txt").write_text("\n".join(label_lines) + "\n", encoding="utf-8")
        stats[f"real_{split}_images"] += 1

    # Verify zero physical sheet overlap across splits
    train_real = {s for s, sp in sheet_splits.items() if sp == "train"}
    val_real = {s for s, sp in sheet_splits.items() if sp == "val"}
    test_real = {s for s, sp in sheet_splits.items() if sp == "test"}
    assert not (train_real & val_real) and not (train_real & test_real) and not (val_real & test_real)

    # Free-form non-grid synthetic pages strictly isolated per split
    for split, target_dir, count, seed in (
        ("train", "train", args.synth_train, 202601),
        ("val", "val", args.synth_val, 202602),
        ("test", "test_freeform", args.synth_test, 202603),
    ):
        symbols = _extract_isolated_symbols(args.pilot / "originals", split)
        n = _compose_blank_pages(
            symbols,
            args.output / "images" / target_dir,
            args.output / "labels" / target_dir,
            prefix=f"freeform_{split}",
            count=count,
            seed=seed,
        )
        stats[f"freeform_{target_dir}_images"] = n
        if split == "train" and args.synth_multiscale > 0:
            n_ms = _compose_multiscale_nested_pages(
                symbols,
                args.output / "images" / "train",
                args.output / "labels" / "train",
                prefix="multiscale_train",
                count=args.synth_multiscale,
                seed=202609,
            )
            stats["multiscale_nested_train_images"] = n_ms

    # Write data.yaml files (one for main val/real-test, one for freeform-test)
    yaml_text = (
        f"path: {args.output.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: circle\n"
        "  1: square\n"
        "  2: triangle\n"
        "  3: plus\n"
    )
    (args.output / "data.yaml").write_text(yaml_text, encoding="utf-8")
    (args.output / "data_freeform.yaml").write_text(
        yaml_text.replace("test: images/test", "test: images/test_freeform"), encoding="utf-8"
    )
    write_json(args.output / "yolo_dataset_summary.json", {
        "labels": list(LABELS),
        "real_sheets": {"train": sorted(train_real), "val": sorted(val_real), "test": sorted(test_real)},
        "counts": dict(sorted(stats.items())),
    })
    print("Prepared YOLO dataset:", dict(sorted(stats.items())), flush=True)


if __name__ == "__main__":
    main()
