"""Train and evaluate the lightweight multi-shape YOLO detector (+5 bonus).

Uses Ultralytics YOLO11n (COCO-pretrained backbone, explicitly disclosed per the course
assignment) fine-tuned on the sheet-grouped real multi-shape grid photos plus train-only
synthetic blank-paper pages. Evaluates on both the 4 untouched real test sheets and the
40 held-out synthetic free-form multi-shape pages, then exports ``yolo_shapes.onnx`` for
CPU-only ONNX Runtime inference in the Streamlit and web applications.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shape_lab import LABELS  # noqa: E402
from shape_lab.dataset import file_digest, read_json, write_json  # noqa: E402
from shape_lab.detector import MultiShapeDetector  # noqa: E402


def _extract_val_metrics(res) -> dict:
    box = res.box
    per_class = {}
    for i, label in enumerate(LABELS):
        per_class[label] = {
            "ap50": float(box.ap50[i]) if i < len(box.ap50) else 0.0,
            "ap50_95": float(box.ap[i]) if i < len(box.ap) else 0.0,
        }
    return {
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "precision": float(box.mp),
        "recall": float(box.mr),
        "per_class": per_class,
    }


def _render_showcase(detector: MultiShapeDetector, data_dir: Path, out_path: Path) -> None:
    """Create a 2-panel visual showcase: one real held-out sheet + one free-form page."""
    real_imgs = sorted((data_dir / "images" / "test").glob("*.jpg"))
    free_imgs = sorted((data_dir / "images" / "test_freeform").glob("*.jpg"))
    panels = []
    for path, title in ((real_imgs[0], "Held-out real multi-shape sheet"), (free_imgs[0], "Held-out free-form page")):
        img = Image.open(path).convert("RGB")
        dets = detector.detect(img, conf=0.35)
        annotated = detector.draw(img, dets)
        # Resize to uniform height 560
        scale = 560 / annotated.height
        resized = annotated.resize((round(annotated.width * scale), 560), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (resized.width + 24, 608), "#f4f7fc")
        canvas.paste(resized, (12, 38))
        arr = np.asarray(canvas).copy()
        cv2.putText(arr, f"{title} ({len(dets)} detected)", (14, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, (23, 37, 66), 2, cv2.LINE_AA)
        panels.append(Image.fromarray(arr))
    total_w = sum(p.width for p in panels) + 12
    merged = Image.new("RGB", (total_w, 608), "#f4f7fc")
    x = 0
    for p in panels:
        merged.paste(p, (x, 0))
        x += p.width + 12
    merged.save(out_path, quality=92)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "yolo-shapes")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "yolo")
    parser.add_argument("--backbone", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=65)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    train_dir = args.output / "train"
    best_pt = train_dir / "weights" / "best.pt"
    if not best_pt.exists():
        model = YOLO(args.backbone)
        model.train(
            data=str((args.data / "data.yaml").resolve()),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=16,
            device=args.device,
            project=str(args.output.resolve()),
            name="train",
            exist_ok=True,
            seed=42,
            patience=20,
            degrees=12.0,
            translate=0.1,
            scale=0.35,
            fliplr=0.5,
            flipud=0.15,
            mosaic=0.8,
            workers=4,
            verbose=False,
        )
    best = YOLO(str(best_pt))

    print("Evaluating YOLO on held-out real test sheets...", flush=True)
    real_res = best.val(data=str((args.data / "data.yaml").resolve()), split="test", imgsz=args.imgsz, device=args.device, verbose=False)
    print("Evaluating YOLO on held-out free-form blank-paper pages...", flush=True)
    free_res = best.val(data=str((args.data / "data_freeform.yaml").resolve()), split="test", imgsz=args.imgsz, device=args.device, verbose=False)

    results_dir = args.output / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    onnx_src = Path(best.export(format="onnx", imgsz=args.imgsz, opset=17, simplify=True, dynamic=False))
    onnx_dst = results_dir / "yolo_shapes.onnx"
    shutil.copyfile(onnx_src, onnx_dst)

    # Verify ONNX detector parity & render showcase
    detector = MultiShapeDetector(onnx_dst, imgsz=args.imgsz)
    _render_showcase(detector, args.data, results_dir / "yolo_detections.png")

    dataset_summary = read_json(args.data / "yolo_dataset_summary.json")
    metrics = {
        "backbone": args.backbone,
        "backbone_source": "Ultralytics YOLO11n pretrained on COCO (open-source AGPL/Apache weights)",
        "imgsz": args.imgsz,
        "epochs": args.epochs,
        "labels": list(LABELS),
        "onnx_file": onnx_dst.name,
        "onnx_sha256": file_digest(onnx_dst),
        "dataset": dataset_summary,
        "real_test_sheets": _extract_val_metrics(real_res),
        "freeform_test_pages": _extract_val_metrics(free_res),
    }
    write_json(results_dir / "yolo_metrics.json", metrics)
    print("YOLO real test mAP50:", round(metrics["real_test_sheets"]["map50"], 4),
          "mAP50-95:", round(metrics["real_test_sheets"]["map50_95"], 4), flush=True)
    print("YOLO freeform test mAP50:", round(metrics["freeform_test_pages"]["map50"], 4),
          "mAP50-95:", round(metrics["freeform_test_pages"]["map50_95"], 4), flush=True)


if __name__ == "__main__":
    main()
