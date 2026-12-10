"""CPU-only ONNX Runtime wrapper for the multi-shape YOLO detector (+5 bonus)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

from shape_lab import LABELS, LABEL_NAMES

PALETTE = {
    "circle": (49, 88, 189),    # blue
    "square": (6, 130, 114),    # teal
    "triangle": (196, 86, 36),  # warm orange
    "plus": (122, 62, 168),     # violet
}


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in original image pixels


def _letterbox(rgb: np.ndarray, size: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    h, w = rgb.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pad_w, pad_h = (size - nw) // 2, (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_h:pad_h + nh, pad_w:pad_w + nw] = resized
    return canvas, scale, (pad_w, pad_h)


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-9)
        order = rest[iou <= iou_threshold]
    return keep


class MultiShapeDetector:
    """Runs exported Ultralytics YOLO ONNX weights using pure ONNX Runtime."""

    def __init__(self, model_path: Path, imgsz: int = 640) -> None:
        self.model_path = Path(model_path)
        self.imgsz = imgsz
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        if len(shape) == 4 and isinstance(shape[2], int) and shape[2] > 0:
            self.imgsz = int(shape[2])

    def detect(self, image: Image.Image, *, conf: float = 0.35, iou: float = 0.45) -> list[Detection]:
        rgb = np.asarray(image.convert("RGB"))
        orig_h, orig_w = rgb.shape[:2]
        boxed, scale, (pad_w, pad_h) = _letterbox(rgb, self.imgsz)
        tensor = boxed.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        raw = self.session.run(None, {self.input_name: tensor})[0]
        # Ultralytics YOLO8/11 ONNX output shape: [1, 4 + num_classes, num_anchors]
        preds = raw[0]
        if preds.shape[0] == 4 + len(LABELS):
            preds = preds.T  # -> [N, 4 + C]
        xywh = preds[:, :4]
        class_scores = preds[:, 4:4 + len(LABELS)]
        class_ids = class_scores.argmax(axis=1)
        confs = class_scores[np.arange(len(preds)), class_ids]
        mask = confs >= conf
        if not np.any(mask):
            return []
        xywh = xywh[mask]
        confs = confs[mask]
        class_ids = class_ids[mask]
        boxes = np.empty_like(xywh)
        boxes[:, 0] = (xywh[:, 0] - xywh[:, 2] / 2 - pad_w) / scale
        boxes[:, 1] = (xywh[:, 1] - xywh[:, 3] / 2 - pad_h) / scale
        boxes[:, 2] = (xywh[:, 0] + xywh[:, 2] / 2 - pad_w) / scale
        boxes[:, 3] = (xywh[:, 1] + xywh[:, 3] / 2 - pad_h) / scale
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, orig_w)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, orig_h)
        keep = _nms(boxes, confs, iou)
        return [
            Detection(
                label=LABELS[int(class_ids[i])],
                confidence=float(confs[i]),
                box=tuple(float(v) for v in boxes[i]),
            )
            for i in keep
        ]

    @staticmethod
    def draw(image: Image.Image, detections: list[Detection]) -> Image.Image:
        annotated = image.convert("RGB").copy()
        draw = ImageDraw.Draw(annotated)
        width_px = max(2, round(min(annotated.size) * 0.004))
        font_size = max(13, round(min(annotated.size) * 0.024))
        try:
            font = ImageFont.load_default(size=font_size)
        except TypeError:
            font = ImageFont.load_default()
        for det in detections:
            x1, y1, x2, y2 = det.box
            color = PALETTE.get(det.label, (49, 88, 189))
            draw.rectangle((x1, y1, x2, y2), outline=color, width=width_px)
            text = f"{LABEL_NAMES[det.label]} {det.confidence:.0%}"
            tb = draw.textbbox((x1, y1), text, font=font)
            tw, th = tb[2] - tb[0] + 8, tb[3] - tb[1] + 6
            ty = max(0, y1 - th)
            draw.rectangle((x1, ty, x1 + tw, ty + th), fill=color)
            draw.text((x1 + 4, ty + 2), text, fill="white", font=font)
        return annotated
