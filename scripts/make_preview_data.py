"""Create a deterministic, explicitly labeled engineering dataset."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shape_lab import LABELS  # noqa: E402


def sketch(rng: np.random.Generator, label: str, *, clean: bool = False) -> Image.Image:
    width, height = (320, 320) if clean else (int(rng.integers(244, 345)), int(rng.integers(244, 345)))
    span = min(width, height)
    base = rng.uniform(205, 248)
    row, col = np.mgrid[0:height, 0:width].astype(float)
    light = rng.uniform(-23, 23) * (col / width - 0.5) + rng.uniform(-23, 23) * (row / height - 0.5)
    noise = rng.normal(0, rng.uniform(0.25, 2.3), (height, width))
    background = np.full((height, width), 253) if clean else np.clip(base + light + noise, 100, 255)
    image = Image.fromarray(background.astype(np.uint8))
    pen = ImageDraw.Draw(image)
    center = np.array([width / 2, height / 2]) + rng.uniform(-0.07, 0.07, 2) * span
    radius = rng.uniform(0.19, 0.32) * span
    thickness = int(rng.integers(3, 12))
    ink = int(rng.integers(29, 142)) if not clean else 38
    theta = rng.uniform(-0.29, 0.29)
    rotation = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    stretch = rng.uniform(0.80, 1.15, 2)

    if label == "circle":
        angle = np.linspace(0, 2 * math.pi, 61, endpoint=False)
        wobble = 1 + rng.uniform(-0.07, 0.07) * np.sin(angle * 3 + rng.uniform(0, 6))
        points = np.column_stack((np.cos(angle), np.sin(angle))) * wobble[:, None]
        strokes = [np.vstack((points, points[:1]))]
    elif label in {"square", "triangle"}:
        vertices = {
            "square": [(-0.82, -0.82), (0.82, -0.82), (0.82, 0.82), (-0.82, 0.82)],
            "triangle": [(0, -1.0), (0.91, 0.73), (-0.91, 0.73)],
        }
        vertices = np.array(vertices[label]) + rng.uniform(-0.13, 0.13, (len(vertices[label]), 2))
        strokes = [np.vstack((vertices, vertices[:1]))]
    else:
        t = rng.uniform(-0.10, 0.10, 6)
        strokes = [
            np.array([(-rng.uniform(0.7, 1.0), t[0]), (t[1], 0), (rng.uniform(0.7, 1.0), t[2])]),
            np.array([(t[3], -rng.uniform(0.7, 1.0)), (0, t[4]), (t[5], rng.uniform(0.7, 1.0))]),
        ]
    for stroke in strokes:
        pixels = (stroke * stretch * radius) @ rotation.T + center
        pen.line([tuple(v) for v in pixels], fill=ink, width=thickness, joint="curve")
    if not clean:
        image = image.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.2, 1.2))))
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--examples", type=Path)
    args = parser.parse_args()
    if (args.root / "originals").exists():
        parser.error("Choose a new preview data directory.")
    rng = np.random.default_rng(20261205)
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "procedural-preview.txt").write_text("Generated geometry for development.\n", encoding="utf-8")
    for split, count in (("train", 56), ("val", 12), ("test", 12)):
        for label in LABELS:
            for index in range(count):
                batch = f"{split}-{1 + index // 14:02d}"
                directory = args.root / "originals" / split / batch / batch / label
                directory.mkdir(parents=True, exist_ok=True)
                sketch(rng, label).save(directory / f"{label}_{index + 1:03d}.jpg", quality=88)
    if args.examples:
        args.examples.mkdir(parents=True, exist_ok=True)
        for label in LABELS:
            sketch(rng, label, clean=True).save(args.examples / f"{label}.png")


if __name__ == "__main__":
    main()
