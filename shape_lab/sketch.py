"""Hand-drawn style shape renderer used by the unknown-shape benchmark and YOLO pages.

Every shape is drawn as wobbly polyline strokes with a random pen width, slight overshoot
at the closing corner, random rotation and lighting, so the renderings resemble mouse or
phone-photo drawings rather than perfect vector graphics.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

KNOWN = ("circle", "square", "triangle", "plus")
UNKNOWN = (
    "trapezoid", "right_trapezoid", "parallelogram", "rhombus", "long_rectangle", "pentagon",
    "hexagon", "star", "heart", "arrow", "crescent", "semicircle", "zigzag", "spiral", "scribble",
    "t_shape", "l_shape", "figure_eight", "flat_ellipse", "open_square", "house", "asterisk",
)


def _wobble(points: np.ndarray, rng: np.random.Generator, amount: float, closed: bool) -> np.ndarray:
    path = np.vstack((points, points[:1])) if closed else points
    dense = []
    for a, b in zip(path[:-1], path[1:]):
        steps = max(2, int(np.linalg.norm(b - a) / 0.04))
        t = np.linspace(0, 1, steps, endpoint=False)[:, None]
        dense.append(a + (b - a) * t)
    dense.append(path[-1:])
    dense = np.vstack(dense)
    n = len(dense)
    phase = rng.uniform(0, 2 * np.pi, 3)
    s = np.linspace(0, 1, n)
    noise = sum(np.sin(2 * np.pi * f * s + p) / f for f, p in zip((1.5, 3.0, 5.5), phase))
    tangent = np.gradient(dense, axis=0)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    return dense + normal * (noise * amount)[:, None]


def _polygon(count: int, rng: np.random.Generator, start: float = -math.pi / 2) -> np.ndarray:
    angles = start + np.arange(count) * 2 * math.pi / count
    return np.column_stack((np.cos(angles), np.sin(angles)))


def strokes_for(kind: str, rng: np.random.Generator) -> list[tuple[np.ndarray, bool]]:
    """Return (points, closed) strokes in a roughly [-1, 1] box."""
    j = lambda shape, s=0.06: rng.uniform(-s, s, shape)  # noqa: E731
    if kind == "circle":
        a = np.linspace(0, 2 * math.pi, 72, endpoint=False)
        squash = rng.uniform(0.75, 1.0)
        return [(np.column_stack((np.cos(a), squash * np.sin(a))), True)]
    if kind == "square":
        return [(np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)], float) * 0.85 + j((4, 2)), True)]
    if kind == "triangle":
        return [(np.array([(0, -1), (0.95, 0.75), (-0.95, 0.75)]) + j((3, 2)), True)]
    if kind == "plus":
        t = j(4, 0.08)
        return [(np.array([(-1, t[0]), (1, t[1])]), False), (np.array([(t[2], -1), (t[3], 1)]), False)]
    if kind == "trapezoid":
        top = rng.uniform(0.3, 0.62)
        return [(np.array([(-top, -0.75), (top, -0.75), (1, 0.75), (-1, 0.75)]) + j((4, 2), 0.04), True)]
    if kind == "right_trapezoid":
        top = rng.uniform(0.0, 0.35)
        return [(np.array([(-1, -0.8), (top, -0.8), (1, 0.8), (-1, 0.8)]) + j((4, 2), 0.04), True)]
    if kind == "parallelogram":
        skew = rng.uniform(0.45, 0.75)
        return [(np.array([(-1 + skew, -0.7), (1, -0.7), (1 - skew, 0.7), (-1, 0.7)]) + j((4, 2), 0.04), True)]
    if kind == "rhombus":
        w = rng.uniform(0.45, 0.62)
        return [(np.array([(0, -1), (w, 0), (0, 1), (-w, 0)]) + j((4, 2), 0.03), True)]
    if kind == "long_rectangle":
        h = rng.uniform(0.25, 0.42)
        return [(np.array([(-1, -h), (1, -h), (1, h), (-1, h)]) + j((4, 2), 0.03), True)]
    if kind == "pentagon":
        return [(_polygon(5, rng) + j((5, 2), 0.04), True)]
    if kind == "hexagon":
        return [(_polygon(6, rng, 0) + j((6, 2), 0.03), True)]
    if kind == "star":
        outer = _polygon(5, rng)
        inner = _polygon(5, rng, -math.pi / 2 + math.pi / 5) * rng.uniform(0.38, 0.5)
        return [(np.vstack([v for pair in zip(outer, inner) for v in pair]), True)]
    if kind == "heart":
        t = np.linspace(0, 2 * math.pi, 90, endpoint=False)
        x = 16 * np.sin(t) ** 3
        y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
        return [(np.column_stack((x, y)) / 17, True)]
    if kind == "arrow":
        return [(np.array([(-1, 0), (1, 0)]), False), (np.array([(0.45, -0.5), (1, 0), (0.45, 0.5)]), False)]
    if kind == "crescent":
        a = np.linspace(-0.6 * math.pi, 0.6 * math.pi, 40)
        outer = np.column_stack((np.cos(a), np.sin(a)))
        inner = np.column_stack((0.35 + 0.6 * np.cos(a[::-1]), 0.85 * np.sin(a[::-1])))
        return [(np.vstack((outer, inner)), True)]
    if kind == "semicircle":
        a = np.linspace(math.pi, 2 * math.pi, 40)
        return [(np.column_stack((np.cos(a), 0.4 + np.sin(a))), True)]
    if kind == "zigzag":
        xs = np.linspace(-1, 1, int(rng.integers(5, 9)))
        return [(np.column_stack((xs, np.where(np.arange(len(xs)) % 2, 0.6, -0.6))), False)]
    if kind == "spiral":
        t = np.linspace(0, 5 * math.pi, 140)
        r = t / t.max()
        return [(np.column_stack((r * np.cos(t), r * np.sin(t))), False)]
    if kind == "scribble":
        pts = np.cumsum(rng.normal(0, 0.35, (int(rng.integers(10, 18)), 2)), axis=0)
        pts -= pts.mean(axis=0)
        pts /= np.abs(pts).max()
        return [(pts, False)]
    if kind == "t_shape":
        return [(np.array([(-1, -0.9), (1, -0.9)]), False), (np.array([(0, -0.9), (0, 1)]), False)]
    if kind == "l_shape":
        return [(np.array([(-0.6, -1), (-0.6, 1), (0.8, 1)]), False)]
    if kind == "figure_eight":
        a = np.linspace(0, 2 * math.pi, 50, endpoint=False)
        c = np.column_stack((0.5 * np.cos(a), 0.5 * np.sin(a)))
        return [(c + (0, -0.5), True), (c + (0, 0.5), True)]
    if kind == "flat_ellipse":
        a = np.linspace(0, 2 * math.pi, 72, endpoint=False)
        return [(np.column_stack((np.cos(a), rng.uniform(0.22, 0.36) * np.sin(a))), True)]
    if kind == "open_square":
        return [(np.array([(-0.85, -0.85), (0.85, -0.85), (0.85, 0.85), (-0.85, 0.85), (-0.85, 0.05)]), False)]
    if kind == "house":
        return [(np.array([(-0.8, -0.1), (0, -1), (0.8, -0.1), (0.8, 1), (-0.8, 1)]) + j((5, 2), 0.03), True)]
    if kind == "asterisk":
        lines = []
        for angle in (0, math.pi / 3, 2 * math.pi / 3):
            d = np.array([math.cos(angle), math.sin(angle)])
            lines.append((np.vstack((-d, d)), False))
        return lines
    raise ValueError(kind)


def render(kind: str, rng: np.random.Generator, size: int = 360, *, rotation: float | None = None,
           photo: bool = False) -> Image.Image:
    """Render one hand-drawn style symbol on paper."""
    if photo:
        base = rng.uniform(200, 248)
        y, x = np.mgrid[0:size, 0:size] / size - 0.5
        background = base + rng.uniform(-20, 20) * x + rng.uniform(-20, 20) * y + rng.normal(0, 1.5, (size, size))
        image = Image.fromarray(np.clip(background, 90, 255).astype(np.uint8)).convert("RGB")
    else:
        image = Image.new("RGB", (size, size), "white")
    pen = ImageDraw.Draw(image)
    theta = rng.uniform(-0.3, 0.3) if rotation is None else rotation
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    scale = size * rng.uniform(0.26, 0.36)
    center = size / 2 + rng.uniform(-0.06, 0.06, 2) * size
    width = int(rng.integers(3, 10))
    ink = tuple(int(v) for v in rng.integers(15, 70, 3)) if photo else (21, 39, 68)
    for points, closed in strokes_for(kind, rng):
        path = _wobble(points, rng, rng.uniform(0.008, 0.025), closed)
        if closed and rng.random() < 0.5:
            path = np.vstack((path, path[1:4]))  # overshoot the closing corner
        pixels = (path * scale) @ rot.T + center
        pen.line([tuple(p) for p in pixels], fill=ink, width=width, joint="curve")
    if photo:
        image = image.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.3, 1.0))))
    return image
