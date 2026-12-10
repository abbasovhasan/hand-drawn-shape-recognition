"""Unknown-shape guard: reject drawings that are not one of the four course classes.

A four-way softmax always picks circle, square, triangle, or plus, even for a trapezoid,
a star, or a scribble. This module adds three independent checks that run after the
classifiers and never change the controlled CNN experiment:

1. Geometry measured on the full-resolution ink map (corners, angles, closure, fill).
2. Reconstruction error of the class-conditioned VAE for the predicted class.
3. Distance of the CNN's penultimate features from the class centroid, plus confidence.

Thresholds for the statistical signals come from the real training and validation crops
(``ood_calibration.json`` in the model bundle). Geometry limits are documented constants
checked against every real crop by ``scripts/benchmark_ood.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

# Geometry limits. Each was checked against all 320 real crops (see benchmark_ood.py);
# they are deliberately loose for genuine hand-drawn shapes and tight on what makes a
# shape a *different* shape (a trapezoid's unequal bases, a pentagon's fifth corner).
LIMITS = {
    "closed_min": 0.18,              # interior hole / hull area for outline shapes (loose closing)
    "outline_holes_max": 1,          # single closed loop (rejects figure-eights)
    "outline_defect_max": 0.30,      # max inward indentation / radius (rejects hearts, stars, crescents)
    "square_angle_tolerance": 21.0,  # degrees from 90 for each quad corner (real max: 18.1)
    "square_opposite_ratio": 0.75,   # shorter / longer of each pair of opposite sides (real min: 0.83)
    "square_aspect_min": 0.62,       # adjacent sides: a long rectangle is not a square (real min: 0.73)
    "square_quad_fit": 0.88,         # quad area / hull area (real min: 0.92)
    "square_corners_max": 5,
    "triangle_fill_min": 0.86,       # hull area / min enclosing triangle area (real p5: 0.96)
    "triangle_corners_max": 4,       # measured on convex hull (ignores tiny pen overshoots)
    "triangle_solidity_min": 0.76,   # rejects deeply indented shapes (hearts, arrows)
    "circle_circularity_min": 0.84,  # 4 pi A / P^2 of convex hull (real min: 0.90)
    "circle_ellipse_fit_min": 0.90,  # hull area / fitted ellipse area (real min: 0.95)
    "circle_aspect_min": 0.52,       # real min: 0.62
    "circle_corners_max": 2,
    "plus_closed_max": 0.12,
    "plus_solidity_max": 0.48,       # real max: 0.26; a plus leaves 4 open quadrants
    "plus_center_ink": True,
    "plus_arms_min": 4,              # real min: 4 (rejects T-shape, L-shape, arrows)
    "plus_arms_max": 5,
    "plus_arm_spread_max": 42.0,     # max deviation of the 4 arm gaps from 90 deg
}

_WORK = 200  # normalized long side for geometry, in pixels


@dataclass
class OODResult:
    known: bool
    label: str
    reasons: list[str] = field(default_factory=list)
    geometry: dict = field(default_factory=dict)
    signals: dict = field(default_factory=dict)

    @property
    def headline(self) -> str:
        return "Recognized shape" if self.known else "Unknown shape — not a circle, square, triangle, or plus"


def _normalize(ink: np.ndarray) -> np.ndarray:
    mask = (ink > 40).astype(np.uint8) * 255
    height, width = mask.shape
    scale = _WORK / max(height, width)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    mask = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
    mask = cv2.copyMakeBorder(mask, 14, 14, 14, 14, cv2.BORDER_CONSTANT, value=0)
    return (mask > 90).astype(np.uint8)


def _resample(contour: np.ndarray, count: int = 160) -> np.ndarray:
    points = contour.reshape(-1, 2).astype(np.float64)
    closed = np.vstack((points, points[:1]))
    steps = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    distance = np.concatenate(([0.0], np.cumsum(steps)))
    if distance[-1] <= 0:
        return points[:1].repeat(count, axis=0)
    targets = np.linspace(0, distance[-1], count, endpoint=False)
    return np.column_stack([np.interp(targets, distance, closed[:, i]) for i in range(2)])


def _corners(contour: np.ndarray, count: int = 160, window: int = 7, threshold: float = 47.0) -> int:
    """Count sharp turns along a closed outline (a circle has none, a square four)."""
    points = _resample(contour, count)
    kernel = np.exp(-0.5 * (np.arange(-3, 4) / 1.5) ** 2)
    kernel /= kernel.sum()
    padded = np.vstack((points[-3:], points, points[:3]))
    smooth = np.column_stack([np.convolve(padded[:, i], kernel, mode="valid") for i in range(2)])
    before = smooth - np.roll(smooth, window, axis=0)
    after = np.roll(smooth, -window, axis=0) - smooth
    a1 = np.arctan2(before[:, 1], before[:, 0])
    a2 = np.arctan2(after[:, 1], after[:, 0])
    turn = np.degrees(np.abs((a2 - a1 + np.pi) % (2 * np.pi) - np.pi))
    peaks = 0
    for i in range(count):
        if turn[i] < threshold:
            continue
        neighborhood = turn[[(i + d) % count for d in range(-window, window + 1)]]
        if turn[i] >= neighborhood.max() and not np.any(neighborhood[window + 1:] == turn[i]):
            peaks += 1
    return peaks


def _quad(hull: np.ndarray) -> np.ndarray | None:
    perimeter = cv2.arcLength(hull, True)
    for fraction in np.linspace(0.01, 0.14, 27):
        approx = cv2.approxPolyDP(hull, fraction * perimeter, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float64)
        if len(approx) < 4:
            return None
    return None


def _arms(mask: np.ndarray, center: tuple[float, float], radius: float) -> tuple[int, float]:
    """Count ink crossings on rings around the centroid (a plus crosses four times).

    Returns the most common crossing count and, for four crossings, the largest deviation
    of the angular gaps from 90 degrees (a plus has evenly spaced arms).
    """
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    counts, spreads = [], []
    for factor in (0.55, 0.7, 0.85):
        r = radius * factor
        xs = np.clip(np.round(center[0] + r * np.cos(angles)).astype(int), 0, mask.shape[1] - 1)
        ys = np.clip(np.round(center[1] + r * np.sin(angles)).astype(int), 0, mask.shape[0] - 1)
        ring = mask[ys, xs] > 0
        starts = np.flatnonzero(ring & ~np.roll(ring, 1))
        ends = np.flatnonzero(~ring & np.roll(ring, 1))
        counts.append(len(starts))
        if len(starts) == 4 and len(ends) == 4:
            mids = []
            for s in starts:
                e = ends[ends > s][0] if np.any(ends > s) else ends[0] + 360
                mids.append(((s + e) / 2) % 360)
            mids = np.sort(mids)
            gaps = np.diff(np.concatenate((mids, mids[:1] + 360)))
            spreads.append(float(np.abs(gaps - 90).max()))
    values, frequency = np.unique(counts, return_counts=True)
    count = int(values[frequency.argmax()]) if frequency.max() > 1 else int(np.median(counts))
    return count, (min(spreads) if spreads else 180.0)


def _closure(mask: np.ndarray, size: int) -> tuple[np.ndarray, tuple, np.ndarray]:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    return closed, contours, hierarchy


def geometry(ink: np.ndarray | None) -> dict:
    """Measure rotation-invariant shape properties of a tight ink crop."""
    if ink is None or ink.size == 0 or int((ink > 40).sum()) < 12:
        return {"valid": False}
    mask = _normalize(ink)
    closed, contours, hierarchy = _closure(mask, 11)
    if not contours:
        return {"valid": False}
    hull = cv2.convexHull(np.vstack(contours))
    hull_area = float(cv2.contourArea(hull))
    hull_perimeter = float(cv2.arcLength(hull, True))
    if hull_area < 50 or hull_perimeter <= 0:
        return {"valid": False}

    holes = [float(cv2.contourArea(c)) for i, c in enumerate(contours) if hierarchy[0][i][3] != -1]
    hole = max(holes, default=0.0)
    # A looser closing bridges a small pen gap in an otherwise closed outline.
    loose_closed, loose_contours, loose_hierarchy = _closure(mask, 25)
    loose_hole = max((float(cv2.contourArea(c)) for i, c in enumerate(loose_contours)
                      if loose_hierarchy[0][i][3] != -1), default=0.0)
    filled = np.zeros_like(closed)
    outer = [c for i, c in enumerate(contours) if hierarchy[0][i][3] == -1]
    cv2.drawContours(filled, outer, -1, 1, thickness=cv2.FILLED)
    largest = max(outer, key=cv2.contourArea)
    loose_outer = [c for i, c in enumerate(loose_contours) if loose_hierarchy[0][i][3] == -1]
    defect_contour = largest if hole / hull_area >= LIMITS["closed_min"] else max(loose_outer, key=cv2.contourArea)
    ink_only = float(mask.sum())
    radius_equivalent = math.sqrt(hull_area / math.pi)
    defect = 0.0
    if len(defect_contour) >= 5:
        indices = cv2.convexHull(defect_contour, returnPoints=False)
        try:
            defects = cv2.convexityDefects(defect_contour, indices)
        except cv2.error:
            defects = None
        if defects is not None:
            defect = float(defects[:, 0, 3].max()) / 256.0 / radius_equivalent

    (_, _), (rw, rh), _ = cv2.minAreaRect(hull)
    triangle_area, _ = cv2.minEnclosingTriangle(hull.astype(np.float32))
    moments = cv2.moments(hull)
    cx, cy = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
    if len(hull) >= 5:
        (_, _), (ea, eb), _ = cv2.fitEllipse(hull)
        ellipse_area = math.pi * ea * eb / 4
        ellipse_fit = min(hull_area, ellipse_area) / max(hull_area, ellipse_area)
    else:
        ellipse_fit = 0.0

    arms, arm_spread = _arms(mask, (cx, cy), radius_equivalent)
    result = {
        "valid": True,
        "closed": hole / hull_area,
        "closed_loose": loose_hole / hull_area,
        "holes": sum(area > 0.04 * hull_area for area in holes),
        "solidity": float(filled.sum()) / hull_area,
        "ink_fill": ink_only / hull_area,
        "circularity": 4 * math.pi * hull_area / hull_perimeter ** 2,
        "rect_fill": hull_area / max(rw * rh, 1e-6),
        "aspect": min(rw, rh) / max(rw, rh, 1e-6),
        "triangle_fill": hull_area / max(float(triangle_area), 1e-6),
        "ellipse_fit": ellipse_fit,
        "defect": defect,
        "corners": _corners(largest if hole / hull_area >= LIMITS["closed_min"] else hull),
        "hull_corners": _corners(hull),
        "arms": arms,
        "arm_spread": arm_spread,
    }
    radius = max(4, round(0.08 * _WORK))
    x0, y0 = int(cx) - radius, int(cy) - radius
    result["center_ink"] = bool(mask[max(0, y0):y0 + 2 * radius, max(0, x0):x0 + 2 * radius].any())

    quad = _quad(hull)
    if quad is not None:
        sides = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
        angles = []
        for i in range(4):
            a, b, c = quad[i - 1], quad[i], quad[(i + 1) % 4]
            u, v = a - b, c - b
            cosine = np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9)
            angles.append(math.degrees(math.acos(np.clip(cosine, -1, 1))))
        result.update({
            "quad_fit": float(cv2.contourArea(quad.astype(np.float32))) / hull_area,
            "quad_angle_error": float(max(abs(angle - 90) for angle in angles)),
            "quad_opposite": float(min(min(sides[0], sides[2]) / max(sides[0], sides[2]),
                                       min(sides[1], sides[3]) / max(sides[1], sides[3]))),
            "quad_aspect": float(min(sides[0] + sides[2], sides[1] + sides[3])
                                 / max(sides[0] + sides[2], sides[1] + sides[3])),
            "quad_min_side": float(sides.min() / sides.max()),
        })
    return result


def check_geometry(label: str, g: dict, limits: dict = LIMITS) -> list[str]:
    """Return human-readable reasons why the drawing is not a valid ``label``."""
    if not g.get("valid"):
        return ["The strokes are too small to measure the outline."]
    reasons = []
    closed_area = max(g["closed"], g.get("closed_loose", 0.0))
    if label == "square":
        if closed_area < limits["closed_min"]:
            reasons.append("The outline is open, but a square is a closed shape.")
        if g.get("holes", 1) > limits["outline_holes_max"]:
            reasons.append("The drawing has multiple enclosed loops, unlike a square.")
        if g.get("defect", 0.0) > limits["outline_defect_max"]:
            reasons.append("The outline curves inward too deeply for a square.")
        if "quad_fit" not in g or g["quad_fit"] < limits["square_quad_fit"]:
            reasons.append("The outline does not fit a four-sided polygon.")
        else:
            if g["quad_angle_error"] > limits["square_angle_tolerance"]:
                reasons.append(
                    f"A corner is {g['quad_angle_error']:.0f}° away from a right angle "
                    "(slanted sides, like a trapezoid or parallelogram)."
                )
            if g["quad_opposite"] < limits["square_opposite_ratio"]:
                reasons.append(
                    f"Opposite sides differ in length (ratio {g['quad_opposite']:.2f}); "
                    "this looks like a trapezoid, not a square."
                )
            if g["quad_aspect"] < limits["square_aspect_min"]:
                reasons.append(f"The sides are too unequal for a square (aspect {g['quad_aspect']:.2f}).")
        if g["hull_corners"] > limits["square_corners_max"]:
            reasons.append(f"The outline has {g['hull_corners']} corners; a square has four.")
    elif label == "triangle":
        if closed_area < limits["closed_min"]:
            reasons.append("The outline is open, but a triangle is a closed shape.")
        if g.get("holes", 1) > limits["outline_holes_max"]:
            reasons.append("The drawing has multiple enclosed loops, unlike a triangle.")
        if g.get("defect", 0.0) > limits["outline_defect_max"]:
            reasons.append("The outline has a deep inward notch (like a heart or star), not a triangle.")
        if g["triangle_fill"] < limits["triangle_fill_min"]:
            reasons.append(f"The outline does not fill a triangle (fit {g['triangle_fill']:.2f}).")
        if g["hull_corners"] > limits["triangle_corners_max"]:
            reasons.append(f"The outline has {g['hull_corners']} corners; a triangle has three.")
        elif g["hull_corners"] == 4 and g.get("quad_min_side", 0.0) >= 0.24 and g["triangle_fill"] < 0.93:
            reasons.append("The outline has four clear sides (like a trapezoid), not a triangle.")
        if g["closed"] >= limits["closed_min"] and g["solidity"] < limits["triangle_solidity_min"]:
            reasons.append("The outline is indented too much to be a triangle.")
    elif label == "circle":
        if closed_area < limits["closed_min"]:
            reasons.append("The outline is open, but a circle is a closed loop.")
        if g.get("holes", 1) > limits["outline_holes_max"]:
            reasons.append("The drawing has multiple enclosed loops (like a figure-eight), not a circle.")
        if g.get("defect", 0.0) > limits["outline_defect_max"]:
            reasons.append("The outline pinches inward (like a heart or crescent), not a circle.")
        if g["circularity"] < limits["circle_circularity_min"]:
            reasons.append(f"The outline is not round enough (circularity {g['circularity']:.2f}).")
        if g["ellipse_fit"] < limits["circle_ellipse_fit_min"]:
            reasons.append(f"The outline does not follow an ellipse (fit {g['ellipse_fit']:.2f}).")
        if g["aspect"] < limits["circle_aspect_min"]:
            reasons.append(f"The loop is too elongated for a circle (aspect {g['aspect']:.2f}).")
        if g["hull_corners"] > limits["circle_corners_max"]:
            reasons.append(f"The outline has {g['hull_corners']} sharp corners; a circle has none.")
    elif label == "plus":
        if g["closed"] > limits["plus_closed_max"]:
            reasons.append("The strokes enclose an area, but a plus is two crossing lines.")
        if g["solidity"] > limits["plus_solidity_max"]:
            reasons.append("The ink fills its outline too much for two crossing strokes.")
        if limits["plus_center_ink"] and not g["center_ink"]:
            reasons.append("The strokes do not cross near the middle.")
        if not limits["plus_arms_min"] <= g["arms"] <= limits["plus_arms_max"]:
            reasons.append(f"The drawing has {g['arms']} arms around its centre; a plus has four.")
        elif g["arms"] == 4 and g.get("arm_spread", 0.0) > limits["plus_arm_spread_max"]:
            reasons.append("The four arms are unevenly spaced around the centre for a plus.")
    return reasons


def _flag(value: float, threshold: float, higher_is_worse: bool = True) -> dict:
    flagged = value > threshold if higher_is_worse else value < threshold
    return {"value": float(value), "threshold": float(threshold), "flag": bool(flagged)}


def assess(label: str, ink: np.ndarray | None, *, confidence: float | None = None,
           reconstruction: float | None = None, feature_distance: float | None = None,
           calibration: dict | None = None, limits: dict = LIMITS) -> OODResult:
    """Combine geometry with the calibrated statistical signals.

    A drawing is unknown when the geometry contradicts the predicted class, or when at
    least two of the three statistical signals fall outside the range observed on real
    validation drawings. Either signal family alone explains the decision to the user.
    """
    g = geometry(ink)
    reasons = check_geometry(label, g, limits)
    signals = {}
    statistical = []
    calibration = calibration or {}
    per_class = calibration.get("classes", {}).get(label, {})
    if reconstruction is not None and "reconstruction" in per_class:
        signals["reconstruction"] = _flag(reconstruction, per_class["reconstruction"])
        if signals["reconstruction"]["flag"]:
            statistical.append("The generator cannot rebuild this drawing as a typical "
                               f"{label} (reconstruction error {reconstruction:.3f}).")
    if feature_distance is not None and "feature_distance" in per_class:
        signals["feature_distance"] = _flag(feature_distance, per_class["feature_distance"])
        if signals["feature_distance"]["flag"]:
            statistical.append("The CNN features are far from every real "
                               f"{label} it was trained on (distance {feature_distance:.2f}).")
    if confidence is not None and "confidence" in calibration:
        signals["confidence"] = _flag(confidence, calibration["confidence"], higher_is_worse=False)
        if signals["confidence"]["flag"]:
            statistical.append(f"The classifier is unsure ({confidence:.0%} confidence).")
    if len(statistical) >= 2:
        reasons.extend(statistical)
    return OODResult(known=not reasons, label=label, reasons=reasons, geometry=g, signals=signals)
