"""The deterministic image transform shared by training and the demo."""

from __future__ import annotations

import io
import warnings
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

from shape_lab import IMAGE_SIZE

register_heif_opener(thumbnails=False)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".heic", ".heif"}
MAX_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 28_000_000
PREPROCESS_VERSION = 1


class ImageInputError(ValueError):
    """An image cannot be safely or usefully classified."""


@dataclass(frozen=True)
class PreparedShape:
    original: Image.Image
    crop: np.ndarray
    # Tight full-resolution ink map (before the 32 x 32 resize). The unknown-shape
    # guard measures corners, angles, and closure here, where they are still crisp.
    ink: np.ndarray | None = None

    @property
    def tensor(self) -> np.ndarray:
        return self.crop[None, None, :, :].astype(np.float32) / 255.0

    def display_crop(self) -> Image.Image:
        image = ImageOps.invert(Image.fromarray(self.crop))
        return image.resize((256, 256), Image.Resampling.NEAREST)


def read_image(source: bytes | Path) -> Image.Image:
    if isinstance(source, Path):
        if source.stat().st_size > MAX_BYTES:
            raise ImageInputError("Choose an image smaller than 16 MB.")
        source = source.read_bytes()
    if not source:
        raise ImageInputError("Choose a nonempty JPEG, PNG, or HEIC image.")
    if len(source) > MAX_BYTES:
        raise ImageInputError("Choose an image smaller than 16 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(source)) as decoded:
                if decoded.format not in {"JPEG", "PNG", "HEIF"}:
                    raise ImageInputError("Use a JPEG, PNG, or HEIC image.")
                if decoded.width * decoded.height > MAX_PIXELS:
                    raise ImageInputError("Choose an image smaller than 28 megapixels.")
                oriented = ImageOps.exif_transpose(decoded)
                rgba = oriented.convert("RGBA")
                white = Image.new("RGBA", rgba.size, "white")
                return Image.alpha_composite(white, rgba).convert("RGB")
    except ImageInputError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise ImageInputError("Choose an image smaller than 28 megapixels.") from error
    except (OSError, ValueError, EOFError, UnidentifiedImageError) as error:
        raise ImageInputError("This image could not be read. Try another JPEG, PNG, or HEIC image.") from error


def _foreground(gray: np.ndarray) -> np.ndarray:
    shortest = min(gray.shape)
    sigma = min(26.0, max(3.0, shortest * 0.035))
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    background = cv2.GaussianBlur(smooth, (0, 0), sigma)
    signal = cv2.subtract(background, smooth)
    otsu, _ = cv2.threshold(signal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (signal >= max(7, min(32, otsu))).astype(np.uint8)
    radius = min(7, max(1, round(shortest * 0.008)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    linked = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(linked)

    minimum = max(8, round(gray.size * 0.00006))
    height, width = gray.shape
    candidates = []
    edge_found = False
    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index])
        if area < minimum or max(w, h) < max(12, shortest * 0.055):
            continue
        if min(x, y, width - x - w, height - y - h) <= 2:
            edge_found = True
            continue
        candidates.append((area, index, x, y, w, h))
    if not candidates:
        if edge_found:
            raise ImageInputError("Include the whole shape with a little paper around it.")
        raise ImageInputError("No clear shape found. Use darker strokes or a closer photo.")

    candidates.sort(reverse=True)
    area, index, x, y, w, h = candidates[0]
    keep = [index]
    gap = max(4, round(min(w, h) * 0.22))
    for other_area, other_index, ox, oy, ow, oh in candidates[1:]:
        if other_area < area * 0.085:
            break
        nearby = max(x - ox - ow, ox - x - w, y - oy - oh, oy - y - h) <= gap
        if nearby:
            keep.append(other_index)
        elif other_area >= area * 0.25:
            raise ImageInputError("More than one mark stands out. Frame a single shape and try again.")

    foreground = (np.isin(labels, keep) & (mask > 0)).astype(np.uint8)
    if int(foreground.sum()) < minimum:
        raise ImageInputError("The strokes are too faint or small to classify.")
    ink = np.zeros_like(signal)
    values = signal[foreground > 0].astype(np.float32)
    ink[foreground > 0] = np.clip(values * (255.0 / max(15.0, np.quantile(values, 0.90))), 0, 255)
    return ink


def prepare_shape(source: bytes | Path | Image.Image) -> PreparedShape:
    original = source.copy() if isinstance(source, Image.Image) else read_image(source)
    original.thumbnail((960, 960), Image.Resampling.LANCZOS)
    gray = np.asarray(original.convert("L"))
    if min(gray.shape) < 24:
        raise ImageInputError("Use an image at least 24 pixels across.")
    if np.median(gray) < 64:
        raise ImageInputError("Use dark ink on a light background.")
    ink = _foreground(gray)
    x, y, width, height = cv2.boundingRect(ink)
    if min(width, height) < 4 or min(width, height) / max(width, height) < 0.18:
        raise ImageInputError("Draw a complete circle, square, triangle, or plus.")

    drawing = ink[y:y + height, x:x + width]
    scale = (IMAGE_SIZE - 8) / max(width, height)
    out_w = max(1, round(width * scale))
    out_h = max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(drawing, (out_w, out_h), interpolation=interpolation)
    crop = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    left, top = (IMAGE_SIZE - out_w) // 2, (IMAGE_SIZE - out_h) // 2
    crop[top:top + out_h, left:left + out_w] = resized
    return PreparedShape(original, crop, drawing.copy())
