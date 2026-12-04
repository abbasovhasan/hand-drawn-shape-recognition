"""Training and inference for the hand-drawn shape project."""

LABELS = ("circle", "square", "triangle", "plus")
LABEL_NAMES = dict(zip(LABELS, ("Circle", "Square", "Triangle", "Plus")))
IMAGE_SIZE = 32
SPLITS = ("train", "val", "test")
