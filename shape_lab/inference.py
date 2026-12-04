"""Load an exported pair and run CPU inference without training dependencies."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from shape_lab import IMAGE_SIZE, LABELS
from shape_lab.preprocess import PREPROCESS_VERSION, PreparedShape


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    scores: dict[str, float]


class ModelPair:
    arms = ("real_only", "augmented")

    def __init__(self, directory: Path):
        self.directory = directory
        self.metadata = json.loads((directory / "bundle.json").read_text(encoding="utf-8"))
        if tuple(self.metadata["labels"]) != LABELS or self.metadata["preprocess_version"] != PREPROCESS_VERSION:
            raise ValueError("The weights and image preprocessing version are incompatible.")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.models = {}
        for arm in self.arms:
            model = self.metadata["models"][arm]
            path = directory / model["file"]
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != model["sha256"]:
                    raise ValueError(f"The model file for {arm} has changed.")
            self.models[arm] = ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"],
            )

    def predict(self, image: PreparedShape) -> dict[str, Prediction]:
        tensor = image.tensor
        if tensor.shape != (1, 1, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError("Expected a single preprocessed 32 by 32 shape.")
        predictions = {}
        for arm, session in self.models.items():
            logits = session.run(["logits"], {"image": tensor})[0][0]
            scores = np.exp(logits - logits.max())
            scores /= scores.sum()
            index = int(scores.argmax())
            predictions[arm] = Prediction(LABELS[index], float(scores[index]), dict(zip(LABELS, map(float, scores))))
        return predictions
