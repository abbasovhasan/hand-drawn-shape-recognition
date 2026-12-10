"""CPU-only ONNX Runtime inference, Grad-CAM explainability, OOD guard, and live cVAE."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from shape_lab import IMAGE_SIZE, LABELS
from shape_lab.ood import OODResult, assess as assess_ood
from shape_lab.preprocess import PREPROCESS_VERSION, PreparedShape


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    scores: dict[str, float]
    features: np.ndarray | None = None
    conv_map: np.ndarray | None = None


def _verified_session(path: Path, expected_sha256: str, options: ort.SessionOptions) -> ort.InferenceSession:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise ValueError(f"Model file changed: {path.name}")
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


class LiveCVAE:
    """Interactive ONNX wrapper for live cVAE sampling and smooth class morphing."""

    def __init__(self, decoder_session: ort.InferenceSession, pca: dict) -> None:
        self.session = decoder_session
        self.pca = pca
        self.latent_size = int(pca.get("latent_size", 16))

    def _raw_crop(self, z: np.ndarray, cond: np.ndarray) -> np.ndarray:
        pixels = self.session.run(["pixels"], {
            "latent": z.astype(np.float32)[None],
            "condition": cond.astype(np.float32)[None],
        })[0][0, 0]
        return np.clip(np.round(pixels * 255.0), 0, 255).astype(np.uint8)

    def latent_from_sliders(self, label: str, offsets: list[float], seed: int | None = None, noise: float = 0.0) -> np.ndarray:
        info = self.pca["classes"][label]
        z = np.array(info["mean"], dtype=np.float32)
        comps = np.array(info["components"], dtype=np.float32)
        stds = np.array(info["stds"], dtype=np.float32)
        for i, val in enumerate(offsets[:len(stds)]):
            z = z + float(val) * float(stds[i]) * comps[i]
        if noise > 0.0:
            rng = np.random.default_rng(seed)
            z = z + rng.normal(0.0, noise, size=z.shape).astype(np.float32)
        return z

    def sample(self, label: str, offsets: list[float], *, seed: int = 0, noise: float = 0.0) -> tuple[Image.Image, np.ndarray]:
        z = self.latent_from_sliders(label, offsets, seed=seed, noise=noise)
        cond = np.zeros(len(LABELS), dtype=np.float32)
        cond[LABELS.index(label)] = 1.0
        crop = self._raw_crop(z, cond)
        display = ImageOps.invert(Image.fromarray(crop)).resize((256, 256), Image.Resampling.NEAREST)
        return display, crop

    def morph(self, label_a: str, label_b: str, alpha: float, *, seed: int = 0) -> tuple[Image.Image, np.ndarray]:
        za = np.array(self.pca["classes"][label_a]["mean"], dtype=np.float32)
        zb = np.array(self.pca["classes"][label_b]["mean"], dtype=np.float32)
        if seed > 0:
            rng = np.random.default_rng(seed)
            delta = rng.normal(0.0, 0.35, size=za.shape).astype(np.float32)
            za = za + delta
            zb = zb + delta
        z = (1.0 - alpha) * za + alpha * zb
        cond = np.zeros(len(LABELS), dtype=np.float32)
        cond[LABELS.index(label_a)] += 1.0 - alpha
        cond[LABELS.index(label_b)] += alpha
        crop = self._raw_crop(z, cond)
        display = ImageOps.invert(Image.fromarray(crop)).resize((256, 256), Image.Resampling.NEAREST)
        return display, crop


class ModelPair:
    arms = ("real_only", "augmented")

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.metadata = json.loads((self.directory / "bundle.json").read_text(encoding="utf-8"))
        if tuple(self.metadata["labels"]) != LABELS or self.metadata["preprocess_version"] != PREPROCESS_VERSION:
            raise ValueError("The weights and image preprocessing version are incompatible.")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.models: dict[str, ort.InferenceSession] = {}
        self._outputs: dict[str, list[str]] = {}
        for arm in self.arms:
            info = self.metadata["models"][arm]
            sess = _verified_session(self.directory / info["file"], info["sha256"], options)
            self.models[arm] = sess
            self._outputs[arm] = [out.name for out in sess.get_outputs()]

        extras = self.metadata.get("extras", {})
        self.cam_weights: dict[str, np.ndarray] = {}
        if "cam_weights" in extras:
            cam_info = extras["cam_weights"]
            cam_path = self.directory / cam_info["file"]
            with cam_path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != cam_info["sha256"]:
                    raise ValueError("CAM weights file changed.")
            with np.load(cam_path) as data:
                self.cam_weights = {k: data[k].copy() for k in data.files}

        self.cvae_recon: ort.InferenceSession | None = None
        if "cvae_recon" in extras:
            rec_info = extras["cvae_recon"]
            self.cvae_recon = _verified_session(self.directory / rec_info["file"], rec_info["sha256"], options)

        self.ood_calibration: dict | None = None
        if "ood_calibration" in extras and (self.directory / extras["ood_calibration"]).is_file():
            self.ood_calibration = json.loads((self.directory / extras["ood_calibration"]).read_text(encoding="utf-8"))

        self.live_cvae: LiveCVAE | None = None
        if "cvae_decoder" in extras and "cvae_pca" in extras:
            dec_info = extras["cvae_decoder"]
            pca_path = self.directory / extras["cvae_pca"]
            if pca_path.is_file():
                dec_sess = _verified_session(self.directory / dec_info["file"], dec_info["sha256"], options)
                self.live_cvae = LiveCVAE(dec_sess, json.loads(pca_path.read_text(encoding="utf-8")))

    def predict(self, image: PreparedShape) -> dict[str, Prediction]:
        tensor = image.tensor
        if tensor.shape != (1, 1, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError("Expected a single preprocessed 32 by 32 shape.")
        predictions = {}
        for arm, session in self.models.items():
            names = self._outputs[arm]
            outs = session.run(names, {"image": tensor})
            by_name = dict(zip(names, outs))
            logits = by_name["logits"][0]
            scores = np.exp(logits - logits.max())
            scores /= scores.sum()
            index = int(scores.argmax())
            predictions[arm] = Prediction(
                LABELS[index],
                float(scores[index]),
                dict(zip(LABELS, map(float, scores))),
                features=by_name["features"][0] if "features" in by_name else None,
                conv_map=by_name["conv_map"][0] if "conv_map" in by_name else None,
            )
        return predictions

    def _best_dihedral_recon(self, tensor: np.ndarray, cls_idx: int) -> tuple[float, np.ndarray]:
        """Evaluate cVAE reconstruction across all 8 dihedral (D4) rotations/flips.

        Circles, squares, triangles, and plus signs are mathematically invariant under 90-degree
        rotations and mirror flips; taking the minimum weighted MSE lets mirrored right triangles
        and sideways triangles pass while keeping trapezoids, stars, and other OOD shapes rejected.
        """
        cond = np.zeros((1, len(LABELS)), dtype=np.float32)
        cond[0, cls_idx] = 1.0
        base = tensor[0, 0]
        best_err = float("inf")
        best_recon_aligned = None
        for flip in (False, True):
            src = np.fliplr(base) if flip else base
            for k in range(4):
                view = np.ascontiguousarray(np.rot90(src, k), dtype=np.float32)
                x = view[None, None, :, :]
                recon = self.cvae_recon.run(["reconstruction"], {"image": x, "condition": cond})[0]
                weight = 1.0 + 2.0 * (x > 0.2)
                err = float(((x - recon) ** 2 * weight).mean())
                if err < best_err:
                    best_err = err
                    # Map reconstruction back to the user's drawn orientation for visual display
                    r = np.rot90(recon[0, 0], -k)
                    best_recon_aligned = np.fliplr(r) if flip else r
        assert best_recon_aligned is not None
        return best_err, best_recon_aligned

    def assess_ood(self, image: PreparedShape, predictions: dict[str, Prediction]) -> OODResult:
        """Run the 3-signal Unknown-Shape Guard (geometry + D4 cVAE recon + CNN feature distance)."""
        primary = predictions["real_only"]
        label = primary.label
        cls_idx = LABELS.index(label)

        recon_err = None
        if self.cvae_recon is not None:
            recon_err, _ = self._best_dihedral_recon(image.tensor, cls_idx)

        feat_dist = None
        if primary.features is not None and self.ood_calibration:
            c_info = self.ood_calibration.get("classes", {}).get(label)
            if c_info and "centroid" in c_info:
                c = np.array(c_info["centroid"], dtype=np.float32)
                c_unit = c / max(float(np.linalg.norm(c)), 1e-8)
                # Dihedral (D4) symmetry: a flipped or 90-degree rotated shape is still the same class
                base = image.tensor[0, 0]
                best_dist = float("inf")
                ro_sess = self.models["real_only"]
                ro_names = self._outputs["real_only"]
                for flip in (False, True):
                    src = np.fliplr(base) if flip else base
                    for k in range(4):
                        view = np.ascontiguousarray(np.rot90(src, k), dtype=np.float32)[None, None, :, :]
                        by_name = dict(zip(ro_names, ro_sess.run(ro_names, {"image": view})))
                        f = by_name["features"][0]
                        f_unit = f / max(float(np.linalg.norm(f)), 1e-8)
                        d = float(1.0 - np.dot(f_unit, c_unit))
                        if d < best_dist:
                            best_dist = d
                feat_dist = best_dist

        min_conf = min(p.confidence for p in predictions.values())
        return assess_ood(
            label,
            image.ink,
            confidence=min_conf,
            reconstruction=recon_err,
            feature_distance=feat_dist,
            calibration=self.ood_calibration,
        )

    def reconstruct_for_class(self, image: PreparedShape, label: str) -> Image.Image | None:
        """Render the cVAE's best D4-aligned attempt to rebuild ``image`` as ``label`` (visual OOD aid)."""
        if self.cvae_recon is None or label not in LABELS:
            return None
        _, recon = self._best_dihedral_recon(image.tensor, LABELS.index(label))
        arr = np.clip(np.round(recon * 255.0), 0, 255).astype(np.uint8)
        return ImageOps.invert(Image.fromarray(arr)).resize((256, 256), Image.Resampling.NEAREST)

    def grad_cam(self, image: PreparedShape, predictions: dict[str, Prediction], arm: str) -> Image.Image | None:
        """Compute exact analytical Grad-CAM overlay for ``arm`` without PyTorch."""
        pred = predictions.get(arm)
        if pred is None or pred.conv_map is None or pred.features is None:
            return None
        w1 = self.cam_weights.get(f"{arm}_w1")
        w2 = self.cam_weights.get(f"{arm}_w2")
        if w1 is None or w2 is None:
            return None
        cls_idx = LABELS.index(pred.label)
        dh = w2[cls_idx] * (pred.features > 0).astype(np.float32)
        d_pooled = (dh @ w1).reshape(64, 4, 4)
        # LayerCAM: keep spatial positive gradients upsampled to 8x8 so opposing regions never cancel
        pos_grad = np.maximum(0.0, d_pooled)
        grad_8x8 = np.repeat(np.repeat(pos_grad, 2, axis=1), 2, axis=2)
        cam = (grad_8x8 * pred.conv_map).sum(axis=0)
        if cam.max() <= 1e-8:
            # Fallback to magnitude-weighted conv activation if positive gradient is sparse
            cam = (np.abs(np.repeat(np.repeat(d_pooled, 2, axis=1), 2, axis=2)) * pred.conv_map).sum(axis=0)
        if cam.max() > 1e-8:
            cam = cam / cam.max()
        cam_big = cv2.resize(cam.astype(np.float32), (256, 256), interpolation=cv2.INTER_CUBIC)
        cam_u8 = np.clip(np.round(cam_big * 255.0), 0, 255).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_TURBO)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        base = np.asarray(image.display_crop().convert("RGB"), dtype=np.float32)
        blended = np.clip(0.58 * base + 0.42 * heat_rgb.astype(np.float32), 0, 255).astype(np.uint8)
        return Image.fromarray(blended)
