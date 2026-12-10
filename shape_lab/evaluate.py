"""Evaluate frozen checkpoints and package their browser-facing model artifacts."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import shutil
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
import torch

from shape_lab import IMAGE_SIZE, LABELS, LABEL_NAMES
from shape_lab.dataset import file_digest, read_csv, read_json, validate_prepared, write_csv, write_json
from shape_lab.models import CVAEDecoderExport, CVAEReconExport, ShapeCNN, ShapeCNNExport, ShapeCVAE
from shape_lab.preprocess import PREPROCESS_VERSION
from shape_lab.train import ARMS, load_images, read_checkpoint

COLORS = {"real_only": "#3158bd", "augmented": "#068272"}
ARM_NAMES = {"real_only": "Real only", "augmented": "With cVAE samples"}


def frozen_models(run: Path, spec: dict) -> dict:
    accepted = file_digest(run / "accepted.csv")
    hashes = {}
    for arm in ARMS:
        for seed in spec["seeds"]:
            folder = run / arm / f"seed_{seed}"
            state = read_checkpoint(folder / "latest.pt")
            expected = accepted if arm == "augmented" else None
            if state["step"] != spec["steps"] or state["accepted_sha256"] != expected:
                raise ValueError(f"Complete training before evaluation: {arm}, seed {seed}.")
            hashes[f"{arm}/{seed}"] = file_digest(folder / "best.pt")
    return hashes


def restore_model(run: Path, arm: str, seed: int, info: dict) -> ShapeCNN:
    weights = read_checkpoint(run / arm / f"seed_{seed}" / "best.pt")
    if weights["dataset_id"] != info["id"]:
        raise ValueError("These weights are from a different dataset.")
    model = ShapeCNN()
    model.load_state_dict(weights["model"])
    return model.eval()


def _probabilities(model: ShapeCNN, images: torch.Tensor) -> np.ndarray:
    with torch.inference_mode():
        return torch.cat([model(batch).softmax(dim=1) for batch in images.split(64)]).numpy()


def _metrics(truth: np.ndarray, scores: np.ndarray) -> dict:
    guess = scores.argmax(1)
    label_indices = range(len(LABELS))
    precision, recall, f1, counts = precision_recall_fscore_support(
        truth, guess, labels=label_indices, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(truth, guess)),
        "macro_f1": float(f1_score(truth, guess, labels=label_indices, average="macro", zero_division=0)),
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]),
                   "f1": float(f1[i]), "support": int(counts[i])}
            for i, name in enumerate(LABELS)
        },
        "confusion": confusion_matrix(truth, guess, labels=label_indices).tolist(),
    }


def _figures(run: Path, directory: Path, results: dict) -> None:
    plt.rcParams.update({"font.size": 10, "text.color": "#172542", "axes.labelcolor": "#172542"})
    seed = results["demo_seed"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), layout="constrained")
    maximum = max(1, max(max(max(row) for row in results["by_seed"][str(seed)][arm]["confusion"]) for arm in ARMS))
    for ax, arm in zip(axes, ARMS):
        matrix = np.array(results["by_seed"][str(seed)][arm]["confusion"])
        ax.imshow(matrix, cmap="Blues" if arm == "real_only" else "Greens", vmin=0, vmax=maximum)
        for i, j in np.ndindex(matrix.shape):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > maximum * 0.57 else "#172542")
        names = [LABEL_NAMES[label] for label in LABELS]
        ax.set(xticks=range(len(names)), xticklabels=names, yticks=range(len(names)), yticklabels=names,
               xlabel="Predicted label", ylabel="Reference label", title=ARM_NAMES[arm])
    fig.suptitle(results["evaluation_label"])
    fig.savefig(directory / "confusion_matrices.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2), layout="constrained")
    for arm in ARMS:
        rows = read_csv(run / arm / f"seed_{seed}" / "curve.csv")
        steps = [int(row["step"]) for row in rows]
        axes[0].plot(steps, [float(row["train_loss"]) for row in rows], label=ARM_NAMES[arm], color=COLORS[arm])
        axes[0].plot(steps, [float(row["validation_loss"]) for row in rows], color=COLORS[arm], linestyle="--")
        axes[1].plot(steps, [float(row["validation_macro_f1"]) for row in rows],
                     label=ARM_NAMES[arm], color=COLORS[arm])
    axes[0].set(xlabel="Optimizer updates", ylabel="Cross-entropy", title="Training (solid) and validation (dashed)")
    axes[1].set(xlabel="Optimizer updates", ylabel="Macro F1", title="Validation macro F1", ylim=(0, 1.04))
    for ax in axes:
        ax.grid(alpha=0.18)
        ax.legend(loc="best", frameon=False)
    fig.savefig(directory / "classifier_curves.png", dpi=160)
    plt.close(fig)

    rows = read_csv(run / "generator" / "curve.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 2.9), layout="constrained")
    for ax, key, title in zip(axes, ("reconstruction", "kl"), ("Reconstruction loss", "KL divergence")):
        ax.plot([int(r["epoch"]) for r in rows], [float(r[key]) for r in rows], color="#3158bd")
        ax.set(xlabel="Epoch", title=title)
        ax.grid(alpha=0.18)
    fig.savefig(directory / "cvae_curves.png", dpi=160)
    plt.close(fig)


def _representative_cases(data: Path, output: Path, test: list[dict], predictions: list[dict]) -> None:
    grouped = defaultdict(deque)
    used = set()
    for row, prediction in zip(test, predictions):
        grouped[prediction["outcome"], prediction["truth"]].append((row, prediction))
    selected = []
    while len(selected) < min(8, len(test)):
        for outcome in ("fixed", "regressed", "both_wrong", "both_correct"):
            for label in LABELS:
                queue = grouped[outcome, label]
                if queue and len(selected) < 8:
                    row, result = queue.popleft()
                    if row["id"] not in used:
                        used.add(row["id"])
                        selected.append((row, result))

    width, height = 305, 169
    sheet = Image.new("RGB", (width * 2, height * ((len(selected) + 1) // 2)), "#edf2fa")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=14)
    for index, (row, result) in enumerate(selected):
        x, y = index % 2 * width, index // 2 * height
        with Image.open(data / row["image"]) as image:
            tile = ImageOps.invert(image).resize((110, 110), Image.Resampling.NEAREST)
            sheet.paste(tile, (x + 10, y + 8))
        for line, label in enumerate((
            f"Reference  {result['truth']}", f"Real only  {result['real_only']}",
            f"Augmented  {result['augmented']}", result["outcome"].replace("_", " "),
        )):
            draw.text((x + 131, y + 18 + line * 25), label, fill="#172542", font=font)
        draw.text((x + 10, y + 128), row["id"], fill="#506182", font=font)
    sheet.save(output / "representative_cases.png")
    fields = tuple(selected[0][1]) + ("review_note",)
    write_csv(output / "representative_cases.csv", fields,
              [{**result, "review_note": ""} for _, result in selected])


def evaluate(data: Path, run: Path, info: dict, spec: dict, manifest: list[dict], weights: dict) -> None:
    target = run / "results"
    if (target / "metrics.json").exists():
        previous = read_json(target / "metrics.json")
        if previous["dataset_id"] != info["id"] or previous["weights"] != weights:
            raise ValueError("A different evaluation already exists. Keep it and use a new run.")
        print(target / "metrics.json")
        return
    rows = [row for row in manifest if row["split"] == "test"]
    images, labels = load_images(data, rows)
    truth = labels.numpy()
    by_seed = {}
    logs = []
    paired = {}
    for seed in spec["seeds"]:
        results = {
            arm: _probabilities(restore_model(run, arm, seed, info), images)
            for arm in ARMS
        }
        by_seed[str(seed)] = {arm: _metrics(truth, scores) for arm, scores in results.items()}
        first, second = results["real_only"].argmax(1), results["augmented"].argmax(1)
        for index, row in enumerate(rows):
            a, b = first[index] == truth[index], second[index] == truth[index]
            outcome = {(True, True): "both_correct", (True, False): "regressed",
                       (False, True): "fixed", (False, False): "both_wrong"}[bool(a), bool(b)]
            logs.append({"seed": seed, "id": row["id"], "truth": row["label"], "real_only": LABELS[first[index]],
                         "augmented": LABELS[second[index]], "outcome": outcome,
                         "real_only_confidence": float(results["real_only"][index].max()),
                         "augmented_confidence": float(results["augmented"][index].max())})
        paired[str(seed)] = {outcome: sum(row["outcome"] == outcome for row in logs if row["seed"] == seed)
                             for outcome in ("fixed", "regressed", "both_correct", "both_wrong")}
    metadata = {
        "kind": info["kind"], "dataset_id": info["id"], "weights": weights, "labels": LABELS,
        "split_counts": info["counts"], "test_size": len(rows), "by_seed": by_seed, "paired": paired,
        "augmentation": read_json(run / "augmentation.json"), "demo_seed": spec["seeds"][0],
        "evaluation_label": {
            "preview": "Procedural preview fixture test",
            "grid-pilot": "Pilot test on held-out grid sheets",
            "course": "Held-out real photo test",
        }[info["kind"]],
        "mean": {arm: {key: float(np.mean([m[arm][key] for m in by_seed.values()]))
                       for key in ("accuracy", "macro_f1")} for arm in ARMS},
    }
    staging = Path(tempfile.mkdtemp(prefix=".evaluation-", dir=run))
    try:
        write_json(staging / "metrics.json", metadata)
        write_csv(staging / "predictions.csv", tuple(logs[0]), logs)
        selected = [row for row in logs if row["seed"] == metadata["demo_seed"]]
        _representative_cases(data, staging, rows, selected)
        _figures(run, staging, metadata)
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(target / "metrics.json")


def _recon_error(images: np.ndarray, recons: np.ndarray) -> np.ndarray:
    """Ink-weighted MSE between normalized 32x32 crops and cVAE reconstructions."""
    weight = 1.0 + 2.0 * (images > 0.2)
    return ((images - recons) ** 2 * weight).mean(axis=(1, 2, 3))


def _cosine_distance(features: np.ndarray, centroid: np.ndarray) -> np.ndarray:
    norms = np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-8)
    unit = features / norms
    c_unit = centroid / max(float(np.linalg.norm(centroid)), 1e-8)
    return 1.0 - (unit @ c_unit)


def export(
    data: Path,
    run: Path,
    output: Path,
    info: dict,
    spec: dict,
    manifest: list[dict],
    weights: dict,
    *,
    ablation_dir: Path | None = None,
    yolo_dir: Path | None = None,
) -> None:
    if output.exists():
        raise ValueError("Choose an empty output path for the new model bundle.")
    checkpoint = read_json(run / "results" / "metrics.json")
    if checkpoint["weights"] != weights:
        raise ValueError("The frozen weights differ from the completed evaluation.")
    train_rows = [row for row in manifest if row["split"] == "train"]
    val_rows = [row for row in manifest if row["split"] == "val"]
    train_images, train_labels = load_images(data, train_rows)
    val_images, val_labels = load_images(data, val_rows)
    sample_val_rows = [next(row for row in val_rows if row["label"] == label) for label in LABELS]
    validation, _ = load_images(data, sample_val_rows)

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".bundle-", dir=output.parent))
    seed = spec["seeds"][0]
    try:
        artifacts = {}
        cam_weights: dict[str, np.ndarray] = {}
        cnn_sessions: dict[str, ort.InferenceSession] = {}
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1

        for arm in ARMS:
            model = restore_model(run, arm, seed, info)
            wrapper = ShapeCNNExport(model).eval()
            path = staging / f"{arm}.onnx"
            torch.onnx.export(
                wrapper, torch.zeros((1, 1, IMAGE_SIZE, IMAGE_SIZE)), str(path), dynamo=False,
                input_names=["image"], output_names=["logits", "features", "conv_map"], opset_version=17,
            )
            onnx.checker.check_model(str(path))
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"], sess_options=options)
            for image in validation.split(1):
                with torch.inference_mode():
                    exp_logits, exp_feat, exp_cam = wrapper(image)
                act_logits, act_feat, act_cam = session.run(["logits", "features", "conv_map"], {"image": image.numpy()})
                np.testing.assert_allclose(act_logits, exp_logits.numpy(), rtol=1e-4, atol=1e-4)
                np.testing.assert_allclose(act_feat, exp_feat.numpy(), rtol=1e-4, atol=1e-4)
                np.testing.assert_allclose(act_cam, exp_cam.numpy(), rtol=1e-4, atol=1e-4)
                np.testing.assert_array_equal(act_logits.argmax(1), exp_logits.numpy().argmax(1))
            artifacts[arm] = {"file": path.name, "sha256": file_digest(path)}
            cnn_sessions[arm] = session
            cam_weights[f"{arm}_w1"] = model.classifier[1].weight.detach().cpu().numpy().astype(np.float32)
            cam_weights[f"{arm}_w2"] = model.classifier[4].weight.detach().cpu().numpy().astype(np.float32)

        cam_path = staging / "cam_weights.npz"
        np.savez_compressed(cam_path, **cam_weights)

        # Export cVAE decoder (live studio & class morphing) + deterministic reconstructor (OOD)
        cvae = ShapeCVAE().eval()
        cvae.load_state_dict(read_checkpoint(run / "generator" / "cvae.pt")["model"])
        dec_wrapper = CVAEDecoderExport(cvae).eval()
        dec_path = staging / "cvae_decoder.onnx"
        dummy_z = torch.zeros((1, ShapeCVAE.latent_size), dtype=torch.float32)
        dummy_c = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        torch.onnx.export(
            dec_wrapper, (dummy_z, dummy_c), str(dec_path), dynamo=False,
            input_names=["latent", "condition"], output_names=["pixels"], opset_version=17,
        )
        onnx.checker.check_model(str(dec_path))
        dec_sess = ort.InferenceSession(str(dec_path), providers=["CPUExecutionProvider"], sess_options=options)
        with torch.inference_mode():
            exp_dec = dec_wrapper(dummy_z, dummy_c).numpy()
        act_dec = dec_sess.run(["pixels"], {"latent": dummy_z.numpy(), "condition": dummy_c.numpy()})[0]
        np.testing.assert_allclose(act_dec, exp_dec, rtol=1e-4, atol=1e-4)

        recon_wrapper = CVAEReconExport(cvae).eval()
        recon_path = staging / "cvae_recon.onnx"
        torch.onnx.export(
            recon_wrapper, (torch.zeros((1, 1, IMAGE_SIZE, IMAGE_SIZE)), dummy_c), str(recon_path), dynamo=False,
            input_names=["image", "condition"], output_names=["reconstruction", "latent_mean"], opset_version=17,
        )
        onnx.checker.check_model(str(recon_path))
        recon_sess = ort.InferenceSession(str(recon_path), providers=["CPUExecutionProvider"], sess_options=options)
        with torch.inference_mode():
            exp_r, exp_mu = recon_wrapper(validation[:1], dummy_c)
        act_r, act_mu = recon_sess.run(
            ["reconstruction", "latent_mean"], {"image": validation[:1].numpy(), "condition": dummy_c.numpy()},
        )
        np.testing.assert_allclose(act_r, exp_r.numpy(), rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(act_mu, exp_mu.numpy(), rtol=1e-4, atol=1e-4)

        # Calibrate OOD thresholds strictly on train (centroids) + val (thresholds), never touching test!
        real_sess = cnn_sessions["real_only"]
        train_feats = np.vstack([real_sess.run(["features"], {"image": img.numpy()})[0] for img in train_images.split(1)])
        val_feats = np.vstack([real_sess.run(["features"], {"image": img.numpy()})[0] for img in val_images.split(1)])
        train_y = train_labels.numpy()
        val_y = val_labels.numpy()

        # Encode train/val through cVAE for PCA sliders and reconstruction calibration
        train_latents = []
        for img, cls_idx in zip(train_images.split(1), train_y):
            cond = np.zeros((1, len(LABELS)), dtype=np.float32)
            cond[0, int(cls_idx)] = 1.0
            _, mu = recon_sess.run(["reconstruction", "latent_mean"], {"image": img.numpy(), "condition": cond})
            train_latents.append(mu[0])
        train_latents = np.stack(train_latents)

        val_recons = []
        for img, cls_idx in zip(val_images.split(1), val_y):
            cond = np.zeros((1, len(LABELS)), dtype=np.float32)
            cond[0, int(cls_idx)] = 1.0
            rec, _ = recon_sess.run(["reconstruction", "latent_mean"], {"image": img.numpy(), "condition": cond})
            val_recons.append(rec[0])
        val_recons = np.stack(val_recons)
        val_recon_errs = _recon_error(val_images.numpy(), val_recons)

        ood_classes = {}
        pca_classes = {}
        for cls_idx, label in enumerate(LABELS):
            # Feature centroid (L2-normalized) from train split
            f_tr = train_feats[train_y == cls_idx]
            f_tr_unit = f_tr / np.maximum(np.linalg.norm(f_tr, axis=1, keepdims=True), 1e-8)
            centroid = f_tr_unit.mean(axis=0)
            centroid /= max(float(np.linalg.norm(centroid)), 1e-8)
            f_val = val_feats[val_y == cls_idx]
            val_dists = _cosine_distance(f_val, centroid)
            r_val = val_recon_errs[val_y == cls_idx]
            ood_classes[label] = {
                "centroid": centroid.tolist(),
                "feature_distance": float(val_dists.max() * 1.30 + 0.06),
                "reconstruction": float(r_val.max() * 1.25 + 0.018),
                "val_feature_distance_max": float(val_dists.max()),
                "val_reconstruction_max": float(r_val.max()),
            }
            # Top 4 PCA directions for live cVAE latent sliders
            z_cls = train_latents[train_y == cls_idx]
            z_mean = z_cls.mean(axis=0)
            centered = z_cls - z_mean
            _, svals, vt = np.linalg.svd(centered, full_matrices=False)
            stds = svals[:4] / max(np.sqrt(max(len(z_cls) - 1, 1)), 1.0)
            pca_classes[label] = {
                "mean": z_mean.tolist(),
                "components": vt[:4].tolist(),
                "stds": stds.tolist(),
            }

        write_json(staging / "ood_calibration.json", {
            "confidence": 0.65,
            "classes": ood_classes,
            "calibrated_on": "train centroids + val thresholds (test split untouched)",
        })
        write_json(staging / "cvae_pca.json", {
            "latent_size": ShapeCVAE.latent_size,
            "labels": list(LABELS),
            "classes": pca_classes,
        })

        accepted = read_csv(run / "accepted.csv")
        gallery = {}
        for label in LABELS:
            examples = [row for row in accepted if row["label"] == label]
            gallery[label] = []
            indices = np.linspace(0, len(examples) - 1, min(8, len(examples)), dtype=int)
            for index in indices:
                source = run / "candidates" / examples[index]["image"]
                if file_digest(source) != examples[index]["sha256"]:
                    raise ValueError(f"Approved sample changed: {source.name}")
                relative = f"gallery/{label}/{source.name}"
                destination = staging / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                with Image.open(source) as image:
                    ImageOps.invert(image).save(destination)
                gallery[label].append(relative)
        for name in ("metrics.json", "confusion_matrices.png", "classifier_curves.png", "cvae_curves.png"):
            shutil.copyfile(run / "results" / name, staging / name)

        extras = {
            "cam_weights": {"file": cam_path.name, "sha256": file_digest(cam_path)},
            "cvae_decoder": {"file": dec_path.name, "sha256": file_digest(dec_path)},
            "cvae_recon": {"file": recon_path.name, "sha256": file_digest(recon_path)},
            "ood_calibration": "ood_calibration.json",
            "cvae_pca": "cvae_pca.json",
        }
        if ablation_dir is not None and (ablation_dir / "ablation_summary.json").is_file():
            for fname in ("ablation_summary.json", "ablation_comparison.png", "ablation_samples.png"):
                src = ablation_dir / fname
                if src.is_file():
                    shutil.copyfile(src, staging / fname)
            extras["ablation"] = "ablation_summary.json"
        if yolo_dir is not None and (yolo_dir / "yolo_shapes.onnx").is_file():
            for fname in ("yolo_shapes.onnx", "yolo_metrics.json", "yolo_detections.png"):
                src = yolo_dir / fname
                if src.is_file():
                    shutil.copyfile(src, staging / fname)
            extras["yolo"] = {
                "file": "yolo_shapes.onnx",
                "sha256": file_digest(staging / "yolo_shapes.onnx"),
                "metrics": "yolo_metrics.json",
            }

        write_json(staging / "bundle.json", {
            "kind": info["kind"], "preprocess_version": PREPROCESS_VERSION, "labels": LABELS,
            "models": artifacts, "extras": extras, "gallery": gallery, "seed": seed,
        })
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("evaluate", "export"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ablation", type=Path)
    parser.add_argument("--yolo", type=Path)
    args = parser.parse_args()
    try:
        info, rows = validate_prepared(args.data)
        config = read_json(args.run / "config.json")
        if config["dataset_id"] != info["id"]:
            raise ValueError("The run was trained on a different manifest.")
        torch.set_num_threads(2)
        weights = frozen_models(args.run, config)
        if args.command == "evaluate":
            evaluate(args.data, args.run, info, config, rows, weights)
        elif args.output is None:
            parser.error("--output is required for export")
        else:
            export(args.data, args.run, args.output, info, config, rows, weights,
                   ablation_dir=args.ablation, yolo_dir=args.yolo)
    except (OSError, ValueError, AssertionError, RuntimeError, json.JSONDecodeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
