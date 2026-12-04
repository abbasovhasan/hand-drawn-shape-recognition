"""Train the paired classifiers and the conditional generator in separate stages."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn.metrics import f1_score
import torch
from torch.nn import functional as F

from shape_lab import IMAGE_SIZE, LABELS
from shape_lab.dataset import file_digest, read_csv, read_json, validate_prepared, write_csv, write_json
from shape_lab.models import ShapeCNN, ShapeCVAE

ARMS = ("real_only", "augmented")
REVIEW_FIELDS = ("id", "label", "image", "sha256", "screen", "decision", "note")
CURVE_FIELDS = ("step", "train_loss", "validation_loss", "validation_accuracy", "validation_macro_f1")


def configuration(info: dict) -> dict:
    preview = info["kind"] == "preview"
    return {
        "dataset_id": info["id"], "kind": info["kind"], "seeds": [42] if preview else [42, 43, 44],
        "generator_seed": 429, "epochs": 45 if preview else 60, "steps": 240 if preview else 400,
        "validation_interval": 40, "batch_size": 32, "learning_rate": 0.001,
        "latent_size": ShapeCVAE.latent_size, "rotation_degrees": 12, "translation_pixels": 2,
        "synthetic_target_per_real": 1,
    }


def open_run(run: Path, info: dict) -> dict:
    spec = configuration(info)
    current = run / "config.json"
    if current.exists() and read_json(current) != spec:
        raise ValueError("This run belongs to a different dataset or recipe. Use a new run directory.")
    if not current.exists():
        write_json(current, spec)
    return spec


def load_images(directory: Path, rows: list[dict], hash_key: str = "image_sha256") -> tuple[torch.Tensor, torch.Tensor]:
    images, classes = [], []
    for row in rows:
        path = directory / row["image"]
        if not path.resolve().is_relative_to(directory.resolve()) or file_digest(path) != row[hash_key]:
            raise ValueError(f"An input image changed: {row['image']}")
        with Image.open(path) as image:
            if image.size != (IMAGE_SIZE, IMAGE_SIZE) or image.mode != "L":
                raise ValueError(f"Expected a 32 by 32 grayscale crop: {row['image']}")
            images.append(np.asarray(image).copy())
        classes.append(LABELS.index(row["label"]))
    return torch.tensor(np.stack(images), dtype=torch.float32)[:, None] / 255.0, torch.tensor(classes)


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def read_checkpoint(path: Path, device: str = "cpu") -> dict:
    return torch.load(path, map_location=device, weights_only=True)


def _generator_loss(model: ShapeCVAE, images: torch.Tensor, labels: torch.Tensor, epoch: int) -> tuple:
    logits, mean, log_variance = model(images, labels)
    reconstruction = F.binary_cross_entropy_with_logits(
        logits, images, pos_weight=images.new_tensor(2.5),
    )
    kl = -0.5 * (1 + log_variance - mean.square() - log_variance.exp()).sum(dim=1).mean()
    return reconstruction + 0.0015 * min(1.0, epoch / 10) * kl, reconstruction, kl


def train_generator(run: Path, spec: dict, train: tuple, device: str) -> None:
    directory = run / "generator"
    latest = directory / "latest.pt"
    torch.manual_seed(spec["generator_seed"])
    model = ShapeCVAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=spec["learning_rate"])
    history, last_epoch = [], 0
    if latest.exists():
        state = read_checkpoint(latest, device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, last_epoch = state["curve"], state["epoch"]

    images, classes = train
    batch_size = spec["batch_size"]
    for epoch in range(last_epoch + 1, spec["epochs"] + 1):
        torch.manual_seed(spec["generator_seed"] + epoch)
        totals = np.zeros(3)
        model.train()
        for indices in torch.randperm(len(images)).split(batch_size):
            x, y = images[indices].to(device), classes[indices].to(device)
            loss, reconstruction, kl = _generator_loss(model, x, y, epoch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals += np.array([loss.item(), reconstruction.item(), kl.item()]) * len(indices)
        values = [float(value) for value in totals / len(images)]
        history.append(dict(zip(("epoch", "loss", "reconstruction", "kl"), [epoch, *values])))
        save_checkpoint(latest, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                 "curve": history, "epoch": epoch})
        if epoch == 1 or epoch % 10 == 0 or epoch == spec["epochs"]:
            print(f"cVAE epoch {epoch:02d}/{spec['epochs']}  loss={values[0]:.4f}", flush=True)
    write_csv(directory / "curve.csv", ("epoch", "loss", "reconstruction", "kl"), history)
    save_checkpoint(directory / "cvae.pt", {"model": model.state_dict(), "dataset_id": spec["dataset_id"]})


def _contact_sheets(directory: Path, rows: list[dict]) -> None:
    font = ImageFont.load_default(size=16)
    for label in LABELS:
        examples = [row for row in rows if row["label"] == label]
        for start in range(0, len(examples), 25):
            sheet = Image.new("RGB", (730, 750), "#e9eef8")
            draw = ImageDraw.Draw(sheet)
            draw.text((13, 11), f"{label.title()}  |  review page {1 + start // 25}", fill="#172542", font=font)
            for i, row in enumerate(examples[start:start + 25]):
                x, y = 13 + (i % 5) * 143, 42 + (i // 5) * 141
                with Image.open(directory / row["image"]) as image:
                    tile = ImageOps.invert(image).resize((112, 112), Image.Resampling.NEAREST)
                    sheet.paste(tile, (x, y))
                status = "" if row["screen"] == "usable" else "  check"
                draw.text((x, y + 115), row["id"] + status, fill="#172542", font=font)
            target = directory / "contact" / f"{label}_{1 + start // 25:02d}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            sheet.save(target)


def generate_candidates(run: Path, spec: dict, counts: dict) -> None:
    directory = run / "candidates"
    review = directory / "review.csv"
    if review.exists():
        print(f"Existing candidate review preserved at {review}")
        return
    model = ShapeCVAE()
    model.load_state_dict(read_checkpoint(run / "generator" / "cvae.pt")["model"])
    model.eval()
    rng = torch.Generator().manual_seed(spec["generator_seed"] + 1)
    quota = min(counts.values())
    if quota < 1:
        raise ValueError("Each class needs at least one real training image.")
    rows = []
    with torch.inference_mode():
        for index, label in enumerate(LABELS):
            count = quota * 3
            codes = torch.randn((count, model.latent_size), generator=rng)
            decoded = model.decode(codes, torch.full((count,), index)).sigmoid()[:, 0]
            # Remove decoder background before saving the ink probabilities.
            scaled = ((decoded - 0.08) / 0.92).clamp(0, 1)
            for number, pixels in enumerate((scaled * 255).round().numpy().astype(np.uint8), start=1):
                identifier = f"{label}-{number:03d}"
                relative = f"images/{label}/{identifier}.png"
                path = directory / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(pixels).save(path)
                fraction = float((pixels >= 53).mean())
                usable = 0.025 <= fraction <= 0.50 and pixels.max() >= 110
                rows.append({
                    "id": identifier, "label": label, "image": relative, "sha256": file_digest(path),
                    "screen": "usable" if usable else "check contrast",
                    "decision": "", "note": "",
                })
    _contact_sheets(directory, rows)
    write_csv(review, REVIEW_FIELDS, rows)
    print(f"Review the contact sheets and record decisions in {review}", flush=True)


def accepted_candidates(run: Path, spec: dict, counts: dict, preview_auto: bool) -> list[dict]:
    review = run / "candidates" / "review.csv"
    rows = read_csv(review)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("The candidate review contains duplicate IDs.")
    preview = spec["kind"] == "preview"
    if preview_auto and not preview:
        raise ValueError("Automatic acceptance is available only for the procedural preview.")
    for row in rows:
        status = row["decision"].strip().lower()
        if row["label"] not in LABELS or status not in {"", "accept", "reject"}:
            raise ValueError(f"Use accept or reject in the review for {row['id']}.")
    selected = {}
    for label in LABELS:
        selected[label] = [
            row for row in rows if row["label"] == label
            and (row["decision"].strip().lower() == "accept"
                 or (preview_auto and not row["decision"].strip() and row["screen"] == "usable"))
        ]
    quota = min(min(counts.values()), *(len(selected[label]) for label in LABELS))
    if quota < 1:
        raise ValueError("Review at least one recognizable candidate in every class before training.")
    accepted = [row for label in LABELS for row in selected[label][:quota]]
    path = run / "accepted.csv"
    meta = {"per_class": quota, "count": len(accepted), "kind": spec["kind"],
            "selection": "preview contrast screen" if preview_auto else "human visual review"}
    if path.exists() and (accepted != read_csv(path) or read_json(run / "augmentation.json") != meta):
        raise ValueError("The accepted set for this run is frozen. Use a new run for revised selections.")
    write_json(run / "augmentation.json", meta)
    write_csv(path, REVIEW_FIELDS, accepted)
    return accepted


def _augment(images: torch.Tensor, generator: torch.Generator, spec: dict) -> torch.Tensor:
    n = len(images)
    params = torch.rand((n, 5), generator=generator) * 2 - 1
    angle = params[:, 0] * np.deg2rad(spec["rotation_degrees"])
    scale = 1 + params[:, 1] * 0.09
    cosine, sine = angle.cos() * scale, angle.sin() * scale
    offset = params[:, 2:4] * 2 * spec["translation_pixels"] / IMAGE_SIZE
    transform = torch.stack((cosine, -sine, offset[:, 0], sine, cosine, offset[:, 1]), dim=1).reshape(-1, 2, 3)
    grid = F.affine_grid(transform, images.shape, align_corners=False)
    shifted = F.grid_sample(images, grid, align_corners=False)
    return (shifted * (1 + params[:, 4, None, None, None] * 0.13)).clamp(0, 1)


def _validation(model: ShapeCNN, validation: tuple, device: str) -> tuple[float, float, float]:
    model.eval()
    x, y = validation
    with torch.inference_mode():
        logits = torch.cat([model(batch.to(device)).cpu() for batch in x.split(64)])
        pred = logits.argmax(1)
        loss = F.cross_entropy(logits, y).item()
    accuracy = (pred == y).float().mean().item()
    macro = f1_score(y.numpy(), pred.numpy(), labels=range(len(LABELS)), average="macro", zero_division=0)
    return loss, accuracy, float(macro)


def train_classifier(run: Path, spec: dict, arm: str, train: tuple, validation: tuple, device: str) -> None:
    directory = run / arm
    cvae_set = file_digest(run / "accepted.csv") if arm == "augmented" else None
    x, y = train
    for seed in spec["seeds"]:
        torch.manual_seed(seed)
        model = ShapeCNN().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=spec["learning_rate"])
        checkpoint_dir = directory / f"seed_{seed}"
        latest = checkpoint_dir / "latest.pt"
        history, step, accumulated, best = [], 0, 0.0, -1.0
        if latest.exists():
            state = read_checkpoint(latest, device)
            if state["accepted_sha256"] != cvae_set:
                raise ValueError("This checkpoint belongs to a different approved synthetic set.")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            history, step, best = state["curve"], state["step"], state["best"]
        for current in range(step + 1, spec["steps"] + 1):
            rng = torch.Generator().manual_seed(seed * 1_000_000 + current)
            indices = torch.randint(len(x), (spec["batch_size"],), generator=rng)
            images = _augment(x[indices], rng, spec).to(device)
            targets = y[indices].to(device)
            torch.manual_seed(seed * 100_000 + current)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(images), targets)
            loss.backward()
            optimizer.step()
            accumulated += loss.item()
            if current % spec["validation_interval"] and current != spec["steps"]:
                continue
            val_loss, accuracy, macro = _validation(model, validation, device)
            interval = current - (history[-1]["step"] if history else 0)
            history.append(dict(zip(CURVE_FIELDS, (current, accumulated / interval, val_loss, accuracy, macro))))
            accumulated = 0
            if macro > best:
                best = macro
                save_checkpoint(checkpoint_dir / "best.pt", {
                    "model": model.state_dict(), "step": current, "val_macro_f1": macro,
                    "dataset_id": spec["dataset_id"], "accepted_sha256": cvae_set,
                })
            save_checkpoint(latest, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                     "step": current, "curve": history, "best": best, "accepted_sha256": cvae_set})
            print(f"{arm} seed {seed}  step {current:03d}/{spec['steps']}  validation macro F1={macro:.3f}", flush=True)
        write_csv(checkpoint_dir / "curve.csv", CURVE_FIELDS, history)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("baseline", "generate", "augment"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--preview-auto", action="store_true")
    args = parser.parse_args()
    try:
        info, rows = validate_prepared(args.data)
        spec = open_run(args.run, info)
        device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
        if device == "auto":
            device = "cpu"
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        train = load_images(args.data, [row for row in rows if row["split"] == "train"])
        if args.command == "generate":
            train_generator(args.run, spec, train, device)
            generate_candidates(args.run, spec, info["counts"]["train"])
            return
        validation = load_images(args.data, [row for row in rows if row["split"] == "val"])
        arm = "real_only"
        if args.command == "augment":
            arm = "augmented"
            accepted = accepted_candidates(args.run, spec, info["counts"]["train"], args.preview_auto)
            generated = load_images(args.run / "candidates", accepted, "sha256")
            train = tuple(torch.cat((real, synthetic)) for real, synthetic in zip(train, generated))
        train_classifier(args.run, spec, arm, train, validation, device)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
