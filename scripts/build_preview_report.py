"""Render the project report from verified preview, pilot, or course results."""

from __future__ import annotations

import argparse
import csv
import hashlib
from html import escape
import json
from pathlib import Path

from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
WIDTH, HEIGHT = letter
MARGIN = 50
CONTENT = WIDTH - 2 * MARGIN
INK = "#172542"
BLUE = "#3158bd"
TEAL = "#157569"
MUTED = "#506182"
PALE = "#edf2fa"


class Report:
    def __init__(
        self, destination: Path, run: Path, website: str | None,
        data: Path | None = None, team: Path | None = None,
    ):
        self.run = run
        self.website = website
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.doc = canvas.Canvas(str(destination), pagesize=letter)
        self.metrics = json.loads((run / "results" / "metrics.json").read_text(encoding="utf-8"))
        kind = self.metrics["kind"]
        if kind not in {"preview", "grid-pilot", "course"}:
            raise ValueError("Report metrics must come from a preview, grid pilot, or course run.")
        self.pilot = kind == "grid-pilot"
        self.course = kind == "course"
        self.seed = str(self.metrics["demo_seed"])
        self.dataset_info = None
        self.manifest = []
        self.team = []
        if self.course:
            if data is None or team is None:
                raise ValueError("Course reports require --data and --team with verified course inputs.")
            self.dataset_info, self.manifest = self._read_course_data(data)
            self.team = self._read_team(team)
            self.config = json.loads((run / "config.json").read_text(encoding="utf-8"))
            if self.config.get("dataset_id") != self.dataset_info["id"]:
                raise ValueError("The training configuration and course dataset do not match.")
        self.doc.setTitle(
            "Hand-drawn shape recognition - Course report" if self.course
            else "Hand-drawn shape recognition - Project report draft"
        )
        self.doc.setAuthor("Shape Recognition Project")
        self.page = 0
        self.y = HEIGHT - MARGIN

    def _read_course_data(self, data: Path) -> tuple[dict, list[dict]]:
        info_path, manifest_path = data / "dataset.json", data / "manifest.csv"
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if info.get("kind") != "course" or info.get("id") != self.metrics.get("dataset_id"):
            raise ValueError("The report dataset must be the same eligible course dataset used for evaluation.")
        with manifest_path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != info.get("manifest_sha256"):
            raise ValueError("The course manifest hash does not match dataset.json.")
        with manifest_path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != info.get("images"):
            raise ValueError("The course manifest count is inconsistent.")
        prior = int(info.get("previous_captures", 0))
        if info.get("originals") != len(rows) or len(rows) + prior > 400:
            raise ValueError("The course image count does not satisfy the original-photo cap.")
        review_path = data / "photo-review.csv"
        if not review_path.is_file():
            raise ValueError("The course photo-review.csv is required before building a final report.")
        with review_path.open(encoding="utf-8-sig", newline="") as stream:
            reviews = list(csv.DictReader(stream))
        reviewed = {row.get("id"): row for row in reviews}
        if len(reviewed) != len(reviews) or set(reviewed) != {row["id"] for row in rows}:
            raise ValueError("The photo review must contain one row per original course image.")
        unchecked = []
        for row in rows:
            review = reviewed[row["id"]]
            if any(review.get(key) != row[key] for key in ("label", "split", "session", "sheet", "source", "image")):
                raise ValueError(f"Photo review metadata changed for {row['source']}.")
            if review.get("decision", "").strip().lower() != "eligible":
                unchecked.append(row["source"])
        if unchecked:
            raise ValueError(f"The report requires a complete one-symbol photo review; {len(unchecked)} decisions are not eligible.")
        counts = {split: {label: 0 for label in ("circle", "square", "triangle", "plus")}
                  for split in ("train", "val", "test")}
        ownership = {}
        originals = data.parent.parent / "originals"
        for row in rows:
            split, label = row.get("split"), row.get("label")
            if split not in counts or label not in counts[split]:
                raise ValueError("The course manifest contains an unknown split or class.")
            counts[split][label] += 1
            source = originals / row["source"]
            if source.is_symlink() or not source.resolve().is_relative_to(originals.resolve()):
                raise ValueError(f"Original photo path is outside the course dataset: {row['source']}.")
            with source.open("rb") as source_stream:
                source_hash = hashlib.file_digest(source_stream, "sha256").hexdigest()
            if source_hash != row.get("source_sha256"):
                raise ValueError(f"Original photo hash changed for {row['source']}.")
            for group_key in ("session", "sheet"):
                owner = ownership.setdefault((group_key, row[group_key]), split)
                if owner != split:
                    raise ValueError(f"Course {group_key} {row[group_key]} crosses dataset splits.")
        if counts != info.get("counts") or counts != self.metrics.get("split_counts"):
            raise ValueError("The course manifest, dataset metadata, and evaluation counts disagree.")
        if sum(counts["test"].values()) != self.metrics.get("test_size"):
            raise ValueError("The reported test size does not match the held-out manifest rows.")
        class_totals = {label: sum(counts[split][label] for split in counts) for label in counts["train"]}
        if any(not 80 <= count <= 100 for count in class_totals.values()):
            raise ValueError("The course dataset needs approximately 80–100 original photos per class.")
        return info, rows

    @staticmethod
    def _read_team(path: Path) -> list[dict]:
        value = json.loads(path.read_text(encoding="utf-8"))
        members = value.get("members") if isinstance(value, dict) else None
        if not isinstance(members, list) or not members:
            raise ValueError("The team file must contain a nonempty members list.")
        clean = []
        for member in members:
            name = str(member.get("name", "")).strip()
            contributions = member.get("contributions", [])
            if isinstance(contributions, str):
                contributions = [contributions]
            contributions = [str(item).strip() for item in contributions if str(item).strip()]
            if not name or not contributions:
                raise ValueError("Every team member needs a name and actual contributions.")
            clean.append({"name": name, "contributions": contributions})
        return clean

    def paragraph(self, text: str, *, size: int = 11, tone: str = INK, width: float = CONTENT,
                  left: float = MARGIN, gap: int = 9) -> None:
        style = ParagraphStyle("body", fontName="Helvetica", fontSize=size, leading=size * 1.38,
                               textColor=colors.HexColor(tone), alignment=TA_LEFT)
        content = Paragraph(text, style)
        _, height = content.wrap(width, self.y)
        if self.y - height < 56:
            raise ValueError(f"Report page {self.page} overflowed.")
        content.drawOn(self.doc, left, self.y - height)
        self.y -= height + gap

    def header(self, category: str, title: str, subtitle: str) -> None:
        self.page += 1
        self.y = HEIGHT - 49
        self.paragraph(category, size=10, tone=TEAL, gap=8)
        self.paragraph(f"<b>{title}</b>", size=29, gap=7)
        self.paragraph(subtitle, size=11, tone=MUTED, gap=17)

    def heading(self, text: str) -> None:
        self.paragraph(f"<b>{text}</b>", size=14, gap=6)

    def figure(self, path: Path, width: float, maximum_height: float, *, left: float = MARGIN) -> None:
        with Image.open(path) as image:
            scale = min(width / image.width, maximum_height / image.height)
            w, h = image.width * scale, image.height * scale
        if self.y - h < 56:
            raise ValueError(f"Report page {self.page} figure overflowed.")
        self.doc.drawImage(str(path), left, self.y - h, width=w, height=h)
        self.y -= h + 9

    def table(self, rows: list[list[str]], widths: list[float]) -> None:
        table = Table(rows, colWidths=widths, hAlign="LEFT")
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(INK)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor(INK)),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor(PALE), colors.white]),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
        ]))
        _, height = table.wrap(CONTENT, self.y)
        if self.y - height < 56:
            raise ValueError(f"Report page {self.page} table overflowed.")
        table.drawOn(self.doc, MARGIN, self.y - height)
        self.y -= height + 14

    def finish_page(self) -> None:
        self.doc.setStrokeColor(colors.HexColor("#cdd8e8"))
        self.doc.line(MARGIN, 48, WIDTH - MARGIN, 48)
        self.doc.setFont("Helvetica", 8.5)
        self.doc.setFillColor(colors.HexColor(MUTED))
        footer = "Shape recognition  /  Course report" if self.course else "Shape recognition  /  Project report draft"
        self.doc.drawString(MARGIN, 31, footer)
        self.doc.drawRightString(WIDTH - MARGIN, 31, str(self.page))
        self.doc.showPage()

    def overview(self) -> None:
        if self.course:
            self.course_overview()
            return
        self.header(
            "Introduction to deep learning  /  Option 2",
            "Hand-drawn shape recognition",
            "Comparing a real-only CNN and a CNN trained with conditional VAE samples",
        )
        self.heading("Research question")
        self.paragraph(
            "Does training with class-conditioned synthetic images improve the recognition of unseen, "
            "group-photographed circles, squares, triangles, and plus signs?"
        )
        evidence = (
            "The pilot uses 320 single-symbol crops from 24 physical sheets. Both classifiers evaluated "
            "the same 48 crops from held-out sheets. The course comparison needs eligible photographs "
            "or instructor approval to use grid crops."
            if self.pilot else
            "The development run uses 320 procedural practice sketches. Both classifiers ran in the "
            "Streamlit demo. The course comparison awaits the group's one-symbol photographs."
        )
        self.paragraph("<b>Current evidence.</b> " + evidence, tone=MUTED, gap=17)
        for i, name in enumerate(("circle", "square", "triangle", "plus")):
            x = MARGIN + i * 129
            self.doc.drawImage(str(ROOT / "demo_assets" / "examples" / f"{name}.png"), x, self.y - 113, 113, 113)
            self.doc.setFont("Helvetica-Bold", 10)
            self.doc.setFillColor(colors.HexColor(INK))
            self.doc.drawString(x, self.y - 130, name.title())
        self.y -= 152
        self.heading("Study design")
        self.paragraph(
            "A shared preprocessing function extracts a square crop for the generator, both classifiers, "
            "and the Streamlit app. The models use the same architecture and training budget. "
            "The validation and test splits serve both runs."
        )
        self.heading("Delivery")
        self.paragraph(
            "The course package will contain the original photos and split manifest, training scripts and weights, "
            "evaluation outputs, the interactive demo, and this report. The presentation uses a live example "
            "and a saved screenshot for an offline walkthrough."
        )
        self.finish_page()

    def dataset(self) -> None:
        if self.course:
            self.course_dataset()
            return
        self.header(
            "Data",
            "One drawing per photograph",
            "The 58 uploaded photos show grids of shapes. The group can reuse the drawings in individual close-ups.",
        )
        self.heading("Pilot split and course collection target" if self.pilot else "Planned course split")
        self.table([["Split", "Circle", "Square", "Triangle", "Plus", "Total"],
                    ["Train", "56", "56", "56", "56", "224"],
                    ["Validation", "12", "12", "12", "12", "48"],
                    ["Test", "12", "12", "12", "12", "48"],
                    ["Total", "80", "80", "80", "80", "320"]],
                   [117, 74, 74, 86, 76, 85])
        self.paragraph(
            "For the course capture, keep each physical sheet and camera session in one split. Photograph selected "
            "cells with the neighboring symbols covered. Add fresh drawings and distribute changes in pen, lighting, angle, and "
            "author across classes. Counting the 58 existing grid photos leaves 22 further captures after 320 new ones."
        )
        self.heading("Preprocessing")
        self.paragraph(
            "The app decodes the photo, honors orientation, and estimates the foreground from local contrast. "
            "It checks for a usable shape, extracts the ink, and scales it without stretching into a centered "
            "32 by 32 grayscale crop with a margin. Training reads the same crop format."
        )
        if self.pilot:
            self.heading("Capture session")
            self.paragraph(
                "Camera timestamps for the 58 source photos span six minutes and nineteen seconds. "
                "We treat the photos as one apparent session. The split uses 16 training sheets, four "
                "validation sheets, and four test sheets. It measures generalization across sheets within one session."
            )
        else:
            self.heading("Development data")
            self.paragraph(
                "The procedural preview uses 224 training sketches, 48 validation sketches, and 48 test sketches. "
                "The course counts will come from the separately captured originals."
            )
        self.finish_page()

    def methods(self) -> None:
        if self.course:
            self.course_methods()
            return
        self.header("Method", "Same CNN, different training data",
                    "The held-out split becomes visible to the evaluator after the checkpoints are frozen.")
        self.table([["Component", "Grid pilot" if self.pilot else "Development run", "Course run"],
                    ["Classifier", "Three convolution blocks", "Same architecture"],
                    ["Optimizer budget", "400 matched updates" if self.pilot else "240 matched updates", "400 matched updates"],
                    ["Checkpoint", "Best validation macro F1", "Best validation macro F1"],
                    ["Classifier seeds", "42, 43, 44" if self.pilot else "42", "42, 43, 44"],
                    ["cVAE latent dimensions", "16", "16"],
                    ["Generator training", "60 epochs" if self.pilot else "45 epochs", "60 epochs"]], [162, 176, 174])
        retained = self.metrics["augmentation"]["per_class"]
        method = "after visual review" if self.pilot else "using a contrast screen"
        self.paragraph(
            "The cVAE receives the class label in its encoder and decoder. It trains on the training split "
            "and generates candidates from sampled latent vectors. "
            f"We kept {retained} samples per class {method}."
        )
        self.figure(self.run / "results" / "classifier_curves.png", CONTENT, 193)
        self.paragraph("Learning curves for the checkpoint pair used in the demo, seed 42.", size=9, tone=MUTED)
        self.finish_page()

    def results(self) -> None:
        if self.course:
            self.course_results()
            return
        self.header("Grid-crop pilot" if self.pilot else "Engineering check",
                    "Results on held-out grid sheets" if self.pilot else "Results on practice sketches",
                    "The demo pair, seed 42, evaluated the same four held-out sheets."
                    if self.pilot else "Both models evaluated the same 48 procedural test sketches.")
        r = self.metrics["by_seed"][self.seed]
        pairs = self.metrics["paired"][self.seed]
        self.table([["Training data", "Accuracy", "Macro F1", "Correct / 48"],
                    ["Real only" if self.pilot else "Base practice sketches",
                     f"{r['real_only']['accuracy']:.1%}", f"{r['real_only']['macro_f1']:.3f}",
                     str(pairs["both_correct"] + pairs["regressed"])],
                    ["Real plus cVAE" if self.pilot else "Base sketches plus cVAE",
                     f"{r['augmented']['accuracy']:.1%}", f"{r['augmented']['macro_f1']:.3f}",
                     str(pairs["both_correct"] + pairs["fixed"])]], [205, 93, 93, 121])
        self.figure(self.run / "results" / "confusion_matrices.png", CONTENT, 220)
        self.heading("Paired comparison")
        self.paragraph(
            f"Augmentation corrected {pairs['fixed']} predictions and introduced {pairs['regressed']} new errors "
            f"for seed {self.seed}. Both classifiers got {pairs['both_correct']} drawings right."
        )
        if self.pilot:
            self.paragraph(
                "Across the three paired seeds, mean macro F1 was "
                f"{self.metrics['mean']['real_only']['macro_f1']:.3f} for real only and "
                f"{self.metrics['mean']['augmented']['macro_f1']:.3f} for the augmented model. The test sheets "
                "share the same session as the training sheets. Course eligibility remains pending.", tone=MUTED,
            )
        else:
            self.paragraph("The practice figures verify the workflow. The course comparison is pending.", tone=MUTED)
        self.finish_page()

    def close(self) -> None:
        if self.course:
            self.course_close()
            return
        self.header("Demo and interpretation", "Inspect the crop and both predictions",
                    "The app accepts one uploaded or drawn symbol and shows how the two classifiers score it.")
        before = self.y
        self.figure(self.run / "results" / "representative_cases.png", 244, 244)
        end = self.y
        self.y = before
        local_width = 241
        left = MARGIN + 268
        self.paragraph("<b>What to inspect</b>", size=13, left=left, width=local_width)
        observations = self.run / "results" / "case_observations.txt"
        copy = observations.read_text(encoding="utf-8").strip() if observations.exists() else (
            "The comparison includes correct predictions from each class. Inspect variation in stroke weight, "
            "and use the representative cases to discuss differences between model predictions."
        )
        self.paragraph(escape(copy), size=10, left=left, width=local_width, gap=5)
        self.paragraph("<b>Live demo</b>", size=13, left=left, width=local_width)
        self.paragraph(
            "Draw a plus, compare the scores, then say “show triangles” to open the cVAE gallery. "
            "The gallery also has a manual class selector.", left=left, width=local_width,
        )
        if self.website:
            self.paragraph(f'<link href="{escape(self.website)}" color="{BLUE}">Open the public preview</link>',
                           left=left, width=local_width)
        self.y = min(end, self.y) - 6
        self.heading("Contributions and references")
        self.paragraph(
            "The final report will record each student's actual contribution to capture, annotation, training, "
            "evaluation, and the demonstration. Those details remain pending with the final photo set."
        )
        self.paragraph(
            'Course project brief, Option 2 and common requirements. '
            '<link href="https://papers.nips.cc/paper_files/paper/2015/hash/8d55a249e6baa5c06772297520da2051-Abstract.html"'
            f' color="{BLUE}">Sohn et al., conditional variational autoencoders (2015)</link>. '
            f'<link href="https://github.com/SYSTRAN/faster-whisper" color="{BLUE}">Faster Whisper</link>.',
            size=9, tone=MUTED,
        )
        self.finish_page()

    def build(self) -> None:
        if self.course:
            self.course_overview()
            self.course_dataset()
            self.course_methods()
            self.course_results()
            self.course_close()
            self.doc.save()
            return
        self.overview()
        self.dataset()
        self.methods()
        self.results()
        self.close()
        self.doc.save()

    def course_overview(self) -> None:
        self.header(
            "Introduction to deep learning  /  Option 2",
            "Hand-drawn shape recognition",
            "A controlled comparison of a real-only CNN and a CNN trained with cVAE samples",
        )
        self.heading("Research question")
        self.paragraph(
            "Does training with class-conditioned synthetic images improve recognition of unseen "
            "photographs of circles, squares, triangles, and plus signs?"
        )
        info = self.dataset_info
        self.paragraph(
            f"<b>Course evaluation.</b> The matched comparison uses {info['images']} original photographs "
            f"across train, validation, and held-out test splits. Sheets and camera sessions stay within "
            "their assigned splits.", tone=MUTED, gap=17,
        )
        for i, name in enumerate(("circle", "square", "triangle", "plus")):
            x = MARGIN + i * 129
            self.doc.drawImage(str(ROOT / "demo_assets" / "examples" / f"{name}.png"), x, self.y - 113, 113, 113)
            self.doc.setFont("Helvetica-Bold", 10)
            self.doc.setFillColor(colors.HexColor(INK))
            self.doc.drawString(x, self.y - 130, name.title())
        self.y -= 152
        self.heading("Study design")
        self.paragraph(
            "The same preprocessing, CNN architecture, optimizer budget, validation rule, and test photographs "
            "are used for both arms. The augmented arm also trains on reviewed samples from a conditional VAE."
        )
        self.heading("Deliverables")
        self.paragraph(
            "The handoff contains private camera originals and a grouped manifest, training code and checkpoints, "
            "evaluation outputs, the Streamlit demo, and the presentation materials."
        )
        self.finish_page()

    def course_dataset(self) -> None:
        info = self.dataset_info
        counts = info["counts"]
        per_split = {}
        for split in ("train", "val", "test"):
            rows = [row for row in self.manifest if row["split"] == split]
            per_split[split] = {
                "sheets": len({row["sheet"] for row in rows}),
                "sessions": len({row["session"] for row in rows}),
            }
        self.header("Data", "Original photos and grouped splits",
                    f"{info['images']} captured photographs; each paper sheet and camera session belongs to one split.")
        self.table([["Split", "Circle", "Square", "Triangle", "Plus", "Total"],
                    *[[split.title(), *[str(counts[split][label]) for label in ("circle", "square", "triangle", "plus")],
                       str(sum(counts[split].values()))] for split in ("train", "val", "test")],
                    ["Total", *[str(sum(counts[s][label] for s in counts)) for label in ("circle", "square", "triangle", "plus")],
                     str(info["images"]) ]],
                   [117, 74, 74, 86, 76, 85])
        self.table([["Group", "Train", "Validation", "Test"],
                    ["Physical sheets", *[str(per_split[s]["sheets"]) for s in ("train", "val", "test")]],
                    ["Capture sessions", *[str(per_split[s]["sessions"]) for s in ("train", "val", "test")]]],
                   [180, 110, 110, 112])
        prior = int(info.get("previous_captures", 0))
        self.paragraph(
            f"The dataset has {info['images']} original course images and records {prior} prior or excluded "
            f"photographs, for {info['images'] + prior} counted captures against the 400-photo cap. "
            "The manifest stores class, split, capture session, physical sheet, original filename, and hashes."
        )
        self.heading("Shared preprocessing")
        self.paragraph(
            "The same image transform honors photo orientation, estimates local background, isolates the ink, "
            "preserves shape proportions, and centers a 32 by 32 grayscale crop for training and inference. "
            "Files that cannot produce a clear complete drawing must be retaken or excluded before training."
        )
        self.finish_page()

    def course_methods(self) -> None:
        spec = self.config
        self.header("Method", "Same CNN, different training data",
                    "Both arms select checkpoints using the same validation split and macro F1.")
        self.table([["Component", "Course protocol", "Run setting"],
                    ["Classifier", "Three convolution blocks", "Same for both arms"],
                    ["Optimizer updates", "Matched per seed", str(spec["steps"])],
                    ["Classifier seeds", ", ".join(map(str, spec["seeds"])), "Paired"],
                    ["Checkpoint", "Best validation macro F1", "Same rule"],
                    ["cVAE latent size", str(spec["latent_size"]), "Class-conditional"],
                    ["Generator epochs", str(spec["epochs"]), "Training split only"]], [162, 176, 174])
        retained = self.metrics["augmentation"]["per_class"]
        self.paragraph(
            "The cVAE receives the class label in its encoder and decoder. It samples candidate drawings "
            f"from the training data; {retained} reviewed samples per class are used for the augmented arm."
        )
        self.figure(self.run / "results" / "classifier_curves.png", CONTENT, 193)
        self.paragraph("Learning curves for the paired classifier run.", size=9, tone=MUTED)
        self.finish_page()

    def course_results(self) -> None:
        means = self.metrics["mean"]
        result = self.metrics["by_seed"][self.seed]
        paired = self.metrics["paired"][self.seed]
        seeds = len(self.metrics["by_seed"])
        test_size = self.metrics["test_size"]
        self.header("Course evaluation", "Results on held-out original photos",
                    f"Mean of {seeds} classifier seeds on the same {test_size} test photographs.")
        self.table([["Training data", "Mean accuracy", "Mean macro F1", f"Seed {self.seed} accuracy"],
                    ["Real only", f"{means['real_only']['accuracy']:.1%}",
                     f"{means['real_only']['macro_f1']:.3f}", f"{result['real_only']['accuracy']:.1%}"],
                    ["Real plus cVAE", f"{means['augmented']['accuracy']:.1%}",
                     f"{means['augmented']['macro_f1']:.3f}", f"{result['augmented']['accuracy']:.1%}"]],
                   [175, 120, 112, 105])
        self.figure(self.run / "results" / "confusion_matrices.png", CONTENT, 220)
        self.heading("Paired comparison for the demo seed")
        self.paragraph(
            f"The augmented model corrected {paired['fixed']} test predictions and introduced "
            f"{paired['regressed']} errors. Both models were correct on {paired['both_correct']} photographs."
        )
        self.paragraph(
            "Macro F1 gives equal weight to all four classes. Results summarize the held-out set and do not "
            "establish that synthetic data will improve recognition under every camera or drawing condition.",
            tone=MUTED,
        )
        self.finish_page()

    def course_close(self) -> None:
        self.header("Demo and interpretation", "Inspect the crop and both predictions",
                    "The app accepts one uploaded or drawn symbol and displays both model scores.")
        self.figure(self.run / "results" / "representative_cases.png", 244, 244)
        end = self.y
        local_width, left = 241, MARGIN + 268
        self.paragraph("<b>What to inspect</b>", size=13, left=left, width=local_width)
        observations = self.run / "results" / "case_observations.txt"
        copy = observations.read_text(encoding="utf-8").strip() if observations.exists() else (
            "Review correct and incorrect cases across the four classes, and discuss the examples "
            "where the classifier arms disagree."
        )
        self.paragraph(escape(copy), size=10, left=left, width=local_width, gap=5)
        self.paragraph("<b>Live demo</b>", size=13, left=left, width=local_width)
        self.paragraph(
            "Compare both predictions for a drawing, inspect the model crop, and browse generated cVAE samples.",
            size=10, left=left, width=local_width, gap=5,
        )
        if self.website:
            self.paragraph(f'<link href="{escape(self.website)}" color="{BLUE}">Open the public demo</link>',
                           size=9, left=left, width=local_width, gap=3)
        self.y = min(end, self.y) - 8
        self.paragraph("<b>Team contributions</b>", size=12, gap=3)
        for member in self.team:
            self.paragraph(f"<b>{escape(member['name'])}.</b> {escape('; '.join(member['contributions']))}", size=9, gap=2)
        self.paragraph(
            'Course project brief, Option 2 and common requirements. '
            '<link href="https://papers.nips.cc/paper_files/paper/2015/hash/8d55a249e6baa5c06772297520da2051-Abstract.html"'
            f' color="{BLUE}">Sohn et al., conditional variational autoencoders (2015)</link>. '
            f'<link href="https://github.com/SYSTRAN/faster-whisper" color="{BLUE}">Faster Whisper</link>.',
            size=8, tone=MUTED, gap=2,
        )
        self.finish_page()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a five-page project report from verified metrics.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "preview")
    parser.add_argument("--data", type=Path, help="Prepared course dataset used for evaluation")
    parser.add_argument("--team", type=Path, help="JSON containing actual team names and contributions")
    parser.add_argument("--website")
    args = parser.parse_args()
    Report(args.output, args.run, args.website, args.data, args.team).build()


if __name__ == "__main__":
    main()
