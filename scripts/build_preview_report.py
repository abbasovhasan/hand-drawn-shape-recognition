"""Render the five-page project report draft from verified pilot results."""

from __future__ import annotations

import argparse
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
    def __init__(self, destination: Path, run: Path, website: str | None):
        self.run = run
        self.website = website
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.doc = canvas.Canvas(str(destination), pagesize=letter)
        self.doc.setTitle("Hand-drawn shape recognition - Project report draft")
        self.doc.setAuthor("Shape Recognition Project")
        self.metrics = json.loads((run / "results" / "metrics.json").read_text(encoding="utf-8"))
        if self.metrics["kind"] not in {"preview", "grid-pilot"}:
            raise ValueError("This draft reporter expects a grid-crop pilot or engineering preview.")
        self.pilot = self.metrics["kind"] == "grid-pilot"
        self.seed = str(self.metrics["demo_seed"])
        self.page = 0
        self.y = HEIGHT - MARGIN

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
        self.doc.drawString(MARGIN, 31, "Shape recognition  /  Project report draft")
        self.doc.drawRightString(WIDTH - MARGIN, 31, str(self.page))
        self.doc.showPage()

    def overview(self) -> None:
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
        self.header("Demo and interpretation", "Inspect the crop and both predictions",
                    "The app accepts one uploaded or drawn symbol and shows how the two classifiers score it.")
        before = self.y
        self.figure(self.run / "results" / "representative_cases.png", 244, 292)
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
        self.paragraph(escape(copy), left=left, width=local_width)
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
        self.overview()
        self.dataset()
        self.methods()
        self.results()
        self.close()
        self.doc.save()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "preview")
    parser.add_argument("--website")
    args = parser.parse_args()
    Report(args.output, args.run, args.website).build()


if __name__ == "__main__":
    main()
