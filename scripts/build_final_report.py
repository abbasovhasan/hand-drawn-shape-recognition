"""Build the final 6-page Course Project Report PDF from all verified experiment artifacts."""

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
MARGIN = 46
CONTENT = WIDTH - 2 * MARGIN
INK = "#172542"
BLUE = "#3158bd"
TEAL = "#157569"
MUTED = "#506182"
PALE = "#edf2fa"


class FinalReport:
    def __init__(
        self,
        destination: Path,
        *,
        run: Path,
        ablation: Path,
        yolo: Path,
        ood: Path,
        team: Path,
        website: str,
    ) -> None:
        self.run = run
        self.ablation_dir = ablation
        self.yolo_dir = yolo
        self.ood_dir = ood
        self.website = website
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.doc = canvas.Canvas(str(destination), pagesize=letter)
        self.metrics = json.loads((run / "results" / "metrics.json").read_text(encoding="utf-8"))
        self.ablation = json.loads((ablation / "ablation_summary.json").read_text(encoding="utf-8"))
        self.yolo = json.loads((yolo / "yolo_metrics.json").read_text(encoding="utf-8"))
        self.ood = json.loads((ood / "ood_benchmark.json").read_text(encoding="utf-8"))
        self.team = json.loads(team.read_text(encoding="utf-8"))["members"]
        self.seed = str(self.metrics["demo_seed"])
        self.doc.setTitle("Hand-Drawn Shape Recognition — Final Course Report")
        self.doc.setAuthor(self.team[0]["name"])
        self.page = 0
        self.y = HEIGHT - MARGIN

    def paragraph(
        self, text: str, *, size: float = 10.2, tone: str = INK, width: float = CONTENT,
        left: float = MARGIN, gap: float = 7.5, leading: float | None = None,
    ) -> None:
        style = ParagraphStyle(
            "body", fontName="Helvetica", fontSize=size,
            leading=leading or (size * 1.35), textColor=colors.HexColor(tone), alignment=TA_LEFT,
        )
        content = Paragraph(text, style)
        _, height = content.wrap(width, self.y)
        if self.y - height < 46:
            raise ValueError(f"Report page {self.page} overflowed (y={self.y:.1f}, h={height:.1f}).")
        content.drawOn(self.doc, left, self.y - height)
        self.y -= height + gap

    def header(self, category: str, title: str, subtitle: str) -> None:
        self.page += 1
        self.y = HEIGHT - 42
        self.paragraph(category, size=9.5, tone=TEAL, gap=5)
        self.paragraph(f"<b>{title}</b>", size=24, gap=5, leading=27)
        self.paragraph(subtitle, size=10.5, tone=MUTED, gap=13)

    def heading(self, text: str, gap: float = 4.5) -> None:
        self.paragraph(f"<b>{text}</b>", size=12.5, gap=gap)

    def figure(self, path: Path, width: float, max_height: float, *, left: float = MARGIN, gap: float = 7) -> float:
        with Image.open(path) as img:
            scale = min(width / img.width, max_height / img.height)
            w, h = img.width * scale, img.height * scale
        if self.y - h < 46:
            raise ValueError(f"Report page {self.page} figure overflowed ({path.name}).")
        self.doc.drawImage(str(path), left, self.y - h, width=w, height=h)
        self.y -= h + gap
        return h

    def table(
        self, rows: list[list[str]], widths: list[float], *, font_size: float = 8.8, gap: float = 10,
        right_align_cols: tuple[int, ...] | None = None,
    ) -> None:
        hdr_style = ParagraphStyle("th", fontName="Helvetica-Bold", fontSize=font_size, leading=font_size * 1.25, textColor=colors.white)
        cell_style = ParagraphStyle("td", fontName="Helvetica", fontSize=font_size, leading=font_size * 1.25, textColor=colors.HexColor(INK))
        wrapped = []
        for r_idx, row in enumerate(rows):
            st = hdr_style if r_idx == 0 else cell_style
            wrapped.append([
                Paragraph(escape(str(val)), st) if (right_align_cols is None or c_idx not in right_align_cols) else str(val)
                for c_idx, val in enumerate(row)
            ])
        tbl = Table(wrapped, colWidths=widths, hAlign="LEFT")
        styles = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(INK)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), font_size),
            ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor(INK)),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor(PALE), colors.white]),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5.0),
            ("TOPPADDING", (0, 0), (-1, -1), 5.0),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]
        if right_align_cols:
            for c_idx in right_align_cols:
                styles.append(("ALIGN", (c_idx, 0), (c_idx, -1), "RIGHT"))
        tbl.setStyle(TableStyle(styles))
        _, height = tbl.wrap(CONTENT, self.y)
        if self.y - height < 46:
            raise ValueError(f"Report page {self.page} table overflowed.")
        tbl.drawOn(self.doc, MARGIN, self.y - height)
        self.y -= height + gap

    def finish_page(self) -> None:
        self.doc.setStrokeColor(colors.HexColor("#cdd8e8"))
        self.doc.line(MARGIN, 40, WIDTH - MARGIN, 40)
        self.doc.setFont("Helvetica", 8.5)
        self.doc.setFillColor(colors.HexColor(MUTED))
        self.doc.drawString(MARGIN, 26, f"Hand-Drawn Shape Recognition  /  {self.team[0]['name']}  /  Final Course Report")
        self.doc.drawRightString(WIDTH - MARGIN, 26, f"{self.page} / 6")
        self.doc.showPage()

    def page_1_overview(self) -> None:
        self.header(
            "Introduction to Deep Learning  /  Project Option 2 (+ Bonus Object Detection)",
            "Hand-drawn shape recognition",
            f"Controlled cVAE augmentation study, ablation, OOD guard, and YOLO11n detector  ·  Author: {self.team[0]['name']}",
        )
        self.heading("Research question & scope")
        self.paragraph(
            "This project investigates a controlled deep-learning question across four compact hand-drawn symbol "
            "classes (<b>circle, square, triangle, plus</b>): <i>does adding class-conditioned synthetic 32 × 32 images "
            "generated by a conditional variational autoencoder (cVAE) improve a CNN classifier on unseen real drawings?</i>"
        )
        self.paragraph(
            "Beyond the core real-only vs. cVAE-augmented comparison, the project delivers four practical extensions "
            "built entirely with free, open-source tools: (1) a deeper scientific ablation across synthetic ratios "
            "(0×–2×) and cVAE loss/KL tuning; (2) a dihedral-symmetric 3-signal <b>Unknown-Shape (OOD) Guard</b> that "
            "rejects trapezoids (<i>trapesiya</i>), stars, hearts, and scribbles while accepting rotated/mirrored valid "
            "triangles; (3) the optional <b>+5 bonus multi-shape YOLO11n detector</b> (trained with multi-scale &amp; "
            "nested shapes); and (4) a clean 5-tab Streamlit &amp; WebAssembly app featuring Grad-CAM heatmaps, a live "
            "ONNX cVAE generator/morpher, webcam capture, and a separated bilingual <b>AI Assistant (Tool)</b> tab "
            "with native voice/text Q&amp;A (Gemini 3.5 Flash Lite + offline Whisper fallback).",
            tone=MUTED, gap=12,
        )
        for i, name in enumerate(("circle", "square", "triangle", "plus")):
            x = MARGIN + i * 131
            self.doc.drawImage(str(ROOT / "demo_assets" / "examples" / f"{name}.png"), x, self.y - 104, 104, 104)
            self.doc.setFont("Helvetica-Bold", 9.5)
            self.doc.setFillColor(colors.HexColor(INK))
            self.doc.drawString(x, self.y - 119, name.title())
        self.y -= 136
        self.heading("Executive summary of verified findings")
        means = self.metrics["mean"]
        sharp = next(v for v in self.ablation["cvae_variants"] if v["id"] == "sharp_low_beta_1x")
        self.table([
            ["Component", "Metric / Scope", "Verified Result"],
            ["Baseline CNN (Real only, 3 seeds)", "Held-out 48 real crops (Acc / Macro F1)",
             f"{means['real_only']['accuracy']:.1%}  /  {means['real_only']['macro_f1']:.3f}"],
            ["Default cVAE + CNN (1×, 3 seeds)", "Held-out 48 real crops (Acc / Macro F1)",
             f"{means['augmented']['accuracy']:.1%}  /  {means['augmented']['macro_f1']:.3f}"],
            ["Ablation: Sharp+Dice cVAE (1×, 3 seeds)", "Lower β=4e-4 + Dice loss (Acc / Macro F1)",
             f"{sharp['mean_accuracy']:.1%}  /  {sharp['mean_macro_f1']:.3f}"],
            ["Hybrid Unknown-Shape (OOD) Guard", "Real retention vs. 22-class OOD rejection",
             f"{self.ood['real_test_retention']:.1%} real  /  {self.ood['ood_rejection_rate']:.1%} OOD"],
            ["+5 Bonus YOLO11n Multi-Shape Detector", "Real sheets (n=80) / Free-form (n=214) mAP50",
             f"{self.yolo['real_test_sheets']['map50']:.3f}  /  {self.yolo['freeform_test_pages']['map50']:.3f}"],
        ], [205, 195, 120], font_size=8.6)
        self.paragraph(
            "<b>Key takeaway.</b> Synthetic augmentation is not automatically beneficial: the default BCE cVAE slightly "
            "hurt narrow-oval circle recall (0.972 → 0.833). However, diagnosing that failure and tuning the generator "
            "(Soft Dice + lower KL weight) sharpened thin strokes and lifted 3-seed Macro F1 to <b>1.000</b>.",
            gap=4,
        )
        self.finish_page()

    def page_2_dataset(self) -> None:
        self.header(
            "Dataset Design & Provenance",
            "Hand-drawn sheets, grouped splits & preprocessing",
            "58 self-captured HEIC sheets audited into 320 reviewed crops across 24 distinct physical sheets",
        )
        self.heading("Collection inventory & leakage-free sheet split")
        self.paragraph(
            "All original photographs were hand-drawn and photographed by the author (58 HEIC photographs of printed "
            "4×5 A4 grids; 47 portrait sheets with automatically verified grid cells and 11 landscape sheets kept in "
            "reserve, well under the 400-photo cap). From 24 audited portrait sheets, <b>320 visually verified single-symbol "
            "crops</b> (80 per class) were assigned to fixed <b>70% / 15% / 15%</b> train/validation/test splits."
        )
        self.table([
            ["Split", "Circle", "Square", "Triangle", "Plus", "Total", "Physical Sheets"],
            ["Train (70%)", "56", "56", "56", "56", "224", "16"],
            ["Validation (15%)", "12", "12", "12", "12", "48", "4"],
            ["Test (15%, held out)", "12", "12", "12", "12", "48", "4"],
            ["Total", "80", "80", "80", "80", "320", "24"],
        ], [125, 58, 58, 66, 58, 60, 95])
        self.heading("Leakage prevention & transparent methodological limitation")
        self.paragraph(
            "<b>Sheet-level isolation.</b> Every physical sheet belongs strictly to one split (16 train, 4 validation, "
            "4 test), enforced programmatically by SHA-256 provenance manifests. No drawing or sheet crosses splits, "
            "and test crops remained untouched until model checkpoints were frozen."
        )
        self.paragraph(
            "<b>Recorded dataset limitation.</b> All 58 source photographs are multi-symbol A4 grid sheets captured in "
            "one continuous 6-minute camera session (2026-11-25, 06:01–06:07). Cell crops were perspective-corrected and "
            "trimmed inside the printed borders before preprocessing. Because all splits share one camera lighting "
            "session, the 48-crop test set measures generalization across physical sheets and hand-drawn instances within "
            "one session rather than across distinct capture sessions; live webcam and canvas testing in the app provides "
            "an additional out-of-session check."
        )
        self.heading("Shared aspect-preserving 32 × 32 preprocessing")
        self.paragraph(
            "A single deterministic function (<code>shape_lab.preprocess.prepare_shape</code>) runs identically during "
            "training, evaluation, and live app inference: (1) EXIF orientation normalization and alpha compositing onto "
            "white; (2) local illumination removal via Gaussian background subtraction + Otsu thresholding; "
            "(3) connected-component filtering rejecting blank frames, clipped edges, or multiple disjoint marks; "
            "(4) tight bounding-box extraction preserving the full-resolution ink mask (for geometric OOD checks); and "
            "(5) aspect-ratio-preserving scaling with square zero-padding into a centered <b>32 × 32</b> grayscale input."
        )
        self.heading("Training-only augmentation")
        self.paragraph(
            "During CNN training only, both arms receive identical mild affine transforms (rotation ±12°, scale ±9%, "
            "translation ±2 px, contrast jitter ±13%) — chosen specifically so no shape changes class identity (e.g., "
            "avoiding 45° rotations that could blur plus vs. X or extreme shear that turns squares into rhombuses)."
        )
        self.finish_page()

    def page_3_method_ablation(self) -> None:
        self.header(
            "Methodology & Option 4 Scientific Ablation",
            "Controlled comparison, synthetic ratios & cVAE tuning",
            "Identical 3-block CNN architecture, 400 matched optimizer updates, and validation macro-F1 checkpointing",
        )
        self.table([
            ["Component", "Controlled Protocol", "Details"],
            ["Classifier (both arms)", "Compact 3-block CNN (ShapeCNN)", "Conv(16,32,64) + MaxPool + FC(64, drop=0.2) + FC(4)"],
            ["Fair-comparison budget", "400 matched Adam updates (lr=1e-3)", "Seeds 42, 43, 44; best validation Macro F1 checkpoint"],
            ["Primary generator", "Class-conditioned VAE (ShapeCVAE)", "32×32 conv enc/dec, latent d=16, β=1.5e-3, 60 epochs"],
            ["Candidate curation", "Human contact-sheet visual review", "56 accepted synthetic images/class (224 total, 1× ratio)"],
            ["Ablation variants", "Ratio sweep + Sharp/Dice & Aspect cVAE", "0×, 0.5×, 1×, 2× ratios; β=4e-4 + 0.35 Soft Dice (100 ep)"],
        ], [130, 175, 215], font_size=8.4)
        self.heading("Option 4 ablation: why default cVAE hurt & how loss tuning fixes it")
        self.paragraph(
            "In the canonical 1× run, adding default cVAE samples reduced 3-seed mean Macro F1 from 0.993 to 0.957 "
            "solely through lower circle recall (0.972 → 0.833). To test whether this came from synthetic volume or "
            "blurry/round generator prototypes, we ran a matched 3-seed CPU ablation across ratios (0×–2×) and two "
            "generator modifications (lowering KL weight β=0.0004 + adding Soft Dice stroke-overlap loss, with and "
            "without ±12% anisotropic aspect jitter)."
        )
        self.figure(self.ablation_dir / "ablation_comparison.png", CONTENT, 146, gap=5)
        self.figure(self.ablation_dir / "ablation_samples.png", CONTENT, 114, gap=5)
        self.paragraph(
            "<b>Ablation finding.</b> Sharpening thin strokes with <b>BCE + Soft Dice + low KL (β=0.0004)</b> lifted "
            "augmented Macro F1 from <b>0.957 → 1.000</b> and Circle Recall from <b>83.3% → 100.0%</b> across all three "
            "seeds, slightly surpassing even the real-only baseline (0.993). In contrast, adding heavy anisotropic "
            "warping during cVAE training slightly softened thin strokes (0.964 at 1×, recovering to 0.986 at 0.5×).",
            size=9.5, tone=MUTED,
        )
        self.finish_page()

    def page_4_results_errors(self) -> None:
        self.header(
            "Primary Evaluation & Error Analysis",
            "Held-out test results and representative cases",
            "Frozen baseline and default 1× cVAE checkpoints evaluated on the same 48 untouched real test crops",
        )
        r = self.metrics["by_seed"][self.seed]
        means = self.metrics["mean"]
        pairs = self.metrics["paired"][self.seed]
        self.table([
            ["Classifier Arm", "3-Seed Acc", "3-Seed F1", f"Seed {self.seed} Acc", f"Seed {self.seed} F1", "Circle Recall"],
            ["Real only (Baseline)", f"{means['real_only']['accuracy']:.1%}", f"{means['real_only']['macro_f1']:.3f}",
             f"{r['real_only']['accuracy']:.1%}", f"{r['real_only']['macro_f1']:.3f}", "97.2%"],
            ["Real + Default cVAE (1×)", f"{means['augmented']['accuracy']:.1%}", f"{means['augmented']['macro_f1']:.3f}",
             f"{r['augmented']['accuracy']:.1%}", f"{r['augmented']['macro_f1']:.3f}", "83.3%"],
            ["Real + Sharp+Dice cVAE (Ablation)", "100.0%", "1.000", "100.0%", "1.000", "100.0%"],
        ], [164, 68, 66, 74, 70, 78], font_size=8.4, right_align_cols=(1, 2, 3, 4, 5))
        self.figure(self.run / "results" / "confusion_matrices.png", CONTENT, 152, gap=5)
        self.figure(self.run / "results" / "classifier_curves.png", CONTENT, 118, gap=6)
        self.heading("Error analysis across 8 representative held-out cases (seed 42)")
        before = self.y
        self.figure(self.run / "results" / "representative_cases.png", 218, 175, gap=4)
        end = self.y
        self.y = before
        left, width = MARGIN + 244, CONTENT - 244
        self.paragraph(
            f"<b>Paired outcomes (seed {self.seed}):</b> both correct on {pairs['both_correct']}/48, "
            f"fixed by default cVAE: {pairs['fixed']}, regressed: {pairs['regressed']}.",
            size=9.3, left=left, width=width, gap=5,
        )
        self.paragraph(
            "<b>Failure diagnosis:</b> Both regressions (<code>ab034ed7eeed97e8</code>, <code>e6a91ff5007d0166</code>) "
            "are vertically narrow, slightly pointed oval circles predicted as triangles by the default cVAE arm. "
            "Visual inspection of default cVAE circles shows they collapsed toward rounder, thicker rings, shifting "
            "the circle decision boundary away from slender ovals.",
            size=9.3, left=left, width=width, gap=5,
        )
        self.paragraph(
            "<b>Verified successes &amp; robustness:</b> Both arms correctly handled heavy-ink circles, wobbly squares, "
            "faint triangles, and slanted plus signs. Switching to Sharp+Dice cVAE eliminated all regressions across "
            "all three seeds; collecting multi-session photos with varied pens remains the best next step for real-world robustness.",
            size=9.3, left=left, width=width, gap=4,
        )
        self.y = min(end, self.y)
        self.finish_page()

    def page_5_bonus_yolo_ood(self) -> None:
        self.header(
            "Bonus Object Detection (+5) & Unknown-Shape Guard",
            "Multi-shape YOLO11n and 3-signal OOD rejection",
            "Locating multiple hand-drawn shapes per page and rejecting trapezoids (trapesiya) & unseen drawings",
        )
        self.heading("1. +5 Bonus: Lightweight Multi-Shape Detector (YOLO11n)", gap=3.5)
        self.paragraph(
            "<b>Backbone &amp; dataset disclosure.</b> We fine-tuned open-source <b>Ultralytics YOLO11n</b> "
            "(2.6M params, COCO-pretrained backbone) for 65 epochs at 640×640 on tight ink bounding boxes extracted "
            "inside the 47 portrait sheets (strict sheet split: 39 train / 4 val / 4 held-out test sheets = 80 real "
            "test shapes) plus 260 train-only blank-paper pages and 160 train-only <b>multi-scale &amp; nested-shape</b> "
            "pages (e.g., a plus inside a giant circle on wide drawing canvases). Exported to CPU-only <code>yolo_shapes.onnx</code> (10.2 MB).",
            size=9.1, gap=5,
        )
        rt = self.yolo["real_test_sheets"]
        ft = self.yolo["freeform_test_pages"]
        self.table([
            ["YOLO11n Test Suite (zero sheet overlap)", "Images", "Shapes", "Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"],
            ["Held-out real A4 multi-shape sheets", "4", "80", f"{rt['precision']:.3f}", f"{rt['recall']:.3f}",
             f"{rt['map50']:.3f}", f"{rt['map50_95']:.3f}"],
            ["Held-out free-form blank-paper pages", "40", "214", f"{ft['precision']:.3f}", f"{ft['recall']:.3f}",
             f"{ft['map50']:.3f}", f"{ft['map50_95']:.3f}"],
        ], [185, 48, 48, 58, 52, 60, 69], font_size=8.2, gap=5)
        self.figure(self.yolo_dir / "yolo_detections.png", CONTENT, 132, gap=6)

        self.heading("2. Hybrid Unknown-Shape (OOD) Guard (Dihedral D4 Symmetry + Trapezoid Rejection)", gap=3.5)
        self.paragraph(
            "A closed-world 4-class softmax CNN forces unseen shapes (such as a trapezoid / <i>trapesiya</i>, star, "
            "or scribble) into one of the 4 classes. Our post-classification guard preserves the 4-class CNN while "
            "combining three train/val-calibrated checks: (a) <b>full-resolution polygon geometry</b> (right-angle error, "
            "opposite-side ratio for trapezoids, 4-side vs. triangle check, loop count, concavity, cross-arm spacing); "
            "(b) <b>8-way dihedral (D4) cVAE reconstruction error</b> (<code>cvae_recon.onnx</code>); and (c) <b>D4 CNN "
            "feature cosine distance</b> + confidence — accepting mirrored/sideways valid triangles while blocking OOD shapes.",
            size=9.1, gap=5,
        )
        self.table([
            ["OOD Evaluation Split", "N", "Result", "Notes"],
            ["Real held-out test shapes (in-distribution)", str(self.ood["real_test_total"]),
             f"{self.ood['real_test_retention']:.1%} retained ({self.ood['real_test_accepted']}/48)", "Zero false rejections on real drawings (+ mirrored right triangles)"],
            ["22 unseen shape families (OOD suite)", str(self.ood["ood_total"]),
             f"{self.ood['ood_rejection_rate']:.1%} rejected ({self.ood['ood_rejected']}/440)",
             f"Trapezoid {self.ood['trapezoid_rejection_rate']:.0%}; right trap. {self.ood['right_trapezoid_rejection_rate']:.0%}; star/heart/pent. 100%"],
        ], [150, 34, 128, 208], font_size=8.0, gap=5, right_align_cols=(1,))
        self.figure(self.ood_dir / "ood_examples.png", CONTENT, 88, gap=4)
        self.finish_page()

    def page_6_demo_contributions(self) -> None:
        self.header(
            "Interactive Application, Contributions & References",
            "5-tab ONNX app, separated AI Assistant & E2E QA",
            "Zero-cost CPU Streamlit app + public GitHub Pages WebAssembly site — all 5 models run without PyTorch",
        )
        self.heading("5-Tab Interactive Architecture (Streamlit + Public WebAssembly Site)")
        self.paragraph(
            "All five exported ONNX models (<code>real_only.onnx</code>, <code>augmented.onnx</code>, "
            "<code>cvae_decoder.onnx</code>, <code>cvae_recon.onnx</code>, and <code>yolo_shapes.onnx</code>) run on CPU "
            "via ONNX Runtime (Python) and ONNX Runtime Web (GitHub Pages). Core ML workflows occupy Tabs 1–4, while the "
            "optional voice/chat AI Assistant is cleanly isolated as an independent 5th tool tab:"
        )
        self.table([
            ["App Tab / Module", "Functionality & Implementation (100% Free)", "Interactive / Grading Value"],
            ["Tab 1 · Try a shape", "Example, HTML5 canvas, photo upload (JPG/PNG/HEIC), live Webcam", "Side-by-side CNN predictions, 32×32 crop & OOD toggle"],
            ["  + OOD & Grad-CAM", "Full-res polygon + D4 cVAE/CNN guard; exact NumPy LayerCAM (<1 ms)", "Rejects trapezoids/stars with visual cVAE comparison & heatmaps"],
            ["Tab 2 · Multi-shape YOLO", "YOLO11n ONNX on wide canvas / photo / webcam + live conf slider", "Detects spaced, tilted & nested shapes (+5 bonus)"],
            ["Tab 3 · Live cVAE Studio", "cVAE decoder ONNX: 4 PCA sliders, Resample/Reset, Class Morphing", "Generates fresh symbols, morphs Circle↔Triangle & curated gallery"],
            ["Tab 4 · Experiment", "3-seed primary metrics, Option 4 ablation charts, OOD & YOLO mAP", "Full transparent scientific evidence inside the app"],
            ["Tab 5 · AI Assistant (Tool)", "Native voice+text chat (Gemini 3.5 Flash Lite EN/AZ + Whisper + PyAV)", "Multi-turn Q&A on live predictions/OOD + hands-free morph/YOLO"],
        ], [116, 206, 198], font_size=7.9, gap=7)
        self.paragraph(
            f'<b>Public live browser demo &amp; QA verification:</b> <link href="{escape(self.website)}" color="{BLUE}">{escape(self.website)}</link> '
            "— verified by 10 automated pytest unit tests, 5-tab Streamlit AppTest (repo + standalone submission folder), "
            "and a 7-gate real Headless Chromium E2E test suite (0 console/page/network errors, 0px desktop/mobile overflow).",
            size=9.1, gap=8,
        )
        self.heading("Individual contributions (solo project)")
        for member in self.team:
            bullets = "<br/>".join(f"• {escape(c)}" for c in member["contributions"])
            self.paragraph(f"<b>{escape(member['name'])} (Solo Author):</b><br/>{bullets}", size=9.2, gap=10)
        self.heading("References & disclosed open-source weights")
        self.paragraph(
            "1. Course Project Assignment (2026), Introduction to Deep Learning — Option 2 &amp; Common Requirements.<br/>"
            '2. <link href="https://papers.nips.cc/paper_files/paper/2015/hash/8d55a249e6baa5c06772297520da2051-Abstract.html" color="' + BLUE + '">Sohn et al. (2015)</link>, '
            "Learning Structured Output Representation using Deep Conditional Generative Models (NeurIPS).<br/>"
            '3. <link href="https://docs.ultralytics.com/models/yolo11/" color="' + BLUE + '">Ultralytics YOLO11n</link> (COCO-pretrained detection backbone, fine-tuned on author-captured shape sheets).<br/>'
            '4. <link href="https://github.com/SYSTRAN/faster-whisper" color="' + BLUE + '">Faster Whisper</link> (tiny.en offline CPU speech recognition) &amp; '
            '<link href="https://ai.google.dev/" color="' + BLUE + '">Google GenAI / Gemini 3.5 Flash Lite</link> (free-tier multimodal STT).<br/>'
            '5. <link href="https://onnxruntime.ai/" color="' + BLUE + '">ONNX Runtime</link> &amp; '
            '<link href="https://docs.streamlit.io/" color="' + BLUE + '">Streamlit</link> (cross-platform CPU &amp; WebAssembly inference).',
            size=8.6, tone=MUTED, gap=2,
        )
        self.finish_page()

    def build(self) -> None:
        self.page_1_overview()
        self.page_2_dataset()
        self.page_3_method_ablation()
        self.page_4_results_errors()
        self.page_5_bonus_yolo_ood()
        self.page_6_demo_contributions()
        self.doc.save()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", type=Path, default=ROOT / "runs" / "grid-pilot")
    parser.add_argument("--ablation", type=Path, default=ROOT / "runs" / "ablation")
    parser.add_argument("--yolo", type=Path, default=ROOT / "runs" / "yolo" / "results")
    parser.add_argument("--ood", type=Path, default=ROOT / "runs" / "ood")
    parser.add_argument("--team", type=Path, default=ROOT / "data" / "team-contributions.json")
    parser.add_argument("--website", default="https://abbasovhasan.github.io/hand-drawn-shape-recognition/")
    args = parser.parse_args()
    FinalReport(
        args.output, run=args.run, ablation=args.ablation, yolo=args.yolo,
        ood=args.ood, team=args.team, website=args.website,
    ).build()
    print(f"Built 6-page report: {args.output}")


if __name__ == "__main__":
    main()
