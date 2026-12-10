"""Build the polished 10-slide editable PowerPoint (.pptx) for the final presentation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]

# Shared visual design tokens matching Shape Lab & Final Report
NAVY = RGBColor(0x15, 0x24, 0x41)
INK = RGBColor(0x17, 0x25, 0x42)
MUTED = RGBColor(0x45, 0x5B, 0x7E)
BLUE = RGBColor(0x31, 0x58, 0xBD)
TEAL = RGBColor(0x0E, 0x74, 0x64)
MINT_TXT = RGBColor(0x9D, 0xE8, 0xD3)
CRIMSON = RGBColor(0xB8, 0x32, 0x27)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
PAPER = RGBColor(0xF5, 0xF8, 0xFD)
LIGHT_BLUE = RGBColor(0xE9, 0xF0, 0xFB)
LIGHT_MINT = RGBColor(0xE8, 0xF6, 0xF1)
LIGHT_RED = RGBColor(0xFD, 0xEC, 0xEA)
BORDER = RGBColor(0xD3, 0xDF, 0xF0)
FONT = "DejaVu Sans"


def _set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _box(slide, left: float, top: float, w: float, h: float, fill: RGBColor, border: RGBColor | None = None):
    shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(w), Inches(h))
    shape.adjustments[0] = 0.06
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if border is not None:
        shape.line.color.rgb = border
        shape.line.width = Pt(1.0)
    else:
        shape.line.fill.background()
    return shape


def _text(
    slide, text: str, left: float, top: float, w: float, h: float,
    *, size: float = 16, color: RGBColor = INK, bold: bool = False, align=PP_ALIGN.LEFT,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.03)
    for idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        run = p.add_run()
        run.text = line
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.color.rgb = color
        run.font.bold = bold
    return tb


def _picture_fit(slide, path: Path, left: float, top: float, max_w: float, max_h: float, *, center: bool = True):
    with Image.open(path) as img:
        iw, ih = img.size
    scale = min(max_w / iw, max_h / ih)
    w, h = iw * scale, ih * scale
    x = left + (max_w - w) / 2 if center else left
    y = top + (max_h - h) / 2 if center else top
    return slide.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def _notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


def _header(slide, eyebrow: str, title: str, subtitle: str, page_num: int, total_pages: int = 10) -> None:
    _set_bg(slide, PAPER)
    _text(slide, eyebrow.upper(), 0.65, 0.35, 9.5, 0.3, size=10.5, color=TEAL, bold=True)
    _text(slide, title, 0.65, 0.62, 11.8, 0.58, size=27, color=NAVY, bold=True)
    _text(slide, subtitle, 0.65, 1.22, 11.8, 0.42, size=13.5, color=MUTED)
    # Subtle footer
    _text(slide, "Hand-Drawn Shape Recognition · Hasan Abbasov", 0.65, 7.05, 8.0, 0.28, size=9.5, color=MUTED)
    _text(slide, f"{page_num} / {total_pages}", 11.6, 7.05, 1.1, 0.28, size=9.5, color=MUTED, align=PP_ALIGN.RIGHT)


def build_deck(
    output: Path,
    *,
    run: Path,
    ablation_dir: Path,
    yolo_dir: Path,
    ood_dir: Path,
    team_path: Path,
    website: str,
) -> None:
    metrics = json.loads((run / "results" / "metrics.json").read_text(encoding="utf-8"))
    ablation = json.loads((ablation_dir / "ablation_summary.json").read_text(encoding="utf-8"))
    yolo = json.loads((yolo_dir / "yolo_metrics.json").read_text(encoding="utf-8"))
    ood = json.loads((ood_dir / "ood_benchmark.json").read_text(encoding="utf-8"))
    author = json.loads(team_path.read_text(encoding="utf-8"))["members"][0]["name"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    preview = ROOT / "output" / "preview"
    examples = ROOT / "demo_assets" / "examples"

    # --- Slide 1: Cover ---
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, NAVY)
    if (preview / "grid-reference.jpg").is_file():
        _picture_fit(s1, preview / "grid-reference.jpg", 7.45, 0.35, 5.45, 6.8)
    _text(s1, "INTRODUCTION TO DEEP LEARNING  ·  OPTION 2 + BONUS", 0.75, 0.95, 6.4, 0.4, size=12, color=MINT_TXT, bold=True)
    _text(s1, "Hand-drawn shape\nrecognition", 0.72, 1.55, 6.5, 1.9, size=42, color=WHITE, bold=True)
    _text(s1, "Controlled cVAE augmentation study, ablation, OOD guard, and YOLO11n multi-shape detector",
          0.75, 3.65, 6.2, 1.2, size=19, color=RGBColor(0xDC, 0xE8, 0xFB))
    _box(s1, 0.75, 5.25, 5.7, 1.35, RGBColor(0x1E, 0x33, 0x5B), RGBColor(0x47, 0x67, 0x9E))
    _text(s1, f"Author: {author} (Solo Project)\nStack: PyTorch · ONNX Runtime · YOLO11n · Streamlit · Gemini Free STT",
          0.95, 5.42, 5.3, 1.05, size=12.5, color=WHITE)
    _notes(s1, "Open with the core research question: does adding cVAE-generated images improve a CNN on unseen hand-drawn shapes? Highlight the complete zero-cost pipeline including Option 4 ablation, OOD trapezoid guard, and +5 bonus YOLO11n detector.")

    # --- Slide 2: Research Question & 4 Classes ---
    s2 = prs.slides.add_slide(blank)
    _header(s2, "Research Question", "Does cVAE synthetic data help?",
            "Fair, controlled comparison of two identical CNNs on four compact hand-drawn symbol classes", 2)
    for i, lbl in enumerate(("circle", "square", "triangle", "plus")):
        x = 0.72 + i * 3.05
        _box(s2, x, 1.95, 2.75, 3.3, WHITE, BORDER)
        _picture_fit(s2, examples / f"{lbl}.png", x + 0.25, 2.1, 2.25, 2.35)
        _text(s2, lbl.title(), x, 4.6, 2.75, 0.45, size=19, color=NAVY, bold=True, align=PP_ALIGN.CENTER)
    _box(s2, 0.72, 5.65, 11.9, 1.0, LIGHT_BLUE, BORDER)
    _text(s2, "Fair-Comparison Rule: Only the training set changes (Real only vs. Real + reviewed cVAE samples).\nSame 3-block CNN, same 400 optimizer updates, same 3 seeds (42, 43, 44), and the same untouched real test set.",
          0.95, 5.78, 11.4, 0.8, size=14.5, color=BLUE, bold=True)
    _notes(s2, "Introduce the four visually distinct compact classes and the strict fair-comparison protocol required by Option 2.")

    # --- Slide 3: Dataset & Sheet-Grouped Splits ---
    s3 = prs.slides.add_slide(blank)
    _header(s3, "Dataset Design & Provenance", "Self-captured sheets with sheet-level isolation",
            "58 hand-drawn HEIC A4 grids audited into 320 visually verified crops (80 per class)", 3)
    if (preview / "grid-reference.jpg").is_file():
        _picture_fit(s3, preview / "grid-reference.jpg", 0.7, 1.85, 4.1, 4.95)
    _box(s3, 5.15, 1.85, 7.45, 2.45, WHITE, BORDER)
    _text(s3, "Fixed 70% / 15% / 15% Split by Physical Sheet", 5.4, 2.02, 7.0, 0.4, size=17.5, color=NAVY, bold=True)
    _text(s3, "• Train: 224 crops (56/class) from 16 distinct sheets\n"
              "• Validation: 48 crops (12/class) from 4 distinct sheets\n"
              "• Test (held out): 48 crops (12/class) from 4 distinct sheets\n"
              "• Programmatically enforced SHA-256 manifest — zero sheet leakage",
          5.4, 2.52, 7.0, 1.65, size=13.5, color=INK)
    _box(s3, 5.15, 4.55, 7.45, 2.25, LIGHT_MINT, RGBColor(0xB8, 0xDF, 0xD2))
    _text(s3, "Transparent Methodological Note", 5.4, 4.72, 7.0, 0.38, size=16, color=TEAL, bold=True)
    _text(s3, "All 58 original photos are self-captured A4 grid sheets from one continuous 6-minute session "
              "(well below the 400-photo cap). Cells were perspective-corrected and border-trimmed before cropping. "
              "The held-out test set evaluates generalization across physical sheets within one session; "
              "live webcam & canvas testing provides an additional out-of-session check.",
          5.4, 5.18, 7.0, 1.5, size=12.5, color=INK)
    _notes(s3, "Explain the 58 A4 sheets, 320 reviewed crops, strict physical-sheet split isolation, and transparent single-session limitation.")

    # --- Slide 4: Shared Preprocessing & Hybrid OOD Guard ---
    s4 = prs.slides.add_slide(blank)
    _header(s4, "Preprocessing & Safety Guard", "32 × 32 normalization + Hybrid Unknown-Shape Guard",
            "Stops trapezoids (trapesiya), stars, hearts & random drawings from being forced into a 4-class guess", 4)
    _box(s4, 0.68, 1.82, 5.8, 2.3, WHITE, BORDER)
    _text(s4, "Shared Deterministic Preprocessing", 0.9, 1.95, 5.4, 0.35, size=15.5, color=BLUE, bold=True)
    _text(s4, "1. EXIF orient + Gaussian local-background removal + Otsu ink mask\n"
              "2. Rejects empty, clipped, or multi-mark single-shape uploads\n"
              "3. Preserves full-resolution ink mask (for polygon checks) AND\n"
              "    aspect-preserving square-padded 32 × 32 input for CNN/cVAE",
          0.9, 2.38, 5.4, 1.6, size=12.2, color=INK)
    _box(s4, 6.72, 1.82, 5.9, 2.3, LIGHT_RED, RGBColor(0xF1, 0xBF, 0xB8))
    _text(s4, "3-Signal OOD Guard (D4 Symmetry)", 6.95, 1.95, 5.5, 0.35, size=15.0, color=CRIMSON, bold=True)
    _text(s4, f"• Full-res Geometry: angles, opposite-side ratio (trapezoids!), 4-side vs tri\n"
              f"• 8-Way Dihedral (D4) cVAE Recon + CNN Cosine Distance (handles mirrored △!)\n"
              f"• Real test retention: {ood['real_test_retention']:.1%} ({ood['real_test_accepted']}/{ood['real_test_total']})  |  "
              f"22-class OOD: {ood['ood_rejection_rate']:.1%} ({ood['ood_rejected']}/{ood['ood_total']})\n"
              f"• Trapezoid: {ood['trapezoid_rejection_rate']:.0%}  |  Right trapezoid: {ood['right_trapezoid_rejection_rate']:.0%}  |  Star/Heart: 100%",
          6.95, 2.38, 5.5, 1.65, size=11.7, color=INK)
    _picture_fit(s4, ood_dir / "ood_examples.png", 0.68, 4.25, 11.95, 2.65)
    _notes(s4, f"Explain why a closed-world softmax labels a trapezoid as a square, and show how our 3-signal OOD guard catches trapezoids, stars, hearts, and pentagons at {ood['ood_rejection_rate']:.1%} rejection ({ood['trapezoid_rejection_rate']:.0%} trapezoids) while keeping {ood['real_test_retention']:.1%} of real test shapes.")

    # --- Slide 5: Controlled Method ---
    s5 = prs.slides.add_slide(blank)
    _header(s5, "Controlled Methodology", "Same CNN architecture, different training data",
            "Matched initialization, 400 optimizer updates, mild affine augmentation, and validation F1 checkpointing", 5)
    _box(s5, 0.72, 1.9, 5.75, 2.2, LIGHT_BLUE, BORDER)
    _text(s5, "Arm 1 — Real-Only Baseline CNN", 0.95, 2.08, 5.3, 0.4, size=18, color=BLUE, bold=True)
    _text(s5, "• 3-block ShapeCNN: Conv(16→32→64) + MaxPool + FC(64) + FC(4)\n"
              "• Trained on 224 real crops only (56/class)\n"
              "• Mild training-only jitter: ±12° rot, ±9% scale, ±2 px shift",
          0.95, 2.58, 5.3, 1.35, size=13, color=INK)
    _box(s5, 6.82, 1.9, 5.78, 2.2, LIGHT_MINT, RGBColor(0xB8, 0xDF, 0xD2))
    _text(s5, "Arm 2 — Real + cVAE CNN", 7.05, 2.08, 5.35, 0.4, size=18, color=TEAL, bold=True)
    _text(s5, "• Class-conditioned ShapeCVAE (d=16 latent) trained on train split only\n"
              "• Generated candidates visually reviewed on contact sheets\n"
              "• 56 accepted synthetic crops/class added (224 real + 224 cVAE = 1×)",
          7.05, 2.58, 5.35, 1.35, size=13, color=INK)
    _picture_fit(s5, run / "results" / "classifier_curves.png", 0.95, 4.25, 11.4, 2.65)
    _notes(s5, "Walk through the two matched arms and point out the clean validation convergence across 400 updates.")

    # --- Slide 6: Main Results & Error Analysis ---
    s6 = prs.slides.add_slide(blank)
    _header(s6, "Primary Held-Out Results", "Default cVAE slightly hurt narrow-oval circles",
            "Evaluated across 3 paired seeds (42, 43, 44) on the same 48 untouched real test crops", 6)
    means = metrics["mean"]
    r42 = metrics["by_seed"][str(metrics["demo_seed"])]
    _box(s6, 0.72, 1.82, 5.75, 1.55, LIGHT_BLUE, BORDER)
    _text(s6, "Real-Only Baseline (3-Seed Mean)", 0.95, 1.94, 5.3, 0.32, size=15, color=BLUE, bold=True)
    _text(s6, f"{means['real_only']['accuracy']:.1%} Acc   |   Macro F1 {means['real_only']['macro_f1']:.3f}",
          0.95, 2.32, 5.3, 0.45, size=22, color=NAVY, bold=True)
    _text(s6, f"Seed 42: {r42['real_only']['accuracy']:.1%} (48/48)  ·  Circle Recall: 97.2%", 0.95, 2.86, 5.3, 0.35, size=12, color=MUTED)

    _box(s6, 6.82, 1.82, 5.78, 1.55, LIGHT_MINT, RGBColor(0xB8, 0xDF, 0xD2))
    _text(s6, "Default cVAE 1× Augmented (3-Seed Mean)", 7.05, 1.94, 5.35, 0.32, size=15, color=TEAL, bold=True)
    _text(s6, f"{means['augmented']['accuracy']:.1%} Acc   |   Macro F1 {means['augmented']['macro_f1']:.3f}",
          7.05, 2.32, 5.35, 0.45, size=22, color=NAVY, bold=True)
    _text(s6, f"Seed 42: {r42['augmented']['accuracy']:.1%} (46/48; 0 fixed, 2 regressed)  ·  Circle Recall: 83.3%",
          7.05, 2.86, 5.35, 0.35, size=12, color=MUTED)

    _picture_fit(s6, run / "results" / "confusion_matrices.png", 0.72, 3.5, 7.2, 3.35)
    _box(s6, 8.15, 3.55, 4.45, 3.25, WHITE, BORDER)
    _text(s6, "Error Analysis Insight", 8.38, 3.72, 4.0, 0.38, size=16.5, color=NAVY, bold=True)
    _text(s6, "• Square, Triangle, and Plus reached 100% recall in both arms.\n\n"
              "• Every error of the default cVAE arm occurred on slender, vertically narrow oval circles misclassified as triangles.\n\n"
              "• Hypothesis: default BCE + β=1.5e-3 produced overly round, blurry circles — tested directly in Option 4 ablation!",
          8.38, 4.2, 4.0, 2.45, size=12.5, color=INK)
    _notes(s6, "Emphasize that an honest finding where default cVAE slightly hurt is scientifically valuable — and directly motivated our Option 4 ablation.")

    # --- Slide 7: Option 4 Scientific Ablation ---
    s7 = prs.slides.add_slide(blank)
    _header(s7, "Option 4 Scientific Ablation", "Tuning cVAE loss lifts Macro F1 from 0.957 → 1.000",
            "Controlled synthetic-ratio sweep (0×–2×) + Sharp Soft-Dice Low-β cVAE on the same 3 seeds", 7)
    _picture_fit(s7, ablation_dir / "ablation_comparison.png", 0.72, 1.8, 11.9, 3.65)
    _box(s7, 0.72, 5.58, 11.9, 1.28, LIGHT_MINT, RGBColor(0xB8, 0xDF, 0xD2))
    _text(s7, "Ablation Breakthrough: Why Generator Quality Matters More Than Volume", 0.95, 5.7, 11.4, 0.35, size=15.5, color=TEAL, bold=True)
    _text(s7, "• Default cVAE (β=1.5e-3, pure BCE) dropped Circle Recall from 97.2% → 83.3% at 1×.\n"
              "• Lowering KL (β=0.0004) + adding Soft Dice stroke-overlap loss (100 epochs) sharpened thin hand-drawn strokes and achieved "
              "100.0% Accuracy / 1.000 Macro F1 / 100.0% Circle Recall across all 3 seeds (beating even the 0.993 real-only baseline).",
          0.95, 6.08, 11.4, 0.72, size=12.3, color=INK)
    _notes(s7, "Highlight the strong experimental arc: observe failure → form hypothesis → run controlled ablation → validate fix at 1.000 Macro F1 across 3 seeds.")

    # --- Slide 8: +5 Bonus YOLO11n Multi-Shape Detector ---
    s8 = prs.slides.add_slide(blank)
    _header(s8, "Optional Bonus (+5 Points)", "Multi-shape YOLO11n object detector",
            "Detects, locates & counts multiple hand-drawn shapes per page — exported to CPU ONNX (10.2 MB)", 8)
    rt, ft = yolo["real_test_sheets"], yolo["freeform_test_pages"]
    _picture_fit(s8, yolo_dir / "yolo_detections.png", 0.68, 1.82, 7.65, 5.05)
    _box(s8, 8.55, 1.85, 4.1, 2.35, LIGHT_BLUE, BORDER)
    _text(s8, "Held-Out Test Metrics", 8.78, 2.0, 3.7, 0.35, size=16.5, color=BLUE, bold=True)
    _text(s8, f"Real A4 Sheets (4 sheets, 80 shapes):\n"
              f"  mAP@0.5 = {rt['map50']:.3f}  |  mAP@50-95 = {rt['map50_95']:.3f}\n"
              f"  Precision = {rt['precision']:.3f}  |  Recall = {rt['recall']:.3f}\n\n"
              f"Free-Form Pages (40 pages, 214 shapes):\n"
              f"  mAP@0.5 = {ft['map50']:.3f}  |  mAP@50-95 = {ft['map50_95']:.3f}",
          8.78, 2.42, 3.7, 1.7, size=12.0, color=INK)
    _box(s8, 8.55, 4.4, 4.1, 2.45, WHITE, BORDER)
    _text(s8, "Training & Multi-Scale", 8.78, 4.55, 3.7, 0.35, size=15.0, color=NAVY, bold=True)
    _text(s8, "• Backbone: Ultralytics YOLO11n (2.6M params, COCO-pretrained)\n"
              "• Tight ink boxes inside 47 sheets (39 train / 4 val / 4 test; zero overlap)\n"
              "• +260 blank-paper + 160 multi-scale & nested train pages → detects giant circles with inner + (94% / 90%)!",
          8.78, 4.98, 3.7, 1.75, size=11.6, color=INK)
    _notes(s8, "Show both held-out real sheets (20/20 shapes detected) and free-form blank-paper pages (0.999 mAP@50-95). Highlight our +160 multi-scale/nested train pages that let YOLO cleanly detect a plus drawn inside a giant circle! Disclose COCO-pretrained YOLO11n backbone clearly.")

    # --- Slide 9: Interactive Demo, Explainability & Separated AI Assistant ---
    s9 = prs.slides.add_slide(blank)
    _header(s9, "Interactive 5-Tab App & Live Demo", "Grad-CAM, Live cVAE, YOLO & Separated AI Assistant",
            "All 5 ONNX models run on CPU (Streamlit) & WebAssembly (GitHub Pages) — verified by 7-gate Chromium E2E QA", 9)
    _picture_fit(s9, ood_dir / "gradcam_livecvae.png", 0.68, 1.8, 11.95, 2.65)
    _box(s9, 0.68, 4.6, 7.6, 2.25, WHITE, BORDER)
    _text(s9, "5 Cleanly Separated Tabs (100% Free Stack)", 0.9, 4.72, 7.2, 0.35, size=15.0, color=BLUE, bold=True)
    _text(s9, "• Tab 1 (Try a shape): Draw / Upload / Webcam → CNN comparison, Grad-CAM & Trapezoid OOD Guard.\n"
              "• Tab 2 (Multi-shape YOLO): Wide canvas / photo → detects spaced & nested shapes + live conf slider.\n"
              "• Tab 3 (Live cVAE Studio): 4 PCA style sliders, Resample/Reset, Class Morphing & curated gallery.\n"
              "• Tab 4 (Experiment) & Tab 5 (✨ AI Assistant Tool): Separate EN/AZ voice+text chat (Gemini Free / Whisper) answering live OOD/YOLO questions & controlling morph/YOLO.",
          0.9, 5.10, 7.2, 1.68, size=11.0, color=INK)
    _box(s9, 8.5, 4.6, 4.12, 2.25, LIGHT_MINT, RGBColor(0xB8, 0xDF, 0xD2))
    _text(s9, "Public Browser Demo", 8.7, 4.74, 3.7, 0.35, size=15.5, color=TEAL, bold=True)
    _text(s9, "abbasovhasan.github.io\n/hand-drawn-shape-\nrecognition/", 8.7, 5.16, 2.35, 0.95, size=10.2, color=BLUE, bold=True)
    _text(s9, "Scan QR to try\non your phone!", 8.7, 6.18, 2.1, 0.55, size=10.5, color=MUTED)
    if (preview / "website-qr.png").is_file():
        _picture_fit(s9, preview / "website-qr.png", 11.08, 5.15, 1.38, 1.38)
    _notes(s9, "Walk through all 5 tabs: Tab 1 (Try a shape with Grad-CAM + trapezoid OOD rejection), Tab 2 (YOLO11n multi-shape & nested shapes), Tab 3 (Live cVAE Studio & Class Morphing), Tab 4 (Experiment & Ablation), and Tab 5 (separated AI Assistant tool with bilingual EN/AZ voice & text Q&A). Mention the 7-gate Headless Chromium E2E QA suite.")

    # --- Slide 10: Takeaways & Conclusions ---
    s10 = prs.slides.add_slide(blank)
    _header(s10, "Conclusions", "What this project proved & delivered",
            f"End-to-end zero-cost deep learning workflow completed by {author}", 10)
    cards = [
        ("1. Fair Scientific Method", BLUE, LIGHT_BLUE,
         "Controlled 3-seed comparison proved synthetic cVAE data is not automatically better: default BCE cVAE hurt narrow-oval circle recall (0.993 → 0.957)."),
        ("2. Ablation Breakthrough", TEAL, LIGHT_MINT,
         "Testing the failure hypothesis with Soft Dice + lower KL (β=0.0004) sharpened synthetic strokes and achieved 1.000 Macro F1 across all 3 seeds."),
        ("3. Real-World Safety (OOD + D4)", CRIMSON, LIGHT_RED,
         f"Dihedral-symmetric 3-signal OOD Guard rejects {ood['ood_rejection_rate']:.1%} of 22 unseen shapes ({ood['trapezoid_rejection_rate']:.0%} trapezoids) while keeping {ood['real_test_retention']:.1%} of real test shapes."),
        ("4. Bonus YOLO + 5-Tab Verified App", NAVY, WHITE,
         "Multi-scale/nested YOLO11n hit 1.000 mAP@0.5 (0.999 free-form mAP50-95); 5-tab Streamlit & WebAssembly app (with separated EN/AZ AI Assistant) passed 10 unit + 7 Chromium E2E QA gates."),
    ]
    for idx, (heading, col, bg, desc) in enumerate(cards):
        col_i, row_i = idx % 2, idx // 2
        x = 0.72 + col_i * 6.08
        y = 1.9 + row_i * 2.48
        _box(s10, x, y, 5.8, 2.22, bg, BORDER)
        _text(s10, heading, x + 0.25, y + 0.2, 5.3, 0.42, size=17.5, color=col, bold=True)
        _text(s10, desc, x + 0.25, y + 0.72, 5.3, 1.35, size=13.0, color=INK)
    _notes(s10, "Close cleanly summarizing all four pillars: controlled evaluation, Option 4 ablation breakthrough, real-world OOD safety, and +5 bonus YOLO + deployed ONNX apps. Invite the instructor to test unseen drawings live!")

    output.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output))
    print(f"Saved 10-slide presentation: {output}")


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
    build_deck(
        args.output, run=args.run, ablation_dir=args.ablation,
        yolo_dir=args.yolo, ood_dir=args.ood, team_path=args.team, website=args.website,
    )


if __name__ == "__main__":
    main()
