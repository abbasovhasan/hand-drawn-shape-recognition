"""Automated test suite verifying preprocessing, OOD guard, ONNX parity, Grad-CAM, cVAE, YOLO, and Voice STT."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shape_lab import LABELS
from shape_lab.detector import MultiShapeDetector
from shape_lab.inference import ModelPair
from shape_lab.preprocess import ImageInputError, prepare_shape
from shape_lab.sketch import render
from shape_lab.voice import (
    _decode_audio,
    describe_command,
    parse_command,
    parse_gemini_json,
    transcribe_with_fallback,
    validate_audio,
)

BUNDLE = ROOT / "demo_assets" / "model_bundle"
EXAMPLES = ROOT / "demo_assets" / "examples"


def _make_wav(seconds: float = 1.0, freq: float = 440.0, amp: int = 8000, rate: int = 16000) -> bytes:
    t = np.linspace(0, seconds, int(rate * seconds), endpoint=False)
    pcm = (amp * np.sin(2 * np.pi * freq * t)).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def test_bundle_loads_and_predicts_all_four_examples():
    models = ModelPair(BUNDLE)
    for label in LABELS:
        prep = prepare_shape(EXAMPLES / f"{label}.png")
        assert prep.ink is not None and prep.ink.size > 0
        preds = models.predict(prep)
        assert preds["real_only"].label == label
        assert preds["augmented"].label == label
        ood = models.assess_ood(prep, preds)
        assert ood.known, f"Known {label} example rejected: {ood.reasons}"


def test_ood_guard_rejects_trapezoid_star_heart_and_pentagon():
    models = ModelPair(BUNDLE)
    rng = np.random.default_rng(123)
    for kind in ("trapezoid", "right_trapezoid", "star", "heart", "pentagon", "figure_eight", "t_shape"):
        rejected = 0
        for _ in range(5):
            img = render(kind, rng, size=320, photo=False)
            try:
                prep = prepare_shape(img)
            except ImageInputError:
                rejected += 1
                continue
            preds = models.predict(prep)
            ood = models.assess_ood(prep, preds)
            if not ood.known:
                rejected += 1
        assert rejected >= 4, f"Expected OOD guard to reject {kind}, got {rejected}/5"


def test_grad_cam_and_live_cvae_on_cpu():
    models = ModelPair(BUNDLE)
    prep = prepare_shape(EXAMPLES / "circle.png")
    preds = models.predict(prep)
    for arm in ModelPair.arms:
        cam = models.grad_cam(prep, preds, arm)
        assert cam is not None and cam.size == (256, 256)
        assert np.asarray(cam).std() > 5.0

    assert models.live_cvae is not None
    img, crop = models.live_cvae.sample("triangle", [0.5, -0.5, 0.0, 0.0], seed=1, noise=0.2)
    assert img.size == (256, 256) and crop.shape == (32, 32)
    morph_img, morph_crop = models.live_cvae.morph("circle", "square", 0.5)
    assert morph_img.size == (256, 256) and morph_crop.shape == (32, 32)


def test_yolo_multi_shape_detector_onnx():
    yolo_path = BUNDLE / "yolo_shapes.onnx"
    assert yolo_path.is_file()
    detector = MultiShapeDetector(yolo_path)
    img = Image.open(EXAMPLES / "multi_shape_example.jpg").convert("RGB")
    dets = detector.detect(img, conf=0.35)
    assert len(dets) >= 3
    assert all(d.label in LABELS and 0.35 <= d.confidence <= 1.0 for d in dets)
    annotated = detector.draw(img, dets)
    assert annotated.size == img.size


def test_voice_fuzzy_whisper_and_gemini_json_routing():
    # English exact + fuzzy near-misses
    assert parse_command("analyze the drawing") == ("analyze", None)
    assert parse_command("compare models") == ("analyze", None)
    assert parse_command("So try and pull.") == ("gallery", "triangle")
    assert parse_command("show me triagles") == ("gallery", "triangle")
    assert parse_command("detect all shapes") == ("detect", None)
    assert parse_command("generate a square") == ("generate", "square")
    assert parse_command("show ablation results") == ("experiment", None)
    # Azerbaijani direct phrasing
    assert parse_command("şəkli yoxla") == ("analyze", None)
    assert parse_command("üçbucaqları göstər") == ("gallery", "triangle")
    assert parse_command("bütün fiqurları tap") == ("detect", None)
    # Gemini JSON structured parser
    txt, cmd = parse_gemini_json('```json\n{"transcript": "üçbucaqları göstər", "action": "gallery", "target_class": "triangle"}\n```')
    assert txt == "üçbucaqları göstər" and cmd == ("gallery", "triangle")
    # Audio validation + quiet microphone normalization + transparent Gemini missing-key fallback
    wav = _make_wav(1.0)
    validate_audio(wav)
    res = transcribe_with_fallback(wav, engine="gemini", api_key="", whisper_loader=lambda: _DummyWhisper())
    assert res.command == ("gallery", "circle")
    assert "offline" in res.engine.lower()
    assert "GEMINI_API_KEY" in res.note
    assert "Circle" in describe_command(res.command)

    # Quiet microphone (RMS ~40) surrounded by silence should normalize cleanly instead of failing
    t_sig = np.linspace(0, 0.8, 12800, endpoint=False)
    quiet = np.concatenate([
        np.zeros(8000, dtype=np.float32),
        (55.0 * np.sin(2 * np.pi * 300 * t_sig)).astype(np.float32),
        np.zeros(8000, dtype=np.float32),
    ]).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(quiet.tobytes())
    norm = _decode_audio(buf.getvalue())
    assert float(np.abs(norm).max()) > 0.80
    assert len(norm) < len(quiet)  # leading/trailing silence trimmed!


def test_cvae_reconstruct_for_class_visual_ood():
    models = ModelPair(BUNDLE)
    prep = prepare_shape(EXAMPLES / "square.png")
    recon = models.reconstruct_for_class(prep, "square")
    assert recon is not None and recon.size == (256, 256)


def test_dihedral_ood_accepts_right_mirrored_and_sideways_triangles():
    models = ModelPair(BUNDLE)
    variants = [
        [(90, 70), (90, 290), (290, 290)],     # standard 90-deg right triangle
        [(270, 70), (270, 290), (70, 290)],    # mirrored 90-deg right triangle
        [(180, 120), (40, 250), (320, 250)],   # wide obtuse triangle
        [(80, 90), (80, 270), (290, 180)],     # sideways triangle
    ]
    for pts in variants:
        img = Image.new("RGB", (360, 360), "white")
        ImageDraw.Draw(img).line(pts + [pts[0]], fill="black", width=9, joint="curve")
        prep = prepare_shape(img)
        preds = models.predict(prep)
        ood = models.assess_ood(prep, preds)
        assert preds["real_only"].label == "triangle"
        assert ood.known, f"Valid triangle rejected: {ood.reasons}"


def test_conversational_voice_qa_routing_and_offline_context():
    from shape_lab.voice import (
        answer_question_offline,
        ask_text_assistant,
        is_question,
        parse_command,
        parse_gemini_response,
    )

    assert is_question("Why was this triangle rejected?")
    assert is_question("Bu trapesiya niyə rədd edildi?")
    # Questions mentioning a shape name must NOT accidentally jump to the gallery
    assert parse_command("Why was this triangle rejected?") is None
    assert parse_command("Trapesiya niyə kvadrat sayılmır?") is None

    tr, cmd, ans = parse_gemini_response(
        '{"transcript":"Bu fiqur niyə rədd edildi?","action":"question","target_class":null,'
        '"answer":"Bu fiqur trapesiya olduğu üçün OOD qoruyucusu tərəfindən rədd edildi."}'
    )
    assert tr == "Bu fiqur niyə rədd edildi?"
    assert cmd is None
    assert "trapesiya" in ans.lower()

    ctx = {
        "latest_analysis": {
            "real_only": {"label": "square", "confidence": 0.94},
            "augmented": {"label": "square", "confidence": 0.91},
            "ood": {"known": False, "reasons": ["Opposite sides differ too much in length (looks like a trapezoid)."]},
        }
    }
    offline_ans = answer_question_offline("Why was this shape rejected?", ctx)
    assert "trapezoid" in offline_ans.lower()

    text_res = ask_text_assistant("Which model is better?", engine="auto", api_key="", context=ctx)
    assert text_res.command is None
    assert "100.0%" in text_res.answer or "1.000" in text_res.answer


def test_ai_assistant_rich_actions_and_universal_audio_decoding():
    import subprocess
    import tempfile
    import os
    from shape_lab.voice import _decode_audio, parse_command_with_params

    cmd, params = parse_command_with_params("morph circle to triangle")
    assert cmd == ("morph", "circle") and params["target_b"] == "triangle"

    cmd, _ = parse_command_with_params("turn off OOD guard")
    assert cmd == ("toggle_ood", "off")

    cmd, _ = parse_command_with_params("show Grad-CAM")
    assert cmd == ("toggle_cam", "on")

    cmd, _ = parse_command_with_params("resample style")
    assert cmd == ("resample", None)

    # Verify PyAV universal decoder reads real WebM/Opus audio (not just 16-bit PCM WAV!)
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as f:
        webm_path = f.name
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=1.0", "-c:a", "libopus", webm_path],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        decoded = _decode_audio(Path(webm_path).read_bytes())
        assert decoded.dtype == np.float32 and len(decoded) >= 8000
        assert float(np.abs(decoded).max()) > 0.80
    finally:
        if os.path.exists(webm_path):
            os.remove(webm_path)


class _DummySegment:
    text = "show circles"


class _DummyWhisper:
    def transcribe(self, *args, **kwargs):
        return [_DummySegment()], None


def test_input_validation_errors():
    with pytest.raises(ImageInputError):
        prepare_shape(b"")
    with pytest.raises(ImageInputError):
        prepare_shape(b"not an image")
    blank = Image.new("RGB", (200, 200), "white")
    with pytest.raises(ImageInputError):
        prepare_shape(blank)
