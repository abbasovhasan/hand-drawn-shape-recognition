"""Shape Lab — Interactive Streamlit web application for hand-drawn shape recognition.

Features:
- Side-by-side comparison of Real-only CNN vs. cVAE-augmented CNN (CPU ONNX Runtime)
- Hybrid 3-signal Unknown-Shape (OOD) Guard with D4 symmetry rejecting trapezoids & unseen shapes
- Exact analytical LayerCAM / Grad-CAM explainability overlays for both CNNs
- +5 Bonus YOLO11n Multi-Shape Object Detector (ONNX Runtime, multi-shape canvas / photo / webcam)
- Live cVAE Studio (PCA style sliders + smooth class morphing via ONNX decoder) + curated gallery
- Docked ✨ Shape Lab AI Assistant (sidebar chat with native Streamlit audio input, multi-turn
  memory, free-tier Gemini EN & AZ voice/text Q&A, rich app control, and offline Whisper fallback)
- Live Webcam capture, photo upload (JPG/PNG/HEIC), interactive drawing canvas
"""

from __future__ import annotations

import base64
from collections import Counter
from dataclasses import dataclass
import hashlib
from html import escape
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import streamlit as st

from shape_lab import LABELS, LABEL_NAMES
from shape_lab.detector import MultiShapeDetector
from shape_lab.inference import ModelPair, Prediction
from shape_lab.ood import OODResult
from shape_lab.preprocess import ImageInputError, PreparedShape, prepare_shape, read_image
from shape_lab.voice import (
    VoiceResult,
    ask_text_assistant,
    audio_duration_seconds,
    describe_command,
    load_voice_model,
    transcribe_with_fallback,
    validate_audio,
)

ROOT = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("SHAPE_ASSET_DIR", ROOT / "demo_assets"))
BUNDLE = ASSETS / "model_bundle"
SOURCE = ROOT / "shape_lab"
ARM_NAMES = {"real_only": "Real only", "augmented": "With cVAE samples"}
SECTIONS = (
    "Try a shape",
    "Multi-shape detector (YOLO)",
    "Generated gallery & Live cVAE",
    "Experiment & Ablation",
)
CANVAS_HTML = """
<div class="pad">
  <canvas width="360" height="360" aria-label="Drawing area"></canvas>
  <button type="button">Clear drawing</button>
</div>
"""
WIDE_CANVAS_HTML = """
<div class="pad">
  <canvas width="560" height="360" aria-label="Multi-shape drawing area"></canvas>
  <button type="button">Clear drawing</button>
</div>
"""
CANVAS_CSS = """
.pad {display:grid; justify-items:center; gap:.7rem; background:#edf2fa; border-radius:.8rem; padding:.85rem;}
canvas {width:min(100%,18rem); height:auto; aspect-ratio:1; background:white; box-shadow:0 1px 8px #223e6c1c;
        border:1px solid #c3d2ea; border-radius:.6rem; cursor:crosshair; touch-action:none;}
button {font:inherit; font-size:.87rem; font-weight:600; border:1px solid #c3d2ea; border-radius:.5rem;
        background:#fff; color:#213a62; padding:.4rem .75rem; cursor:pointer;}
button:hover {background:#e2ecfe;}
"""
WIDE_CANVAS_CSS = CANVAS_CSS.replace(
    "width:min(100%,18rem); height:auto; aspect-ratio:1;",
    "width:100%; height:auto; aspect-ratio:560/360;",
)
@dataclass(frozen=True)
class Analysis:
    digest: str
    image: PreparedShape
    predictions: dict[str, Prediction]
    ood: OODResult


@st.cache_resource
def load_models(path: Path, revision: int) -> ModelPair:
    return ModelPair(path)


@st.cache_resource
def load_detector(path: Path, revision: int) -> MultiShapeDetector | None:
    if not path.is_file():
        return None
    return MultiShapeDetector(path)


@st.cache_resource
def get_voice_model():
    return load_voice_model()


@st.cache_resource
def canvas_component():
    return st.components.v2.component(
        "shape_drawing_canvas", html=CANVAS_HTML, css=CANVAS_CSS,
        js=(SOURCE / "canvas.js").read_text(encoding="utf-8"),
    )


@st.cache_resource
def wide_canvas_component():
    return st.components.v2.component(
        "multi_shape_drawing_canvas", html=WIDE_CANVAS_HTML, css=WIDE_CANVAS_CSS,
        js=(SOURCE / "canvas.js").read_text(encoding="utf-8"),
    )


def _decode_data_url(data_url: str | None, prefix: str) -> bytes | None:
    if not data_url or not data_url.startswith(prefix):
        return None
    try:
        return base64.b64decode(data_url.split(",", 1)[1], validate=True)
    except ValueError:
        return None


def _canvas(key: str = "shape_sketch", state_key: str = "last_sketch", wide: bool = False) -> bytes | None:
    comp = wide_canvas_component() if wide else canvas_component()
    result = comp(
        key=key, default={"png": None}, data={"png": st.session_state.get(state_key)},
        on_png_change=lambda: None,
    )
    if result.png is not None:
        st.session_state[state_key] = result.png
    return _decode_data_url(st.session_state.get(state_key), "data:image/png;base64,")


def _default_gemini_key() -> str:
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        return ""


def _hero() -> None:
    st.html("<style>" + (SOURCE / "style.css").read_text(encoding="utf-8") + "</style>")
    st.html("""
    <header class="shape-hero">
      <div>
        <div class="shape-brand">Shape Lab · Hasan Abbasov</div>
        <h1>Hand-drawn shape recognition</h1>
        <p>Compare Real-only vs. cVAE-augmented CNNs, guard against unknown shapes, inspect Grad-CAM, generate live cVAE shapes, and detect multiple shapes with YOLO11n.</p>
      </div>
      <div class="shape-tiles" aria-hidden="true">
        <div class="shape-tile circle"><i></i></div><div class="shape-tile"><i></i></div>
        <div class="shape-tile triangle"><i></i></div><div class="shape-tile plus"><i></i></div>
      </div>
    </header>
    """)


def _build_voice_context(models: ModelPair, ood_enabled: bool, show_cam: bool) -> dict:
    """Build a compact factual snapshot of live app state + verified metrics for AI Assistant Q&A."""
    ctx: dict = {
        "active_tab": st.session_state.get("section", SECTIONS[0]),
        "settings": {"ood_guard_enabled": ood_enabled, "grad_cam_enabled": show_cam},
        "project_facts": {
            "author": "Hasan Abbasov (solo project, Introduction to Deep Learning — Option 2 + Bonus Object Detection)",
            "dataset": "58 HEIC A4 grid photos, 320 visually reviewed crops across 24 physical sheets (224 train / 48 val / 48 test, zero sheet leakage).",
            "primary_3seed": "Real-only CNN: 99.3% Acc / 0.993 Macro F1; Default cVAE (1x): 95.8% Acc / 0.957 F1 (circle recall dropped to 83.3% due to blurry cVAE ovals).",
            "option4_ablation": "Sharp+Dice Low-beta cVAE (beta=0.0004, 100 epochs, 1x) boosted augmented CNN to 100.0% Acc / 1.000 Macro F1 / 100.0% Circle Recall across all 3 seeds.",
            "ood_guard": "3-signal guard (full-res polygon geometry + D4 dihedral-symmetric cVAE recon + D4 CNN feature distance): 100.0% real test retention (48/48), 98.9% rejection across 22 unseen shapes (435/440), 100% trapezoid (trapesiya) & right trapezoid rejection.",
            "yolo_bonus": "Fine-tuned YOLO11n: 1.000 mAP@0.5 (0.976 mAP@50-95) on held-out real sheets; 1.000 mAP@0.5 (0.991 mAP@50-95) on free-form pages.",
        },
    }
    analysis: Analysis | None = st.session_state.get("analysis")
    if analysis is not None:
        r = analysis.predictions["real_only"]
        a = analysis.predictions["augmented"]
        g = analysis.ood.geometry or {}
        ctx["latest_analysis"] = {
            "real_only": {"label": r.label, "confidence": round(r.confidence, 4)},
            "augmented": {"label": a.label, "confidence": round(a.confidence, 4)},
            "ood": {
                "known": analysis.ood.known,
                "reasons": list(analysis.ood.reasons),
                "geometry": {
                    k: round(float(g[k]), 3)
                    for k in ("circularity", "aspect", "triangle_fill", "quad_angle_error", "hull_corners", "closed")
                    if k in g and isinstance(g[k], (int, float))
                },
                "signals": {
                    k: {"value": round(v["value"], 3), "threshold": round(v["threshold"], 3), "flag": v["flag"]}
                    for k, v in (analysis.ood.signals or {}).items()
                },
            },
        }
    yolo_summary = st.session_state.get("yolo_summary")
    if yolo_summary:
        ctx["latest_yolo"] = yolo_summary
    return ctx


def _ensure_assistant_messages() -> list[dict]:
    if "assistant_messages" not in st.session_state:
        st.session_state.assistant_messages = [
            {
                "role": "assistant",
                "content": (
                    "Hi! I'm **Shape Lab AI**. Click the **microphone** below to speak (or type) in **English or Azerbaijani**.\n\n"
                    "Try: *“Why was this shape rejected?”*, *“Morph circle to triangle”*, *“Detect all shapes”*, "
                    "*“Turn off OOD guard”*, or *“Trapesiya niyə rədd edildi?”*"
                ),
                "engine": "",
                "action_badge": "",
                "note": "",
            }
        ]
    return st.session_state.assistant_messages


def _dispatch_assistant_result(
    result: VoiceResult,
    *,
    voice_sec: float | None = None,
    fallback_user_text: str = "",
) -> None:
    """Append user + assistant bubbles to chat history, queue any UI action, and rerun cleanly."""
    messages = _ensure_assistant_messages()
    user_text = (result.transcript or fallback_user_text or "(voice clip)").strip()
    messages.append({
        "role": "user",
        "content": user_text,
        "voice_sec": voice_sec,
    })

    badge = describe_command(result.command, result.params) if result.command is not None else ""
    reply = (result.answer or badge or describe_command(None)).strip()
    messages.append({
        "role": "assistant",
        "content": reply,
        "action_badge": badge,
        "engine": result.engine,
        "note": result.note,
    })
    # Keep chat compact (welcome + last 24 messages)
    if len(messages) > 25:
        st.session_state.assistant_messages = [messages[0], *messages[-24:]]

    if result.command is None:
        return

    action, target = result.command
    params = result.params or {}
    st.session_state.pending_toast = f"✨ {badge}"
    if action == "analyze":
        st.session_state.pending_section = SECTIONS[0]
        st.session_state.pending_voice_analyze = True
    elif action == "detect":
        st.session_state.pending_section = SECTIONS[1]
        st.session_state.pending_voice_detect = True
    elif action == "gallery":
        st.session_state.pending_section = SECTIONS[2]
        st.session_state.pending_gallery_mode = "Curated gallery"
        if target in LABELS:
            st.session_state.pending_gallery_class = target
    elif action == "generate":
        st.session_state.pending_section = SECTIONS[2]
        st.session_state.pending_gallery_mode = "Live cVAE Studio"
        if target in LABELS:
            st.session_state.pending_live_class = target
    elif action == "resample":
        st.session_state.pending_section = SECTIONS[2]
        st.session_state.pending_gallery_mode = "Live cVAE Studio"
        if target in LABELS:
            st.session_state.pending_live_class = target
        st.session_state.pending_live_resample = True
    elif action == "morph":
        st.session_state.pending_section = SECTIONS[2]
        st.session_state.pending_gallery_mode = "Class Morphing"
        if target in LABELS:
            st.session_state.pending_morph_a = target
        if params.get("target_b") in LABELS:
            st.session_state.pending_morph_b = params["target_b"]
        if isinstance(params.get("alpha"), (int, float)):
            st.session_state.pending_morph_alpha = float(params["alpha"])
    elif action == "experiment":
        st.session_state.pending_section = SECTIONS[3]
    elif action == "toggle_ood":
        cur = bool(st.session_state.get("ood_enabled", True))
        st.session_state.pending_ood_enabled = True if target == "on" else (False if target == "off" else not cur)
    elif action == "toggle_cam":
        cur = bool(st.session_state.get("show_cam", True))
        st.session_state.pending_show_cam = True if target == "on" else (False if target == "off" else not cur)


def _sidebar_assistant(models: ModelPair) -> tuple[bool, bool]:
    """Docked Shape Lab AI Assistant (native voice + text chat, multi-turn memory) + compact Settings."""
    # Apply any voice-triggered toggle changes BEFORE instantiating widgets
    st.session_state.setdefault("ood_enabled", True)
    st.session_state.setdefault("show_cam", True)
    st.session_state.setdefault("gemini_api_key", _default_gemini_key())
    st.session_state.setdefault("voice_engine_choice", "Auto (Gemini if key set, else Whisper)")
    if "pending_ood_enabled" in st.session_state:
        st.session_state["ood_enabled"] = st.session_state.pop("pending_ood_enabled")
    if "pending_show_cam" in st.session_state:
        st.session_state["show_cam"] = st.session_state.pop("pending_show_cam")

    ood_enabled = bool(st.session_state["ood_enabled"])
    show_cam = bool(st.session_state["show_cam"])
    gemini_key = str(st.session_state.get("gemini_api_key", "")).strip()
    engine_label = str(st.session_state.get("voice_engine_choice", "Auto"))
    engine = (
        "auto" if engine_label.startswith("Auto")
        else ("gemini" if engine_label.startswith("Gemini") else "whisper")
    )

    with st.sidebar:
        head_l, head_r = st.columns([3.4, 1.0])
        head_l.markdown("### ✨ AI Assistant")
        if head_r.button("Clear", key="clear_assistant_chat", help="Clear chat history", width="stretch"):
            st.session_state.pop("assistant_messages", None)
            st.rerun()

        using_gemini = bool(gemini_key) and engine != "whisper"
        status_cls = "online" if using_gemini else "offline"
        status_txt = "Gemini Free AI · EN & AZ" if using_gemini else "Offline Whisper + Local AI · EN"
        st.html(f'<div class="assistant-pill {status_cls}"><i></i>{status_txt}</div>')

        messages = _ensure_assistant_messages()
        with st.container(height=340, border=True):
            for msg in messages:
                with st.chat_message(msg["role"]):
                    if msg["role"] == "user" and msg.get("voice_sec"):
                        st.caption(f"🎙 Voice ({msg['voice_sec']:.1f}s)")
                    st.markdown(msg["content"])
                    if msg.get("action_badge"):
                        st.caption(f"⚡ {msg['action_badge']}")
                    if msg.get("note"):
                        st.caption(f"ℹ️ {msg['note']}")
                    elif msg.get("engine"):
                        st.caption(msg["engine"])

        # One-click quick prompt chips
        qc1, qc2 = st.columns(2)
        quick_prompt: str | None = None
        if qc1.button("🔍 Analyze", key="qp_analyze", width="stretch"):
            quick_prompt = "Analyze drawing"
        if qc2.button("❓ Why rejected?", key="qp_why", width="stretch"):
            quick_prompt = "Why was this shape rejected?"
        qc3, qc4 = st.columns(2)
        if qc3.button("🔀 Morph ○→△", key="qp_morph", width="stretch"):
            quick_prompt = "Morph circle to triangle"
        if qc4.button("📦 Detect YOLO", key="qp_yolo", width="stretch"):
            quick_prompt = "Detect all shapes"

        # Official Streamlit 1.68 native voice + text chat input (Start/Stop + live waveform!)
        chat_val = st.chat_input(
            "Ask or click mic to speak (EN / AZ)…",
            accept_audio=True,
            audio_sample_rate=16000,
            key="assistant_chat_input",
        )

        context = _build_voice_context(models, ood_enabled, show_cam)
        history = [{"role": m["role"], "content": m["content"]} for m in messages[1:]]

        if chat_val is not None:
            audio_file = getattr(chat_val, "audio", None)
            typed_text = (getattr(chat_val, "text", "") if not isinstance(chat_val, str) else chat_val).strip()
            if audio_file is not None:
                raw_audio = audio_file.getvalue()
                try:
                    validate_audio(raw_audio)
                    dur = audio_duration_seconds(raw_audio)
                    spinner = "Listening & thinking with Gemini…" if using_gemini else "Transcribing offline with Whisper…"
                    with st.spinner(spinner):
                        res = transcribe_with_fallback(
                            raw_audio,
                            engine=engine,
                            api_key=gemini_key,
                            whisper_loader=get_voice_model,
                            context=context,
                            history=history,
                        )
                    _dispatch_assistant_result(res, voice_sec=dur)
                except ValueError as err:
                    messages.append({"role": "user", "content": "(voice clip)", "voice_sec": 0.0})
                    messages.append({
                        "role": "assistant",
                        "content": f"Couldn't process that recording: {err}",
                        "engine": "Microphone check",
                        "action_badge": "",
                        "note": "",
                    })
                except (OSError, RuntimeError, ImportError) as err:
                    messages.append({
                        "role": "assistant",
                        "content": f"Voice transcription is unavailable on this device ({type(err).__name__}).",
                        "engine": "Voice unavailable",
                        "action_badge": "",
                        "note": "",
                    })
                st.rerun()
            elif typed_text:
                with st.spinner("Thinking…"):
                    res = ask_text_assistant(
                        typed_text,
                        engine=engine,
                        api_key=gemini_key,
                        context=context,
                        history=history,
                    )
                _dispatch_assistant_result(res, fallback_user_text=typed_text)
                st.rerun()
        elif quick_prompt:
            with st.spinner("Thinking…"):
                res = ask_text_assistant(
                    quick_prompt,
                    engine=engine,
                    api_key=gemini_key,
                    context=context,
                    history=history,
                )
            _dispatch_assistant_result(res, fallback_user_text=quick_prompt)
            st.rerun()

        st.divider()
        with st.expander("⚙️ Settings & Free API Key", expanded=False):
            ood_enabled = st.toggle(
                "Unknown-shape (OOD) guard",
                key="ood_enabled",
                help="Rejects trapezoids (trapesiya), stars, hearts, and random scribbles instead of forcing one of the 4 classes.",
            )
            show_cam = st.toggle(
                "Show Grad-CAM heatmaps",
                key="show_cam",
                help="Overlays exact analytical LayerCAM heatmaps showing which strokes drove each CNN.",
            )
            st.radio(
                "Speech & AI engine",
                ["Auto (Gemini if key set, else Whisper)", "Gemini Free AI (EN / AZ)", "Whisper Tiny (Offline EN)"],
                key="voice_engine_choice",
            )
            st.text_input(
                "Gemini API key (optional, free tier)",
                key="gemini_api_key",
                type="password",
                placeholder="AIza... (from aistudio.google.com)",
                help="Free key from aistudio.google.com enables Gemini 3.5 Flash Lite voice & chat in English & Azerbaijani.",
            )
            st.caption(
                "Author: **Hasan Abbasov** · Introduction to Deep Learning (Option 2 + Bonus YOLO). "
                "320 reviewed crops from 58 hand-drawn A4 grids."
            )

    return bool(ood_enabled), bool(show_cam)


def _image_input() -> tuple[bytes | None, str]:
    mode = st.radio("Input method", ["Example", "Draw a shape", "Upload photo", "Webcam"], horizontal=True)
    if mode == "Draw a shape":
        st.caption("Draw one circle, square, triangle, or plus — or try a trapezoid / star to test the Unknown-Shape Guard.")
        return _canvas(), mode
    if mode == "Upload photo":
        st.caption("Frame one complete shape. Dark ink on light paper works best (JPG, PNG, HEIC).")
        upload = st.file_uploader("Shape photo", type=["jpg", "jpeg", "png", "heic", "heif"], max_upload_size=16)
        return upload.getvalue() if upload is not None else None, mode
    if mode == "Webcam":
        st.caption("Hold a hand-drawn shape up to the camera on plain light paper.")
        snap = st.camera_input("Capture one shape")
        return snap.getvalue() if snap is not None else None, mode
    label = st.selectbox("Example shape", LABELS, format_func=LABEL_NAMES.get)
    path = ASSETS / "examples" / f"{label}.png"
    if not path.is_file():
        st.info("Example sketches are unavailable. Upload a photo or draw a shape.")
        return None, mode
    st.image(str(path), width=230, caption="Practice sketch")
    return path.read_bytes(), mode


def _render_raw_scores(models: ModelPair, analysis: Analysis) -> None:
    predictions, ood = analysis.predictions, analysis.ood
    for column, (arm, result) in zip(st.columns(2), predictions.items()):
        with column:
            st.html(f"""
            <div class="model-card {arm}">
              <div class="model-heading">{ARM_NAMES[arm]}</div>
              <div class="model-value">{LABEL_NAMES[result.label]}</div>
              <div class="model-confidence">{result.confidence:.1%} model confidence</div>
            </div>
            """)
    rows = "".join(
        f"<tr><th scope='row'>{LABEL_NAMES[label]}</th>"
        f"<td>{predictions['real_only'].scores[label]:.1%}</td>"
        f"<td>{predictions['augmented'].scores[label]:.1%}</td></tr>" for label in LABELS
    )
    st.html(f"""
    <table class="class-scores">
      <caption>Confidence by class</caption>
      <thead><tr><th scope="col">Shape</th><th scope="col">Real only</th><th scope="col">With cVAE</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
    """)
    if ood.signals:
        parts = []
        if "reconstruction" in ood.signals:
            s = ood.signals["reconstruction"]
            parts.append(f"cVAE recon: {s['value']:.3f} (limit {s['threshold']:.3f})")
        if "feature_distance" in ood.signals:
            s = ood.signals["feature_distance"]
            parts.append(f"CNN feature dist: {s['value']:.2f} (limit {s['threshold']:.2f})")
        if parts:
            st.caption("OOD signals — " + " · ".join(parts))
    if not ood.known:
        recon_img = models.reconstruct_for_class(analysis.image, ood.label)
        if recon_img is not None:
            c1, c2 = st.columns(2)
            c1.image(analysis.image.display_crop(), caption="Your 32 × 32 input", width=150)
            c2.image(recon_img, caption=f"cVAE attempt as {LABEL_NAMES[ood.label]}", width=150)


def _prediction_cards(models: ModelPair, analysis: Analysis, ood_enabled: bool) -> None:
    predictions = analysis.predictions
    ood = analysis.ood
    if ood_enabled and not ood.known:
        st.html(f'<div class="shape-status unknown">⚠ {escape(ood.headline)}</div>')
        items = "".join(f"<li>{escape(reason)}</li>" for reason in ood.reasons)
        st.html(f'<ul class="ood-reasons">{items}</ul>')
        with st.expander("Inspect raw 4-class CNN probabilities, cVAE reconstruction & OOD diagnostics", expanded=False):
            _render_raw_scores(models, analysis)
        return

    disagree = predictions["real_only"].label != predictions["augmented"].label
    state = "Predicted labels differ" if disagree else "Both models predict the same shape"
    if ood_enabled:
        state += " · Passed Unknown-Shape Guard"
    st.html(f'<div class="shape-status{" disagree" if disagree else ""}">{escape(state)}</div>')
    _render_raw_scores(models, analysis)


def _play(models: ModelPair, ood_enabled: bool, show_cam: bool) -> None:
    left, right = st.columns([0.95, 1.05], gap="medium")
    with left:
        with st.container(border=True):
            st.subheader("Input")
            image, mode = _image_input()
            click = st.button("Analyze shape", type="primary", width="stretch")

    voice_analyze = bool(st.session_state.pop("pending_voice_analyze", False))
    with right:
        with st.container(border=True):
            st.subheader("Model comparison")
            digest = hashlib.sha256(image).hexdigest() if image else None
            previous = st.session_state.get("analysis")
            result = previous if previous is not None and previous.digest == digest else None
            should_run = click or voice_analyze or (mode in ("Example", "Webcam") and image is not None and result is None)
            if should_run:
                try:
                    if image is None:
                        raise ImageInputError("Upload a photo, capture via webcam, or draw a shape first.")
                    if result is None:
                        crop = prepare_shape(image)
                        preds = models.predict(crop)
                        ood = models.assess_ood(crop, preds)
                        result = Analysis(digest, crop, preds, ood)
                        st.session_state.analysis = result
                    if voice_analyze and st.session_state.get("assistant_messages"):
                        last_msg = st.session_state.assistant_messages[-1]
                        if last_msg.get("role") == "assistant":
                            if ood_enabled and not result.ood.known:
                                summary = f"Result: **Unknown shape** — {result.ood.reasons[0]}"
                            else:
                                p1, p2 = result.predictions["real_only"], result.predictions["augmented"]
                                summary = (
                                    f"Result: Real-only predicts **{LABEL_NAMES[p1.label]}** ({p1.confidence:.0%}), "
                                    f"With-cVAE predicts **{LABEL_NAMES[p2.label]}** ({p2.confidence:.0%})."
                                )
                            if summary not in last_msg["content"]:
                                last_msg["content"] = f"{last_msg['content']}\n\n{summary}"
                except ImageInputError as error:
                    st.warning(str(error))
            if result is None:
                st.html('<div class="result-empty">Analyze a shape to see both predictions, OOD check, and Grad-CAM heatmaps.</div>')
                return
            _prediction_cards(models, result, ood_enabled)
            cols = st.columns(4 if show_cam else 2)
            cols[0].image(result.image.original, caption="Original input", width="stretch")
            cols[1].image(result.image.display_crop(), caption="32 × 32 model crop", width="stretch")
            if show_cam:
                cam_base = models.grad_cam(result.image, result.predictions, "real_only")
                cam_aug = models.grad_cam(result.image, result.predictions, "augmented")
                if cam_base is not None:
                    cols[2].image(cam_base, caption="Grad-CAM (Real only)", width="stretch")
                if cam_aug is not None:
                    cols[3].image(cam_aug, caption="Grad-CAM (With cVAE)", width="stretch")


def _multi_shape_detector(models: ModelPair) -> None:
    st.subheader("Multi-Shape Object Detector (YOLO11n · +5 Bonus)")
    st.caption(
        "Detects, locates, and counts multiple hand-drawn shapes in a single photograph, webcam snapshot, "
        "or wide canvas drawing using exported ONNX YOLO11n (COCO-pretrained Ultralytics backbone, "
        "fine-tuned on sheet-grouped A4 sheets + train-only free-form pages)."
    )
    yolo_info = models.metadata.get("extras", {}).get("yolo")
    if not yolo_info:
        st.warning("YOLO model weights are not bundled yet.")
        return
    yolo_path = BUNDLE / yolo_info["file"]
    detector = load_detector(yolo_path, yolo_path.stat().st_mtime_ns if yolo_path.is_file() else 0)
    if detector is None:
        st.error("Could not load yolo_shapes.onnx.")
        return

    voice_detect = bool(st.session_state.pop("pending_voice_detect", False))
    left, right = st.columns([0.95, 1.05], gap="medium")
    with left:
        with st.container(border=True):
            mode = st.radio(
                "Multi-shape input",
                ["Example page", "Draw multiple shapes", "Upload multi-shape photo", "Webcam"],
                horizontal=True,
                key="yolo_mode",
            )
            conf = st.slider("Detection confidence threshold", 0.15, 0.85, 0.35, 0.05, key="yolo_conf")
            raw_bytes: bytes | None = None
            if mode == "Example page":
                ex = ASSETS / "examples" / "multi_shape_example.jpg"
                if ex.is_file():
                    raw_bytes = ex.read_bytes()
                    st.image(str(ex), caption="Multi-shape test example", width="stretch")
                else:
                    st.info("No multi-shape example file found; upload a photo or draw multiple shapes.")
            elif mode == "Draw multiple shapes":
                st.caption("Draw 2–6 shapes anywhere on the canvas (circles, squares, triangles, plus signs).")
                raw_bytes = _canvas(key="multi_sketch", state_key="last_multi_sketch", wide=True)
            elif mode == "Upload multi-shape photo":
                up = st.file_uploader(
                    "Multi-shape photo (JPG, PNG, HEIC)",
                    type=["jpg", "jpeg", "png", "heic", "heif"],
                    max_upload_size=16,
                    key="yolo_upload",
                )
                raw_bytes = up.getvalue() if up is not None else None
            else:
                snap = st.camera_input("Hold a multi-shape page up to the camera", key="yolo_cam")
                raw_bytes = snap.getvalue() if snap is not None else None
            run_det = st.button("Detect all shapes", type="primary", width="stretch")

    digest = hashlib.sha256(raw_bytes).hexdigest() if raw_bytes else None
    if run_det or voice_detect or (mode in ("Example page", "Webcam") and raw_bytes is not None):
        st.session_state.yolo_active_digest = digest
    # Live-update boxes whenever the confidence slider moves for the active image!
    should_show = raw_bytes is not None and (
        run_det or voice_detect or mode in ("Example page", "Webcam")
        or st.session_state.get("yolo_active_digest") == digest
    )

    with right:
        with st.container(border=True):
            st.subheader("Detections & shape tally")
            if raw_bytes is None or not should_show:
                st.html('<div class="result-empty">Choose an example, draw multiple shapes, or upload a photo, then click Detect all shapes.</div>')
            else:
                try:
                    pil_img = read_image(raw_bytes)
                    dets = detector.detect(pil_img, conf=conf)
                    annotated = detector.draw(pil_img, dets)
                    counts = Counter(d.label for d in dets)
                    st.session_state.yolo_summary = {
                        "total": len(dets),
                        "counts": {lbl: counts[lbl] for lbl in LABELS if counts[lbl]},
                        "conf": float(conf),
                    }
                    if voice_detect and st.session_state.get("assistant_messages"):
                        last_msg = st.session_state.assistant_messages[-1]
                        if last_msg.get("role") == "assistant":
                            parts = ", ".join(f"{counts[lbl]} {LABEL_NAMES[lbl]}" for lbl in LABELS if counts[lbl])
                            summary = f"Detected **{len(dets)}** shape(s) ({parts or 'none'}) at conf ≥ {conf:.2f}."
                            if summary not in last_msg["content"]:
                                last_msg["content"] = f"{last_msg['content']}\n\n{summary}"
                    badges = "".join(
                        f'<span class="count-badge">{LABEL_NAMES[lbl]}: {counts[lbl]}</span>'
                        for lbl in LABELS
                    )
                    st.html(f'<div class="badge-row"><span class="count-badge">Total: {len(dets)}</span>{badges}</div>')
                    st.image(annotated, caption=f"{len(dets)} shape(s) detected (conf ≥ {conf:.2f})", width="stretch")
                    if dets:
                        st.dataframe(
                            [{"#": i + 1, "Shape": LABEL_NAMES[d.label], "Confidence": f"{d.confidence:.1%}",
                              "Box (x1, y1, x2, y2)": f"({d.box[0]:.0f}, {d.box[1]:.0f}, {d.box[2]:.0f}, {d.box[3]:.0f})"}
                             for i, d in enumerate(dets)],
                            hide_index=True,
                        )
                except ImageInputError as err:
                    st.warning(str(err))

    metrics_path = BUNDLE / yolo_info.get("metrics", "yolo_metrics.json")
    if metrics_path.is_file():
        ym = json.loads(metrics_path.read_text(encoding="utf-8"))
        with st.expander("Held-out YOLO11n evaluation metrics (mAP)"):
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Real Sheets mAP@0.5", f"{ym['real_test_sheets']['map50']:.3f}")
            c2.metric("Real Sheets mAP@0.5:0.95", f"{ym['real_test_sheets']['map50_95']:.3f}")
            c3.metric("Free-form mAP@0.5", f"{ym['freeform_test_pages']['map50']:.3f}")
            c4.metric("Free-form mAP@0.5:0.95", f"{ym['freeform_test_pages']['map50_95']:.3f}")
            if (BUNDLE / "yolo_detections.png").is_file():
                st.image(str(BUNDLE / "yolo_detections.png"), caption="Held-out real grid sheet & free-form test detections")


def _gallery(models: ModelPair) -> None:
    st.subheader("Generated symbols & Live cVAE Studio")
    modes = ["Live cVAE Studio", "Class Morphing", "Curated gallery"] if models.live_cvae else ["Curated gallery"]
    if "pending_gallery_mode" in st.session_state and st.session_state["pending_gallery_mode"] in modes:
        st.session_state["gallery_mode"] = st.session_state.pop("pending_gallery_mode")
    sub = st.radio("View", modes, horizontal=True, key="gallery_mode")

    if sub == "Live cVAE Studio" and models.live_cvae is not None:
        if "pending_live_class" in st.session_state:
            st.session_state["live_class"] = st.session_state.pop("pending_live_class")
        # Initialize slider state and handle resample / reset BEFORE instantiating widgets
        for k in range(4):
            st.session_state.setdefault(f"pca_{k}", 0.0)
        st.session_state.setdefault("live_noise", 0.0)
        if st.session_state.pop("pending_live_resample", False):
            rng = np.random.default_rng(st.session_state.get("live_seed", 0) + 1)
            st.session_state["live_seed"] = st.session_state.get("live_seed", 0) + 1
            for k in range(4):
                st.session_state[f"pca_{k}"] = float(np.round(rng.uniform(-1.9, 1.9), 1))
        if st.session_state.pop("pending_live_reset", False):
            st.session_state["live_seed"] = 0
            st.session_state["live_noise"] = 0.0
            for k in range(4):
                st.session_state[f"pca_{k}"] = 0.0

        left, right = st.columns([1.0, 1.0], gap="medium")
        with left:
            with st.container(border=True):
                label = st.radio("Target shape class", LABELS, format_func=LABEL_NAMES.get, horizontal=True, key="live_class")
                st.caption("Adjust the top 4 PCA latent style directions learned from real training drawings, or click Resample.")
                s0 = st.slider("Style axis 1 (primary variation)", min_value=-2.5, max_value=2.5, step=0.1, key="pca_0")
                s1 = st.slider("Style axis 2 (slant / aspect)", min_value=-2.5, max_value=2.5, step=0.1, key="pca_1")
                s2 = st.slider("Style axis 3 (stroke / fullness)", min_value=-2.5, max_value=2.5, step=0.1, key="pca_2")
                s3 = st.slider("Style axis 4 (fine detail)", min_value=-2.5, max_value=2.5, step=0.1, key="pca_3")
                noise = st.slider("Extra latent randomness", min_value=0.0, max_value=1.2, step=0.1, key="live_noise")
                b1, b2 = st.columns(2)
                if b1.button("Resample style", width="stretch"):
                    st.session_state.pending_live_resample = True
                    st.rerun()
                if b2.button("Reset to mean", width="stretch"):
                    st.session_state.pending_live_reset = True
                    st.rerun()
        seed = st.session_state.get("live_seed", 0)
        display, crop = models.live_cvae.sample(label, [s0, s1, s2, s3], seed=seed, noise=noise)
        live_shape = PreparedShape(display.convert("RGB"), crop, None)
        preds = models.predict(live_shape)
        with right:
            with st.container(border=True):
                st.image(display, width=256, caption=f"Live ONNX cVAE output — {LABEL_NAMES[label]}")
                st.markdown("**Live CNN verification on this generated sample**")
                for arm in ModelPair.arms:
                    p = preds[arm]
                    st.caption(f"{ARM_NAMES[arm]}: **{LABEL_NAMES[p.label]}** ({p.confidence:.1%})")
        return

    if sub == "Class Morphing" and models.live_cvae is not None:
        st.session_state.setdefault("morph_a", LABELS[0])
        st.session_state.setdefault("morph_b", LABELS[1])
        st.session_state.setdefault("morph_alpha", 0.5)
        if "pending_morph_a" in st.session_state:
            st.session_state["morph_a"] = st.session_state.pop("pending_morph_a")
        if "pending_morph_b" in st.session_state:
            st.session_state["morph_b"] = st.session_state.pop("pending_morph_b")
        if "pending_morph_alpha" in st.session_state:
            st.session_state["morph_alpha"] = st.session_state.pop("pending_morph_alpha")
        left, right = st.columns([1.0, 1.0], gap="medium")
        with left:
            with st.container(border=True):
                c1, c2 = st.columns(2)
                cls_a = c1.selectbox("Start shape (α = 0)", LABELS, format_func=LABEL_NAMES.get, key="morph_a")
                cls_b = c2.selectbox("End shape (α = 1)", LABELS, format_func=LABEL_NAMES.get, key="morph_b")
                alpha = st.slider("Morph interpolation (α)", min_value=0.0, max_value=1.0, step=0.05, key="morph_alpha")
                morph_seed = st.number_input("Latent style seed", min_value=0, max_value=999, value=0, step=1)
        display, crop = models.live_cvae.morph(cls_a, cls_b, alpha, seed=int(morph_seed))
        preds = models.predict(PreparedShape(display.convert("RGB"), crop, None))
        with right:
            with st.container(border=True):
                st.image(display, width=256, caption=f"{LABEL_NAMES[cls_a]} ({1 - alpha:.0%}) → {LABEL_NAMES[cls_b]} ({alpha:.0%})")
                st.caption(
                    f"Real-only CNN: **{LABEL_NAMES[preds['real_only'].label]}** ({preds['real_only'].confidence:.1%}) · "
                    f"Augmented CNN: **{LABEL_NAMES[preds['augmented'].label]}** ({preds['augmented'].confidence:.1%})"
                )
        return

    st.caption("Reviewed synthetic training samples produced by the conditional variational autoencoder.")
    if "pending_gallery_class" in st.session_state:
        st.session_state["gallery_class"] = st.session_state.pop("pending_gallery_class")
    label = st.radio("Shape class", LABELS, format_func=LABEL_NAMES.get, horizontal=True, key="gallery_class")
    files = models.metadata["gallery"].get(label, [])
    if not files:
        st.info("There are no exported examples for this class.")
        return
    for index in range(0, len(files), 4):
        for column, path in zip(st.columns(4), files[index:index + 4]):
            with column:
                with st.container(border=True):
                    st.image(str(BUNDLE / path), width="stretch")


def _experiment(models: ModelPair) -> None:
    st.subheader("Does synthetic cVAE data help? — Experiment & Option 4 Ablation")
    st.write("Both classifiers share the exact same 3-block CNN architecture, optimizer budget (400 updates), augmentations, and validation checkpointing on the sheet-grouped split (224 train / 48 val / 48 test).")
    metrics = json.loads((BUNDLE / "metrics.json").read_text(encoding="utf-8"))
    seed = str(models.metadata["seed"])
    result = metrics["by_seed"][seed]
    means = metrics["mean"]
    st.markdown(f"**Held-out physical-sheet test** · {metrics['test_size']} real crops · 3 paired seeds (42, 43, 44)")
    left, right = st.columns(2)
    for column, arm in zip((left, right), ModelPair.arms):
        with column:
            with st.container(border=True):
                st.markdown(f"**{ARM_NAMES[arm]}**")
                c1, c2, c3 = st.columns(3)
                c1.metric("3-Seed Mean F1", f"{means[arm]['macro_f1']:.3f}")
                c2.metric(f"Seed {seed} Acc", f"{result[arm]['accuracy']:.1%}")
                c3.metric(f"Seed {seed} F1", f"{result[arm]['macro_f1']:.3f}")
    paired = metrics["paired"][seed]
    st.caption(f"Demo seed {seed}: default 1× cVAE corrected {paired['fixed']} predictions and introduced {paired['regressed']} errors (narrow oval circles misclassified as triangles).")
    st.image(str(BUNDLE / "confusion_matrices.png"), caption="Confusion matrices on the 48 held-out real crops")

    ablation_path = BUNDLE / "ablation_summary.json"
    if ablation_path.is_file():
        st.divider()
        st.subheader("Option 4 Scientific Ablation: Synthetic Ratios & cVAE Sharpness Tuning")
        ablation = json.loads(ablation_path.read_text(encoding="utf-8"))
        st.write(
            "Testing the narrow-circle hypothesis: lowering KL regularization (β = 0.0004) and adding Soft Dice stroke-overlap "
            "loss sharpens generated strokes and lifts 3-seed mean Macro F1 from **0.957** (default cVAE) to **1.000** "
            "(fixing even the real-only baseline's narrow-circle miss on seed 44)."
        )
        if (BUNDLE / "ablation_comparison.png").is_file():
            st.image(str(BUNDLE / "ablation_comparison.png"), width="stretch")
        if (BUNDLE / "ablation_samples.png").is_file():
            st.image(str(BUNDLE / "ablation_samples.png"), width="stretch")
        rows = []
        for r in ablation["ratio_sweep"]:
            rows.append({
                "Experiment": "Ratio sweep (default cVAE)",
                "Setting": f"{r['ratio']:.1f}× ({r['synthetic_per_class']}/class)",
                "Mean Accuracy": f"{r['mean_accuracy']:.1%}",
                "Mean Macro F1": f"{r['mean_macro_f1']:.3f} ± {r['std_macro_f1']:.3f}",
                "Circle Recall": f"{r['mean_circle_recall']:.1%}",
            })
        for v in ablation["cvae_variants"][2:]:
            rows.append({
                "Experiment": "cVAE loss / diversity",
                "Setting": v["description"],
                "Mean Accuracy": f"{v['mean_accuracy']:.1%}",
                "Mean Macro F1": f"{v['mean_macro_f1']:.3f} ± {v['std_macro_f1']:.3f}",
                "Circle Recall": f"{v['mean_circle_recall']:.1%}",
            })
        st.dataframe(rows, hide_index=True)

    ood_path = BUNDLE / "ood_benchmark.json"
    if ood_path.is_file():
        st.divider()
        st.subheader("Hybrid Unknown-Shape (OOD) Guard Benchmark")
        ob = json.loads(ood_path.read_text(encoding="utf-8"))
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Real Test Retention", f"{ob['real_test_retention']:.1%}")
        c2.metric("22-Class OOD Rejection", f"{ob['ood_rejection_rate']:.1%}")
        c3.metric("Trapezoid Rejection", f"{ob['trapezoid_rejection_rate']:.1%}")
        c4.metric("Right Trapezoid Rej.", f"{ob['right_trapezoid_rejection_rate']:.1%}")
        if (BUNDLE / "ood_examples.png").is_file():
            st.image(str(BUNDLE / "ood_examples.png"), width="stretch")

    with st.expander("Training curves and per-class scores"):
        st.image(str(BUNDLE / "classifier_curves.png"))
        st.image(str(BUNDLE / "cvae_curves.png"))
        for arm in ModelPair.arms:
            st.markdown(f"**{ARM_NAMES[arm]}**")
            st.dataframe([{"Shape": LABEL_NAMES[label], **{
                "Precision": round(values["precision"], 3), "Recall": round(values["recall"], 3),
                "F1": round(values["f1"], 3), "Count": values["support"],
            }} for label, values in result[arm]["per_class"].items()], hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Shape Lab", layout="wide", initial_sidebar_state="expanded")
    _hero()
    try:
        models = load_models(BUNDLE, (BUNDLE / "bundle.json").stat().st_mtime_ns)
    except (FileNotFoundError, ValueError, KeyError) as err:
        st.error(f"The model bundle could not be loaded ({err}). Export the classifiers and try again.")
        return
    ood_enabled, show_cam = _sidebar_assistant(models)
    if toast_msg := st.session_state.pop("pending_toast", None):
        st.toast(toast_msg)
    if "pending_section" in st.session_state:
        st.session_state["section"] = st.session_state.pop("pending_section")
    section = st.radio("Project section", SECTIONS, key="section", horizontal=True, label_visibility="collapsed")
    if section == SECTIONS[1]:
        _multi_shape_detector(models)
    elif section == SECTIONS[2]:
        _gallery(models)
    elif section == SECTIONS[3]:
        _experiment(models)
    else:
        _play(models, ood_enabled, show_cam)


if __name__ == "__main__":
    main()
