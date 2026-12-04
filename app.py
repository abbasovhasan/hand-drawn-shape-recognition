"""Streamlit website for the hand-drawn shape experiment."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
from html import escape
import json
import os
from pathlib import Path

import streamlit as st

from shape_lab import LABELS, LABEL_NAMES
from shape_lab.inference import ModelPair, Prediction
from shape_lab.preprocess import ImageInputError, PreparedShape, prepare_shape
from shape_lab.voice import load_voice_model, parse_command, transcribe, validate_audio

ROOT = Path(__file__).resolve().parent
ASSETS = Path(os.environ.get("SHAPE_ASSET_DIR", ROOT / "demo_assets"))
BUNDLE = ASSETS / "model_bundle"
SOURCE = ROOT / "shape_lab"
ARM_NAMES = {"real_only": "Real only", "augmented": "With cVAE samples"}
SECTIONS = ("Try a shape", "Generated gallery", "Experiment")
CANVAS_HTML = """
<div class="pad">
  <canvas width="360" height="360" aria-label="Drawing area"></canvas>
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


@dataclass(frozen=True)
class Analysis:
    digest: str
    image: PreparedShape
    predictions: dict[str, Prediction]


@st.cache_resource
def load_models(path: Path, revision: int) -> ModelPair:
    return ModelPair(path)


@st.cache_resource
def get_voice_model():
    return load_voice_model()


@st.cache_resource
def canvas_component():
    return st.components.v2.component(
        "shape_drawing_canvas", html=CANVAS_HTML, css=CANVAS_CSS,
        js=(SOURCE / "canvas.js").read_text(encoding="utf-8"),
    )


def _canvas() -> bytes | None:
    result = canvas_component()(
        key="shape_sketch", default={"png": None}, data={"png": st.session_state.get("last_sketch")},
        on_png_change=lambda: None,
    )
    if result.png is not None:
        st.session_state.last_sketch = result.png
    png = st.session_state.get("last_sketch")
    if not png or not png.startswith("data:image/png;base64,"):
        return None
    try:
        return base64.b64decode(png.split(",", 1)[1], validate=True)
    except ValueError:
        return None


def _hero() -> None:
    st.html("<style>" + (SOURCE / "style.css").read_text(encoding="utf-8") + "</style>")
    st.html("""
    <header class="shape-hero">
      <div>
        <div class="shape-brand">Shape Lab</div>
        <h1>Hand-drawn shape recognition</h1>
        <p>Upload a photo or draw a shape to compare two CNNs trained with different data.</p>
      </div>
      <div class="shape-tiles" aria-hidden="true">
        <div class="shape-tile circle"><i></i></div><div class="shape-tile"><i></i></div>
        <div class="shape-tile triangle"><i></i></div><div class="shape-tile plus"><i></i></div>
      </div>
    </header>
    """)


def _image_input() -> tuple[bytes | None, str]:
    mode = st.radio("Input method", ["Example", "Upload photo", "Draw a shape"], horizontal=True)
    if mode == "Draw a shape":
        st.caption("Draw one circle, square, triangle, or plus with your mouse or finger.")
        return _canvas(), mode
    if mode == "Upload photo":
        st.caption("Frame one complete shape. Dark ink and a little space around it work best.")
        upload = st.file_uploader("Shape photo", type=["jpg", "jpeg", "png", "heic", "heif"], max_upload_size=16)
        return upload.getvalue() if upload is not None else None, mode
    label = st.selectbox("Example shape", LABELS, format_func=LABEL_NAMES.get)
    path = ASSETS / "examples" / f"{label}.png"
    if not path.is_file():
        st.info("Example sketches are unavailable. Upload a photo or draw a shape.")
        return None, mode
    st.image(str(path), width=230, caption="Practice sketch")
    return path.read_bytes(), mode


def _listen() -> tuple[str, str | None] | None:
    with st.expander("Voice commands", expanded=False):
        st.caption("Try “analyze drawing”, “compare models”, or “show triangles”.")
        recording = st.audio_input("Record one English command", sample_rate=16000)
        if st.button("Transcribe and run", disabled=recording is None) and recording is not None:
            try:
                voice_bytes = recording.getvalue()
                validate_audio(voice_bytes)
                with st.spinner("Transcribing with Whisper Tiny…"):
                    text = transcribe(voice_bytes, get_voice_model())
                st.session_state.last_transcript = text
                command = parse_command(text)
                if command is not None:
                    st.write("Heard", text)
                    return command
                st.info("Try one of the commands above, or use the controls.")
            except ValueError as error:
                st.info(str(error))
            except (OSError, RuntimeError, ImportError):
                st.info("Voice is unavailable on this device. Use the upload, drawing, or gallery controls.")
        if st.session_state.get("last_transcript"):
            st.caption(f"Heard “{st.session_state.last_transcript}”")
    return None


def _prediction_cards(analysis: Analysis) -> None:
    predictions = analysis.predictions
    disagree = predictions["real_only"].label != predictions["augmented"].label
    state = "Predicted labels differ" if disagree else "Both models predict the same shape"
    st.html(f'<div class="shape-status{" disagree" if disagree else ""}">{state}</div>')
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


def _play(models: ModelPair) -> None:
    left, right = st.columns([0.95, 1.05], gap="medium")
    with left:
        with st.container(border=True):
            st.subheader("Input")
            image, mode = _image_input()
            click = st.button("Analyze shape", type="primary", width="stretch")
            command = _listen()
    if command and command[0] == "gallery":
        st.session_state.pending_gallery = command[1]
        st.rerun()
    analyze = click or bool(command and command[0] == "analyze")
    with right:
        with st.container(border=True):
            st.subheader("Model comparison")
            digest = hashlib.sha256(image).hexdigest() if image else None
            previous = st.session_state.get("analysis")
            result = previous if previous is not None and previous.digest == digest else None
            if analyze or (mode == "Example" and image and result is None):
                try:
                    if image is None:
                        raise ImageInputError("Upload a photo or finish a shape on the canvas first.")
                    crop = prepare_shape(image)
                    result = Analysis(digest, crop, models.predict(crop))
                    st.session_state.analysis = result
                except ImageInputError as error:
                    st.warning(str(error))
            if result is None:
                st.html('<div class="result-empty">Analyze a shape to see both predictions and the model crop.</div>')
                return
            _prediction_cards(result)
            a, b = st.columns(2)
            a.image(result.image.original, caption="Original input", width=180)
            b.image(result.image.display_crop(), caption="32 × 32 model crop", width=180)


def _gallery(models: ModelPair) -> None:
    st.subheader("Generated symbols")
    st.caption("The cVAE samples a new image for the selected class.")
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
    st.subheader("Does synthetic data help?")
    st.write("Both classifiers use the same architecture and validation rule. The second also sees cVAE samples.")
    metrics = json.loads((BUNDLE / "metrics.json").read_text(encoding="utf-8"))
    result = metrics["by_seed"][str(models.metadata["seed"])]
    st.markdown(f"**{escape(metrics['evaluation_label'])}** · {metrics['test_size']} images")
    left, right = st.columns(2)
    for column, arm in zip((left, right), ModelPair.arms):
        with column:
            with st.container(border=True):
                st.markdown(f"**{ARM_NAMES[arm]}**")
                accuracy, macro = st.columns(2)
                accuracy.metric("Accuracy", f'{result[arm]["accuracy"]:.1%}')
                macro.metric("Macro F1", f'{result[arm]["macro_f1"]:.3f}')
    paired = metrics["paired"][str(models.metadata["seed"])]
    st.caption(f"The augmented model corrected {paired['fixed']} predictions and introduced {paired['regressed']} errors.")
    st.image(str(BUNDLE / "confusion_matrices.png"), caption="Counts on the shared held-out split")
    with st.expander("Training curves and class scores"):
        st.image(str(BUNDLE / "classifier_curves.png"))
        st.image(str(BUNDLE / "cvae_curves.png"))
        for arm in ModelPair.arms:
            st.markdown(f"**{ARM_NAMES[arm]}**")
            st.dataframe([{"Shape": LABEL_NAMES[label], **{
                "Precision": round(values["precision"], 3), "Recall": round(values["recall"], 3),
                "F1": round(values["f1"], 3), "Count": values["support"],
            }} for label, values in result[arm]["per_class"].items()], hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Shape Lab", layout="wide")
    _hero()
    try:
        models = load_models(BUNDLE, (BUNDLE / "bundle.json").stat().st_mtime_ns)
    except (FileNotFoundError, ValueError, KeyError):
        st.error("The model bundle could not be loaded. Export the two classifiers and try again.")
        return
    if models.metadata["kind"] == "preview":
        st.info("Development preview. These models use procedural practice sketches. The course photo evaluation is pending.")
    if models.metadata["kind"] == "grid-pilot":
        st.info("Photo pilot. The models use crops from single-session grid photographs. Course photo eligibility is pending.")
    if "pending_gallery" in st.session_state:
        st.session_state.section = "Generated gallery"
        st.session_state.gallery_class = st.session_state.pop("pending_gallery")
    section = st.radio("Project section", SECTIONS, key="section", horizontal=True, label_visibility="collapsed")
    if section == "Generated gallery":
        _gallery(models)
    elif section == "Experiment":
        _experiment(models)
    else:
        _play(models)


if __name__ == "__main__":
    main()
