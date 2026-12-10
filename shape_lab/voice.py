"""Voice command input: free-tier Gemini STT (EN + AZ) with offline Whisper fallback."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import io
import json
import os
import re
import wave

import numpy as np

from shape_lab import LABELS, LABEL_NAMES

DEFAULT_GEMINI_MODELS = ("gemini-flash-lite-latest", "gemini-3.5-flash-lite", "gemini-3.5-flash")

# Domain-biased initial prompt dramatically improves Whisper Tiny accuracy on commands & questions.
WHISPER_INITIAL_PROMPT = (
    "Shape Lab AI Assistant commands and questions: analyze drawing, compare models, check shape, "
    "show circles, show squares, show triangles, show plus signs, "
    "detect multiple shapes, open detector, generate circle, generate square, "
    "generate triangle, generate plus, morph circle to triangle, resample style, "
    "turn off OOD guard, turn on Grad-CAM, open experiment, show ablation results, "
    "why was this shape rejected, which model is better, explain Grad-CAM, "
    "how many shapes were detected, why is a trapezoid rejected, what is the accuracy."
)

# Exact + fuzzy command vocabulary for offline Whisper (English)
COMMANDS: dict[str, tuple[str, str | None]] = {
    "analyze": ("analyze", None),
    "analyze drawing": ("analyze", None),
    "analyze the drawing": ("analyze", None),
    "analyze this drawing": ("analyze", None),
    "analyze shape": ("analyze", None),
    "check drawing": ("analyze", None),
    "check shape": ("analyze", None),
    "compare model": ("analyze", None),
    "compare models": ("analyze", None),
    "compare the models": ("analyze", None),
    "detect shapes": ("detect", None),
    "detect multiple shapes": ("detect", None),
    "detect all shapes": ("detect", None),
    "multi shape": ("detect", None),
    "open detector": ("detect", None),
    "yolo": ("detect", None),
    "generate shape": ("generate", None),
    "open studio": ("generate", None),
    "open experiment": ("experiment", None),
    "show results": ("experiment", None),
    "show ablation": ("experiment", None),
}

CLASS_SYNONYMS: dict[str, tuple[str, ...]] = {
    "circle": ("circle", "circles", "round", "oval", "daire", "dairə"),
    "square": ("square", "squares", "box", "kvadrat"),
    "triangle": ("triangle", "triangles", "dry angles", "try and pull", "ucbucaq", "üçbucaq"),
    "plus": ("plus", "pluses", "plus sign", "plus signs", "cross", "pilus", "üstəgəl", "ustegel"),
}

for label, words in CLASS_SYNONYMS.items():
    for w in words:
        COMMANDS[f"show {w}"] = ("gallery", label)
        COMMANDS[f"show me {w}"] = ("gallery", label)
        COMMANDS[f"open {w}"] = ("gallery", label)
        COMMANDS[f"generate {w}"] = ("generate", label)
        COMMANDS[f"make {w}"] = ("generate", label)

for wording in ("so triangle", "so triangles", "so try and pull", "show triangle gallery"):
    COMMANDS[wording] = ("gallery", "triangle")


@dataclass(frozen=True)
class VoiceResult:
    transcript: str
    command: tuple[str, str | None] | None
    engine: str
    note: str = ""
    answer: str = ""
    params: dict | None = None


QUESTION_STARTERS = (
    "why", "what", "how", "which", "who", "when", "where", "is ", "are ", "does ", "do ",
    "explain", "tell me", "describe",
    "niyə", "niye", "nə", "ne ", "necə", "nece", "hansı", "hansi", "kim", "izah", "de ",
)


def is_question(text: str) -> bool:
    """Detect whether a spoken/typed utterance is a conversational question rather than a UI command."""
    raw = text.strip().lower()
    if not raw:
        return False
    if "?" in raw:
        return True
    norm = _normalize_text(raw)
    if any(norm.startswith(s.strip() + " ") or norm == s.strip() for s in QUESTION_STARTERS):
        return True
    if any(k in norm for k in ("explain", "why ", "rejected", "difference", "better", "niyə", "niye", "izah", "fərq", "ferq")):
        return True
    return False


def describe_command(command: tuple[str, str | None] | None, params: dict | None = None) -> str:
    """Human-readable summary of the app action executed for an assistant command."""
    if command is None:
        return "Try a command (“analyze drawing”, “morph circle to triangle”, “detect shapes”, “turn off OOD guard”) or ask any question!"
    action, target = command
    cls_name = LABEL_NAMES.get(target, "") if target else ""
    if action == "analyze":
        return "Analyzed current shape on Try a shape"
    if action == "gallery":
        return f"Opened Curated gallery → {cls_name or 'Circle'}"
    if action == "generate":
        return f"Opened Live cVAE Studio{f' → {cls_name}' if cls_name else ''}"
    if action == "resample":
        return "Resampled a fresh Live cVAE style"
    if action == "morph":
        other = (params or {}).get("target_b")
        other_name = LABEL_NAMES.get(other, "Square" if target != "square" else "Triangle")
        return f"Opened Class Morphing: {cls_name or 'Circle'} → {other_name}"
    if action == "detect":
        return "Opened Multi-shape YOLO detector"
    if action == "experiment":
        return "Opened Experiment & Ablation results"
    if action == "toggle_ood":
        state = "ON" if target == "on" else ("OFF" if target == "off" else "toggled")
        return f"Unknown-Shape (OOD) Guard → {state}"
    if action == "toggle_cam":
        state = "ON" if target == "on" else ("OFF" if target == "off" else "toggled")
        return f"Grad-CAM heatmaps → {state}"
    return f"Executed action: {action}"


def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-z\u00c0-\u024f\u018f\u0259]+", " ", text.lower()).strip()
    cleaned = cleaned.replace("analyse", "analyze")
    cleaned = re.sub(r"\bthe\b", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _detect_classes_in_order(normalized: str) -> list[str]:
    """Return distinct shape classes mentioned in order of appearance."""
    found: list[tuple[int, str]] = []
    for label, words in CLASS_SYNONYMS.items():
        best_pos = None
        for w in words:
            pos = normalized.find(w)
            if pos != -1 and (best_pos is None or pos < best_pos):
                best_pos = pos
        if best_pos is not None:
            found.append((best_pos, label))
    found.sort(key=lambda item: item[0])
    return [lbl for _, lbl in found]


def _detect_class(normalized: str) -> str | None:
    ordered = _detect_classes_in_order(normalized)
    if ordered:
        return ordered[0]
    tokens = normalized.split()
    best_label, best_ratio = None, 0.72
    for token in tokens:
        if len(token) < 4:
            continue
        for label, words in CLASS_SYNONYMS.items():
            for w in words:
                if " " in w:
                    continue
                ratio = SequenceMatcher(None, token, w).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_label = label
    return best_label


def _parse_toggle_state(normalized: str) -> str:
    if any(k in normalized for k in ("off", "disable", "hide", "stop", "bağla", "bagla", "söndür", "sondur", "gizlət", "gizlet")):
        return "off"
    if any(k in normalized for k in ("on", "enable", "show", "aç", "ac ", "yandır", "yandir", "göstər", "goster")):
        return "on"
    return "toggle"


def parse_command_with_params(text: str) -> tuple[tuple[str, str | None] | None, dict | None]:
    """Map an English (or Azerbaijani) utterance to (command, optional params)."""
    normalized = _normalize_text(text)
    if not normalized:
        return None, None
    if normalized in COMMANDS:
        return COMMANDS[normalized], None
    # Conversational questions should be answered rather than mis-routed into tab switches.
    if is_question(text):
        return None, None

    # Settings toggles (OOD guard / Grad-CAM)
    if any(k in normalized for k in ("ood", "guard", "qoruyucu", "unknown shape")) and any(
        k in normalized for k in ("turn", "toggle", "enable", "disable", "switch", "off", "on", "bağla", "bagla", "aç", "söndür", "yandır")
    ):
        return ("toggle_ood", _parse_toggle_state(normalized)), None
    if any(k in normalized for k in ("grad cam", "gradcam", "heatmap", "heat map")) and any(
        k in normalized for k in ("turn", "toggle", "enable", "disable", "show", "hide", "off", "on", "bağla", "bagla", "aç", "göstər", "gizlət")
    ):
        return ("toggle_cam", _parse_toggle_state(normalized)), None

    ordered_classes = _detect_classes_in_order(normalized)
    target_class = ordered_classes[0] if ordered_classes else _detect_class(normalized)

    if any(k in normalized for k in ("morph", "blend", "interpolat", "çevir", "cevir")):
        cls_a = ordered_classes[0] if len(ordered_classes) >= 1 else "circle"
        cls_b = ordered_classes[1] if len(ordered_classes) >= 2 else ("square" if cls_a != "square" else "triangle")
        return ("morph", cls_a), {"target_b": cls_b, "alpha": 0.5}
    if any(k in normalized for k in ("resample", "another style", "new style", "başqa stil", "baska stil")):
        return ("resample", target_class), None
    if any(k in normalized for k in ("detect", "multi", "yolo", "all shape", "count", "tap", "hamisi", "hamısı")):
        return ("detect", None), None
    if any(k in normalized for k in ("generate", "create", "sample", "studio", "yarat")):
        return ("generate", target_class), None
    if any(k in normalized for k in ("experiment", "ablation", "metric", "result", "nəticə", "netice")):
        return ("experiment", None), None
    if target_class is not None and any(k in normalized for k in ("show", "open", "gallery", "göstər", "goster", "see", "view")):
        return ("gallery", target_class), None
    if any(k in normalized for k in ("analyze", "compare", "check", "predict", "classify", "yoxla", "müqayisə", "muqayise")):
        return ("analyze", None), None

    best_cmd, best_score = None, 0.70
    for phrase, cmd in COMMANDS.items():
        score = SequenceMatcher(None, normalized, phrase).ratio()
        if score > best_score:
            best_score = score
            best_cmd = cmd
    if best_cmd is not None:
        return best_cmd, None
    if target_class is not None:
        return ("gallery", target_class), None
    return None, None


def parse_command(text: str) -> tuple[str, str | None] | None:
    """Map an English (or Azerbaijani) transcript to an app action."""
    cmd, _ = parse_command_with_params(text)
    return cmd


def load_voice_model():
    from faster_whisper import WhisperModel

    return WhisperModel(
        os.environ.get("SHAPE_WHISPER_MODEL", "tiny.en"),
        device="cpu", compute_type="int8", cpu_threads=2, num_workers=1,
    )


def _trim_and_normalize(samples: np.ndarray, rate: int = 16000) -> np.ndarray:
    """Trim leading/trailing silence and normalize quiet microphones to -1.4 dBFS."""
    peak = float(np.abs(samples).max())
    if peak < 1e-5:
        return samples
    # Active-speech mask (relative to peak so quiet laptop microphones still trim cleanly)
    thresh = max(1e-4, peak * 0.08)
    active = np.flatnonzero(np.abs(samples) >= thresh)
    if active.size > 0:
        pad = int(0.18 * rate)
        start = max(0, int(active[0]) - pad)
        end = min(len(samples), int(active[-1]) + pad)
        if end - start >= int(0.20 * rate):
            samples = samples[start:end]
    new_peak = float(np.abs(samples).max())
    if new_peak > 1e-4:
        samples = np.clip(samples * (0.85 / new_peak), -1.0, 1.0).astype(np.float32)
    return samples


def _encode_wav_16k(samples: np.ndarray) -> bytes:
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(pcm.tobytes())
    return buf.getvalue()


def _decode_with_pyav(recording: bytes) -> tuple[np.ndarray, int]:
    """Universal audio decoder via PyAV (supports WebM/Opus, OGG, MP4/M4A, MP3, 24/32-bit WAV)."""
    import av

    with av.open(io.BytesIO(recording)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError("No audio track found in this recording.")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        chunks: list[np.ndarray] = []
        for frame in container.decode(audio_streams[0]):
            for resampled in resampler.resample(frame):
                arr = resampled.to_ndarray().reshape(-1).astype(np.float32)
                if arr.size:
                    chunks.append(arr)
        for resampled in resampler.resample(None):
            arr = resampled.to_ndarray().reshape(-1).astype(np.float32)
            if arr.size:
                chunks.append(arr)
    if not chunks:
        raise ValueError("The recording contained no audio samples.")
    return np.concatenate(chunks), 16000


def _decode_audio(recording: bytes) -> np.ndarray:
    """Decode WAV/WebM/OGG/MP4/MP3 recordings into normalized 16 kHz mono float32 audio."""
    if not recording:
        raise ValueError("No audio data received. Try recording again.")
    if len(recording) > 12_000_000:
        raise ValueError("Recording is too long — keep voice messages under 30 seconds.")

    samples: np.ndarray | None = None
    rate = 16000
    # Fast path: standard 16-bit PCM WAV
    try:
        with wave.open(io.BytesIO(recording)) as audio:
            rate = audio.getframerate()
            channels = audio.getnchannels()
            if audio.getsampwidth() == 2 and channels in (1, 2) and rate > 0:
                pcm = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
                if pcm.size:
                    samples = pcm.reshape(-1, channels).mean(axis=1, dtype=np.float32) / 32768.0
    except (wave.Error, EOFError, ZeroDivisionError):
        samples = None

    # Universal fallback: PyAV handles WebM/Opus, OGG, MP4, 32-bit float WAV, etc.
    if samples is None:
        try:
            samples, rate = _decode_with_pyav(recording)
        except Exception as error:
            raise ValueError("This recording could not be read. Click the microphone icon and try again.") from error

    duration = len(samples) / float(rate) if rate > 0 else 0.0
    if duration < 0.20:
        raise ValueError("Recording was too short (< 0.2s). Click the mic, speak clearly, then stop.")
    if duration > 30.0:
        raise ValueError("Recording exceeded 30 seconds. Keep voice messages under 30 seconds.")

    peak = float(np.abs(samples).max()) if samples.size else 0.0
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if samples.size else 0.0
    # Only reject truly dead/muted microphones (< -66 dBFS peak & < -76 dBFS RMS)
    if not samples.size or (peak < 0.0005 and rms < 0.00015):
        raise ValueError(
            "Your microphone captured complete silence. Check your OS/browser mic input selection and volume."
        )

    if rate != 16000:
        positions = np.arange(round(len(samples) * 16000 / rate)) * (rate / 16000)
        samples = np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)
    return _trim_and_normalize(samples, rate=16000)


def audio_duration_seconds(recording: bytes) -> float:
    """Return trimmed audio duration in seconds (0.0 if unreadable)."""
    try:
        return len(_decode_audio(recording)) / 16000.0
    except Exception:
        return 0.0


def validate_audio(recording: bytes) -> None:
    _decode_audio(recording)


def transcribe(recording: bytes, model) -> str:
    samples = _decode_audio(recording)
    segments, _ = model.transcribe(
        samples,
        language="en",
        beam_size=3,
        initial_prompt=WHISPER_INITIAL_PROMPT,
        condition_on_previous_text=False,
        without_timestamps=True,
        temperature=0.0,
    )
    return " ".join(segment.text.strip() for segment in segments).strip()


def answer_question_offline(question: str, context: dict | None = None) -> str:
    """Provide a grounded offline answer from live app state & verified experiment facts."""
    q = _normalize_text(question)
    if not q:
        return ""
    ctx = context or {}
    analysis = ctx.get("latest_analysis")
    yolo = ctx.get("latest_yolo")
    facts = ctx.get("project_facts") or {}

    if any(k in q for k in ("reject", "unknown", "ood", "trapezoid", "trapesiya", "guard", "why")):
        if analysis and analysis.get("ood") and not analysis["ood"].get("known", True):
            reasons = "; ".join(analysis["ood"].get("reasons", []))
            r_lbl = analysis["real_only"]["label"]
            return f"The Unknown-Shape Guard rejected this drawing (raw CNN guess: {r_lbl}) because: {reasons}"
        if any(k in q for k in ("trapezoid", "trapesiya")):
            return (
                "A closed-world 4-class CNN forces a trapezoid into 'square', so our 3-signal OOD Guard checks "
                "full-resolution polygon angles & opposite-side ratios, D4-symmetric cVAE reconstruction error, and "
                "CNN feature distance — rejecting 100% of trapezoids and 98.9% of 22 unseen shapes while keeping 100% of real test shapes."
            )
        if analysis:
            r = analysis["real_only"]
            a = analysis["augmented"]
            return (
                f"The current drawing was accepted as known: Real-only CNN predicts {r['label']} ({r['confidence']:.1%}) "
                f"and cVAE-augmented CNN predicts {a['label']} ({a['confidence']:.1%})."
            )
        return (
            "The Hybrid Unknown-Shape Guard combines full-resolution geometry checks, D4-symmetric cVAE reconstruction error, "
            "and CNN cosine feature distance (100% real test retention, 98.9% OOD rejection across 22 unseen shapes, 100% trapezoid rejection)."
        )

    if any(k in q for k in ("grad cam", "gradcam", "heatmap", "attention", "looking")):
        return (
            "Grad-CAM / LayerCAM highlights which pixels on the 8×8 final convolutional feature map most strongly "
            "support each CNN's predicted class (e.g., curved arcs for circles, sharp corners for triangles/squares, crossing center for plus)."
        )

    if any(k in q for k in ("yolo", "how many", "count", "detected", "multi")):
        if yolo:
            parts = ", ".join(f"{v} {k}" for k, v in yolo.get("counts", {}).items() if v)
            return f"YOLO11n detected {yolo.get('total', 0)} shape(s) at conf ≥ {yolo.get('conf', 0.35):.2f}: {parts or 'none'}."
        return (
            "Our +5 bonus YOLO11n multi-shape detector achieved 1.000 mAP@0.5 (0.976 mAP@50-95) on held-out real sheets "
            "and 1.000 mAP@0.5 (0.991 mAP@50-95) on free-form pages."
        )

    if any(k in q for k in ("better", "ablation", "accuracy", "f1", "score", "cvae", "difference", "compare", "experiment")):
        if analysis and any(k in q for k in ("this", "current", "now", "confident", "drawing")):
            r, a = analysis["real_only"], analysis["augmented"]
            return (
                f"On the current shape, Real-only predicts {r['label']} ({r['confidence']:.1%}) "
                f"and With-cVAE predicts {a['label']} ({a['confidence']:.1%})."
            )
        return (
            "In the primary 3-seed study, Real-only CNN reached 99.3% accuracy (0.993 F1) vs 95.8% (0.957 F1) with default blurry cVAE samples. "
            "In our Option 4 ablation, fixing the generator with Sharp+Dice Low-β cVAE (β=0.0004, 100 epochs) boosted augmented CNN to 100.0% accuracy / 1.000 Macro F1 across all 3 seeds."
        )

    if any(k in q for k in ("dataset", "data", "how many photo", "split", "sheet")):
        return (
            facts.get("dataset")
            or "The dataset has 58 HEIC A4 grid photos and 320 visually reviewed crops across 24 physical sheets (224 train / 48 val / 48 test, zero sheet leakage)."
        )

    if analysis:
        r, a = analysis["real_only"], analysis["augmented"]
        ood_note = "accepted as a known shape" if analysis["ood"]["known"] else f"rejected as unknown ({analysis['ood']['reasons'][0]})"
        return (
            f"Current input: Real-only predicts {r['label']} ({r['confidence']:.1%}), With-cVAE predicts {a['label']} ({a['confidence']:.1%}), "
            f"and the OOD Guard {ood_note}."
        )
    return ""


def _parse_gemini_payload(raw_text: str) -> tuple[str, tuple[str, str | None] | None, str, dict | None]:
    """Parse structured JSON returned by Gemini Assistant (supports commands, toggles, morphing & Q&A)."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        cmd, params = parse_command_with_params(cleaned)
        return cleaned, cmd, "", params
    transcript = str(payload.get("transcript", "")).strip()
    action = str(payload.get("action", "")).strip().lower()
    target = payload.get("target_class")
    target = str(target).strip().lower() if target else None
    target_b = payload.get("target_class_b")
    target_b = str(target_b).strip().lower() if target_b else None
    toggle_val = str(payload.get("toggle", "") or "").strip().lower()
    answer = str(payload.get("answer", "") or "").strip()

    if target not in LABELS:
        target = None
    if target_b not in LABELS:
        target_b = None

    if action in {"analyze", "gallery", "detect", "generate", "experiment", "resample"}:
        if action == "gallery" and target is None:
            target = "circle"
        return transcript, (action, target), answer, None
    if action == "morph":
        cls_a = target or "circle"
        cls_b = target_b or ("square" if cls_a != "square" else "triangle")
        return transcript, ("morph", cls_a), answer, {"target_b": cls_b, "alpha": 0.5}
    if action in {"toggle_ood", "toggle_cam"}:
        state = toggle_val if toggle_val in {"on", "off", "toggle"} else "toggle"
        return transcript, (action, state), answer, None
    if action in {"question", "answer", "chat"} or answer:
        return transcript, None, answer, None
    cmd, params = parse_command_with_params(transcript)
    return transcript, cmd, "", params


def parse_gemini_response(raw_text: str) -> tuple[str, tuple[str, str | None] | None, str]:
    """Parse structured JSON returned by Gemini STT (3-tuple compatibility wrapper)."""
    transcript, cmd, answer, _ = _parse_gemini_payload(raw_text)
    return transcript, cmd, answer


def parse_gemini_json(raw_text: str) -> tuple[str, tuple[str, str | None] | None]:
    """Backward-compatible 2-tuple wrapper around parse_gemini_response."""
    transcript, command, _, _ = _parse_gemini_payload(raw_text)
    return transcript, command


def _build_gemini_prompt(context: dict | None = None, history: list[dict] | None = None) -> str:
    ctx_block = ""
    if context:
        ctx_block = (
            "\nLIVE APP CONTEXT & VERIFIED EXPERIMENT FACTS (ground all factual claims strictly in this data):\n"
            f"{json.dumps(context, ensure_ascii=False)}\n"
        )
    hist_block = ""
    if history:
        recent = [
            {"role": m.get("role", "user"), "content": str(m.get("content", ""))[:260]}
            for m in history[-6:]
        ]
        hist_block = f"\nRECENT CONVERSATION HISTORY:\n{json.dumps(recent, ensure_ascii=False)}\n"
    return (
        "You are Shape Lab AI Assistant — a friendly, knowledgeable bilingual (English & Azerbaijani) AI assistant "
        "embedded inside Hasan Abbasov's hand-drawn shape recognition Deep Learning app "
        "(classes: circle, square, triangle, plus).\n"
        "You can BOTH control the app directly AND hold natural multi-turn conversations in English or Azerbaijani.\n"
        "Supported app actions:\n"
        '- "analyze": run CNN + OOD check on the current shape ("analyze drawing", "şəkli yoxla")\n'
        '- "detect": open Multi-shape YOLO detector and run detection ("detect shapes", "bütün fiqurları tap")\n'
        '- "gallery": open Curated gallery for target_class ("show triangles", "üçbucaqları göstər")\n'
        '- "generate": open Live cVAE Studio for target_class ("generate square", "kvadrat yarat")\n'
        '- "resample": generate a new random cVAE style variation ("resample style", "başqa stil yarat")\n'
        '- "morph": open Class Morphing from target_class to target_class_b ("morph circle to triangle", "dairəni üçbucağa çevir")\n'
        '- "experiment": open Experiment & Ablation results ("open experiment", "nəticələri göstər")\n'
        '- "toggle_ood": turn Unknown-Shape Guard on/off (set toggle="on"|"off"|"toggle")\n'
        '- "toggle_cam": turn Grad-CAM heatmaps on/off (set toggle="on"|"off"|"toggle")\n'
        '- "question": answer any question or chat naturally about the current drawing, OOD rejection, Grad-CAM, YOLO, dataset, or Option 4 ablation.\n'
        f"{ctx_block}{hist_block}\n"
        "Return ONLY one valid JSON object with keys:\n"
        '{"transcript": "<exact spoken or typed user text>", '
        '"action": "analyze"|"gallery"|"detect"|"generate"|"resample"|"morph"|"experiment"|"toggle_ood"|"toggle_cam"|"question", '
        '"target_class": "circle"|"square"|"triangle"|"plus"|null, '
        '"target_class_b": "circle"|"square"|"triangle"|"plus"|null, '
        '"toggle": "on"|"off"|"toggle"|null, '
        '"answer": "<friendly, concise 1-3 sentence reply in the SAME language the user used (EN or AZ), confirming the action or answering the question from context>"}\n'
        "Rules: ALWAYS write a helpful natural reply in 'answer' (even when executing a command!). "
        "If the user asks a question (why/what/how/which/explain/niyə/nə/necə/hansı/izah et), set action='question'. "
        "When replying in Azerbaijani, use clean standard Azerbaijani Latin UTF-8 letters (ə, ö, ü, ğ, ç, ş, ı) with no stray characters from other scripts. "
        "Do not invent metrics outside the provided context. Return ONLY valid JSON."
    )


def transcribe_gemini(
    recording: bytes,
    api_key: str,
    *,
    model_name: str | None = None,
    context: dict | None = None,
    history: list[dict] | None = None,
) -> VoiceResult:
    """Transcribe English or Azerbaijani audio and respond as a full conversational AI Assistant."""
    samples = _decode_audio(recording)
    clean_wav = _encode_wav_16k(samples)
    if not api_key or not api_key.strip():
        raise ValueError("Provide a free GEMINI_API_KEY from aistudio.google.com, or switch to offline Whisper.")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key.strip())
    env_model = os.environ.get("SHAPE_GEMINI_MODEL", "").strip()
    candidates = [model_name] if model_name else ([env_model] if env_model else list(DEFAULT_GEMINI_MODELS))
    prompt = _build_gemini_prompt(context, history)
    last_error: Exception | None = None
    for chosen in candidates:
        try:
            response = client.models.generate_content(
                model=chosen,
                contents=[
                    prompt,
                    types.Part.from_bytes(data=clean_wav, mime_type="audio/wav"),
                ],
                config=types.GenerateContentConfig(
                    temperature=0.15,
                    response_mime_type="application/json",
                ),
            )
            transcript, command, answer, params = _parse_gemini_payload(response.text or "")
            return VoiceResult(
                transcript=transcript,
                command=command,
                engine=f"Gemini ({chosen})",
                answer=answer,
                params=params,
            )
        except Exception as err:
            last_error = err
    raise last_error or RuntimeError("Gemini transcription failed.")


def ask_text_assistant(
    question: str,
    *,
    engine: str = "auto",
    api_key: str | None = None,
    context: dict | None = None,
    history: list[dict] | None = None,
    model_name: str | None = None,
) -> VoiceResult:
    """Answer a typed message or run an assistant command via Gemini Free Tier or offline fallback."""
    text = question.strip()
    if not text:
        return VoiceResult(transcript="", command=None, engine="Assistant", answer="")
    key = (os.environ.get("GEMINI_API_KEY", "") if api_key is None else api_key).strip()
    if engine in ("gemini", "auto") and key:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=key)
            env_model = os.environ.get("SHAPE_GEMINI_MODEL", "").strip()
            candidates = [model_name] if model_name else ([env_model] if env_model else list(DEFAULT_GEMINI_MODELS))
            prompt = _build_gemini_prompt(context, history) + f"\nUSER MESSAGE: {text}"
            last_error: Exception | None = None
            for chosen in candidates:
                try:
                    response = client.models.generate_content(
                        model=chosen,
                        contents=[prompt],
                        config=types.GenerateContentConfig(
                            temperature=0.15,
                            response_mime_type="application/json",
                        ),
                    )
                    transcript, command, answer, params = _parse_gemini_payload(response.text or "")
                    return VoiceResult(
                        transcript=transcript or text,
                        command=command,
                        engine=f"Gemini ({chosen})",
                        answer=answer,
                        params=params,
                    )
                except Exception as err:
                    last_error = err
            raise last_error or RuntimeError("Gemini request failed.")
        except Exception as err:
            cmd, params = parse_command_with_params(text)
            ans = describe_command(cmd, params) if cmd else answer_question_offline(text, context)
            return VoiceResult(
                transcript=text,
                command=cmd,
                engine="Offline assistant (fallback)",
                note=f"Gemini API failed ({type(err).__name__}: {str(err)[:80]}); used offline assistant.",
                answer=ans,
                params=params,
            )
    cmd, params = parse_command_with_params(text)
    ans = describe_command(cmd, params) if cmd else answer_question_offline(text, context)
    note = ""
    if engine == "gemini" and not key:
        note = "No GEMINI_API_KEY set — used offline assistant. Paste a free key in Settings for full Gemini AI (EN & AZ)."
    return VoiceResult(transcript=text, command=cmd, engine="Offline assistant", note=note, answer=ans, params=params)


def transcribe_with_fallback(
    recording: bytes,
    *,
    engine: str = "auto",
    api_key: str | None = None,
    whisper_loader=load_voice_model,
    context: dict | None = None,
    history: list[dict] | None = None,
) -> VoiceResult:
    """Run Gemini Free AI Assistant (+ STT) when available, falling back cleanly to offline Whisper + local assistant."""
    key = (os.environ.get("GEMINI_API_KEY", "") if api_key is None else api_key).strip()
    if engine in ("gemini", "auto") and key:
        try:
            return transcribe_gemini(recording, key, context=context, history=history)
        except Exception as err:
            text = transcribe(recording, whisper_loader())
            cmd, params = parse_command_with_params(text)
            ans = describe_command(cmd, params) if cmd else (answer_question_offline(text, context) or describe_command(None))
            return VoiceResult(
                transcript=text,
                command=cmd,
                engine="Whisper Tiny (offline fallback)",
                note=f"Gemini API failed ({type(err).__name__}: {str(err)[:90]}); fell back to offline Whisper.",
                answer=ans,
                params=params,
            )
    note = ""
    if engine == "gemini" and not key:
        note = "No GEMINI_API_KEY set — used offline Whisper Tiny (EN). Paste a free key in Settings for full Gemini AI (EN & AZ)."
    text = transcribe(recording, whisper_loader())
    cmd, params = parse_command_with_params(text)
    ans = describe_command(cmd, params) if cmd else (answer_question_offline(text, context) or describe_command(None))
    return VoiceResult(
        transcript=text,
        command=cmd,
        engine="Whisper Tiny (offline)",
        note=note,
        answer=ans,
        params=params,
    )


if __name__ == "__main__":
    load_voice_model()
    print("Whisper Tiny is ready.")
