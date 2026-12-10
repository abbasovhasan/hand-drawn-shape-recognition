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

# Domain-biased initial prompt dramatically improves Whisper Tiny accuracy on short commands & questions.
WHISPER_INITIAL_PROMPT = (
    "Shape Lab voice commands and questions: analyze drawing, compare models, check shape, "
    "show circles, show squares, show triangles, show plus signs, "
    "detect multiple shapes, open detector, generate circle, generate square, "
    "generate triangle, generate plus, open experiment, show ablation results, "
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


QUESTION_STARTERS = (
    "why", "what", "how", "which", "who", "when", "where", "is ", "are ", "does ", "do ", "can ",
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
    if any(k in norm for k in ("explain", "why ", "rejected", "difference", "better", "grad cam", "gradcam", "niyə", "niye", "izah", "fərq", "ferq")):
        return True
    return False


def describe_command(command: tuple[str, str | None] | None) -> str:
    """Human-readable summary of the app action executed for a voice command."""
    if command is None:
        return "No matching command — try “analyze drawing”, “show triangles”, “detect multiple shapes”, or ask a question like “why was this shape rejected?”."
    action, target = command
    cls_name = LABEL_NAMES.get(target, "") if target else ""
    if action == "analyze":
        return "Analyzed current shape on Try a shape"
    if action == "gallery":
        return f"Opened Generated gallery → {cls_name or 'Circle'}"
    if action == "generate":
        return f"Opened Live cVAE Studio{f' → {cls_name}' if cls_name else ''}"
    if action == "detect":
        return "Opened Multi-shape YOLO detector"
    if action == "experiment":
        return "Opened Experiment & Ablation results"
    return f"Executed action: {action}"


def _normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-z\u00c0-\u024f\u018f\u0259]+", " ", text.lower()).strip()
    cleaned = cleaned.replace("analyse", "analyze")
    cleaned = re.sub(r"\bthe\b", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _detect_class(normalized: str) -> str | None:
    tokens = normalized.split()
    for label, words in CLASS_SYNONYMS.items():
        for w in words:
            if w in normalized:
                return label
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


def parse_command(text: str) -> tuple[str, str | None] | None:
    """Map an English (or Azerbaijani) transcript to an app action."""
    normalized = _normalize_text(text)
    if not normalized:
        return None
    if normalized in COMMANDS:
        return COMMANDS[normalized]
    # Conversational questions should be answered rather than mis-routed into tab switches.
    if is_question(text):
        return None

    target_class = _detect_class(normalized)
    if any(k in normalized for k in ("detect", "multi", "yolo", "all shape", "count", "tap", "hamisi", "hamısı")):
        return ("detect", None)
    if any(k in normalized for k in ("generate", "create", "sample", "morph", "studio", "yarat")):
        return ("generate", target_class)
    if any(k in normalized for k in ("experiment", "ablation", "metric", "result", "nəticə", "netice")):
        return ("experiment", None)
    if target_class is not None and any(k in normalized for k in ("show", "open", "gallery", "göstər", "goster", "see", "view")):
        return ("gallery", target_class)
    if any(k in normalized for k in ("analyze", "compare", "check", "predict", "classify", "yoxla", "müqayisə", "muqayise")):
        return ("analyze", None)

    best_cmd, best_score = None, 0.70
    for phrase, cmd in COMMANDS.items():
        score = SequenceMatcher(None, normalized, phrase).ratio()
        if score > best_score:
            best_score = score
            best_cmd = cmd
    if best_cmd is not None:
        return best_cmd
    if target_class is not None:
        return ("gallery", target_class)
    return None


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


def _decode_audio(recording: bytes) -> np.ndarray:
    if len(recording) > 4_000_000:
        raise ValueError("Record one command of 15 seconds or less.")
    try:
        with wave.open(io.BytesIO(recording)) as audio:
            rate = audio.getframerate()
            channels = audio.getnchannels()
            duration = audio.getnframes() / rate
            if not 0.25 <= duration <= 15.0:
                raise ValueError("Record one command between 0.3 and 15 seconds.")
            if audio.getsampwidth() != 2 or channels not in (1, 2):
                raise ValueError("Record a fresh clip using the Start / Stop recording buttons.")
            pcm = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
            samples = pcm.reshape(-1, channels).mean(axis=1, dtype=np.float32)
            rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if samples.size else 0.0
            peak = float(np.abs(samples).max()) if samples.size else 0.0
            if not samples.size or (rms < 15.0 and peak < 80.0):
                raise ValueError("No clear speech detected. Check your microphone and speak slightly louder.")
    except (wave.Error, EOFError, ZeroDivisionError) as error:
        raise ValueError("This recording could not be read. Click Start Recording and try again.") from error
    if rate != 16000:
        positions = np.arange(round(len(samples) * 16000 / rate)) * (rate / 16000)
        samples = np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)
    return _trim_and_normalize(samples / 32768.0, rate=16000)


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


def parse_gemini_response(raw_text: str) -> tuple[str, tuple[str, str | None] | None, str]:
    """Parse structured JSON returned by Gemini STT (supports both UI commands and conversational Q&A)."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        return cleaned, parse_command(cleaned), ""
    transcript = str(payload.get("transcript", "")).strip()
    action = str(payload.get("action", "")).strip().lower()
    target = payload.get("target_class")
    target = str(target).strip().lower() if target else None
    answer = str(payload.get("answer", "") or "").strip()
    if target not in LABELS:
        target = None
    if action in {"analyze", "gallery", "detect", "generate", "experiment"}:
        if action == "gallery" and target is None:
            target = "circle"
        return transcript, (action, target), answer
    if action in {"question", "answer", "chat"} or answer:
        return transcript, None, answer
    return transcript, parse_command(transcript), ""


def parse_gemini_json(raw_text: str) -> tuple[str, tuple[str, str | None] | None]:
    """Backward-compatible 2-tuple wrapper around parse_gemini_response."""
    transcript, command, _ = parse_gemini_response(raw_text)
    return transcript, command


def _build_gemini_prompt(context: dict | None = None) -> str:
    ctx_block = ""
    if context:
        ctx_block = (
            "\nLIVE APP CONTEXT & VERIFIED EXPERIMENT FACTS (use ONLY these facts when answering questions):\n"
            f"{json.dumps(context, ensure_ascii=False)}\n"
        )
    return (
        "You are the bilingual (English & Azerbaijani) Voice Command Router AND AI Assistant for Shape Lab, "
        "a hand-drawn shape recognition Deep Learning app (classes: circle, square, triangle, plus; author: Hasan Abbasov).\n"
        "The user may EITHER:\n"
        "1) Give a UI command in English or Azerbaijani (e.g., 'analyze drawing', 'compare models', 'show triangles', "
        "'detect multiple shapes', 'generate a square', 'open experiment', 'şəkli yoxla', 'üçbucaqları göstər', "
        "'bütün fiqurları tap', 'kvadrat yarat'), OR\n"
        "2) Ask a conversational question in English or Azerbaijani about the current drawing, why the OOD Guard "
        "rejected a shape (e.g., trapezoid / trapesiya), model confidence, Grad-CAM, YOLO detections, dataset, or Option 4 cVAE ablation results.\n"
        f"{ctx_block}\n"
        "Return ONLY one valid JSON object with keys:\n"
        '{"transcript": "<exact spoken or typed text>", '
        '"action": "analyze" | "gallery" | "detect" | "generate" | "experiment" | "question" | "unknown", '
        '"target_class": "circle" | "square" | "triangle" | "plus" | null, '
        '"answer": "<if action is question, write a clear, accurate 1-3 sentence answer in the SAME language the user used (EN or AZ), grounded in the context above; otherwise empty string>"}\n'
        "Rules: If the user asks a question (why/what/how/which/explain/niyə/nə/necə/hansı/izah et), set action='question' and write a helpful answer. "
        "When replying in Azerbaijani, use clean standard Azerbaijani Latin UTF-8 letters (ə, ö, ü, ğ, ç, ş, ı) with no stray characters from other scripts. "
        "Do not invent metrics that are not in the context. Return ONLY valid JSON."
    )


def transcribe_gemini(
    recording: bytes,
    api_key: str,
    *,
    model_name: str | None = None,
    context: dict | None = None,
) -> VoiceResult:
    """Transcribe English or Azerbaijani audio and either route a UI command or answer a question."""
    samples = _decode_audio(recording)
    clean_wav = _encode_wav_16k(samples)
    if not api_key or not api_key.strip():
        raise ValueError("Provide a free GEMINI_API_KEY from aistudio.google.com, or switch to offline Whisper.")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key.strip())
    env_model = os.environ.get("SHAPE_GEMINI_MODEL", "").strip()
    candidates = [model_name] if model_name else ([env_model] if env_model else list(DEFAULT_GEMINI_MODELS))
    prompt = _build_gemini_prompt(context)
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
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            transcript, command, answer = parse_gemini_response(response.text or "")
            return VoiceResult(transcript=transcript, command=command, engine=f"Gemini ({chosen})", answer=answer)
        except Exception as err:
            last_error = err
    raise last_error or RuntimeError("Gemini transcription failed.")


def ask_text_assistant(
    question: str,
    *,
    engine: str = "auto",
    api_key: str | None = None,
    context: dict | None = None,
    model_name: str | None = None,
) -> VoiceResult:
    """Answer a typed question or route a typed command via Gemini Free Tier or offline fallback."""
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
            prompt = _build_gemini_prompt(context) + f"\nUSER INPUT: {text}"
            last_error: Exception | None = None
            for chosen in candidates:
                try:
                    response = client.models.generate_content(
                        model=chosen,
                        contents=[prompt],
                        config=types.GenerateContentConfig(
                            temperature=0.1,
                            response_mime_type="application/json",
                        ),
                    )
                    transcript, command, answer = parse_gemini_response(response.text or "")
                    return VoiceResult(
                        transcript=transcript or text,
                        command=command,
                        engine=f"Gemini ({chosen})",
                        answer=answer,
                    )
                except Exception as err:
                    last_error = err
            raise last_error or RuntimeError("Gemini request failed.")
        except Exception as err:
            cmd = parse_command(text)
            ans = "" if cmd else answer_question_offline(text, context)
            return VoiceResult(
                transcript=text,
                command=cmd,
                engine="Offline assistant (fallback)",
                note=f"Gemini API failed ({type(err).__name__}: {str(err)[:80]}); used offline context Q&A.",
                answer=ans,
            )
    cmd = parse_command(text)
    ans = "" if cmd else answer_question_offline(text, context)
    note = ""
    if engine == "gemini" and not key:
        note = "No GEMINI_API_KEY set — used offline context Q&A. Paste a free key in the sidebar for full Gemini Q&A (EN & AZ)."
    return VoiceResult(transcript=text, command=cmd, engine="Offline assistant", note=note, answer=ans)


def transcribe_with_fallback(
    recording: bytes,
    *,
    engine: str = "auto",
    api_key: str | None = None,
    whisper_loader=load_voice_model,
    context: dict | None = None,
) -> VoiceResult:
    """Run Gemini Free STT (+ conversational Q&A) when selected/available, falling back cleanly to offline Whisper."""
    key = (os.environ.get("GEMINI_API_KEY", "") if api_key is None else api_key).strip()
    if engine in ("gemini", "auto") and key:
        try:
            return transcribe_gemini(recording, key, context=context)
        except Exception as err:
            text = transcribe(recording, whisper_loader())
            cmd = parse_command(text)
            ans = "" if cmd else (answer_question_offline(text, context) if is_question(text) else "")
            return VoiceResult(
                transcript=text,
                command=cmd,
                engine="Whisper Tiny (offline fallback)",
                note=f"Gemini API failed ({type(err).__name__}: {str(err)[:90]}); fell back to offline Whisper.",
                answer=ans,
            )
    note = ""
    if engine == "gemini" and not key:
        note = "No GEMINI_API_KEY set — used offline Whisper Tiny (EN). Paste a free key in the sidebar for Gemini STT & Q&A (EN & AZ)."
    text = transcribe(recording, whisper_loader())
    cmd = parse_command(text)
    ans = "" if cmd else (answer_question_offline(text, context) if is_question(text) else "")
    return VoiceResult(transcript=text, command=cmd, engine="Whisper Tiny (offline)", note=note, answer=ans)


if __name__ == "__main__":
    load_voice_model()
    print("Whisper Tiny is ready.")
