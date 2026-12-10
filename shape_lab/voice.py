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

# Domain-biased initial prompt dramatically improves Whisper Tiny accuracy on short commands.
WHISPER_INITIAL_PROMPT = (
    "Shape Lab voice commands: analyze drawing, compare models, check shape, "
    "show circles, show squares, show triangles, show plus signs, "
    "detect multiple shapes, open detector, generate circle, generate square, "
    "generate triangle, generate plus, open experiment, show ablation results."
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


def describe_command(command: tuple[str, str | None] | None) -> str:
    """Human-readable summary of the app action executed for a voice command."""
    if command is None:
        return "No matching command — try “analyze drawing”, “show triangles”, “detect multiple shapes”, or “generate square”."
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


def parse_gemini_json(raw_text: str) -> tuple[str, tuple[str, str | None] | None]:
    """Parse structured JSON returned by Gemini STT, with safe fallback to parse_command."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL).strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        return cleaned, parse_command(cleaned)
    transcript = str(payload.get("transcript", "")).strip()
    action = str(payload.get("action", "")).strip().lower()
    target = payload.get("target_class")
    target = str(target).strip().lower() if target else None
    if target not in LABELS:
        target = None
    if action in {"analyze", "gallery", "detect", "generate", "experiment"}:
        if action == "gallery" and target is None:
            target = "circle"
        return transcript, (action, target)
    return transcript, parse_command(transcript)


def transcribe_gemini(
    recording: bytes,
    api_key: str,
    *,
    model_name: str | None = None,
) -> VoiceResult:
    """Transcribe and route English or Azerbaijani audio using Google AI Studio's free tier."""
    samples = _decode_audio(recording)
    clean_wav = _encode_wav_16k(samples)
    if not api_key or not api_key.strip():
        raise ValueError("Provide a free GEMINI_API_KEY from aistudio.google.com, or switch to offline Whisper.")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key.strip())
    env_model = os.environ.get("SHAPE_GEMINI_MODEL", "").strip()
    candidates = [model_name] if model_name else ([env_model] if env_model else list(DEFAULT_GEMINI_MODELS))
    prompt = (
        "You are the voice command router for Shape Lab, a hand-drawn shape recognition app "
        "(classes: circle, square, triangle, plus). The user may speak English or Azerbaijani "
        "(e.g., 'analyze drawing', 'compare models', 'show triangles', 'detect multiple shapes', "
        "'generate a square', 'open experiment', 'şəkli yoxla', 'üçbucaqları göstər', "
        "'bütün fiqurları tap', 'kvadrat yarat').\n"
        "Transcribe the spoken audio faithfully and map it to one JSON object with keys:\n"
        '{"transcript": "<exact spoken text>", '
        '"action": "analyze" | "gallery" | "detect" | "generate" | "experiment" | "unknown", '
        '"target_class": "circle" | "square" | "triangle" | "plus" | null}\n'
        "Return ONLY valid JSON."
    )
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
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            transcript, command = parse_gemini_json(response.text or "")
            return VoiceResult(transcript=transcript, command=command, engine=f"Gemini ({chosen})")
        except Exception as err:
            last_error = err
    raise last_error or RuntimeError("Gemini transcription failed.")


def transcribe_with_fallback(
    recording: bytes,
    *,
    engine: str = "auto",
    api_key: str | None = None,
    whisper_loader=load_voice_model,
) -> VoiceResult:
    """Run Gemini Free STT when selected/available, falling back cleanly to offline Whisper."""
    key = (os.environ.get("GEMINI_API_KEY", "") if api_key is None else api_key).strip()
    if engine in ("gemini", "auto") and key:
        try:
            return transcribe_gemini(recording, key)
        except Exception as err:
            text = transcribe(recording, whisper_loader())
            return VoiceResult(
                transcript=text,
                command=parse_command(text),
                engine="Whisper Tiny (offline fallback)",
                note=f"Gemini API failed ({type(err).__name__}: {str(err)[:90]}); fell back to offline Whisper.",
            )
    note = ""
    if engine == "gemini" and not key:
        note = "No GEMINI_API_KEY set — used offline Whisper Tiny (EN). Paste a free key in the sidebar for Gemini STT (EN & AZ)."
    text = transcribe(recording, whisper_loader())
    return VoiceResult(transcript=text, command=parse_command(text), engine="Whisper Tiny (offline)", note=note)


if __name__ == "__main__":
    load_voice_model()
    print("Whisper Tiny is ready.")
