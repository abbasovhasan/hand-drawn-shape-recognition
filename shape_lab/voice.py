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

from shape_lab import LABELS

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"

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
    best_label, best_ratio = None, 0.74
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

    best_cmd, best_score = None, 0.72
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


def _decode_audio(recording: bytes) -> np.ndarray:
    if len(recording) > 2_000_000:
        raise ValueError("Record one command of eight seconds or less.")
    try:
        with wave.open(io.BytesIO(recording)) as audio:
            rate = audio.getframerate()
            channels = audio.getnchannels()
            duration = audio.getnframes() / rate
            if not 0.3 <= duration <= 8:
                raise ValueError("Record one command between 0.3 and 8 seconds.")
            if audio.getsampwidth() != 2 or channels not in (1, 2):
                raise ValueError("Record a fresh clip using the microphone button.")
            pcm = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
            samples = pcm.reshape(-1, channels).mean(axis=1, dtype=np.float32)
            if not samples.size or np.sqrt(np.mean(samples.astype(np.float64) ** 2)) < 70:
                raise ValueError("No clear speech. Try again closer to the microphone.")
    except (wave.Error, EOFError, ZeroDivisionError) as error:
        raise ValueError("This recording could not be read. Record it again.") from error
    if rate != 16000:
        positions = np.arange(round(len(samples) * 16000 / rate)) * (rate / 16000)
        samples = np.interp(positions, np.arange(len(samples)), samples).astype(np.float32)
    return samples / 32768.0


def validate_audio(recording: bytes) -> None:
    _decode_audio(recording)


def transcribe(recording: bytes, model) -> str:
    samples = _decode_audio(recording)
    segments, _ = model.transcribe(
        samples, language="en", beam_size=2, condition_on_previous_text=False,
        without_timestamps=True, temperature=0.0,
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
    validate_audio(recording)
    if not api_key or not api_key.strip():
        raise ValueError("Provide a free GEMINI_API_KEY from aistudio.google.com, or switch to offline Whisper.")
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key.strip())
    chosen = model_name or os.environ.get("SHAPE_GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
    prompt = (
        "You are the voice command router for Shape Lab, a hand-drawn shape recognition app "
        "(classes: circle, square, triangle, plus). The user may speak English or Azerbaijani "
        "(e.g., 'analyze drawing', 'compare models', 'show triangles', 'detect multiple shapes', "
        "'generate a square', 'şəkli yoxla', 'üçbucaqları göstər', 'bütün fiqurları tap', 'kvadrat yarat').\n"
        "Transcribe the spoken audio faithfully and map it to one JSON object with keys:\n"
        '{"transcript": "<exact spoken text>", '
        '"action": "analyze" | "gallery" | "detect" | "generate" | "experiment" | "unknown", '
        '"target_class": "circle" | "square" | "triangle" | "plus" | null}\n'
        "Return ONLY valid JSON."
    )
    response = client.models.generate_content(
        model=chosen,
        contents=[
            prompt,
            types.Part.from_bytes(data=recording, mime_type="audio/wav"),
        ],
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
        ),
    )
    transcript, command = parse_gemini_json(response.text or "")
    return VoiceResult(transcript=transcript, command=command, engine=f"Gemini ({chosen})")


def transcribe_with_fallback(
    recording: bytes,
    *,
    engine: str = "auto",
    api_key: str | None = None,
    whisper_loader=load_voice_model,
) -> VoiceResult:
    """Run Gemini Free STT when selected/available, falling back cleanly to offline Whisper."""
    key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if engine in ("gemini", "auto") and key:
        try:
            return transcribe_gemini(recording, key)
        except Exception as err:
            if engine == "gemini":
                text = transcribe(recording, whisper_loader())
                return VoiceResult(
                    transcript=text,
                    command=parse_command(text),
                    engine="Whisper Tiny (offline fallback)",
                    note=f"Gemini unavailable ({type(err).__name__}); used offline Whisper.",
                )
    text = transcribe(recording, whisper_loader())
    return VoiceResult(transcript=text, command=parse_command(text), engine="Whisper Tiny (offline)")


if __name__ == "__main__":
    load_voice_model()
    print("Whisper Tiny is ready.")
