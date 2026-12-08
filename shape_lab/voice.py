"""English push-to-talk commands for the shape demo."""

from __future__ import annotations

import io
import os
import re
import wave

import numpy as np

from shape_lab import LABELS

COMMANDS = {
    "analyze": ("analyze", None),
    "analyze drawing": ("analyze", None),
    "analyze the drawing": ("analyze", None),
    "analyze this drawing": ("analyze", None),
    "analyze shape": ("analyze", None),
    "compare model": ("analyze", None),
    "compare models": ("analyze", None),
    "compare the models": ("analyze", None),
}
for label, plural in zip(LABELS, ("circles", "squares", "triangles", "plus signs")):
    for wording in (label, plural):
        COMMANDS[f"show {wording}"] = ("gallery", label)
        COMMANDS[f"show me {wording}"] = ("gallery", label)

# Short command variants observed in speech playback checks.
for wording in (
    "show dry angles", "so triangle", "so triangles", "so try and pull",
    "show triangle gallery",
):
    COMMANDS[wording] = ("gallery", "triangle")


def parse_command(text: str) -> tuple[str, str | None] | None:
    normalized = re.sub(r"[^a-z]+", " ", text.lower()).strip().replace("analyse", "analyze")
    normalized = re.sub(r"\bthe\b", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return COMMANDS.get(normalized)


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


if __name__ == "__main__":
    load_voice_model()
    print("Whisper Tiny is ready.")
