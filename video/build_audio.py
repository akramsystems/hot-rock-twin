"""Synthesize narration audio, one WAV per beat, and record durations.

Primary path: the local Kokoro TTS service (OpenAI-compatible, male voice
am_michael). Fallback: Apple `say`. Each clip is normalized to 44.1 kHz mono with
a short trailing pad so beats breathe, and durations.json is written for the manim
scene to time itself against.
"""

from __future__ import annotations

import json
import os
import subprocess
import urllib.request
import wave

from narration import SEGMENTS

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = os.path.join(HERE, "audio")
KOKORO_URL = "http://127.0.0.1:8880/v1/audio/speech"
VOICE = "am_michael"          # American male
PAD_S = 0.45                  # trailing silence per clip


def kokoro_tts(text: str, out_wav: str) -> bool:
    payload = json.dumps(
        {"model": "kokoro", "input": text, "voice": VOICE, "response_format": "wav"}
    ).encode()
    req = urllib.request.Request(
        KOKORO_URL, data=payload, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        if len(data) < 1000:
            return False
        with open(out_wav, "wb") as f:
            f.write(data)
        return True
    except Exception as exc:
        print(f"[audio] kokoro failed ({exc}); will try Apple say")
        return False


def apple_say(text: str, out_wav: str) -> bool:
    aiff = out_wav.replace(".wav", ".aiff")
    try:
        subprocess.run(["say", "-v", "Alex", "-o", aiff, text], check=True)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", aiff, out_wav], check=True
        )
        os.remove(aiff)
        return True
    except Exception as exc:
        print(f"[audio] apple say failed ({exc})")
        return False


def normalize(raw_wav: str, final_wav: str):
    """Resample to 44.1k mono and add a short trailing pad."""
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", raw_wav,
            "-af", f"apad=pad_dur={PAD_S},aformat=sample_rates=44100:channel_layouts=mono",
            "-ar", "44100", "-ac", "1", final_wav,
        ],
        check=True,
    )


def wav_duration(path: str) -> float:
    with wave.open(path, "rb") as w:
        return w.getnframes() / float(w.getframerate())


def main():
    os.makedirs(AUDIO_DIR, exist_ok=True)
    manifest = {"voice": VOICE, "segments": []}

    for i, seg in enumerate(SEGMENTS):
        raw = os.path.join(AUDIO_DIR, f"raw_{i:02d}.wav")
        final = os.path.join(AUDIO_DIR, f"seg_{i:02d}.wav")

        ok = kokoro_tts(seg["text"], raw) or apple_say(seg["text"], raw)
        if not ok:
            raise SystemExit(f"TTS failed for segment {i} ({seg['id']})")

        normalize(raw, final)
        os.remove(raw)
        dur = wav_duration(final)
        manifest["segments"].append({"id": seg["id"], "index": i, "dur": round(dur, 3)})
        print(f"[audio] {i:02d} {seg['id']:<9} {dur:6.2f}s")

    total = sum(s["dur"] for s in manifest["segments"])
    manifest["total"] = round(total, 3)
    with open(os.path.join(HERE, "durations.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[audio] total narration: {total:.1f}s  (voice={VOICE})")


if __name__ == "__main__":
    main()
