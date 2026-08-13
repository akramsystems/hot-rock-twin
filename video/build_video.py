"""Stitch the rendered manim video together with the narration track.

The manim scene is timed beat-by-beat to the same durations, so concatenating the
per-beat narration clips in order lines up with the visuals. Produces
video/digital_twin.mp4.
"""

from __future__ import annotations

import json
import os
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIO_DIR = os.path.join(HERE, "audio")
OUT = os.path.join(HERE, "digital_twin.mp4")


def find_video() -> str:
    base = os.path.join(HERE, "media", "videos", "scene")
    # prefer the highest-resolution render available
    candidates = []
    for root, _dirs, files in os.walk(base):
        for fn in files:
            if fn == "DigitalTwinStory.mp4":
                candidates.append(os.path.join(root, fn))
    if not candidates:
        raise SystemExit("No rendered DigitalTwinStory.mp4 found. Render the scene first.")
    # sort by resolution encoded in the folder name (e.g. 1080p30 > 720p30 > 480p15)
    def res_key(p):
        folder = os.path.basename(os.path.dirname(p))
        try:
            return int(folder.split("p")[0])
        except ValueError:
            return 0
    return sorted(candidates, key=res_key)[-1]


def build_narration() -> str:
    with open(os.path.join(HERE, "durations.json")) as f:
        segs = json.load(f)["segments"]
    listfile = os.path.join(AUDIO_DIR, "concat.txt")
    with open(listfile, "w") as f:
        for s in segs:
            f.write(f"file '{os.path.join(AUDIO_DIR, f'seg_{s['index']:02d}.wav')}'\n")
    narration = os.path.join(AUDIO_DIR, "narration.wav")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
         "-i", listfile, "-c", "copy", narration],
        check=True,
    )
    return narration


def main():
    video = find_video()
    narration = build_narration()
    print(f"[stitch] video     : {video}")
    print(f"[stitch] narration : {narration}")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-i", video, "-i", narration,
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         "-map", "0:v:0", "-map", "1:a:0", "-shortest", OUT],
        check=True,
    )
    # report final duration
    dur = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", OUT], capture_output=True, text=True
    ).stdout.strip()
    print(f"[stitch] wrote {OUT}  ({float(dur):.1f}s)")


if __name__ == "__main__":
    main()
