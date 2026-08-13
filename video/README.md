# Video pipeline

Builds the narrated explainer (`digital_twin.mp4`) from the real project code.

```bash
cd ..                       # repo root
PYTHONPATH=. .venv/bin/python video/build_audio.py     # TTS narration -> audio/, durations.json
PYTHONPATH=. .venv/bin/python video/export_data.py     # real curves   -> assets/data.json
.venv/bin/manim --resolution 1920,1080 --fps 30 --media_dir video/media video/scene.py DigitalTwinStory
PYTHONPATH=. .venv/bin/python video/build_video.py     # concat audio + mux -> video/digital_twin.mp4
```

Pieces:

| File | Role |
|------|------|
| `narration.py` | the story beats (text spoken in the video) |
| `build_audio.py` | synth per-beat WAV via local Kokoro (`am_michael`), Apple `say` fallback; writes `durations.json` |
| `export_data.py` | pulls the real calibration curves + controller trajectories from `dtwin/` into `assets/data.json` |
| `scene.py` | manim scenes, each beat timed to its narration clip; shows the real code + real curves |
| `build_video.py` | concatenates the narration and muxes it onto the render |

`media/` (manim intermediates) and `audio/` (regenerable narration) are gitignored;
`durations.json` and `assets/data.json` are committed so `scene.py` renders without
re-running TTS.
