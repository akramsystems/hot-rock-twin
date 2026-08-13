# Agentic Digital Twin — Concrete Curing Thermal Control

A tiny, runnable **agentic digital twin** for a real construction problem: keeping a
fresh concrete pour in its safe temperature band while it cures.

Fresh concrete is not passive. As cement hydrates it releases a lot of heat (the
*exotherm*), and the reaction accelerates as it warms — a positive feedback that in a
big pour can drive the core past ~65 °C and cause **thermal cracking** or delayed
ettringite formation. In cold weather the opposite risk bites: if it drops near
freezing, strength gain stalls or the pour is ruined. So a curing pour is a genuine
closed-loop control problem — and a natural place to put an agent.

This repo builds one end-to-end:

- a **physics-based twin** of the pour (heat balance + Arrhenius hydration),
- **real sensor logs** (hourly site weather from the Open-Meteo archive),
- an **adaptive calibration** step where the twin fits itself to a logged pour,
- a **Gymnasium environment** wiring the twin to a heater/chiller, and
- a **Stable-Baselines3 PPO agent** that learns to run the cure.

## Watch the 2-minute explainer

A narrated walkthrough — what a digital twin is, then this project as the example:
the real code, the adaptive calibration (39 °C → 0.28 °C error), and the real result
curves. Rendered with [manim](https://www.manim.community/); narration by a local
[Kokoro](https://github.com/hexgrad/kokoro) TTS voice.

<video src="https://github.com/akramsystems/hot-rock-twin/releases/download/v0.1.0/digital_twin.mp4" poster="https://github.com/akramsystems/hot-rock-twin/raw/main/video/thumbnail.png" controls muted width="100%"></video>

> ▶ If the player doesn't load,
> [**click here to watch/download the video**](https://github.com/akramsystems/hot-rock-twin/releases/download/v0.1.0/digital_twin.mp4).

[![Watch the digital twin explainer](video/thumbnail.png)](https://github.com/akramsystems/hot-rock-twin/releases/download/v0.1.0/digital_twin.mp4)

The whole video pipeline lives in [`video/`](video/) — narration script → TTS →
data export from the real code → manim scenes timed to the narration → ffmpeg mux.

## Where this sits in the taxonomy

It's a concrete instance of the three "dials" from *Agentic Digital Twins: A Taxonomy
of Capabilities* (Burr, Enzer, Shepherd & Wagg):

| Dial | This project |
|------|--------------|
| **Locus of agency** | **Internal** — the PPO policy perceives the twin's state and chooses the control action itself (vs. the hand-written bang-bang baseline = external/fixed-rule). |
| **Tightness of coupling** | **Tight** — closed loop: every hour the agent reads the twin and drives an actuator that changes the pour's temperature. |
| **Model evolution** | **Adaptive** — `calibrate.py` slides the twin's parameters to match real sensor logs. The *reconstructive* rung (changing model **structure**, e.g. discovering new terms via SINDy) is the frontier extension — see below. |

## Quickstart

```bash
# 1. environment (uses uv; or plain python -m venv + pip install -r requirements.txt)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. pull real weather + build the reference sensor log
PYTHONPATH=. .venv/bin/python -m scripts.generate_data      # add --offline to skip network

# 3. train the agent (~1-3 min on CPU)
PYTHONPATH=. .venv/bin/python -m scripts.train_agent --timesteps 200000

# 4. calibrate the twin, then compare agent vs baselines -> data/demo.png
PYTHONPATH=. .venv/bin/python -m scripts.run_demo
```

## What each piece does

```
dtwin/
  thermal_model.py   the twin: lumped-capacitance heat balance + Arrhenius hydration
  weather.py         ambient "sensor logs" — real Open-Meteo archive, synthetic fallback
  curing_env.py      Gymnasium env: obs -> continuous heat/cool action -> reward
  calibrate.py       adaptive model evolution: least-squares fit of twin params to logs
  baselines.py       non-agentic controllers (free cure, bang-bang thermostat)
scripts/
  generate_data.py   writes data/site_weather.csv and data/reference_pour.csv
  train_agent.py     PPO training over randomized pours + weather windows
  run_demo.py        calibration report + controller comparison + plot
```

### The control problem

- **Observation:** concrete temp, ambient temp, hydration progress `alpha`, last ΔT,
  time fraction (all scaled).
- **Action:** continuous `[-1, 1]` — fraction of actuator power, `-1` full cooling to
  `+1` full heating.
- **Reward:** stay inside the target band (20–50 °C), never breach the hard limits
  (5 °C / 65 °C = damaged concrete), and spend as little actuation energy as possible.
- **Episode:** one pour cured over ~120 hours (1-hour steps). Each reset randomizes the
  pour's physics and the weather window, so the policy must generalize.

### Why the agent should win

An uncontrolled pour overheats (~80 °C → damaged). A reactive bang-bang thermostat
keeps it safe but wastes energy slamming full-power cooling on and off. A trained agent
sees the exotherm coming and modulates continuously — same safety, less energy. The
demo prints an in-band %, peak temp, hard-breach count, and energy (kWh) for each.

## Extending toward the frontier

- **Reconstructive model evolution:** replace the fixed heat-balance ODE with a
  structure-learning method (e.g. **PySINDy**) that discovers governing terms from the
  logs, instead of only tuning fixed parameters.
- **Distributed agency:** many pours / lifts on a site, each with its own twin,
  coordinating a shared chiller plant.
- **Constitutive coupling:** feed the agent's control schedule back into the pour plan
  and mix design, so the twin shapes what gets poured — not just how it's cured.

## Data note

`site_weather.csv` is real hourly 2 m air temperature from the
[Open-Meteo archive](https://open-meteo.com/) (Chicago, early February — freeze-prone).
`reference_pour.csv` is a simulated instrumented pour (ground-truth physics + sensor
noise) used as the calibration target; run with `--offline` to use a synthetic weather
profile instead.
