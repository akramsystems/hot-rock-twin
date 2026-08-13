"""Export real numbers from the project into assets/data.json for the animation.

Everything the video shows (calibration curves, the three controller trajectories,
the code snippet) comes from the actual dtwin code — not mock data.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

# make the repo importable when run from video/
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)

from dtwin.calibrate import calibrate                       # noqa: E402
from dtwin.curing_env import CuringEnv, HARD_MAX, HARD_MIN, TARGET_HI, TARGET_LO  # noqa: E402
from dtwin.baselines import bang_bang                        # noqa: E402
from dtwin.thermal_model import ThermalParams, simulate      # noqa: E402
from scripts.run_demo import rollout, metrics                # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
DATA = os.path.join(REPO, "data")

# A faithful, screen-readable condensation of dtwin/thermal_model.py::step
CODE_SNIPPET = '''def step(state, ctrl_power_w, ambient_c, p, dt_s=3600):
    # cement hydration releases heat, and speeds up as it warms (Arrhenius)
    da     = p.a_rate * exp(-p.ea / (R * T_K)) * (1 - alpha)
    q_hyd  = p.q_total * da              # hydration exotherm   [W]
    q_loss = p.u_amb  * (T - ambient_c)  # heat lost to the air [W]

    # heat balance -> how fast the concrete's temperature changes
    dT = (q_hyd + ctrl_power_w - q_loss) / p.c_th
    T     += dT * dt_s                   # new concrete temperature
    alpha += da * dt_s                   # curing progress, 0 -> 1
    return state'''


def downsample(arr, n=61):
    arr = np.asarray(arr, dtype=float)
    idx = np.linspace(0, len(arr) - 1, min(n, len(arr))).round().astype(int)
    return arr[idx].tolist()


def main():
    os.makedirs(ASSETS, exist_ok=True)
    ref = pd.read_csv(os.path.join(DATA, "reference_pour.csv"))
    weather = pd.read_csv(os.path.join(DATA, "site_weather.csv"))["ambient_c"].to_numpy()

    # --- calibration (adaptive dial) ------------------------------------ #
    cal = calibrate(
        measured_temp_c=ref["concrete_c_measured"].to_numpy(),
        ambient_c=ref["ambient_c"].to_numpy(),
        ctrl_w=ref["ctrl_w"].to_numpy(),
        temp0_c=20.0,
    )
    amb = ref["ambient_c"].to_numpy()
    ctrl = ref["ctrl_w"].to_numpy()
    guess_curve = simulate(amb, ctrl, cal.initial_guess, temp0_c=20.0)[1:, 0]
    fit_curve = simulate(amb, ctrl, cal.params, temp0_c=20.0)[1:, 0]
    hours_ref = ref["hour"].to_numpy()

    calib = {
        "rmse_before": round(cal.rmse_before, 1),
        "rmse_after": round(cal.rmse_after, 2),
        "hours": downsample(hours_ref),
        "measured": downsample(ref["concrete_c_measured"].to_numpy()),
        "guess": downsample(guess_curve),
        "fit": downsample(fit_curve),
    }

    # --- three controllers on the calibrated twin ----------------------- #
    horizon = 120
    test_ambient = weather[-horizon:]

    def make_env():
        return CuringEnv(
            params=cal.params, ambient_series_c=test_ambient,
            horizon_h=len(test_ambient), randomize=False,
        )

    from stable_baselines3 import PPO
    agent = PPO.load(os.path.join(REPO, "models", "ppo_curing.zip"))
    policies = {
        "no_control": lambda obs, env: np.array([0.0], np.float32),
        "bang_bang": lambda obs, env: np.array(
            [bang_bang(env.state.temp_c, env.params) / env.params.p_max], np.float32),
        "ppo": lambda obs, env: agent.predict(obs, deterministic=True)[0],
    }

    trajs, mets = {}, {}
    for name, pol in policies.items():
        tr = rollout(make_env(), pol)
        trajs[name] = tr
        mets[name] = metrics(tr)

    n = len(trajs["ppo"]["temp"])
    results = {
        "hours": downsample(np.arange(n)),
        "ambient": downsample(np.concatenate([[test_ambient[0]], test_ambient])),
        "no_control": downsample(trajs["no_control"]["temp"]),
        "bang_bang": downsample(trajs["bang_bang"]["temp"]),
        "ppo": downsample(trajs["ppo"]["temp"]),
        "ctrl_bang": downsample(trajs["bang_bang"]["ctrl_w"] / 1000.0),
        "ctrl_ppo": downsample(trajs["ppo"]["ctrl_w"] / 1000.0),
        "band": [TARGET_LO, TARGET_HI],
        "hard": [HARD_MIN, HARD_MAX],
        "metrics": {
            k: {
                "in_band": round(v["in_band_%"], 0),
                "peak": round(v["peak_C"], 0),
                "breaches": v["hard_breaches"],
                "kwh": round(v["energy_kWh"], 0),
            }
            for k, v in mets.items()
        },
    }

    out = {"calib": calib, "results": results, "code": CODE_SNIPPET,
           "repo": "github.com/akramsystems/hot-rock-twin"}
    with open(os.path.join(ASSETS, "data.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("[export] calibration:", calib["rmse_before"], "->", calib["rmse_after"], "C")
    print("[export] metrics:", json.dumps(results["metrics"]))
    print("[export] wrote", os.path.join(ASSETS, "data.json"))


if __name__ == "__main__":
    main()
