"""Produce the sensor logs the twin learns from.

Writes two CSVs into data/:
  * site_weather.csv    — hourly ambient temperature (real Open-Meteo or synthetic)
  * reference_pour.csv  — an instrumented "ground-truth" pour: the ambient it saw,
                          the control power applied (a bang-bang thermostat), and the
                          measured concrete temperature (with sensor noise). This is
                          what calibrate.py fits the twin to.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from dtwin.baselines import bang_bang
from dtwin.thermal_model import CuringState, ThermalParams, step
from dtwin.weather import get_weather

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def make_reference_pour(ambient: np.ndarray, true_params: ThermalParams, seed: int = 0):
    """Simulate a real instrumented pour under a bang-bang controller + add noise."""
    rng = np.random.default_rng(seed)
    s = CuringState(temp_c=20.0)
    temps, ctrls = [], []
    for amb in ambient:
        ctrl = bang_bang(s.temp_c, true_params)
        s = step(s, ctrl, amb, true_params, dt_s=3600.0)
        temps.append(s.temp_c)
        ctrls.append(ctrl)
    measured = np.asarray(temps) + rng.normal(0.0, 0.3, size=len(temps))  # thermocouple noise
    return np.asarray(ctrls), measured


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="skip Open-Meteo, use synthetic")
    ap.add_argument("--hours", type=int, default=144)
    args = ap.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)

    weather = get_weather(prefer_real=not args.offline, n_hours=args.hours)
    print(f"[data] weather source: {weather.source}  ({weather.location})")
    print(f"[data] ambient range: {weather.ambient_c.min():.1f}..{weather.ambient_c.max():.1f} C")

    pd.DataFrame({"hour": weather.hours, "ambient_c": weather.ambient_c}).to_csv(
        os.path.join(DATA_DIR, "site_weather.csv"), index=False
    )

    # The "true" site pour the twin doesn't know yet — calibration must recover this.
    true_params = ThermalParams()
    ctrl, measured = make_reference_pour(weather.ambient_c, true_params)
    pd.DataFrame(
        {
            "hour": weather.hours,
            "ambient_c": weather.ambient_c,
            "ctrl_w": ctrl,
            "concrete_c_measured": measured,
        }
    ).to_csv(os.path.join(DATA_DIR, "reference_pour.csv"), index=False)

    print(f"[data] wrote site_weather.csv and reference_pour.csv ({len(measured)} hours)")
    print(f"[data] reference pour peak temp: {measured.max():.1f} C")


if __name__ == "__main__":
    main()
