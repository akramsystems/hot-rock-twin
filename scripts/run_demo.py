"""End-to-end demo: adapt the twin to logs, then let the agent run the pour.

Pipeline:
  1. Load the site weather + reference pour sensor logs.
  2. Calibrate the twin to the reference pour (model-evolution / adaptive dial).
  3. Roll out three controllers on a held-out weather window using the *calibrated*
     twin: no-control, bang-bang thermostat, and the trained PPO agent.
  4. Print a metrics table and save a comparison plot to data/demo.png.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from dtwin.calibrate import calibrate
from dtwin.curing_env import CuringEnv, HARD_MAX, HARD_MIN, TARGET_HI, TARGET_LO
from dtwin.baselines import bang_bang, no_control
from dtwin.thermal_model import ThermalParams

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


# --------------------------------------------------------------------------- #
# Rollout: drive the env with a policy that maps -> action in [-1, 1].
# --------------------------------------------------------------------------- #
def rollout(env: CuringEnv, policy) -> dict:
    obs, _ = env.reset()
    temps, ambs, ctrls, alphas = [env.state.temp_c], [env.ambient[0]], [0.0], [0.0]
    done = False
    while not done:
        action = policy(obs, env)
        obs, _, term, trunc, info = env.step(action)
        done = term or trunc
        temps.append(info["temp_c"])
        ambs.append(info["ambient_c"])
        ctrls.append(info["ctrl_w"])
        alphas.append(info["alpha"])
    return {
        "temp": np.array(temps),
        "ambient": np.array(ambs),
        "ctrl_w": np.array(ctrls),
        "alpha": np.array(alphas),
    }


def metrics(traj: dict) -> dict:
    t = traj["temp"]
    in_band = np.mean((t >= TARGET_LO) & (t <= TARGET_HI)) * 100
    breaches = int(np.sum((t > HARD_MAX) | (t < HARD_MIN)))
    energy_kwh = float(np.sum(np.abs(traj["ctrl_w"])) / 1000.0)  # 1 h steps
    return {
        "in_band_%": in_band,
        "peak_C": float(t.max()),
        "min_C": float(t.min()),
        "hard_breaches": breaches,
        "energy_kWh": energy_kwh,
        "final_alpha": float(traj["alpha"][-1]),
    }


def main():
    # --- 1. load logs ----------------------------------------------------- #
    ref_path = os.path.join(DATA_DIR, "reference_pour.csv")
    wx_path = os.path.join(DATA_DIR, "site_weather.csv")
    if not (os.path.exists(ref_path) and os.path.exists(wx_path)):
        raise SystemExit("Missing data. Run:  python scripts/generate_data.py")
    ref = pd.read_csv(ref_path)
    weather = pd.read_csv(wx_path)["ambient_c"].to_numpy()

    # --- 2. adaptive calibration ----------------------------------------- #
    cal = calibrate(
        measured_temp_c=ref["concrete_c_measured"].to_numpy(),
        ambient_c=ref["ambient_c"].to_numpy(),
        ctrl_w=ref["ctrl_w"].to_numpy(),
        temp0_c=20.0,
    )
    print("\n=== Model evolution: adaptive calibration ===")
    print(f"  RMSE before (handbook guess): {cal.rmse_before:6.2f} C")
    print(f"  RMSE after  (fitted to logs): {cal.rmse_after:6.2f} C")
    g, f = cal.initial_guess, cal.params
    print(f"  C_th    {g.c_th:.2e} -> {f.c_th:.2e} J/C")
    print(f"  U_amb   {g.u_amb:7.1f} -> {f.u_amb:7.1f} W/C")
    print(f"  Q_total {g.q_total:.2e} -> {f.q_total:.2e} J")
    print(f"  a_rate  {g.a_rate:7.2f} -> {f.a_rate:7.2f} 1/s")

    # --- 3. controllers on a held-out window, using the CALIBRATED twin --- #
    horizon = 120
    test_ambient = weather[-horizon:] if len(weather) >= horizon else weather

    def make_env():
        return CuringEnv(
            params=cal.params,
            ambient_series_c=test_ambient,
            horizon_h=len(test_ambient),
            randomize=False,
        )

    policies = {
        "No control": lambda obs, env: np.array([0.0], np.float32),
        "Bang-bang": lambda obs, env: np.array(
            [bang_bang(env.state.temp_c, env.params) / env.params.p_max], np.float32
        ),
    }

    model_path = os.path.join(MODEL_DIR, "ppo_curing.zip")
    if os.path.exists(model_path):
        from stable_baselines3 import PPO
        agent = PPO.load(model_path)
        policies["PPO agent"] = lambda obs, env: agent.predict(obs, deterministic=True)[0]
    else:
        print("\n[demo] No trained agent found; run scripts/train_agent.py for the RL curve.")

    print("\n=== Controller comparison (calibrated twin, held-out weather) ===")
    header = f"{'controller':<12} {'in-band%':>9} {'peak C':>8} {'min C':>7} {'breach':>7} {'kWh':>8} {'alpha':>7}"
    print(header)
    print("-" * len(header))
    trajs = {}
    for name, pol in policies.items():
        traj = rollout(make_env(), pol)
        trajs[name] = traj
        m = metrics(traj)
        print(
            f"{name:<12} {m['in_band_%']:>8.1f}% {m['peak_C']:>8.1f} {m['min_C']:>7.1f} "
            f"{m['hard_breaches']:>7d} {m['energy_kWh']:>8.1f} {m['final_alpha']:>7.2f}"
        )

    # --- 4. plot ---------------------------------------------------------- #
    try:
        _plot(trajs, test_ambient)
    except Exception as exc:
        print(f"[demo] plotting skipped: {exc}")


def _plot(trajs: dict, ambient: np.ndarray):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hours = np.arange(len(next(iter(trajs.values()))["temp"]))
    colors = {"No control": "#9aa5a0", "Bang-bang": "#c98a2b", "PPO agent": "#0f7d6b"}

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})

    ax1.axhspan(TARGET_LO, TARGET_HI, color="#0f7d6b", alpha=0.08, label="target band")
    ax1.axhline(HARD_MAX, color="#b5453a", ls="--", lw=1, label="hard limits")
    ax1.axhline(HARD_MIN, color="#b5453a", ls="--", lw=1)
    ax1.plot(hours, np.concatenate([[ambient[0]], ambient]), color="#5b9aa8",
             lw=1.2, ls=":", label="ambient")
    for name, traj in trajs.items():
        ax1.plot(hours, traj["temp"], lw=2, color=colors.get(name, "#333"), label=name)
    ax1.set_ylabel("temperature (C)")
    ax1.set_title("Concrete curing: agent vs. baselines on a calibrated digital twin")
    ax1.legend(loc="upper right", fontsize=8, ncol=2)
    ax1.grid(alpha=0.15)

    for name, traj in trajs.items():
        ax2.plot(hours, traj["ctrl_w"] / 1000.0, lw=1.5, color=colors.get(name, "#333"))
    ax2.axhline(0, color="#888", lw=0.6)
    ax2.set_ylabel("control (kW)\n+heat / -cool")
    ax2.set_xlabel("hours since pour")
    ax2.grid(alpha=0.15)

    fig.tight_layout()
    out = os.path.join(DATA_DIR, "demo.png")
    fig.savefig(out, dpi=130)
    print(f"\n[demo] saved plot -> {out}")


if __name__ == "__main__":
    main()
