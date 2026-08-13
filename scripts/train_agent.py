"""Train the agent: an internal-agency policy that steers the twin.

Stable-Baselines3 PPO on the CuringEnv. The env randomizes the pour's physics and
the ambient window each episode, so the policy has to generalize across pours and
weather rather than memorize one trajectory.
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from dtwin.curing_env import CuringEnv

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def load_ambient_pool(hours: int) -> np.ndarray:
    path = os.path.join(DATA_DIR, "site_weather.csv")
    if os.path.exists(path):
        return pd.read_csv(path)["ambient_c"].to_numpy()
    from dtwin.weather import get_weather
    return get_weather(prefer_real=False, n_hours=hours).ambient_c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=150_000)
    ap.add_argument("--horizon", type=int, default=120)
    ap.add_argument("--n-envs", type=int, default=4)
    ap.add_argument("--energy-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    os.makedirs(MODEL_DIR, exist_ok=True)
    ambient_pool = load_ambient_pool(args.horizon + 24)

    def make_env():
        return CuringEnv(
            ambient_series_c=ambient_pool,
            horizon_h=args.horizon,
            randomize=True,
            energy_weight=args.energy_weight,
        )

    venv = make_vec_env(make_env, n_envs=args.n_envs, seed=args.seed)

    model = PPO(
        "MlpPolicy",
        venv,
        seed=args.seed,
        n_steps=1024,
        batch_size=256,
        gae_lambda=0.95,
        gamma=0.995,          # long horizon: value distant rewards
        ent_coef=0.002,
        learning_rate=3e-4,
        policy_kwargs=dict(net_arch=[64, 64]),
        verbose=1,
    )
    model.learn(total_timesteps=args.timesteps, progress_bar=False)

    out = os.path.join(MODEL_DIR, "ppo_curing.zip")
    model.save(out)
    print(f"[train] saved policy -> {out}")


if __name__ == "__main__":
    main()
