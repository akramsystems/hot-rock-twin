"""Gymnasium environment: the twin wired to an actuator, in a closed control loop.

This is the "tight coupling" dial made concrete. Each hour the agent observes the
twin's state and chooses a control power (heat <-> cool); the twin advances; the
agent is rewarded for keeping the pour inside a safe/target temperature band while
spending as little energy as possible and never breaching the hard limits that
would damage the concrete.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .thermal_model import CuringState, ThermalParams, step
from .weather import get_weather

# Temperature policy for the cure (degrees C).
TARGET_LO, TARGET_HI = 20.0, 50.0   # comfortable curing band
HARD_MIN, HARD_MAX = 5.0, 65.0      # breach => frost / thermal-cracking damage


class CuringEnv(gym.Env):
    """One episode = curing a single pour over `horizon_h` hours.

    Observation (all scaled to ~[-1, 1]):
        [concrete_temp, ambient_temp, hydration_alpha, last_dT, time_fraction]
    Action:
        Box(-1, 1): fraction of actuator power. -1 = full cooling, +1 = full heating.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        params: ThermalParams | None = None,
        ambient_series_c: np.ndarray | None = None,
        horizon_h: int = 120,
        temp0_c: float = 20.0,
        randomize: bool = True,
        energy_weight: float = 0.4,
        seed: int | None = None,
    ):
        super().__init__()
        self.base_params = params or ThermalParams()
        self.horizon_h = horizon_h
        self.temp0_c = temp0_c
        self.randomize = randomize
        self.energy_weight = energy_weight

        # A default ambient log so the env is usable without external data.
        if ambient_series_c is None:
            ambient_series_c = get_weather(prefer_real=False, n_hours=horizon_h + 24).ambient_c
        self.ambient_pool = np.asarray(ambient_series_c, dtype=float)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        # Generous bounds; observations are scaled, not hard-clipped, so keep room.
        self.observation_space = spaces.Box(low=-3.0, high=3.0, shape=(5,), dtype=np.float32)

        self._np_random = np.random.default_rng(seed)
        self.params = self.base_params
        self.state: CuringState | None = None
        self.ambient: np.ndarray | None = None
        self.i = 0
        self._last_dT = 0.0

    # -- helpers -----------------------------------------------------------

    def _observe(self) -> np.ndarray:
        amb = self.ambient[self.i] if self.i < len(self.ambient) else self.ambient[-1]
        obs = np.array(
            [
                (self.state.temp_c - 30.0) / 30.0,   # ~[-0.8, 1.2] over 0..60 C
                (amb - 5.0) / 20.0,
                self.state.alpha * 2.0 - 1.0,        # 0..1 -> -1..1
                np.clip(self._last_dT / 3.0, -3, 3), # dT per hour, ~+-3 C
                self.i / self.horizon_h * 2.0 - 1.0,
            ],
            dtype=np.float32,
        )
        return obs

    def _sample_ambient(self) -> np.ndarray:
        """Pick a horizon-length window from the ambient pool (random start if enabled)."""
        need = self.horizon_h
        pool = self.ambient_pool
        if len(pool) <= need:
            reps = int(np.ceil((need + 1) / len(pool)))
            pool = np.tile(pool, reps)
        max_start = len(pool) - need
        start = int(self._np_random.integers(0, max_start + 1)) if self.randomize else 0
        return pool[start : start + need]

    # -- gym API -----------------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._np_random = np.random.default_rng(seed)

        self.params = self.base_params
        if self.randomize:
            # Twin-to-twin variability: no two pours/mixes/formworks are identical.
            jitter = lambda base, frac: base * (1 + self._np_random.uniform(-frac, frac))
            self.params = ThermalParams(
                c_th=jitter(self.base_params.c_th, 0.15),
                u_amb=jitter(self.base_params.u_amb, 0.25),
                q_total=jitter(self.base_params.q_total, 0.15),
                a_rate=jitter(self.base_params.a_rate, 0.15),
                ea=self.base_params.ea,
                p_max=self.base_params.p_max,
            )

        self.ambient = self._sample_ambient()
        t0 = self.temp0_c + (self._np_random.uniform(-2, 2) if self.randomize else 0.0)
        self.state = CuringState(temp_c=t0)
        self.i = 0
        self._last_dT = 0.0
        return self._observe(), {}

    def step(self, action):
        a = float(np.asarray(action).reshape(-1)[0])
        a = float(np.clip(a, -1.0, 1.0))
        ctrl_w = a * self.params.p_max
        amb = self.ambient[self.i]

        prev_t = self.state.temp_c
        self.state = step(self.state, ctrl_w, amb, self.params, dt_s=3600.0)
        self._last_dT = self.state.temp_c - prev_t
        self.i += 1

        reward = self._reward(a)
        terminated = False
        truncated = self.i >= self.horizon_h
        info = {
            "temp_c": self.state.temp_c,
            "ambient_c": amb,
            "alpha": self.state.alpha,
            "ctrl_w": ctrl_w,
            "in_band": TARGET_LO <= self.state.temp_c <= TARGET_HI,
        }
        return self._observe(), reward, terminated, truncated, info

    def _reward(self, action: float) -> float:
        t = self.state.temp_c
        # Quadratic penalty for leaving the comfortable band.
        over = max(0.0, t - TARGET_HI)
        under = max(0.0, TARGET_LO - t)
        band_pen = 0.05 * (over ** 2 + under ** 2)
        # Big penalty for breaching hard limits (damaged concrete).
        safety_pen = 0.0
        if t > HARD_MAX or t < HARD_MIN:
            safety_pen = 50.0 + 2.0 * (max(0.0, t - HARD_MAX) + max(0.0, HARD_MIN - t))
        # Energy cost of actuation.
        energy_pen = self.energy_weight * (action ** 2)
        return -(band_pen + safety_pen + energy_pen)
