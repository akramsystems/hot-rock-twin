"""Adaptive model evolution: the twin fits itself to real sensor logs.

A digital twin is only useful if it tracks *this* pour, not a generic one. Given a
logged temperature history from an instrumented pour (with its ambient log and the
control power that was applied), we recover the twin's unknown physical parameters
by least-squares fitting the simulated trajectory to the measured one.

This is the "adaptive" rung of the model-evolution dial: same model structure, but
its parameters slide to match what the real system is doing. (The "reconstructive"
rung — changing the model's *structure*, e.g. discovering new terms via SINDy —
would be the frontier extension; noted in the README.)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .thermal_model import ThermalParams, simulate


@dataclass
class CalibrationResult:
    params: ThermalParams
    rmse_before: float
    rmse_after: float
    initial_guess: ThermalParams


def _trajectory_temp(
    v_scaled: np.ndarray,
    scale: np.ndarray,
    template: ThermalParams,
    ambient: np.ndarray,
    ctrl: np.ndarray,
    temp0: float,
) -> np.ndarray:
    """Simulate concrete temperature for a scaled parameter vector."""
    p = ThermalParams.from_vector(v_scaled * scale, template)
    traj = simulate(ambient, ctrl, p, temp0_c=temp0)
    return traj[1:, 0]  # measured temps line up with post-step samples


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def calibrate(
    measured_temp_c: np.ndarray,
    ambient_c: np.ndarray,
    ctrl_w: np.ndarray,
    temp0_c: float,
    initial_guess: ThermalParams | None = None,
) -> CalibrationResult:
    """Recover [c_th, u_amb, q_total, a_rate] from one instrumented pour."""
    measured = np.asarray(measured_temp_c, dtype=float)
    guess = initial_guess or ThermalParams(
        # Deliberately-wrong starting point: a generic "handbook" pour.
        c_th=1.6e7, u_amb=100.0, q_total=8.0e8, a_rate=4.0
    )
    scale = guess.as_vector()                 # optimize in O(1) scaled units
    x0 = np.ones(4)

    def residuals(x_scaled: np.ndarray) -> np.ndarray:
        sim = _trajectory_temp(x_scaled, scale, guess, ambient_c, ctrl_w, temp0_c)
        return sim - measured

    # Physical parameters are all positive; bound the search to 0.1x..10x the guess.
    result = least_squares(
        residuals, x0, bounds=(0.1, 10.0), method="trf", max_nfev=400
    )
    fitted = ThermalParams.from_vector(result.x * scale, guess)

    return CalibrationResult(
        params=fitted,
        rmse_before=rmse(
            _trajectory_temp(x0, scale, guess, ambient_c, ctrl_w, temp0_c), measured
        ),
        rmse_after=rmse(
            _trajectory_temp(result.x, scale, guess, ambient_c, ctrl_w, temp0_c), measured
        ),
        initial_guess=guess,
    )
