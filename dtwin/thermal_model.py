"""The digital twin: a lumped-capacitance thermal model of a curing concrete pour.

Fresh concrete is not passive. As cement hydrates it releases a large amount of
heat (the "exotherm"), and the reaction speeds up as it gets warmer — a positive
feedback that, in a big pour, can drive the core past ~65-70 C and cause thermal
cracking or delayed ettringite formation. In cold weather the opposite risk bites:
if the surface drops near freezing, strength gain stalls or the pour is ruined.

So a curing pour is a genuine control problem, and this module is the "physics
engine" of the twin: given the current state and a control power (heating blanket
or cooling pipes), it advances temperature and hydration one step in time.

Model (all SI, temperatures in degrees Celsius unless suffixed _K):

    C_th * dT/dt = Q_hyd(T, alpha) + P_ctrl - U * (T - T_ambient)

    dalpha/dt   = A * exp(-Ea / (R * T_K)) * (1 - alpha)        # Arrhenius, 1st order
    Q_hyd       = Q_total * dalpha/dt                            # exotherm power

where
    T        concrete (bulk) temperature            [C]
    alpha    degree of hydration, 0 (fresh) -> 1     [-]
    C_th     lumped thermal mass of the pour         [J/C]
    U        heat-transfer coeff to ambient          [W/C]  (formwork + insulation)
    Q_total  total available hydration heat          [J]
    P_ctrl   control power, + heat / - cool          [W]
    A, Ea    hydration rate constant & activation energy
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

R_GAS = 8.314  # J / (mol K)
KELVIN = 273.15


@dataclass(frozen=True)
class ThermalParams:
    """Physical parameters of a specific pour + its formwork.

    Defaults describe roughly a ~10 m^3 slab (2400 kg/m^3, ~350 kg/m^3 cement) in
    insulated formwork. These are the numbers `calibrate.py` treats as unknown and
    recovers from sensor logs.
    """

    c_th: float = 2.4e7        # J/C   lumped heat capacity (~24 t concrete)
    u_amb: float = 55.0        # W/C   overall loss coefficient to ambient
    q_total: float = 1.8e9     # J     total hydration heat (rich mix / mass pour)
    a_rate: float = 6.0        # 1/s   Arrhenius pre-exponential for hydration
    ea: float = 33500.0        # J/mol activation energy (typical for OPC)
    p_max: float = 20000.0     # W     max heating / cooling power available

    def as_vector(self) -> np.ndarray:
        """The subset of parameters we calibrate from data."""
        return np.array([self.c_th, self.u_amb, self.q_total, self.a_rate])

    @staticmethod
    def from_vector(v, template: "ThermalParams | None" = None) -> "ThermalParams":
        template = template or ThermalParams()
        return replace(
            template,
            c_th=float(v[0]),
            u_amb=float(v[1]),
            q_total=float(v[2]),
            a_rate=float(v[3]),
        )


@dataclass
class CuringState:
    """Mutable state of the pour as it cures."""

    temp_c: float          # current concrete temperature [C]
    alpha: float = 0.0     # degree of hydration [-]
    t_s: float = 0.0       # elapsed time [s]

    def copy(self) -> "CuringState":
        return CuringState(self.temp_c, self.alpha, self.t_s)


def hydration_rate(temp_c: float, alpha: float, p: ThermalParams) -> float:
    """dalpha/dt at the given temperature and hydration level [1/s]."""
    if alpha >= 1.0:
        return 0.0
    temp_k = temp_c + KELVIN
    return p.a_rate * np.exp(-p.ea / (R_GAS * temp_k)) * (1.0 - alpha)


def step(
    state: CuringState,
    ctrl_power_w: float,
    ambient_c: float,
    p: ThermalParams,
    dt_s: float = 3600.0,
    n_sub: int = 8,
) -> CuringState:
    """Advance the pour by `dt_s` seconds under a constant control power.

    Integrated with `n_sub` explicit sub-steps for numerical stability, because the
    hydration exotherm is stiff early on (fast, temperature-sensitive reaction).
    `ctrl_power_w` is clipped to the twin's actuator limit +/- p_max.
    """
    ctrl_power_w = float(np.clip(ctrl_power_w, -p.p_max, p.p_max))
    s = state.copy()
    h = dt_s / n_sub
    for _ in range(n_sub):
        da = hydration_rate(s.temp_c, s.alpha, p)
        q_hyd = p.q_total * da                      # W
        q_loss = p.u_amb * (s.temp_c - ambient_c)   # W
        dT = (q_hyd + ctrl_power_w - q_loss) / p.c_th
        s.temp_c += dT * h
        s.alpha = min(1.0, s.alpha + da * h)
        s.t_s += h
    return s


def simulate(
    ambient_series_c: np.ndarray,
    ctrl_series_w: np.ndarray | None,
    p: ThermalParams,
    temp0_c: float,
    dt_s: float = 3600.0,
) -> np.ndarray:
    """Roll the twin forward over a whole ambient series.

    Returns an array of shape (n_steps + 1, 2): columns [temp_c, alpha], including
    the initial state. `ctrl_series_w=None` means an uncontrolled ("free") cure.
    Used both to generate reference logs and, inside calibration, to score a
    candidate parameter set against measured data.
    """
    n = len(ambient_series_c)
    if ctrl_series_w is None:
        ctrl_series_w = np.zeros(n)
    out = np.empty((n + 1, 2))
    s = CuringState(temp_c=temp0_c)
    out[0] = (s.temp_c, s.alpha)
    for i in range(n):
        s = step(s, ctrl_series_w[i], ambient_series_c[i], p, dt_s=dt_s)
        out[i + 1] = (s.temp_c, s.alpha)
    return out
