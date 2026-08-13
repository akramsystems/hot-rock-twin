"""dtwin — a tiny agentic digital twin for concrete curing thermal control.

The package is organized around the three "dials" from Burr et al.'s taxonomy of
agentic digital twins:

  * thermal_model.py  — the twin itself (a physics model of a curing concrete pour)
  * curing_env.py     — tight coupling: the twin is wired to a heater/chiller the
                        agent acts through, in a closed loop
  * calibrate.py      — adaptive model evolution: the twin fits its own parameters
                        to real sensor logs
  * baselines.py      — a non-agentic controller (bang-bang thermostat) for contrast
"""

from .thermal_model import ThermalParams, CuringState, step, simulate

__all__ = ["ThermalParams", "CuringState", "step", "simulate"]
