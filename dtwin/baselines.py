"""Non-agentic controllers, for contrast with the learned RL policy.

In taxonomy terms these are the "external / fixed-rule" end of the locus-of-agency
dial: the logic is hand-written and never adapts. The bang-bang thermostat is what
most site heating setups actually do.
"""

from __future__ import annotations

from .thermal_model import ThermalParams


def no_control(temp_c: float, p: ThermalParams) -> float:
    """Free cure: let the concrete do whatever the weather + exotherm dictate."""
    return 0.0


def bang_bang(temp_c: float, p: ThermalParams, lo: float = 20.0, hi: float = 50.0) -> float:
    """Classic thermostat: full heat below `lo`, full cool above `hi`, else off."""
    if temp_c < lo:
        return p.p_max
    if temp_c > hi:
        return -p.p_max
    return 0.0
