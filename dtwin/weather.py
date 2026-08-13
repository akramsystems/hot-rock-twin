"""Ambient-temperature "sensor logs" — the exogenous data the twin runs against.

On a real site the ambient temperature is what you actually instrument and log;
it's the driver the curing controller has to cope with. We pull *real* hourly
temperatures from the free Open-Meteo historical archive (no API key) for a cold,
freeze-prone location so the control problem has teeth. If there's no network we
fall back to a physically plausible synthetic series so everything still runs
offline and deterministically.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass

import numpy as np

# Chicago in early February: nightly sub-freezing lows -> real risk to a fresh pour.
DEFAULT_LAT = 41.88
DEFAULT_LON = -87.63
DEFAULT_START = "2024-02-01"
DEFAULT_END = "2024-02-07"


@dataclass
class WeatherLog:
    hours: np.ndarray          # elapsed hours, 0..N-1
    ambient_c: np.ndarray      # hourly ambient temperature [C]
    source: str                # "open-meteo" or "synthetic"
    location: str


def fetch_open_meteo(
    lat: float = DEFAULT_LAT,
    lon: float = DEFAULT_LON,
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    timeout: float = 10.0,
) -> WeatherLog:
    """Real hourly 2 m air temperature from the Open-Meteo archive API."""
    url = (
        "https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat}&longitude={lon}"
        f"&start_date={start}&end_date={end}"
        "&hourly=temperature_2m&timezone=America%2FChicago"
    )
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        payload = json.load(resp)
    temps = np.asarray(payload["hourly"]["temperature_2m"], dtype=float)
    temps = temps[np.isfinite(temps)]
    if temps.size < 24:
        raise ValueError("Open-Meteo returned too few samples")
    return WeatherLog(
        hours=np.arange(temps.size, dtype=float),
        ambient_c=temps,
        source="open-meteo",
        location=f"{lat:.2f},{lon:.2f} ({start}..{end})",
    )


def synthetic_weather(n_hours: int = 144, seed: int = 7) -> WeatherLog:
    """Deterministic offline stand-in: diurnal swing + a cold front on day 3."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_hours, dtype=float)
    mean, swing = 6.0, 7.0                       # C: cold week, big day/night swing
    diurnal = -np.cos(2 * np.pi * (t - 15) / 24)  # coldest ~ 03:00, warmest ~ 15:00
    front = -8.0 * np.exp(-((t - 72) ** 2) / (2 * 14 ** 2))  # a dip around hour 72
    noise = rng.normal(0.0, 0.7, size=n_hours)
    ambient = mean + swing * diurnal + front + noise
    return WeatherLog(
        hours=t,
        ambient_c=ambient,
        source="synthetic",
        location="synthetic cold-week profile",
    )


def get_weather(prefer_real: bool = True, n_hours: int = 144) -> WeatherLog:
    """Real logs if reachable, otherwise the synthetic fallback."""
    if prefer_real:
        try:
            log = fetch_open_meteo()
            return WeatherLog(
                hours=log.hours[:n_hours],
                ambient_c=log.ambient_c[:n_hours],
                source=log.source,
                location=log.location,
            )
        except Exception as exc:  # network off, API hiccup, etc.
            print(f"[weather] Open-Meteo unavailable ({exc}); using synthetic log.")
    return synthetic_weather(n_hours=n_hours)
