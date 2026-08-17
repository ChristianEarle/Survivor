"""Shared config loading, team constants, and stadium geography."""
from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent


@functools.lru_cache(maxsize=1)
def load_config(path: str | Path | None = None) -> dict[str, Any]:
    with open(path or ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def cache_dir(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    d = ROOT / cfg["paths"]["cache"]
    d.mkdir(parents=True, exist_ok=True)
    return d


# Current franchise abbreviations (nflverse style). Historical relocations are
# normalized onto the current code so Elo ratings follow the franchise.
TEAM_REMAP = {"OAK": "LV", "SD": "LAC", "STL": "LA"}

TEAMS = [
    "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE",
    "DAL", "DEN", "DET", "GB", "HOU", "IND", "JAX", "KC",
    "LA", "LAC", "LV", "MIA", "MIN", "NE", "NO", "NYG",
    "NYJ", "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WAS",
]

# Home stadium lat/lon, IANA-ish UTC offset bucket (standard time), and roof.
# roof: "dome" and "closed-retractable" are treated as indoor for weather.
STADIUMS: dict[str, dict[str, Any]] = {
    "ARI": {"lat": 33.5276, "lon": -112.2626, "tz": -7, "roof": "retractable"},
    "ATL": {"lat": 33.7554, "lon": -84.4009,  "tz": -5, "roof": "retractable"},
    "BAL": {"lat": 39.2780, "lon": -76.6227,  "tz": -5, "roof": "outdoor"},
    "BUF": {"lat": 42.7738, "lon": -78.7870,  "tz": -5, "roof": "outdoor"},
    "CAR": {"lat": 35.2258, "lon": -80.8528,  "tz": -5, "roof": "outdoor"},
    "CHI": {"lat": 41.8623, "lon": -87.6167,  "tz": -6, "roof": "outdoor"},
    "CIN": {"lat": 39.0955, "lon": -84.5161,  "tz": -5, "roof": "outdoor"},
    "CLE": {"lat": 41.5061, "lon": -81.6995,  "tz": -5, "roof": "outdoor"},
    "DAL": {"lat": 32.7473, "lon": -97.0945,  "tz": -6, "roof": "retractable"},
    "DEN": {"lat": 39.7439, "lon": -105.0201, "tz": -7, "roof": "outdoor"},
    "DET": {"lat": 42.3400, "lon": -83.0456,  "tz": -5, "roof": "dome"},
    "GB":  {"lat": 44.5013, "lon": -88.0622,  "tz": -6, "roof": "outdoor"},
    "HOU": {"lat": 29.6847, "lon": -95.4107,  "tz": -6, "roof": "retractable"},
    "IND": {"lat": 39.7601, "lon": -86.1639,  "tz": -5, "roof": "retractable"},
    "JAX": {"lat": 30.3239, "lon": -81.6373,  "tz": -5, "roof": "outdoor"},
    "KC":  {"lat": 39.0489, "lon": -94.4839,  "tz": -6, "roof": "outdoor"},
    "LA":  {"lat": 33.9535, "lon": -118.3392, "tz": -8, "roof": "dome"},
    "LAC": {"lat": 33.9535, "lon": -118.3392, "tz": -8, "roof": "dome"},
    "LV":  {"lat": 36.0909, "lon": -115.1833, "tz": -8, "roof": "dome"},
    "MIA": {"lat": 25.9580, "lon": -80.2389,  "tz": -5, "roof": "outdoor"},
    "MIN": {"lat": 44.9736, "lon": -93.2575,  "tz": -6, "roof": "dome"},
    "NE":  {"lat": 42.0909, "lon": -71.2643,  "tz": -5, "roof": "outdoor"},
    "NO":  {"lat": 29.9511, "lon": -90.0812,  "tz": -6, "roof": "dome"},
    "NYG": {"lat": 40.8128, "lon": -74.0742,  "tz": -5, "roof": "outdoor"},
    "NYJ": {"lat": 40.8128, "lon": -74.0742,  "tz": -5, "roof": "outdoor"},
    "PHI": {"lat": 39.9008, "lon": -75.1675,  "tz": -5, "roof": "outdoor"},
    "PIT": {"lat": 40.4468, "lon": -80.0158,  "tz": -5, "roof": "outdoor"},
    "SEA": {"lat": 47.5952, "lon": -122.3316, "tz": -8, "roof": "outdoor"},
    "SF":  {"lat": 37.4032, "lon": -121.9697, "tz": -8, "roof": "outdoor"},
    "TB":  {"lat": 27.9759, "lon": -82.5033,  "tz": -5, "roof": "outdoor"},
    "TEN": {"lat": 36.1665, "lon": -86.7713,  "tz": -6, "roof": "outdoor"},
    "WAS": {"lat": 38.9077, "lon": -76.8645,  "tz": -5, "roof": "outdoor"},
}

INDOOR_ROOFS = {"dome", "closed", "retractable"}  # retractable ≈ closed in bad weather


def normalize_team(abbr: str) -> str:
    return TEAM_REMAP.get(abbr, abbr)


def haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    import math

    r = 3958.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))
