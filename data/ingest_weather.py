"""Open-Meteo weather forecasts by stadium lat/lon. Free, no key.

Weather features are only meaningful for the current week (forecasts are noise
beyond ~7 days), so this module only fetches upcoming games. Future-week survivor
simulations must NOT use these features — enforced in survivor/simulate.py.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import pandas as pd
import requests

from common import INDOOR_ROOFS, STADIUMS, cache_dir

log = logging.getLogger(__name__)

API = "https://api.open-meteo.com/v1/forecast"


def fetch_game_weather(home_team: str, kickoff: datetime) -> dict:
    """Hourly forecast at kickoff for the home stadium. Indoor games return
    neutral conditions with dome=1."""
    stadium = STADIUMS[home_team]
    if stadium["roof"] in INDOOR_ROOFS and stadium["roof"] != "retractable":
        return {"wind_mph": 0.0, "temp_f": 70.0, "precip_prob": 0.0, "dome": 1}

    resp = requests.get(
        API,
        params={
            "latitude": stadium["lat"],
            "longitude": stadium["lon"],
            "hourly": "temperature_2m,precipitation_probability,wind_speed_10m",
            "temperature_unit": "fahrenheit",
            "wind_speed_unit": "mph",
            "start_date": kickoff.strftime("%Y-%m-%d"),
            "end_date": kickoff.strftime("%Y-%m-%d"),
            "timezone": "UTC",
        },
        timeout=30,
    )
    resp.raise_for_status()
    hourly = resp.json()["hourly"]
    times = [datetime.fromisoformat(t).replace(tzinfo=timezone.utc) for t in hourly["time"]]
    ko = kickoff if kickoff.tzinfo else kickoff.replace(tzinfo=timezone.utc)
    idx = min(range(len(times)), key=lambda i: abs((times[i] - ko).total_seconds()))
    wx = {
        "wind_mph": float(hourly["wind_speed_10m"][idx] or 0.0),
        "temp_f": float(hourly["temperature_2m"][idx] or 60.0),
        "precip_prob": float(hourly["precipitation_probability"][idx] or 0.0) / 100.0,
        "dome": 0,
    }
    # retractable roofs close in bad weather: damp the extremes
    if stadium["roof"] == "retractable" and (wx["wind_mph"] > 15 or wx["precip_prob"] > 0.5):
        wx = {"wind_mph": 0.0, "temp_f": 70.0, "precip_prob": 0.0, "dome": 1}
    return wx


def fetch_week_weather(schedule: pd.DataFrame) -> pd.DataFrame:
    """Weather for every game in a week's schedule slice (game_id, home_team, kickoff).
    Cached per day so repeated CLI runs don't hammer the API."""
    today = datetime.now(timezone.utc).strftime("%Y%m%d")
    path = cache_dir() / f"weather_{today}.parquet"
    if path.exists():
        cached = pd.read_parquet(path)
        if set(schedule["game_id"]) <= set(cached["game_id"]):
            return cached
    rows = []
    for _, g in schedule.iterrows():
        ko = pd.Timestamp(g["kickoff"]).to_pydatetime()
        try:
            wx = fetch_game_weather(g["home_team"], ko)
        except Exception as e:
            log.warning("weather fetch failed for %s: %s", g["game_id"], e)
            wx = {"wind_mph": 0.0, "temp_f": 60.0, "precip_prob": 0.0, "dome": 0}
        rows.append({"game_id": g["game_id"], "fetched_at": datetime.now(timezone.utc), **wx})
    df = pd.DataFrame(rows)
    df.to_parquet(path, index=False)
    return df
