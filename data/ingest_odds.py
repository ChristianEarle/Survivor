"""The Odds API ingestion.

Two modes, with hard cost discipline:

- Live (cheap): current NFL moneylines/spreads from 5+ books. Pulled Tuesday
  (openers) and at pick deadline. Median consensus taken downstream.
- Historical (expensive, paid tier): snapshot odds as of Wednesday noon ET of each
  NFL week, from ~June 2020 onward. Each call costs multiple credits, so every
  snapshot is written to parquet immediately and NEVER re-queried once cached.

Pre-2020 seasons have no Odds API coverage — the backtest falls back to nflverse
closing lines and tags rows with odds_source="nflverse".
"""
from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from common import cache_dir, load_config, normalize_team

log = logging.getLogger(__name__)

BASE = "https://api.the-odds-api.com/v4"
SPORT = "americanfootball_nfl"

# The Odds API uses full team names; map to nflverse abbreviations.
NAME_TO_ABBR = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL",
    "Buffalo Bills": "BUF", "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
    "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE", "Dallas Cowboys": "DAL",
    "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX",
    "Kansas City Chiefs": "KC", "Los Angeles Rams": "LA", "Los Angeles Chargers": "LAC",
    "Las Vegas Raiders": "LV", "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
    "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT",
    "Seattle Seahawks": "SEA", "San Francisco 49ers": "SF", "Tampa Bay Buccaneers": "TB",
    "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
    "Washington Football Team": "WAS", "Washington Redskins": "WAS",
    "Oakland Raiders": "LV", "San Diego Chargers": "LAC", "St. Louis Rams": "LA",
}


def _api_key() -> str:
    from dotenv import load_dotenv

    load_dotenv()
    key = os.environ.get("ODDS_API_KEY", "")
    if not key:
        raise RuntimeError("ODDS_API_KEY not set — put it in .env (see .env.example)")
    return key


def _flatten(events: list[dict], snapshot_time: str | None) -> pd.DataFrame:
    """One row per (game, book, market): moneyline prices and spread points."""
    rows = []
    for ev in events:
        home = NAME_TO_ABBR.get(ev.get("home_team", ""))
        away = NAME_TO_ABBR.get(ev.get("away_team", ""))
        if not home or not away:
            log.warning("unmapped team names: %s / %s", ev.get("home_team"), ev.get("away_team"))
            continue
        for book in ev.get("bookmakers", []):
            row = {
                "event_id": ev["id"],
                "commence_time": ev["commence_time"],
                "home_team": home,
                "away_team": away,
                "book": book["key"],
                "book_last_update": book.get("last_update"),
                "snapshot_time": snapshot_time,
            }
            for market in book.get("markets", []):
                for oc in market.get("outcomes", []):
                    side = "home" if NAME_TO_ABBR.get(oc["name"]) == home else "away"
                    if market["key"] == "h2h":
                        row[f"{side}_ml"] = oc["price"]
                    elif market["key"] == "spreads":
                        row[f"{side}_spread"] = oc.get("point")
                        row[f"{side}_spread_price"] = oc["price"]
            rows.append(row)
    return pd.DataFrame(rows)


def fetch_live(markets: str = "h2h,spreads") -> pd.DataFrame:
    """Current lines. Costs 1 credit per market-region. Cached by pull date+hour."""
    now = datetime.now(timezone.utc)
    path = cache_dir() / f"odds_live_{now:%Y%m%d_%H}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    cfg = load_config()
    resp = requests.get(
        f"{BASE}/sports/{SPORT}/odds",
        params={
            "apiKey": _api_key(),
            "regions": cfg["odds_api"]["region"],
            "markets": markets,
            "oddsFormat": "american",
        },
        timeout=30,
    )
    resp.raise_for_status()
    log.info("odds api credits remaining: %s", resp.headers.get("x-requests-remaining"))
    df = _flatten(resp.json(), snapshot_time=now.isoformat())
    df.to_parquet(path, index=False)
    return df


def wednesday_snapshot_utc(season: int, week: int) -> datetime:
    """Wednesday 12:00 ET (16:00/17:00 UTC) of the given NFL week.

    NFL week N regular-season games start the Thursday after Labor Day + 7*(N-1);
    the decision-time snapshot is the Wednesday before that Thursday.
    """
    # first Monday of September
    d = datetime(season, 9, 1, tzinfo=timezone.utc)
    labor_day = d + timedelta(days=(7 - d.weekday()) % 7)
    week1_thursday = labor_day + timedelta(days=3)
    wednesday = week1_thursday + timedelta(weeks=week - 1, days=-1)
    return wednesday.replace(hour=16, minute=0)  # 12:00 ET during EDT


def fetch_historical_snapshot(season: int, week: int) -> pd.DataFrame:
    """Historical odds as of Wednesday noon ET of (season, week).

    EXPENSIVE: ~10+ credits per call. The parquet cache is authoritative — if the
    file exists we never hit the API again, even with refresh flags elsewhere.
    """
    path = cache_dir() / f"odds_hist_{season}_w{week:02d}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    cfg = load_config()
    snap = wednesday_snapshot_utc(season, week)
    if snap < datetime.fromisoformat(cfg["odds_api"]["historical_start"]).replace(
        tzinfo=timezone.utc
    ):
        raise ValueError(
            f"{season} week {week} predates Odds API historical coverage; "
            "use nflverse closing lines instead"
        )
    resp = requests.get(
        f"{BASE}/historical/sports/{SPORT}/odds",
        params={
            "apiKey": _api_key(),
            "regions": cfg["odds_api"]["region"],
            "markets": "h2h,spreads",
            "oddsFormat": "american",
            "date": snap.strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        timeout=60,
    )
    resp.raise_for_status()
    log.info("odds api credits remaining: %s", resp.headers.get("x-requests-remaining"))
    payload = resp.json()
    df = _flatten(payload.get("data", []), snapshot_time=payload.get("timestamp"))
    df["season"] = season
    df["week"] = week
    df.to_parquet(path, index=False)  # cache even if empty: the snapshot was paid for
    return df


# historical endpoint costs 10x (markets x regions); we request h2h+spreads in 1 region
HIST_CREDITS_PER_CALL = 10 * 2 * 1


def plan_backfill(start_season: int = 2020, end_season: int | None = None) -> dict:
    """What backfill_historical would do, without touching the API: which
    (season, week) snapshots need fetching, which are already cached, which fall
    before Odds API historical coverage, and the credit cost of the fetches."""
    cfg = load_config()
    end_season = end_season or cfg["season"] - 1
    hist_start = datetime.fromisoformat(cfg["odds_api"]["historical_start"]).replace(
        tzinfo=timezone.utc
    )
    planned, cached, out_of_coverage = [], [], []
    for season in range(start_season, end_season + 1):
        weeks = 18 if season >= 2021 else 17
        for week in range(1, weeks + 1):
            if (cache_dir() / f"odds_hist_{season}_w{week:02d}.parquet").exists():
                cached.append((season, week))
            elif wednesday_snapshot_utc(season, week) < hist_start:
                out_of_coverage.append((season, week))
            else:
                planned.append((season, week))
    return {
        "planned": planned,
        "cached": cached,
        "out_of_coverage": out_of_coverage,
        "credits": len(planned) * HIST_CREDITS_PER_CALL,
    }


def backfill_historical(start_season: int = 2020, end_season: int | None = None) -> pd.DataFrame:
    """One-time backfill of Wednesday snapshots for every week of every season.
    Skips anything already cached, so re-running is free."""
    plan = plan_backfill(start_season, end_season)
    frames = [
        pd.read_parquet(cache_dir() / f"odds_hist_{season}_w{week:02d}.parquet")
        for season, week in plan["cached"]
    ]
    for season, week in plan["out_of_coverage"]:
        log.info("skip %s w%d: predates Odds API historical coverage", season, week)
    for season, week in plan["planned"]:
        frames.append(fetch_historical_snapshot(season, week))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_cached_snapshots() -> pd.DataFrame:
    """All cached historical Wednesday snapshots, no API calls."""
    files = sorted(cache_dir().glob("odds_hist_*.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(fetch_live().head())
