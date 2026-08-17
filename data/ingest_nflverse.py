"""nflverse ingestion: schedules/results (with historical closing lines back to 1999),
play-by-play EPA aggregates, and weekly injury reports. Everything caches to parquet.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from common import cache_dir, load_config, normalize_team

log = logging.getLogger(__name__)


def _cached(name: str, seasons: list[int], loader, refresh: bool = False) -> pd.DataFrame:
    """Load per-season frames, keeping completed seasons cached forever and
    refreshing only the in-progress season (or everything when refresh=True)."""
    cfg = load_config()
    current = cfg["season"]
    frames = []
    for season in seasons:
        path = cache_dir() / f"{name}_{season}.parquet"
        if path.exists() and not refresh and season != current:
            frames.append(pd.read_parquet(path))
            continue
        df = loader(season)
        if df is not None and len(df):
            df.to_parquet(path, index=False)
            frames.append(df)
        elif path.exists():
            frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_schedules(seasons: list[int], refresh: bool = False) -> pd.DataFrame:
    """Game schedule + results + nflverse closing spread/moneyline (back to 1999).

    Output columns include: game_id, season, week, gameday, gametime, home_team,
    away_team, home_score, away_score, home_margin, spread_line (home perspective,
    negative = home favored in vegas convention; nflverse stores home-positive),
    home_moneyline, away_moneyline, home_rest, away_rest, div_game, roof, surface.
    """
    import nfl_data_py as nfl

    def _load(season: int) -> pd.DataFrame:
        df = nfl.import_schedules([season])
        return df

    df = _cached("schedules", seasons, _load, refresh)
    if df.empty:
        return df
    df = df[df["game_type"] == "REG"].copy()
    for col in ("home_team", "away_team"):
        df[col] = df[col].map(normalize_team)
    df["home_margin"] = df["home_score"] - df["away_score"]
    df["kickoff"] = pd.to_datetime(
        df["gameday"] + " " + df["gametime"].fillna("13:00"), errors="coerce"
    )
    return df


def load_pbp_epa(seasons: list[int], refresh: bool = False) -> pd.DataFrame:
    """Per team-game offensive/defensive EPA aggregates from play-by-play.

    One row per (game_id, team) with: off_epa_play, def_epa_play, off_success_rate,
    off_early_down_epa, off_pass_rate, proe (pass rate over expected), plus kickoff
    timestamp so downstream features can prove they only use pre-decision games.
    """
    import nfl_data_py as nfl

    cols = [
        "game_id", "season", "week", "posteam", "defteam", "epa", "success",
        "down", "pass", "rush", "xpass", "game_date",
    ]

    def _load(season: int) -> pd.DataFrame:
        pbp = nfl.import_pbp_data([season], downcast=True, cache=False)
        pbp = pbp[(pbp["pass"] == 1) | (pbp["rush"] == 1)]
        pbp = pbp[[c for c in cols if c in pbp.columns]].copy()

        g = pbp.groupby(["game_id", "season", "week", "posteam"])
        off = g.agg(
            off_epa_play=("epa", "mean"),
            off_success_rate=("success", "mean"),
            off_pass_rate=("pass", "mean"),
            n_plays=("epa", "size"),
            game_date=("game_date", "first"),
        ).reset_index().rename(columns={"posteam": "team"})

        early = pbp[pbp["down"].isin([1, 2])].groupby(["game_id", "posteam"])["epa"].mean()
        off = off.merge(
            early.rename("off_early_down_epa").reset_index().rename(columns={"posteam": "team"}),
            on=["game_id", "team"], how="left",
        )
        if "xpass" in pbp.columns:
            proe = (
                pbp.dropna(subset=["xpass"])
                .assign(proe=lambda d: d["pass"] - d["xpass"])
                .groupby(["game_id", "posteam"])["proe"].mean()
            )
            off = off.merge(
                proe.reset_index().rename(columns={"posteam": "team"}),
                on=["game_id", "team"], how="left",
            )
        else:
            off["proe"] = 0.0

        dg = pbp.groupby(["game_id", "defteam"])
        deff = dg.agg(def_epa_play=("epa", "mean")).reset_index().rename(
            columns={"defteam": "team"}
        )
        out = off.merge(deff, on=["game_id", "team"], how="left")
        out["team"] = out["team"].map(normalize_team)
        return out

    return _cached("team_game_epa", seasons, _load, refresh)


def load_injuries(seasons: list[int], refresh: bool = False) -> pd.DataFrame:
    """Weekly injury reports. CAUTION: historical rows reflect the final Friday/game
    status, not what was knowable Tuesday. The features layer must treat report_status
    as of Wednesday and 'Questionable' as ~75% play probability, never a binary.
    """
    import nfl_data_py as nfl

    def _load(season: int) -> pd.DataFrame:
        try:
            df = nfl.import_injuries([season])
        except Exception as e:  # injuries only exist from 2009+
            log.warning("no injury data for %s: %s", season, e)
            return pd.DataFrame()
        keep = [c for c in (
            "season", "week", "team", "position", "full_name",
            "report_status", "practice_status", "date_modified",
        ) if c in df.columns]
        df = df[keep].copy()
        df["team"] = df["team"].map(normalize_team)
        return df

    return _cached("injuries", seasons, _load, refresh)


def load_qb_starts(seasons: list[int], refresh: bool = False) -> pd.DataFrame:
    """Per team-game starting QB and their rolling EPA/play value, for the Elo QB
    adjustment and the starter-vs-backup gap feature."""
    import nfl_data_py as nfl

    def _load(season: int) -> pd.DataFrame:
        pbp = nfl.import_pbp_data([season], downcast=True, cache=False)
        drop = pbp[(pbp["pass"] == 1) & pbp["passer_player_id"].notna()]
        qb_game = drop.groupby(
            ["game_id", "season", "week", "posteam", "passer_player_id", "passer_player_name"]
        ).agg(qb_epa_play=("epa", "mean"), dropbacks=("epa", "size")).reset_index()
        # starter = QB with most dropbacks in the game
        qb_game = qb_game.sort_values("dropbacks", ascending=False).drop_duplicates(
            ["game_id", "posteam"]
        )
        qb_game = qb_game.rename(
            columns={"posteam": "team", "passer_player_id": "qb_id",
                     "passer_player_name": "qb_name"}
        )
        qb_game["team"] = qb_game["team"].map(normalize_team)
        return qb_game

    return _cached("qb_starts", seasons, _load, refresh)


def main(refresh: bool = False) -> None:
    cfg = load_config()
    seasons = list(range(cfg["model"]["train_start_season"], cfg["season"] + 1))
    logging.basicConfig(level=logging.INFO)
    sched = load_schedules(seasons, refresh)
    log.info("schedules: %d games", len(sched))
    epa = load_pbp_epa(seasons, refresh)
    log.info("team-game EPA rows: %d", len(epa))
    inj = load_injuries(seasons, refresh)
    log.info("injury rows: %d", len(inj))
    qb = load_qb_starts(seasons, refresh)
    log.info("qb start rows: %d", len(qb))


if __name__ == "__main__":
    main()
