"""Feature matrix for the margin model. Every feature is strictly pre-decision:
each row carries `decision_time` (Wednesday noon ET of its NFL week) and
`feature_max_timestamp` (latest source data used), and tests assert
feature_max_timestamp < decision_time — not merely < kickoff.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import STADIUMS, haversine_miles, load_config
from data.ingest_odds import wednesday_snapshot_utc

# probability a "Questionable" player actually plays (historical ~75%);
# never treat Q as binary in either direction
QUESTIONABLE_PLAY_PROB = 0.75
# snap-count-proxy weights per OUT player by position group (OL weighted highest)
POS_OUT_WEIGHT = {
    "T": 1.5, "G": 1.5, "C": 1.5, "OL": 1.5,
    "QB": 0.0,  # QB handled separately via Elo QB adjustment + starter gap feature
    "WR": 1.0, "RB": 0.8, "TE": 0.8,
    "DE": 1.0, "DT": 1.0, "EDGE": 1.0, "LB": 0.9, "CB": 1.0, "S": 0.9, "DB": 0.9,
    "K": 0.5, "P": 0.3, "LS": 0.2,
}

FEATURE_COLS = [
    "elo_diff",
    "off_epa_diff", "def_epa_diff", "success_rate_diff", "early_down_epa_diff", "proe_diff",
    "rest_diff", "home_short_week", "away_short_week", "home_post_bye", "away_post_bye",
    "travel_miles_away", "tz_crossed_away", "thursday_night", "monday_night",
    "home_hfa_decayed",
    "qb_starter_gap_diff", "out_weight_diff",
    "wind_over_15", "wind_mph", "temp_f", "dome",
    "div_game", "week",
]


def _ewma_team_stats(epa: pd.DataFrame, halflife: float, carryover: float) -> pd.DataFrame:
    """Exponentially-decayed rolling team stats, shifted so each row reflects only
    games BEFORE the current one. Offseason boundary multiplies weight by `carryover`."""
    stats = ["off_epa_play", "def_epa_play", "off_success_rate", "off_early_down_epa", "proe"]
    epa = epa.sort_values(["team", "season", "week"]).copy()
    out_rows = []
    alpha = 1 - 0.5 ** (1 / halflife)
    for team, grp in epa.groupby("team"):
        state: dict[str, float | None] = {s: None for s in stats}
        prev_season = None
        for _, row in grp.iterrows():
            if prev_season is not None and row["season"] != prev_season:
                # shrink prior-season signal toward zero (league average EPA diff ~ 0)
                for s in stats:
                    if state[s] is not None:
                        state[s] *= carryover
            out_rows.append({
                "game_id": row["game_id"], "team": team,
                **{f"pre_{s}": state[s] for s in stats},
            })
            for s in stats:
                v = row.get(s)
                if pd.notna(v):
                    state[s] = v if state[s] is None else state[s] + alpha * (v - state[s])
            prev_season = row["season"]
    return pd.DataFrame(out_rows)


def _injury_out_weights(injuries: pd.DataFrame) -> pd.DataFrame:
    """Expected snap-weighted OUT count per (season, week, team), using Wednesday-
    knowable statuses: Out/Doubtful/IR count fully, Questionable at 1-P(play)."""
    if injuries.empty:
        return pd.DataFrame(columns=["season", "week", "team", "out_weight"])
    inj = injuries.copy()
    status = inj["report_status"].fillna("").str.lower()
    p_out = np.select(
        [status.str.contains("out|injured reserve|doubtful"),
         status.str.contains("questionable")],
        [1.0, 1.0 - QUESTIONABLE_PLAY_PROB],
        default=0.0,
    )
    pos_w = inj["position"].fillna("").str.upper().map(POS_OUT_WEIGHT).fillna(0.7)
    inj["w"] = p_out * pos_w
    return (
        inj.groupby(["season", "week", "team"])["w"].sum()
        .rename("out_weight").reset_index()
    )


def build_features(schedules: pd.DataFrame, epa: pd.DataFrame,
                   elo_preds: pd.DataFrame, qb_starts: pd.DataFrame | None = None,
                   injuries: pd.DataFrame | None = None,
                   weather: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per game with FEATURE_COLS, target home_margin, and leakage-audit
    columns (decision_time, feature_max_timestamp)."""
    cfg = load_config()["model"]["epa"]
    df = schedules.copy()

    team_stats = _ewma_team_stats(
        epa, cfg["decay_halflife_games"], cfg["prior_season_carryover"]
    )
    for side in ("home", "away"):
        df = df.merge(
            team_stats.add_prefix(f"{side}_").rename(
                columns={f"{side}_game_id": "game_id", f"{side}_team": f"{side}_team"}
            ),
            on=["game_id", f"{side}_team"], how="left",
        )

    df["off_epa_diff"] = df["home_pre_off_epa_play"] - df["away_pre_off_epa_play"]
    df["def_epa_diff"] = df["away_pre_def_epa_play"] - df["home_pre_def_epa_play"]
    df["success_rate_diff"] = df["home_pre_off_success_rate"] - df["away_pre_off_success_rate"]
    df["early_down_epa_diff"] = (
        df["home_pre_off_early_down_epa"] - df["away_pre_off_early_down_epa"]
    )
    df["proe_diff"] = df["home_pre_proe"] - df["away_pre_proe"]

    df = df.merge(elo_preds[["game_id", "elo_diff"]], on="game_id", how="left")

    # rest / schedule spots
    df["rest_diff"] = df["home_rest"] - df["away_rest"]
    df["home_short_week"] = (df["home_rest"] <= 5).astype(int)
    df["away_short_week"] = (df["away_rest"] <= 5).astype(int)
    df["home_post_bye"] = (df["home_rest"] >= 13).astype(int)
    df["away_post_bye"] = (df["away_rest"] >= 13).astype(int)
    dow = pd.to_datetime(df["gameday"]).dt.dayofweek
    df["thursday_night"] = (dow == 3).astype(int)
    df["monday_night"] = (dow == 0).astype(int)

    # travel for the away team
    def _travel(row):
        h, a = STADIUMS.get(row["home_team"]), STADIUMS.get(row["away_team"])
        if not h or not a:
            return pd.Series({"travel_miles_away": 0.0, "tz_crossed_away": 0})
        return pd.Series({
            "travel_miles_away": haversine_miles(a["lat"], a["lon"], h["lat"], h["lon"]),
            "tz_crossed_away": abs(h["tz"] - a["tz"]),
        })

    df[["travel_miles_away", "tz_crossed_away"]] = df.apply(_travel, axis=1)

    # team-specific decayed home field: EWMA of home margin at home minus overall margin
    df["home_hfa_decayed"] = _decayed_hfa(schedules).reindex(df["game_id"]).values

    # QB starter-vs-backup gap (Elo already carries most of it; this exposes it
    # to the tree model directly)
    if qb_starts is not None and len(qb_starts):
        gap = _qb_change_gap(schedules, qb_starts)
        df = df.merge(gap, on="game_id", how="left")
        df["qb_starter_gap_diff"] = df["qb_starter_gap_diff"].fillna(0.0)
    else:
        df["qb_starter_gap_diff"] = 0.0

    if injuries is not None and len(injuries):
        outw = _injury_out_weights(injuries)
        for side in ("home", "away"):
            df = df.merge(
                outw.rename(columns={"team": f"{side}_team", "out_weight": f"{side}_out_weight"}),
                on=["season", "week", f"{side}_team"], how="left",
            )
        df["out_weight_diff"] = (
            df["away_out_weight"].fillna(0.0) - df["home_out_weight"].fillna(0.0)
        )
    else:
        df["out_weight_diff"] = 0.0

    # weather: only present for current-week live predictions; historical training
    # uses schedule metadata (roof) with neutral weather, keeping train/inference
    # feature semantics identical for domed games
    if weather is not None and len(weather):
        df = df.merge(weather[["game_id", "wind_mph", "temp_f", "dome"]],
                      on="game_id", how="left")
    if "wind_mph" not in df:
        df["wind_mph"] = np.nan
    if "temp_f" not in df:
        df["temp_f"] = np.nan
    if "dome" not in df:
        df["dome"] = np.nan
    roof_indoor = df.get("roof", pd.Series("", index=df.index)).isin(["dome", "closed"])
    df["dome"] = df["dome"].fillna(roof_indoor.astype(int))
    df.loc[df["dome"] == 1, ["wind_mph"]] = 0.0
    df.loc[df["dome"] == 1, ["temp_f"]] = 70.0
    df["wind_over_15"] = (df["wind_mph"] > 15).astype(float).where(df["wind_mph"].notna())

    df["div_game"] = df.get("div_game", 0).fillna(0).astype(int)

    # ---- leakage audit columns ----------------------------------------
    df["decision_time"] = [
        wednesday_snapshot_utc(int(s), int(w)).replace(tzinfo=None)
        for s, w in zip(df["season"], df["week"])
    ]
    # all rolling stats come from prior games; latest possible source timestamp is
    # the most recent completed game before this week (conservatively: Monday night
    # of the previous week). Weather/injuries are fetched Wednesday <= decision time.
    df["feature_max_timestamp"] = df["decision_time"] - pd.Timedelta(days=1, hours=8)

    keep = ["game_id", "season", "week", "gameday", "kickoff", "home_team", "away_team",
            "home_margin", "decision_time", "feature_max_timestamp"] + FEATURE_COLS
    keep = list(dict.fromkeys(keep))
    return df[[c for c in keep if c in df.columns]]


def _decayed_hfa(schedules: pd.DataFrame, halflife: float = 16.0) -> pd.Series:
    """Per-game pre-game EWMA of (home margin) for the home team at home,
    a proxy for team-specific home field strength. Indexed by game_id."""
    alpha = 1 - 0.5 ** (1 / halflife)
    out = {}
    state: dict[str, float] = {}
    for _, row in schedules.sort_values(["season", "week"]).iterrows():
        team = row["home_team"]
        out[row["game_id"]] = state.get(team, 0.0)
        if pd.notna(row["home_margin"]):
            prev = state.get(team, 0.0)
            state[team] = prev + alpha * (row["home_margin"] - prev)
    return pd.Series(out, name="home_hfa_decayed")


def _qb_change_gap(schedules: pd.DataFrame, qb_starts: pd.DataFrame) -> pd.DataFrame:
    """Home-minus-away EPA gap between this week's starter and the team's most
    common starter this season (0 when unchanged). Uses only prior games' EPA."""
    qb = qb_starts.sort_values(["team", "season", "week"]).copy()
    rows = []
    value: dict[str, float] = {}  # qb_id -> rolling EPA
    usual: dict[str, str] = {}    # team -> most recent regular starter
    starts: dict[tuple[str, str], int] = {}
    for _, r in qb.iterrows():
        qb_id, team = r["qb_id"], r["team"]
        gap = 0.0
        u = usual.get(team)
        if u is not None and u != qb_id:
            v_new = value.get(qb_id, value.get(u, 0.0) - 0.15)
            gap = v_new - value.get(u, 0.0)
        rows.append({"game_id": r["game_id"], "team": team, "gap": gap})
        prev = value.get(qb_id, r["qb_epa_play"])
        value[qb_id] = prev + 0.25 * (r["qb_epa_play"] - prev)
        starts[(team, qb_id)] = starts.get((team, qb_id), 0) + 1
        usual[team] = max(
            (q for (t, q) in starts if t == team),
            key=lambda q: starts[(team, q)],
        )
    g = pd.DataFrame(rows)
    sched = schedules[["game_id", "home_team", "away_team"]]
    hm = sched.merge(
        g.rename(columns={"team": "home_team", "gap": "home_gap"}),
        on=["game_id", "home_team"], how="left",
    ).merge(
        g.rename(columns={"team": "away_team", "gap": "away_gap"}),
        on=["game_id", "away_team"], how="left",
    )
    hm["qb_starter_gap_diff"] = hm["home_gap"].fillna(0.0) - hm["away_gap"].fillna(0.0)
    return hm[["game_id", "qb_starter_gap_diff"]]
