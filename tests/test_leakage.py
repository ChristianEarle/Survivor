"""The guardrail the spec demands: every feature must be knowable strictly before
the DECISION time (Wednesday noon ET of the pick week), not merely before kickoff.
"""
import numpy as np
import pandas as pd
import pytest

from data.ingest_odds import wednesday_snapshot_utc
from model.features import QUESTIONABLE_PLAY_PROB, build_features


def toy_inputs():
    games = []
    epa_rows = []
    gid = 0
    for season in (2023, 2024):
        for week in range(1, 6):
            for home, away in [("KC", "DEN"), ("BUF", "MIA")]:
                gid += 1
                day = pd.Timestamp(f"{season}-09-01") + pd.Timedelta(weeks=week)
                games.append({
                    "game_id": f"g{gid}", "season": season, "week": week,
                    "gameday": str(day.date()), "kickoff": day + pd.Timedelta(hours=13),
                    "home_team": home, "away_team": away,
                    "home_score": 24, "away_score": 17, "home_margin": 7,
                    "home_rest": 7, "away_rest": 7, "div_game": 1, "roof": "outdoor",
                })
                for team, sign in ((home, 1), (away, -1)):
                    epa_rows.append({
                        "game_id": f"g{gid}", "season": season, "week": week,
                        "team": team, "off_epa_play": 0.05 * sign,
                        "def_epa_play": -0.02 * sign, "off_success_rate": 0.45,
                        "off_early_down_epa": 0.03 * sign, "proe": 0.01,
                    })
    sched = pd.DataFrame(games)
    epa = pd.DataFrame(epa_rows)
    elo = pd.DataFrame({"game_id": sched["game_id"], "elo_diff": 50.0})
    return sched, epa, elo


def test_feature_timestamps_before_decision_time():
    sched, epa, elo = toy_inputs()
    feats = build_features(sched, epa, elo)
    assert (feats["feature_max_timestamp"] < feats["decision_time"]).all(), \
        "leakage: a feature uses data at/after the Wednesday decision time"


def test_decision_time_is_wednesday():
    snap = wednesday_snapshot_utc(2025, 1)
    assert snap.weekday() == 2  # Wednesday
    snap18 = wednesday_snapshot_utc(2025, 18)
    assert snap18.weekday() == 2
    assert (snap18 - snap).days == 17 * 7


def test_rolling_stats_exclude_current_game():
    """A team's feature row for game N must not include game N's own EPA."""
    sched, epa, elo = toy_inputs()
    feats = build_features(sched, epa, elo)
    first = feats[(feats["season"] == 2023) & (feats["week"] == 1)]
    # week 1 of the first season: no prior games, rolling EPA must be missing
    assert first["off_epa_diff"].isna().all()
    # week 2 must exist and equal the week-1 value exactly (one game seen)
    wk2 = feats[(feats["season"] == 2023) & (feats["week"] == 2)]
    assert wk2["off_epa_diff"].notna().all()
    assert wk2["off_epa_diff"].iloc[0] == pytest.approx(0.10)  # 0.05 - (-0.05)


def test_questionable_is_probabilistic():
    assert 0.5 < QUESTIONABLE_PLAY_PROB < 1.0


def test_injury_out_weights_wednesday_semantics():
    from model.features import _injury_out_weights

    inj = pd.DataFrame([
        {"season": 2024, "week": 3, "team": "KC", "position": "T",
         "report_status": "Out"},
        {"season": 2024, "week": 3, "team": "KC", "position": "WR",
         "report_status": "Questionable"},
    ])
    w = _injury_out_weights(inj)
    val = w.loc[(w["team"] == "KC"), "out_weight"].iloc[0]
    # OL out counts 1.5; questionable WR counts (1 - 0.75) * 1.0
    assert val == pytest.approx(1.5 + 0.25)
