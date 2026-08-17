"""FiveThirtyEight-style Elo with QB adjustment.

The baseline that never gets deleted: K≈20, ~48 Elo pts of home field, rest/bye
adjustment, offseason regression to the mean, margin-of-victory multiplier, and a
QB adjustment driven by rolling EPA/play of the starter vs. the team's baseline
(a backup QB is worth roughly 4-7 points of spread — the single highest-leverage
adjustment in the model).

elo_diff / 25 ≈ point spread; win prob via the standard logistic.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from common import load_config

MEAN_ELO = 1505.0

# EPA/play -> Elo points for the QB adjustment. A full-season elite starter runs
# ~+0.2 EPA/play above a replacement backup; at 25 Elo/pt of spread and ~5 pts of
# spread for that gap, 0.2 EPA/play ~ 125 Elo -> 625 Elo per unit EPA/play.
EPA_TO_ELO = 625.0
QB_ROLL_GAMES = 12


@dataclass
class EloState:
    ratings: dict[str, float] = field(default_factory=dict)
    # rolling QB value by qb_id, and each team's current starter
    qb_value: dict[str, float] = field(default_factory=dict)
    qb_games: dict[str, int] = field(default_factory=dict)
    team_starter: dict[str, str] = field(default_factory=dict)
    last_game_date: dict[str, pd.Timestamp] = field(default_factory=dict)

    def rating(self, team: str) -> float:
        return self.ratings.get(team, MEAN_ELO)


def win_prob_from_elo(elo_diff: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))


def mov_multiplier(margin: float, elo_diff_winner: float) -> float:
    """538 margin-of-victory multiplier: dampens blowouts by favorites."""
    return math.log(abs(margin) + 1) * 2.2 / (elo_diff_winner * 0.001 + 2.2)


class EloModel:
    def __init__(self, cfg: dict | None = None):
        e = (cfg or load_config())["model"]["elo"]
        self.k = e["k"]
        self.hfa = e["home_field"]
        self.preseason_regression = e["preseason_regression"]
        self.rest_per_day = e["rest_per_day"]
        self.elo_to_spread = e["elo_to_spread"]
        self.state = EloState()
        self._season: int | None = None

    # ---- QB adjustment -------------------------------------------------
    def qb_adjustment(self, team: str, qb_id: str | None) -> float:
        """Elo points to add when `qb_id` starts instead of the team's usual starter.
        Zero when the starter is unchanged or either QB is unknown."""
        if qb_id is None:
            return 0.0
        usual = self.state.team_starter.get(team)
        if usual is None or usual == qb_id:
            return 0.0
        v_new = self.state.qb_value.get(qb_id)
        v_usual = self.state.qb_value.get(usual)
        if v_usual is None:
            return 0.0
        if v_new is None:
            # never-seen backup: assume replacement level, ~0.15 EPA/play below avg starter
            v_new = v_usual - 0.15
        # cap at +-7 pts of spread worth of Elo
        cap = 7.0 * self.elo_to_spread
        return max(-cap, min(cap, (v_new - v_usual) * EPA_TO_ELO))

    def _update_qb(self, team: str, qb_id: str | None, qb_epa: float | None) -> None:
        if qb_id is None:
            return
        self.state.team_starter[team] = qb_id
        if qb_epa is None or pd.isna(qb_epa):
            return
        n = self.state.qb_games.get(qb_id, 0)
        prev = self.state.qb_value.get(qb_id, qb_epa)
        alpha = 2.0 / (min(n, QB_ROLL_GAMES) + 2.0)  # EMA over ~QB_ROLL_GAMES starts
        self.state.qb_value[qb_id] = prev + alpha * (qb_epa - prev)
        self.state.qb_games[qb_id] = n + 1

    # ---- season boundary ----------------------------------------------
    def _maybe_new_season(self, season: int) -> None:
        if self._season is not None and season != self._season:
            for t in self.state.ratings:
                r = self.state.ratings[t]
                self.state.ratings[t] = r + self.preseason_regression * (MEAN_ELO - r)
        self._season = season

    # ---- prediction ----------------------------------------------------
    def pregame_elo_diff(self, home: str, away: str, game_date: pd.Timestamp | None = None,
                         home_qb: str | None = None, away_qb: str | None = None,
                         neutral: bool = False) -> float:
        diff = self.state.rating(home) - self.state.rating(away)
        if not neutral:
            diff += self.hfa
        if game_date is not None:
            diff += self._rest_adjustment(home, away, game_date)
        diff += self.qb_adjustment(home, home_qb) - self.qb_adjustment(away, away_qb)
        return diff

    def _rest_adjustment(self, home: str, away: str, game_date: pd.Timestamp) -> float:
        def rest_days(team: str) -> float:
            last = self.state.last_game_date.get(team)
            return min((pd.Timestamp(game_date) - last).days, 14) if last is not None else 7

        return self.rest_per_day * (rest_days(home) - rest_days(away))

    def predict(self, home: str, away: str, **kw) -> dict:
        diff = self.pregame_elo_diff(home, away, **kw)
        return {
            "elo_diff": diff,
            "p_home": win_prob_from_elo(diff),
            "spread_home": -diff / self.elo_to_spread,  # vegas convention: negative = home favored
        }

    # ---- updating ------------------------------------------------------
    def update_game(self, row: pd.Series) -> dict:
        """Process one completed game (chronological order required).
        Returns the pregame prediction so callers can log walk-forward accuracy."""
        self._maybe_new_season(int(row["season"]))
        home, away = row["home_team"], row["away_team"]
        game_date = pd.Timestamp(row["gameday"])
        pred = self.predict(
            home, away, game_date=game_date,
            home_qb=row.get("home_qb_id"), away_qb=row.get("away_qb_id"),
        )
        margin = row["home_margin"]
        if pd.isna(margin):
            return pred

        expected = pred["p_home"]
        actual = 1.0 if margin > 0 else (0.5 if margin == 0 else 0.0)
        winner_diff = pred["elo_diff"] if margin > 0 else -pred["elo_diff"]
        mult = mov_multiplier(margin, winner_diff) if margin != 0 else 1.0
        delta = self.k * mult * (actual - expected)
        self.state.ratings[home] = self.state.rating(home) + delta
        self.state.ratings[away] = self.state.rating(away) - delta

        self.state.last_game_date[home] = game_date
        self.state.last_game_date[away] = game_date
        self._update_qb(home, row.get("home_qb_id"), row.get("home_qb_epa"))
        self._update_qb(away, row.get("away_qb_id"), row.get("away_qb_epa"))
        return pred


def run_elo(schedules: pd.DataFrame, qb_starts: pd.DataFrame | None = None,
            cfg: dict | None = None) -> tuple[pd.DataFrame, EloModel]:
    """Replay history chronologically, returning per-game pregame Elo predictions
    (walk-forward: each prediction uses only earlier games) and the final model."""
    df = schedules.sort_values(["season", "week", "gameday"]).copy()
    if qb_starts is not None and len(qb_starts):
        qb = qb_starts[["game_id", "team", "qb_id", "qb_epa_play"]]
        for side in ("home", "away"):
            df = df.merge(
                qb.rename(columns={
                    "team": f"{side}_team", "qb_id": f"{side}_qb_id",
                    "qb_epa_play": f"{side}_qb_epa",
                }),
                on=["game_id", f"{side}_team"], how="left",
            )
    model = EloModel(cfg)
    preds = []
    for _, row in df.iterrows():
        pred = model.update_game(row)
        preds.append({
            "game_id": row["game_id"], "season": row["season"], "week": row["week"],
            "elo_diff": pred["elo_diff"], "p_home_elo": pred["p_home"],
            "spread_home_elo": pred["spread_home"],
        })
    return pd.DataFrame(preds), model
