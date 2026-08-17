"""Blend model and market probabilities; produce the weekly disagreement report."""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import load_config


def blend_probs(p_model: np.ndarray, p_market: np.ndarray, w: float | None = None) -> np.ndarray:
    """p_blend = w * p_market + (1-w) * p_model. Market prob missing -> model only."""
    if w is None:
        w = load_config()["blend"]["market_weight"]
    p_model = np.asarray(p_model, dtype=float)
    p_market = np.asarray(p_market, dtype=float)
    out = w * p_market + (1 - w) * p_model
    return np.where(np.isnan(p_market), p_model, out)


def fit_blend_weight(p_model: np.ndarray, p_market: np.ndarray, outcome: np.ndarray,
                     seasons: np.ndarray | None = None) -> dict:
    """Grid-fit w on log loss. Requires >= 3 distinct seasons of data to guard
    against overfitting w on small samples; reports per-season best-w spread."""
    mask = ~(np.isnan(p_model) | np.isnan(p_market) | np.isnan(outcome))
    p_model, p_market, outcome = p_model[mask], p_market[mask], outcome[mask]
    if seasons is not None:
        seasons = np.asarray(seasons)[mask]
        if len(np.unique(seasons)) < 3:
            raise ValueError(
                f"blend weight needs >=3 seasons of backtest data, got "
                f"{len(np.unique(seasons))} — keep the config prior"
            )
    grid = np.round(np.arange(0.0, 1.0001, 0.05), 2)
    eps = 1e-6

    def ll(p: np.ndarray) -> float:
        p = np.clip(p, eps, 1 - eps)
        return float(-np.mean(outcome * np.log(p) + (1 - outcome) * np.log(1 - p)))

    losses = {w: ll(w * p_market + (1 - w) * p_model) for w in grid}
    best_w = min(losses, key=losses.get)
    per_season = {}
    if seasons is not None:
        for s in np.unique(seasons):
            m = seasons == s
            sl = {w: ll_masked(p_model[m], p_market[m], outcome[m], w) for w in grid}
            per_season[int(s)] = min(sl, key=sl.get)
    return {
        "best_w": float(best_w),
        "log_loss_at_best": losses[best_w],
        "log_loss_market_only": losses[1.0],
        "log_loss_model_only": losses[0.0],
        "per_season_best_w": per_season,
        "n_games": int(len(outcome)),
    }


def ll_masked(pm: np.ndarray, pk: np.ndarray, y: np.ndarray, w: float) -> float:
    eps = 1e-6
    p = np.clip(w * pk + (1 - w) * pm, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def disagreement_report(games: pd.DataFrame, top_n: int = 10,
                        shap_values: pd.DataFrame | None = None) -> pd.DataFrame:
    """Games ranked by |p_model - p_market|. These are exactly the games to
    investigate manually before trusting either number — the model may know
    something (wind, backup QB) or may be missing something (late injury news).

    If per-game SHAP values are provided (from model.train.explain), the top-3
    features driving the model's number are attached for each flagged game.
    """
    df = games.copy()
    df["disagreement"] = (df["p_home_model"] - df["p_home_market"]).abs()
    df = df.sort_values("disagreement", ascending=False).head(top_n)
    if shap_values is not None:
        tops = []
        for gid in df["game_id"]:
            if gid in shap_values.index:
                row = shap_values.loc[gid].abs().sort_values(ascending=False).head(3)
                tops.append(", ".join(f"{k} ({shap_values.loc[gid, k]:+.2f})" for k in row.index))
            else:
                tops.append("")
        df["top_shap_features"] = tops
    cols = ["game_id", "home_team", "away_team", "p_home_model", "p_home_market",
            "disagreement"]
    if "top_shap_features" in df:
        cols.append("top_shap_features")
    return df[[c for c in cols if c in df.columns]]
