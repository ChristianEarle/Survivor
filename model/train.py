"""Single XGBoost regression on home margin. Win probability is derived as
P(margin > 0) under a normal centered on the prediction with sigma fit on
walk-forward residuals (expect ~13.2-13.8). One model only — a separate
classifier would produce spread/prob pairs that disagree with each other.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm

from common import ROOT, load_config
from model.features import FEATURE_COLS

log = logging.getLogger(__name__)

XGB_PARAMS = {
    "objective": "reg:squarederror",
    "max_depth": 4,
    "learning_rate": 0.03,
    "n_estimators": 500,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 10,
    "reg_lambda": 2.0,
    "random_state": 7,
}


@dataclass
class MarginModel:
    booster: xgb.XGBRegressor
    sigma: float
    feature_cols: list[str]
    trained_through_season: int

    def predict_margin(self, X: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(X[self.feature_cols])

    def predict_win_prob(self, X: pd.DataFrame) -> np.ndarray:
        mu = self.predict_margin(X)
        # P(home margin > 0); tiny continuity nudge for the push at 0 is ignored
        return 1.0 - norm.cdf(0.0, loc=mu, scale=self.sigma)

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        mu = self.predict_margin(X)
        return pd.DataFrame({
            "pred_margin": mu,
            "pred_spread_home": -mu,  # vegas convention
            "p_home_model": 1.0 - norm.cdf(0.0, loc=mu, scale=self.sigma),
        }, index=X.index)


def _fit_sigma(residuals: np.ndarray, bounds: tuple[float, float]) -> float:
    sigma = float(np.std(residuals, ddof=1))
    lo, hi = bounds
    if not lo <= sigma <= hi:
        log.warning("residual sigma %.2f outside expected [%s, %s]; clipping", sigma, lo, hi)
        sigma = float(np.clip(sigma, lo, hi))
    return sigma


def train_through(features: pd.DataFrame, last_train_season: int,
                  cfg: dict | None = None) -> MarginModel:
    """Fit on all seasons <= last_train_season. Sigma comes from residuals on the
    final training season (out-of-fold-ish without touching validation data)."""
    cfg = cfg or load_config()
    df = features.dropna(subset=["home_margin", "elo_diff"])
    train = df[df["season"] <= last_train_season]
    if len(train) < 500:
        raise ValueError(f"only {len(train)} training games through {last_train_season}")

    model = xgb.XGBRegressor(**XGB_PARAMS)
    inner_train = train[train["season"] < last_train_season]
    inner_val = train[train["season"] == last_train_season]
    model.fit(
        inner_train[FEATURE_COLS], inner_train["home_margin"],
        eval_set=[(inner_val[FEATURE_COLS], inner_val["home_margin"])],
        verbose=False,
    )
    resid = inner_val["home_margin"].to_numpy() - model.predict(inner_val[FEATURE_COLS])
    sigma = _fit_sigma(resid, tuple(cfg["model"]["margin_sigma_bounds"]))

    # refit on the full window with the chosen tree count
    best_n = getattr(model, "best_iteration", None)
    params = dict(XGB_PARAMS)
    if best_n:
        params["n_estimators"] = max(50, int(best_n))
    final = xgb.XGBRegressor(**params)
    final.fit(train[FEATURE_COLS], train["home_margin"], verbose=False)
    return MarginModel(final, sigma, FEATURE_COLS, last_train_season)


def walk_forward_predict(features: pd.DataFrame, first_val_season: int,
                         last_val_season: int) -> pd.DataFrame:
    """For each season S in [first, last]: train through S-1, predict S.
    Never random splits — this is the only honest accuracy estimate."""
    out = []
    for season in range(first_val_season, last_val_season + 1):
        model = train_through(features, season - 1)
        val = features[(features["season"] == season)].copy()
        if val.empty:
            continue
        preds = model.predict(val)
        val = pd.concat([val[["game_id", "season", "week", "home_team", "away_team",
                              "home_margin"]], preds], axis=1)
        val["sigma"] = model.sigma
        out.append(val)
        log.info("walk-forward season %s: %d games, sigma=%.2f", season, len(val), model.sigma)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def explain(model: MarginModel, X: pd.DataFrame) -> pd.DataFrame:
    """Per-game SHAP values (margin points per feature), indexed by game_id if
    present. Used by the disagreement report."""
    booster = model.booster.get_booster()
    dm = xgb.DMatrix(X[model.feature_cols])
    shap = booster.predict(dm, pred_contribs=True)[:, :-1]  # drop bias column
    out = pd.DataFrame(shap, columns=model.feature_cols, index=X.index)
    if "game_id" in X.columns:
        out.index = X["game_id"]
    return out


def save(model: MarginModel, name: str = "margin_model") -> None:
    d = ROOT / "models"
    d.mkdir(exist_ok=True)
    model.booster.save_model(d / f"{name}.json")
    (d / f"{name}.meta").write_text(
        f"{model.sigma}\n{model.trained_through_season}\n" + ",".join(model.feature_cols)
    )


def load(name: str = "margin_model") -> MarginModel:
    d = ROOT / "models"
    booster = xgb.XGBRegressor()
    booster.load_model(d / f"{name}.json")
    sigma_s, season_s, cols_s = (d / f"{name}.meta").read_text().splitlines()
    return MarginModel(booster, float(sigma_s), cols_s.split(","), int(season_s))
