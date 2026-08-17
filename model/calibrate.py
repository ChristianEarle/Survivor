"""Isotonic calibration of model win probabilities + honest scoring metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


def fit_isotonic(p_raw: np.ndarray, outcome: np.ndarray) -> IsotonicRegression:
    """Fit on held-out (walk-forward) predictions only — calibrating on training
    predictions just memorizes overfit confidence."""
    mask = ~(np.isnan(p_raw) | np.isnan(outcome))
    iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
    iso.fit(p_raw[mask], outcome[mask])
    return iso


def log_loss(p: np.ndarray, y: np.ndarray, eps: float = 1e-6) -> float:
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    y = np.asarray(y, dtype=float)
    return float(-np.nanmean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.nanmean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def calibration_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Reliability table: predicted vs empirical win rate per bin."""
    df = pd.DataFrame({"p": p, "y": y}).dropna()
    df["bin"] = pd.cut(df["p"], np.linspace(0, 1, bins + 1), include_lowest=True)
    out = df.groupby("bin", observed=True).agg(
        n=("y", "size"), p_mean=("p", "mean"), y_rate=("y", "mean")
    ).reset_index()
    out["gap"] = out["y_rate"] - out["p_mean"]
    return out


def score_report(p: np.ndarray, y: np.ndarray, label: str = "") -> dict:
    return {
        "label": label,
        "n": int(np.sum(~np.isnan(np.asarray(p, float)))),
        "log_loss": log_loss(p, y),
        "brier": brier(p, y),
    }
