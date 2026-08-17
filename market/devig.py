"""De-vig moneylines into fair win probabilities.

Power method: solve for k such that p_home^k + p_away^k = 1, where p are the
raw implied probabilities. Unlike proportional normalization, this correctly
strips more vig from longshots (favorite-longshot bias), which matters for
survivor pools built entirely on heavy favorites.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq


def american_to_prob(odds: float) -> float:
    """Raw implied probability (vig included) from American odds."""
    odds = float(odds)
    if odds < 0:
        return -odds / (-odds + 100.0)
    return 100.0 / (odds + 100.0)


def devig_power(p_home_raw: float, p_away_raw: float) -> tuple[float, float]:
    """Power-method devig for a two-way market. Returns (p_home, p_away), sum=1."""
    if not (0 < p_home_raw < 1 and 0 < p_away_raw < 1):
        raise ValueError(f"raw probs out of range: {p_home_raw}, {p_away_raw}")
    overround = p_home_raw + p_away_raw
    if abs(overround - 1.0) < 1e-9:
        return p_home_raw, p_away_raw

    def f(k: float) -> float:
        return p_home_raw**k + p_away_raw**k - 1.0

    # overround > 1 needs k > 1; sub-1 books (rare) need k < 1
    k = brentq(f, 0.25, 8.0)
    return p_home_raw**k, p_away_raw**k


def devig_moneylines(home_ml: float, away_ml: float) -> tuple[float, float]:
    return devig_power(american_to_prob(home_ml), american_to_prob(away_ml))


def consensus(odds_rows: pd.DataFrame, min_books: int = 5) -> pd.DataFrame:
    """Median de-vigged home win prob + median spread across books.

    Input: one row per (game, book) with home_ml/away_ml/home_spread columns
    (the shape produced by data.ingest_odds). Output: one row per game with
    p_home_market, home_spread_market, n_books.
    """
    rows = []
    for keys, grp in odds_rows.groupby(["home_team", "away_team", "commence_time"]):
        home, away, commence = keys
        probs = []
        for _, r in grp.iterrows():
            if pd.notna(r.get("home_ml")) and pd.notna(r.get("away_ml")):
                try:
                    p_h, _ = devig_moneylines(r["home_ml"], r["away_ml"])
                    probs.append(p_h)
                except ValueError:
                    continue
        spreads = grp["home_spread"].dropna() if "home_spread" in grp else pd.Series(dtype=float)
        n_books = len(probs)
        if n_books == 0:
            continue
        rows.append({
            "home_team": home,
            "away_team": away,
            "commence_time": commence,
            "p_home_market": float(np.median(probs)),
            "home_spread_market": float(spreads.median()) if len(spreads) else np.nan,
            "n_books": n_books,
            "thin_market": n_books < min_books,
        })
    return pd.DataFrame(rows)
