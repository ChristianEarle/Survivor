"""Walk-forward backtest: model vs de-vigged market lines.

Benchmarks (in order of honesty):
- vs closing lines (nflverse pre-2020, Odds API multi-book consensus 2020+):
  expect the market to win overall. Report the subsets where the model competes
  (backup QB games, high wind, early-week).
- vs Wednesday decision-time lines (Odds API historical snapshots): the number
  that actually matters for survivor picks.
- line movement: does model-vs-opener disagreement predict the direction of the
  opener->close move? Beating openers is achievable; beating closers rarely is.

Every row is tagged odds_source in {"oddsapi", "nflverse"}.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from market.compare import fit_blend_weight
from market.devig import consensus, devig_moneylines
from model.calibrate import calibration_table, log_loss, score_report

log = logging.getLogger(__name__)


def market_probs_from_schedules(schedules: pd.DataFrame) -> pd.DataFrame:
    """Closing-line market probs. nflverse carries a single closing moneyline
    (back to 1999); de-vig it. Rows without moneylines fall back to the spread
    via the standard normal approximation."""
    df = schedules[["game_id", "season", "week", "home_moneyline", "away_moneyline",
                    "spread_line"]].copy()

    def _prob(row):
        if pd.notna(row["home_moneyline"]) and pd.notna(row["away_moneyline"]):
            try:
                return devig_moneylines(row["home_moneyline"], row["away_moneyline"])[0]
            except (ValueError, ZeroDivisionError):
                pass
        if pd.notna(row["spread_line"]):
            from scipy.stats import norm
            # nflverse spread_line is home-positive (home favored => positive)
            return float(1.0 - norm.cdf(0.0, loc=row["spread_line"], scale=13.5))
        return np.nan

    df["p_home_market"] = df.apply(_prob, axis=1)
    df["odds_source"] = "nflverse"
    return df[["game_id", "season", "week", "p_home_market", "odds_source"]]


def market_probs_from_snapshots(snapshots: pd.DataFrame,
                                schedules: pd.DataFrame) -> pd.DataFrame:
    """Wednesday decision-time market probs from cached Odds API snapshots,
    matched to schedule game_ids by (season, week, home, away)."""
    if snapshots.empty:
        return pd.DataFrame(columns=["game_id", "season", "week", "p_home_market",
                                     "odds_source"])
    cons_frames = []
    for (season, week), grp in snapshots.groupby(["season", "week"]):
        c = consensus(grp)
        c["season"], c["week"] = season, week
        cons_frames.append(c)
    cons = pd.concat(cons_frames, ignore_index=True)
    merged = cons.merge(
        schedules[["game_id", "season", "week", "home_team", "away_team"]],
        on=["season", "week", "home_team", "away_team"], how="inner",
    )
    merged["odds_source"] = "oddsapi"
    return merged[["game_id", "season", "week", "p_home_market", "odds_source"]]


def hybrid_market_probs(schedules: pd.DataFrame,
                        snapshots: pd.DataFrame | None = None) -> pd.DataFrame:
    """Odds API consensus where cached (2020+ Wednesday snapshots), nflverse
    closing lines everywhere else."""
    nfl = market_probs_from_schedules(schedules)
    if snapshots is None or snapshots.empty:
        return nfl
    oa = market_probs_from_snapshots(snapshots, schedules)
    keep_nfl = nfl[~nfl["game_id"].isin(oa["game_id"])]
    return pd.concat([oa, keep_nfl], ignore_index=True)


def run_backtest(walk_forward_preds: pd.DataFrame, features: pd.DataFrame,
                 market: pd.DataFrame) -> dict:
    """Score model vs market on identical games; fit the blend weight; slice the
    subsets where a from-scratch model could plausibly have an edge."""
    df = walk_forward_preds.merge(
        market[["game_id", "p_home_market", "odds_source"]], on="game_id", how="left"
    )
    fcols = [c for c in ("wind_over_15", "qb_starter_gap_diff", "week") if c in features]
    df = df.merge(features[["game_id"] + fcols], on="game_id", how="left")
    df["home_win"] = (df["home_margin"] > 0).astype(float)
    df.loc[df["home_margin"] == 0, "home_win"] = 0.5
    scored = df.dropna(subset=["p_home_model", "home_win"])

    report: dict = {"overall": [], "subsets": {}, "spread_mae": None, "blend": None,
                    "calibration": None}
    report["overall"].append(score_report(scored["p_home_model"], scored["home_win"], "model"))
    with_mkt = scored.dropna(subset=["p_home_market"])
    report["overall"].append(
        score_report(with_mkt["p_home_market"], with_mkt["home_win"], "market")
    )
    report["overall"].append(
        score_report(with_mkt["p_home_model"], with_mkt["home_win"], "model_on_market_games")
    )

    if "pred_margin" in scored:
        report["spread_mae"] = float(
            (scored["pred_margin"] - scored["home_margin"]).abs().mean()
        )

    try:
        report["blend"] = fit_blend_weight(
            with_mkt["p_home_model"].to_numpy(), with_mkt["p_home_market"].to_numpy(),
            with_mkt["home_win"].to_numpy(), with_mkt["season"].to_numpy(),
        )
    except ValueError as e:
        report["blend"] = {"error": str(e)}

    report["calibration"] = calibration_table(
        scored["p_home_model"].to_numpy(), scored["home_win"].to_numpy()
    )

    # subsets where the market can be slow
    subsets = {
        "backup_qb": with_mkt[with_mkt.get("qb_starter_gap_diff", 0).abs() > 0.05],
        "high_wind": with_mkt[with_mkt.get("wind_over_15", 0) == 1],
        "early_season": with_mkt[with_mkt["week"] <= 4],
    }
    for name, sub in subsets.items():
        if len(sub) >= 30:
            report["subsets"][name] = {
                "n": len(sub),
                "model_ll": log_loss(sub["p_home_model"], sub["home_win"]),
                "market_ll": log_loss(sub["p_home_market"], sub["home_win"]),
            }
    report["by_source"] = {
        src: {
            "n": len(g),
            "model_ll": log_loss(g["p_home_model"], g["home_win"]),
            "market_ll": log_loss(g["p_home_market"], g["home_win"]),
        }
        for src, g in with_mkt.groupby("odds_source")
    }
    return report


def line_movement_test(openers: pd.DataFrame, closers: pd.DataFrame,
                       model_preds: pd.DataFrame) -> dict:
    """Did model disagreement with the opener predict the opener->close move?

    openers/closers: game_id, p_home_market. model_preds: game_id, p_home_model.
    Reports directional hit rate and its 95% CI half-width; > 52-53% sustained is
    real signal, ~50% means the model adds nothing the market doesn't learn."""
    df = (
        openers.rename(columns={"p_home_market": "p_open"})
        .merge(closers.rename(columns={"p_home_market": "p_close"}), on="game_id")
        .merge(model_preds[["game_id", "p_home_model"]], on="game_id")
        .dropna()
    )
    df["model_vs_open"] = df["p_home_model"] - df["p_open"]
    df["move"] = df["p_close"] - df["p_open"]
    active = df[(df["model_vs_open"].abs() > 0.02) & (df["move"].abs() > 1e-4)]
    if active.empty:
        return {"n": 0, "hit_rate": np.nan}
    hits = (np.sign(active["model_vs_open"]) == np.sign(active["move"])).mean()
    return {
        "n": int(len(active)),
        "hit_rate": float(hits),
        "ci95_half_width": float(1.96 * np.sqrt(hits * (1 - hits) / len(active))),
    }


def format_report(report: dict) -> str:
    lines = ["=== Backtest: model vs market ==="]
    for s in report["overall"]:
        lines.append(f"{s['label']:>22}: n={s['n']:>5}  log_loss={s['log_loss']:.4f}  "
                     f"brier={s['brier']:.4f}")
    if report.get("spread_mae") is not None:
        lines.append(f"{'spread MAE':>22}: {report['spread_mae']:.2f} pts")
    b = report.get("blend") or {}
    if "best_w" in b:
        lines.append(
            f"{'blend weight':>22}: w={b['best_w']:.2f}  "
            f"ll(blend)={b['log_loss_at_best']:.4f}  ll(market)={b['log_loss_market_only']:.4f}"
        )
        lines.append(f"{'per-season best w':>22}: {b['per_season_best_w']}")
    elif "error" in b:
        lines.append(f"{'blend weight':>22}: {b['error']}")
    for name, s in report.get("subsets", {}).items():
        edge = s["market_ll"] - s["model_ll"]
        lines.append(f"  subset {name:>13}: n={s['n']:>4}  model={s['model_ll']:.4f}  "
                     f"market={s['market_ll']:.4f}  ({'model' if edge > 0 else 'market'} better)")
    for src, s in report.get("by_source", {}).items():
        lines.append(f"  source {src:>13}: n={s['n']:>4}  model={s['model_ll']:.4f}  "
                     f"market={s['market_ll']:.4f}")
    return "\n".join(lines)
