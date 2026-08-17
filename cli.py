"""NFL survivor pool CLI.

    python cli.py update              # lines, injuries, weather, pool picks refresh
    python cli.py predict --week 3    # model vs market report for the week
    python cli.py survivor --week 3   # ranked picks + rolling season path
    python cli.py backtest --seasons 2022-2025
    python cli.py backfill-odds       # ONE-TIME Odds API historical backfill
"""
from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from common import load_config

log = logging.getLogger("cli")


def _seasons_arg(s: str) -> list[int]:
    if "-" in s:
        a, b = s.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(s)]


def _load_history(cfg, through_current=True):
    from data import ingest_nflverse as nv

    end = cfg["season"] if through_current else cfg["season"] - 1
    seasons = list(range(cfg["model"]["train_start_season"], end + 1))
    sched = nv.load_schedules(seasons)
    epa = nv.load_pbp_epa(seasons)
    qb = nv.load_qb_starts(seasons)
    inj = nv.load_injuries(seasons)
    return sched, epa, qb, inj


def _build_features(sched, epa, qb, inj, weather=None):
    from model.elo import run_elo
    from model.features import build_features

    elo_preds, elo_model = run_elo(sched, qb)
    feats = build_features(sched, epa, elo_preds, qb, inj, weather)
    return feats, elo_preds, elo_model


def build_win_probs(cfg, current_week: int) -> dict[int, dict[str, float]]:
    """p_blend[week][team] for the current week through week 18.

    Current week: model with live weather + live market consensus, blended.
    Future weeks: weather-free model probs blended with nflverse closing-style
    priors if available (usually not for future games — model-only), because
    weather forecasts are meaningless beyond ~7 days.
    """
    from data import ingest_nflverse as nv
    from data.ingest_weather import fetch_week_weather
    from market.compare import blend_probs
    from market.devig import consensus
    from model.train import load as load_model

    sched, epa, qb, inj = _load_history(cfg)
    season = cfg["season"]
    current = sched[(sched["season"] == season) & (sched["week"] == current_week)]

    weather = None
    try:
        weather = fetch_week_weather(current)
    except Exception as e:
        log.warning("weather unavailable: %s", e)

    feats, _, _ = _build_features(sched, epa, qb, inj, weather)
    model = load_model()
    future = feats[(feats["season"] == season) & (feats["week"] >= current_week)].copy()
    preds = model.predict(future)
    future["p_home_model"] = preds["p_home_model"].values

    # market consensus for the current week only (live lines)
    p_market_by_game: dict[str, float] = {}
    try:
        from data.ingest_odds import fetch_live

        live = fetch_live()
        cons = consensus(live, cfg["odds_api"]["min_books"])
        merged = current.merge(cons, on=["home_team", "away_team"], how="left")
        p_market_by_game = dict(zip(merged["game_id"], merged["p_home_market"]))
    except Exception as e:
        log.warning("live odds unavailable (%s) — current week uses model only", e)

    win_probs: dict[int, dict[str, float]] = {}
    for _, g in future.iterrows():
        week = int(g["week"])
        p_model = float(g["p_home_model"])
        if week == current_week and g["game_id"] in p_market_by_game and \
                pd.notna(p_market_by_game[g["game_id"]]):
            p_home = float(blend_probs(
                np.array([p_model]), np.array([p_market_by_game[g["game_id"]]])
            )[0])
        else:
            p_home = p_model
        win_probs.setdefault(week, {})[g["home_team"]] = p_home
        win_probs[week][g["away_team"]] = 1.0 - p_home
    return win_probs


def cmd_update(args):
    from data import ingest_nflverse as nv

    cfg = load_config()
    seasons = list(range(cfg["model"]["train_start_season"], cfg["season"] + 1))
    nv.load_schedules(seasons, refresh=True)
    nv.load_pbp_epa([cfg["season"]], refresh=True)
    nv.load_injuries([cfg["season"]], refresh=True)
    nv.load_qb_starts([cfg["season"]], refresh=True)
    try:
        from data.ingest_odds import fetch_live

        fetch_live()
        print("live odds refreshed")
    except Exception as e:
        print(f"odds skipped: {e}")
    print("update complete")


def cmd_predict(args):
    from market.compare import disagreement_report

    cfg = load_config()
    win_probs = build_win_probs(cfg, args.week)
    from data import ingest_nflverse as nv

    sched = nv.load_schedules([cfg["season"]])
    week_games = sched[(sched["season"] == cfg["season"]) & (sched["week"] == args.week)]
    rows = []
    for _, g in week_games.iterrows():
        p = win_probs.get(args.week, {}).get(g["home_team"])
        if p is None:
            continue
        rows.append({
            "game_id": g["game_id"], "home_team": g["home_team"],
            "away_team": g["away_team"], "p_home_blend": round(p, 3),
        })
    df = pd.DataFrame(rows).sort_values("p_home_blend", ascending=False)
    print(df.to_string(index=False))


def cmd_survivor(args):
    from data.pool_picks import alive_count, entrant_states
    from survivor.optimize import rank_picks

    cfg = load_config()
    win_probs = build_win_probs(cfg, args.week)

    states = entrant_states(args.week - 1)
    me = states.get(args.me) if args.me else None
    lives = cfg["pool"]["lives"] - (me.losses if me else args.losses)
    used = me.teams_used if me else frozenset(
        t.strip().upper() for t in (args.used or "").split(",") if t.strip()
    )
    opponents = [s for name, s in states.items() if name != args.me and s.alive]
    n_untracked = max(cfg["pool"]["size"] - len(states) - (0 if me else 1), 0)

    table = rank_picks(win_probs, args.week, lives, used, opponents, n_untracked)
    print(f"week {args.week} | lives={lives} | used={sorted(used) or 'none'} | "
          f"tracked alive={alive_count(args.week - 1)}")
    print(table.to_string(index=False))
    if "contrarian_note" in table.attrs:
        print(f"\nnote: {table.attrs['contrarian_note']}")


def cmd_backtest(args):
    from data.ingest_odds import load_cached_snapshots
    from model.backtest import format_report, hybrid_market_probs, run_backtest
    from model.train import save, train_through, walk_forward_predict

    cfg = load_config()
    sched, epa, qb, inj = _load_history(cfg)
    feats, _, _ = _build_features(sched, epa, qb, inj)
    completed = feats.dropna(subset=["home_margin"])

    seasons = _seasons_arg(args.seasons)
    preds = walk_forward_predict(completed, seasons[0], seasons[-1])
    market = hybrid_market_probs(sched, load_cached_snapshots())
    report = run_backtest(preds, completed, market)
    print(format_report(report))

    # persist the final model (trained through the last completed season) for live use
    last = int(completed["season"].max())
    save(train_through(completed, last))
    print(f"\nsaved margin model trained through {last} -> models/margin_model.json")

    blend = report.get("blend") or {}
    if "best_w" in blend:
        print(f"consider setting blend.market_weight: {blend['best_w']:.2f} in config.yaml")


def cmd_backfill_odds(args):
    from data.ingest_odds import HIST_CREDITS_PER_CALL, backfill_historical, plan_backfill

    plan = plan_backfill(args.start, args.end)
    print(f"snapshots to fetch : {len(plan['planned'])} "
          f"({HIST_CREDITS_PER_CALL} credits each)")
    print(f"already cached     : {len(plan['cached'])} (free)")
    print(f"before coverage    : {len(plan['out_of_coverage'])} (skipped; use nflverse)")
    print(f"estimated cost     : {plan['credits']} credits")
    if args.dry_run:
        if plan["planned"]:
            first, last = plan["planned"][0], plan["planned"][-1]
            print(f"would fetch        : {first[0]} w{first[1]} through {last[0]} w{last[1]}")
        print("dry run — no API calls made")
        return
    df = backfill_historical(args.start, args.end)
    print(f"backfilled {len(df)} odds rows (cached snapshots skipped automatically)")


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="NFL survivor pool toolkit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("update").set_defaults(func=cmd_update)

    p = sub.add_parser("predict")
    p.add_argument("--week", type=int, required=True)
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("survivor")
    p.add_argument("--week", type=int, required=True)
    p.add_argument("--me", help="your entrant name in pool_picks.csv")
    p.add_argument("--used", help="comma-separated burned teams (if not tracked)")
    p.add_argument("--losses", type=int, default=0, help="your losses so far (if not tracked)")
    p.set_defaults(func=cmd_survivor)

    p = sub.add_parser("backtest")
    p.add_argument("--seasons", default="2022-2025", help="e.g. 2022-2025")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("backfill-odds")
    p.add_argument("--start", type=int, default=2020)
    p.add_argument("--end", type=int, default=None)
    p.add_argument("--dry-run", action="store_true",
                   help="print planned snapshots and credit cost without calling the API")
    p.set_defaults(func=cmd_backfill_odds)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
