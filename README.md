# NFL Survivor Optimizer

Win-probability model + survivor pick optimizer for a **2-life, split-pot** survivor pool
(pot divided among everyone still alive after Week 18).

Because the pot splits at the end, the objective is `pot × E[ I(you survive) / N_survivors ]`:
survival probability dominates, contrarian value is a mild second-order tilt, and saving
elite teams for thin late-season weeks is the main season-long lever.

## Architecture

| Layer | Where | What |
|---|---|---|
| Prediction | `model/` | Elo baseline (QB-adjusted) feeding a single XGBoost home-margin model; win prob = P(margin > 0) with residual sigma (~13.5) |
| Market | `market/` | Power-method de-vig, 5+ book median consensus, model/market blend (`w ≈ 0.85` prior, refit on backtest), disagreement report with SHAP |
| Survivor | `survivor/` | Beam-searched survival DP over (week, lives, teams used), Monte Carlo split-pot payout vs simulated leaguemates, scarcity accounting |
| Data | `data/` | nflverse (schedules/PBP/injuries, closing lines to 1999), The Odds API (live + historical Wednesday snapshots, 2020+), Open-Meteo weather, pool pick tracking |

Market lines are the accuracy anchor. The from-scratch model exists to catch spots where
the market is slow (backup QBs, wind, early-week lines) — the backtest measures whether it
does; it is never assumed.

## Setup

```bash
uv venv && uv pip install -e ".[dev]"
cp .env.example .env   # add your ODDS_API_KEY (paid tier for historical endpoint)
```

Edit `config.yaml`: pool size, pot, blend weight, seasons.

## Usage

```bash
python cli.py update              # refresh schedules, lines, injuries, weather
python cli.py predict --week 3    # model vs market for the week
python cli.py survivor --week 3   # ranked picks + rolling season path
python cli.py backtest --seasons 2022-2025
python cli.py backfill-odds       # one-time historical odds backfill (cached forever)
```

Weekly loop (Tuesday): `update` → record leaguemates' picks via `data/pool_picks.py`
(`record_picks`, `record_results`) → `survivor --week N --me yourname`. The season path
is a rolling plan, re-solved every week — never a preseason lock.

## Hard rules encoded in the code

- **No leakage**: every feature carries a timestamp and must precede the *Wednesday
  decision time*, not just kickoff (`tests/test_leakage.py`). "Questionable" is a ~75%
  play probability, never a binary.
- **Walk-forward only**: train through season N, validate on N+1. No random splits.
- **One margin model**: win prob is derived from the margin model, never a separate
  classifier (which would contradict the spread).
- **Odds credits**: historical snapshots are backfilled once and cached to parquet;
  cached files are never re-queried. Every backtest row is tagged `odds_source`
  (`oddsapi` 2020+, `nflverse` before).
- **Weather**: current week only. Future-week survivor sims use the weather-free model.
- **Honesty**: the backtest always reports model vs market. The market winning overall is
  expected — the blend handles it.

## Tests

```bash
pytest
```

Covers: devig math, Elo (walk-forward no-peeking, QB adjustment magnitude, offseason
regression), the survival DP vs brute force, Monte Carlo payout invariants (common random
numbers, burned-team constraints), blend fitting, calibration, pool-pick state, and the
feature-timestamp leakage guardrail.
