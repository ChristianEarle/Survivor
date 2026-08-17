"""Weekly survivor decision: rank this week's candidate picks.

Combines:
- ΔP(survive season): survival DP value of picking each candidate now (dp.py)
- ΔE[payout]: Monte Carlo split-pot expectation vs simulated leaguemates
- scarcity: how many future weeks each team projects top-2 available
- contrarian tilt: prefer the less popular of two picks only when win probs are
  within config's contrarian_max_prob_gap (~1-2%)

Weather rule: `win_probs` must be built with weather features only for
`current_week`; future weeks use the weather-free model. `build_win_probs`
in cli.py enforces this — this module trusts its input.

Re-run every Tuesday. The season path is a rolling plan, never a lock.
"""
from __future__ import annotations

import pandas as pd

from common import load_config
from data.pool_picks import EntrantState
from survivor import dp
from survivor.simulate import SeasonSimulator, popularity_weights


def scarcity_counts(win_probs: dict[int, dict[str, float]], week: int,
                    used: frozenset[str], top_k: int | None = None) -> dict[str, int]:
    """Per team: number of FUTURE weeks where it ranks top-k among available
    teams. Burning a high-count team now costs season-long survival probability
    even when it's this week's biggest favorite."""
    cfg = load_config()["survivor"]
    top_k = top_k or cfg["scarcity_top_k"]
    counts: dict[str, int] = {}
    for w, probs in win_probs.items():
        if w <= week:
            continue
        avail = {t: p for t, p in probs.items() if t not in used}
        for t in sorted(avail, key=avail.get, reverse=True)[:top_k]:
            counts[t] = counts.get(t, 0) + 1
    return counts


def rank_picks(win_probs: dict[int, dict[str, float]], week: int,
               lives: int, used: frozenset[str],
               opponents: list[EntrantState] | None = None,
               n_untracked: int = 0, top_n: int = 5,
               pool_pick_pct: dict[str, float] | None = None) -> pd.DataFrame:
    """The weekly table: top candidates with p_blend, popularity, scarcity cost,
    ΔP(survive), ΔE[payout], and the optimal continuation path."""
    cfg = load_config()
    opponents = opponents or []

    values = dp.pick_values(win_probs, week, lives, used)
    if not values:
        return pd.DataFrame()
    scarcity = scarcity_counts(win_probs, week, used)
    pop = pool_pick_pct or popularity_weights(win_probs.get(week, {}))

    # Monte Carlo on the top candidates by DP value (MC is the expensive step)
    shortlist = sorted(values, key=lambda t: values[t][0], reverse=True)[:max(top_n * 2, 8)]
    sim = SeasonSimulator(win_probs, week)
    rows = []
    for team in shortlist:
        p_survive_dp, path = values[team]
        mc = sim.expected_payout(
            {w: t for w, t in zip(range(week, week + len(path)), path)},
            opponents, n_untracked,
        )
        rows.append({
            "pick": team,
            "p_blend": win_probs[week][team],
            "pool_pick_pct": round(pop.get(team, 0.0), 3),
            "scarcity_cost": scarcity.get(team, 0),
            "p_survive_season": round(p_survive_dp, 4),
            "e_payout": round(mc["e_payout"], 2),
            "p_survive_mc": round(mc["p_survive"], 4),
            "mean_survivors": round(mc["mean_survivors"], 1),
            "path": " → ".join(path[:6]) + ("…" if len(path) > 6 else ""),
        })
    df = pd.DataFrame(rows).sort_values("e_payout", ascending=False).reset_index(drop=True)

    # deltas vs the best option
    df["dP_survive"] = round(df["p_survive_season"] - df["p_survive_season"].max(), 4)
    df["dE_payout"] = round(df["e_payout"] - df["e_payout"].max(), 2)

    # contrarian tilt: among near-equal win probs, nudge the less popular pick up
    gap = cfg["survivor"]["contrarian_max_prob_gap"]
    if len(df) >= 2:
        top = df.iloc[0]
        for i in range(1, len(df)):
            alt = df.iloc[i]
            if (top["p_blend"] - alt["p_blend"] <= gap
                    and alt["pool_pick_pct"] < top["pool_pick_pct"]
                    and alt["e_payout"] >= top["e_payout"] - 1e-9):
                df.attrs["contrarian_note"] = (
                    f"{alt['pick']} is within {gap:.0%} win prob of {top['pick']} and less "
                    f"popular — the contrarian tilt favors it at equal E[payout]"
                )
                break
    return df.head(top_n)
