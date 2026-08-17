"""Survival dynamic program with beam search.

State: (week, lives_remaining, frozenset(teams_used)). Transition: pick team T
this week -> survive with p(T wins), drop a life with 1 - p. Terminal value:
alive (>= 1 life) after the final week. The exact DP is intractable (2^32 team
subsets), so we beam: keep the top `beam_width` states per (week, lives) layer
by probability mass. Beam ~500 recovers the optimum in practice because good
paths share most of their team sets.

Input win probabilities: p[week][team] = P(team wins its game that week),
already blended (p_blend). Weeks a team is on bye simply omit the team.

Approximation note: the beam scores each fixed pick PATH by its survival
probability across the lives distribution, i.e. it assumes future picks don't
adapt to whether a life was lost. That understates true value slightly (an
adaptive picker re-plans after a loss), but we re-solve every Tuesday anyway —
the plan is rolling, and `pick_values` branches this week's outcome exactly.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from common import load_config


@dataclass(order=True)
class PathState:
    log_p: float  # sort key: probability of reaching this state alive
    lives: int = field(compare=False)
    used: frozenset[str] = field(compare=False)
    picks: tuple[str, ...] = field(compare=False)


def solve(win_probs: dict[int, dict[str, float]], start_week: int,
          end_week: int | None = None, lives: int | None = None,
          used: frozenset[str] = frozenset(), beam_width: int | None = None,
          ) -> tuple[float, list[str]]:
    """Maximize P(alive after end_week). Returns (probability, pick path).

    `lives` is remaining lives (2 = clean sheet, 1 = one loss taken).
    With 2 lives the state must track the survive/lose branch: we handle it by
    expanding each beam state into both outcomes, weighted by probability.
    """
    cfg = load_config()
    end_week = end_week or cfg["weeks"]
    lives = lives if lives is not None else cfg["pool"]["lives"]
    beam_width = beam_width or cfg["survivor"]["beam_width"]

    # beam entries: (survive_prob_mass_by_lives, used, picks)
    # We track, per pick path, the full distribution over lives remaining —
    # that's what makes the 2-life pool differ from a standard survivor DP.
    # dist: tuple of P(lives == k) for k in 1..lives ; P(dead) implicit.
    Start = (tuple(1.0 if k == lives else 0.0 for k in range(1, lives + 1)),
             used, ())
    beam: list[tuple[tuple[float, ...], frozenset[str], tuple[str, ...]]] = [Start]

    for week in range(start_week, end_week + 1):
        probs = win_probs.get(week, {})
        if not probs:
            continue  # no games (shouldn't happen in-season)
        candidates: dict[tuple[frozenset[str], tuple[str, ...]], tuple[float, ...]] = {}
        for dist, used_teams, picks in beam:
            for team, p in probs.items():
                if team in used_teams:
                    continue
                # survive branch keeps lives; lose branch shifts down one life
                new_dist = list(dist)
                shifted = [0.0] * len(dist)
                for i, mass in enumerate(dist):
                    new_dist[i] = mass * p
                    if i > 0:
                        shifted[i - 1] = mass * (1 - p)
                merged = tuple(nd + sh for nd, sh in zip(new_dist, shifted))
                key = (used_teams | {team}, picks + (team,))
                candidates[key] = merged
        if not candidates:
            return 0.0, []
        scored = [
            (sum(dist), dist, used_teams, picks)
            for (used_teams, picks), dist in candidates.items()
        ]
        top = heapq.nlargest(beam_width, scored, key=lambda t: t[0])
        beam = [(dist, used_teams, picks) for _, dist, used_teams, picks in top]

    best = max(beam, key=lambda s: sum(s[0]))
    return sum(best[0]), list(best[2])


def survival_prob_of_path(win_probs: dict[int, dict[str, float]], picks: dict[int, str],
                          lives: int = 2) -> float:
    """P(alive at end) for a fixed pick path — exact, no beam."""
    dist = [0.0] * lives
    dist[lives - 1] = 1.0  # index k-1 = P(lives == k)
    for week, team in sorted(picks.items()):
        p = win_probs[week][team]
        new = [0.0] * lives
        for i, mass in enumerate(dist):
            new[i] += mass * p
            if i > 0:
                new[i - 1] += mass * (1 - p)
        dist = new
    return sum(dist)


def pick_values(win_probs: dict[int, dict[str, float]], week: int,
                lives: int, used: frozenset[str], end_week: int | None = None,
                beam_width: int | None = None) -> dict[str, tuple[float, list[str]]]:
    """For each available team this week: P(survive season | pick it now), with
    the optimal continuation path. This is Delta-P(survive) per candidate."""
    out = {}
    this_week = win_probs.get(week, {})
    for team, p in this_week.items():
        if team in used:
            continue
        # survive branch: same lives, team burned, from next week
        p_surv_rest, path_s = solve(
            win_probs, week + 1, end_week, lives, used | {team}, beam_width
        )
        if lives > 1:
            p_lose_rest, _ = solve(
                win_probs, week + 1, end_week, lives - 1, used | {team}, beam_width
            )
        else:
            p_lose_rest = 0.0
        total = p * p_surv_rest + (1 - p) * p_lose_rest
        out[team] = (total, [team] + path_s)
    return out
