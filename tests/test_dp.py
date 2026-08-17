import itertools

import pytest

from survivor import dp


def small_pool():
    """3 weeks, 4 teams — small enough to brute-force."""
    return {
        1: {"A": 0.80, "B": 0.70, "C": 0.60, "D": 0.55},
        2: {"A": 0.75, "B": 0.85, "C": 0.60, "D": 0.55},
        3: {"A": 0.60, "B": 0.65, "C": 0.90, "D": 0.55},
    }


def brute_force(win_probs, lives):
    teams = ["A", "B", "C", "D"]
    weeks = sorted(win_probs)
    best = (0.0, None)
    for path in itertools.permutations(teams, len(weeks)):
        picks = dict(zip(weeks, path))
        p = dp.survival_prob_of_path(win_probs, picks, lives)
        if p > best[0]:
            best = (p, list(path))
    return best


@pytest.mark.parametrize("lives", [1, 2])
def test_beam_matches_brute_force(lives):
    wp = small_pool()
    p_dp, path_dp = dp.solve(wp, 1, 3, lives=lives, beam_width=500)
    p_bf, path_bf = brute_force(wp, lives)
    assert p_dp == pytest.approx(p_bf, abs=1e-9)
    assert path_dp == path_bf


def test_two_lives_beats_one():
    wp = small_pool()
    p1, _ = dp.solve(wp, 1, 3, lives=1)
    p2, _ = dp.solve(wp, 1, 3, lives=2)
    assert p2 > p1


def test_used_teams_excluded():
    wp = small_pool()
    _, path = dp.solve(wp, 1, 3, lives=2, used=frozenset({"B"}))
    assert "B" not in path


def test_saves_elite_team_for_thin_week():
    """Week 2 is thin except team A; the solver should not burn A in week 1."""
    wp = {
        1: {"A": 0.80, "B": 0.78, "C": 0.55},
        2: {"A": 0.80, "B": 0.52, "C": 0.51},
    }
    _, path = dp.solve(wp, 1, 2, lives=1)
    assert path == ["B", "A"]


def test_survival_prob_of_path_two_lives():
    wp = {1: {"A": 0.9}, 2: {"B": 0.8}}
    # P(alive) = P(0 or 1 losses) = 1 - P(both lose) = 1 - 0.1*0.2
    p = dp.survival_prob_of_path(wp, {1: "A", 2: "B"}, lives=2)
    assert p == pytest.approx(1 - 0.1 * 0.2)


def test_pick_values_branches_on_outcome():
    wp = small_pool()
    vals = dp.pick_values(wp, 1, lives=2, used=frozenset())
    assert set(vals) == {"A", "B", "C", "D"}
    p_bf, path_bf = brute_force(wp, 2)
    best_team = max(vals, key=lambda t: vals[t][0])
    assert best_team == path_bf[0]
    assert vals[best_team][0] == pytest.approx(p_bf, abs=1e-9)
