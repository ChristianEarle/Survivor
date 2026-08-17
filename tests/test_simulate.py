import numpy as np
import pytest

from data.pool_picks import EntrantState
from survivor.simulate import SeasonSimulator, popularity_weights


@pytest.fixture
def cfg_small(monkeypatch):
    import common

    cfg = common.load_config()
    cfg = {**cfg, "survivor": {**cfg["survivor"], "mc_sims": 4000}}
    return cfg


def simple_probs():
    return {
        17: {"KC": 0.85, "BUF": 0.70, "DEN": 0.15, "MIA": 0.30},
        18: {"KC": 0.80, "BUF": 0.75, "DEN": 0.20, "MIA": 0.25},
    }


def test_popularity_concentrates_on_favorites():
    pop = popularity_weights({"KC": 0.8, "MIA": 0.6, "DEN": 0.4})
    assert pop["KC"] > pop["MIA"] > pop["DEN"]
    assert sum(pop.values()) == pytest.approx(1.0)


def test_path_survival_matches_analytic(cfg_small):
    sim = SeasonSimulator(simple_probs(), 17, 18, cfg_small)
    lives = sim.path_survival({17: "KC", 18: "BUF"})
    p_alive = (lives > 0).mean()
    exact = 1 - (1 - 0.85) * (1 - 0.75)  # dead only if both picks lose (2 lives)
    assert p_alive == pytest.approx(exact, abs=0.03)


def test_common_random_numbers_stable(cfg_small):
    sim_a = SeasonSimulator(simple_probs(), 17, 18, cfg_small)
    sim_b = SeasonSimulator(simple_probs(), 17, 18, cfg_small)
    a = sim_a.expected_payout({17: "KC", 18: "BUF"}, [])
    b = sim_b.expected_payout({17: "KC", 18: "BUF"}, [])
    assert a == b  # same seed, same draws, identical result


def test_expected_payout_split_pot(cfg_small):
    sim = SeasonSimulator(simple_probs(), 17, 18, cfg_small)
    opp = EntrantState("rival", frozenset({"KC", "BUF"}), losses=1)
    res = sim.expected_payout({17: "KC", 18: "BUF"}, [opp])
    assert 0 < res["p_survive"] <= 1
    assert res["e_payout"] > 0
    # pot is split: payout can't exceed pot, and mean survivors >= your own survival
    assert res["e_payout"] <= cfg_small["pool"]["pot"]
    assert res["mean_survivors"] >= res["p_survive"]


def test_eliminated_opponent_stays_dead(cfg_small):
    sim = SeasonSimulator(simple_probs(), 17, 18, cfg_small)
    dead = EntrantState("gone", frozenset({"KC"}), losses=2)
    survived = sim._opponent_paths([dead])
    assert not survived.any()


def test_opponent_burned_teams_constrain(cfg_small):
    """An opponent who burned every strong team must pick weak teams and die more."""
    fresh = EntrantState("fresh", frozenset(), losses=0)
    burned = EntrantState("burned", frozenset({"KC", "BUF"}), losses=0)
    sim = SeasonSimulator(simple_probs(), 17, 18, cfg_small)
    s_fresh = sim._opponent_paths([fresh]).mean()
    s_burned = sim._opponent_paths([burned]).mean()
    assert s_burned < s_fresh
