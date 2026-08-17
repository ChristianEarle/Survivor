import pytest

from survivor.optimize import rank_picks, scarcity_counts


def probs():
    return {
        10: {"KC": 0.82, "BUF": 0.81, "DEN": 0.55, "MIA": 0.52},
        11: {"KC": 0.83, "BUF": 0.60, "DEN": 0.56, "MIA": 0.53},
        12: {"KC": 0.84, "BUF": 0.62, "DEN": 0.57, "MIA": 0.54},
    }


def test_scarcity_counts_future_only():
    counts = scarcity_counts(probs(), week=10, used=frozenset(), top_k=2)
    assert counts["KC"] == 2      # top-2 in weeks 11 and 12
    assert counts.get("MIA", 0) == 0
    # burning KC removes it from availability
    counts2 = scarcity_counts(probs(), week=10, used=frozenset({"KC"}), top_k=2)
    assert "KC" not in counts2
    assert counts2["DEN"] == 2    # promoted into top-2 once KC is gone


def test_rank_picks_table(monkeypatch):
    import common

    cfg = common.load_config()
    monkeypatch.setitem(cfg["survivor"], "mc_sims", 2000)
    table = rank_picks(probs(), week=10, lives=2, used=frozenset(), top_n=4)
    assert len(table) == 4
    assert set(table.columns) >= {
        "pick", "p_blend", "pool_pick_pct", "scarcity_cost",
        "p_survive_season", "e_payout", "dP_survive", "dE_payout",
    }
    # KC is scarce (dominant in 11/12); BUF nearly as good now and not scarce —
    # the optimizer should not spend KC in week 10
    assert table.iloc[0]["pick"] == "BUF"
    # deltas are relative to the best row
    assert table["dE_payout"].max() == pytest.approx(0.0)


def test_rank_picks_respects_used(monkeypatch):
    import common

    cfg = common.load_config()
    monkeypatch.setitem(cfg["survivor"], "mc_sims", 1000)
    table = rank_picks(probs(), week=10, lives=1, used=frozenset({"BUF"}), top_n=4)
    assert "BUF" not in set(table["pick"])
