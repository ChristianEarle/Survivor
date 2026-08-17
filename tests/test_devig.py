import numpy as np
import pandas as pd
import pytest

from market.devig import american_to_prob, consensus, devig_moneylines, devig_power


def test_american_to_prob():
    assert american_to_prob(-110) == pytest.approx(110 / 210)
    assert american_to_prob(+150) == pytest.approx(100 / 250)
    assert american_to_prob(-200) == pytest.approx(200 / 300)


def test_devig_sums_to_one():
    p_h, p_a = devig_moneylines(-350, +280)
    assert p_h + p_a == pytest.approx(1.0, abs=1e-9)
    assert p_h > 0.7


def test_devig_no_vig_passthrough():
    p_h, p_a = devig_power(0.6, 0.4)
    assert (p_h, p_a) == pytest.approx((0.6, 0.4))


def test_power_strips_more_from_longshot():
    """Power devig should push the favorite's fair prob above proportional's."""
    raw_h, raw_a = american_to_prob(-500), american_to_prob(+380)
    prop_h = raw_h / (raw_h + raw_a)
    pow_h, _ = devig_power(raw_h, raw_a)
    assert pow_h > prop_h


def test_consensus_median_and_thin_flag():
    rows = []
    for i, (h_ml, a_ml) in enumerate([(-200, 170), (-210, 175), (-190, 165)]):
        rows.append({
            "home_team": "KC", "away_team": "DEN", "commence_time": "2026-09-13",
            "book": f"book{i}", "home_ml": h_ml, "away_ml": a_ml, "home_spread": -4.5,
        })
    df = consensus(pd.DataFrame(rows), min_books=5)
    assert len(df) == 1
    row = df.iloc[0]
    assert 0.6 < row["p_home_market"] < 0.75
    assert row["thin_market"]  # only 3 books
    assert row["home_spread_market"] == -4.5
    assert row["n_books"] == 3
