import pandas as pd
import pytest

import data.ingest_odds as odds


@pytest.fixture
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(odds, "cache_dir", lambda cfg=None: tmp_path)
    return tmp_path


def test_plan_backfill_counts_and_credits(tmp_cache):
    plan = odds.plan_backfill(2020, 2021)
    # 2020 has 17 weeks, 2021 has 18; all in coverage, nothing cached
    assert len(plan["planned"]) == 35
    assert plan["cached"] == []
    assert plan["out_of_coverage"] == []
    assert plan["credits"] == 35 * odds.HIST_CREDITS_PER_CALL == 700


def test_plan_backfill_skips_cached(tmp_cache):
    pd.DataFrame({"a": [1]}).to_parquet(tmp_cache / "odds_hist_2021_w01.parquet")
    plan = odds.plan_backfill(2021, 2021)
    assert (2021, 1) in plan["cached"]
    assert (2021, 1) not in plan["planned"]
    assert len(plan["planned"]) == 17
    assert plan["credits"] == 17 * odds.HIST_CREDITS_PER_CALL


def test_full_backfill_estimate(tmp_cache):
    """The documented one-time cost: 2020-2025 = 107 snapshots = 2140 credits."""
    plan = odds.plan_backfill(2020, 2025)
    assert len(plan["planned"]) == 107
    assert plan["credits"] == 2140
