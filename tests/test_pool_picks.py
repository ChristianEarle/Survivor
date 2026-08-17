import pandas as pd
import pytest

import data.pool_picks as pp


@pytest.fixture
def picks_file(tmp_path, monkeypatch):
    path = tmp_path / "pool_picks.csv"
    monkeypatch.setattr(pp, "picks_path", lambda: path)
    return path


def test_record_and_states(picks_file):
    pp.record_picks(1, {"alice": "KC", "bob": "PHI"})
    pp.record_results(1, winners={"KC"})
    pp.record_picks(2, {"alice": "BUF", "bob": "SF"})
    pp.record_results(2, winners={"SF"})

    states = pp.entrant_states()
    assert states["alice"].teams_used == frozenset({"KC", "BUF"})
    assert states["alice"].losses == 1
    assert states["alice"].alive  # 2 lives: one loss survives
    assert states["bob"].losses == 1

    # second loss eliminates
    pp.record_picks(3, {"alice": "DEN", "bob": "DAL"})
    pp.record_results(3, winners={"DAL"})
    states = pp.entrant_states()
    assert not states["alice"].alive
    assert pp.alive_count() == 1


def test_through_week_filters(picks_file):
    pp.record_picks(1, {"alice": "KC"})
    pp.record_results(1, winners=set())
    pp.record_picks(2, {"alice": "BUF"})
    pp.record_results(2, winners=set())
    assert pp.entrant_states(through_week=1)["alice"].losses == 1
    assert not pp.entrant_states()["alice"].alive


def test_alive_count_defaults_to_pool_size(picks_file):
    from common import load_config

    assert pp.alive_count() == load_config()["pool"]["size"]
