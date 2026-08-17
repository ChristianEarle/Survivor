import pandas as pd
import pytest

from model.elo import EloModel, run_elo, win_prob_from_elo


def _game(gid, season, week, home, away, margin, day):
    return {
        "game_id": gid, "season": season, "week": week, "gameday": day,
        "home_team": home, "away_team": away, "home_margin": margin,
    }


def test_win_prob_symmetry():
    assert win_prob_from_elo(0) == pytest.approx(0.5)
    assert win_prob_from_elo(100) + win_prob_from_elo(-100) == pytest.approx(1.0)


def test_home_field_advantage():
    m = EloModel()
    pred = m.predict("KC", "DEN")
    assert pred["p_home"] > 0.5  # equal ratings, home side favored
    assert pred["spread_home"] < 0  # vegas convention: home favored = negative


def test_winner_gains_loser_drops():
    df = pd.DataFrame([_game("g1", 2024, 1, "KC", "DEN", 14, "2024-09-08")])
    _, model = run_elo(df)
    assert model.state.rating("KC") > 1505
    assert model.state.rating("DEN") < 1505


def test_walk_forward_no_peeking():
    """Prediction for game N must not move when game N's own result changes."""
    games = [
        _game("g1", 2024, 1, "KC", "DEN", 14, "2024-09-08"),
        _game("g2", 2024, 2, "KC", "LV", 3, "2024-09-15"),
    ]
    preds_a, _ = run_elo(pd.DataFrame(games))
    games[1]["home_margin"] = -21  # flip game 2's result
    preds_b, _ = run_elo(pd.DataFrame(games))
    assert preds_a.iloc[1]["p_home_elo"] == pytest.approx(preds_b.iloc[1]["p_home_elo"])


def test_offseason_regression():
    df = pd.DataFrame([
        _game("g1", 2023, 1, "KC", "DEN", 28, "2023-09-10"),
        _game("g2", 2024, 1, "KC", "DEN", 7, "2024-09-08"),
    ])
    _, model = run_elo(df)
    m2 = EloModel()
    df1 = pd.DataFrame([df.iloc[0].to_dict()])
    _, m_one = run_elo(df1)
    kc_after_2023 = m_one.state.rating("KC")
    # replaying both seasons, KC's 2024 pregame rating regressed toward 1505
    df_partial = df.copy()
    df_partial.loc[1, "home_margin"] = None
    preds, m_reg = run_elo(df_partial)
    assert m_reg.state.rating("KC") < kc_after_2023


def test_qb_adjustment_backup_penalty():
    m = EloModel()
    m.state.team_starter["KC"] = "qb_star"
    m.state.qb_value["qb_star"] = 0.25
    m.state.qb_value["qb_backup"] = 0.0
    adj = m.qb_adjustment("KC", "qb_backup")
    assert adj < 0
    # 0.25 EPA/play gap ~ 156 Elo ~ 6.25 pts of spread: inside the 4-7 pt band
    assert 4.0 <= -adj / m.elo_to_spread <= 7.0
    assert m.qb_adjustment("KC", "qb_star") == 0.0  # usual starter: no adjustment
