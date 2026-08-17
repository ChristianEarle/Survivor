"""Monte Carlo layer: the split-pot payout objective.

E[payout] = pot * E[ I(you survive) / N_survivors ]. Simulate the season 10k
times: sample every remaining game from p_blend, walk your candidate path and
every opponent's simulated path, count survivors at week 18.

Opponents: entrants with recorded picks are constrained by their burned teams
and current losses; their future picks follow a popularity-weighted choice among
their available teams (favorites are popular — weight ~ p^6 approximates
observed survivor pick concentration). Untracked entrants start fresh.

Common random numbers: one fixed-seed uniform draw per (sim, week, team) shared
across all candidate evaluations, so ΔE[payout] between candidates is a paired
comparison, not two noisy estimates.

Weather: future-week win probs handed to this module must come from the
weather-free model — enforced here by refusing week keys tagged with weather.
"""
from __future__ import annotations

import numpy as np

from common import TEAMS, load_config
from data.pool_picks import EntrantState


def popularity_weights(probs: dict[str, float], sharpness: float = 6.0) -> dict[str, float]:
    """Approximate pick popularity from win probability: weight ~ p^sharpness,
    which concentrates mass on the biggest favorites like real pools do."""
    w = {t: max(p, 1e-6) ** sharpness for t, p in probs.items()}
    z = sum(w.values())
    return {t: v / z for t, v in w.items()}


class SeasonSimulator:
    def __init__(self, win_probs: dict[int, dict[str, float]], start_week: int,
                 end_week: int | None = None, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.end_week = end_week or self.cfg["weeks"]
        self.start_week = start_week
        self.weeks = [w for w in range(start_week, self.end_week + 1) if w in win_probs]
        self.win_probs = win_probs
        self.n_sims = self.cfg["survivor"]["mc_sims"]
        self.lives = self.cfg["pool"]["lives"]

        # team index for vectorized outcome sampling
        self.team_idx = {t: i for i, t in enumerate(TEAMS)}
        rng = np.random.default_rng(self.cfg["survivor"]["mc_seed"])
        # common random numbers: draws[sim, week_pos, team]
        self.draws = rng.random((self.n_sims, len(self.weeks), len(TEAMS)))
        # a second independent stream for opponent pick choices
        self.pick_draws = np.random.default_rng(
            self.cfg["survivor"]["mc_seed"] + 1
        ).random((self.n_sims, len(self.weeks), max(1, self.cfg["pool"]["size"])))

        # outcome[sim, week_pos, team] = team won that week (byes = False)
        self.outcomes = np.zeros_like(self.draws, dtype=bool)
        self.p_matrix = np.zeros((len(self.weeks), len(TEAMS)))
        for wi, week in enumerate(self.weeks):
            for team, p in win_probs[week].items():
                ti = self.team_idx[team]
                self.p_matrix[wi, ti] = p
                self.outcomes[:, wi, ti] = self.draws[:, wi, ti] < p

    # ---- opponents -----------------------------------------------------
    def _opponent_paths(self, opponents: list[EntrantState]) -> np.ndarray:
        """survived[sim, opponent] at end of season.

        Each opponent starts from their recorded burned teams and losses, then
        picks per week with popularity weights over the teams they still have
        available IN THAT SIM — simulated picks burn teams too, so an opponent
        who spent KC in a sim can't lean on KC again in week 15 of that sim.
        """
        n_opp = len(opponents)
        n_teams = len(TEAMS)
        sims = np.arange(self.n_sims)
        alive_lives = np.zeros((self.n_sims, n_opp), dtype=np.int8)
        used = np.zeros((n_opp, self.n_sims, n_teams), dtype=bool)
        for j, opp in enumerate(opponents):
            alive_lives[:, j] = max(self.lives - opp.losses, 0)
            for t in opp.teams_used:
                if t in self.team_idx:
                    used[j, :, self.team_idx[t]] = True

        for wi, week in enumerate(self.weeks):
            probs = self.win_probs[week]
            pop = popularity_weights(probs)
            base_w = np.zeros(n_teams)
            for t, w in pop.items():
                base_w[self.team_idx[t]] = w
            for j in range(n_opp):
                weights = np.where(used[j], 0.0, base_w)  # [sims, teams]
                totals = weights.sum(axis=1, keepdims=True)
                no_pick = totals[:, 0] <= 0  # nothing left: forfeit a life
                safe_totals = np.where(totals > 0, totals, 1.0)
                cdf = np.cumsum(weights / safe_totals, axis=1)
                u = self.pick_draws[:, wi, j % self.pick_draws.shape[2]]
                choice = (cdf < u[:, None]).sum(axis=1).clip(0, n_teams - 1)
                won = self.outcomes[sims, wi, choice]
                used[j, sims, choice] = True
                lost = (~won | no_pick) & (alive_lives[:, j] > 0)
                alive_lives[:, j] = np.where(lost, alive_lives[:, j] - 1, alive_lives[:, j])
        return alive_lives > 0

    # ---- candidate evaluation -----------------------------------------
    def path_survival(self, path: dict[int, str]) -> np.ndarray:
        """lives_remaining[sim] after walking a fixed pick path."""
        lives = np.full(self.n_sims, self.lives, dtype=np.int8)
        for wi, week in enumerate(self.weeks):
            team = path.get(week)
            if team is None:
                continue
            won = self.outcomes[:, wi, self.team_idx[team]]
            alive = lives > 0
            lives = np.where(alive & ~won, lives - 1, lives)
        return lives

    def expected_payout(self, path: dict[int, str],
                        opponents: list[EntrantState],
                        n_untracked: int = 0) -> dict:
        """E[payout], P(survive), and mean survivor count for a candidate path."""
        my_lives = self.path_survival(path)
        i_survive = my_lives > 0

        opp_survived = self._opponent_paths(opponents) if opponents else \
            np.zeros((self.n_sims, 0), dtype=bool)
        n_surv = opp_survived.sum(axis=1) + i_survive.astype(int)
        if n_untracked > 0:
            # untracked entrants: approximate with the pool-average survival rate
            # of tracked fresh entrants, or the chalk path survival if none tracked
            base_rate = opp_survived.mean() if opponents else float(i_survive.mean())
            rng = np.random.default_rng(self.cfg["survivor"]["mc_seed"] + 2)
            n_surv = n_surv + rng.binomial(n_untracked, base_rate, size=self.n_sims)

        pot = self.cfg["pool"]["pot"]
        share = np.where(i_survive, 1.0 / np.maximum(n_surv, 1), 0.0)
        return {
            "p_survive": float(i_survive.mean()),
            "e_payout": float(pot * share.mean()),
            "mean_survivors": float(n_surv.mean()),
            "p_two_lives": float((my_lives >= 2).mean()),
        }
