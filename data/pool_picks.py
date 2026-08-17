"""Track leaguemates' actual picks week by week.

After each week's lock, append rows to data/pool_picks.csv:

    week,entrant,team,result
    1,alice,KC,W
    1,bob,PHI,W
    2,alice,BUF,L

result is W/L/blank (blank = pending). From this we derive each entrant's burned
teams and remaining lives — which constrains what they *can* pick later and
sharpens the N_survivors forecast far beyond national popularity numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from common import ROOT, load_config


@dataclass
class EntrantState:
    name: str
    teams_used: frozenset[str] = field(default_factory=frozenset)
    losses: int = 0

    @property
    def alive(self) -> bool:
        return self.losses < load_config()["pool"]["lives"]


def picks_path() -> Path:
    return ROOT / load_config()["paths"]["pool_picks_csv"]


def load_picks() -> pd.DataFrame:
    path = picks_path()
    if not path.exists():
        return pd.DataFrame(columns=["week", "entrant", "team", "result"])
    df = pd.read_csv(path)
    df["week"] = df["week"].astype(int)
    df["team"] = df["team"].str.upper().str.strip()
    df["result"] = df["result"].fillna("").str.upper().str.strip()
    return df


def record_picks(week: int, picks: dict[str, str]) -> None:
    """Append this week's picks: {entrant: team}."""
    df = load_picks()
    new = pd.DataFrame(
        [{"week": week, "entrant": e, "team": t.upper(), "result": ""} for e, t in picks.items()]
    )
    df = pd.concat([df[~((df["week"] == week) & (df["entrant"].isin(picks)))], new])
    df.sort_values(["week", "entrant"]).to_csv(picks_path(), index=False)


def record_results(week: int, winners: set[str]) -> None:
    """Mark each pending pick W/L given the set of winning teams that week."""
    df = load_picks()
    mask = (df["week"] == week) & (df["result"] == "")
    df.loc[mask, "result"] = df.loc[mask, "team"].map(
        lambda t: "W" if t in winners else "L"
    )
    df.to_csv(picks_path(), index=False)


def entrant_states(through_week: int | None = None) -> dict[str, EntrantState]:
    """Current state of every tracked entrant: burned teams + losses.
    A missed pick week counts as a loss in most pools — record it as team=NONE,result=L."""
    df = load_picks()
    if through_week is not None:
        df = df[df["week"] <= through_week]
    states: dict[str, EntrantState] = {}
    for entrant, grp in df.groupby("entrant"):
        used = frozenset(t for t in grp["team"] if t and t != "NONE")
        losses = int((grp["result"] == "L").sum())
        states[entrant] = EntrantState(str(entrant), used, losses)
    return states


def alive_count(through_week: int | None = None) -> int:
    """Known-alive tracked entrants; falls back to pool size before any tracking."""
    states = entrant_states(through_week)
    if not states:
        return load_config()["pool"]["size"]
    return sum(1 for s in states.values() if s.alive)
