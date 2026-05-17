"""Advanced performance metrics — tournament-wide.

From the xG model output it produces player ratings, expected assists (xA)
and a team-level xG summary table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def player_ratings(shots: pd.DataFrame, min_shots: int = 5) -> pd.DataFrame:
    """Per-player shot / goal / xG / xA table.

    xg_diff (goals - xG) is a finishing indicator: a positive value means
    the player produced more goals than their xG expectation.
    """
    is_pen = shots["shot_type"] == "Penalty"
    g = shots.assign(np_xg=np.where(is_pen, 0.0, shots["xg"])).groupby(
        ["player", "team"], as_index=False).agg(
        shots=("goal", "size"),
        goals=("goal", "sum"),
        xg=("xg", "sum"),
        np_xg=("np_xg", "sum"),
    )
    g["xg_diff"] = g["goals"] - g["xg"]
    g["conversion"] = g["goals"] / g["shots"]
    g["xg_per_shot"] = (g["xg"] / g["shots"]).round(3)

    # Expected assists: total xG of the shots a player created
    assisted = shots[shots["assister"] != ""]
    xa = (assisted.groupby(["assister", "team"])["xg"]
          .agg(xa="sum", key_passes="size").reset_index()
          .rename(columns={"assister": "player"}))
    g = g.merge(xa, on=["player", "team"], how="left")
    g[["xa", "key_passes"]] = g[["xa", "key_passes"]].fillna(0)

    g["xg_xa"] = g["xg"] + g["xa"]
    g["goal_contrib"] = g["goals"] + g["xa"]

    g = g[g["shots"] >= min_shots].copy()
    for c in ["xg", "np_xg", "xg_diff", "xa", "xg_xa", "goal_contrib"]:
        g[c] = g[c].round(2)
    g["conversion"] = (g["conversion"] * 100).round(1)
    return g.sort_values("xg_xa", ascending=False).reset_index(drop=True)


def team_table(shots: pd.DataFrame, matches: list[dict]) -> pd.DataFrame:
    """Team-level xG summary table (tournament-wide).

    xg_diff = xG generated - xG conceded. It reflects luck-adjusted
    performance strength.
    """
    rows = []
    for m in matches:
        h = m["home_team"]["home_team_name"]
        a = m["away_team"]["away_team_name"]
        hs, as_ = m["home_score"], m["away_score"]
        hp, ap = (3, 0) if hs > as_ else (0, 3) if hs < as_ else (1, 1)
        rows.append({"team": h, "gf": hs, "ga": as_, "pts": hp,
                     "w": int(hp == 3), "d": int(hp == 1),
                     "l": int(hp == 0)})
        rows.append({"team": a, "gf": as_, "ga": hs, "pts": ap,
                     "w": int(ap == 3), "d": int(ap == 1),
                     "l": int(ap == 0)})
    res = pd.DataFrame(rows).groupby("team", as_index=False).sum()
    res["played"] = res["w"] + res["d"] + res["l"]

    xg_for = shots.groupby("team")["xg"].sum()
    xg_against = shots.groupby("opponent")["xg"].sum()
    res["xg_for"] = res["team"].map(xg_for).round(1)
    res["xg_against"] = res["team"].map(xg_against).round(1)
    res["xg_diff"] = (res["xg_for"] - res["xg_against"]).round(1)
    # Per-match xG difference (normalizes for unequal match counts)
    res["xgd_per90"] = (res["xg_diff"] / res["played"]).round(2)

    res = res.sort_values("xg_diff", ascending=False).reset_index(drop=True)
    res.insert(0, "rank", range(1, len(res) + 1))
    return res[["rank", "team", "played", "w", "d", "l", "gf", "ga",
                "pts", "xg_for", "xg_against", "xg_diff", "xgd_per90"]]


def match_xg_timeline(shots: pd.DataFrame, match_id: int) -> dict:
    """Return the minute-by-minute cumulative xG curve for both teams."""
    m = shots[shots["match_id"] == match_id].sort_values(
        ["minute", "second"])
    out = {}
    for t in m["team"].unique():
        sub = m[m["team"] == t]
        minutes = np.concatenate([[0], sub["minute"].values])
        cum = np.concatenate([[0], sub["xg"].cumsum().values])
        out[t] = (minutes, cum, sub)
    return out


def model_vs_statsbomb(shots: pd.DataFrame) -> dict:
    """Aggregate-level comparison of the trained model against StatsBomb xG."""
    return {
        "model_xg": float(shots["xg"].sum()),
        "statsbomb_xg": float(shots["statsbomb_xg"].sum()),
        "actual_goals": int(shots["goal"].sum()),
    }
