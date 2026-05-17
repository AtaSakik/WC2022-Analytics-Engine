"""Transforms StatsBomb event data into analysis-ready tables.

From the raw JSON events it produces:
  - a shot table (with defensive features derived from freeze-frames)
  - key-pass / assist links
  - a pass network (for a given match + team)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .pitch import GOAL_HALF, GOAL_X, GOAL_Y


# --- Geometry -------------------------------------------------------------
def shot_geometry(x: float, y: float):
    """Return the distance to goal (yards) and the goal-mouth angle (radians)."""
    dx = GOAL_X - x
    dy = abs(y - GOAL_Y)
    distance = float(np.hypot(dx, dy))
    angle = np.arctan2(2 * GOAL_HALF * dx,
                       dx ** 2 + dy ** 2 - GOAL_HALF ** 2)
    if angle < 0:
        angle += np.pi
    return distance, float(angle)


def build_name_map(lineups_by_match: dict) -> dict[int, str]:
    """Build a player_id -> display name (player_nickname) lookup."""
    m = {}
    for lineups in lineups_by_match.values():
        for team in lineups:
            for p in team.get("lineup", []):
                m[p["player_id"]] = p.get("player_nickname") \
                    or p["player_name"]
    return m


def short_name(name: str) -> str:
    """Short label for visuals: drops the first token.

    'Lionel Messi' -> 'Messi', 'Angel Di Maria' -> 'Di Maria'.
    """
    parts = name.split()
    return " ".join(parts[1:]) if len(parts) > 1 else name


def _in_cone(px, py, sx, sy) -> bool:
    """Is point (px,py) inside the triangle of shooter (sx,sy) and the posts?"""
    ax, ay, bx, by = GOAL_X, GOAL_Y - GOAL_HALF, GOAL_X, GOAL_Y + GOAL_HALF

    def sign(x1, y1, x2, y2, x3, y3):
        return (x1 - x3) * (y2 - y3) - (x2 - x3) * (y1 - y3)

    d1 = sign(px, py, sx, sy, ax, ay)
    d2 = sign(px, py, ax, ay, bx, by)
    d3 = sign(px, py, bx, by, sx, sy)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)


def _freeze_features(shot_loc, freeze_frame):
    """Extract defensive-pressure features from the freeze-frame.

    Returns: (defenders_in_cone, goalkeeper_distance, nearest_defender)
    """
    sx, sy = shot_loc
    if not freeze_frame:
        return 0, 6.0, 8.0
    in_cone = 0
    gk_dist = np.nan
    nearest = np.inf
    for ff in freeze_frame:
        if ff.get("teammate", True):
            continue  # opponents only
        lx, ly = ff["location"]
        pos = ff.get("position", {}).get("name", "")
        if pos == "Goalkeeper":
            gk_dist = float(np.hypot(GOAL_X - lx, GOAL_Y - ly))
            continue
        nearest = min(nearest, float(np.hypot(lx - sx, ly - sy)))
        if _in_cone(lx, ly, sx, sy):
            in_cone += 1
    if np.isnan(gk_dist):
        gk_dist = 6.0
    if not np.isfinite(nearest):
        nearest = 8.0
    return in_cone, round(gk_dist, 2), round(nearest, 2)


# --- Shot table -----------------------------------------------------------
def parse_shots(matches: list[dict], events_by_match: dict,
                name_map: dict | None = None) -> pd.DataFrame:
    """Extract every shot in the tournament into a single table."""
    meta = {m["match_id"]: m for m in matches}
    name_map = name_map or {}
    rows = []

    for mid, events in events_by_match.items():
        m = meta[mid]
        home = m["home_team"]["home_team_name"]
        away = m["away_team"]["away_team_name"]
        stage = m["competition_stage"]["name"]
        match_name = f"{home} {m['home_score']}-{m['away_score']} {away}"

        # Assist links live on the pass side: assisted_shot_id -> pass
        assist_by_shot = {}
        for e in events:
            if e["type"]["name"] != "Pass":
                continue
            sid = e["pass"].get("assisted_shot_id")
            if sid:
                assist_by_shot[sid] = e

        for e in events:
            if e["type"]["name"] != "Shot":
                continue
            if e.get("period") == 5:
                continue  # exclude penalty shootout shots
            s = e["shot"]
            loc = e.get("location")
            if not loc:
                continue
            x, y = float(loc[0]), float(loc[1])
            dist, angle = shot_geometry(x, y)
            team = e["team"]["name"]
            opp = away if team == home else home

            in_cone, gk_dist, nearest = _freeze_features(
                (x, y), s.get("freeze_frame"))

            # Key-pass / assist link (pass.assisted_shot_id)
            assister = assist_pid = ""
            assist_x = assist_y = np.nan
            kp = assist_by_shot.get(e["id"])
            if kp:
                assist_pid = kp["player"]["id"]
                assister = name_map.get(assist_pid, kp["player"]["name"])
                p_loc = kp.get("location")
                if p_loc:
                    assist_x, assist_y = float(p_loc[0]), float(p_loc[1])

            pid = e["player"]["id"]
            disp = name_map.get(pid, e["player"]["name"])
            rows.append({
                "match_id": mid, "match": match_name, "stage": stage,
                "team": team, "opponent": opp,
                "player": disp, "player_short": short_name(disp),
                "player_id": pid,
                "position": e.get("position", {}).get("name", ""),
                "minute": e["minute"], "second": e["second"],
                "x": round(x, 2), "y": round(y, 2),
                "distance": round(dist, 2), "angle": round(angle, 4),
                "body_part": s.get("body_part", {}).get("name", "Other"),
                "technique": s.get("technique", {}).get("name", "Normal"),
                "shot_type": s.get("type", {}).get("name", "Open Play"),
                "play_pattern": e.get("play_pattern", {}).get(
                    "name", "Regular Play"),
                "first_time": int(bool(s.get("first_time", False))),
                "under_pressure": int(bool(e.get("under_pressure", False))),
                "defenders_in_cone": in_cone,
                "gk_dist": gk_dist, "nearest_def": nearest,
                # Shot-zone flags (StatsBomb 120×80 coordinate system)
                "in_penalty_area": int(x >= 102.0 and 18.0 <= y <= 62.0),
                "in_6yard_box": int(x >= 114.0 and 30.0 <= y <= 50.0),
                "is_assisted": int(bool(kp)),
                "statsbomb_xg": round(float(s.get("statsbomb_xg", 0.0)), 4),
                "goal": int(s.get("outcome", {}).get("name") == "Goal"),
                "assister": assister, "assist_player_id": assist_pid,
                "assist_x": assist_x, "assist_y": assist_y,
            })

    df = pd.DataFrame(rows)
    return df.sort_values(["match_id", "minute", "second"]).reset_index(
        drop=True)


# --- Pass network ---------------------------------------------------------
def build_pass_network(events: list[dict], team: str,
                       name_map: dict | None = None):
    """Build the pass network for a given match + team.

    Uses completed passes up to the team's first substitution (the standard
    pass-network method). Nodes are keyed by player id.
    Returns: (positions, pass_counts, names)
    """
    name_map = name_map or {}
    # Minute of the first substitution
    first_sub = np.inf
    for e in events:
        if e["type"]["name"] == "Substitution" and e["team"]["name"] == team:
            first_sub = min(first_sub, e["minute"])

    locs: dict[int, list] = {}
    pair: dict[tuple, int] = {}
    for e in events:
        if e["type"]["name"] != "Pass" or e["team"]["name"] != team:
            continue
        if e["minute"] >= first_sub:
            continue
        if "outcome" in e["pass"]:
            continue  # incomplete pass
        passer = e["player"]["id"]
        recipient = e["pass"].get("recipient", {}).get("id")
        if not recipient:
            continue
        loc = e.get("location")
        if loc:
            locs.setdefault(passer, []).append(loc)
            end = e["pass"].get("end_location")
            if end:
                locs.setdefault(recipient, []).append(end)
        key = tuple(sorted([passer, recipient]))
        pair[key] = pair.get(key, 0) + 1

    positions = {p: np.mean(v, axis=0) for p, v in locs.items() if v}
    names = {p: short_name(name_map.get(p, str(p))) for p in positions}
    return positions, pair, names
