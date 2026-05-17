"""StatsBomb Open Data downloader.

Pulls FIFA World Cup 2022 match event data from StatsBomb's open-data
repository and caches it locally. On subsequent runs no network request is
made; everything is read back from data/raw/.

Per the StatsBomb Open Data licence, the data is used with attribution
(see README).
"""
from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
# FIFA World Cup 2022
COMPETITION_ID = 43
SEASON_ID = 106


def _get_json(url: str, timeout: int = 60):
    req = urllib.request.Request(url, headers={"User-Agent": "xg-engine/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _cached(path: Path, url: str):
    """Download the file if it is not cached, otherwise read it from disk."""
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    data = _get_json(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    return data


def fetch_matches(raw_dir: Path) -> list[dict]:
    """Return the metadata for every match in the tournament."""
    path = raw_dir / f"matches_{COMPETITION_ID}_{SEASON_ID}.json"
    url = f"{BASE}/matches/{COMPETITION_ID}/{SEASON_ID}.json"
    return _cached(path, url)


def fetch_all_events(matches: list[dict], raw_dir: Path,
                     workers: int = 8) -> dict[int, list]:
    """Download/cache the event data for every match in parallel.

    Returns: {match_id: events_list}
    """
    ev_dir = raw_dir / "events"
    ev_dir.mkdir(parents=True, exist_ok=True)
    match_ids = [m["match_id"] for m in matches]

    missing = [mid for mid in match_ids
               if not (ev_dir / f"{mid}.json").exists()]
    if missing:
        print(f"  downloading {len(missing)} matches "
              f"({len(match_ids) - len(missing)} from cache)...")

    def _one(mid):
        path = ev_dir / f"{mid}.json"
        url = f"{BASE}/events/{mid}.json"
        return mid, _cached(path, url)

    out = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for mid, events in ex.map(_one, match_ids):
            out[mid] = events
    return out


def fetch_all_lineups(matches: list[dict], raw_dir: Path,
                      workers: int = 8) -> dict[int, list]:
    """Download the lineup data for every match (for player display names)."""
    ln_dir = raw_dir / "lineups"
    ln_dir.mkdir(parents=True, exist_ok=True)

    def _one(mid):
        path = ln_dir / f"{mid}.json"
        url = f"{BASE}/lineups/{mid}.json"
        return mid, _cached(path, url)

    out = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for mid, ln in ex.map(_one, [m["match_id"] for m in matches]):
            out[mid] = ln
    return out
