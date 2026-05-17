"""Opta Football Intelligence — end-to-end xG analytics pipeline.

Real data: StatsBomb Open Data, FIFA World Cup 2022 (64 matches).

Run:
    pip install -r requirements.txt
    python main.py

Steps:
  1. Download / cache the StatsBomb open data
  2. Extract shots and defensive features from the event data
  3. Train an xG model on real shots and benchmark it against StatsBomb xG
  4. Compute player ratings, xA and the team xG table
  5. Produce 7 professional visualizations
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import fetch, metrics, parse, viz
from src.model import train_xg_model

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
OUT_DIR = ROOT / "outputs"


def _hr(title: str) -> None:
    print("\n" + "=" * 66)
    print(f"  {title}")
    print("=" * 66)


def main() -> None:
    for d in (DATA_DIR, RAW_DIR, OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)
    SEED = 42

    _hr("1/4  FETCHING STATSBOMB OPEN DATA")
    matches = fetch.fetch_matches(RAW_DIR)
    events = fetch.fetch_all_events(matches, RAW_DIR)
    lineups = fetch.fetch_all_lineups(matches, RAW_DIR)
    name_map = parse.build_name_map(lineups)
    print(f"  Tournament    : FIFA World Cup 2022")
    print(f"  Matches       : {len(matches)}")
    print(f"  Total events  : {sum(len(e) for e in events.values()):,}")
    print(f"  Roster records: {len(name_map)} players")

    _hr("2/4  EVENT DATA -> SHOT TABLE")
    shots = parse.parse_shots(matches, events, name_map)
    print(f"  Shots         : {len(shots)}")
    print(f"  Goals         : {int(shots['goal'].sum())}")
    print(f"  Players       : {shots['player'].nunique()}")
    print(f"  'Defenders in cone' feature derived from freeze-frames")

    _hr("3/4  TRAINING THE xG MODEL")
    xgm = train_xg_model(shots, seed=SEED)
    shots["xg"] = xgm.predict(shots)
    m = xgm.metrics
    print(f"  Training set  : {m['n_shots']} shots (penalties excluded)")
    print(f"  ROC AUC       : {m['auc']:.3f}   "
          f"(StatsBomb model: {m['sb_auc']:.3f})")
    print(f"  Brier score   : {m['brier']:.4f}  "
          f"(StatsBomb model: {m['sb_brier']:.4f})")
    print(f"  Log loss      : {m['log_loss']:.4f}")
    print(f"  Correlation with StatsBomb xG : {m['agreement_corr']:.3f}")
    print(f"  Mean diff vs StatsBomb xG     : {m['agreement_mae']:.4f}")
    cmp = metrics.model_vs_statsbomb(shots)
    print(f"  Model xG total      : {cmp['model_xg']:.1f}")
    print(f"  StatsBomb xG total  : {cmp['statsbomb_xg']:.1f}")
    print(f"  Actual goals        : {cmp['actual_goals']}")

    _hr("4/4  ADVANCED METRICS + VISUALS")
    ratings = metrics.player_ratings(shots)
    table = metrics.team_table(shots, matches)

    print("\n  -- MOST PRODUCTIVE PLAYERS (xG + xA, top 8) --")
    print(f"  {'Player':<24}{'Team':<14}{'Sh':>5}{'G':>5}"
          f"{'xG':>7}{'xA':>7}{'xG+xA':>8}")
    for _, r in ratings.head(8).iterrows():
        print(f"  {r['player'][:23]:<24}{r['team'][:13]:<14}"
              f"{int(r['shots']):>5}{int(r['goals']):>5}"
              f"{r['xg']:>7}{r['xa']:>7}{r['xg_xa']:>8}")

    clinical = ratings.sort_values("xg_diff", ascending=False).iloc[0]
    print(f"\n  Most clinical finisher : {clinical['player']} "
          f"-> {clinical['xg_diff']:+.2f} goals over xG")

    print("\n  -- TEAM xG RANKING (top 6) --")
    print(f"  {'#':>2} {'Team':<16}{'P':>3}{'xGF':>7}{'xGA':>7}{'xGD':>8}")
    for _, r in table.head(6).iterrows():
        print(f"  {r['rank']:>2} {r['team']:<16}{r['played']:>3}"
              f"{r['xg_for']:>7}{r['xg_against']:>7}{r['xg_diff']:>+8}")

    # Save outputs
    shots.to_csv(DATA_DIR / "shots.csv", index=False)
    ratings.to_csv(DATA_DIR / "player_ratings.csv", index=False)
    table.to_csv(DATA_DIR / "team_table.csv", index=False)
    print(f"\n  CSV outputs -> {DATA_DIR}")

    # --- Visuals ----------------------------------------------------------
    print()
    top_scorer = ratings.sort_values(["goals", "xg"],
                                     ascending=False).iloc[0]["player"]
    viz.shot_map(shots, top_scorer, OUT_DIR / "01_shot_map.png")
    viz.shot_heatmap(shots, OUT_DIR / "02_shot_heatmap.png")
    viz.xg_model_eval(xgm, OUT_DIR / "03_xg_model_eval.png")

    # Locate the final
    final = next(m for m in matches
                 if m["competition_stage"]["name"] == "Final")
    fid = final["match_id"]
    fhome = final["home_team"]["home_team_name"]
    faway = final["away_team"]["away_team_name"]
    flabel = (f"{fhome} {final['home_score']}-{final['away_score']} "
              f"{faway}  ·  Final")
    timeline = metrics.match_xg_timeline(shots, fid)
    viz.xg_race(timeline, flabel, OUT_DIR / "04_xg_race.png")

    pos, pairs, names = parse.build_pass_network(events[fid], fhome,
                                                 name_map)
    viz.pass_network(pos, pairs, names, fhome,
                     f"{flabel}  ·  completed passes until first substitution",
                     OUT_DIR / "05_pass_network.png")

    top3 = ratings.sort_values("goal_contrib",
                               ascending=False)["player"].head(3).tolist()
    viz.player_radar(ratings, top3, OUT_DIR / "06_player_radar.png")
    viz.team_xg_quadrant(table, OUT_DIR / "07_team_xg_quadrant.png")
    viz.goals_vs_xg(ratings, OUT_DIR / "08_goals_vs_xg.png")

    _hr("DONE")
    print(f"  8 charts    -> {OUT_DIR}")
    print(f"  3 datasets  -> {DATA_DIR}")
    print(f"  Shot-map player : {top_scorer}")
    print(f"  Featured match  : {flabel}\n")


if __name__ == "__main__":
    main()
