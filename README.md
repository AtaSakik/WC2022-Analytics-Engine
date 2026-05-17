# wc2022-analytics-engine
### FIFA World Cup 2022 — Football Intelligence Pipeline

> An end-to-end football analytics engine built on **real** StatsBomb open
> match-event data — reconstructing, from scratch, the core intelligence product
> of providers like Opta and StatsBomb: xG modelling, player ratings, xA, team
> performance matrices, pass networks and 8 professional visualisations.

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![Data](https://img.shields.io/badge/Data-StatsBomb%20Open%20Data-00B04F)
![License](https://img.shields.io/badge/License-MIT-yellow)
![Coverage](https://img.shields.io/badge/Tournament-FIFA%20World%20Cup%202022-red)

---

## What it builds

| Capability | Detail |
|---|---|
| **xG model** | 16-feature gradient-boosted classifier, isotonically calibrated, benchmarked directly against StatsBomb's production model |
| **Freeze-frame analysis** | Defensive context (shot-cone pressure, goalkeeper distance, nearest defender) derived from the position of every player on the pitch at the moment of each shot |
| **Player intelligence** | Goals, xG, non-penalty xG, xA, key passes, finishing over/under xG |
| **Team intelligence** | xG for/against/diff, per-90 normalised, luck-adjusted strength matrix |
| **8 professional charts** | Shot map, density heatmap, model validation panel, xG race, pass network, player radar, team quadrant matrix, goals vs xG |

---

## Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/wc2022-analytics-engine.git
cd wc2022-analytics-engine

pip install -r requirements.txt
python main.py
```

The first run downloads ~35 MB of StatsBomb JSON and caches it under `data/raw/`.
Every subsequent run reads from disk — no internet required.

---

## Pipeline

```
StatsBomb Open Data (GitHub)
        │
        ▼
┌──────────────┐    ┌───────────────┐    ┌──────────────────┐
│  src/fetch   │───▶│  src/parse    │───▶│  src/model       │
│  Parallel    │    │  Shot table   │    │  GBM + isotonic  │
│  download    │    │  + freeze-    │    │  calibration     │
│  + caching   │    │  frame feats  │    │  xG predictions  │
└──────────────┘    └───────────────┘    └──────────────────┘
                                                  │
                            ┌─────────────────────┘
                            ▼
              ┌──────────────────────────┐
              │       src/metrics        │
              │  Player ratings · xA    │
              │  Team xG table          │
              │  Match timeline         │
              └──────────────────────────┘
                            │
                            ▼
              ┌──────────────────────────┐
              │        src/viz           │
              │  8 professional charts  │
              └──────────────────────────┘
```

---

## xG Model

### Features (16 total)

| Category | Features |
|---|---|
| **Geometry** | Distance to goal, goal-mouth angle |
| **Shot type** | Header, other body part, volley / overhead kick |
| **Context** | First-time shot, under pressure, key-pass assisted |
| **Shot zones** | In penalty area, in 6-yard box |
| **Freeze-frame** | Defenders in shot cone, goalkeeper distance from line, nearest defender |
| **Possession origin** | From corner, from free kick, from counter-attack |

### Architecture

```
GradientBoostingClassifier(n_estimators=220, max_depth=3, lr=0.05, subsample=0.85)
        └─▶ CalibratedClassifierCV(method="isotonic", cv=5)
```

Penalties are assigned a fixed xG of **0.79** (the historical conversion rate)
and excluded from training to avoid contaminating open-play probability estimates.

### Performance (FIFA World Cup 2022)

| Metric | Our model | StatsBomb |
|---|---|---|
| ROC-AUC | **0.791** | 0.809 |
| Brier score | **0.078** | 0.072 |
| Log loss | **0.277** | — |
| Correlation with StatsBomb xG | **0.752** | — |
| Mean absolute difference | **0.047** | — |
| Tournament xG total | **166.3** | 155.9 (actual goals: 169) |

The model is trained and evaluated on the same real shots StatsBomb used to build
their own model, making the comparison direct and meaningful.

---

## Output Gallery

| File | Chart |
|---|---|
| `01_shot_map.png` | Tournament top-scorer shot map — bubble size = xG, colour = goal/miss |
| `02_shot_heatmap.png` | Tournament-wide shot density with smoothed heatmap overlay |
| `03_xg_model_eval.png` | 4-panel validation: calibration curve, ROC, feature importance, vs StatsBomb |
| `04_xg_race.png` | Minute-by-minute cumulative xG race for the Final (ARG 3–3 FRA) |
| `05_pass_network.png` | Argentina pass network — real average positions, edge weight = pair volume |
| `06_player_radar.png` | Multi-metric radar comparing the tournament's top contributors |
| `07_team_xg_quadrant.png` | All 32 teams on an attacking × defensive xG matrix |
| `08_goals_vs_xg.png` | Top scorers: actual goals vs expected goals, over/underperformance flagged |

---

## Key Results (FIFA World Cup 2022)

- **64 matches · 234,652 events · 1,453 shots** (penalty shootouts excluded)
- **Lionel Messi**: highest combined xG + xA (8.67), most creative player in the tournament
- **Kylian Mbappé**: most clinical finisher — **+2.49 goals over xG** in 31 shots
- **Argentina** (champions): highest xGD (+8.5), dominant across all 7 matches
- **Model vs StatsBomb**: xG totals within 7% at tournament scale (166.3 vs 155.9), 169 actual goals

---

## Project Structure

```
wc2022-analytics-engine/
├── main.py                  # Pipeline entry point
├── requirements.txt
├── src/
│   ├── fetch.py             # Parallel StatsBomb data download + caching
│   ├── parse.py             # Shot table + freeze-frame feature extraction
│   ├── model.py             # xG model training + evaluation
│   ├── metrics.py           # Player ratings, xA, team table, match timeline
│   ├── viz.py               # 8 professional visualizations
│   └── pitch.py             # Pitch renderer + dark visual theme
├── data/
│   ├── raw/                 # Cached StatsBomb JSON (gitignored)
│   ├── shots.csv            # All tournament shots with xG predictions
│   ├── player_ratings.csv   # Per-player xG / xA / finishing table
│   └── team_table.csv       # Team xG summary (32 teams)
└── outputs/                 # Generated PNG charts (gitignored)
```

---

## Metric Glossary

| Metric | Definition |
|---|---|
| **xG** | Expected Goals — the probability a shot becomes a goal given its features |
| **xA** | Expected Assists — the cumulative xG of all shots a player created |
| **np xG** | Non-penalty Expected Goals — xG excluding penalties |
| **xG diff** | Goals − xG. Positive = finishing above statistical expectation |
| **xGD (team)** | xG generated − xG conceded. A luck-adjusted strength indicator |
| **xGD / 90** | xGD normalised per match played |
| **xG / shot** | Average shot quality; identifies efficient attackers vs volume shooters |

---

## Data & License

Match event data © **StatsBomb Services Ltd**.
Used under the [StatsBomb Open Data licence](https://github.com/statsbomb/open-data/blob/master/LICENSE.pdf)
— free for personal, educational and research use with attribution.

This project is released under the **MIT License** — see [`LICENSE`](LICENSE).
