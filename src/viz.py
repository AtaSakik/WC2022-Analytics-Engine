"""Visualization layer — a consistent, professional visual identity.

Every chart is saved to the outputs/ folder at high resolution.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from scipy.ndimage import gaussian_filter

from .pitch import (HEAT_COLORS, THEME, apply_theme, credit, draw_pitch,
                    figure_header)

_HEAT = LinearSegmentedColormap.from_list("heat", HEAT_COLORS)
_DIVERGING = LinearSegmentedColormap.from_list(
    "div", [THEME["accent2"], "#3a4a5c", THEME["accent"]])


def _panel(ax) -> None:
    """Give an analytical panel a thin, modern frame look."""
    ax.set_facecolor(THEME["panel"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(THEME["grid"])
    ax.grid(alpha=0.18, lw=0.7)
    ax.tick_params(length=0)


def _save(fig, path) -> None:
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor=THEME["bg"])
    plt.close(fig)
    print(f"  + {path.name}")


# --------------------------------------------------------------------------
def shot_map(shots: pd.DataFrame, player: str, path) -> None:
    """A player's shot map across the whole tournament."""
    apply_theme()
    sub = shots[shots["player"] == player]
    fig, ax = plt.subplots(figsize=(11, 8.2))
    fig.subplots_adjust(top=0.84, bottom=0.06)
    draw_pitch(ax, half=True)

    goals = sub[sub["goal"] == 1]
    misses = sub[sub["goal"] == 0]
    ax.scatter(misses["x"], misses["y"], s=misses["xg"] * 1300 + 40,
               facecolor="none", edgecolor=THEME["muted"], lw=1.4,
               alpha=0.8, zorder=4, label="Missed / saved")
    sc = ax.scatter(goals["x"], goals["y"], s=goals["xg"] * 1300 + 70,
                    c=goals["xg"], cmap=_HEAT, vmin=0, vmax=0.6,
                    edgecolor=THEME["text"], lw=1.1, zorder=5, label="Goal")

    cbar = fig.colorbar(sc, ax=ax, fraction=0.030, pad=0.02)
    cbar.set_label("xG per shot", color=THEME["muted"])
    cbar.ax.tick_params(colors=THEME["muted"])

    g, xg = int(sub["goal"].sum()), sub["xg"].sum()
    figure_header(
        fig, f"{player}",
        f"FIFA World Cup 2022  ·  Shot Map  ·  "
        f"{len(sub)} shots   {xg:.2f} xG   {g} goals   "
        f"xG diff {g - xg:+.2f}")
    ax.legend(loc="lower left", facecolor=THEME["panel"],
              edgecolor=THEME["grid"], labelcolor=THEME["text"], fontsize=9)
    credit(fig)
    _save(fig, path)


def shot_heatmap(shots: pd.DataFrame, path) -> None:
    """Tournament-wide shot-density heatmap."""
    apply_theme()
    fig, ax = plt.subplots(figsize=(11, 8.2))
    fig.subplots_adjust(top=0.84, bottom=0.06)

    H, _, _ = np.histogram2d(shots["x"], shots["y"], bins=(50, 34),
                             range=[[60, 120], [0, 80]])
    H = gaussian_filter(H, sigma=1.5)
    im = ax.imshow(H.T, origin="lower", extent=(60, 120, 0, 80), cmap=_HEAT,
                   alpha=0.92, aspect="equal", interpolation="bilinear",
                   zorder=1)
    draw_pitch(ax, half=True, stripes=False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
    cbar.set_label("Shot frequency (smoothed)", color=THEME["muted"],
                   fontsize=8.5)
    cbar.ax.tick_params(colors=THEME["muted"], labelsize=7)
    cbar.outline.set_edgecolor(THEME["grid"])

    goal_pct = shots["goal"].mean() * 100
    figure_header(fig, "Shot Density — Tournament-wide",
                  f"{len(shots):,} shots  ·  goal rate {goal_pct:.1f}%  ·  "
                  f"density concentrates centrally in front of goal")
    credit(fig)
    _save(fig, path)


def xg_model_eval(xgm, path) -> None:
    """xG model validation panel (2x2)."""
    apply_theme()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 11.5))
    fig.subplots_adjust(top=0.85, bottom=0.07, hspace=0.34, wspace=0.24)
    ed, mt = xgm.eval_data, xgm.metrics

    # 1) Calibration
    ax = axes[0, 0]
    _panel(ax)
    ax.plot([0, 1], [0, 1], "--", color=THEME["faint"], lw=1)
    ax.plot(ed["cal_pred"], ed["cal_true"], "o-", color=THEME["accent"],
            lw=2.4, ms=6, mec=THEME["bg"])
    ax.set(title="Calibration Curve", xlabel="Predicted xG",
           ylabel="Observed goal rate")
    ax.text(0.04, 0.9, f"Brier  {mt['brier']:.4f}", color=THEME["accent3"],
            transform=ax.transAxes, fontweight="bold")

    # 2) ROC
    ax = axes[0, 1]
    _panel(ax)
    ax.plot([0, 1], [0, 1], "--", color=THEME["faint"], lw=1)
    ax.plot(ed["fpr"], ed["tpr"], color=THEME["accent2"], lw=2.6)
    ax.fill_between(ed["fpr"], ed["tpr"], color=THEME["accent2"], alpha=0.13)
    ax.set(title="ROC Curve", xlabel="False positive rate",
           ylabel="True positive rate")
    ax.text(0.42, 0.12, f"AUC  {mt['auc']:.3f}", color=THEME["accent"],
            fontsize=13, fontweight="bold", transform=ax.transAxes)

    # 3) Feature importance
    ax = axes[1, 0]
    _panel(ax)
    imp = xgm.importances
    ax.barh(imp.index, imp.values, color=THEME["accent"], height=0.7)
    ax.set(title="Feature Importance", xlabel="Relative importance")
    ax.grid(alpha=0.18, axis="x")

    # 4) Model vs StatsBomb xG
    ax = axes[1, 1]
    _panel(ax)
    ax.plot([0, 1], [0, 1], "--", color=THEME["faint"], lw=1)
    ax.scatter(ed["sb_test"], ed["p_test"], s=16, c=THEME["accent3"],
               alpha=0.45, edgecolor="none")
    ax.set(title="Our model vs StatsBomb xG", xlim=(0, 1), ylim=(0, 1),
           xlabel="StatsBomb xG", ylabel="Our model xG")
    ax.text(0.04, 0.88, f"Correlation  {mt['agreement_corr']:.3f}\n"
            f"Mean diff    {mt['agreement_mae']:.4f}",
            color=THEME["accent"], transform=ax.transAxes, fontsize=9.5)

    figure_header(
        fig, "Expected Goals (xG) Model — Validation Report",
        f"Trained on {mt['n_shots']} real shots  ·  "
        f"StatsBomb reference model: AUC {mt['sb_auc']:.3f}",
        y=0.985)
    credit(fig)
    _save(fig, path)


def xg_race(timeline: dict, title: str, path) -> None:
    """Cumulative xG race for a single match."""
    apply_theme()
    fig, ax = plt.subplots(figsize=(12.5, 7))
    fig.subplots_adjust(top=0.82, bottom=0.1)
    _panel(ax)

    colors = [THEME["accent"], THEME["accent2"]]
    max_min = 90
    for (team, (mins, cum, sub)), col in zip(timeline.items(), colors):
        ax.step(mins, cum, where="post", color=col, lw=2.8, label=team)
        ax.fill_between(mins, cum, step="post", color=col, alpha=0.10)
        max_min = max(max_min, mins.max())
        for _, gs in sub[sub["goal"] == 1].iterrows():
            cv = sub[(sub["minute"] < gs["minute"]) |
                     ((sub["minute"] == gs["minute"]) &
                      (sub["second"] <= gs["second"]))]["xg"].sum()
            ax.scatter(gs["minute"], cv, s=180, color=col,
                       edgecolor=THEME["text"], lw=1.6, zorder=6)
            ax.annotate(f" {gs['player_short']} {gs['minute']}'",
                        (gs["minute"], cv), color=col, fontsize=8.5,
                        fontweight="bold", va="bottom")

    ax.set(xlim=(0, max_min + 3), xlabel="Minute",
           ylabel="Cumulative xG")
    ax.legend(facecolor=THEME["panel"], edgecolor=THEME["grid"],
              labelcolor=THEME["text"], fontsize=11, loc="upper left")
    figure_header(fig, "xG Race", title)
    credit(fig)
    _save(fig, path)


def pass_network(positions, pairs, names, team, subtitle, path) -> None:
    """A team's pass network for a single match."""
    apply_theme()
    fig, ax = plt.subplots(figsize=(12, 8.4))
    fig.subplots_adjust(top=0.84, bottom=0.04)
    draw_pitch(ax, half=False)

    if pairs:
        mx = max(pairs.values())
        for (p1, p2), w in pairs.items():
            if p1 not in positions or p2 not in positions:
                continue
            if w < mx * 0.2:
                continue
            a, b = positions[p1], positions[p2]
            ax.plot([a[0], b[0]], [a[1], b[1]], color=THEME["accent"],
                    lw=0.8 + 5.5 * w / mx, alpha=0.2 + 0.55 * w / mx,
                    zorder=4, solid_capstyle="round")

    # Node size = a player's total pass involvement
    involve = {p: 0 for p in positions}
    for (p1, p2), w in pairs.items():
        if p1 in involve:
            involve[p1] += w
        if p2 in involve:
            involve[p2] += w
    mxi = max(involve.values()) if involve else 1

    for p, loc in positions.items():
        sz = 340 + 1100 * involve.get(p, 0) / mxi
        ax.scatter(loc[0], loc[1], s=sz, color=THEME["accent3"],
                   edgecolor=THEME["text"], lw=1.7, zorder=5)
        ax.text(loc[0], loc[1] - 4.4, names[p], ha="center",
                color=THEME["text"], fontsize=8.6, fontweight="bold",
                zorder=6)

    ax.annotate("", xy=(105, -2.5), xytext=(15, -2.5),
                arrowprops=dict(arrowstyle="-|>", color=THEME["faint"]))
    ax.text(60, -6.5, "attacking direction", ha="center",
            color=THEME["faint"], fontsize=9, style="italic")
    figure_header(fig, f"{team} — Pass Network", subtitle)
    credit(fig)
    _save(fig, path)


def player_radar(ratings: pd.DataFrame, players: list[str], path) -> None:
    """Multi-metric radar comparison of selected players."""
    apply_theme()
    cols = ["goals", "np_xg", "xa", "shots", "xg_diff"]
    labels = ["Goals", "Non-penalty xG", "xA", "Shots",
              "Finishing\nover xG"]
    norm = ratings.copy()
    for c in cols:
        lo, hi = norm[c].min(), norm[c].max()
        norm[c + "_n"] = (norm[c] - lo) / (hi - lo + 1e-9)

    angles = np.linspace(0, 2 * np.pi, len(cols), endpoint=False)
    angles = np.concatenate([angles, [angles[0]]])
    fig, ax = plt.subplots(figsize=(9.5, 10), subplot_kw={"polar": True})
    fig.subplots_adjust(top=0.84, bottom=0.14)
    palette = [THEME["accent"], THEME["accent2"], THEME["accent3"]]

    for player, col in zip(players, palette):
        row = norm[norm["player"] == player]
        if row.empty:
            continue
        r = row.iloc[0]
        vals = [r[c + "_n"] for c in cols] + [r[cols[0] + "_n"]]
        ax.plot(angles, vals, color=col, lw=2.6, label=player)
        ax.fill(angles, vals, color=col, alpha=0.16)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10, color=THEME["text"])
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels([])
    ax.set_ylim(0, 1.05)
    ax.set_facecolor(THEME["panel"])
    ax.spines["polar"].set_color(THEME["grid"])
    ax.grid(color=THEME["grid"])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3,
              facecolor=THEME["panel"], edgecolor=THEME["grid"],
              labelcolor=THEME["text"], fontsize=10)
    figure_header(fig, "Player Profile Comparison",
                  "Metrics normalized to 0-1 across the tournament")
    credit(fig)
    _save(fig, path)


def goals_vs_xg(ratings: pd.DataFrame, path, top_n: int = 14) -> None:
    """Horizontal bar chart: actual goals vs expected goals for top scorers.

    Emerald bar  = player finished above their xG expectation.
    Magenta bar  = player finished below their xG expectation.
    Grey bar     = what the model expected them to score.
    """
    apply_theme()
    sub = (ratings.sort_values("goals", ascending=False)
           .head(top_n)
           .iloc[::-1]  # flip so top scorer renders at the visual top
           .reset_index(drop=True))

    fig, ax = plt.subplots(figsize=(12.5, 8.5))
    fig.subplots_adjust(top=0.85, bottom=0.09, left=0.20, right=0.88)
    _panel(ax)

    y_pos = np.arange(len(sub))
    bar_h = 0.36

    # Background xG bar
    ax.barh(y_pos + bar_h / 2, sub["xg"], height=bar_h,
            color=THEME["muted"], alpha=0.40, label="Expected Goals (xG)",
            zorder=3)

    # Actual goals bar — colour encodes over / under xG
    bar_colors = [THEME["accent"] if g >= x else THEME["accent2"]
                  for g, x in zip(sub["goals"], sub["xg"])]
    ax.barh(y_pos - bar_h / 2, sub["goals"], height=bar_h,
            color=bar_colors, alpha=0.88, zorder=4)

    # Difference annotation at the right of each row
    x_max = max(sub["xg"].max(), sub["goals"].max())
    for i, row in sub.iterrows():
        diff = float(row["goals"]) - float(row["xg"])
        col = THEME["accent"] if diff >= 0 else THEME["accent2"]
        sign = "+" if diff >= 0 else ""
        ax.text(x_max + 0.18, i, f"{sign}{diff:.2f}",
                va="center", ha="left", color=col,
                fontsize=8.5, fontweight="bold")
        ax.text(-0.12, i,
                f"  {int(row['shots'])} shots  {row['xg_per_shot']:.3f} xG/sh",
                va="center", ha="right", color=THEME["faint"],
                fontsize=7.5, transform=ax.get_yaxis_transform())

    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["player"], fontsize=9.5)
    ax.set_xlabel("Goals  /  Expected Goals (xG)")
    ax.set_xlim(0, x_max + 1.6)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    handles = [
        Patch(facecolor=THEME["muted"], alpha=0.40,
              label="Expected Goals (xG)"),
        Patch(facecolor=THEME["accent"], alpha=0.88,
              label="Goals — above xG"),
        Patch(facecolor=THEME["accent2"], alpha=0.88,
              label="Goals — below xG"),
    ]
    ax.legend(handles=handles, loc="lower right",
              facecolor=THEME["panel"], edgecolor=THEME["grid"],
              labelcolor=THEME["text"], fontsize=9)

    figure_header(
        fig, "Goals vs Expected Goals — Top Scorers",
        "Emerald = finishing above expectation  ·  "
        "Magenta = finishing below  ·  diff shown at right")
    credit(fig)
    _save(fig, path)


def team_xg_quadrant(table: pd.DataFrame, path) -> None:
    """Plot teams on an attacking (xG for) vs defensive (xG against) axis."""
    apply_theme()
    fig, ax = plt.subplots(figsize=(12.5, 9))
    fig.subplots_adjust(top=0.85, bottom=0.09)
    _panel(ax)

    xf = table["xg_for"] / table["played"]
    xa = table["xg_against"] / table["played"]
    mx, my = xf.mean(), xa.mean()
    ax.axvline(mx, color=THEME["grid"], lw=1)
    ax.axhline(my, color=THEME["grid"], lw=1)

    sc = ax.scatter(xf, xa, s=table["played"] * 55 + 70,
                    c=table["xgd_per90"], cmap=_DIVERGING,
                    edgecolor=THEME["text"], lw=1, zorder=3)
    for (_, r), fx, fy in zip(table.iterrows(), xf, xa):
        ax.annotate(r["team"], (fx, fy), fontsize=7.5, color=THEME["text"],
                    xytext=(6, 5), textcoords="offset points")

    cbar = fig.colorbar(sc, ax=ax, fraction=0.038, pad=0.02)
    cbar.set_label("Net xG difference per match", color=THEME["muted"])
    cbar.ax.tick_params(colors=THEME["muted"])
    ax.invert_yaxis()  # conceding less xG sits higher = stronger defense
    ax.set(xlabel="xG generated per match   (attacking strength) →",
           ylabel="← xG conceded per match   (defensive strength)")

    # Quadrant labels (transAxes: top = strong defense after y-inversion)
    _qlabel = dict(transform=ax.transAxes, fontsize=8.5, alpha=0.35,
                   color=THEME["text"], style="italic", fontweight="bold")
    ax.text(0.97, 0.97, "DOMINANT", ha="right", va="top", **_qlabel)
    ax.text(0.03, 0.97, "DEFENSIVE", ha="left", va="top", **_qlabel)
    ax.text(0.97, 0.03, "HIGH TEMPO", ha="right", va="bottom", **_qlabel)
    ax.text(0.03, 0.03, "STRUGGLING", ha="left", va="bottom", **_qlabel)

    ax.text(0.985, 0.5, "node size = matches played",
            transform=ax.transAxes, ha="right", va="center",
            color=THEME["faint"], fontsize=8, rotation=90)
    figure_header(fig, "Team Performance Matrix",
                  "FIFA World Cup 2022  ·  attacking and defensive xG balance "
                  "per match played")
    credit(fig)
    _save(fig, path)
