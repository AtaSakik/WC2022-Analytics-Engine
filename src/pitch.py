"""Pitch rendering and visual identity.

The coordinate system follows the StatsBomb standard: a 120 x 80 unit pitch
with the origin at the top-left corner. The attacking direction is always +x
(the goal sits at x=120).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, Rectangle

# --- Pitch constants (StatsBomb) -----------------------------------------
PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
GOAL_X = 120.0
GOAL_Y = 40.0
GOAL_HALF = 4.0          # half goal width -> posts at y=36 and y=44

# --- Visual identity / theme ---------------------------------------------
THEME = {
    "bg": "#0b0f17",        # global background
    "panel": "#101723",      # panel / card surface
    "pitch": "#10202b",      # pitch surface
    "stripe": "#13242f",     # pitch stripe (lighter shade)
    "line": "#33485c",       # pitch markings
    "text": "#f2f5f8",       # primary text
    "muted": "#8FA3B5",      # secondary text
    "faint": "#5b6e80",      # very faint text / gridlines
    "accent": "#3ddc97",     # primary accent (emerald)
    "accent2": "#ff4d6d",    # secondary accent (magenta)
    "accent3": "#ffc857",    # tertiary accent (amber)
    "grid": "#1c2735",
}

# Heat colormap (used by xG / density visuals)
HEAT_COLORS = ["#10202b", "#1f6f8b", "#3ddc97", "#ffc857", "#ff4d6d"]


def apply_theme() -> None:
    """Apply the dark, professional theme to matplotlib globally."""
    plt.rcParams.update({
        "figure.facecolor": THEME["bg"],
        "axes.facecolor": THEME["bg"],
        "savefig.facecolor": THEME["bg"],
        "text.color": THEME["text"],
        "axes.labelcolor": THEME["muted"],
        "axes.edgecolor": THEME["grid"],
        "axes.linewidth": 0.8,
        "xtick.color": THEME["muted"],
        "ytick.color": THEME["muted"],
        "grid.color": THEME["grid"],
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.titlecolor": THEME["text"],
        "figure.dpi": 110,
    })


def figure_header(fig, title: str, subtitle: str = "",
                  x: float = 0.5, y: float = 0.97) -> None:
    """Place a title, accent rule and subtitle at the top of the figure."""
    fig.text(x, y, title, fontsize=17, fontweight="bold",
             color=THEME["text"], ha="center", va="top")
    # Short accent rule beneath the title
    fig.add_artist(Line2D([x - 0.045, x + 0.045], [y - 0.028, y - 0.028],
                          color=THEME["accent"], lw=2.6,
                          transform=fig.transFigure))
    if subtitle:
        fig.text(x, y - 0.052, subtitle, fontsize=10.5,
                 color=THEME["muted"], ha="center", va="top")


def credit(fig, text: str = "Data source: StatsBomb Open Data  ·  "
                            "FIFA World Cup 2022") -> None:
    """Add a source / attribution note to the bottom edge of the figure."""
    fig.text(0.99, 0.012, text, fontsize=8, color=THEME["faint"],
             ha="right", va="bottom", style="italic")


def draw_pitch(ax, half: bool = False, stripes: bool = True) -> None:
    """Draw a StatsBomb pitch onto the given axes.

    When half=True only the attacking half (x: 60-120) is shown.
    """
    line = THEME["line"]
    ax.set_facecolor(THEME["pitch"])

    # Subtle grass-stripe effect (very slight tonal difference)
    if stripes:
        for i in range(6):
            x0 = i * 20
            if i % 2 == 0:
                ax.add_patch(Rectangle((x0, 0), 20, PITCH_WIDTH,
                                       fc=THEME["stripe"], ec="none",
                                       zorder=0))

    # Outer boundary + halfway line
    ax.add_patch(Rectangle((0, 0), PITCH_LENGTH, PITCH_WIDTH,
                           ec=line, fc="none", lw=1.5, zorder=2))
    ax.plot([60, 60], [0, PITCH_WIDTH], color=line, lw=1.3, zorder=2)
    ax.add_patch(Circle((60, 40), 10, ec=line, fc="none", lw=1.3, zorder=2))
    ax.add_patch(Circle((60, 40), 0.5, ec=line, fc=line, zorder=2))

    for side in (0, 1):
        base = 0 if side == 0 else PITCH_LENGTH
        sign = 1 if side == 0 else -1
        # Penalty area (18 yards deep, 44 wide -> y 18-62)
        ax.add_patch(Rectangle((base if side == 0 else base - 18, 18),
                               18, 44, ec=line, fc="none", lw=1.3, zorder=2))
        # Six-yard box
        ax.add_patch(Rectangle((base if side == 0 else base - 6, 30),
                               6, 20, ec=line, fc="none", lw=1.3, zorder=2))
        # Penalty spot
        spot = base + sign * 12
        ax.add_patch(Circle((spot, 40), 0.5, ec=line, fc=line, zorder=2))
        # Penalty arc
        t1, t2 = (-53, 53) if side == 0 else (127, 233)
        ax.add_patch(Arc((spot, 40), 20, 20, theta1=t1, theta2=t2,
                         ec=line, lw=1.3, zorder=2))
        # Goal
        gx = base if side == 0 else base - 2.4
        ax.add_patch(Rectangle((gx, 36), 2.4, 8, ec=THEME["accent"],
                               fc="none", lw=2.4, zorder=3))

    ax.set_xlim((58, 124) if half else (-4, 124))
    ax.set_ylim(-4, 84)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
