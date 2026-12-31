"""
Shared figure style for the figure scripts (graph_figures.py, rl_figures.py);
they render into paper_files/figures/, which is gitignored and regenerated.

The validated reference palette, light mode on surface #fcfcfb: categorical
slots in fixed order (never cycled), status colours reserved for
good / warning / serious / critical, text in ink tokens rather than series
colours. Slots 3 and 4 fall below 3:1 against the surface, so every chart
using them carries visible value labels.

OKABE-ITO
---------
The colourblind-safe palette of Okabe & Ito (2008), eight colours:

    black #000000, orange #E69F00, sky blue #56B4E9, bluish green #009E73,
    yellow #F0E442, blue #0072B2, vermillion #D55E00, reddish purple #CC79A7

**matplotlib 3.11 ships it, as a colour SEQUENCE, not a style sheet** --
``matplotlib.color_sequences["okabe_ito"]``, all eight in that canonical
order (verified against the list above). Note the underscore: it is
``okabe_ito``, not ``okabe-ito``, and it is not in ``plt.style.available``,
so looking there finds nothing. ``OKABE_ITO`` below is read straight out of
that registry, with the literal list only as a fallback for matplotlib
< 3.11.

Not to be confused with the near misses: ``seaborn-v0_8-colorblind`` is
Okabe-Ito with black and orange dropped and the rest reordered (six of
eight, so slot *n* is not Okabe-Ito's slot *n*); ``tableau-colorblind10``
is a different palette; ``petroff6/8/10`` are Petroff's, also
colourblind-safe, also not Okabe-Ito.

``use_okabe_ito()`` applies it. ``ggplot=True`` (the default) takes
matplotlib's built-in ``ggplot`` style as the base -- grey panel, white
grid, white figure -- and then REPLACES its colour cycle, which is its own
seven-colour set (#E24A33, #348ABD, ...) and is not colourblind-safe.

Two cautions when picking from it by hand:
  - yellow #F0E442 is ~1.1:1 against white: fine as a fill with a dark
    edge, never for a line, a thin mark or text.
  - sky blue #56B4E9 and blue #0072B2 are the one pair that can read as a
    shade of each other in print; keep them apart in the same panel.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
S1, S2, S3, S4, S5, S6, S7, S8 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"
SERIES = [S1, S2, S3, S4, S5, S6, S7, S8]
GOOD, WARN, SERIOUS, CRIT = "#0ca30c", "#fab219", "#ec835a", "#d03b3b"

# --- Okabe-Ito (see the docstring) ---------------------------------------
try:                                                    # matplotlib >= 3.11
    from matplotlib.colors import to_hex as _to_hex
    OKABE_ITO = [_to_hex(c).upper() for c in matplotlib.color_sequences["okabe_ito"]]
except (AttributeError, KeyError):                      # older matplotlib
    OKABE_ITO = ["#000000", "#E69F00", "#56B4E9", "#009E73",
                 "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]

OI_BLACK, OI_ORANGE, OI_SKY, OI_GREEN, OI_YELLOW, OI_BLUE, OI_VERMILLION, OI_PURPLE = OKABE_ITO

# The cycle drops black: as a series colour it collides with axis text and
# with every "ink" token in this module. Keep black for text and rules.
OKABE_ITO_CYCLE = [OI_BLUE, OI_ORANGE, OI_GREEN, OI_VERMILLION, OI_SKY, OI_PURPLE, OI_YELLOW]


def use_okabe_ito(ggplot: bool = True, rc: dict | None = None) -> dict:
    """Apply the Okabe-Ito template; returns the rcParams it set.

    ``ggplot``: start from matplotlib's built-in ggplot style, then override
    its colour cycle (ggplot's own is not colourblind-safe). Call before
    building a figure -- it writes plt.rcParams.
    """
    from cycler import cycler
    if ggplot:
        plt.style.use("ggplot")
    out = {"axes.prop_cycle": cycler(color=OKABE_ITO_CYCLE),
           "font.family": RC["font.family"], "axes.titleweight": "bold"}
    out.update(rc or {})
    plt.rcParams.update(out)
    return out


RC = {
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 11, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.titlecolor": INK, "axes.titlesize": 13, "axes.titleweight": "bold",
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
}
plt.rcParams.update(RC)
W, H = 13.33, 7.5                                       # 16:9 slide


def rate_axis(ax, label="correct"):
    """0-1 rate axis: recessive horizontal grid, no vertical lines."""
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", ".25", ".5", ".75", "1"])
    ax.set_ylabel(label)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def bar_labels(ax, bars, fmt="{:.2f}", dy=0.015, size=8.5, colour=INK2):
    """Visible value labels: required relief for the low-contrast slots."""
    for b in bars:
        h = b.get_height()
        if h == h:                                      # not NaN
            ax.text(b.get_x() + b.get_width() / 2, h + dy, fmt.format(h), ha="center", va="bottom",
                    fontsize=size, color=colour)


#: Where figures the paper actually uses are kept. paper_files/ is a separate
#: git repository (the paper itself) that this one ignores wholesale, and its
#: own .gitignore drops figures/ while keeping main_paper_figures/ -- so this
#: is the short list of figures the paper includes, committed to the paper's
#: history because a clone of it cannot rebuild them without this repository
#: beside it. Pass it as ``also=[PAPER_FIGURES]`` from a script whose figure is
#: in the paper, and only then, so the folder does not become a second dump of
#: all thirty.
PAPER_FIGURES = Path(__file__).resolve().parent.parent / "paper_files" / "main_paper_figures"


def seed_dots(ax, x, values, colour=INK, size=13):
    """Per-seed points over a mean bar: the spread is the honest error bar."""
    for v in values:
        ax.scatter([x], [v], s=size, color=colour, zorder=5, lw=0.6, edgecolor=SURFACE)


def save(fig, out, name: str, dpi: int = 200, also=None):
    """Write <out>/<name>.png, and a second copy to each directory in `also`.

    `also` exists for the figures the paper actually uses. The usual output
    directory is paper_files/figures/, which no repository tracks, so a figure
    that lives only there cannot be recovered on another machine. Passing
    also=[PAPER_FIGURES] writes the tracked copy in the same call, so the two
    cannot drift: re-running the script updates both or neither.
    """
    out = Path(out)
    targets = [out] + [Path(p) for p in (also or [])]
    for d in targets:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{name}.png", dpi=dpi, bbox_inches="tight", pad_inches=0.25)
        print(f"  {d / f'{name}.png'}")
    plt.close(fig)


__all__ = ["SURFACE", "INK", "INK2", "MUTED", "GRID", "AXIS", "SERIES", "S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8",
           "GOOD", "WARN", "SERIOUS", "CRIT", "W", "H", "RC", "rate_axis", "bar_labels", "seed_dots", "save", "plt",
           "OKABE_ITO", "OKABE_ITO_CYCLE", "use_okabe_ito", "PAPER_FIGURES",
           "OI_BLACK", "OI_ORANGE", "OI_SKY", "OI_GREEN", "OI_YELLOW", "OI_BLUE", "OI_VERMILLION", "OI_PURPLE"]
