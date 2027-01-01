"""
Figure 17: the seven tasks, one environment.

Drawn on the Okabe-Ito colourblind-safe palette, which matplotlib 3.11 ships
as the colour SEQUENCE ``matplotlib.color_sequences["okabe_ito"]`` (note the
underscore; it is not a style sheet, so it is not in plt.style.available).
Applied here through figstyle.use_okabe_ito(), which takes matplotlib's
ggplot style as the base and replaces its colour cycle, ggplot's own not
being colourblind-safe. See analysis/figstyle.py for the full note.

Seven panels drawing the SAME toy cascade, each marking what that task holds
out -- an unseen gene, cell line, disease variant, inhibitor, agonist,
uncurated gene, or lesion site -- plus a key. The point the figure has to
carry is that the environment, the rollout and the metrics do not change
between panels: only what the agent has not seen does.

The cascade here is a schematic, not a real one (as in 09_mdp.png). A real
cascade at this size is unreadable -- the swept ones run 20-150 reactions --
and the figure is about the task structure, not about any one pathway. The
two routes to the goal are what every panel turns on: a perturbation either
leaves one open, closes both, or opens one that was shut.

    PYTHONPATH=. python analysis/task_figure.py
"""

from __future__ import annotations

from pathlib import Path

from analysis.figstyle import (AXIS, INK, INK2, MUTED, OI_BLUE, OI_GREEN, OI_ORANGE, OI_PURPLE, OI_SKY,
                               OI_VERMILLION, PAPER_FIGURES, plt, save, use_okabe_ito)

use_okabe_ito()                                         # ggplot base + Okabe-Ito, see figstyle

# Semantic roles, each a distinct Okabe-Ito slot. Five of the eight: black is
# reserved for text, yellow is too faint for a mark, and sky blue is kept out
# because it reads as a shade of the goal's blue at this size.
SURFACE = "#ffffff"                                     # ggplot's figure face
CRIT = OI_VERMILLION                                    # cut / absent / blocked
GOOD = OI_GREEN                                         # forced to fire, and the route that works
S1 = OI_BLUE                                            # the goal
S3 = OI_GREEN                                           # the route
S7 = OI_PURPLE                                          # unwired
WARN = OI_ORANGE                                        # annotations
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

OUT = Path(__file__).resolve().parent.parent / "paper_files" / "figures"

# --- the toy cascade ------------------------------------------------------
# Two routes from r0 to the goal r3: the long one through r1, r2 and the
# short one through r4. Every task below either keeps one open, shuts both,
# or re-opens one that was shut.
RX = {"r0": (0.00, 0.95), "r1": (1.15, 1.75), "r2": (2.30, 1.75),
      "r3": (3.45, 0.95), "r4": (1.72, 0.15)}
EDGES = [("r0", "r1"), ("r1", "r2"), ("r2", "r3"), ("r0", "r4"), ("r4", "r3")]
GOAL = "r3"

# catalysts, drawn as entities hanging off the reaction they enable
PROT = {"pA": (1.15, 2.80), "pB": (2.30, 2.80), "pC": (1.72, -0.90)}
CATAL = {"pA": "r1", "pB": "r2", "pC": "r4"}

R = 0.26                                                # reaction radius

# Font sizes in POINTS, i.e. absolute: shrinking the canvas shrinks the data
# geometry with it but leaves text where it was, so these are set for the
# final printed size (5.5in, NeurIPS text width) and must be re-tuned, not
# merely rescaled, if WIDTH changes.
WIDTH = 5.5
FS_NODE, FS_NOTE, FS_TITLE, FS_SECT = 4.2, 4.6, 6.5, 7.5

# Line widths and arrowhead size are in points too, so they do NOT shrink with
# the data geometry: at slide size these were 1.3-2.2pt against a 0.7in node,
# which at text width became 1.3-2.2pt against a 0.14in node -- arrowheads
# wider than the reactions they pointed at. Tuned for WIDTH, like the fonts.
LW_THIN, LW_MED, LW_THICK, LW_ROUTE, MS = 0.55, 0.75, 1.1, 1.25, 4.0


def reaction(ax, xy, label, state="open"):
    """state: open / cut / blocked / forced / goal / unseen.

    ``unseen`` borrows the dashed purple of ``entity(state="unwired")``: both
    mean "the model has no trained representation of this", which is the one
    thing the unknown-pathway task holds out. It is drawn on the NODES rather
    than as a frame round the panel because the panels are small enough that a
    frame reads as a border.
    """
    fc = {"forced": GOOD, "goal": SURFACE}.get(state, SURFACE)
    ec = {"cut": CRIT, "blocked": CRIT, "forced": GOOD, "goal": S1, "unseen": S7}.get(state, AXIS)
    tc = {"forced": "#ffffff"}.get(state, {"cut": CRIT, "blocked": CRIT,
                                           "unseen": S7}.get(state, INK2))
    ls = "--" if state in ("cut", "unseen") else "-"
    ax.add_patch(Circle(xy, R, fc=fc, ec=ec, lw=LW_THICK if state in ("goal", "blocked") else LW_MED,
                        ls=ls, zorder=3))
    if state == "goal":                                 # a ring, so the goal reads at a glance
        ax.add_patch(Circle(xy, R + 0.085, fc="none", ec=S1, lw=LW_THIN, zorder=3))
    if state == "blocked":
        # A badge on the rim, not a bar through the middle: `blocked` is a
        # status of its own in propagate() -- the variant stops THIS step,
        # where `cut` only means the upstream died -- and the panel still has
        # to say which reaction it is.
        ax.add_patch(Circle((xy[0] + R * 0.78, xy[1] + R * 0.78), 0.085,
                            fc=CRIT, ec=SURFACE, lw=0.4, zorder=6))
    ax.text(*xy, label, ha="center", va="center", fontsize=FS_NODE, color=tc, zorder=4)


def entity(ax, xy, label, state="open"):
    """state: open / absent / unwired.

    An absent entity keeps its label readable: the cross sits beside the name
    inside a wider box, not on top of it, so the panel still says WHICH
    protein went.
    """
    fc = {"absent": "#f2f1ea"}.get(state, SURFACE)
    ec = {"absent": CRIT, "unwired": S7}.get(state, AXIS)
    ls = "--" if state == "unwired" else "-"
    w = 0.86 if state == "absent" else 0.44
    ax.add_patch(FancyBboxPatch((xy[0] - w / 2, xy[1] - 0.16), w, 0.32,
                                boxstyle="round,pad=0.01,rounding_size=0.05",
                                fc=fc, ec=ec, lw=LW_MED, ls=ls, zorder=3))
    dx = 0.19 if state == "absent" else 0.0
    ax.text(xy[0] + dx, xy[1], label, ha="center", va="center", fontsize=FS_NODE,
            color=MUTED if state == "absent" else INK2, zorder=4)
    if state == "absent":                               # a cross BESIDE the name
        cx, d = xy[0] - 0.26, 0.10
        for s in (1, -1):
            ax.plot([cx - d, cx + d], [xy[1] - s * d, xy[1] + s * d],
                    color=CRIT, lw=LW_MED, zorder=5, solid_capstyle="round")


def ligand(ax, xy, label, colour):
    s = 0.27
    ax.add_patch(Polygon([(xy[0], xy[1] + s), (xy[0] + s, xy[1]), (xy[0], xy[1] - s), (xy[0] - s, xy[1])],
                         closed=True, fc=colour, ec=colour, lw=LW_THIN, zorder=3))
    ax.text(*xy, label, ha="center", va="center", fontsize=FS_NODE, color="#ffffff", weight="bold", zorder=4)


def link(ax, p, q, state="open", style="-|>", rad=0.0):
    colour = {"cut": CRIT, "forced": GOOD, "route": S3}.get(state, AXIS)
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=MS, color=colour,
                                 lw=LW_ROUTE if state == "route" else LW_THIN,
                                 ls="--" if state in ("cut", "inhibit") else "-",
                                 alpha=0.45 if state == "cut" else 1.0,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=R * 72 * 0.42,
                                 shrinkB=R * 72 * 0.42, zorder=2))


def draw(ax, rx_state=None, prot_state=None, drop_edges=(), routes=(), extra=None):
    """One panel: the toy cascade with per-node marks."""
    rx_state = rx_state or {}
    prot_state = prot_state or {}
    ax.set_xlim(-0.65, 4.15); ax.set_ylim(-1.45, 3.35); ax.axis("off")
    ax.set_aspect("equal")

    for a, b in EDGES:
        st = "open"
        if (a, b) in drop_edges:
            st = "cut"
        elif rx_state.get(b) == "cut" or rx_state.get(a) == "cut":
            st = "cut"
        if (a, b) in routes:
            st = "route"
        link(ax, RX[a], RX[b], st)

    for p, r in CATAL.items():
        if prot_state.get(p) == "unwired":
            continue                                    # no edge at all: that is the task
        st = "cut" if prot_state.get(p) == "absent" else "open"
        link(ax, PROT[p], RX[r], st, style="-")

    for name, xy in RX.items():
        reaction(ax, xy, name, "goal" if name == GOAL and name not in rx_state
                 else rx_state.get(name, "open"))
    for name, xy in PROT.items():
        entity(ax, xy, name, prot_state.get(name, "open"))

    if extra:
        extra(ax)


# --- the seven panels -----------------------------------------------------
def t_heldout(ax):
    # a gene never knocked out in training; the other route still carries it
    draw(ax, rx_state={"r2": "cut"}, prot_state={"pB": "absent"},
         routes=[("r0", "r4"), ("r4", "r3")])


def t_mutation(ax):
    # a curated variant blocks a reaction outright, not a gene
    draw(ax, rx_state={"r1": "blocked", "r2": "cut"},
         drop_edges=[("r1", "r2")], routes=[("r0", "r4"), ("r4", "r3")])


def t_cellline(ax):
    # expression removes several proteins at once: both routes go, so STOP is right
    draw(ax, rx_state={"r1": "cut", "r2": "cut", "r4": "cut"},
         prot_state={"pA": "absent", "pC": "absent"})
    # (the "both routes gone, so STOP" reading is in the caption)


def t_newgene(ax):
    # the protein is in the graph with no edges: only its features place it
    draw(ax, prot_state={"pC": "unwired"})
    ax.annotate("", xy=RX["r4"], xytext=PROT["pC"],
                arrowprops=dict(arrowstyle="-", color=S7, lw=LW_THIN, ls=":", alpha=0.8))
    ax.text(2.62, -0.95, "?", ha="left", fontsize=FS_TITLE, color=S7, weight="bold")


def t_drug(ax):
    def d(ax):
        ligand(ax, (3.45, 2.80), "D", CRIT)
        for p in ("pA", "pB"):
            # a plain dashed tie, not an arrowhead: the crossed targets already
            # say what it did, and bracket heads collided with the boxes
            ax.annotate("", xy=PROT[p], xytext=(3.45, 2.80),
                        arrowprops=dict(arrowstyle="-", color=CRIT, lw=LW_THIN, ls="--",
                                        shrinkA=5, shrinkB=7, alpha=0.85))
    draw(ax, rx_state={"r1": "cut", "r2": "cut"}, prot_state={"pA": "absent", "pB": "absent"},
         extra=d, routes=[("r0", "r4"), ("r4", "r3")])


def t_agonist(ax):
    # the knockout kills the long route; the agonist drives the short one
    def a(ax):
        ligand(ax, (0.55, -1.05), "A", GOOD)
        ax.annotate("", xy=RX["r4"], xytext=(0.55, -1.05),
                    arrowprops=dict(arrowstyle="-|>", color=GOOD, lw=LW_ROUTE, mutation_scale=MS, shrinkA=4, shrinkB=5))
    draw(ax, rx_state={"r1": "cut", "r2": "cut", "r4": "forced"},
         prot_state={"pA": "absent"}, extra=a, routes=[("r4", "r3")])


def t_reroute(ax):
    # the lesion is on the route itself, and the detour starts partway down
    draw(ax, rx_state={"r1": "cut", "r2": "forced"}, drop_edges=[("r0", "r1")],
         routes=[("r2", "r3")])
    # (the "both trivial rungs wrong here" reading is in the caption)


def t_unknown(ax):
    """The whole pathway is new: no gene, variant or drug is held out -- the
    GRAPH is. This is the deployment case (someone loads their own pathway and
    asks a what-if on it) and the only task that asks whether anything
    transfers ACROSS cascades; the other seven train and test one model per
    cascade, so none of them measures that.
    """
    draw(ax, rx_state={k: ("goal" if k == GOAL else "unseen") for k in RX},
         prot_state={k: "unwired" for k in PROT})
    ax.text(1.75, -1.30, "whole pathway unseen", fontsize=FS_NOTE, color=S7,
            ha="center", va="bottom", style="italic")


PANELS = [
    ("heldout",  "an unseen gene",        t_heldout),
    ("mutation", "a curated variant",     t_mutation),
    ("cellline", "an unseen cell line",   t_cellline),
    ("newgene",  "an uncurated gene",     t_newgene),
    ("drug",     "an unseen target set",  t_drug),
    ("agonist",  "an unseen mechanism",   t_agonist),
    ("reroute",  "an unseen lesion site", t_reroute),
    ("unknown",  "an unseen pathway",     t_unknown),
]


def kindbox(ax, xy, label, shape="prot", colour=None, w=0.52):
    """An entity, by kind: protein box, complex (AND), set (OR)."""
    colour = colour or AXIS
    if shape == "set":                                  # diamond: OR of members
        s = 0.30
        ax.add_patch(Polygon([(xy[0], xy[1] + s), (xy[0] + s * 1.5, xy[1]),
                              (xy[0], xy[1] - s), (xy[0] - s * 1.5, xy[1])],
                             closed=True, fc=SURFACE, ec=colour, lw=LW_MED, zorder=3))
    else:                                               # box: protein, or complex (AND)
        h = 0.36 if shape == "complex" else 0.32
        ax.add_patch(FancyBboxPatch((xy[0] - w / 2, xy[1] - h / 2), w, h,
                                    boxstyle="round,pad=0.01,rounding_size=0.05",
                                    fc=SURFACE, ec=colour, lw=LW_THICK if shape == "complex" else LW_MED,
                                    zorder=3))
    ax.text(*xy, label, ha="center", va="center", fontsize=FS_NODE, color=INK2, zorder=4)


def panel_key(ax):
    """The key, in the upper-right cell beside panel A.

    It was in the \\caption before: at text width a glyph column cost a whole
    PANEL, and there were only seven panels for eight cells, so the key went to
    the prose. With the eighth task the grid is full, and the key moved here
    instead -- into the spare quarter of row A, which is taller than a task
    panel and was carrying the mechanism diagram's empty right margin.

    Drawn with the same primitives as the panels, so a mark here is the mark
    there by construction rather than by a redrawing that can drift.
    """
    ax.set_xlim(0, 3.75); ax.set_ylim(-0.30, 4.05); ax.axis("off")
    ax.set_aspect("equal")
    gx, tx, y, dy = 0.30, 0.86, 3.80, 0.43

    def row(label, draw_glyph, colour=INK2):
        nonlocal y
        draw_glyph((gx, y))
        ax.text(tx, y, label, fontsize=FS_NOTE, color=colour, ha="left", va="center")
        y -= dy

    row("can fire",      lambda xy: reaction(ax, xy, "", "open"))
    row("the goal",      lambda xy: reaction(ax, xy, "", "goal"), S1)
    row("upstream cut",  lambda xy: reaction(ax, xy, "", "cut"), CRIT)
    row("blocked here",  lambda xy: reaction(ax, xy, "", "blocked"), CRIT)
    row("forced to fire", lambda xy: reaction(ax, xy, "", "forced"), GOOD)
    row("absent",        lambda xy: entity(ax, xy, "", "absent"), CRIT)
    row("unseen",        lambda xy: entity(ax, xy, "", "unwired"), S7)
    row("drug / agonist", lambda xy: ligand(ax, xy, "", WARN), WARN)
    # the route is a line, not a node, so it gets a segment rather than a glyph
    ax.add_patch(FancyArrowPatch((gx - 0.20, y), (gx + 0.22, y), arrowstyle="-|>",
                                 mutation_scale=MS, color=S3, lw=LW_ROUTE, zorder=3))
    ax.text(tx, y, "route that works", fontsize=FS_NOTE, color=S3, ha="left", va="center")


def panel_mechanism(ax):
    """Panel A: what is inside the reactions the task panels abstract away.

    The same five reactions r0..r4, but unflattened -- each one drawn with the
    entities it consumes, produces and needs as a catalyst, which is what
    decides whether it can fire at all. This is figure 01b's reaction graph
    (AND / OR made explicit) laid out along figure 03's stepped chain: the
    task panels above collapse each of these to a single circle.
    """
    ax.set_xlim(-0.5, 11.3); ax.set_ylim(-2.5, 3.5); ax.axis("off")
    ax.set_aspect("equal")

    # the chain: entity -> reaction -> entity, left to right. It stops at
    # x ~10.4 so the rule box on the right sits clear of it -- at the earlier
    # spacing the box landed on top of the e3' -> r3 edge.
    E = {"e0": (0.35, 0.75), "e1": (2.85, 0.75), "e2": (5.35, 0.75),
         "e3": (7.85, 0.75), "e4": (10.35, 0.75)}
    Rp = {"r0": (1.60, 0.75), "r1": (4.10, 0.75), "r2": (6.60, 0.75),
          "r3": (9.10, 0.75), "r4": (6.60, -1.35)}
    for n, p in E.items():
        kindbox(ax, p, n)
    for n, p in Rp.items():
        reaction(ax, p, n, "goal" if n == "r3" else "open")

    chain = [("e0", "r0", "input"), ("r0", "e1", "output"), ("e1", "r1", "input"),
             ("r1", "e2", "output"), ("e2", "r2", "input"), ("r2", "e3", "output"),
             ("r3", "e4", "output")]
    for a, b, _ in chain:
        link(ax, {**E, **Rp}[a], {**E, **Rp}[b])

    # r2's catalyst is a COMPLEX: every component must be there (AND)
    kindbox(ax, (6.60, 2.45), "pB:pX", "complex", colour=OI_SKY, w=0.95)
    for i, c in enumerate(("pB", "pX")):
        kindbox(ax, (6.12 + i * 0.96, 3.10), c, w=0.46)
        link(ax, (6.12 + i * 0.96, 3.10), (6.60, 2.45), style="-")
    link(ax, (6.60, 2.45), Rp["r2"], style="-")
    ax.text(7.30, 2.45, "AND: all components", fontsize=FS_NOTE, color=OI_SKY, va="center")

    # r4 takes a SET as input: any one member will do (OR)
    kindbox(ax, (4.60, -1.35), "e1 / m", "set", colour=OI_PURPLE)
    link(ax, E["e1"], (4.60, -1.35), style="-|>", rad=-0.18)
    link(ax, (4.60, -1.35), Rp["r4"])
    ax.text(4.60, -2.12, "OR: any member", fontsize=FS_NOTE, color=OI_PURPLE, ha="center")

    # both routes converge on r3
    kindbox(ax, (8.00, -1.35), "e3'", w=0.52)
    link(ax, Rp["r4"], (8.00, -1.35))
    link(ax, (8.00, -1.35), Rp["r3"], rad=0.16)
    link(ax, E["e3"], Rp["r3"], rad=-0.10)

    ax.text(10.35, 0.05, "goal", fontsize=FS_NOTE, color=S1, ha="center", va="top", style="italic")

    # The firing rule used to be a text box here. At NeurIPS text width it
    # would set at ~3pt, so it lives in the figure's caption instead, along
    # with the key -- the figure keeps the marks, the caption names them.


# The key is not in an eighth panel: at NeurIPS text width a glyph column plus
# its labels cost a whole panel's worth of space and still set below 4pt. It is
# in the figure's \caption instead -- it reflows, it is searchable, and it does
# not compete with the panels for area. That caption is written and edited in
# paper_files/sections/introduction.tex, beside the figure environment that uses
# it, and is NOT generated here: a caption is prose, it gets revised with the
# rest of the paper, and a second copy of it in this file would only go stale.


def main() -> None:
    # Sized for the NeurIPS text width (5.5in), not scaled down from a slide:
    # a 15in figure placed at \textwidth renders every label at a third of its
    # point size. EIGHT panels now, so rows B and C are full; the key takes the
    # spare quarter of row A and the mechanism diagram narrows to three
    # columns, which it can afford -- its chain ran out at x=11.3 of a 4-column
    # span and the right margin was empty.
    fig = plt.figure(figsize=(WIDTH, WIDTH * 0.95))
    gs = fig.add_gridspec(3, 4, height_ratios=[1.12, 1.0, 1.0],
                          hspace=0.42, wspace=0.04)

    ax_a = fig.add_subplot(gs[0, 0:3])
    panel_mechanism(ax_a)
    ax_key = fig.add_subplot(gs[0, 3])
    panel_key(ax_key)
    ax_key.text(0, 1.03, "key", transform=ax_key.transAxes, fontsize=FS_SECT,
                color=INK, weight="bold", va="bottom")
    ax_a.text(0, 1.03, "A.  what is inside a reaction", transform=ax_a.transAxes,
              fontsize=FS_SECT, color=INK, weight="bold", va="bottom")

    axes = [fig.add_subplot(gs[1 + i // 4, i % 4]) for i in range(8)]
    for ax, (name, _held, fn) in zip(axes, PANELS):
        fn(ax)
        # One line per panel now: the "held out: ..." gloss is in the caption,
        # where it can be read, rather than at 4pt under the title.
        ax.text(0, 1.04, name, transform=ax.transAxes, fontsize=FS_TITLE, color=INK,
                family="monospace", weight="bold", va="bottom")
    axes[0].text(0, 1.17, "B.  eight held-out axes", transform=axes[0].transAxes,
                 fontsize=FS_SECT, color=INK, weight="bold", va="bottom")

    fig.subplots_adjust(top=0.93, bottom=0.02, left=0.02, right=0.98)
    # Second copy into main_paper_figures/, the one place a figure in the
    # paper is actually committed. See figstyle.PAPER_FIGURES.
    save(fig, OUT, "17_tasks", dpi=400, also=[PAPER_FIGURES])


if __name__ == "__main__":
    main()
