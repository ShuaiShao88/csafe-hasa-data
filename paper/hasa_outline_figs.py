#!/usr/bin/env python3
"""
Figures for the CSafe-HASA outline, in the style of paper/manuscript_figs.py.

    python paper/hasa_outline_figs.py

Writes paper/figs/hasa/:
  fig_hasa_framework  the framework: derivation, dimensions by level, three comparisons
  fig_hasa_levels     mean agreement by level for the three comparisons
                      (data: video_classification/results_4th/sa_level_summary.csv, from sa_levels.py)
  fig_hasa_protocol   the manuscript protocol figure with the research questions in HASA terms
The manuscript figures in paper/figs/manuscript/ are not touched.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt

import manuscript_figs as mf
from manuscript_figs import (BLUE, ORANGE, AQUA, DKBLUE, PALEBLUE, GREY, LTGREY, PALE, INK, INK2, MUTED,
                             W2, box, arrow, icon_chip, icon_person, clean, pct_axis)

HERE = Path(__file__).resolve().parent
OUT = HERE / "figs" / "hasa"
LEVELS_CSV = HERE.parent / "video_classification" / "results_4th" / "sa_level_summary.csv"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", facecolor="white", pad_inches=0.04)
    plt.close(fig)
    print("wrote", f"figs/hasa/{name}.png/.pdf")


# ------------------------------------------------------------------ framework
LEVELS = [
    ("Level 1  Perception", "What is in the scene",
     ["Video authenticity", "Worker count", "Camera view", "Sector", "Work environment",
      "Phase", "Trade", "Equipment", "PPE present"], []),
    ("Level 2  Comprehension", "What it means for safety",
     ["Hazard", "Hazard energy", "Proximity to source", "Controls", "Missing PPE", "Behaviour"],
     [("Safety outcome", "from behaviour,\nhazard, and missing PPE")]),
    ("Level 3  Projection", "What may happen next",
     [], [("Risk severity", "from hazard,\nhazard energy, proximity to\nsource, and controls")]),
]


def fig_framework():
    fig, ax = plt.subplots(figsize=(W2, 4.8))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6.8); ax.set_aspect("equal"); ax.axis("off")

    def band(y, h, title):
        box(ax, 0.05, y, 9.9, h, fc=PALE, ec=LTGREY, lw=0.8, r=0.1, z=0)
        ax.text(0.2, y + h - 0.2, title, fontsize=8.5, fontweight="bold", color=INK, va="center")

    # (a) derivation
    band(5.2, 1.5, "(a) Derivation of the dimensions")
    steps = [("Literature", "Studies of hazards, sectors,\nbehaviour, safety climate,\nand camera view"),
             ("Standards", "OIICS event types for\nhazards; NIOSH hierarchy\nfor controls"),
             ("Review and pilot", "Two domain experts; a pilot\nin which three models\ncoded 585 clips"),
             ("Levels", "Dimensions organised by\nthe three levels of\nsituation awareness")]
    w, gap, y, h = 2.25, 0.2, 5.3, 1.05
    for k, (title, sub) in enumerate(steps):
        x = 0.25 + k * (w + gap)
        box(ax, x, y, w, h, fc="white", ec=GREY, lw=0.8, r=0.07, z=1)
        ax.add_patch(plt.Circle((x + 0.22, y + h - 0.2), 0.12, fc=DKBLUE, ec=DKBLUE, zorder=3))
        ax.text(x + 0.22, y + h - 0.2, str(k + 1), ha="center", va="center", fontsize=6.5, color="white",
                fontweight="bold", zorder=4)
        ax.text(x + 0.42, y + h - 0.2, title, fontsize=7.2, fontweight="bold", color=INK, va="center")
        ax.text(x + 0.12, y + h - 0.4, sub, fontsize=5.9, color=INK2, va="top", linespacing=1.25)
        if k:
            arrow(ax, x - gap + 0.02, y + h / 2, x - 0.02, y + h / 2)

    # (b) dimensions by level
    band(1.75, 3.3, "(b) Dimensions by level of situation awareness")
    w, gap, y, h = 2.95, 0.35, 1.9, 2.75
    for k, (title, sub, coded, rules) in enumerate(LEVELS):
        x = 0.25 + k * (w + gap)
        box(ax, x, y, w, h, fc="white", ec=GREY, lw=0.8, r=0.07, z=1)
        box(ax, x, y + h - 0.6, w, 0.6, fc=PALEBLUE, ec=GREY, lw=0.8, r=0.07, z=2)
        ax.text(x + 0.15, y + h - 0.2, title, fontsize=7.4, fontweight="bold", color=DKBLUE, va="center")
        ax.text(x + 0.15, y + h - 0.44, sub, fontsize=6.2, color=INK2, va="center", style="italic")
        yy = y + h - 0.8
        for d in coded:
            ax.text(x + 0.15, yy, "•  " + d, fontsize=6.3, color=INK, va="center")
            yy -= 0.2
        for d, how in rules:
            yy -= 0.05 if coded else 0
            ax.text(x + 0.15, yy, "•  " + d, fontsize=6.3, color=INK, va="center", fontweight="bold")
            ax.text(x + 0.33, yy - 0.17, "Derived by rule " + how, fontsize=5.8, color=INK2, va="top",
                    linespacing=1.25)
            yy -= 0.65
        if k:
            arrow(ax, x - gap + 0.03, y + h - 0.3, x - 0.03, y + h - 0.3)

    # (c) measurement
    band(0.05, 1.55, "(c) Measurement of shared situation awareness on every dimension")
    cards = [("Annotator–annotator", "Human baseline: how far\npeople share awareness", ("person", "person"), False),
             ("Model–annotator", "Awareness shared by\nmodels and people", ("chip", "person"), True),
             ("Model–model", "Consistency among\nthe models", ("chip", "chip"), False)]
    w, gap, y, h = 2.95, 0.35, 0.2, 1.05
    for k, (title, sub, icons, focus) in enumerate(cards):
        x = 0.25 + k * (w + gap)
        box(ax, x, y, w, h, fc="white", ec=BLUE if focus else GREY, lw=1.2 if focus else 0.8, r=0.07, z=1)
        for j, ic in enumerate(icons):
            cx = x + 0.3 + j * 0.42
            if ic == "chip":
                icon_chip(ax, cx, y + h / 2, 0.55, BLUE, "AI")
            else:
                icon_person(ax, cx, y + h / 2, 0.8, ORANGE)
        ax.text(x + 1.03, y + h / 2 + 0.2, title, fontsize=7, fontweight="bold", color=INK, va="center")
        ax.text(x + 1.03, y + h / 2 - 0.17, sub, fontsize=6, color=INK2, va="center", linespacing=1.25)
    save(fig, "fig_hasa_framework")


# ------------------------------------------------------------------ agreement by level
def fig_levels():
    with open(LEVELS_CSV) as f:
        rows = {r["level"]: r for r in csv.DictReader(f)}
    order = ["perception", "comprehension", "projection"]
    series = [("model_model", "Model–model", BLUE, "o"),
              ("annotator_annotator", "Annotator–annotator", ORANGE, "s"),
              ("model_annotator", "Model–annotator", AQUA, "^")]
    fig, ax = plt.subplots(figsize=(4.6, 2.9))
    xs = range(len(order))
    for key, name, col, mk in series:
        ys = [float(rows[l][key]) * 100 for l in order]
        ax.plot(xs, ys, color=col, lw=2, marker=mk, ms=6.5, mec="white", mew=1.2, zorder=3)
        ax.text(-0.09, ys[0], f"{ys[0]:.0f}%", ha="right", va="center", fontsize=7, color=INK)
        ax.text(2.09, ys[-1], f"{ys[-1]:.0f}%  {name}", ha="left", va="center", fontsize=7, color=INK)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{l.capitalize()}\n({rows[l]['dimensions']} dimension{'s' if rows[l]['dimensions'] != '1' else ''})"
                        for l in order])
    ax.set_xlim(-0.35, 2.15); ax.set_ylim(30, 80)
    pct_axis(ax, "y"); ax.set_ylabel("Mean agreement across dimensions")
    clean(ax, "y")
    save(fig, "fig_hasa_levels")


# ------------------------------------------------------------------ protocol with HASA research questions
RELABEL = {
    "RQ 1: Reliability": "RQ 1: Framework",
    "Observed agreement, kappa,\nand AC1 under label imbalance;\nrepeatability of each model":
        "Dimensions by level and\nthree comparisons; level\nstructure checked",
    "RQ 2: Warning signals": "RQ 2: Measures",
    "Self-reported confidence and\nmodel disagreement as\nreferral signals":
        "Kappa and AC1 under\nimbalance; confidence and\nmodel disagreement",
    "RQ 3: Risk score": "RQ 3: Sharing",
    "Which component judgments\ndrive disagreement on\nthe risk score":
        "Agreement and accuracy\nby level; what drives\ndisagreement in projection",
    "RQ 4: Deployment": "RQ 4: Use",
    "Accuracy against the\nannotator consensus;\ndecision table for use":
        "Aggregation rules;\ndecision table for\neach dimension",
}


def fig_protocol():
    caught = []
    orig = mf.save
    mf.save = lambda fig, name: caught.append(fig)
    try:
        mf.fig02()
    finally:
        mf.save = orig
    fig = caught[0]
    done = set()
    for t in fig.axes[0].texts:
        if t.get_text() in RELABEL:
            done.add(t.get_text())
            t.set_text(RELABEL[t.get_text()])
    assert done == set(RELABEL), set(RELABEL) - done
    save(fig, "fig_hasa_protocol")


def fig_confidence():
    """Manuscript Fig. 5 with the flag renamed: a new file, the manuscript figure is untouched."""
    caught = []
    orig = mf.save
    mf.save = lambda fig, name: caught.append(fig)
    try:
        mf.fig05()
    finally:
        mf.save = orig
    fig = caught[0]
    old, new = "Levels 1 and 2 trigger the adjudication flag", "Levels 1 and 2 trigger the review flag"
    hits = [t for t in fig.texts + [t for ax in fig.axes for t in ax.texts] if t.get_text() == old]
    assert len(hits) == 1, len(hits)
    hits[0].set_text(new)
    save(fig, "fig_hasa_confidence")


def fig_architecture():
    """Manuscript Fig. 1 (architecture) with the S4 role called Reviewer: a new file, the original is untouched."""
    caught = []
    orig = mf.save
    mf.save = lambda fig, name: caught.append(fig)
    try:
        mf.fig01()
    finally:
        mf.save = orig
    fig = caught[0]
    hits = [t for t in fig.texts + [t for ax in fig.axes for t in ax.texts] if t.get_text() == "Adjudicator"]
    assert len(hits) == 1, len(hits)
    hits[0].set_text("Reviewer")
    save(fig, "fig_hasa_architecture")


if __name__ == "__main__":
    fig_framework(); fig_levels(); fig_protocol(); fig_confidence(); fig_architecture()
