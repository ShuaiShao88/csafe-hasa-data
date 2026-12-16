#!/usr/bin/env python3
"""
All ten manuscript figures in one style, modelled on the AEI exemplars
(Chen & Yin 2025; Seo et al. 2015): flow diagrams with pictograms for the
framework and protocol, and plain bar and line charts with direct labels for
the results. Dimension names are written in plain words.

    python paper/rater_patterns.py --figs      # refreshes rater_patterns_R.pkl first
    python paper/manuscript_figs.py

Writes paper/figs/manuscript/figNN_*.png (300 dpi) and .pdf (vector).
Colours: categorical slots 1-3 of the validated reference palette
(blue #2a78d6, orange #eb6834, aqua #1baf7a) plus neutrals; every set used
here was checked for colour-vision-deficiency separation.
"""
import csv
import pickle
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, Polygon, Wedge, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RES = REPO / "video_classification" / "results_4th"
OUT = HERE / "figs" / "manuscript"
sys.path.insert(0, str(REPO / "video_classification" / "src"))
sys.path.insert(0, str(HERE))

# ------------------------------------------------------------------ style
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
DKBLUE, LTBLUE, PALEBLUE = "#184f95", "#86b6ef", "#e8f1fc"
GREY, LTGREY, PALE = "#c3c2b7", "#e1e0d9", "#f4f4f1"
INK, INK2, MUTED = "#1a1a1a", "#4d4c48", "#8a8983"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": GREY, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "axes.labelsize": 8, "xtick.color": INK2, "ytick.color": INK,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.frameon": False, "legend.fontsize": 7.5,
    "pdf.fonttype": 42, "savefig.dpi": 300, "figure.facecolor": "white",
})
W2 = 7.0      # double-column width (in)
RC = dict(plt.rcParams)
from matplotlib.colors import LinearSegmentedColormap
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])

DIM = {"video_authenticity": "Video authenticity", "worker_count": "Worker count", "camera": "Camera view",
       "sector": "Sector", "hazard_energy": "Hazard energy", "proximity_to_source": "Proximity to source",
       "behavior": "Behaviour", "workenv": "Work environment", "phase": "Phase", "trade": "Trade",
       "equip": "Equipment", "hazard": "Hazard", "controls": "Controls", "ppe_present": "PPE present",
       "ppe_missing": "Missing PPE", "risk_severity": "Risk severity", "safety_outcome": "Safety outcome"}
MODELS = ["openai", "claude", "gemini", "qwen3vl", "internvl3", "llama4v", "glm45v"]
MNAME = {"openai": "ChatGPT-5.5", "claude": "Claude-4.8", "gemini": "Gemini-3.5 Flash", "qwen3vl": "Qwen3-VL",
         "internvl3": "InternVL3", "llama4v": "Llama-4 Scout", "glm45v": "GLM-4.5V",
         "A": "Annotator A", "B": "Annotator B"}
COMMERCIAL = {"openai", "claude", "gemini"}


def clean(ax, grid="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=LTGREY, linewidth=0.6)
        ax.set_axisbelow(True)
    ax.tick_params(length=0)


def pct_axis(ax, axis="x"):
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(f)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", facecolor="white", pad_inches=0.04)
    plt.close(fig)
    print("wrote", f"figs/manuscript/{name}.png/.pdf")


# ------------------------------------------------------------------ pictograms (data units, equal aspect)
def box(ax, x, y, w, h, fc="white", ec=GREY, lw=0.9, r=0.06, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(ax, x0, y0, x1, y1, col=MUTED, lw=1.1, z=2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
                                 color=col, lw=lw, zorder=z, shrinkA=0, shrinkB=0))


def icon_camera(ax, cx, cy, s=1.0, col=DKBLUE):
    box(ax, cx - .32 * s, cy - .2 * s, .64 * s, .4 * s, fc=col, ec=col, r=.05 * s, z=3)
    ax.add_patch(Rectangle((cx - .2 * s, cy + .2 * s), .16 * s, .07 * s, fc=col, ec=col, zorder=3))
    ax.add_patch(Circle((cx, cy), .13 * s, fc="white", ec="white", zorder=4))
    ax.add_patch(Circle((cx, cy), .08 * s, fc=col, ec=col, zorder=5))


def icon_frames(ax, cx, cy, s=1.0, col=DKBLUE):
    for k in (2, 1, 0):
        x, y = cx - .26 * s + k * .08 * s, cy - .18 * s + k * .07 * s
        box(ax, x, y, .42 * s, .3 * s, fc="white", ec=col, lw=1.0, r=.03 * s, z=3 + (2 - k))
    ax.add_patch(Polygon([[cx - .2 * s, cy - .13 * s], [cx - .08 * s, cy + .02 * s], [cx + .02 * s, cy - .08 * s],
                          [cx + .08 * s, cy - .02 * s], [cx + .12 * s, cy - .13 * s]], fc=LTBLUE, ec="none", zorder=6))


def icon_chip(ax, cx, cy, s=1.0, col=BLUE, text="VLM"):
    for k in (-1, 0, 1):
        for x0, y0, x1, y1 in ((cx + k * .1 * s, cy + .22 * s, cx + k * .1 * s, cy + .3 * s),
                               (cx + k * .1 * s, cy - .22 * s, cx + k * .1 * s, cy - .3 * s),
                               (cx + .22 * s, cy + k * .1 * s, cx + .3 * s, cy + k * .1 * s),
                               (cx - .22 * s, cy + k * .1 * s, cx - .3 * s, cy + k * .1 * s)):
            ax.plot([x0, x1], [y0, y1], color=col, lw=1.4, solid_capstyle="round", zorder=3)
    box(ax, cx - .22 * s, cy - .22 * s, .44 * s, .44 * s, fc=col, ec=col, r=.05 * s, z=4)
    ax.text(cx, cy, text, ha="center", va="center", color="white", fontsize=6.5 * s, fontweight="bold", zorder=5)


def icon_person(ax, cx, cy, s=1.0, col=ORANGE):
    ax.add_patch(Circle((cx, cy + .14 * s), .09 * s, fc=col, ec=col, zorder=4))
    ax.add_patch(Wedge((cx, cy - .2 * s), .2 * s, 0, 180, fc=col, ec=col, zorder=4))


def icon_gauge(ax, cx, cy, s=1.0):
    for (a0, a1), c in zip(((120, 180), (60, 120), (0, 60)), (LTBLUE, BLUE, DKBLUE)):
        ax.add_patch(Wedge((cx, cy - .12 * s), .32 * s, a0, a1, width=.1 * s, fc=c, ec="white", lw=1, zorder=3))
    ax.plot([cx, cx + .2 * s], [cy - .12 * s, cy + .06 * s], color=INK, lw=1.6, solid_capstyle="round", zorder=4)
    ax.add_patch(Circle((cx, cy - .12 * s), .035 * s, fc=INK, ec=INK, zorder=5))


def icon_fork(ax, cx, cy, s=1.0):
    d = .2 * s
    ax.add_patch(Polygon([[cx - .3 * s, cy], [cx - .3 * s + d, cy + d * .8], [cx - .3 * s + 2 * d, cy],
                          [cx - .3 * s + d, cy - d * .8]], fc=BLUE, ec=BLUE, zorder=3))
    arrow(ax, cx + .1 * s, cy, cx + .32 * s, cy + .18 * s, col=AQUA, lw=1.3)
    arrow(ax, cx + .1 * s, cy, cx + .32 * s, cy - .18 * s, col=ORANGE, lw=1.3)


def icon_warning(ax, cx, cy, s=1.0, col=ORANGE):
    ax.add_patch(Polygon([[cx - .28 * s, cy - .2 * s], [cx + .28 * s, cy - .2 * s], [cx, cy + .27 * s]],
                         closed=True, fc=col, ec=col, lw=2, joinstyle="round", zorder=3))
    ax.text(cx, cy - .04 * s, "!", ha="center", va="center", color="white", fontsize=10 * s,
            fontweight="bold", zorder=4)


def icon_film(ax, cx, cy, s=1.0, col=DKBLUE):
    box(ax, cx - .3 * s, cy - .2 * s, .6 * s, .4 * s, fc=col, ec=col, r=.03 * s, z=3)
    for k in range(5):
        x = cx - .24 * s + k * .12 * s
        ax.add_patch(Rectangle((x, cy + .12 * s), .06 * s, .045 * s, fc="white", ec="none", zorder=4))
        ax.add_patch(Rectangle((x, cy - .165 * s), .06 * s, .045 * s, fc="white", ec="none", zorder=4))
    ax.add_patch(Polygon([[cx - .06 * s, cy + .07 * s], [cx - .06 * s, cy - .07 * s], [cx + .08 * s, cy]],
                         fc="white", ec="none", zorder=4))


def icon_mask(ax, cx, cy, s=1.0, col=DKBLUE):
    box(ax, cx - .3 * s, cy - .2 * s, .6 * s, .4 * s, fc="white", ec=col, lw=1.0, r=.03 * s, z=3)
    ax.add_patch(Rectangle((cx - .22 * s, cy - .14 * s), .44 * s, .08 * s, fc=INK2, ec="none", zorder=4))
    ax.text(cx, cy + .06 * s, "Aa", ha="center", va="center", fontsize=6 * s, color=MUTED, zorder=4)
    ax.plot([cx - .2 * s, cx + .2 * s], [cy + .14 * s, cy - .02 * s], color=ORANGE, lw=1.4, zorder=5)


# ------------------------------------------------------------------ Fig 1: framework
def fig01():
    fig, ax = plt.subplots(figsize=(W2, 2.35))
    ax.set_xlim(0, 10); ax.set_ylim(0.5, 3.6); ax.set_aspect("equal"); ax.axis("off")
    stages = [("S1", "Sensing", "Site video is\nsampled into frames", icon_camera, "Machine"),
              ("S2", "Appraisal", "VLMs code each\nscene, with evidence\nand confidence", icon_chip, "Machine"),
              ("S3", "Composite", "Rules combine codes\ninto risk severity\nand safety outcome", icon_gauge, "Machine"),
              ("S4", "Escalation", "Each case is cleared\nor referred for\nhuman review", icon_fork, "Adjudicator"),
              ("S5", "Action", "From an advisory\nnotice to a\nstop-work order", icon_warning, "Decision-maker")]
    w, gap, x0, y0, h = 1.72, 0.32, 0.12, 0.62, 2.55
    for i, (code, name, desc, icon, who) in enumerate(stages):
        x = x0 + i * (w + gap)
        focus = code == "S2"
        box(ax, x, y0, w, h, fc=PALEBLUE if focus else "white", ec=BLUE if focus else GREY,
            lw=1.6 if focus else 0.9, r=0.08)
        ax.text(x + w / 2, y0 + h - 0.25, f"{code}  {name}", ha="center", va="center", fontsize=8.5,
                fontweight="bold", color=DKBLUE if not focus else BLUE)
        icon(ax, x + w / 2, y0 + h - 0.85, s=1.15)
        ax.text(x + w / 2, y0 + 0.86, desc, ha="center", va="center", fontsize=6.4, color=INK2, linespacing=1.25)
        # who acts
        human = who != "Machine"
        if human:
            icon_person(ax, x + 0.3, y0 + 0.2, s=0.62, col=ORANGE)
        else:
            icon_chip(ax, x + 0.3, y0 + 0.2, s=0.42, col=MUTED, text="")
        ax.text(x + 0.5, y0 + 0.2, who, ha="left", va="center", fontsize=6.3,
                color=ORANGE if human else MUTED, fontweight="bold" if human else "normal")
        ax.plot([x + 0.12, x + w - 0.12], [y0 + 0.42, y0 + 0.42], color=LTGREY, lw=0.7)
        if i < 4:
            arrow(ax, x + w + 0.04, y0 + h - 0.85, x + w + gap - 0.04, y0 + h - 0.85, col=INK2, lw=1.2)
    xs = x0 + (w + gap)
    ax.text(xs + w / 2, y0 + h + 0.2, "Evaluated in this study", ha="center", va="center", fontsize=7.5,
            color="white", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.25", fc=BLUE, ec=BLUE))
    save(fig, "fig01_framework")


# ------------------------------------------------------------------ Fig 2: protocol
def fig02():
    fig, ax = plt.subplots(figsize=(W2, 4.55))
    ax.set_xlim(0, 10); ax.set_ylim(0, 6.5); ax.set_aspect("equal"); ax.axis("off")

    def band(y, h, title):
        box(ax, 0.05, y, 9.9, h, fc=PALE, ec=LTGREY, lw=0.8, r=0.1, z=0)
        ax.text(0.2, y + h - 0.2, title, fontsize=8.5, fontweight="bold", color=INK, va="center")

    def card(x, y, w, h, icon, title, sub, focus=False):
        box(ax, x, y, w, h, fc="white", ec=BLUE if focus else GREY, lw=1.2 if focus else 0.8, r=0.07, z=1)
        icon(ax, x + 0.42, y + h / 2, s=0.9)
        ax.text(x + 0.82, y + h / 2 + 0.17, title, fontsize=7.2, fontweight="bold", color=INK, va="center")
        ax.text(x + 0.82, y + h / 2 - 0.18, sub, fontsize=6.2, color=INK2, va="center", linespacing=1.2)

    # (a) data preparation
    band(5.2, 1.25, "(a) Data preparation")
    cy, ch = 5.3, 0.8
    card(0.25, cy, 2.95, ch, icon_film, "TikTok search", "717 downloaded;\n200 drawn from 334 eligible")
    card(3.5, cy, 2.95, ch, icon_mask, "Masked and trimmed", "Overlay text blurred;\n66 clips cut to one scenario")
    card(6.75, cy, 3.0, ch, icon_frames, "Frames sampled", "1 frame per second, up to 90;\nsame frames for all models")
    arrow(ax, 3.22, cy + ch / 2, 3.48, cy + ch / 2); arrow(ax, 6.47, cy + ch / 2, 6.73, cy + ch / 2)

    # (b) coding
    band(1.95, 3.05, "(b) Coding of 15 safety dimensions")
    card(0.25, 3.52, 2.75, 1.1, lambda a, x, y, s: icon_chip(a, x, y, s, BLUE, "VLM"),
         "Seven VLMs", "3 commercial and\n4 open-weight models", focus=True)
    card(3.2, 3.52, 2.75, 1.1, lambda a, x, y, s: icon_person(a, x, y, s * 1.2, ORANGE),
         "Two annotators", "Full video; blind to\nmodels and each other")
    sx, sw = 6.4, 3.4
    box(ax, sx, 3.52, sw, 1.1, fc="white", ec=GREY, lw=0.8, r=0.07, z=1)
    ax.text(sx + 0.15, 4.47, "One coding manual for all raters", fontsize=7, fontweight="bold", color=INK, va="center")
    spec = ["Video authenticity", "Worker count", "Camera view", "Sector", "Work environment",
            "Phase, trade, equipment", "Hazard", "Hazard energy", "Proximity to source", "Controls",
            "Behaviour", "PPE present, missing"]
    for k, s in enumerate(spec):
        col, row = divmod(k, 6)
        ax.text(sx + 0.15 + col * 1.78, 4.27 - row * 0.135, "•  " + s, fontsize=5.5, color=INK2, va="center")
    arrow(ax, 6.0, 4.07, 6.38, 4.07)
    ax.text(3.08, 4.07, "+", ha="center", va="center", fontsize=10, color=INK2)
    rx, ry, rw, rh = 0.25, 2.1, 9.55, 1.3
    box(ax, rx, ry, rw, rh, fc="white", ec=BLUE, lw=1.2, r=0.07, z=1)
    arrow(ax, 4.6, 3.5, 4.6, 3.42, col=INK2)
    ax.text(rx + 0.15, ry + rh - 0.17, "Example model record (Gemini-3.5 Flash, one clip, abridged): code and evidence sentence",
            fontsize=6.6, fontweight="bold", color=BLUE, va="center")
    rows = [("Hazard", "falls from height",
             "“The roofer is working on an elevated sloped roof without fall protection …”"),
            ("Proximity to source", "close proximity",
             "“The roofer is sitting directly on the edge of the roof slope.”"),
            ("Missing PPE", "hard hat, fall-arrest harness",
             "“The roofer is working at height without a safety harness or a hard hat.”"),
            ("Behaviour", "unsafe",
             "“The roofer is working on an elevated roof edge without any fall arrest system.”")]
    for k, (dim, code, ev) in enumerate(rows):
        yy = ry + rh - 0.4 - k * 0.18
        ax.text(rx + 0.15, yy, dim, fontsize=6.2, fontweight="bold", color=INK, va="center")
        ax.text(rx + 1.9, yy, code, fontsize=6.2, color=INK, va="center")
        ax.text(rx + 4.05, yy, ev, fontsize=5.8, color=INK2, va="center", style="italic")
    ax.plot([rx + 0.15, rx + rw - 0.15], [ry + 0.3, ry + 0.3], color=LTGREY, lw=0.7)
    ax.text(rx + 0.15, ry + 0.15, "Confidence: 5 of 5        Derived by rules: risk severity high; safety outcome unsafe",
            fontsize=6.2, color=INK, va="center")

    # (c) analyses
    band(0.05, 1.8, "(c) Analyses")
    items = [("RQ 1: Reliability", "Observed agreement, kappa,\nand AC1 under label imbalance;\nrepeatability of each model"),
             ("RQ 2: Warning signals", "Self-reported confidence and\nmodel disagreement as\nreferral signals"),
             ("RQ 3: Risk score", "Which component judgments\ndrive disagreement on\nthe risk score"),
             ("RQ 4: Deployment", "Accuracy against the\nannotator consensus;\ndecision table for use")]
    for k, (title, sub) in enumerate(items):
        x = 0.25 + k * 2.42
        box(ax, x, 0.2, 2.25, 1.3, fc="white", ec=GREY, lw=0.8, r=0.07, z=1)
        ax.text(x + 0.15, 1.27, title, fontsize=7.2, fontweight="bold", color=DKBLUE, va="center")
        ax.text(x + 0.15, 0.72, sub, fontsize=6.2, color=INK2, va="center", linespacing=1.3)
    arrow(ax, 5.0, 2.12, 5.0, 1.92, col=INK2)
    save(fig, "fig02_protocol")


# ------------------------------------------------------------------ Fig 3: kappa vs AC1, single-value dimensions
def read_rel():
    return {r["dimension"]: r for r in csv.DictReader(open(RES / "reliability_by_dimension.csv"))}


def fig03():
    rel = read_rel()
    dims = ["sector", "worker_count", "behavior", "hazard_energy", "video_authenticity",
            "camera", "proximity_to_source", "safety_outcome"]
    dims.sort(key=lambda d: float(rel[d]["top_share"]))
    po = [float(rel[d]["p_o"]) for d in dims]
    ac = [float(rel[d]["ac1"]) for d in dims]
    ka = [float(rel[d]["kappa"]) for d in dims]
    sh = [float(rel[d]["top_share"]) for d in dims]
    x = np.arange(len(dims)); bw = 0.25
    fig, ax = plt.subplots(figsize=(W2, 3.0))
    for off, vals, col, lab in ((-bw, po, GREY, "Observed agreement"), (0, ac, BLUE, "Gwet's AC1"),
                                (bw, ka, ORANGE, "Fleiss' kappa")):
        ax.bar(x + off, vals, bw * 0.92, color=col, label=lab, zorder=2)
    for xi, k in zip(x, ka):
        ax.text(xi + bw, k + 0.015, f"{k:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels([DIM[d].replace(" ", "\n", 1) + f"\n({s*100:.0f}%)" for d, s in zip(dims, sh)],
                       fontsize=7.2, linespacing=1.3)
    ax.set_ylim(0, 1.12); ax.set_ylabel("Agreement among the seven models")
    clean(ax, "y")
    i = dims.index("safety_outcome")
    ax.text(x[i], 0.95, f"{po[i]*100:.0f}% agreement,\nyet kappa {ka[i]:.2f}", ha="center", va="bottom",
            fontsize=6.8, color=INK, fontweight="bold", linespacing=1.2)
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, 1.12), handlelength=1.0, columnspacing=1.4)
    save(fig, "fig03_kappa_imbalance")


# ------------------------------------------------------------------ Fig 4: kappa and AC1, all 17 dimensions
def fig04():
    rel = read_rel()
    items = []
    for d, r in rel.items():
        if d not in DIM:
            continue
        if r["kind"] == "multi":
            items.append((d, float(r["macro_kappa"]), float(r["macro_ac1"])))
        elif r.get("kappa"):
            items.append((d, float(r["kappa"]), float(r["ac1"])))
    items.sort(key=lambda t: -t[1])
    y = np.arange(len(items))[::-1]; bh = 0.38
    fig, ax = plt.subplots(figsize=(W2 * 0.78, 4.3))
    ax.barh(y + bh / 2, [t[2] for t in items], bh * 0.92, color=BLUE, label="Gwet's AC1", zorder=2)
    ax.barh(y - bh / 2, [t[1] for t in items], bh * 0.92, color=ORANGE, label="Fleiss' kappa", zorder=2)
    absence = {"controls", "ppe_missing"}
    ax.set_yticks(y)
    ax.set_yticklabels([DIM[t[0]] + ("  ▲" if t[0] in absence else "") for t in items])
    for tick, t in zip(ax.get_yticklabels(), items):
        if t[0] in absence:
            tick.set_fontweight("bold")
    ax.set_xlim(0, 1); ax.set_xlabel("Agreement coefficient among the seven models")
    clean(ax, "x"); ax.spines["left"].set_visible(False)
    h = ax.get_legend_handles_labels()
    ax.legend(h[0] + [Line2D([], [], ls="", marker="^", color=INK, ms=5)],
              h[1] + ["Absence judgment"], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3,
              handlelength=1.0, columnspacing=1.4)
    save(fig, "fig04_kappa_ac1_all")


# ------------------------------------------------------------------ Fig 5: confidence distribution
def fig05():
    import build_paper_assets as bpa
    d = bpa.Data("results_4th")
    n = len(d.ids)
    LEVEL = {1: "#c4501f", 2: "#f4a37f", 3: "#b7d3f6", 4: "#5598e7", 5: DKBLUE}
    rows = []
    for m in MODELS:
        vals = d.confidence(m)
        rows.append((m, {l: vals.count(l) / n for l in LEVEL}, (n - len(vals)) / n, vals))
    rows.sort(key=lambda r: -np.mean(r[3]))
    fig, ax = plt.subplots(figsize=(W2, 2.7))
    for i, (m, share, miss, vals) in enumerate(rows):
        left = 0
        for l, c in LEVEL.items():
            w = share[l]
            if w > 0:
                ax.barh(i, w * 100, left=left, height=0.62, color=c, edgecolor="white", lw=0.8)
                if w > 0.06:
                    ax.text(left + w * 50, i, str(l), ha="center", va="center", fontsize=7,
                            color="white" if l in (1, 4, 5) else INK)
                left += w * 100
        if miss > 0:
            ax.barh(i, miss * 100, left=left, height=0.62, color=LTGREY, edgecolor="white", lw=0.8)
            if miss > 0.25:
                ax.text(left + miss * 50, i, "no valid rating", ha="center", va="center", fontsize=6.8, color=INK2)
        flagged = sum(v in (1, 2) for v in vals) / n * 100
        ax.text(104, i, f"{np.mean(vals):.2f}", va="center", fontsize=7.5, color=INK)
        ax.text(117, i, "0%" if flagged == 0 else ("<1%" if flagged < 1 else f"{flagged:.1f}%"),
                va="center", fontsize=7.5, color=ORANGE if flagged == 0 else INK,
                fontweight="bold" if flagged == 0 else "normal")
    ax.text(104, -0.78, "Mean", fontsize=7, color=MUTED, va="center")
    ax.text(117, -0.78, "Flagged", fontsize=7, color=MUTED, va="center")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([MNAME[r[0]] for r in rows])
    ax.invert_yaxis(); ax.set_xlim(0, 100); pct_axis(ax)
    ax.set_xlabel("Share of the 200 clips at each self-reported confidence level (1 = lowest, 5 = highest)")
    clean(ax, None); ax.spines["left"].set_visible(False)
    ax.legend(handles=[Patch(color=LEVEL[1], label="1"), Patch(color=LEVEL[2], label="2"),
                       Patch(color=LEVEL[3], label="3"), Patch(color=LEVEL[4], label="4"),
                       Patch(color=LEVEL[5], label="5"), Patch(color=LTGREY, label="No valid rating")],
              loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=6, handlelength=1.0)
    ax.text(0, -0.95, "Levels 1 and 2 trigger the adjudication flag", fontsize=6.8, color=ORANGE,
            va="center", transform=ax.get_yaxis_transform())
    save(fig, "fig05_confidence")


# ------------------------------------------------------------------ figs 6-8 use the rater-pattern results
def load_R():
    with open(RES / "rater_patterns_R.pkl", "rb") as fh:
        return pickle.load(fh)


def fig06(R):
    raters = R["RATERS"]
    pairs = [(i, j) for i in range(len(raters)) for j in range(i + 1, len(raters))]
    S = {cs: R["SIM"][cs] * 100 for cs in ("all", "definite")}
    pairs.sort(key=lambda p: S["all"][p])

    def kind(p):
        a, b = raters[p[0]], raters[p[1]]
        if {a, b} == {"A", "B"}:
            return "ab"
        if "A" in (a, b) or "B" in (a, b):
            return "am"
        return "cc" if a in COMMERCIAL and b in COMMERCIAL else "mm"
    COL = {"cc": AQUA, "mm": GREY, "am": ORANGE, "ab": BLUE}
    LAB = {"cc": "Two commercial models", "mm": "Other pairs of models", "am": "An annotator and a model",
           "ab": "Annotator A and Annotator B"}
    top = [f"{MNAME[raters[p[0]]]} – {MNAME[raters[p[1]]]}" for p in pairs[::-1][:5]]
    print("  Fig 6, most similar pairs (all clips):", "; ".join(top))
    fig, axes = plt.subplots(1, 2, figsize=(W2, 6.1), sharey=True)
    y = np.arange(len(pairs))
    for ax, cs, title in zip(axes, ("all", "definite"), ("(a) All 200 clips", "(b) Definite clips")):
        v = [S[cs][p] for p in pairs]
        ax.barh(y, v, 0.72, color=[COL[kind(p)] for p in pairs], zorder=2)
        for yy, vv in zip(y, v):
            ax.text(vv + 0.6, yy, f"{vv:.0f}", va="center", fontsize=6, color=INK2)
        ax.set_xlim(30, 90); pct_axis(ax); clean(ax, "x"); ax.spines["left"].set_visible(False)
        ax.set_title(title); ax.set_xlabel("Mean agreement over the 15 coded dimensions")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{MNAME[raters[p[0]]]} – {MNAME[raters[p[1]]]}" for p in pairs], fontsize=6.6)
    axes[0].legend(handles=[Patch(color=COL[k], label=LAB[k]) for k in ("cc", "mm", "am", "ab")],
                   loc="lower center", bbox_to_anchor=(1.05, 1.035), ncol=4, handlelength=1.0,
                   columnspacing=1.2, fontsize=7)
    save(fig, "fig06_rater_similarity")


KCOL = {"human-human": BLUE, "human-model": ORANGE, "model-model": AQUA}
KLAB = {"human-human": "Annotator A – Annotator B", "human-model": "Model – annotator (mean of 14 pairs)",
        "model-model": "Model – model (mean of 21 pairs)"}


def fig07(R):
    S = R["SUM"]
    order = sorted({d for d, _ in S}, key=lambda d: -S[(d, "all")]["human-human"])
    y = np.arange(len(order))[::-1]; bh = 0.26
    fig, axes = plt.subplots(1, 2, figsize=(W2, 6.0), sharey=True)
    for ax, cs, title in zip(axes, ("all", "definite"), ("(a) All 200 clips", "(b) Definite clips")):
        for k, off in zip(KCOL, (bh, 0, -bh)):
            m = np.array([S[(d, cs)][k] for d in order]) * 100
            lo = np.array([S[(d, cs)][k + "_lo"] for d in order]) * 100
            hi = np.array([S[(d, cs)][k + "_hi"] for d in order]) * 100
            ax.barh(y + off, m, bh * 0.9, color=KCOL[k], label=KLAB[k], zorder=2)
            ax.errorbar(m, y + off, xerr=[m - lo, hi - m], fmt="none", ecolor=INK2, elinewidth=0.6,
                        capsize=1.2, capthick=0.6, zorder=3)
        ax.set_xlim(0, 100); pct_axis(ax); clean(ax, "x"); ax.spines["left"].set_visible(False)
        ax.set_title(title); ax.set_xlabel("Agreement (bars: mean; lines: 95% bootstrap interval)")
    axes[0].set_yticks(y); axes[0].set_yticklabels([DIM[d] for d in order])
    axes[0].legend(loc="lower center", bbox_to_anchor=(1.02, 1.035), ncol=3, handlelength=1.0,
                   columnspacing=1.2)
    save(fig, "fig07_agreement_by_pair")


def _heat(ax, M, rows, cols, fmt, vmin, vmax, title, white_at, split=None):
    im = ax.imshow(M, cmap=BLUES, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, fmt(M[i, j]), ha="center", va="center", fontsize=6.3,
                    color="#ffffff" if M[i, j] >= white_at else INK)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=40, ha="right", fontsize=6.9)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=7)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    if split is not None:
        ax.axvline(split, color="white", linewidth=3)
    if title:
        ax.set_title(title, fontsize=8.5)
    return im


def fig08(R):
    """Heatmaps, as in the earlier version the authors preferred, with plain dimension names."""
    raters, B = R["RATERS"], R["BEH"]
    cols = [MNAME[r] for r in raters]
    dims, multi = R["DIMS"], R["MULTI"]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 8.2), gridspec_kw=dict(height_ratios=[17, 8.5]))
    U = np.array([[B[(d, r)]["unclear"] * 100 for r in raters] for d in dims])
    _heat(a1, U, [DIM[d] for d in dims], cols, lambda x: f"{x:.0f}" if x >= 0.5 else "·", 0, 60,
          "(a) Share of clips coded “unclear” (%)", 33, split=1.5)
    L = np.array([[B[(d, r)]["lpc"] for r in raters] for d in multi])
    _heat(a2, L, [DIM[d] for d in multi], cols, lambda x: f"{x:.1f}", 0, 2.6,
          "(b) Mean number of substantive labels per clip (excluding “none” and “unclear”)", 1.43, split=1.5)
    fig.tight_layout(h_pad=2.2)
    save(fig, "fig08_label_use")


# ------------------------------------------------------------------ figs 9-10 use the consensus reference
def consensus():
    import consensus_reference as C
    from consensus_figs import curve
    plt.rcParams.update(RC)            # consensus_figs imports an older style; restore this one
    ids, REF, OUT_, CONF, A, B = C.load()
    keys = sorted(REF)
    W = {m: {k: not C.correct(OUT_[m][k], REF[k], k[1]) for k in keys} for m in MODELS}
    MAJ = {k: C.vote([OUT_[m][k] for m in MODELS], [1.0] * 7, k[1]) for k in keys}
    acc, n = {}, {}
    for d in C.CODED:
        ks = [k for k in keys if k[1] == d]
        n[d] = len(ks)
        acc[d] = {m: 1 - np.mean([W[m][k] for k in ks]) for m in MODELS}
        acc[d]["majority"] = np.mean([(MAJ[k] is not None) and C.correct(MAJ[k], REF[k], d) for k in ks])
    grid = np.linspace(0, 1, 401)
    DIS = {k: C.disagreement([OUT_[m][k] for m in MODELS], k[1]) for k in keys}
    curves = {"confidence": [], "disagreement": []}
    for m in MODELS:
        ks = [k for k in keys if CONF[m][k[0]] is not None]
        wr = [W[m][k] for k in ks]
        for sig, sc in (("confidence", [-CONF[m][k[0]] for k in ks]), ("disagreement", [DIS[k] for k in ks])):
            x, yv = curve(sc, wr)
            curves[sig].append(np.interp(grid, x, yv))
    return acc, n, grid, curves


def fig09(grid, curves):
    fig, ax = plt.subplots(figsize=(W2 * 0.62, 3.5))
    ax.plot([0, 100], [0, 100], color=GREY, lw=1.2, zorder=1)
    g = grid * 100
    i10 = np.argmin(np.abs(g - 10))
    for sig, col, lab, ly in (("disagreement", AQUA, "Model disagreement", 0),
                              ("confidence", ORANGE, "Self-reported confidence", 0)):
        Y = np.array(curves[sig]) * 100
        med = np.median(Y, axis=0)
        ax.fill_between(g, Y.min(axis=0), Y.max(axis=0), color=col, alpha=0.15, lw=0)
        ax.plot(g, med, color=col, lw=2, zorder=3)
        ax.plot(10, med[i10], "o", ms=5, color=col, mec="white", mew=1, zorder=4)
        ax.text(11.5, med[i10] + (1.5 if sig == "disagreement" else -1.5), f"{med[i10]:.0f}%", fontsize=7.5,
                color=col, fontweight="bold", va="bottom" if sig == "disagreement" else "top")
    ax.axvline(10, color=LTGREY, lw=0.8, zorder=0)
    ax.text(10.8, 97, "10% of judgments reviewed", fontsize=6.6, color=MUTED, va="top")
    ax.text(60, 86, "Model disagreement", color=AQUA, fontsize=7.5, fontweight="bold")
    ax.text(30, 56, "Self-reported\nconfidence", color=ORANGE, fontsize=7.5, fontweight="bold")
    ax.text(80, 74.5, "Random review", color=MUTED, fontsize=7, ha="center", va="center",
            rotation=38, rotation_mode="anchor")
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); pct_axis(ax, "x"); pct_axis(ax, "y")
    ax.set_xlabel("Share of judgments referred for review"); ax.set_ylabel("Share of errors detected")
    clean(ax, "both")
    print(f"  Fig 9, median errors found at 10%: disagreement "
          f"{np.median(np.array(curves['disagreement'])[:, i10])*100:.1f}%, confidence "
          f"{np.median(np.array(curves['confidence'])[:, i10])*100:.1f}%")
    save(fig, "fig09_referral")


def fig10(acc, n):
    """Heatmap of accuracy by model and dimension, as in the earlier version, with plain names."""
    order = sorted(acc, key=lambda d: -np.mean([acc[d][m] for m in MODELS]))
    cols = MODELS + ["majority"]
    M = np.array([[acc[d][c] * 100 for c in cols] for d in order])
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = _heat(ax, M, [f"{DIM[d]}  (n = {n[d]})" for d in order],
               [MNAME[m] for m in MODELS] + ["Majority vote"], lambda x: f"{x:.0f}", 20, 100, None, 70,
               split=6.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5, length=0)
    cb.set_label("Accuracy against the annotator consensus (%)", fontsize=7, color=INK2)
    save(fig, "fig10_accuracy")


if __name__ == "__main__":
    fig01(); fig02(); fig03(); fig04(); fig05()
    R = load_R(); fig06(R); fig07(R); fig08(R)
    acc, n, grid, curves = consensus(); fig09(grid, curves); fig10(acc, n)
