#!/usr/bin/env python3
"""
Generate the paper's figures and data tables, and sync them into the outline.

The point is that NO statistic is ever typed into the outline by hand. Figures are
drawn from the result CSVs and tables are rendered from them, so when the numbers
change you re-run this and every asset follows. Prose is never touched: the script
only rewrites the regions between sentinel comments,

    <!-- ASSET:<name> START -->   ... generated ...   <!-- ASSET:<name> END -->

so editing the surrounding text is always safe.

    python paper/build_paper_assets.py                          # results_4th (primary arm)
    python paper/build_paper_assets.py --experiment results_3rd  # robustness arm
    python paper/build_paper_assets.py --figs-only
    python paper/build_paper_assets.py --list                    # show asset names + status

Outputs:
    paper/figs/<experiment>/fig_*.png          the figures
    video_classification/<experiment>/pairwise_agreement.csv    the missing export
    paper/AEI_SI_Outline_v1.md                 tables + figure refs synced in place
"""

import argparse
import csv
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
VC = REPO / "video_classification"
sys.path.insert(0, str(VC / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from analysis_common import (MODELS, MODEL_ORDER, OSS_MODELS, SINGLE_DIMS, MULTI_DIMS,
                             DIM_LABELS, load_rows, common_ids, conf_level,
                             detect_model_name, value_of)
from taxonomy import DIMENSIONS, DERIVED_FIELDS

# ---------------------------------------------------------------- house style
# Two-colour scheme, used consistently across every figure:
#   RED  = the prevalence-sensitive / flagged / highlighted quantity
#   BLUE = the prevalence-robust / unflagged / baseline quantity
# Explanatory wording belongs in the paper captions, never on the canvas.
BLUE = "#1F4E79"
RED = "#C1272D"
INK = BLUE
CRIMSON = RED
GREEN = BLUE
GREY = "#595959"
LGREY = "#D8D8D8"
SAND = RED
FIGW = 7.2
COMMERCIAL = ["openai", "claude", "gemini"]
# The cluster Fig. 6 boxes. The three commercial-commercial pairs occupy the top
# three of all 21 pairs (exact p = 1/C(21,3) = 7.5e-4), which is the only family
# clustering the data supports; the open-weight "bloc" reading is not (see §5.3).
BLOC = ["openai", "claude", "gemini"]
# Dimensions that ask what is ABSENT from the scene rather than what is present.
ABSENCE_DIMS = {"ppe_missing", "controls"}

# ONE typeface for every glyph in every figure. Arial is pinned deliberately:
# Helvetica on this machine has no U+25B2 (▲) or U+2192 (→), so matplotlib would
# silently substitute another face for those characters and the figure would end
# up in two fonts. Arial covers every glyph used here (κ ▲ → — · −).
# mathtext is pointed at the same family so a math-mode character cannot differ.
# fonttype 42 embeds TrueType rather than Type 3, which Elsevier requires.
FONT = "Arial"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": [FONT, "Helvetica Neue", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": FONT, "mathtext.it": FONT, "mathtext.bf": FONT,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 9, "axes.labelcolor": GREY, "text.color": GREY,
    "xtick.color": GREY, "ytick.color": GREY, "axes.edgecolor": LGREY,
    "figure.dpi": 200, "savefig.bbox": "tight",
})


def short(name):
    """'Qwen/Qwen3-VL-235B-A22B-Instruct' -> 'Qwen3-VL-235B-A22B-Instruct'."""
    return name.split("/")[-1]


# Figure labels: the name a reader recognises, not the deployment identifier.
# Exact model ids stay in Table 2 and in the per-clip JSON, which is where
# reproducibility lives — a figure axis is not the place to carry a version string.
DISPLAY = {
    "openai": "ChatGPT-5.5",
    "claude": "Claude-4.8",
    "gemini": "Gemini-3.5 Flash",
    "qwen3vl": "Qwen3-VL",
    "internvl3": "InternVL3",
    "llama4v": "Llama-4 Scout",
    "glm45v": "GLM-4.5V",
}


def label(model):
    return DISPLAY.get(model, model)


def fnum(x, nd=3):
    return "" if x is None or x == "" else f"{float(x):.{nd}f}"


# ================================================================== load data
class Data:
    """Everything the figures and tables need, loaded once."""

    def __init__(self, experiment):
        self.exp = VC / experiment
        self.name = experiment
        if not self.exp.exists():
            raise SystemExit(f"No such experiment: {self.exp}")
        self.rel = self._csv("reliability_by_dimension.csv", key="dimension")
        self.co = self._rows("cooccurrence_lift.csv")
        self.cmp = self._rows(f"compare_results_3rd_vs_{experiment}.csv") \
            if experiment == "results_4th" else []
        self.rows = {m: load_rows(self.exp, m) for m in MODEL_ORDER}
        self.names = {m: short(detect_model_name(self.exp, m)) for m in MODEL_ORDER}
        self.ids = common_ids(*self.rows.values())

    def _rows(self, fname):
        p = self.exp / fname
        if not p.exists():
            print(f"   note: {p.name} absent — assets needing it are skipped")
            return []
        with open(p) as f:
            return list(csv.DictReader(f))

    def _csv(self, fname, key):
        return {r[key]: r for r in self._rows(fname)}

    # ---- agreement between two models on one dimension, one clip
    def agree(self, a, b, vid, dim):
        va, vb = value_of(self.rows[a][vid], dim), value_of(self.rows[b][vid], dim)
        if isinstance(va, set):
            if not va and not vb:
                return 1.0
            return len(va & vb) / len(va | vb) if (va | vb) else 1.0
        return 1.0 if va == vb else 0.0

    def pairwise_agreement(self):
        """Mean agreement over all dimensions, every model pair.

        This is the export that previously existed only inside
        build_findings_summary.py, which is why Fig. 6 was not regeneratable.
        """
        dims = SINGLE_DIMS + MULTI_DIMS
        out = {}
        for i, a in enumerate(MODEL_ORDER):
            for b in MODEL_ORDER[i + 1:]:
                vals = [self.agree(a, b, v, d) for v in self.ids for d in dims]
                out[(a, b)] = out[(b, a)] = sum(vals) / len(vals)
        return out

    def confidence(self, model):
        vals = [conf_level(self.rows[model][v].get("your_confidence")) for v in self.ids]
        return [v for v in vals if v is not None]


# ===================================================================== figures
# Figures 1 and 2 are schematics, not plots: they have no underlying CSV, so they
# are drawn from the architecture described in §3.1 and §4. They live here anyway
# so the whole figure set is one command and one house style.

def _rule(ax, y, x0, x1, heavy=False):
    ax.plot([x0, x1], [y, y], color=GREY if heavy else LGREY,
            lw=1.4 if heavy else 0.7, zorder=3, solid_capstyle="butt")


def _rows(specs, base=0.5):
    """Bottom-up y bands from a top-down row list -> (centre, low, high)."""
    heights = [s["h"] for s in reversed(specs)]
    out, y = [], base
    for h in heights:
        out.append((y + h / 2, y, y + h))
        y += h
    return list(reversed(out))            # back to top-down order


def fig1_architecture(d, out):
    """The five-stage reference architecture of §3.1, as layered bands."""
    specs = [
        dict(sid="S5", name="ACTION", detail="advisory → stop-work",
             who="Human #2 authorises", test=["—"], h=0.95),
        dict(sid="S4", name="ESCALATION", detail="route or clear",
             who="Human #1 adjudicates",
             test=["calibration"], h=0.95),
        dict(sid="S3", name="RISK INDEX", detail="fixed rules", who="machine",
             test=["composite integrity"], h=0.95),
        dict(sid="S2", name="APPRAISAL", detail="VLM panel", who="machine",
             test=["reliability · calibration", "independence · validity"],
             h=1.35, mark=True),
        dict(sid="S1", name="SENSING", detail="frames", who="machine",
             test=["—"], h=0.95),
    ]
    bands = _rows(specs)
    X0, X1 = 0.0, 10.6
    CS, CD, CW, CT = 0.12, 2.45, 5.05, 7.85

    fig, ax = plt.subplots(figsize=(FIGW, 4.1))
    ax.set_xlim(-0.55, X1 + 0.15)
    ax.set_ylim(0.18, bands[0][2] + 0.72)
    ax.axis("off")

    hdr = bands[0][2] + 0.34
    for x, label in ((CS, "stage"), (CD, "what it does"), (CW, "who acts"),
                     (CT, "assurance question tested")):
        ax.text(x, hdr, label, fontsize=7, color=GREY, style="italic")

    _rule(ax, bands[0][2], X0, X1, heavy=True)
    _rule(ax, bands[-1][1], X0, X1, heavy=True)
    for spec, (cy, lo, hi) in zip(specs, bands):
        if spec.get("mark"):
            ax.axhspan(lo, hi, xmin=0.05, xmax=0.995, color=RED, alpha=0.055, zorder=0)
        else:
            _rule(ax, lo, X0, X1)
        col = RED if spec.get("mark") else BLUE
        ax.text(CS, cy, f"{spec['sid']}  {spec['name']}", fontsize=9,
                color=col, fontweight="bold", va="center")
        ax.text(CD, cy, spec["detail"], fontsize=8, color=GREY, va="center")
        ax.text(CW, cy, spec["who"], fontsize=8,
                color=RED if "Human" in spec["who"] else GREY, va="center")
        n = len(spec["test"])
        for k, line in enumerate(spec["test"]):
            ax.text(CT, cy + (n - 1) * 0.13 - k * 0.26, line, fontsize=8,
                    color=GREY, va="center")
        if spec.get("mark"):
            ax.text(CD, cy - 0.40, "the tier this paper certifies", fontsize=7.5,
                    color=RED, va="center")

    # flow direction, drawn once at the left edge rather than as arrows per band
    ax.annotate("", xy=(-0.34, bands[0][2] - 0.15), xytext=(-0.34, bands[-1][1] + 0.15),
                arrowprops=dict(arrowstyle="-|>", color=LGREY, lw=1.2))
    fig.savefig(out / "fig1_architecture.png")
    fig.savefig(out / "fig1_architecture.pdf")
    plt.close(fig)


def fig2_protocol(d, out):
    """The protocol data flow of §4 — layered bands, top to bottom."""
    specs = [
        dict(n="1", name="200 masked clips", detail="captions removed", guard=""),
        dict(n="2", name="frame sampler", detail="1 fps, cap 90", guard=""),
        dict(n="3", name="7 model runners", detail="3 commercial · 4 self-hosted",
             guard="model preflight · clip-set guard", src=True),
        dict(n="4", name="per-clip JSON", detail="labels · evidence · confidence",
             guard="_failures.json · labels_dropped"),
        dict(n="5", name="derived fields", detail="deterministic rules",
             guard="", src=True),
        dict(n="6", name="aggregated CSV", detail="one row per clip",
             guard="", src=True),
        dict(n="7", name="measurement battery", detail="p_o · κ · α · AC1 · PABAK",
             guard=""),
    ]
    for s in specs:
        s["h"] = 0.88
    bands = _rows(specs)
    X0, X1 = 0.0, 11.0
    CN, CD, CG = 0.62, 3.55, 6.75

    fig, ax = plt.subplots(figsize=(FIGW, 4.6))
    ax.set_xlim(-1.35, X1 + 0.1)
    ax.set_ylim(0.18, bands[0][2] + 0.72)
    ax.axis("off")

    hdr = bands[0][2] + 0.34
    for x, lab in ((CN, "stage"), (CD, "what it produces"),
                   (CG, "provenance guard")):
        ax.text(x, hdr, lab, fontsize=7, color=GREY, style="italic")

    _rule(ax, bands[0][2], X0, X1, heavy=True)
    _rule(ax, bands[-1][1], X0, X1, heavy=True)
    src_y = []
    for spec, (cy, lo, hi) in zip(specs, bands):
        _rule(ax, lo, X0, X1)
        ax.text(0.06, cy, spec["n"], fontsize=8, color=LGREY, va="center")
        ax.text(CN, cy, spec["name"], fontsize=9, color=BLUE,
                fontweight="bold", va="center")
        ax.text(CD, cy, spec["detail"], fontsize=8, color=GREY, va="center")
        if spec["guard"]:
            ax.text(CG, cy, spec["guard"], fontsize=8, color=RED, va="center")
        if spec.get("src"):
            src_y.append(cy)

    # taxonomy.py as a bracket spanning only the stages it generates
    bx = -0.62
    ax.plot([bx, bx], [min(src_y) - 0.16, max(src_y) + 0.16], color=RED, lw=1.8)
    for y in src_y:
        ax.annotate("", xy=(-0.06, y), xytext=(bx, y),
                    arrowprops=dict(arrowstyle="-|>", color=RED, lw=0.9))
    ax.text(bx - 0.22, sum(src_y) / len(src_y), "taxonomy.py", rotation=90,
            ha="center", va="center", fontsize=8.5, color=RED, fontweight="bold")
    ax.text(CN, bands[-1][1] - 0.42,
            "single source of truth: prompt · 7 provider schemas · derive_fields() · "
            "CSV columns", fontsize=7.5, color=RED, va="center")
    fig.savefig(out / "fig2_protocol.png")
    fig.savefig(out / "fig2_protocol.pdf")
    plt.close(fig)


from matplotlib.ticker import PercentFormatter
import numpy as np


def fig3_prevalence_trap(d, out):
    """
    Fleiss κ and Gwet AC1 against modal-category prevalence.

    Dumbbell plot emphasizing the divergence between κ and AC1
    as category prevalence becomes increasingly imbalanced.
    """
    rows = [
        (k, r)
        for k, r in d.rel.items()
        if r["kind"] == "nominal" and r.get("top_share") is not None
    ]
    rows.sort(key=lambda kr: float(kr[1]["top_share"]))

    names = [k.replace("_", " ") for k, _ in rows]
    xs = np.array([float(r["top_share"]) for _, r in rows])
    ka = np.array([float(r["kappa"]) for _, r in rows])
    ac = np.array([float(r["ac1"]) for _, r in rows])

    # Slightly shorter / cleaner aspect ratio
    fig, ax = plt.subplots(figsize=(FIGW, 4.2))

    # ------------------------------------------------------------
    # Dumbbell connectors
    # ------------------------------------------------------------
    for x, kappa, ac1 in zip(xs, ka, ac):
        ax.plot(
            [x, x],
            [kappa, ac1],
            color="#D0D0D0",
            lw=2.2,
            solid_capstyle="round",
            zorder=1,
        )

    # Agreement estimates
    ax.scatter(
        xs, ka,
        s=58,
        marker="o",
        color=RED,
        edgecolor="white",
        linewidth=0.7,
        label="Fleiss κ",
        zorder=4,
    )

    ax.scatter(
        xs, ac,
        s=56,
        marker="s",
        color=BLUE,
        edgecolor="white",
        linewidth=0.7,
        label="Gwet AC1",
        zorder=4,
    )

    # ------------------------------------------------------------
    # Axes
    # ------------------------------------------------------------
    ax.set_xlabel("Modal-category share", fontsize=9)
    ax.set_ylabel("Agreement coefficient", fontsize=9)

    ax.set_xlim(xs.min() - 0.035, xs.max() + 0.035)
    ax.set_ylim(0, 1.02)

    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))

    ax.set_yticks(np.arange(0, 1.01, 0.2))

    # ------------------------------------------------------------
    # Optional low-agreement region
    # Keep this ONLY if .40 has a defined interpretation in the paper.
    # ------------------------------------------------------------
    ax.axhspan(
        0, 0.40,
        color=RED,
        alpha=0.035,
        zorder=0
    )

    ax.text(
        ax.get_xlim()[0] + 0.005,
        0.025,
        "agreement < .40",
        fontsize=6.8,
        color=GREY,
        va="bottom",
        ha="left",
    )

    # ------------------------------------------------------------
    # Dimension labels
    #
    # Put labels consistently ABOVE the higher coefficient.
    # For very close x positions, alternate horizontal offsets.
    # ------------------------------------------------------------
    y_high = np.maximum(ka, ac)

    # automatic clustering of nearby x positions
    offsets = np.zeros(len(xs))

    close_threshold = 0.035

    i = 0
    while i < len(xs):
        cluster = [i]
        j = i + 1

        while j < len(xs) and xs[j] - xs[j - 1] < close_threshold:
            cluster.append(j)
            j += 1

        if len(cluster) == 2:
            offsets[cluster[0]] = -13
            offsets[cluster[1]] = +13

        elif len(cluster) == 3:
            offsets[cluster[0]] = -22
            offsets[cluster[1]] = 0
            offsets[cluster[2]] = +22

        elif len(cluster) > 3:
            vals = np.linspace(-28, 28, len(cluster))
            for idx, val in zip(cluster, vals):
                offsets[idx] = val

        i = j

    for name, x, y, dx in zip(names, xs, y_high, offsets):
        ax.annotate(
            name,
            xy=(x, y),
            xytext=(dx, 11),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=GREY,
            annotation_clip=False,
            zorder=6,
            arrowprops=(
                dict(
                    arrowstyle="-",
                    color="#BFBFBF",
                    lw=0.65,
                    shrinkA=2,
                    shrinkB=5,
                )
                if dx != 0
                else None
            ),
        )

    # ------------------------------------------------------------
    # Styling
    # ------------------------------------------------------------
    ax.grid(
        axis="y",
        color="#D9D9D9",
        linewidth=0.65,
        alpha=0.8,
    )
    ax.grid(axis="x", visible=False)

    ax.set_axisbelow(True)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_color("#CCCCCC")

    ax.tick_params(
        axis="both",
        colors=GREY,
        labelsize=8,
    )

    ax.legend(
        frameon=False,
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.99),
        borderaxespad=0,
        handletextpad=0.5,
    )

    fig.tight_layout()

    fig.savefig(
        out / "fig3_prevalence_trap.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def fig4_dimension_reliability(d, out):
    """Per-dimension reliability, ranked, absence-judgment dimensions highlighted."""
    items = []
    for k, r in d.rel.items():
        if k in ("your_confidence",):
            continue
        if r["kind"] == "multi":
            items.append((k, float(r["macro_kappa"]), float(r["macro_ac1"]), True))
        elif r.get("kappa"):
            items.append((k, float(r["kappa"]), float(r["ac1"]), False))
    items.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(FIGW, 5.0))
    y = range(len(items))
    for i, (k, ka, ac, multi) in zip(y, items):
        ax.plot([ka, ac], [i, i], color=LGREY, lw=5, solid_capstyle="round", zorder=1)
        ax.plot(ka, i, "o", ms=6.5, color=RED, zorder=3)
        ax.plot(ac, i, "s", ms=6, color=BLUE, zorder=3)
    labels = []
    for k, ka, ac, multi in items:
        tag = "  ▲" if k in ABSENCE_DIMS else ""
        labels.append(f"{k}{tag}")   # cardinality is stated in the caption
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=8.5)
    for tick, (k, *_rest) in zip(ax.get_yticklabels(), items):
        if k in ABSENCE_DIMS:
            tick.set_color(SAND)
            tick.set_fontweight("bold")
    ax.set_xlim(0, 1.02)
    ax.plot([], [], "o", ms=6.5, color=RED, label="κ")
    ax.plot([], [], "s", ms=6, color=BLUE, label="AC1")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncols=2)
    ax.set_xlabel("agreement")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=LGREY, lw=0.6)
    ax.set_axisbelow(True)
    fig.savefig(out / "fig4_dimension_reliability.png")
    plt.close(fig)


def fig5_confidence(d, out):
    """Per-model confidence distributions, with the adjudication-flag rate."""
    order = sorted(MODEL_ORDER, key=lambda m: -(sum(d.confidence(m)) / max(1, len(d.confidence(m)))))
    fig, ax = plt.subplots(figsize=(FIGW, 4.2))
    for i, m in enumerate(order):
        vals = d.confidence(m)
        n = len(vals) or 1
        left = 0.0
        for lvl in (1, 2, 3, 4, 5):
            frac = vals.count(lvl) / n
            if frac <= 0:
                continue
            flagged = lvl in (1, 2)          # the adjudication_flag rule
            ax.barh(i, frac, left=left, height=0.62,
                    color=CRIMSON if flagged else INK,
                    alpha=1.0 if flagged else {3: 0.35, 4: 0.65, 5: 1.0}[lvl],
                    edgecolor="white", lw=0.8)
            if frac > 0.07:
                ax.text(left + frac / 2, i, str(lvl), ha="center", va="center",
                        fontsize=8, color="white" if flagged or lvl >= 4 else GREY)
            left += frac
        mean = sum(vals) / n
        flag_rate = sum(1 for v in vals if v in (1, 2)) / n
        pct = ("0%" if flag_rate == 0 else
               "<1%" if flag_rate * 100 < 1.0 else f"{flag_rate*100:.0f}%")
        ax.text(1.02, i, f"{mean:.2f}", va="center", fontsize=8, color=GREY)
        ax.text(1.13, i, pct, va="center", fontsize=8,
                color=RED if flag_rate == 0 else GREY,
                fontweight="bold" if flag_rate == 0 else "normal")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([label(m) for m in order], fontsize=9)
    ax.set_xlim(0, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.text(1.02, -0.9, "mean", fontsize=7.5, color=GREY)
    ax.text(1.13, -0.9, "flag", fontsize=7.5, color=GREY)
    ax.set_xlabel("share of clips by self-rated confidence (1–5)")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.invert_yaxis()
    fig.savefig(out / "fig5_confidence.png")
    plt.close(fig)


def fig6_agreement_heatmap(d, out, pw):
    """7x7 mean agreement, with the correlated open-model bloc boxed."""
    order = COMMERCIAL + [m for m in MODEL_ORDER if m in OSS_MODELS]
    n = len(order)
    grid = [[float("nan") if a == b else pw[(a, b)] for b in order] for a in order]
    fig, ax = plt.subplots(figsize=(FIGW, 6.0))
    cmap = matplotlib.cm.get_cmap("Blues").copy() if hasattr(matplotlib.cm, "get_cmap") \
        else plt.get_cmap("Blues").copy()
    cmap.set_bad("#F2F2F2")          # the diagonal is not a measurement
    im = ax.imshow(grid, cmap=cmap, vmin=0.5, vmax=0.85)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            v = grid[i][j]
            ax.text(j, i, f"{v*100:.1f}", ha="center", va="center",
                    fontsize=8.5, color="white" if v > 0.755 else GREY)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    # versioned names are too wide to sit horizontally under 7 columns
    ax.set_xticklabels([label(m) for m in order], rotation=30, ha="right", fontsize=8.5)
    ax.set_yticklabels([label(m) for m in order], fontsize=9)
    # box the bloc
    idx = sorted(order.index(m) for m in BLOC)
    if idx == list(range(idx[0], idx[0] + len(idx))):
        ax.add_patch(Rectangle((idx[0] - 0.5, idx[0] - 0.5), len(idx), len(idx),
                               fill=False, edgecolor=RED, lw=2.2, zorder=5))
    else:
        for i in idx:
            for j in idx:
                if i != j:
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                           edgecolor=CRIMSON, lw=2.4, zorder=5))
    ax.axvline(len(COMMERCIAL) - 0.5, color=GREY, lw=1.2)
    ax.axhline(len(COMMERCIAL) - 0.5, color=GREY, lw=1.2)
    fig.colorbar(im, ax=ax, shrink=0.70)
    fig.savefig(out / "fig6_agreement_heatmap.png")
    plt.close(fig)


# ====================================================================== tables
def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def tab_reliability_single(d):
    rows = [(k, r) for k, r in d.rel.items()
            if (r["kind"] == "nominal" or k == "risk_severity") and r.get("top_share")]
    rows.sort(key=lambda kr: -float(kr[1]["top_share"]))
    body = []
    for k, r in rows:
        gap = float(r["ac1"]) - float(r["kappa"])
        bold = "**" if k in ("safety_outcome",) else ""
        body.append([f"`{k}`", fnum(r["top_share"], 2), fnum(r["p_o"]),
                     f"{bold}{fnum(r['kappa'])}{bold}", fnum(r["alpha"] or r["alpha_nom"]),
                     f"{bold}{fnum(r['ac1'])}{bold}", f"{bold}{gap:.3f}{bold}"])
    return md_table(["Dimension", "Share of most common label", "Observed agreement", "Fleiss' kappa",
                     "Krippendorff's alpha", "Gwet's AC1", "AC1 minus kappa"], body)


def tab_reliability_multi(d):
    rows = [(k, r) for k, r in d.rel.items() if r["kind"] == "multi"]
    rows.sort(key=lambda kr: -float(kr[1]["macro_kappa"]))
    body = []
    for k, r in rows:
        tag = " ▲" if k in ABSENCE_DIMS else ""
        bold = "**" if k in ABSENCE_DIMS else ""
        body.append([f"`{k}`{tag}", f"{bold}{fnum(r['macro_kappa'])}{bold}",
                     fnum(r["macro_ac1"]), fnum(r["jaccard"]), r["n_labels"]])
    return md_table(["Dimension", "Kappa (mean over labels)", "AC1 (mean over labels)",
                     "Jaccard similarity", "Labels"], body)


def tab_confidence(d):
    """Confidence by model. Flag rates use ALL clips as the denominator, because a
    clip whose confidence is missing or off-scale can never trigger the flag; the
    valid-value count makes that visible instead of hiding it in a smaller base."""
    body = []
    def mean_of(m):
        v = d.confidence(m); return sum(v) / len(v) if v else 0
    for m in sorted(MODEL_ORDER, key=lambda m: -mean_of(m)):
        vals = d.confidence(m)
        n_all = len(d.ids)
        flag = sum(1 for v in vals if v in (1, 2)) / n_all
        pct = "0%" if flag == 0 else ("<1%" if flag * 100 < 1 else f"{flag*100:.1f}%")
        body.append([label(m), f"{len(vals)}/{n_all}", f"{mean_of(m):.2f}",
                     min(vals), max(vals), pct])
    return md_table(["Model", "Clips with a valid confidence", "Mean", "Min", "Max",
                     "Flag rate (all clips)"], body)


def tab_parity(d, pw):
    """Mean agreement with the commercial trio: the parity table."""
    body = []
    scored = []
    for m in MODEL_ORDER:
        refs = [c for c in COMMERCIAL if c != m]
        scored.append((m, sum(pw[(m, c)] for c in refs) / len(refs)))
    for m, v in sorted(scored, key=lambda t: -t[1]):
        kind = "Commercial" if m in COMMERCIAL else "**Open**"
        body.append([f"`{d.names[m]}`", kind, f"{v*100:.1f}%"])
    return md_table(["Model", "Type", "Mean agreement with commercial trio"], body)


def tab_derived_amplification(d):
    """The four inputs to risk_severity. `hazard` is a GATE: no real hazard coded
    forces severity to `none` regardless of the other three. The docstring in
    taxonomy.py names only three inputs and is stale; the implementation rules."""
    inputs = [("hazard", "gate — no real hazard forces `none`"),
              ("hazard_energy", "sets the level"),
              ("proximity_to_source", "sets the level"),
              ("controls", "mitigates the level")]
    # counterfactual: share of risk-score disagreement removed when one input is replaced
    # by the panel consensus (severity_propagation.csv, kind == "counterfactual")
    import csv
    removed = {}
    src = Path(__file__).resolve().parent.parent / "video_classification" / "results_4th" / "severity_propagation.csv"
    for r in csv.DictReader(open(src)):
        if r["kind"] == "counterfactual":
            removed[r["label"].replace("fix ", "")] = float(r["pct"])
    body = []
    for k, role in inputs:
        r = d.rel.get(k, {})
        kap = r.get("macro_kappa") or r.get("kappa")
        body.append([f"`{k}`", role, fnum(kap), fnum(r.get("ac1") or r.get("macro_ac1")),
                     f"{removed[k]:.1f}%"])
    rs = d.rel.get("risk_severity", {})
    body.append(["`risk_severity`", "**derived from all four**",
                 f"**{fnum(rs.get('kappa'))}**", fnum(rs.get("ac1")), "—"])
    return md_table(["Dimension", "Role in the rule", "κ", "AC1", "Disagreement removed when fixed"], body)


def tab_cooccurrence(d, min_n=20, top=8):
    rows = []
    for r in d.co:
        try:
            n = int(float(r.get("joint_n") or r.get("n") or 0))   # CSV names it joint_n
            lift = float(r.get("lift", 0))
        except (TypeError, ValueError):
            continue
        if n < min_n:
            continue
        a = f"{r.get('dim_a','')}: {r.get('label_a','')}".strip(": ")
        b = f"{r.get('dim_b','')}: {r.get('label_b','')}".strip(": ")
        if any(t in (a + b) for t in ("none", "unclear")):
            continue
        pba = r.get("p_b_given_a") or r.get("cond") or ""
        rows.append((lift, [f"`{a}`", f"`{b}`", n, f"{lift:.2f}", fnum(pba, 2)]))
    rows.sort(key=lambda t: -t[0])
    return md_table(["Label A", "Label B", "n", "Lift", "P(B\\|A)"],
                    [r for _, r in rows[:top]]) or "_cooccurrence_lift.csv not found_"


def tab_compare_arms(d):
    if not d.cmp:
        return "_comparison CSV not present for this experiment_"
    want = [("mean frames per clip", "input"), ("mean frames, trimmed clips", "input"),
            ("clips with <=2 frames", "input"),
            ("noise floor (mean control self-agreement)", "noise floor"),
            ("inter-model agreement, all clips", "agreement"),
            ("inter-model agreement, trimmed clips", "agreement"),
            ("inter-model agreement, control clips", "agreement"),
            ("mean Fleiss kappa (nominal)", "reliability"),
            ("mean Krippendorff alpha (nominal)", "reliability"),
            ("mean Gwet AC1 (nominal)", "reliability"),
            ("mean macro kappa (multi-label)", "reliability"),
            ("confidence Fleiss kappa", "confidence")]
    idx = {r["feature"]: r for r in d.cmp}
    # the source CSV predates the terminology change; relabel on the way out
    RENAME = {"noise floor (mean control self-agreement)":
              "repeatability envelope (mean control self-agreement)"}
    body = []
    for feat, group in want:
        r = idx.get(feat)
        if not r:
            continue
        body.append([group.replace("noise floor", "repeatability"),
                     RENAME.get(feat, feat),
                     r.get("a", ""), r.get("b", ""), r.get("note", "")])
    return md_table(["Group", "Measure", "results_3rd", "results_4th", "Note"], body)


def tab_dimension_registry(_d):
    body = []
    for k, spec in DIMENSIONS.items():
        vocab = spec.get("values") or spec.get("labels") or []
        body.append([f"`{k}`", spec.get("title", ""), spec["card"],
                     len(vocab) if vocab else "—", "—"])
    for k in DERIVED_FIELDS:
        body.append([f"`{k}`", DIM_LABELS.get(k, k), "derived", "—",
                     "deterministic rule, not model-generated"])
    return md_table(["Field", "Title", "Cardinality", "#labels", "Note"], body)


# Context ceilings are a property of the served model, not of any result file, so
# they are authored here from README_SERVER.md and kept beside the model registry.
CONTEXT_CEILING = {"qwen3vl": "128,000", "internvl3": "65,536",
                   "llama4v": "131,072", "glm45v": "65,536"}
DEVELOPER = {"openai": "OpenAI", "claude": "Anthropic", "gemini": "Google",
             "qwen3vl": "Alibaba", "internvl3": "Shanghai AI Laboratory",
             "llama4v": "Meta", "glm45v": "Zhipu AI"}


def _clip_json(d, model):
    """Per-clip JSON for one model: frame counts and token usage."""
    out = []
    for f in sorted((d.exp / MODELS[model][0]).glob("[0-9]*.json")):
        try:
            out.append(json.loads(f.read_text()))
        except Exception:
            pass
    return out


def tab_model_panel(d):
    body = []
    for m in MODEL_ORDER:
        js = _clip_json(d, m)
        # providers name the input-token field differently (prompt_tokens vs input_tokens)
        toks = [(j.get("usage") or {}).get("prompt_tokens")
                or (j.get("usage") or {}).get("input_tokens") for j in js]
        toks = [x for x in toks if isinstance(x, int)]
        kind = "commercial API" if m in COMMERCIAL else "open weight, vLLM"
        body.append([label(m), DEVELOPER[m], f"`{d.names[m]}`", kind,
                     CONTEXT_CEILING.get(m, "—"),
                     f"{statistics.mean(toks):,.0f}" if toks else "—"])
    return md_table(["Name in figures", "Developer", "Exact model id", "Deployment",
                     "Context ceiling", "Mean prompt tokens"], body)


def tab_corpus_profile(d):
    """Corpus profile: split, durations, frames actually seen, authenticity mix."""
    cuts = {}
    for x in csv.DictReader(open(VC / "annotation" / "scene1_cuts.csv")):
        cuts[x["clip"].split("_", 1)[1].rsplit(".", 1)[0]] = x
    trimmed = [k for k, v in cuts.items() if v.get("approved", "").strip() == "1"]

    def f(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    full = [f(v["dur"]) for v in cuts.values() if f(v["dur"])]
    eff = []
    for k, v in cuts.items():
        s, e, dur = f(v.get("first_scene_start")), f(v.get("first_scene_end")), f(v["dur"])
        eff.append((e - s) if (k in trimmed and s is not None and e is not None) else dur)
    eff = [x for x in eff if x]

    def frames(exp):
        per = []
        for m in MODEL_ORDER:
            js = [json.loads(p.read_text())
                  for p in sorted((VC / exp / MODELS[m][0]).glob("[0-9]*.json"))]
            n = [j.get("n_frames") for j in js if isinstance(j.get("n_frames"), int)]
            if n:
                per.append(statistics.mean(n))
        return statistics.mean(per) if per else float("nan")

    body = [
        ["Clips", f"{len(cuts)}", "captions masked; the same clips in both conditions"],
        ["Trimmed to scenario 1", f"{len(trimmed)}", "multi-scenario clips"],
        ["Control (untrimmed)", f"{len(cuts)-len(trimmed)}",
         "unchanged by trimming; used to measure repeatability"],
        ["Full-clip duration", f"mean {statistics.mean(full):.1f} s · median "
         f"{statistics.median(full):.1f} s · range {min(full):.0f}–{max(full):.0f} s",
         f"{sum(full)/60:.1f} min total"],
        ["Scenario-1 duration", f"mean {statistics.mean(eff):.1f} s · median "
         f"{statistics.median(eff):.1f} s · range {min(eff):.0f}–{max(eff):.0f} s",
         f"{sum(eff)/60:.1f} min total (the clips analysed)"],
        ["Mean frames seen", f"untrimmed {frames('results_3rd'):.1f} · "
         f"trimmed {frames('results_4th'):.1f}", "1 frame per second, up to 90; identical for all seven models"],
    ]
    auth = {}
    for v in d.ids:
        vals = [(d.rows[m][v].get("video_authenticity") or "").strip() for m in MODEL_ORDER]
        vals = [x for x in vals if x]
        if vals:
            auth[v] = Counter(vals).most_common(1)[0][0]
    tot = len(auth) or 1
    mix = " · ".join(f"{k} {100*c/tot:.0f}%" for k, c in Counter(auth.values()).most_common())
    body.append(["Authenticity mix", mix, "most common label per clip across the seven models"])
    return md_table(["Property", "Value", "Note"], body)


def _review_csv(d, fname):
    path = d.exp / fname
    if not path.exists():
        raise FileNotFoundError(f"{fname} missing — run: python paper/review_analyses.py")
    return list(csv.DictReader(open(path)))


def tab_repeatability(d):
    rows = _review_csv(d, "repeatability_bootstrap.csv")
    body = []
    for r in rows:
        m = r["model"]
        name = "**panel**" if m == "PANEL" else f"`{label(m)}`"
        body.append([name, f"{r['self_agreement_pct']}%",
                     f"[{r['ci_lo']}, {r['ci_hi']}]", r["self_disagreement_pts"]])
    tbl = md_table(["Model", "Self-agreement", "95% CI", "Self-disagreement (pts)"], body)
    vals = [float(r["self_agreement_pct"]) for r in rows if r["model"] != "PANEL"]
    return tbl + (f"\n\nOn the 134 byte-identical control clips; bootstrap over clips. "
                  f"Per-model self-disagreement spans {100-max(vals):.1f}–{100-min(vals):.1f} "
                  f"points, an {max(vals)-min(vals):.1f}-point spread — which is why the panel "
                  f"mean is an interpretive envelope, not a significance threshold.")


def tab_severity_propagation(d):
    rows = _review_csv(d, "severity_propagation.csv")
    out = []
    for kind, title in (("attribution", "Disagreement attributable to"),
                        ("distance", "Distance between the two severities"),
                        ("counterfactual", "Fixing one input to panel consensus")):
        sub = [r for r in rows if r["kind"] == kind]
        if not sub:
            continue
        hdr = ["Input(s) that differ", "n", "% of disagreements"] if kind == "attribution" \
            else (["Distance", "n", "% of disagreements"] if kind == "distance"
                  else ["Input fixed", "residual n", "% of disagreement removed"])
        out.append(f"*{title}*\n\n" + md_table(
            hdr, [[f"`{r['label']}`" if kind != "distance" else r["label"],
                   r["n"], r["pct"]] for r in sub]))
    return "\n\n".join(out)


def tab_family_permutation(d):
    rows = _review_csv(d, "family_permutation.csv")
    keep = rows[:5]
    body = [[r["rank"], f"{r['mean_agreement_pct']}%",
             ("**" + r["models"] + "**") if r["rank"] == "1" else r["models"]]
            for r in keep]
    tbl = md_table(["Rank", "Within-group mean agreement", "Model triple"], body)
    return tbl + (f"\n\nTop 5 of all {len(rows)} ways to label three of seven models as one "
                  f"family. The observed commercial triple ranks first, giving a permutation "
                  f"p = 1/{len(rows)} = {1/len(rows):.3f} — which is also the smallest p this "
                  f"design can produce.")


TABLES = {
    "tab-reliability-single": ("§5.1 nominal reliability", tab_reliability_single),
    "tab-reliability-multi": ("§5.1 multi-label reliability", tab_reliability_multi),
    "tab-confidence": ("§5.2 confidence by model", tab_confidence),
    "tab-parity": ("§5.3 parity", tab_parity),
    "tab-derived": ("§5.4 derived-field amplification", tab_derived_amplification),
    "tab-cooccurrence": ("§5.5 co-occurrence lift", tab_cooccurrence),
    "tab-compare-arms": ("§5.6 arm comparison", tab_compare_arms),
    "tab-dimension-registry": ("Table 1 dimension registry", tab_dimension_registry),
    "tab-model-panel": ("Table 2 model panel", tab_model_panel),
    "tab-corpus-profile": ("Table 4 corpus profile", tab_corpus_profile),
    "tab-repeatability": ("Table 11 repeatability with CIs", tab_repeatability),
    "tab-severity-propagation": ("Table 12 severity propagation", tab_severity_propagation),
    "tab-family-permutation": ("§5.3 family-label permutations", tab_family_permutation),
}
FIGURES = {
    "fig1-architecture": "fig1_architecture.png",
    "fig2-protocol": "fig2_protocol.png",
    "fig3-prevalence-trap": "fig3_prevalence_trap.png",
    "fig4-dimension-reliability": "fig4_dimension_reliability.png",
    "fig5-confidence": "fig5_confidence.png",
    "fig6-agreement-heatmap": "fig6_agreement_heatmap.png",
}


# ======================================================================= sync
SENTINEL = re.compile(
    r"(<!-- ASSET:(?P<name>[\w-]+) START -->)(?P<body>.*?)(<!-- ASSET:(?P=name) END -->)",
    re.S)


def sync(md_path, assets):
    text = md_path.read_text()
    found, missing = [], []

    def repl(m):
        name = m.group("name")
        if name not in assets:
            missing.append(name)
            return m.group(0)
        found.append(name)
        return f"{m.group(1)}\n{assets[name]}\n{m.group(4)}"

    new = SENTINEL.sub(repl, text)
    if new != text:
        md_path.write_text(new)
    unplaced = [a for a in assets if a not in found]
    return found, missing, unplaced


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", default="results_4th")
    ap.add_argument("--outline", type=Path, default=HERE / "AEI_SI_Outline_v1.md")
    ap.add_argument("--figs-only", action="store_true")
    ap.add_argument("--tables-only", action="store_true")
    ap.add_argument("--list", action="store_true", help="print asset names and exit")
    ap.add_argument("--no-sync", action="store_true",
                    help="write the assets but leave the outline untouched")
    args = ap.parse_args()

    if args.list:
        print("figures:")
        for k, v in FIGURES.items():
            print(f"  ASSET:{k:<28} -> {v}")
        print("tables:")
        for k, (desc, _) in TABLES.items():
            print(f"  ASSET:{k:<28} -> {desc}")
        return

    print(f"Loading {args.experiment} …")
    d = Data(args.experiment)
    print(f"   {len(d.ids)} clips common to all {len(MODEL_ORDER)} models")

    figdir = HERE / "figs" / args.experiment
    figdir.mkdir(parents=True, exist_ok=True)
    assets = {}

    pw = None
    if not args.tables_only:
        print("Computing pairwise agreement …")
        pw = d.pairwise_agreement()
        exp_csv = d.exp / "pairwise_agreement.csv"
        with open(exp_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model_a", "model_b", "mean_agreement"])
            done = set()
            for (a, b), v in pw.items():
                if (b, a) in done:
                    continue
                done.add((a, b))
                w.writerow([a, b, f"{v:.6f}"])
        print(f"   wrote {exp_csv.relative_to(REPO)}")

        print("Drawing figures …")
        fig1_architecture(d, figdir)
        fig2_protocol(d, figdir)
        fig3_prevalence_trap(d, figdir)
        fig4_dimension_reliability(d, figdir)
        fig5_confidence(d, figdir)
        fig6_agreement_heatmap(d, figdir, pw)
        rel = figdir.relative_to(HERE)
        for name, fname in FIGURES.items():
            assets[name] = f"![{name}]({rel / fname})"
            print(f"   {fname}")

    if not args.figs_only:
        print("Rendering tables …")
        if pw is None:
            pw = d.pairwise_agreement()
        for name, (desc, fn) in TABLES.items():
            try:
                assets[name] = fn(d, pw) if fn in (tab_parity,) else fn(d)
                print(f"   {name}")
            except Exception as e:                       # a missing CSV, not a bug
                print(f"   SKIP {name}: {type(e).__name__}: {e}")

    if args.no_sync:
        print(f"\n--no-sync: {len(assets)} asset(s) written, {args.outline.name} untouched")
        return
    found, missing, unplaced = sync(args.outline, assets)
    print(f"\nSynced {len(found)} asset block(s) into {args.outline.name}")
    if missing:
        print("   sentinels with no generator:", ", ".join(sorted(set(missing))))
    if unplaced:
        print("   generated but no sentinel in the outline:", ", ".join(sorted(unplaced)))
    try:
        shown = args.outline.resolve().relative_to(REPO)
    except ValueError:                      # --outline given outside the repo
        shown = args.outline
    print(f"\nNext: python paper/build_outline_docx.py {shown}")


if __name__ == "__main__":
    main()
