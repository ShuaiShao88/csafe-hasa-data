"""Figures for rater_patterns.py. Static PNGs for the Word report.

Colours follow the validated reference palette: pair kinds use categorical slots
1-3 (validated all-pairs); heatmaps use the single-hue blue ramp; label shares use
slots in fixed order with 'unclear' in neutral grey.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURF = "#e1e0d9", "#c3c2b7", "#ffffff"
KIND_COL = {"human-human": "#2a78d6", "human-model": "#eb6834", "model-model": "#1baf7a"}
KIND_LAB = {"human-human": "Annotator A – Annotator B", "human-model": "Model – annotator (mean of 14 pairs)",
            "model-model": "Model – model (mean of 21 pairs)"}
SIDE_COL = {"A": "#6250d6", "B": "#eda100", "neither": AXIS}
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])

plt.rcParams.update({
    "font.family": "Helvetica", "font.size": 8, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "xtick.major.size": 0,
    "ytick.major.size": 0, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "figure.facecolor": SURF, "axes.facecolor": SURF,
    "legend.frameon": False, "legend.fontsize": 7.5, "savefig.dpi": 220,
})


def _style(ax, xgrid=True):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    if xgrid:
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def _pctax(ax, lo=0, hi=100):
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.0f}%"))


def _save(fig, path):
    fig.savefig(path, bbox_inches="tight", facecolor=SURF)
    fig.savefig(Path(path).with_suffix(".pdf"), bbox_inches="tight", facecolor=SURF)   # vector, for submission
    plt.close(fig)


def fig_three_way(R, out, order):
    S = R["SUM"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 6.4), sharey=True)
    y = np.arange(len(order))[::-1]
    for ax, cs, title in zip(axes, ("all", "definite"),
                             ("a. All 200 clips", "b. Definite clips")):
        for k, off in zip(KIND_COL, (0.22, 0.0, -0.22)):
            m = np.array([S[(d, cs)][k] for d in order]) * 100
            lo = np.array([S[(d, cs)][k + "_lo"] for d in order]) * 100
            hi = np.array([S[(d, cs)][k + "_hi"] for d in order]) * 100
            ax.hlines(y + off, lo, hi, color=KIND_COL[k], linewidth=1.4, alpha=0.55)
            ax.scatter(m, y + off, s=26, color=KIND_COL[k], edgecolor=SURF, linewidth=1.2,
                       zorder=3, label=KIND_LAB[k])
        _style(ax); _pctax(ax, 15, 100)
        ax.set_title(title, fontsize=8.5)
        ax.set_yticks(y); ax.set_yticklabels(order)
        ax.set_xlabel("Agreement (95% bootstrap interval)")
        for yy in y[1::2]:
            ax.axhspan(yy - 0.5, yy + 0.5, color="#f6f6f3", zorder=0)
    axes[0].legend(loc="lower center", bbox_to_anchor=(1.05, 1.04), ncol=3, handletextpad=0.3,
                   columnspacing=1.2)
    _save(fig, out / "fig1_three_way.png")


def fig_similarity(R, out):
    names = ["Annotator A", "Annotator B", "ChatGPT-5.5", "Claude-4.8", "Gemini-3.5 Flash",
             "Qwen3-VL", "InternVL3", "Llama-4 Scout", "GLM-4.5V"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.7))
    for ax, cs, title in zip(axes, ("all", "definite"),
                             ("a. All 200 clips", "b. Definite clips")):
        M = R["SIM"][cs] * 100
        Mm = np.ma.masked_where(np.eye(len(names), dtype=bool), M)
        im = ax.imshow(Mm, cmap=BLUES, vmin=40, vmax=85)
        for i in range(len(names)):
            for j in range(len(names)):
                if i != j:
                    ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6.3,
                            color="#ffffff" if M[i, j] >= 68 else INK)
        ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
        ax.set_xticklabels(names, rotation=55, ha="right", fontsize=6.8)
        ax.set_yticklabels(names if ax is axes[0] else [""] * len(names), fontsize=6.8)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.axhline(1.5, color=SURF, linewidth=2.5); ax.axvline(1.5, color=SURF, linewidth=2.5)
        ax.set_title(title, fontsize=8.5)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5, color=MUTED)
    cb.set_label("Mean agreement over 15 coded dimensions (%)", fontsize=7, color=INK2)
    _save(fig, out / "fig2_similarity.png")


def fig_siding(R, out):
    S = R["SIDE"]
    order = sorted(S, key=lambda d: S[d]["A"] - S[d]["B"])
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    y = np.arange(len(order))
    left = np.zeros(len(order))
    for key, lab in (("A", "Closer to Annotator A"), ("B", "Closer to Annotator B"),
                     ("neither", "Equally close, or closer to neither")):
        w = np.array([S[d][key] for d in order]) * 100
        ax.barh(y, w, left=left, height=0.62, color=SIDE_COL[key], edgecolor=SURF,
                linewidth=1.5, label=lab)
        for yy, ww, ll in zip(y, w, left):
            if ww >= 9:
                ax.text(ll + ww / 2, yy, f"{ww:.0f}", ha="center", va="center", fontsize=6.5,
                        color=INK if key != "A" else "#ffffff")
        left += w
    for yy, d in zip(y, order):
        ax.text(101.5, yy, f"n = {S[d]['clips']}", va="center", fontsize=6.5, color=MUTED)
    ax.set_yticks(y); ax.set_yticklabels(order)
    _style(ax, xgrid=False); _pctax(ax, 0, 100)
    ax.set_xlabel("Share of model codes on clips where the annotators gave different definite codes")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, handlelength=1.2)
    _save(fig, out / "fig3_siding.png")


def fig_majority(R, out, order):
    MJ = R["MAJ"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 6.2), sharey=True)
    y = np.arange(len(order))[::-1]
    series = (("AB", KIND_COL["human-human"], "o", 26, "Annotator A – Annotator B", 0.22),
              ("MA", KIND_COL["human-model"], "o", 26, "Model majority – Annotator A", 0.0),
              ("MB", KIND_COL["human-model"], "^", 32, "Model majority – Annotator B", -0.22))
    for ax, cs, title in zip(axes, ("all", "definite"),
                             ("a. All 200 clips", "b. Definite clips")):
        for key, col, mk, size, lab, off in series:
            ax.scatter(np.array([MJ[d][cs][key] for d in order]) * 100, y + off, s=size, color=col,
                       marker=mk, edgecolor=SURF, linewidth=1.1, zorder=3, label=lab)
        _style(ax); _pctax(ax, 10, 100)
        ax.set_title(title, fontsize=8.5); ax.set_yticks(y); ax.set_yticklabels(order)
        ax.set_xlabel("Agreement")
        for yy in y[1::2]:
            ax.axhspan(yy - 0.5, yy + 0.5, color="#f6f6f3", zorder=0)
    axes[0].legend(loc="lower center", bbox_to_anchor=(1.05, 1.04), ncol=3, handletextpad=0.3)
    _save(fig, out / "fig4_majority.png")


def _heat(ax, M, rows, cols, fmt, vmax, title):
    im = ax.imshow(M, cmap=BLUES, vmin=0, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, fmt(M[i, j]), ha="center", va="center", fontsize=6.2,
                    color="#ffffff" if M[i, j] >= vmax * 0.55 else INK)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=40, ha="right", fontsize=6.8)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=7)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axvline(1.5, color=SURF, linewidth=2.5)
    ax.set_title(title, fontsize=8.5)
    return im


def fig_behaviour(R, out, dims, multi):
    raters, NAME, B = R["RATERS"], R["NAME"], R["BEH"]
    cols = [NAME[r] for r in raters]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.4, 8.2), gridspec_kw=dict(height_ratios=[17, 8.5]))
    U = np.array([[B[(d, r)]["unclear"] * 100 for r in raters] for d in dims])
    _heat(a1, U, dims, cols, lambda x: f"{x:.0f}" if x >= 0.5 else "·", 60,
          "a. Share of clips coded “unclear” (%)")
    L = np.array([[B[(d, r)]["lpc"] for r in raters] for d in multi])
    _heat(a2, L, multi, cols, lambda x: f"{x:.1f}", 2.6,
          "b. Mean number of substantive labels per clip (excluding “none” and “unclear”)")
    fig.tight_layout(h_pad=2.2)
    _save(fig, out / "fig5_behaviour.png")


def fig_labels(R, out, dims=("hazard", "controls", "ppe_present", "ppe_missing")):
    LAB, labels = R["LAB"], R["labels"]
    sizes = [len(labels[d]) for d in dims]
    fig, axes = plt.subplots(len(dims), 1, figsize=(6.4, 0.27 * sum(sizes) + 2.2), sharex=True,
                             gridspec_kw=dict(height_ratios=sizes))
    for ax, d, letter in zip(axes, dims, "abcd"):
        labs = sorted(labels[d], key=lambda l: LAB[(d, l)]["human-human"])
        y = np.arange(len(labs))
        for k, off in zip(KIND_COL, (0.2, 0.0, -0.2)):
            ax.scatter([LAB[(d, l)][k] for l in labs], y + off, s=22, color=KIND_COL[k],
                       edgecolor=SURF, linewidth=1.0, zorder=3, label=KIND_LAB[k])
        ax.set_yticks(y); ax.set_yticklabels([l.replace("_", " ") for l in labs], fontsize=7)
        ax.set_ylim(-0.6, len(labs) - 0.4)
        _style(ax); ax.set_xlim(-0.15, 0.95); ax.axvline(0, color=AXIS, linewidth=0.8)
        for yy in y[1::2]:
            ax.axhspan(yy - 0.5, yy + 0.5, color="#f6f6f3", zorder=0)
        ax.set_title(f"{letter}. {d}", fontsize=8.5)
    axes[-1].set_xlabel("Cohen's kappa for the label (present or absent)", fontsize=7.5)
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.4, 1.12), ncol=3, handletextpad=0.3)
    fig.tight_layout(h_pad=1.0)
    _save(fig, out / "fig6_labels.png")


def fig_difficulty(R, out, dims):
    D = R["DIFF"]
    hh, mm, rho = R["per_clip"]
    order = sorted(dims, key=lambda d: D[d]["mm_agree"] - D[d]["mm_dis"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.8, 4.6), gridspec_kw=dict(width_ratios=[1.35, 1]))
    y = np.arange(len(order))
    ag = np.array([D[d]["mm_agree"] for d in order]) * 100
    di = np.array([D[d]["mm_dis"] for d in order]) * 100
    a1.hlines(y, np.minimum(ag, di), np.maximum(ag, di), color=GRID, linewidth=1.6)
    a1.scatter(ag, y, s=30, color=KIND_COL["model-model"], edgecolor=SURF, linewidth=1.2, zorder=3,
               label="Clips where the annotators agree")
    a1.scatter(di, y, s=30, facecolor=SURF, edgecolor=KIND_COL["model-model"], linewidth=1.5, zorder=3,
               label="Clips where the annotators differ")
    a1.set_yticks(y); a1.set_yticklabels(order, fontsize=7)
    _style(a1); _pctax(a1, 40, 100); a1.set_xlabel("Model–model agreement", fontsize=7)
    a1.set_title("a. Model–model agreement by annotator agreement", fontsize=8.5)
    a1.legend(loc="lower center", bbox_to_anchor=(0.45, 1.06), ncol=1, fontsize=7)
    a2.scatter(hh * 100, mm * 100, s=12, color=KIND_COL["model-model"], alpha=0.7, edgecolor=SURF,
               linewidth=0.5)
    _style(a2); a2.grid(axis="y", color=GRID, linewidth=0.6)
    a2.set_xlim(0, 100); a2.set_ylim(30, 100)
    a2.set_xlabel("Annotator A – Annotator B agreement on the clip (%)", fontsize=7)
    a2.set_ylabel("Mean model–model agreement on the clip (%)", fontsize=7)
    a2.set_title(f"b. Per clip, 15 dimensions (Spearman ρ = {rho:.2f})", fontsize=8.5)
    fig.tight_layout(w_pad=2)
    _save(fig, out / "fig7_difficulty.png")


def fig_distribution(R, out, V, ids, dims):
    raters, NAME = R["RATERS"], R["NAME"]
    fig, axes = plt.subplots(3, 3, figsize=(6.9, 8.6))
    for ax, d, letter in zip(axes.flat, dims, "abcdefghi"):
        cnt = {}
        for r in raters:
            for v in ids:
                cnt[V[r][v][d]] = cnt.get(V[r][v][d], 0) + 1
        subst = [c for c, _ in sorted(cnt.items(), key=lambda t: -t[1]) if c not in ("unclear", "")]
        cats = subst + [c for c in ("unclear", "") if c in cnt]
        col = {c: CAT[i] for i, c in enumerate(subst)}
        col["unclear"], col[""] = AXIS, GRID
        y = np.arange(len(raters))[::-1]
        left = np.zeros(len(raters))
        for c in cats:
            w = np.array([sum(V[r][v][d] == c for v in ids) for r in raters]) / len(ids) * 100
            ax.barh(y, w, left=left, height=0.66, color=col[c], edgecolor=SURF, linewidth=1.0,
                    label=(c or "missing").replace("_", " "))
            left += w
        ax.set_yticks(y)
        ax.set_yticklabels([NAME[r] for r in raters] if ax in axes[:, 0] else [""] * len(raters),
                           fontsize=6.6)
        ax.axhline(6.5, color=INK2, linewidth=0.6)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_xlim(0, 100); ax.set_xticks([0, 50, 100]); ax.set_xticklabels(["0", "50", "100%"], fontsize=6.5)
        ax.set_title(f"{letter}. {d}", fontsize=8)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=5.8,
                  handlelength=0.9, columnspacing=0.8, handletextpad=0.3)
    fig.tight_layout(h_pad=3.2, w_pad=0.8)
    _save(fig, out / "fig8_distribution.png")


def draw_all(out, R, V=None, ids=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    order = sorted({d for d, _ in R["SUM"]}, key=lambda d: -R["SUM"][(d, "all")]["human-human"])
    fig_three_way(R, out, order)
    fig_similarity(R, out)
    fig_siding(R, out)
    fig_majority(R, out, order)
    dims = [d for d in order]
    multi = R["MULTI"]
    fig_behaviour(R, out, R["DIMS"], multi)
    fig_labels(R, out)
    fig_difficulty(R, out, R["DIMS"])
    fig_distribution(R, out, V, ids, R["SINGLE_PLUS"])
    print(f"Wrote 8 figures to {out}")
