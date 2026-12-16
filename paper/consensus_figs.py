#!/usr/bin/env python3
"""
Figures for the consensus-reference analyses (paper/consensus_reference.py).

    python paper/consensus_figs.py

  figc1_accuracy.png    accuracy against the annotator consensus, model x dimension
  figc2_detection.png   detection curves: disagreement vs confidence vs random referral
Also prints plain-majority accuracy by dimension (used for the decision table).
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "video_classification" / "src"))
sys.path.insert(0, str(REPO / "paper"))
import consensus_reference as C
from rater_patterns_figs import plt, BLUES, KIND_COL, INK, INK2, MUTED, GRID, AXIS, SURF, _style, _save
from analysis_common import MODEL_ORDER
from human_comparison import DISPLAY

OUT = REPO / "paper" / "figs_patterns"


def curve(scores, wrong):
    scores, wrong = np.asarray(scores, float), np.asarray(wrong, float)
    n, W = len(scores), wrong.sum()
    xs, ys, cn, cw = [0.0], [0.0], 0.0, 0.0
    for lv in sorted(set(scores), reverse=True):
        sel = scores == lv
        cn += sel.sum(); cw += wrong[sel].sum()
        xs.append(cn / n); ys.append(cw / W)
    return np.array(xs), np.array(ys)


def main():
    ids, REF, OUT_, CONF, A, B = C.load()
    keys = sorted(REF)
    W = {m: {k: not C.correct(OUT_[m][k], REF[k], k[1]) for k in keys} for m in MODEL_ORDER}
    MAJ = {k: C.vote([OUT_[m][k] for m in MODEL_ORDER], [1.0] * 7, k[1]) for k in keys}
    dims = C.CODED
    acc = {d: {m: 1 - np.mean([W[m][k] for k in keys if k[1] == d]) for m in MODEL_ORDER} for d in dims}
    for d in dims:
        ks = [k for k in keys if k[1] == d]
        acc[d]["majority"] = np.mean([(MAJ[k] is not None) and C.correct(MAJ[k], REF[k], d) for k in ks])
    n = {d: sum(1 for k in keys if k[1] == d) for d in dims}
    order = sorted(dims, key=lambda d: -np.mean([acc[d][m] for m in MODEL_ORDER]))
    print("Plain-majority accuracy by dimension (reference judgments):")
    for d in order:
        print(f"  {d:22} n={n[d]:3d}  majority {acc[d]['majority']*100:5.1f}%   "
              f"model range {min(acc[d][m] for m in MODEL_ORDER)*100:5.1f}-{max(acc[d][m] for m in MODEL_ORDER)*100:5.1f}%")

    # ---------------- figure c1: accuracy heatmap
    cols = MODEL_ORDER + ["majority"]
    names = [DISPLAY[m] for m in MODEL_ORDER] + ["Plain majority"]
    M = np.array([[acc[d][c] * 100 for c in cols] for d in order])
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    im = ax.imshow(M, cmap=BLUES, vmin=20, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6.5,
                    color="#ffffff" if M[i, j] >= 70 else INK)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(names, rotation=40, ha="right", fontsize=7)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{d}  (n = {n[d]})" for d in order], fontsize=7)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axvline(6.5, color=SURF, linewidth=3)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5)
    cb.set_label("Accuracy against the annotator consensus (%)", fontsize=7, color=INK2)
    _save(fig, OUT / "figc1_accuracy.png")

    # ---------------- figure c2: detection curves (median and range over models)
    grid = np.linspace(0, 1, 201)
    curves = {"confidence": [], "disagreement": []}
    DIS = {k: C.disagreement([OUT_[m][k] for m in MODEL_ORDER], k[1]) for k in keys}
    for m in MODEL_ORDER:
        ks = [k for k in keys if CONF[m][k[0]] is not None]
        wr = [W[m][k] for k in ks]
        for sig, sc in (("confidence", [-CONF[m][k[0]] for k in ks]), ("disagreement", [DIS[k] for k in ks])):
            x, y = curve(sc, wr)
            curves[sig].append(np.interp(grid, x, y))
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.plot([0, 100], [0, 100], color=AXIS, linewidth=1.2, label="Random referral")
    for sig, col, lab in (("disagreement", KIND_COL["model-model"], "Model disagreement"),
                          ("confidence", KIND_COL["human-model"], "Self-reported confidence")):
        Y = np.array(curves[sig]) * 100
        ax.fill_between(grid * 100, Y.min(axis=0), Y.max(axis=0), color=col, alpha=0.12, linewidth=0)
        ax.plot(grid * 100, np.median(Y, axis=0), color=col, linewidth=2, label=f"{lab} (median of seven models)")
    for b in (5, 10, 20):
        ax.axvline(b, color=GRID, linewidth=0.8, zorder=0)
        ax.text(b + 0.8, 97, f"{b}%", fontsize=6.5, color=MUTED, va="top")
    _style(ax); ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel("Share of judgments referred for review (%)", fontsize=7.5)
    ax.set_ylabel("Share of incorrect judgments detected (%)", fontsize=7.5)
    ax.legend(loc="lower right", fontsize=7)
    _save(fig, OUT / "figc2_detection.png")
    print(f"Wrote figc1_accuracy.png and figc2_detection.png to {OUT}")


if __name__ == "__main__":
    main()
