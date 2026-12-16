#!/usr/bin/env python3
"""
Inter-rater reliability statistics for the CSafe v5 model annotations.

Companion to build_comparison_report.py. That report answers "how often do the
models agree?"; this one answers "is that agreement better than chance, and how
do the labels co-occur?" — the statistics a reviewer will ask for.

    python src/reliability_stats.py
    python src/reliability_stats.py --experiment results_2nd
    python src/reliability_stats.py --models openai claude gemini

Why several coefficients instead of one
--------------------------------------
Cohen's kappa is not trustworthy on its own here. safety_outcome is ~96%
"unsafe", and when one category dominates the marginals, kappa collapses toward
zero even when raters agree on almost every clip — the well-known kappa paradox
(Feinstein & Cicchetti 1990). Reporting kappa alone would understate reliability
on exactly the dimensions that matter most. So every dimension gets:

  p_o        raw observed agreement (interpretable, chance-inflated)
  kappa      Fleiss (>2 raters) / Cohen (pairwise) — chance-corrected, prevalence-sensitive
  alpha      Krippendorff — handles any number of raters, nominal or ordinal
  AC1        Gwet's coefficient — chance-corrected but prevalence-ROBUST
  PABAK      prevalence-adjusted bias-adjusted kappa

A large p_o with a small kappa but a large AC1 is the signature of the paradox,
not of unreliable raters. Ordinal dimensions (risk_severity, your_confidence)
additionally get quadratic-weighted kappa and ordinal alpha, which credit
near-misses instead of treating "low vs high" the same as "low vs medium".

Multi-label dimensions cannot take kappa directly, so each is decomposed into
one binary present/absent problem per label; the reported figure is the
macro-average over labels that appear at least MIN_LABEL_N times, plus mean
Jaccard for comparability with the main report.

Outputs (the .docx name carries the experiment, so results_3rd and results_4th
cannot overwrite each other):
    reports/CSafe_v5_Reliability_Statistics_<experiment>.docx
    <experiment>/reliability_by_dimension.csv
    <experiment>/reliability_pairwise_kappa.csv
    <experiment>/cooccurrence_lift.csv
"""

import argparse
import csv
import itertools
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

from analysis_common import (MODEL_ORDER, SINGLE_DIMS, MULTI_DIMS, DIM_LABELS,
                             add_common_args, load_rows, common_ids, sp,
                             detect_model_name, conf_level, ABSENT, HERE)

ACCENT = RGBColor(0x1F, 0x4E, 0x79)
GREY = RGBColor(0x59, 0x59, 0x59)

# A label seen fewer times than this cannot support a stable binary kappa.
MIN_LABEL_N = 10

RISK_ORDER = ["low", "medium", "high"]
OUTCOME_ORDER = ["safe", "unclear", "unsafe"]


# --------------------------------------------------------------------------
# coefficients
# --------------------------------------------------------------------------
def _counts_matrix(units):
    """units: list of per-unit rating lists -> (n_units x n_cats) count matrix."""
    cats = sorted({v for u in units for v in u})
    idx = {c: i for i, c in enumerate(cats)}
    m = np.zeros((len(units), len(cats)))
    for i, u in enumerate(units):
        for v in u:
            m[i, idx[v]] += 1
    return m, cats


def observed_agreement(units):
    """Mean proportion of agreeing rater PAIRS per unit (Fleiss' P-bar)."""
    tot = []
    for u in units:
        r = len(u)
        if r < 2:
            continue
        c = Counter(u)
        tot.append(sum(v * (v - 1) for v in c.values()) / (r * (r - 1)))
    return statistics.mean(tot) if tot else float("nan")


def fleiss_kappa(units):
    """Fleiss' kappa for any number of raters (requires constant rater count)."""
    m, cats = _counts_matrix(units)
    if m.shape[1] < 2:
        return float("nan")          # single category: kappa undefined
    n, r = m.shape[0], m.sum(axis=1)
    if len(set(r)) != 1:
        return float("nan")
    r = int(r[0])
    p_o = ((m ** 2).sum(axis=1) - r).sum() / (n * r * (r - 1))
    p_e = ((m.sum(axis=0) / (n * r)) ** 2).sum()
    return (p_o - p_e) / (1 - p_e) if p_e < 1 else float("nan")


def gwet_ac1(units):
    """Gwet's AC1 — chance-corrected but robust to skewed marginals."""
    m, cats = _counts_matrix(units)
    K = m.shape[1]
    if K < 2:
        return float("nan")
    r = m.sum(axis=1)
    p_o = statistics.mean(
        ((m[i] ** 2).sum() - r[i]) / (r[i] * (r[i] - 1))
        for i in range(m.shape[0]) if r[i] > 1)
    pi = (m / r[:, None]).mean(axis=0)
    p_e = (pi * (1 - pi)).sum() / (K - 1)
    return (p_o - p_e) / (1 - p_e) if p_e < 1 else float("nan")


def pabak(p_o, k):
    """Prevalence-adjusted bias-adjusted kappa."""
    return (p_o - 1.0 / k) / (1 - 1.0 / k) if k > 1 else float("nan")


def krippendorff_alpha(units, level="nominal", order=None):
    """Krippendorff's alpha via the coincidence matrix.

    level="ordinal" uses the standard rank-distance metric, so disagreements
    between adjacent categories cost far less than between extremes.
    """
    cats = sorted({v for u in units for v in u})
    if order:
        cats = [c for c in order if c in cats] + [c for c in cats if c not in order]
    idx = {c: i for i, c in enumerate(cats)}
    K = len(cats)
    if K < 2:
        return float("nan")

    o = np.zeros((K, K))
    for u in units:
        m = len(u)
        if m < 2:
            continue
        c = Counter(u)
        for a in c:
            for b in c:
                pairs = c[a] * (c[a] - 1) if a == b else c[a] * c[b]
                o[idx[a], idx[b]] += pairs / (m - 1)

    n_c = o.sum(axis=1)
    n = n_c.sum()
    if n < 2:
        return float("nan")

    if level == "ordinal":
        delta = np.zeros((K, K))
        for a in range(K):
            for b in range(K):
                lo, hi = min(a, b), max(a, b)
                s = n_c[lo:hi + 1].sum() - (n_c[lo] + n_c[hi]) / 2.0
                delta[a, b] = s ** 2
    else:
        delta = 1.0 - np.eye(K)

    e = np.outer(n_c, n_c).astype(float)
    np.fill_diagonal(e, n_c * (n_c - 1))
    e /= (n - 1)

    D_o = (o * delta).sum()
    D_e = (e * delta).sum()
    return 1 - D_o / D_e if D_e else float("nan")


def cohens_kappa(a, b, order=None, weights=None):
    """Pairwise Cohen's kappa; weights='quadratic' for ordinal scales."""
    cats = sorted(set(a) | set(b))
    if order:
        cats = [c for c in order if c in cats] + [c for c in cats if c not in order]
    idx = {c: i for i, c in enumerate(cats)}
    K = len(cats)
    if K < 2:
        return float("nan")
    O = np.zeros((K, K))
    for x, y in zip(a, b):
        O[idx[x], idx[y]] += 1
    O /= O.sum()
    E = np.outer(O.sum(axis=1), O.sum(axis=0))
    if weights == "quadratic":
        W = np.array([[((i - j) / (K - 1)) ** 2 for j in range(K)] for i in range(K)])
    else:
        W = 1.0 - np.eye(K)
    d_o, d_e = (O * W).sum(), (E * W).sum()
    return 1 - d_o / d_e if d_e else float("nan")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=MODEL_ORDER)
    ap.add_argument("--out", type=Path, default=None)
    add_common_args(ap)
    args = ap.parse_args()

    exp = Path(args.experiment)
    data = {m: load_rows(exp, m) for m in args.models}
    names = {m: detect_model_name(exp, m) for m in args.models}
    models = args.models
    common = common_ids(*data.values())
    n = len(common)
    if not n:
        raise SystemExit("No clips common to the selected models.")
    out = args.out or (HERE / "reports" /
                   f"CSafe_v5_Reliability_Statistics_{exp.name}.docx")
    out.parent.mkdir(parents=True, exist_ok=True)

    def single(m, v, dim):
        return (data[m][v].get(dim) or "").strip() or "<blank>"

    def multi(m, v, dim):
        return sp(data[m][v].get(dim, ""))

    # ---------------- nominal single-value dimensions ----------------
    NOMINAL = SINGLE_DIMS + ["safety_outcome"]
    rows_dim = []
    for dim in NOMINAL:
        units = [[single(m, v, dim) for m in models] for v in common]
        prev = Counter(x for u in units for x in u)
        top, topn = prev.most_common(1)[0]
        p_o = observed_agreement(units)
        rows_dim.append(dict(
            dimension=dim, kind="nominal", k=len(prev),
            p_o=p_o, kappa=fleiss_kappa(units),
            alpha=krippendorff_alpha(units, "nominal"),
            ac1=gwet_ac1(units), pabak=pabak(p_o, len(prev)),
            top_label=top, top_share=topn / (n * len(models))))

    # ---------------- ordinal dimensions ----------------
    ordinals = [("risk_severity", RISK_ORDER, lambda m, v: single(m, v, "risk_severity")),
                ("your_confidence", ["1", "2", "3", "4", "5"],
                 lambda m, v: str(conf_level(data[m][v].get("your_confidence")) or "<blank>"))]
    rows_ord = []
    for dim, order, get in ordinals:
        units = [[get(m, v) for m in models] for v in common]
        prev = Counter(x for u in units for x in u)
        p_o = observed_agreement(units)
        wk = [cohens_kappa([get(a, v) for v in common], [get(b, v) for v in common],
                           order=order, weights="quadratic")
              for a, b in itertools.combinations(models, 2)]
        rows_ord.append(dict(
            dimension=dim, kind="ordinal", k=len(prev), p_o=p_o,
            kappa=fleiss_kappa(units),
            alpha_nom=krippendorff_alpha(units, "nominal", order),
            alpha_ord=krippendorff_alpha(units, "ordinal", order),
            wkappa=statistics.mean(x for x in wk if x == x),
            ac1=gwet_ac1(units),
            top_label=prev.most_common(1)[0][0],
            top_share=prev.most_common(1)[0][1] / (n * len(models))))

    # ---------------- multi-label: per-label binary decomposition ----------------
    rows_multi = []
    for dim in MULTI_DIMS:
        labels = Counter(x for v in common for m in models for x in multi(m, v, dim))
        keep = [l for l, c in labels.items() if c >= MIN_LABEL_N]
        ks, a1s = [], []
        for lab in keep:
            units = [["y" if lab in multi(m, v, dim) else "n" for m in models]
                     for v in common]
            kv, av = fleiss_kappa(units), gwet_ac1(units)
            if kv == kv:
                ks.append(kv)
            if av == av:
                a1s.append(av)
        jac = statistics.mean(
            (len(multi(a, v, dim) & multi(b, v, dim)) /
             len(multi(a, v, dim) | multi(b, v, dim))
             if (multi(a, v, dim) | multi(b, v, dim)) else 1.0)
            for a, b in itertools.combinations(models, 2) for v in common)
        rows_multi.append(dict(
            dimension=dim, kind="multi", n_labels=len(labels), n_scored=len(keep),
            macro_kappa=statistics.mean(ks) if ks else float("nan"),
            macro_ac1=statistics.mean(a1s) if a1s else float("nan"),
            jaccard=jac))

    # ---------------- pairwise Cohen kappa ----------------
    pair_rows = []
    for dim in NOMINAL:
        for a, b in itertools.combinations(models, 2):
            pair_rows.append(dict(
                dimension=dim, model_a=a, model_b=b,
                kappa=cohens_kappa([single(a, v, dim) for v in common],
                                   [single(b, v, dim) for v in common])))
    # mean kappa per pair, across nominal dimensions
    pair_mean = {}
    for a, b in itertools.combinations(models, 2):
        ks = [r["kappa"] for r in pair_rows
              if r["model_a"] == a and r["model_b"] == b and r["kappa"] == r["kappa"]]
        pair_mean[(a, b)] = statistics.mean(ks) if ks else float("nan")

    # ---------------- agreement with majority consensus ----------------
    cons_rows = []
    for dim in NOMINAL:
        maj = {}
        for v in common:
            c = Counter(single(m, v, dim) for m in models)
            best, cnt = c.most_common(1)[0]
            maj[v] = best if cnt > 1 else None      # no majority -> excluded
        ids = [v for v in common if maj[v]]
        for m in models:
            cons_rows.append(dict(
                dimension=dim, model=m, n=len(ids),
                kappa=cohens_kappa([single(m, v, dim) for v in ids],
                                   [maj[v] for v in ids])))

    # ---------------- co-occurrence (lift) ----------------
    PAIRS = [("hazard", "controls"), ("hazard", "ppe_missing"),
             ("trade", "equip"), ("phase", "hazard"),
             ("hazard_energy", "proximity_to_source")]

    def vals(dim, m, v):
        return multi(m, v, dim) if dim in MULTI_DIMS else {single(m, v, dim)}

    co_rows = []
    for d1, d2 in PAIRS:
        obs = [(vals(d1, m, v), vals(d2, m, v)) for v in common for m in models]
        N = len(obs)
        p1 = Counter(x for a, _ in obs for x in a)
        p2 = Counter(y for _, b in obs for y in b)
        joint = Counter((x, y) for a, b in obs for x in a for y in b)
        for (x, y), c in joint.items():
            if c < MIN_LABEL_N:
                continue
            # "none"/"unclear" pairs dominate lift trivially (a model reporting
            # no hazard also reports no controls, lift ~17, P(B|A)=1.0) and say
            # nothing about which real labels travel together. Excluded so the
            # table surfaces substantive associations.
            if x in ABSENT or y in ABSENT:
                continue
            lift = (c / N) / ((p1[x] / N) * (p2[y] / N))
            co_rows.append(dict(dim_a=d1, label_a=x, dim_b=d2, label_b=y,
                                joint_n=c, p_joint=c / N,
                                p_a=p1[x] / N, p_b=p2[y] / N, lift=lift,
                                p_b_given_a=c / p1[x] if p1[x] else 0.0))
    co_rows.sort(key=lambda r: -r["lift"])

    # ---------------- CSV appendices ----------------
    def dump(path, rows):
        """Union the keys: nominal/ordinal/multi rows carry different columns."""
        if not rows:
            return
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, restval="")
            w.writeheader()
            w.writerows(rows)

    dump(exp / "reliability_by_dimension.csv", rows_dim + rows_ord + rows_multi)
    dump(exp / "reliability_pairwise_kappa.csv", pair_rows)
    dump(exp / "cooccurrence_lift.csv", co_rows)

    # ---------------- document ----------------
    doc = Document()
    for s in doc.sections:
        s.left_margin = s.right_margin = Pt(54)

    def H(t, size=15, space=10):
        p = doc.add_paragraph()
        r = p.add_run(t)
        r.bold = True
        r.font.size = Pt(size)
        r.font.color.rgb = ACCENT
        p.paragraph_format.space_before = Pt(space)
        p.paragraph_format.space_after = Pt(3)
        return p

    def body(t, size=9.5, italic=False):
        p = doc.add_paragraph()
        r = p.add_run(t)
        r.font.size = Pt(size)
        r.italic = italic
        if italic:
            r.font.color.rgb = GREY
        p.paragraph_format.space_after = Pt(5)
        return p

    def table(headers, rows, widths=None):
        t = doc.add_table(rows=1, cols=len(headers))
        t.style = "Light Grid Accent 1"
        for i, h in enumerate(headers):
            c = t.rows[0].cells[i]
            c.text = ""
            r = c.paragraphs[0].add_run(str(h))
            r.bold = True
            r.font.size = Pt(8.5)
        for row in rows:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""
                r = cells[i].paragraphs[0].add_run(str(v))
                r.font.size = Pt(8.5)
                if i:
                    cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
        return t

    def f(x, nd=3):
        return "n/a" if x != x else f"{x:.{nd}f}"

    ttl = doc.add_paragraph()
    r = ttl.add_run("CSafe v5 — Inter-Rater Reliability Statistics")
    r.bold = True
    r.font.size = Pt(19)
    r.font.color.rgb = ACCENT
    body(f"{len(models)} vision-language models · {n} clips common to all · "
         f"content-only input (frames at 1 fps, cap 90). "
         f"Models: {', '.join(names[m] for m in models)}.", italic=True)

    H("1. Which coefficient to read, and why")
    body("Raw agreement (p_o) is chance-inflated. Cohen's and Fleiss' kappa "
         "correct for chance but are sensitive to skewed marginals: when one "
         "category dominates, kappa falls toward zero even under near-perfect "
         "agreement (the kappa paradox, Feinstein & Cicchetti 1990). Gwet's AC1 "
         "and PABAK are chance-corrected but prevalence-robust, and "
         "Krippendorff's alpha generalises to any number of raters and to "
         "ordinal scales. Where p_o is high, kappa is low, and AC1 is high, the "
         "correct reading is 'reliable but skewed', not 'unreliable'.")
    body("Benchmarks (Landis & Koch): <0.00 poor, 0.01-0.20 slight, 0.21-0.40 "
         "fair, 0.41-0.60 moderate, 0.61-0.80 substantial, 0.81-1.00 almost "
         "perfect.", italic=True)

    H("2. Nominal dimensions — all raters")
    table(["Dimension", "k", "p_o", "Fleiss κ", "Kripp. α", "Gwet AC1", "PABAK",
           "Modal label", "share"],
          [[DIM_LABELS.get(r["dimension"], r["dimension"]), r["k"], f(r["p_o"]),
            f(r["kappa"]), f(r["alpha"]), f(r["ac1"]), f(r["pabak"]),
            r["top_label"][:22], f(r["top_share"], 2)] for r in rows_dim])
    body("k = number of distinct categories used. 'share' is the modal label's "
         "proportion of all ratings — the prevalence driver behind any "
         "kappa/AC1 gap.", italic=True)

    H("3. Ordinal dimensions")
    table(["Dimension", "k", "p_o", "Fleiss κ", "α nominal", "α ordinal",
           "quad-weighted κ", "AC1"],
          [[DIM_LABELS.get(r["dimension"], r["dimension"]), r["k"], f(r["p_o"]),
            f(r["kappa"]), f(r["alpha_nom"]), f(r["alpha_ord"]),
            f(r["wkappa"]), f(r["ac1"])] for r in rows_ord])
    body("Ordinal alpha and quadratic-weighted kappa credit adjacent-category "
         "near-misses. The gap between the nominal and ordinal columns measures "
         "how much of the disagreement is one step versus a genuine reversal.",
         italic=True)

    H("4. Multi-label dimensions — per-label binary decomposition")
    table(["Dimension", "labels", "scored", "macro Fleiss κ", "macro AC1",
           "mean Jaccard"],
          [[DIM_LABELS.get(r["dimension"], r["dimension"]), r["n_labels"],
            r["n_scored"], f(r["macro_kappa"]), f(r["macro_ac1"]),
            f(r["jaccard"])] for r in rows_multi])
    body(f"Each label becomes one present/absent problem; figures are "
         f"macro-averaged over labels observed at least {MIN_LABEL_N} times. "
         f"'labels' is the vocabulary actually used, 'scored' the subset "
         f"frequent enough to support a stable coefficient. Mean Jaccard is "
         f"carried over for comparability with the main comparison report.",
         italic=True)

    H("5. Pairwise Cohen's κ — mean over nominal dimensions")
    hdr = ["Model"] + [names[m].split("/")[-1][:14] for m in models]
    grid = []
    for a in models:
        row = [names[a].split("/")[-1][:18]]
        for b in models:
            if a == b:
                row.append("—")
            else:
                k = pair_mean.get((a, b), pair_mean.get((b, a), float("nan")))
                row.append(f(k, 2))
        grid.append(row)
    table(hdr, grid)
    body("Per-dimension pairwise values are in reliability_pairwise_kappa.csv.",
         italic=True)

    H("6. Agreement with the majority consensus")
    cm = {}
    for r in cons_rows:
        cm.setdefault(r["model"], []).append(r["kappa"])
    table(["Model", "mean κ vs consensus"],
          sorted(([names[m], f(statistics.mean(x for x in v if x == x), 3)]
                  for m, v in cm.items()),
                 key=lambda r: -float(r[1]) if r[1] != "n/a" else 0))
    body("Consensus = per-clip majority label across the selected models; clips "
         "with no majority are excluded. This is a relative centrality measure, "
         "NOT accuracy — the consensus is not ground truth. Join to the human "
         "workbook with quadrant_analysis.py --source human for accuracy.",
         italic=True)

    H("7. Label co-occurrence — strongest associations by lift")
    body("Lift = P(A,B) / (P(A)·P(B)) pooled over all models and clips. "
         "Lift > 1 means the two labels co-occur more than independence "
         "predicts. P(B|A) gives the conditional direction.")
    table(["Dimension A", "Label A", "Dimension B", "Label B", "n", "lift",
           "P(B|A)"],
          [[r["dim_a"], r["label_a"][:26], r["dim_b"], r["label_b"][:26],
            r["joint_n"], f(r["lift"], 2), f(r["p_b_given_a"], 2)]
           for r in co_rows[:20]])
    body(f"Top 20 of {len(co_rows)} pairs with n >= {MIN_LABEL_N}; the full set "
         f"is in cooccurrence_lift.csv.", italic=True)

    H("8. How to report this")
    for t in ("Lead with Krippendorff's alpha as the headline coefficient: it "
              "handles seven raters and both scale types, so one statistic "
              "covers the whole taxonomy.",
              "Report p_o, kappa and AC1 together for any dimension whose modal "
              "label exceeds ~85% of ratings, and name the paradox explicitly. "
              "A reviewer who sees only a low kappa on safety_outcome will "
              "conclude the annotation scheme failed.",
              "For multi-label dimensions, state that kappa is computed per "
              "label and macro-averaged, and give the label count — a macro "
              "average over rare labels is unstable and invites challenge.",
              "Treat consensus agreement (§6) as centrality, never accuracy. "
              "Accuracy requires the human workbook."):
        p = doc.add_paragraph(style="List Bullet")
        r = p.add_run(t)
        r.font.size = Pt(9.5)

    cav = doc.add_paragraph()
    rc = cav.add_run(
        "Caveats: all label sets are model outputs, not verified ground truth, "
        "so these coefficients measure agreement among models rather than "
        "correctness. Fleiss' kappa requires a constant rater count and is "
        "reported as n/a where a dimension collapsed to one category. Blank "
        "cells are treated as an explicit '<blank>' category rather than "
        "dropped, so a model that skips a dimension is penalised rather than "
        "silently excused.")
    rc.italic = True
    rc.font.size = Pt(8.5)
    rc.font.color.rgb = GREY

    doc.save(out)
    print(f"Saved {out}")
    print(f"  {n} clips · {len(models)} models: {', '.join(names[m] for m in models)}")
    for p in ("reliability_by_dimension.csv", "reliability_pairwise_kappa.csv",
              "cooccurrence_lift.csv"):
        print(f"  Appendix: {exp / p}")


if __name__ == "__main__":
    main()
