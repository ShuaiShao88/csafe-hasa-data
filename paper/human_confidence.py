#!/usr/bin/env python3
"""
Does a model's stated confidence separate judgments that agree with an annotator
from judgments that do not? Run against Annotator A and Annotator B.

    python paper/human_confidence.py
    python paper/human_confidence.py --sync paper/report_sources/CSafe_Human_Comparison_AnnotatorA.md

Same rules as the Annotator A analysis in human_comparison.py:
  - one confidence rating per clip and model; 4 or 5 = high, 1 to 3 = low
  - each of the 15 coded dimensions is one judgment
  - a judgment agrees if it matches exactly (single-value) or has Jaccard >= 0.5 (multi-label)
  - error | high = disagreements among high-confidence judgments, likewise for low
  - discrimination = error | low minus error | high, in percentage points

Two judgment sets per annotator:
  all        every judgment
  definite   judgments where that annotator did not code 'unclear'

Writes results_4th/human_confidence_AB.csv
"""
import csv, statistics, sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "video_classification" / "src"))
sys.path.insert(0, str(REPO / "paper"))
from analysis_common import MODEL_ORDER, SINGLE_DIMS, MULTI_DIMS, load_rows, conf_level
from human_comparison import EXP, DISPLAY, hsplit, msplit, jac, load_human, md_table, sync
from human_irr import load_b, with_derived

CODED = SINGLE_DIMS + MULTI_DIMS


def unclear(x, d):
    return ("unclear" in x) if d in MULTI_DIMS else x == "unclear"


def run(H, M, ids, definite_only):
    out = {}
    for m in MODEL_ORDER:
        q = Counter()
        for v in ids:
            c = conf_level(M[m][v].get("your_confidence"))
            if c is None:
                continue
            high = c >= 4
            for d in CODED:
                h = hsplit(H[v], d)
                if definite_only and unclear(h, d):
                    continue
                a = msplit(M[m][v], d)
                ok = (jac(h, a) >= 0.5) if d in MULTI_DIMS else (h == a)
                q["Q1" if ok and high else "Q2" if high else "Q3" if ok else "Q4"] += 1
        n = sum(q.values())
        hi, lo = q["Q1"] + q["Q2"], q["Q3"] + q["Q4"]
        eh = q["Q2"] / hi if hi else float("nan")
        el = q["Q4"] / lo if lo else float("nan")
        out[m] = dict(n=n, share_high=hi / n if n else float("nan"), err_high=eh, err_low=el,
                      disc=(el - eh) * 100 if hi and lo else float("nan"), q2=q["Q2"] / n if n else float("nan"))
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sync", help="markdown report whose ASSET blocks to refresh")
    args = ap.parse_args()
    A = load_human()
    B = {v: with_derived(r) for v, r in load_b().items()}
    M = {m: load_rows(EXP, m) for m in MODEL_ORDER}
    ids = sorted(set(A) & set(B) & set.intersection(*[set(x) for x in M.values()]))
    R = {(ann, js): run(H, M, ids, js == "definite")
         for ann, H in (("A", A), ("B", B)) for js in ("all", "definite")}

    fmt = lambda x: "  n/a" if x != x else f"{x*100:5.1f}"
    for js in ("all", "definite"):
        print(f"\n=== {js} judgments: error | high confidence, error | low confidence, discrimination (points) ===")
        print(f"  {'model':18} {'share high':>10} | {'A: err|hi':>9} {'err|lo':>7} {'disc':>6} | "
              f"{'B: err|hi':>9} {'err|lo':>7} {'disc':>6}")
        for m in MODEL_ORDER:
            a, b = R[("A", js)][m], R[("B", js)][m]
            print(f"  {DISPLAY[m]:18} {fmt(a['share_high']):>10} | {fmt(a['err_high']):>9} {fmt(a['err_low']):>7} "
                  f"{a['disc']:+6.1f} | {fmt(b['err_high']):>9} {fmt(b['err_low']):>7} {b['disc']:+6.1f}"
                  .replace("+nan", " n/a"))
        for ann in ("A", "B"):
            r = R[(ann, js)]
            eh = [r[m]["err_high"] for m in MODEL_ORDER]
            ds = [r[m]["disc"] for m in MODEL_ORDER if r[m]["disc"] == r[m]["disc"]]
            print(f"  Annotator {ann}: error | high ranges {min(eh)*100:.1f}% to {max(eh)*100:.1f}% "
                  f"(median {statistics.median(eh)*100:.1f}%); discrimination mean {statistics.mean(ds):+.1f} "
                  f"over {len(ds)} models, range {min(ds):+.1f} to {max(ds):+.1f}")

    with open(EXP / "human_confidence_AB.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["annotator", "judgments", "model", "n", "share_high", "err_high", "err_low",
                    "discrimination_points", "q2_share"])
        for (ann, js), r in R.items():
            for m in MODEL_ORDER:
                x = r[m]
                w.writerow([ann, js, DISPLAY[m], x["n"], f"{x['share_high']:.4f}", f"{x['err_high']:.4f}",
                            f"{x['err_low']:.4f}", f"{x['disc']:.2f}", f"{x['q2']:.4f}"])
    print(f"\nWrote human_confidence_AB.csv to {EXP.name}/")

    if args.sync:
        pc = lambda x: "n/a" if x != x else f"{x*100:.1f}%"
        rb = R[("B", "all")]
        T = {"tab-h-confidence-b": md_table(
            ["Model", "Q2 (confidently wrong)", "Error \\| high confidence",
             "Error \\| low confidence", "Discrimination (pts)"],
            [[DISPLAY[m], pc(rb[m]["q2"]), pc(rb[m]["err_high"]),
              pc(rb[m]["err_low"]) if rb[m]["err_low"] == rb[m]["err_low"] else "n/a — never unsure",
              f"{rb[m]['disc']:+.1f}" if rb[m]["disc"] == rb[m]["disc"] else "not measurable"]
             for m in MODEL_ORDER])}
        rows = []
        for ann in ("A", "B"):
            for js, lab in (("all", "All judgments"), ("definite", "Without the annotator's \u201cunclear\u201d codes")):
                r = R[(ann, js)]
                eh = [r[m]["err_high"] for m in MODEL_ORDER]
                ds = [r[m]["disc"] for m in MODEL_ORDER if r[m]["disc"] == r[m]["disc"]]
                rows.append([f"Annotator {ann}", lab, pc(statistics.median(eh)),
                             f"{min(eh)*100:.1f}% to {max(eh)*100:.1f}%", f"{statistics.mean(ds):+.1f}",
                             f"{min(ds):+.1f} to {max(ds):+.1f}"])
        T["tab-h-confidence-summary"] = md_table(
            ["Annotator", "Judgments", "Error \\| high confidence, median", "Range over models",
             "Discrimination, mean (pts)", "Range over six models"], rows)
        found, missing, unplaced = sync(Path(args.sync), T)
        print(f"Synced {len(found)} asset block(s) into {Path(args.sync).name}")
        if unplaced:
            print("   generated but unplaced:", ", ".join(sorted(unplaced)))


if __name__ == "__main__":
    main()
