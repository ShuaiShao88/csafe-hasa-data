#!/usr/bin/env python3
"""
First comparison of the seven-model panel against Annotator A's human codes.

    python paper/human_comparison.py

This is the §5.7 analysis at its first milestone: one annotator, so there is no
inter-annotator reliability yet and therefore no measured human ceiling. Every
number below is "agreement with Annotator A", not "accuracy" in a settled sense.

Writes results_4th/human_{accuracy,gap,quadrants,asymmetric}.csv
"""
import argparse, csv, re, sys, statistics
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VC = REPO / "video_classification"
sys.path.insert(0, str(VC / "src"))
from taxonomy import DIMENSIONS, derive_fields
from analysis_common import (MODEL_ORDER, SINGLE_DIMS, MULTI_DIMS, load_rows,
                             conf_level, sp)

EXP = VC / "results_4th"
HUMAN = VC / "annotation" / "annotator_A.csv"
DERIVED = ["risk_severity", "safety_outcome"]
# The annotation sheet carries one label the controlled vocabulary does not:
# 'real_world_footage' for 'real_work_footage'. Same concept, one word typed
# wrong; mapped rather than scored as 121 errors.
FIXUP = {"video_authenticity": {"real_world_footage": "real_work_footage"}}
DISPLAY = {"openai": "ChatGPT-5.5", "claude": "Claude-4.8", "gemini": "Gemini-3.5 Flash",
           "qwen3vl": "Qwen3-VL", "internvl3": "InternVL3",
           "llama4v": "Llama-4 Scout", "glm45v": "GLM-4.5V"}
THRESHOLDS = [0.25, 0.50, 0.75, 1.00]


def hsplit(row, dim):
    """Human cell -> comparable value. The sheet is comma-separated, not '; '."""
    fix = FIXUP.get(dim, {})
    if dim in MULTI_DIMS:
        return {fix.get(x.strip(), x.strip()) for x in (row.get(dim) or "").split(",") if x.strip()}
    v = (row.get(dim) or "").strip()
    return fix.get(v, v)


def load_human(path=None):
    """Annotator rows keyed by video_id, with risk_severity and safety_outcome
    recomputed by taxonomy.derive_fields, the rule the models use, so the
    derived columns can never drift from the coded dimensions."""
    rows = {}
    for r in csv.DictReader(open(path or HUMAN)):
        ann = {d: ({"labels": sorted(hsplit(r, d))} if s["card"] == "multi"
                   else {"label": hsplit(r, d)}) for d, s in DIMENSIONS.items()}
        out = derive_fields(ann)
        rows[r["video_id"]] = dict(r, risk_severity=out["risk_severity"],
                                   safety_outcome=out["safety_outcome"])
    return rows


def msplit(row, dim):
    return sp(row.get(dim, "")) if dim in MULTI_DIMS else (row.get(dim) or "").strip()


def jac(a, b):
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b) if (a | b) else 1.0


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


SENTINEL = re.compile(
    r"(<!-- ASSET:(?P<name>[\w-]+) START -->)(?P<body>.*?)(<!-- ASSET:(?P=name) END -->)",
    re.S)


def sync(md_path, assets):
    text = md_path.read_text()
    found, missing = [], []

    def repl(m):
        name = m.group("name")
        if name not in assets:
            missing.append(name); return m.group(0)
        found.append(name)
        return f"{m.group(1)}\n{assets[name]}\n{m.group(4)}"

    new = SENTINEL.sub(repl, text)
    if new != text:
        md_path.write_text(new)
    return found, missing, [a for a in assets if a not in found]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sync", help="markdown report whose ASSET blocks to refresh")
    args = ap.parse_args()

    H = load_human()
    M = {m: load_rows(EXP, m) for m in MODEL_ORDER}
    ids = sorted(set(H) & set.intersection(*[set(v) for v in M.values()]))
    dims = SINGLE_DIMS + MULTI_DIMS + DERIVED
    print(f"{len(ids)} clips · {len(MODEL_ORDER)} models · {len(dims)} dimensions\n")

    # ---------------------------------------------------- per-dimension agreement
    acc, rows = {}, []
    for m in MODEL_ORDER:
        for d in dims:
            vals = []
            for v in ids:
                h, a = hsplit(H[v], d), msplit(M[m][v], d)
                vals.append(jac(h, a) if d in MULTI_DIMS else float(h == a))
            acc[(m, d)] = statistics.mean(vals)
            rows.append([DISPLAY[m], d, "multi" if d in MULTI_DIMS else "single",
                         f"{acc[(m,d)]:.3f}"])
    with open(EXP / "human_accuracy.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "dimension", "kind", "agreement_with_human"])
        w.writerows(rows)

    print("=== Agreement with Annotator A, by model (mean over 15 coded dimensions) ===")
    overall = {m: statistics.mean(acc[(m, d)] for d in SINGLE_DIMS + MULTI_DIMS)
               for m in MODEL_ORDER}
    A = {}
    for m, v in sorted(overall.items(), key=lambda kv: -kv[1]):
        print(f"  {DISPLAY[m]:18} {v*100:5.1f}%")
    A["tab-h-overall"] = md_table(
        ["Model", "Type", "Agreement with Annotator A"],
        [[DISPLAY[m], "commercial" if m in ("openai", "claude", "gemini") else "open weight",
          f"{v*100:.1f}%"] for m, v in sorted(overall.items(), key=lambda kv: -kv[1])])

    print("\n=== Hardest and easiest dimensions (mean across the seven models) ===")
    per_dim = {d: statistics.mean(acc[(m, d)] for m in MODEL_ORDER) for d in dims}
    pd_rows = []
    for d, v in sorted(per_dim.items(), key=lambda kv: kv[1]):
        kind = "multi" if d in MULTI_DIMS else ("derived" if d in DERIVED else "single")
        print(f"  {d:22} {kind:8} {v*100:5.1f}%")
        pd_rows.append([f"`{d}`", kind, f"{v*100:.1f}%"])
    A["tab-h-perdim"] = md_table(["Dimension", "Kind", "Mean agreement across the seven models"],
                                 pd_rows)

    # --------------------------------------------- AI-human gap vs AI-AI agreement
    print("\n=== AI–AI agreement minus AI–human agreement (positive = shared bias) ===")
    gap_rows = []
    for d in dims:
        aa = []
        for i, a in enumerate(MODEL_ORDER):
            for b in MODEL_ORDER[i + 1:]:
                vals = [jac(msplit(M[a][v], d), msplit(M[b][v], d)) if d in MULTI_DIMS
                        else float(msplit(M[a][v], d) == msplit(M[b][v], d)) for v in ids]
                aa.append(statistics.mean(vals))
        ai_ai, ai_h = statistics.mean(aa), per_dim[d]
        gap_rows.append([d, f"{ai_ai:.3f}", f"{ai_h:.3f}", f"{ai_ai-ai_h:.3f}"])
    gap_rows.sort(key=lambda r: -float(r[3]))
    for d, aa, ah, g in gap_rows:
        print(f"  {d:22} AI–AI {float(aa)*100:5.1f}%   AI–human {float(ah)*100:5.1f}%   gap {float(g)*100:+5.1f}")
    with open(EXP / "human_gap.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["dimension", "ai_ai", "ai_human", "gap"]); w.writerows(gap_rows)
    A["tab-h-gap"] = md_table(
        ["Dimension", "AI–AI agreement", "AI–human agreement", "Gap"],
        [[f"`{d}`", f"{float(aa)*100:.1f}%", f"{float(ah)*100:.1f}%",
          f"**{float(g)*100:+.1f}**" if float(g) > 0.10 else f"{float(g)*100:+.1f}"]
         for d, aa, ah, g in gap_rows])

    # ------------------------------------------- multi-label threshold sensitivity
    print("\n=== Multi-label: does the conclusion survive the Jaccard cutoff? ===")
    print(f"  {'dimension':22} " + "  ".join(f"≥{t:.2f}" for t in THRESHOLDS) + "   mean J")
    jac_rows = []
    for d in MULTI_DIMS:
        line = []
        for th in THRESHOLDS:
            hits = [1.0 if jac(hsplit(H[v], d), msplit(M[m][v], d)) >= th else 0.0
                    for m in MODEL_ORDER for v in ids]
            line.append(statistics.mean(hits))
        print(f"  {d:22} " + "  ".join(f"{x*100:4.0f}%" for x in line) + f"   {per_dim[d]*100:5.1f}%")
        jac_rows.append([f"`{d}`"] + [f"{x*100:.0f}%" for x in line] + [f"{per_dim[d]*100:.1f}%"])
    A["tab-h-jaccard"] = md_table(
        ["Dimension"] + [f"Jaccard ≥ {th:.2f}" for th in THRESHOLDS] + ["Mean Jaccard"], jac_rows)

    # ------------------------------------------------- confidence x correctness
    print("\n=== Confidence × correctness (Q2 = confidently wrong) ===")
    print(f"  {'model':18} {'Q1 ok/conf':>10} {'Q2 WRONG/conf':>14} {'Q3 ok/unsure':>13} {'Q4 wrong/unsure':>16}")
    q_rows, conf_stats = [], []
    for m in MODEL_ORDER:
        q = Counter()
        for v in ids:
            c = conf_level(M[m][v].get("your_confidence"))
            if c is None:
                continue
            high = c >= 4
            for d in SINGLE_DIMS + MULTI_DIMS:
                h, a = hsplit(H[v], d), msplit(M[m][v], d)
                ok = (jac(h, a) >= 0.5) if d in MULTI_DIMS else (h == a)
                q["Q1" if (ok and high) else "Q2" if (not ok and high)
                  else "Q3" if ok else "Q4"] += 1
        n = sum(q.values()) or 1
        print(f"  {DISPLAY[m]:18} {q['Q1']/n*100:9.1f}% {q['Q2']/n*100:13.1f}% "
              f"{q['Q3']/n*100:12.1f}% {q['Q4']/n*100:15.1f}%")
        q_rows.append([DISPLAY[m]] + [f"{q[k]/n:.4f}" for k in ("Q1", "Q2", "Q3", "Q4")])
        hi_n, lo_n = q["Q1"] + q["Q2"], q["Q3"] + q["Q4"]
        conf_stats.append((m, q["Q2"] / hi_n if hi_n else None,
                           q["Q4"] / lo_n if lo_n else None,
                           q["Q2"] / n, lo_n))
    print("\n=== Does confidence separate right from wrong? ===")
    disc_rows, discs = [], []
    for m, eh, el, q2, lo_n in conf_stats:
        d_ = None if (eh is None or el is None) else (el - eh) * 100
        if d_ is not None:
            discs.append(d_)
        print(f"  {DISPLAY[m]:18} err|high {eh*100:5.1f}%   "
              f"err|low {('%5.1f%%' % (el*100)) if el is not None else '  n/a'}   "
              f"discrimination {('%+5.1f' % d_) if d_ is not None else ' n/a'}")
        disc_rows.append([DISPLAY[m], f"{q2*100:.1f}%", f"{eh*100:.1f}%",
                          f"{el*100:.1f}%" if el is not None else "n/a — never unsure",
                          f"{d_:+.1f}" if d_ is not None else "not measurable"])
    A["tab-h-confidence"] = md_table(
        ["Model", "Q2 (confidently wrong)", "Error \\| high confidence",
         "Error \\| low confidence", "Discrimination (pts)"], disc_rows)
    mean_disc = statistics.mean(discs)
    print(f"  mean discrimination where measurable: {mean_disc:+.1f} points")

    with open(EXP / "human_quadrants.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model", "Q1", "Q2", "Q3", "Q4"]); w.writerows(q_rows)

    # --------------------------------- asymmetric metrics on the critical dimensions
    print("\n=== Safety-critical dimensions: recall matters more than precision ===")
    asym = []
    for d in ("ppe_missing", "controls", "hazard"):
        print(f"  {d}")
        for m in MODEL_ORDER:
            tp = fp = fn = 0
            for v in ids:
                h, a = hsplit(H[v], d), msplit(M[m][v], d)
                tp += len(h & a); fp += len(a - h); fn += len(h - a)
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            print(f"    {DISPLAY[m]:18} precision {prec*100:5.1f}%   recall {rec*100:5.1f}%   "
                  f"missed {fn:4d}   spurious {fp:4d}")
            asym.append([d, DISPLAY[m], f"{prec:.3f}", f"{rec:.3f}", fn, fp])
    A["tab-h-asymmetric"] = md_table(
        ["Dimension", "Model", "Precision", "Recall", "Missed (FN)", "Spurious (FP)"],
        [[f"`{d}`", m, f"{float(pr)*100:.1f}%", f"{float(rc)*100:.1f}%", fn, fp]
         for d, m, pr, rc, fn, fp in asym])
    with open(EXP / "human_asymmetric.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["dimension", "model", "precision", "recall",
                                       "false_negatives", "false_positives"]); w.writerows(asym)
    print("\n=== Panel agreement split by the ANNOTATOR's own confidence ===")
    by = {}
    for v in ids:
        hc = conf_level(H[v].get("your_confidence"))
        vals = [jac(hsplit(H[v], d), msplit(M[m][v], d)) if d in MULTI_DIMS
                else float(hsplit(H[v], d) == msplit(M[m][v], d))
                for m in MODEL_ORDER for d in SINGLE_DIMS + MULTI_DIMS]
        by.setdefault(hc, []).append(statistics.mean(vals))
    diff_rows = []
    for c in sorted(k for k in by if k is not None):
        print(f"  human confidence {c}: n={len(by[c]):3d}  panel agreement {statistics.mean(by[c])*100:5.1f}%")
        diff_rows.append([f"{c} — {'guessing/unsure' if c<=3 else 'confident/certain'}",
                          len(by[c]), f"{statistics.mean(by[c])*100:.1f}%"])
    A["tab-h-difficulty"] = md_table(
        ["Annotator's self-rated confidence", "Clips", "Panel agreement"], diff_rows)
    lo = [x for c in (1, 2, 3) for x in by.get(c, [])]
    hi = [x for c in (4, 5) for x in by.get(c, [])]
    delta = (statistics.mean(hi) - statistics.mean(lo)) * 100
    print(f"  unsure {statistics.mean(lo)*100:.1f}% vs sure {statistics.mean(hi)*100:.1f}%  ({delta:+.1f})")

    print(f"\nWrote human_accuracy.csv, human_gap.csv, human_quadrants.csv, "
          f"human_asymmetric.csv to {EXP.name}/")

    if args.sync:
        found, missing, unplaced = sync(Path(args.sync), A)
        print(f"Synced {len(found)} asset block(s) into {Path(args.sync).name}")
        if missing:
            print("   sentinels with no generator:", ", ".join(sorted(set(missing))))
        if unplaced:
            print("   generated but unplaced:", ", ".join(sorted(unplaced)))


if __name__ == "__main__":
    main()
