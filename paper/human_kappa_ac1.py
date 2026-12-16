#!/usr/bin/env python3
"""
Chance-corrected agreement between each model and Annotator A, by dimension.

    python paper/human_kappa_ac1.py
    python paper/human_kappa_ac1.py --sync paper/report_sources/CSafe_Human_Comparison_AnnotatorA.md

1. Cohen's kappa per dimension (rows) and model (columns).
2. Gwet's AC1 per dimension and model, with observed agreement for reference.
3. ppe_missing re-scored after excluding the clips the annotator coded 'unclear'.

Each model is compared with the annotator as a pair of two raters. The kappa and
AC1 functions are imported from reliability_stats.py, so the figures use exactly
the same formulas as the model-to-model reliability analysis.

Multi-label dimensions are decomposed into one binary present/absent problem
per label. The reported figure is the macro-average over labels that the
annotator used on at least MIN_LABEL_N clips. The label set is fixed per
dimension from the annotator's codes, so every model is scored on the same labels.

Writes results_4th/human_kappa_ac1.csv and results_4th/human_ppe_missing_no_unclear.csv
"""
import csv, statistics, sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VC = REPO / "video_classification"
sys.path.insert(0, str(VC / "src"))
sys.path.insert(0, str(REPO / "paper"))
from analysis_common import MODEL_ORDER, SINGLE_DIMS, MULTI_DIMS, load_rows
from reliability_stats import cohens_kappa, gwet_ac1, MIN_LABEL_N
from human_comparison import (HUMAN, EXP, DISPLAY, DERIVED, hsplit, msplit, jac, md_table,
                              sync, load_human)

DIMS = SINGLE_DIMS + MULTI_DIMS + DERIVED
NAN = float("nan")


def nanmean(xs):
    xs = [x for x in xs if x == x]
    return statistics.mean(xs) if xs else NAN


def pair_stats(h_vals, m_vals):
    """Two-rater kappa, AC1 and observed agreement for nominal values."""
    h_vals = [x or "<blank>" for x in h_vals]
    m_vals = [x or "<blank>" for x in m_vals]
    po = statistics.mean(float(a == b) for a, b in zip(h_vals, m_vals))
    k = cohens_kappa(h_vals, m_vals)
    a1 = gwet_ac1([[a, b] for a, b in zip(h_vals, m_vals)])
    return k, a1, po


def multi_stats(H, Mm, ids, dim, labels):
    """Macro kappa and AC1 over the fixed label set, plus mean Jaccard."""
    ks, a1s = [], []
    for lab in labels:
        h = ["y" if lab in hsplit(H[v], dim) else "n" for v in ids]
        m = ["y" if lab in msplit(Mm[v], dim) else "n" for v in ids]
        k, a1, _ = pair_stats(h, m)
        ks.append(k); a1s.append(a1)
    po = statistics.mean(jac(hsplit(H[v], dim), msplit(Mm[v], dim)) for v in ids)
    return nanmean(ks), nanmean(a1s), po


def label_set(H, ids, dim):
    from collections import Counter
    c = Counter(x for v in ids for x in hsplit(H[v], dim))
    return sorted(l for l, n in c.items() if n >= MIN_LABEL_N)


def score_all(H, M, ids, dims):
    """{(model, dim): (kappa, ac1, agreement)}"""
    out = {}
    for d in dims:
        labels = label_set(H, ids, d) if d in MULTI_DIMS else None
        for m in MODEL_ORDER:
            if d in MULTI_DIMS:
                out[(m, d)] = multi_stats(H, M[m], ids, d, labels)
            else:
                out[(m, d)] = pair_stats([hsplit(H[v], d) for v in ids],
                                         [msplit(M[m][v], d) for v in ids])
    return out


def prf(H, Mm, ids, dim):
    tp = fp = fn = 0
    for v in ids:
        h, a = hsplit(H[v], dim), msplit(Mm[v], dim)
        tp += len(h & a); fp += len(a - h); fn += len(h - a)
    p = tp / (tp + fp) if tp + fp else NAN
    r = tp / (tp + fn) if tp + fn else NAN
    return p, r, fn, fp


def fmt(x, nd=2):
    return "n/a" if x != x else f"{x:.{nd}f}"


def wide(title, S, idx, dims, nd=2, pct=False):
    print(f"\n=== {title} ===")
    short = {m: DISPLAY[m].split()[0].replace("-", "")[:9] for m in MODEL_ORDER}
    print(f"  {'dimension':22}" + "".join(f"{short[m]:>10}" for m in MODEL_ORDER) + f"{'mean':>8}")
    for d in dims:
        vals = [S[(m, d)][idx] for m in MODEL_ORDER]
        f = (lambda x: "n/a" if x != x else f"{x*100:.1f}") if pct else (lambda x: fmt(x, nd))
        print(f"  {d:22}" + "".join(f"{f(x):>10}" for x in vals) + f"{f(nanmean(vals)):>8}")


def kind_of(d):
    return "multi" if d in MULTI_DIMS else ("derived" if d in DERIVED else "single")


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sync", help="markdown report whose ASSET blocks to refresh")
    args = ap.parse_args()
    A_md = {}
    hdr = ["Dimension", "Kind"] + [DISPLAY[m] for m in MODEL_ORDER] + ["Mean"]
    H = load_human()
    M = {m: load_rows(EXP, m) for m in MODEL_ORDER}
    ids = sorted(set(H) & set.intersection(*[set(v) for v in M.values()]))
    print(f"{len(ids)} clips · {len(MODEL_ORDER)} models · {len(DIMS)} dimensions")

    # ------------------------------------------------ 1 and 2: all dimensions
    S = score_all(H, M, ids, DIMS)
    wide("1. Cohen's kappa, model vs Annotator A", S, 0, DIMS)
    wide("2. Gwet's AC1, model vs Annotator A", S, 1, DIMS)
    wide("   Observed agreement (%), for reference", S, 2, DIMS, pct=True)
    for name, i in (("tab-h-kappa", 0), ("tab-h-ac1", 1)):
        A_md[name] = md_table(hdr, [[f"`{d}`", kind_of(d)]
                                    + [fmt(S[(m, d)][i]) for m in MODEL_ORDER]
                                    + [fmt(nanmean([S[(m, d)][i] for m in MODEL_ORDER]))]
                                    for d in DIMS])

    with open(EXP / "human_kappa_ac1.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dimension", "kind", "model", "kappa", "ac1", "agreement", "labels_scored"])
        for d in DIMS:
            kind = "multi" if d in MULTI_DIMS else ("derived" if d in DERIVED else "single")
            labs = ";".join(label_set(H, ids, d)) if d in MULTI_DIMS else ""
            for m in MODEL_ORDER:
                k, a1, po = S[(m, d)]
                w.writerow([d, kind, DISPLAY[m], f"{k:.4f}", f"{a1:.4f}", f"{po:.4f}", labs])

    # ------------------------------------------------ 3: ppe_missing without 'unclear'
    d = "ppe_missing"
    keep = [v for v in ids if "unclear" not in hsplit(H[v], d)]
    print(f"\n=== 3. ppe_missing: all {len(ids)} clips vs {len(keep)} clips "
          f"(annotator 'unclear' excluded: {len(ids) - len(keep)}) ===")
    print("  labels scored, all clips:      ", ", ".join(label_set(H, ids, d)))
    print("  labels scored, unclear removed:", ", ".join(label_set(H, keep, d)))
    A = score_all(H, M, ids, [d])
    B = score_all(H, M, keep, [d])
    rows = []
    print(f"  {'model':18} {'kappa':>13} {'AC1':>13} {'mean Jaccard':>15} {'recall':>15} {'precision':>15}")
    for m in MODEL_ORDER:
        ka, a1a, poa = A[(m, d)]; kb, a1b, pob = B[(m, d)]
        pa, ra, _, _ = prf(H, M[m], ids, d); pb, rb, fnb, fpb = prf(H, M[m], keep, d)
        print(f"  {DISPLAY[m]:18} {ka:5.2f} → {kb:5.2f} {a1a:5.2f} → {a1b:5.2f} "
              f"{poa*100:5.1f} → {pob*100:5.1f}% {ra*100:5.1f} → {rb*100:5.1f}% {pa*100:5.1f} → {pb*100:5.1f}%")
        rows.append([DISPLAY[m], len(ids), len(keep)] +
                    [f"{x:.6f}" for x in (ka, kb, a1a, a1b, poa, pob, ra, rb, pa, pb)])
    mean = lambda i: statistics.mean(float(r[i]) for r in rows)
    print(f"  {'mean':18} {mean(3):5.2f} → {mean(4):5.2f} {mean(5):5.2f} → {mean(6):5.2f} "
          f"{mean(7)*100:5.1f} → {mean(8)*100:5.1f}% {mean(9)*100:5.1f} → {mean(10)*100:5.1f}% "
          f"{mean(11)*100:5.1f} → {mean(12)*100:5.1f}%")
    pc = lambda x: f"{float(x)*100:.1f}%"
    tab = [[r[0], fmt(float(r[3])), fmt(float(r[4])), fmt(float(r[5])), fmt(float(r[6])),
            pc(r[7]), pc(r[8]), pc(r[9]), pc(r[10]), pc(r[11]), pc(r[12])] for r in rows]
    tab.append(["**Mean**"] + [f"**{fmt(mean(i))}**" for i in (3, 4, 5, 6)]
               + [f"**{mean(i)*100:.1f}%**" for i in range(7, 13)])
    A_md["tab-h-ppe-unclear"] = md_table(
        ["Model", f"Kappa, all {len(ids)}", f"Kappa, {len(keep)}", f"AC1, all {len(ids)}",
         f"AC1, {len(keep)}", f"Mean Jaccard, all {len(ids)}", f"Mean Jaccard, {len(keep)}",
         f"Recall, all {len(ids)}", f"Recall, {len(keep)}", f"Precision, all {len(ids)}",
         f"Precision, {len(keep)}"], tab)
    with open(EXP / "human_ppe_missing_no_unclear.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "n_all", "n_no_unclear", "kappa_all", "kappa_no_unclear",
                    "ac1_all", "ac1_no_unclear", "jaccard_all", "jaccard_no_unclear",
                    "recall_all", "recall_no_unclear", "precision_all", "precision_no_unclear"])
        w.writerows(rows)

    # per-label view on the reduced set, so the macro figure can be unpacked
    print("\n  Per-label kappa / AC1 on the clips without 'unclear' (mean over models)")
    item_rows = []
    for lab in label_set(H, keep, d):
        ks, a1s = [], []
        for m in MODEL_ORDER:
            h = ["y" if lab in hsplit(H[v], d) else "n" for v in keep]
            a = ["y" if lab in msplit(M[m][v], d) else "n" for v in keep]
            k, a1, _ = pair_stats(h, a); ks.append(k); a1s.append(a1)
        n_h = sum(lab in hsplit(H[v], d) for v in keep)
        print(f"    {lab:24} annotator n={n_h:3d}   kappa {nanmean(ks):5.2f}   AC1 {nanmean(a1s):5.2f}")
        item_rows.append((nanmean(ks), [f"`{lab}`", n_h, fmt(nanmean(ks)), fmt(nanmean(a1s))]))
    item_rows.sort(key=lambda r: -r[0])
    A_md["tab-h-ppe-items"] = md_table(
        ["Item", f"Clips coded by annotator (of {len(keep)})", "Kappa", "AC1"],
        [r for _, r in item_rows])

    print(f"\nWrote human_kappa_ac1.csv and human_ppe_missing_no_unclear.csv to {EXP.name}/")
    if args.sync:
        found, missing, unplaced = sync(Path(args.sync), A_md)
        print(f"Synced {len(found)} asset block(s) into {Path(args.sync).name}")
        if unplaced:
            print("   generated but unplaced:", ", ".join(sorted(unplaced)))


if __name__ == "__main__":
    main()
