#!/usr/bin/env python3
"""
Inter-annotator reliability between the two human annotators, CSafe v5.

    python paper/human_irr.py
    python paper/human_irr.py --sync paper/report_sources/CSafe_Human_Reliability.md

Annotator A: annotation/annotator_A.csv
Annotator B: annotation/annotator_B.csv

1. Data checks: clip match, blanks, off-vocabulary labels.
2. Per-dimension reliability: observed agreement, Cohen's kappa, Gwet's AC1.
3. Use of 'unclear' by each annotator.
4. Human-human agreement compared with model-human agreement.
5. Disagreements: judgments and clips on which the annotators differ.
6. Agreement by the annotators' own confidence.

risk_severity and safety_outcome are recomputed for both annotators with
taxonomy.derive_fields, the rule the models use.

Multi-label dimensions: observed agreement is mean Jaccard; kappa and AC1 are
macro-averaged over per-label present/absent judgments, using labels that at
least one annotator coded on MIN_LABEL_N or more clips.

Writes results_4th/human_irr_by_dimension.csv and results_4th/human_irr_disagreements.csv
"""
import argparse, csv, statistics, sys
from collections import Counter
from pathlib import Path


REPO = Path(__file__).resolve().parent.parent
VC = REPO / "video_classification"
sys.path.insert(0, str(VC / "src"))
sys.path.insert(0, str(REPO / "paper"))
from taxonomy import DIMENSIONS, derive_fields
from analysis_common import MODEL_ORDER, SINGLE_DIMS, MULTI_DIMS, load_rows, conf_level
from reliability_stats import MIN_LABEL_N
from human_comparison import HUMAN, EXP, DISPLAY, DERIVED, hsplit, msplit, jac, md_table, sync
from human_kappa_ac1 import pair_stats, nanmean, fmt, kind_of, score_all

HUMAN_B = VC / "annotation" / "annotator_B.csv"
CODED = SINGLE_DIMS + MULTI_DIMS
DIMS = CODED + DERIVED


# ------------------------------------------------------------------ loading
def load_b():
    return {r["video_id"]: r for r in csv.DictReader(open(HUMAN_B))}


def with_derived(row):
    """Recompute risk_severity and safety_outcome from the coded dimensions."""
    ann = {d: ({"labels": sorted(hsplit(row, d))} if s["card"] == "multi"
               else {"label": hsplit(row, d)}) for d, s in DIMENSIONS.items()}
    out = derive_fields(ann)
    new = dict(row)
    new["risk_severity"], new["safety_outcome"] = out["risk_severity"], out["safety_outcome"]
    return new


# ------------------------------------------------------------------ statistics
def labels_either(A, B, ids, d):
    ca = Counter(x for v in ids for x in hsplit(A[v], d))
    cb = Counter(x for v in ids for x in hsplit(B[v], d))
    return sorted(l for l in set(ca) | set(cb) if max(ca[l], cb[l]) >= MIN_LABEL_N)


def irr(A, B, ids, d):
    """(kappa, AC1, observed agreement) between the two annotators."""
    if d not in MULTI_DIMS:
        return pair_stats([hsplit(A[v], d) for v in ids], [hsplit(B[v], d) for v in ids])
    ks, a1s = [], []
    for lab in labels_either(A, B, ids, d):
        k, a1, _ = pair_stats(["y" if lab in hsplit(A[v], d) else "n" for v in ids],
                              ["y" if lab in hsplit(B[v], d) else "n" for v in ids])
        ks.append(k); a1s.append(a1)
    po = statistics.mean(jac(hsplit(A[v], d), hsplit(B[v], d)) for v in ids)
    return nanmean(ks), nanmean(a1s), po


def differs(A, B, v, d):
    return hsplit(A[v], d) != hsplit(B[v], d)


def unclear_share(H, ids, d):
    hit = [("unclear" in hsplit(H[v], d)) if d in MULTI_DIMS else hsplit(H[v], d) == "unclear"
           for v in ids]
    return sum(hit) / len(ids)


def pct(x):
    return "n/a" if x != x else f"{x*100:.1f}%"


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sync", help="markdown report whose ASSET blocks to refresh")
    args = ap.parse_args()
    T = {}

    A_raw = {r["video_id"]: r for r in csv.DictReader(open(HUMAN))}
    B_raw = load_b()
    A = {v: with_derived(r) for v, r in A_raw.items()}
    B = {v: with_derived(r) for v, r in B_raw.items()}

    # ---------------------------------------------------------- 1. data checks
    print("=== 1. Data checks ===")
    print(f"  Annotator A clips {len(A)}, Annotator B clips {len(B)}, "
          f"identical clip lists: {set(A) == set(B)}")
    ids = sorted(set(A) & set(B))
    for name, H in (("A", A_raw), ("B", B_raw)):
        blanks = {d: sum(not (H[v].get(d) or "").strip() for v in ids) for d in CODED}
        off = Counter()
        for d in CODED:
            vocab = set(DIMENSIONS[d]["labels"])
            for v in ids:
                toks = ([x.strip() for x in (H[v].get(d) or "").split(",") if x.strip()]
                        if d in MULTI_DIMS else [(H[v].get(d) or "").strip()])
                off.update(f"{d}={t}" for t in toks if t and t not in vocab)
        noconf = sum(conf_level(H[v].get("your_confidence")) is None for v in ids)
        print(f"  Annotator {name}: blank coded cells {sum(blanks.values())}, "
              f"missing confidence {noconf}, off-vocabulary {dict(off)}")

    # ---------------------------------------------------------- 2. reliability
    S = {d: irr(A, B, ids, d) for d in DIMS}
    print("\n=== 2. Inter-annotator reliability, A vs B ===")
    print(f"  {'dimension':22} {'kind':8} {'agree':>7} {'kappa':>6} {'AC1':>6}")
    for d in DIMS:
        k, a1, po = S[d]
        print(f"  {d:22} {kind_of(d):8} {po*100:6.1f}% {fmt(k):>6} {fmt(a1):>6}")
    mk = nanmean([S[d][0] for d in CODED]); ma = nanmean([S[d][1] for d in CODED])
    mp = statistics.mean(S[d][2] for d in CODED)
    print(f"  mean of 15 coded       {'':8} {mp*100:6.1f}% {fmt(mk):>6} {fmt(ma):>6}")
    T["tab-irr-main"] = md_table(
        ["Dimension", "Kind", "Observed agreement", "Cohen's kappa", "Gwet's AC1"],
        [[f"`{d}`", kind_of(d), pct(S[d][2]), fmt(S[d][0]), fmt(S[d][1])] for d in DIMS]
        + [["**Mean of 15 coded dimensions**", "", f"**{pct(mp)}**", f"**{fmt(mk)}**",
            f"**{fmt(ma)}**"]])

    # ---------------------------------------------------------- 3. unclear use
    print("\n=== 3. Share of clips coded 'unclear' ===")
    un_rows = []
    for d in DIMS:
        ua, ub = unclear_share(A, ids, d), unclear_share(B, ids, d)
        if ua or ub:
            print(f"  {d:22} A {ua*100:5.1f}%   B {ub*100:5.1f}%")
            un_rows.append([f"`{d}`", pct(ua), pct(ub)])
    tot_a = sum(unclear_share(A, ids, d) for d in CODED) * len(ids)
    tot_b = sum(unclear_share(B, ids, d) for d in CODED) * len(ids)
    print(f"  total 'unclear' judgments over 15 coded dimensions: A {tot_a:.0f}, B {tot_b:.0f}")
    T["tab-irr-unclear"] = md_table(["Dimension", "Annotator A", "Annotator B"], un_rows)

    # ---------------------------------------------------------- 4. vs the models
    M = {m: load_rows(EXP, m) for m in MODEL_ORDER}
    SA = score_all(A, M, ids, DIMS)
    SB = score_all(B, M, ids, DIMS)
    print("\n=== 4. Human-human vs model-human (observed agreement / kappa) ===")
    print(f"  {'dimension':22} {'A-B':>14} {'models-A':>14} {'models-B':>14}  best model vs A")
    cmp_rows, below = [], 0
    for d in DIMS:
        ma_po = statistics.mean(SA[(m, d)][2] for m in MODEL_ORDER)
        mb_po = statistics.mean(SB[(m, d)][2] for m in MODEL_ORDER)
        ma_k = nanmean([SA[(m, d)][0] for m in MODEL_ORDER])
        mb_k = nanmean([SB[(m, d)][0] for m in MODEL_ORDER])
        best = max(MODEL_ORDER, key=lambda m: SA[(m, d)][2])
        print(f"  {d:22} {S[d][2]*100:5.1f}% / {fmt(S[d][0]):>5} "
              f"{ma_po*100:5.1f}% / {fmt(ma_k):>5} {mb_po*100:5.1f}% / {fmt(mb_k):>5}  "
              f"{DISPLAY[best]} {SA[(best, d)][2]*100:.1f}%")
        if d in CODED and S[d][2] > ma_po:
            below += 1
        cmp_rows.append([f"`{d}`", pct(S[d][2]), pct(ma_po), pct(mb_po),
                         fmt(S[d][0]), fmt(ma_k), fmt(mb_k)])
    print(f"  coded dimensions where A-B agreement exceeds mean models-A agreement: {below} of 15")
    T["tab-irr-models"] = md_table(
        ["Dimension", "Agreement A–B", "Agreement models–A", "Agreement models–B",
         "Kappa A–B", "Kappa models–A", "Kappa models–B"], cmp_rows)
    ov = {m: (statistics.mean(SA[(m, d)][2] for d in CODED),
              statistics.mean(SB[(m, d)][2] for d in CODED)) for m in MODEL_ORDER}
    print("  mean over 15 coded dimensions:")
    print(f"    A-B {mp*100:.1f}%")
    for m in sorted(MODEL_ORDER, key=lambda m: -ov[m][0]):
        print(f"    {DISPLAY[m]:18} vs A {ov[m][0]*100:5.1f}%   vs B {ov[m][1]*100:5.1f}%")
    T["tab-irr-overall"] = md_table(
        ["Rater pair", "Agreement with Annotator A", "Agreement with Annotator B"],
        [["Annotator A – Annotator B", pct(mp), pct(mp)]]
        + [[DISPLAY[m], pct(ov[m][0]), pct(ov[m][1])]
           for m in sorted(MODEL_ORDER, key=lambda m: -ov[m][0])])

    # ---------------------------------------------------------- 5. adjudication load
    print("\n=== 5. Adjudication workload (any difference in the coded value or label set) ===")
    dis_rows, per_clip = [], Counter()
    for d in CODED:
        n = sum(differs(A, B, v, d) for v in ids)
        dis_rows.append([f"`{d}`", n, pct(n / len(ids))])
        print(f"  {d:22} {n:4d} clips  ({n/len(ids)*100:5.1f}%)")
    for v in ids:
        per_clip[v] = sum(differs(A, B, v, d) for d in CODED)
    total = sum(per_clip.values())
    any_ = sum(1 for v in ids if per_clip[v])
    print(f"  total differing judgments {total} of {len(ids)*len(CODED)} "
          f"({total/(len(ids)*len(CODED))*100:.1f}%); clips with at least one: {any_}; "
          f"median per clip {statistics.median(per_clip.values())}")
    hist = Counter(per_clip.values())
    print("  differing dimensions per clip:", dict(sorted(hist.items())))
    T["tab-irr-workload"] = md_table(["Dimension", "Clips on which A and B differ", "Share"],
                                     sorted(dis_rows, key=lambda r: -r[1]))
    with open(EXP / "human_irr_disagreements.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "dimension", "annotator_a", "annotator_b"])
        for v in ids:
            for d in CODED:
                if differs(A, B, v, d):
                    w.writerow([v, d, A_raw[v].get(d, ""), B_raw[v].get(d, "")])

    # ------------------------------------- 5b. what kind of disagreement is it?
    def has_unc(H, v, d):
        x = hsplit(H[v], d)
        return ("unclear" in x) if d in MULTI_DIMS else x == "unclear"
    print("\n=== 5b. Disagreements split by the use of 'unclear' ===")
    split_rows, tot = [], Counter()
    for d in CODED:
        dif = [v for v in ids if differs(A, B, v, d)]
        one = sum(has_unc(A, v, d) != has_unc(B, v, d) for v in dif)
        both_def = sum(not has_unc(A, v, d) and not has_unc(B, v, d) for v in dif)
        clean = [v for v in ids if not has_unc(A, v, d) and not has_unc(B, v, d)]
        ag = statistics.mean(jac(hsplit(A[v], d), hsplit(B[v], d)) if d in MULTI_DIMS
                             else float(hsplit(A[v], d) == hsplit(B[v], d)) for v in clean)
        tot.update(dif=len(dif), one=one, both_def=both_def)
        print(f"  {d:22} differ {len(dif):3d}  one unclear {one:3d}  both definite {both_def:3d}  "
              f"agreement when neither unclear {ag*100:5.1f}% ({len(clean)} clips)")
        split_rows.append([f"`{d}`", len(dif), one, both_def, pct(ag), len(clean)])
    print(f"  total: {tot['dif']} differing, {tot['one']} with one 'unclear' "
          f"({tot['one']/tot['dif']*100:.1f}%), {tot['both_def']} both definite "
          f"({tot['both_def']/tot['dif']*100:.1f}%)")
    split_rows.append(["**Total**", f"**{tot['dif']}**", f"**{tot['one']}**",
                       f"**{tot['both_def']}**", "", ""])
    T["tab-irr-split"] = md_table(
        ["Dimension", "Clips on which A and B differ", "One annotator coded unclear",
         "Both coded a definite value", "Agreement when neither coded unclear",
         "Clips used"], split_rows)

    lab_rows = []
    for d in ("hazard", "controls"):
        for lab in sorted(set().union(*[hsplit(A[v], d) | hsplit(B[v], d) for v in ids])):
            a = sum(lab in hsplit(A[v], d) for v in ids)
            b = sum(lab in hsplit(B[v], d) for v in ids)
            if max(a, b) < MIN_LABEL_N:
                continue
            both = sum(lab in hsplit(A[v], d) and lab in hsplit(B[v], d) for v in ids)
            k, _, _ = pair_stats(["y" if lab in hsplit(A[v], d) else "n" for v in ids],
                                 ["y" if lab in hsplit(B[v], d) else "n" for v in ids])
            lab_rows.append([f"`{d}`", f"`{lab}`", a, b, both, fmt(k)])
    T["tab-irr-labels"] = md_table(
        ["Dimension", "Label", "Clips coded by A", "Clips coded by B", "Coded by both", "Kappa"],
        lab_rows)
    for d in ("hazard", "controls"):
        na = statistics.mean(len(hsplit(A[v], d) - {"none", "unclear"}) for v in ids)
        nb = statistics.mean(len(hsplit(B[v], d) - {"none", "unclear"}) for v in ids)
        print(f"  {d}: mean substantive labels per clip A {na:.2f}, B {nb:.2f}")

    # ---------------------------------------------------------- 6. confidence
    print("\n=== 6. Agreement by the annotators' confidence ===")
    ca = {v: conf_level(A[v].get("your_confidence")) for v in ids}
    cb = {v: conf_level(B[v].get("your_confidence")) for v in ids}
    print("  Annotator A ratings:", dict(sorted(Counter(ca.values()).items(), key=str)))
    print("  Annotator B ratings:", dict(sorted(Counter(cb.values()).items(), key=str)))
    def clip_agree(v):
        return statistics.mean(jac(hsplit(A[v], d), hsplit(B[v], d)) if d in MULTI_DIMS
                               else float(hsplit(A[v], d) == hsplit(B[v], d)) for d in CODED)
    groups = {"Both confident (4 or 5)": [v for v in ids if (ca[v] or 0) >= 4 and (cb[v] or 0) >= 4],
              "One confident, one not": [v for v in ids if ca[v] and cb[v]
                                         and ((ca[v] >= 4) != (cb[v] >= 4))],
              "Neither confident (3 or lower)": [v for v in ids if ca[v] and cb[v]
                                                 and ca[v] <= 3 and cb[v] <= 3],
              "A rating is missing": [v for v in ids if not ca[v] or not cb[v]]}
    conf_rows = []
    for g, vs in groups.items():
        if not vs:
            continue
        a = statistics.mean(clip_agree(v) for v in vs) if vs else float("nan")
        print(f"  {g:32} n={len(vs):3d}  agreement {pct(a)}")
        conf_rows.append([g, len(vs), pct(a)])
    T["tab-irr-confidence"] = md_table(["Annotators' confidence", "Clips", "Agreement A–B"],
                                       conf_rows)

    # ============================================ PART 2: without 'unclear'
    # Per dimension, drop every clip on which EITHER annotator coded 'unclear'.
    # The models' own codes are left unchanged.
    def has_unc2(H, v, d):
        x = hsplit(H[v], d)
        return ("unclear" in x) if d in MULTI_DIMS else x == "unclear"
    keep = {d: [v for v in ids if not has_unc2(A, v, d) and not has_unc2(B, v, d)] for d in DIMS}
    S2 = {d: irr(A, B, keep[d], d) for d in DIMS}
    print("\n=== 7. Without 'unclear': reliability, A vs B ===")
    print(f"  {'dimension':22} {'clips':>5} {'agree':>7} {'kappa':>6} {'AC1':>6}   (with unclear: agree / kappa / AC1)")
    for d in DIMS:
        k, a1, po = S2[d]
        print(f"  {d:22} {len(keep[d]):5d} {po*100:6.1f}% {fmt(k):>6} {fmt(a1):>6}   "
              f"{S[d][2]*100:5.1f}% / {fmt(S[d][0])} / {fmt(S[d][1])}")
    mk2 = nanmean([S2[d][0] for d in CODED]); ma2 = nanmean([S2[d][1] for d in CODED])
    mp2 = statistics.mean(S2[d][2] for d in CODED)
    print(f"  mean of 15 coded       {'':5} {mp2*100:6.1f}% {fmt(mk2):>6} {fmt(ma2):>6}")
    T["tab-irr2-main"] = md_table(
        ["Dimension", "Kind", "Clips used", "Observed agreement", "Cohen's kappa", "Gwet's AC1",
         "Kappa with unclear"],
        [[f"`{d}`", kind_of(d), len(keep[d]), pct(S2[d][2]), fmt(S2[d][0]), fmt(S2[d][1]),
          fmt(S[d][0])] for d in DIMS]
        + [["**Mean of 15 coded dimensions**", "", "", f"**{pct(mp2)}**", f"**{fmt(mk2)}**",
            f"**{fmt(ma2)}**", f"**{fmt(mk)}**"]])

    SA2, SB2 = {}, {}
    for d in DIMS:
        SA2.update(score_all(A, M, keep[d], [d]))
        SB2.update(score_all(B, M, keep[d], [d]))
    print("\n=== 8. Without 'unclear': human-human vs model-human ===")
    cmp2, above2 = [], 0
    for d in DIMS:
        ma_po = statistics.mean(SA2[(m, d)][2] for m in MODEL_ORDER)
        mb_po = statistics.mean(SB2[(m, d)][2] for m in MODEL_ORDER)
        ma_k = nanmean([SA2[(m, d)][0] for m in MODEL_ORDER])
        mb_k = nanmean([SB2[(m, d)][0] for m in MODEL_ORDER])
        if d in CODED and S2[d][2] > ma_po:
            above2 += 1
        print(f"  {d:22} A-B {S2[d][2]*100:5.1f}% / {fmt(S2[d][0]):>5}   models-A {ma_po*100:5.1f}% / "
              f"{fmt(ma_k):>5}   models-B {mb_po*100:5.1f}% / {fmt(mb_k):>5}")
        cmp2.append([f"`{d}`", len(keep[d]), pct(S2[d][2]), pct(ma_po), pct(mb_po),
                     fmt(S2[d][0]), fmt(ma_k), fmt(mb_k)])
    print(f"  coded dimensions where A-B agreement exceeds mean models-A agreement: {above2} of 15")
    T["tab-irr2-models"] = md_table(
        ["Dimension", "Clips used", "Agreement A–B", "Agreement models–A", "Agreement models–B",
         "Kappa A–B", "Kappa models–A", "Kappa models–B"], cmp2)
    ov2 = {m: (statistics.mean(SA2[(m, d)][2] for d in CODED),
               statistics.mean(SB2[(m, d)][2] for d in CODED)) for m in MODEL_ORDER}
    print(f"  mean over 15 coded dimensions: A-B {mp2*100:.1f}%")
    for m in sorted(MODEL_ORDER, key=lambda m: -ov2[m][0]):
        print(f"    {DISPLAY[m]:18} vs A {ov2[m][0]*100:5.1f}%   vs B {ov2[m][1]*100:5.1f}%")
    T["tab-irr2-overall"] = md_table(
        ["Rater pair", "Agreement with Annotator A", "Agreement with Annotator B"],
        [["Annotator A – Annotator B", pct(mp2), pct(mp2)]]
        + [[DISPLAY[m], pct(ov2[m][0]), pct(ov2[m][1])]
           for m in sorted(MODEL_ORDER, key=lambda m: -ov2[m][0])])

    print("\n=== 9. Without 'unclear': adjudication workload ===")
    w2, per2 = [], Counter()
    for d in CODED:
        n = sum(differs(A, B, v, d) for v in keep[d])
        w2.append([f"`{d}`", n, len(keep[d]), pct(n / len(keep[d]))])
        for v in keep[d]:
            per2[v] += differs(A, B, v, d)
    tot2 = sum(per2.values()); slots2 = sum(len(keep[d]) for d in CODED)
    any2 = sum(1 for v in ids if per2[v])
    print(f"  differing judgments {tot2} of {slots2} ({tot2/slots2*100:.1f}%); clips with at least one: "
          f"{any2}; median per clip {statistics.median(per2[v] for v in ids)}")
    T["tab-irr2-workload"] = md_table(
        ["Dimension", "Clips on which A and B differ", "Clips used", "Share"],
        sorted(w2, key=lambda r: -r[1]))

    with open(EXP / "human_irr_by_dimension.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dimension", "kind", "agreement_ab", "kappa_ab", "ac1_ab",
                    "unclear_a", "unclear_b", "agreement_models_a", "agreement_models_b"])
        for d in DIMS:
            w.writerow([d, kind_of(d), f"{S[d][2]:.6f}", f"{S[d][0]:.6f}", f"{S[d][1]:.6f}",
                        f"{unclear_share(A, ids, d):.6f}", f"{unclear_share(B, ids, d):.6f}",
                        f"{statistics.mean(SA[(m, d)][2] for m in MODEL_ORDER):.6f}",
                        f"{statistics.mean(SB[(m, d)][2] for m in MODEL_ORDER):.6f}"])
    print(f"\nWrote human_irr_by_dimension.csv and human_irr_disagreements.csv to {EXP.name}/")

    if args.sync:
        found, missing, unplaced = sync(Path(args.sync), T)
        print(f"Synced {len(found)} asset block(s) into {Path(args.sync).name}")
        if unplaced:
            print("   generated but unplaced:", ", ".join(sorted(unplaced)))


if __name__ == "__main__":
    main()
