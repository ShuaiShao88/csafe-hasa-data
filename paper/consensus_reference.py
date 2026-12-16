#!/usr/bin/env python3
"""
Prespecified accuracy, confidence, error-dependence, referral and aggregation
analyses, scored against the annotator consensus.

    python paper/consensus_reference.py

Reference. A clip-dimension judgment has a reference code when Annotator A and
Annotator B gave the same code (single-value) or the same label set
(multi-label), and that code is not "unclear". All other judgments have no
reference and are left out. There is no adjudication.

Correctness. Exact match for single-value dimensions; Jaccard >= 0.50 for
multi-label dimensions (0.25, 0.75 and 1.00 as sensitivity analyses).

Rules follow the protocol (Sections 4.6, 5.7 and 5.8 of the draft):
  confidence     one rating per clip; 4-5 confident; also >=3 and 5 only
  dependence     P(both wrong) / (P(a wrong) P(b wrong)) per pair and dimension;
                 family permutation over all 35 three-model groups
  referral       confidence vs disagreement vs random, budgets 5/10/20%,
                 ties by linear interpolation
  flag           confidence 1-2 refers the clip; missed-error rate
  unanimous      all seven identical and wrong
  aggregation    best single (oracle), Qwen3-VL, plain majority,
                 confidence-weighted, channel-corrected; paired bootstrap

Writes results_4th/consensus_*.csv
"""
import csv, itertools, statistics, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "video_classification" / "src"))
sys.path.insert(0, str(REPO / "paper"))
from taxonomy import DIMENSIONS
from analysis_common import MODEL_ORDER, SINGLE_DIMS, MULTI_DIMS, load_rows, conf_level
from human_comparison import EXP, DISPLAY, DERIVED, hsplit, msplit, jac, load_human, sync
from rater_patterns_tables import md_table
from human_irr import load_b, with_derived

CODED = SINGLE_DIMS + MULTI_DIMS
COMMERCIAL = ["openai", "claude", "gemini"]
FAMILY_W = {m: (1 / 3 if m in COMMERCIAL else 1.0) for m in MODEL_ORDER}
SEED, BOOT = 20261105, 2000
NAN = float("nan")


def unclear(x, d):
    return ("unclear" in x) if d in MULTI_DIMS else x == "unclear"


def correct(x, ref, d, th=0.5):
    return (jac(x, ref) >= th) if d in MULTI_DIMS else (x == ref)


def nanmean(xs):
    xs = [x for x in xs if x == x]
    return statistics.mean(xs) if xs else NAN


def pct(x):
    return "  n/a" if x != x else f"{x*100:5.1f}"


# ------------------------------------------------------------------ data
def load():
    A = load_human()
    B = {v: with_derived(r) for v, r in load_b().items()}
    M = {m: load_rows(EXP, m) for m in MODEL_ORDER}
    ids = sorted(set(A) & set(B) & set.intersection(*[set(x) for x in M.values()]))
    REF = {}
    for v in ids:
        for d in CODED:
            a, b = hsplit(A[v], d), hsplit(B[v], d)
            if a == b and a and not unclear(a, d):
                REF[(v, d)] = a
    OUT = {m: {(v, d): msplit(M[m][v], d) for v in ids for d in CODED + DERIVED} for m in MODEL_ORDER}
    CONF = {m: {v: conf_level(M[m][v].get("your_confidence")) for v in ids} for m in MODEL_ORDER}
    return ids, REF, OUT, CONF, A, B


def disagreement(outs, d):
    """Pairwise disagreement among the seven outputs for one clip-dimension."""
    pairs = list(itertools.combinations(outs, 2))
    if d in MULTI_DIMS:
        return statistics.mean(1 - jac(a, b) for a, b in pairs)
    return statistics.mean(float(a != b) for a, b in pairs)


def detection(scores, wrong, budgets):
    """Share of wrong judgments detected when the highest-score fraction is referred.
    Ties are interpolated linearly (expected result of random tie-breaking)."""
    scores, wrong = np.asarray(scores, float), np.asarray(wrong, float)
    n, W = len(scores), wrong.sum()
    if W == 0:
        return {b: NAN for b in budgets}, NAN
    levels = sorted(set(scores), reverse=True)
    xs, ys = [0.0], [0.0]
    cum_n = cum_w = 0.0
    for lv in levels:
        sel = scores == lv
        cum_n += sel.sum(); cum_w += wrong[sel].sum()
        xs.append(cum_n / n); ys.append(cum_w / W)
    det = {b: float(np.interp(b, xs, ys)) for b in budgets}
    auc = float(np.trapezoid(ys, xs)) if hasattr(np, "trapezoid") else float(np.trapz(ys, xs))
    return det, auc


def vote(outs, weights, d):
    """Weighted vote. Returns the code, or None for a tie (referred)."""
    tot = sum(weights)
    if tot == 0:
        return None
    if d in MULTI_DIMS:
        sup = defaultdict(float)
        for o, w in zip(outs, weights):
            for l in o:
                sup[l] += w
        if any(abs(s - tot / 2) < 1e-9 for s in sup.values()):
            return None
        return {l for l, s in sup.items() if s > tot / 2}
    sup = defaultdict(float)
    for o, w in zip(outs, weights):
        sup[o] += w
    best = max(sup.values())
    top = [l for l, s in sup.items() if abs(s - best) < 1e-9]
    return top[0] if len(top) == 1 else None


# ------------------------------------------------------------------ main
SAFETY = {"hazard", "hazard_energy", "proximity_to_source", "controls", "ppe_present",
          "ppe_missing", "behavior", "risk_severity", "safety_outcome"}


def signed(x):
    """One decimal with an explicit sign and a true minus sign; zero is unsigned."""
    s = f"{x:+.1f}"
    return "0.0" if s in ("+0.0", "-0.0") else s.replace("-", "\u2212")


def decision_table(ids, OUT, A, B):
    """Tier per dimension, by the rule agreed for the paper:
    advisory if majority accuracy < 75% or models >= 10 points below the annotators;
    otherwise human-gated if safety-relevant or majority accuracy < 90%; else autonomous."""
    pairs = {}
    with open(EXP / "rater_patterns_pairs.csv") as f:
        for r in csv.DictReader(f):
            if r["clip_set"] == "definite":
                pairs.setdefault(r["dimension"], []).append(r)
    rows = []
    for d in CODED + DERIVED:
        ref = {}
        for v in ids:
            a, b = hsplit(A[v], d), hsplit(B[v], d)
            if a == b and a and not unclear(a, d):
                ref[v] = a
        maj = [vote([OUT[m][(v, d)] for m in MODEL_ORDER], [1.0] * 7, d) for v in ref]
        acc = statistics.mean((mj is not None) and correct(mj, ref[v], d) for mj, v in zip(maj, ref))
        hh = next(float(r["agreement"]) for r in pairs[d] if r["pair_kind"] == "human-human")
        hm = statistics.mean(float(r["agreement"]) for r in pairs[d] if r["pair_kind"] == "human-model")
        gap = (hh - hm) * 100
        tier = ("Advisory only" if acc < 0.75 or gap >= 10 else
                "Human-gated" if d in SAFETY or acc < 0.90 else "Autonomous")
        rows.append(dict(d=d, n=len(ref), acc=acc, hh=hh, hm=hm, gap=gap, tier=tier,
                         kind="safety" if d in SAFETY else "descriptive"))
    return rows


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sync", nargs="*", help="markdown files whose ASSET blocks to refresh")
    args = ap.parse_args()
    TB = {}
    ids, REF, OUT, CONF, A, B = load()
    rng = np.random.default_rng(SEED)
    keys = sorted(REF)
    by_dim = Counter(d for _, d in keys)
    n_unclear_pairs = 0
    print(f"{len(ids)} clips; reference judgments {len(keys)} of {len(ids)*len(CODED)} "
          f"({len(keys)/(len(ids)*len(CODED))*100:.1f}%)")
    print("  by dimension:", ", ".join(f"{d} {by_dim[d]}" for d in CODED))

    W = {m: {k: not correct(OUT[m][k], REF[k], k[1]) for k in keys} for m in MODEL_ORDER}

    # ------------------------------------------------ 1. accuracy by model and dimension
    acc_rows = []
    print("\n=== 1. Accuracy against the annotator consensus ===")
    print(f"  {'dimension':22} {'n':>4}" + "".join(f"{DISPLAY[m][:9]:>10}" for m in MODEL_ORDER) + f"{'mean':>8}")
    ACC = {}
    for d in CODED:
        ks = [k for k in keys if k[1] == d]
        vals = [1 - statistics.mean(W[m][k] for k in ks) for m in MODEL_ORDER]
        ACC[d] = vals
        print(f"  {d:22} {len(ks):4d}" + "".join(f"{v*100:10.1f}" for v in vals) + f"{statistics.mean(vals)*100:8.1f}")
        acc_rows.append([d, len(ks)] + [f"{v:.4f}" for v in vals])
    pooled = {m: 1 - statistics.mean(W[m][k] for k in keys) for m in MODEL_ORDER}
    dimmean = {m: statistics.mean(ACC[d][i] for d in CODED) for i, m in enumerate(MODEL_ORDER)}
    print("  pooled over judgments: " + ", ".join(f"{DISPLAY[m]} {pooled[m]*100:.1f}" for m in MODEL_ORDER))
    print("  mean over dimensions:  " + ", ".join(f"{DISPLAY[m]} {dimmean[m]*100:.1f}" for m in MODEL_ORDER))
    six = [m for m in MODEL_ORDER if m != "llama4v"]
    print(f"  panel mean, all seven {statistics.mean(dimmean.values())*100:.1f}; "
          f"without Llama-4 Scout {statistics.mean(dimmean[m] for m in six)*100:.1f}")
    print("  Jaccard threshold sensitivity (mean over models and multi-label judgments):")
    for th in (0.25, 0.50, 0.75, 1.00):
        mk = [k for k in keys if k[1] in MULTI_DIMS]
        a = statistics.mean(float(correct(OUT[m][k], REF[k], k[1], th)) for m in MODEL_ORDER for k in mk)
        print(f"    >= {th:.2f}: {a*100:.1f}%")
    with open(EXP / "consensus_accuracy.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["dimension", "reference_judgments"] + [DISPLAY[m] for m in MODEL_ORDER])
        w.writerows(acc_rows)

    # ------------------------------------------------ 2. recall, precision, false-positive rate
    print("\n=== 2. Hazard, missing PPE and controls (pooled over reference clips) ===")
    asym = []
    for d in ("hazard", "ppe_missing", "controls"):
        vocab = [l for l in DIMENSIONS[d]["labels"] if l != "unclear"]
        ks = [k for k in keys if k[1] == d]
        for m in MODEL_ORDER:
            tp = fp = fn = neg = 0
            for k in ks:
                ref, x = REF[k], OUT[m][k]
                tp += len(ref & x); fn += len(ref - x)
                fp += len((x - ref) - {"unclear"}); neg += len([l for l in vocab if l not in ref])
            rec = tp / (tp + fn) if tp + fn else NAN
            prec = tp / (tp + fp) if tp + fp else NAN
            fpr = fp / neg if neg else NAN
            asym.append([d, DISPLAY[m], len(ks), f"{rec:.4f}", f"{prec:.4f}", f"{fpr:.4f}"])
            print(f"  {d:12} {DISPLAY[m]:18} n={len(ks):3d} recall {pct(rec)} precision {pct(prec)} FP rate {pct(fpr)}")
    with open(EXP / "consensus_asymmetric.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["dimension", "model", "clips", "recall", "precision", "fp_rate"]); w.writerows(asym)

    # ------------------------------------------------ 3. confidence and correctness
    print("\n=== 3. Confidence and correctness (clips with a valid rating) ===")
    conf_rows = []
    for cut, lab in ((4, "4-5 confident (primary)"), (3, "3-5 confident"), (5, "5 only confident")):
        print(f"  cut-off: {lab}")
        discs = []
        for m in MODEL_ORDER:
            q = Counter()
            for k in keys:
                c = CONF[m][k[0]]
                if c is None:
                    continue
                hi = c >= cut
                q[("hi" if hi else "lo", W[m][k])] += 1
            nhi = q[("hi", True)] + q[("hi", False)]; nlo = q[("lo", True)] + q[("lo", False)]
            n = nhi + nlo
            eh = q[("hi", True)] / nhi if nhi else NAN
            el = q[("lo", True)] / nlo if nlo else NAN
            q2 = q[("hi", True)] / n if n else NAN
            dsc = (el - eh) * 100 if nhi and nlo else NAN
            if dsc == dsc:
                discs.append(dsc)
            conf_rows.append([lab, DISPLAY[m], n, f"{q2:.4f}", f"{eh:.4f}", f"{el:.4f}", f"{dsc:.2f}"])
            print(f"    {DISPLAY[m]:18} n={n:5d} (low {nlo:4d}) Q2 {pct(q2)} err|high {pct(eh)} err|low {pct(el)} "
                  f"disc {('%+5.1f' % dsc) if dsc == dsc else '  n/a'}")
        print(f"    mean discrimination {statistics.mean(discs):+.1f} over {len(discs)} models")
    flag_missed = {}
    for m in MODEL_ORDER:
        wrong = [k for k in keys if W[m][k]]
        flag_missed[m] = sum(CONF[m][k[0]] not in (1, 2) for k in wrong) / len(wrong)
    prim = [r for r in conf_rows if r[0].startswith("4-5")]
    TB["tab-ms-confcons"] = md_table(
        ["Model", "Judgments with a valid rating", "Error, high confidence", "Error, low confidence",
         "Difference (points)", "Errors the review flag misses"],
        [[r[1], r[2], f"{float(r[4])*100:.1f}%",
          "n/a (never low)" if r[5] == "nan" else f"{float(r[5])*100:.1f}%",
          "n/a" if r[6] == "nan" else signed(float(r[6])),
          f"{flag_missed[m]*100:.1f}%"] for r, m in zip(prim, MODEL_ORDER)])
    with open(EXP / "consensus_confidence.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["cutoff", "model", "judgments", "q2", "err_high", "err_low", "disc_points"])
        w.writerows(conf_rows)

    # ------------------------------------------------ 4. error dependence
    print("\n=== 4. Error dependence: observed / expected shared errors, pooled over dimensions ===")
    # Expected shared errors are computed within each dimension (independence given the
    # dimension's error rates) and summed, so dimensions with few errors cannot dominate.
    RATIO, OBS, EXPD = {}, {}, {}
    for a, b in itertools.combinations(MODEL_ORDER, 2):
        o = e = 0.0
        for d in CODED:
            ks = [k for k in keys if k[1] == d]
            wa = np.array([W[a][k] for k in ks], float); wb = np.array([W[b][k] for k in ks], float)
            o += (wa * wb).sum(); e += len(ks) * wa.mean() * wb.mean()
        RATIO[(a, b)], OBS[(a, b)], EXPD[(a, b)] = o / e, o, e
    for (a, b), r in sorted(RATIO.items(), key=lambda t: -t[1]):
        print(f"  {DISPLAY[a]:17} - {DISPLAY[b]:17} {r:.2f}   (shared errors {OBS[(a, b)]:.0f}, expected {EXPD[(a, b)]:.1f})")
    fam = defaultdict(list)
    for (a, b), r in RATIO.items():
        key = ("commercial-commercial" if a in COMMERCIAL and b in COMMERCIAL else
               "open-open" if a not in COMMERCIAL and b not in COMMERCIAL else "commercial-open")
        fam[key].append(r)
    print("  family means:", {k: round(statistics.mean(v), 2) for k, v in fam.items()})
    trios = list(itertools.combinations(MODEL_ORDER, 3))
    tscore = {t: statistics.mean(RATIO[tuple(sorted(p, key=MODEL_ORDER.index))]
                                 for p in itertools.combinations(t, 2)) for t in trios}
    order = sorted(trios, key=lambda t: -tscore[t])
    rank = order.index(tuple(COMMERCIAL)) + 1
    print(f"  commercial trio ranks {rank} of {len(trios)} three-model groups (p = {rank/len(trios):.3f}); "
          f"top group: {', '.join(DISPLAY[m] for m in order[0])} ({tscore[order[0]]:.2f})")
    with open(EXP / "consensus_error_dependence.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["model_a", "model_b", "observed_shared", "expected_shared", "ratio"])
        w.writerows([[DISPLAY[a], DISPLAY[b], f"{OBS[(a, b)]:.0f}", f"{EXPD[(a, b)]:.2f}", f"{r:.4f}"]
                     for (a, b), r in RATIO.items()])

    # ------------------------------------------------ 5. referral signals
    print("\n=== 5. Referral: share of wrong judgments detected (random = budget) ===")
    budgets = (0.05, 0.10, 0.20)
    DIS = {k: disagreement([OUT[m][k] for m in MODEL_ORDER], k[1]) for k in keys}
    ref_rows = []
    print(f"  {'model':18} {'judgm.':>6}  {'confidence 5/10/20%':>22} {'AUC':>5}   {'disagreement 5/10/20%':>22} {'AUC':>5}")
    for m in MODEL_ORDER:
        ks = [k for k in keys if CONF[m][k[0]] is not None]
        wr = [W[m][k] for k in ks]
        dc, ac = detection([-CONF[m][k[0]] for k in ks], wr, budgets)
        dd, ad = detection([DIS[k] for k in ks], wr, budgets)
        print(f"  {DISPLAY[m]:18} {len(ks):6d}  " + " ".join(f"{dc[b]*100:6.1f}" for b in budgets) + f" {ac:5.2f}   "
              + " ".join(f"{dd[b]*100:6.1f}" for b in budgets) + f" {ad:5.2f}")
        ref_rows.append([DISPLAY[m], len(ks)] + [f"{dc[b]:.4f}" for b in budgets] + [f"{ac:.4f}"]
                        + [f"{dd[b]:.4f}" for b in budgets] + [f"{ad:.4f}"])
    MAJ = {k: vote([OUT[m][k] for m in MODEL_ORDER], [1.0] * 7, k[1]) for k in keys}
    majw = [MAJ[k] is None or not correct(MAJ[k], REF[k], k[1]) for k in keys]
    dm, am = detection([DIS[k] for k in keys], majw, budgets)
    print(f"  {'plain majority':18} {len(keys):6d}  {'':22} {'':5}   " + " ".join(f"{dm[b]*100:6.1f}" for b in budgets) + f" {am:5.2f}")
    ref_rows.append(["Majority vote", len(keys)] + [""] * 4 + [f"{dm[b]:.4f}" for b in budgets] + [f"{am:.4f}"])
    # long form (one row per output and signal), so the table fits a portrait page
    def _cells(vals):
        return [f"{float(x)*100:.1f}%" if i < 3 else f"{float(x):.2f}" for i, x in enumerate(vals)]
    long_rows = []
    for r in ref_rows:
        if r[2] != "":
            long_rows.append([r[0], "Confidence"] + _cells(r[2:6]))
            long_rows.append(["", "Disagreement"] + _cells(r[6:10]))
        else:
            long_rows.append([r[0], "Disagreement"] + _cells(r[6:10]))
    TB["tab-ms-referral"] = md_table(["Output", "Signal", "5%", "10%", "20%", "AUC"], long_rows)
    with open(EXP / "consensus_referral.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["output", "judgments", "conf_5", "conf_10", "conf_20", "conf_auc", "dis_5", "dis_10", "dis_20", "dis_auc"])
        w.writerows(ref_rows)
    # review load at each budget for majority + disagreement, in unique clips
    order_k = sorted(keys, key=lambda k: -DIS[k])
    for b in budgets:
        top = order_k[:round(b * len(order_k))]
        print(f"  majority, disagreement referral at {b*100:.0f}% of judgments: "
              f"{len({k[0] for k in top})} of {len({k[0] for k in keys})} clips have at least one referred judgment")

    # ------------------------------------------------ 6. the adjudication flag
    print("\n=== 6. Existing adjudication flag (confidence 1-2): share of wrong judgments missed ===")
    for m in MODEL_ORDER:
        wrong = [k for k in keys if W[m][k]]
        missed = [k for k in wrong if CONF[m][k[0]] not in (1, 2)]
        flagged = sum(CONF[m][v] in (1, 2) for v in ids)
        print(f"  {DISPLAY[m]:18} clips flagged {flagged:3d}   missed {len(missed)/len(wrong)*100:5.1f}% of {len(wrong)} wrong judgments")

    # ------------------------------------------------ 7. unanimous and wrong
    print("\n=== 7. All seven models identical and wrong ===")
    una = Counter(); majerr = Counter()
    for k in keys:
        outs = [OUT[m][k] for m in MODEL_ORDER]
        same = all(o == outs[0] for o in outs)
        if MAJ[k] is None or not correct(MAJ[k], REF[k], k[1]):
            majerr[k[1]] += 1
        if same and not correct(outs[0], REF[k], k[1]):
            una[k[1]] += 1
    print(f"  {sum(una.values())} judgments ({sum(una.values())/len(keys)*100:.1f}% of reference judgments); "
          f"{sum(una.values())/sum(majerr.values())*100:.1f}% of {sum(majerr.values())} plain-majority errors")
    print("  by dimension:", ", ".join(f"{d} {una[d]}/{majerr[d]}" for d in CODED if majerr[d]))

    # ------------------------------------------------ 8. aggregation
    print("\n=== 8. Aggregation rules (pooled accuracy over reference judgments) ===")
    def rule_outputs(name):
        out = {}
        for k in keys:
            outs = [OUT[m][k] for m in MODEL_ORDER]
            if name == "majority":
                out[k] = MAJ[k]
            elif name == "confidence":
                out[k] = vote(outs, [float(CONF[m][k[0]] or 0) for m in MODEL_ORDER], k[1])
            elif name == "channel":
                out[k] = vote(outs, [FAMILY_W[m] for m in MODEL_ORDER], k[1])
            else:
                out[k] = OUT[name][k]
        return out
    best = max(MODEL_ORDER, key=lambda m: pooled[m])
    rules = [("Best single model: " + DISPLAY[best], best),
             ("Pre-designated Qwen3-VL", "qwen3vl"), ("Plain majority vote", "majority"),
             ("Confidence-weighted vote", "confidence"), ("Channel-corrected vote", "channel")]
    clip_index = {v: i for i, v in enumerate(ids)}
    clip_of = np.array([clip_index[k[0]] for k in keys])
    res = {}
    for lab, name in rules:
        o = rule_outputs(name)
        tie = np.array([o[k] is None for k in keys])
        ok = np.array([(o[k] is not None) and correct(o[k], REF[k], k[1]) for k in keys], float)
        res[name] = (ok, tie)
    ok_m, tie_m = res["majority"]
    boot = rng.integers(0, len(ids), size=(BOOT, len(ids)))
    # per-clip sums for a fast paired bootstrap
    def per_clip(x):
        s = np.zeros(len(ids)); np.add.at(s, clip_of, x); return s
    n_clip = per_clip(np.ones(len(keys)))
    agg_rows = []
    for lab, name in rules:
        ok, tie = res[name]
        acc_wrong = ok.mean()                                  # ties counted as incorrect
        acc_excl = ok[~tie].mean() if (~tie).any() else NAN     # ties excluded
        d_obs = acc_wrong - ok_m.mean()
        so, sm = per_clip(ok), per_clip(ok_m)
        bs = [(so[b].sum() - sm[b].sum()) / n_clip[b].sum() for b in boot]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        agg_rows.append([lab, f"{acc_wrong:.4f}", f"{acc_excl:.4f}", f"{tie.mean():.4f}", f"{d_obs:.4f}", f"{lo:.4f}", f"{hi:.4f}"])
        print(f"  {lab:45} ties wrong {acc_wrong*100:5.1f}  ties excluded {acc_excl*100:5.1f}  "
              f"ties {tie.mean()*100:4.1f}%  vs majority {d_obs*100:+5.1f} [{lo*100:+5.1f}, {hi*100:+5.1f}]")
    PRED = {"qwen3vl": "Comparator chosen without reference outcomes", "majority": "Reference",
            "confidence": "Not better than plain majority", "channel": "Better than plain majority if similarity reduces useful diversity"}
    TB["tab-ms-aggregation"] = md_table(
        ["Rule", "Accuracy, ties counted wrong", "Accuracy, ties excluded", "Ties referred",
         "Difference from plain majority (95% CI)", "Prediction recorded in advance"],
        [[r[0], f"{float(r[1])*100:.1f}%", f"{float(r[2])*100:.1f}%", f"{float(r[3])*100:.1f}%",
          "Reference" if name == "majority" else
          f"{signed(float(r[4])*100)} ({signed(float(r[5])*100)} to {signed(float(r[6])*100)})",
          PRED.get(name, "Upper bound; not deployable")]
         for r, (_, name) in zip(agg_rows, rules)])
    DT = decision_table(ids, OUT, A, B)
    print("\n=== 9. Decision table ===")
    for r in DT:
        print(f"  {r['d']:22} {r['kind']:11} n={r['n']:3d} majority {r['acc']*100:5.1f}%  A-B {r['hh']*100:5.1f}  "
              f"model-annotator {r['hm']*100:5.1f}  gap {r['gap']:+5.1f}  -> {r['tier']}")
    TB["tab-ms-decision"] = md_table(
        ["Dimension", "Type", "Reference judgments", "Majority accuracy",
         "A–B", "Models–annotators", "Gap (points)", "Use"],
        [[f"`{r['d']}`", r["kind"], r["n"], f"{r['acc']*100:.1f}%", f"{r['hh']*100:.1f}%",
          f"{r['hm']*100:.1f}%", f"{r['gap']:+.1f}", r["tier"]]
         for r in sorted(DT, key=lambda r: (["Autonomous", "Human-gated", "Advisory only"].index(r["tier"]), -r["acc"]))])
    with open(EXP / "consensus_aggregation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule", "acc_ties_wrong", "acc_ties_excluded", "tie_share", "diff_vs_majority", "ci_lo", "ci_hi"])
        w.writerows(agg_rows)
    print(f"\nWrote consensus_*.csv to {EXP.name}/")
    for path in args.sync or []:
        found, missing, unplaced = sync(Path(path), TB)
        print(f"Synced {len(found)} asset block(s) into {Path(path).name}")


if __name__ == "__main__":
    main()
