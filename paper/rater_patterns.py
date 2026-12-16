#!/usr/bin/env python3
"""
Agreement patterns among the two human annotators and the seven models, by dimension.

    python paper/rater_patterns.py                      # print results, write CSVs
    python paper/rater_patterns.py --figs               # also draw the figures
    python paper/rater_patterns.py --figs --sync paper/report_sources/CSafe_Agreement_Patterns.md --docx

Nine raters: Annotator A, Annotator B and seven models (results_4th).
Three kinds of rater pair:
    human-human   A-B                         1 pair
    human-model   each model with A and B    14 pairs
    model-model   all pairs of models        21 pairs

Two clip sets per dimension:
    all        all 200 clips
    definite   clips on which neither annotator coded 'unclear' for that dimension

Agreement for a pair: exact match (single-value) or mean Jaccard (multi-label).
Kappa and AC1: Cohen's kappa and Gwet's AC1 for two raters. Multi-label
dimensions are split into one present/absent judgment per label and averaged
over the labels that at least one annotator coded on 10 or more clips, so every
pair is scored on the same labels.
"""
import argparse, csv, itertools, statistics, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
VC = REPO / "video_classification"
sys.path.insert(0, str(VC / "src"))
sys.path.insert(0, str(REPO / "paper"))
from analysis_common import MODEL_ORDER, SINGLE_DIMS, MULTI_DIMS, load_rows
from reliability_stats import cohens_kappa, gwet_ac1, MIN_LABEL_N
from human_comparison import EXP, DISPLAY, DERIVED, hsplit, msplit, jac, md_table, sync, load_human
from human_irr import load_b, with_derived

CODED = SINGLE_DIMS + MULTI_DIMS
DIMS = CODED + DERIVED
HUMANS = ["A", "B"]
RATERS = HUMANS + MODEL_ORDER
NAME = {"A": "Annotator A", "B": "Annotator B", **DISPLAY}
COMMERCIAL = ["openai", "claude", "gemini"]
OUT = EXP
FIGS = REPO / "paper" / "figs_patterns"
NAN = float("nan")
BOOT, SEED = 2000, 20261102


# ------------------------------------------------------------------ data
def load_all():
    A = load_human()
    B = {v: with_derived(r) for v, r in load_b().items()}
    M = {m: load_rows(EXP, m) for m in MODEL_ORDER}
    ids = sorted(set(A) & set(B) & set.intersection(*[set(x) for x in M.values()]))
    V = {"A": {v: {d: hsplit(A[v], d) for d in DIMS} for v in ids},
         "B": {v: {d: hsplit(B[v], d) for d in DIMS} for v in ids}}
    for m in MODEL_ORDER:
        V[m] = {v: {d: msplit(M[m][v], d) for d in DIMS} for v in ids}
    return V, ids


def is_unclear(x, d):
    return ("unclear" in x) if d in MULTI_DIMS else x == "unclear"


def agree(x, y, d):
    return jac(x, y) if d in MULTI_DIMS else float(x == y)


def pair_kind(r, s):
    hr, hs = r in HUMANS, s in HUMANS
    return "human-human" if hr and hs else ("human-model" if hr or hs else "model-model")


PAIRS = list(itertools.combinations(RATERS, 2))
KINDS = ["human-human", "human-model", "model-model"]


def nanmean(xs):
    xs = [x for x in xs if x == x]
    return statistics.mean(xs) if xs else NAN


def two_rater(a, b):
    a = [x or "<blank>" for x in a]; b = [x or "<blank>" for x in b]
    return cohens_kappa(a, b), gwet_ac1([[x, y] for x, y in zip(a, b)])


def pct(x, nd=1):
    return "n/a" if x != x else f"{x*100:.{nd}f}%"


def f2(x):
    return "n/a" if x != x else f"{x:.2f}"


# ------------------------------------------------------------------ core
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figs", action="store_true")
    ap.add_argument("--sync")
    ap.add_argument("--docx", action="store_true",
                    help="after --sync, build paper/<name>.docx with pandoc and the report template")
    args = ap.parse_args()
    V, ids = load_all()
    n = len(ids)
    T = {}
    rng = np.random.default_rng(SEED)
    boot_idx = rng.integers(0, n, size=(BOOT, n))
    print(f"{n} clips · {len(RATERS)} raters · {len(DIMS)} dimensions")

    # clip sets and label sets
    definite = {d: [i for i, v in enumerate(ids)
                    if not is_unclear(V["A"][v][d], d) and not is_unclear(V["B"][v][d], d)]
                for d in DIMS}
    labels = {}
    for d in MULTI_DIMS:
        ca = Counter(x for v in ids for x in V["A"][v][d])
        cb = Counter(x for v in ids for x in V["B"][v][d])
        labels[d] = sorted(l for l in set(ca) | set(cb) if max(ca[l], cb[l]) >= MIN_LABEL_N)

    # per-clip agreement vectors: AG[d][(r,s)] -> np.array(n)
    AG = {d: {(r, s): np.array([agree(V[r][v][d], V[s][v][d], d) for v in ids])
              for r, s in PAIRS} for d in DIMS}

    def kap(d, r, s, idx):
        sub = [ids[i] for i in idx]
        if d not in MULTI_DIMS:
            return two_rater([V[r][v][d] for v in sub], [V[s][v][d] for v in sub])
        ks, a1s = [], []
        for lab in labels[d]:
            k, a1 = two_rater(["y" if lab in V[r][v][d] else "n" for v in sub],
                              ["y" if lab in V[s][v][d] else "n" for v in sub])
            ks.append(k); a1s.append(a1)
        return nanmean(ks), nanmean(a1s)

    # ---------------------------------------------- 1. three-way summary with CIs
    SUM = {}            # (d, set) -> dict
    rows_csv = []
    for d in DIMS:
        for cs, idx in (("all", list(range(n))), ("definite", definite[d])):
            idx = np.array(idx)
            vec = {k: np.mean([AG[d][p][idx] for p in PAIRS if pair_kind(*p) == k], axis=0)
                   for k in KINDS}
            ma = np.mean([AG[d][("A", m)][idx] for m in MODEL_ORDER], axis=0)
            mb = np.mean([AG[d][("B", m)][idx] for m in MODEL_ORDER], axis=0)
            res = {k: float(vec[k].mean()) for k in KINDS}
            res.update(models_A=float(ma.mean()), models_B=float(mb.mean()), n=len(idx))
            bi = boot_idx[:, :len(idx)] % len(idx)          # resample within the subset
            for k in KINDS:
                bs = vec[k][bi].mean(axis=1)
                res[k + "_lo"], res[k + "_hi"] = np.percentile(bs, [2.5, 97.5])
            for k in ("human-model", "model-model"):
                diff = (vec[k] - vec["human-human"])[bi].mean(axis=1)
                res[k + "_minus_hh_lo"], res[k + "_minus_hh_hi"] = np.percentile(diff, [2.5, 97.5])
            kk = defaultdict(list); aa = defaultdict(list)
            for r, s in PAIRS:
                k, a1 = kap(d, r, s, idx)
                kk[pair_kind(r, s)].append(k); aa[pair_kind(r, s)].append(a1)
                rows_csv.append([d, cs, r, s, pair_kind(r, s), len(idx),
                                 f"{AG[d][(r, s)][idx].mean():.6f}", f"{k:.6f}", f"{a1:.6f}"])
            for k in KINDS:
                res["kappa_" + k] = nanmean(kk[k]); res["ac1_" + k] = nanmean(aa[k])
            SUM[(d, cs)] = res
    with open(OUT / "rater_patterns_pairs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dimension", "clip_set", "rater_1", "rater_2", "pair_kind", "clips",
                    "agreement", "kappa", "ac1"])
        w.writerows(rows_csv)

    for cs in ("all", "definite"):
        print(f"\n=== 1. Three-way agreement, {cs} clips (observed / kappa) ===")
        print(f"  {'dimension':22} {'n':>4} {'H-H':>14} {'H-M':>14} {'M-M':>14}   M-A    M-B   "
              "M-M minus H-H CI")
        for d in DIMS:
            s = SUM[(d, cs)]
            print(f"  {d:22} {s['n']:4d} {s['human-human']*100:5.1f}% / {f2(s['kappa_human-human']):>5} "
                  f"{s['human-model']*100:5.1f}% / {f2(s['kappa_human-model']):>5} "
                  f"{s['model-model']*100:5.1f}% / {f2(s['kappa_model-model']):>5}  "
                  f"{s['models_A']*100:5.1f} {s['models_B']*100:5.1f}   "
                  f"[{s['model-model_minus_hh_lo']*100:+5.1f}, {s['model-model_minus_hh_hi']*100:+5.1f}]")

    # ---------------------------------------------- 2. rater similarity matrix
    SIM = {}
    for cs in ("all", "definite"):
        mat = np.zeros((len(RATERS), len(RATERS)))
        for i, r in enumerate(RATERS):
            for j, s in enumerate(RATERS):
                if i == j:
                    mat[i, j] = 1.0; continue
                p = (r, s) if (r, s) in AG[CODED[0]] else (s, r)
                mat[i, j] = statistics.mean(
                    AG[d][p][np.array(definite[d] if cs == "definite" else range(n))].mean()
                    for d in CODED)
        SIM[cs] = mat
        print(f"\n=== 2. Mean agreement over 15 coded dimensions, {cs} clips ===")
        print("  " + " " * 18 + "".join(f"{NAME[r][:9]:>10}" for r in RATERS))
        for i, r in enumerate(RATERS):
            print(f"  {NAME[r]:18}" + "".join(f"{mat[i, j]*100:10.1f}" for j in range(len(RATERS))))
        for h in HUMANS:
            i = RATERS.index(h)
            order = sorted((j for j in range(len(RATERS)) if j != i), key=lambda j: -mat[i, j])
            print(f"  closest to {NAME[h]}: " + ", ".join(f"{NAME[RATERS[j]]} {mat[i, j]*100:.1f}"
                                                         for j in order[:4]))
    fam = defaultdict(list)
    for a, b in itertools.combinations(MODEL_ORDER, 2):
        key = ("commercial-commercial" if a in COMMERCIAL and b in COMMERCIAL else
               "open-open" if a not in COMMERCIAL and b not in COMMERCIAL else "commercial-open")
        fam[key].append(statistics.mean(AG[d][(a, b)].mean() for d in CODED))
    print("  model families (all clips):", {k: round(statistics.mean(v) * 100, 1) for k, v in fam.items()})

    # ---------------------------------------------- 3. which annotator do the models side with
    SIDE = {}
    print("\n=== 3. On definite A-B disagreements, which annotator do the models side with? ===")
    for d in DIMS:
        cl = [ids[i] for i in definite[d] if V["A"][ids[i]][d] != V["B"][ids[i]][d]]
        c = Counter()
        for v in cl:
            for m in MODEL_ORDER:
                x = V[m][v][d]
                sa, sb = agree(x, V["A"][v][d], d), agree(x, V["B"][v][d], d)
                c["A" if sa > sb else "B" if sb > sa else "neither"] += 1
        tot = sum(c.values()) or 1
        SIDE[d] = dict(clips=len(cl), A=c["A"] / tot, B=c["B"] / tot, neither=c["neither"] / tot)
        print(f"  {d:22} clips {len(cl):3d}   closer to A {c['A']/tot*100:5.1f}%   "
              f"closer to B {c['B']/tot*100:5.1f}%   neither {c['neither']/tot*100:5.1f}%")

    # ---------------------------------------------- 4. model majority as a third rater
    def majority(v, d):
        votes = [V[m][v][d] for m in MODEL_ORDER]
        if d in MULTI_DIMS:
            c = Counter(x for s in votes for x in s)
            return {l for l, k in c.items() if k >= 4}
        lab, k = Counter(votes).most_common(1)[0]
        return lab if k >= 4 else "<no majority>"
    MAJ = {}
    print("\n=== 4. Model majority (4 of 7) as a third rater ===")
    for d in DIMS:
        out = {}
        for cs, idx in (("all", range(n)), ("definite", definite[d])):
            sub = [ids[i] for i in idx]
            out[cs] = dict(
                AB=statistics.mean(agree(V["A"][v][d], V["B"][v][d], d) for v in sub),
                MA=statistics.mean(agree(majority(v, d), V["A"][v][d], d) for v in sub),
                MB=statistics.mean(agree(majority(v, d), V["B"][v][d], d) for v in sub),
                none=sum(majority(v, d) in ("<no majority>",) for v in sub) / len(sub))
        MAJ[d] = out
        a, b = out["all"], out["definite"]
        print(f"  {d:22} all: A-B {a['AB']*100:5.1f}  maj-A {a['MA']*100:5.1f}  maj-B {a['MB']*100:5.1f}"
              f"   definite: A-B {b['AB']*100:5.1f}  maj-A {b['MA']*100:5.1f}  maj-B {b['MB']*100:5.1f}"
              f"   no majority {a['none']*100:4.1f}%")

    # ---------------------------------------------- 5. rater behaviour: unclear, labels per clip, top label
    BEH = {}
    print("\n=== 5. Rater behaviour ===")
    for d in DIMS:
        for r in RATERS:
            vals = [V[r][v][d] for v in ids]
            unc = sum(is_unclear(x, d) for x in vals) / n
            if d in MULTI_DIMS:
                lpc = statistics.mean(len(x - {"none", "unclear"}) for x in vals)
                top = Counter(l for x in vals for l in x).most_common(1)[0]
                topshare = top[1] / n
            else:
                lpc = NAN
                top = Counter(vals).most_common(1)[0]; topshare = top[1] / n
            BEH[(d, r)] = dict(unclear=unc, lpc=lpc, top=top[0], topshare=topshare)
    print("  'unclear' share by rater:")
    print("  " + " " * 22 + "".join(f"{NAME[r][:8]:>9}" for r in RATERS))
    for d in DIMS:
        print(f"  {d:22}" + "".join(f"{BEH[(d, r)]['unclear']*100:9.1f}" for r in RATERS))
    print("  substantive labels per clip (multi-label):")
    for d in MULTI_DIMS:
        print(f"  {d:22}" + "".join(f"{BEH[(d, r)]['lpc']:9.2f}" for r in RATERS))

    # ---------------------------------------------- 6. per-label kappa, multi-label
    LAB = {}
    print("\n=== 6. Per-label kappa by pair kind (all clips) ===")
    for d in MULTI_DIMS:
        print(f"  {d}")
        for lab in labels[d]:
            kk = defaultdict(list)
            for r, s in PAIRS:
                k, _ = two_rater(["y" if lab in V[r][v][d] else "n" for v in ids],
                                 ["y" if lab in V[s][v][d] else "n" for v in ids])
                kk[pair_kind(r, s)].append(k)
            prev = {r: sum(lab in V[r][v][d] for v in ids) for r in RATERS}
            LAB[(d, lab)] = dict({k: nanmean(kk[k]) for k in KINDS},
                                 prevA=prev["A"], prevB=prev["B"],
                                 prevM=statistics.mean(prev[m] for m in MODEL_ORDER))
            L = LAB[(d, lab)]
            print(f"    {lab:32} H-H {f2(L['human-human']):>5}  H-M {f2(L['human-model']):>5}  "
                  f"M-M {f2(L['model-model']):>5}   clips A {L['prevA']:3d} B {L['prevB']:3d} "
                  f"models {L['prevM']:5.1f}")

    # ---------------------------------------------- 7. top confusions, single-value
    CONF = {}
    print("\n=== 7. Most frequent disagreements, single-value dimensions (all clips) ===")
    for d in SINGLE_DIMS + DERIVED:
        out = {}
        for k in KINDS:
            c = Counter()
            for r, s in PAIRS:
                if pair_kind(r, s) != k:
                    continue
                for v in ids:
                    x, y = V[r][v][d], V[s][v][d]
                    if x != y:
                        c[tuple(sorted((x, y)))] += 1
            npairs = sum(1 for p in PAIRS if pair_kind(*p) == k)
            tot = sum(c.values())
            out[k] = [(a, b, cnt / tot if tot else 0) for (a, b), cnt in c.most_common(3)]
        CONF[d] = out
        print(f"  {d}")
        for k in KINDS:
            print(f"    {k:12} " + "; ".join(f"{a} vs {b} {s*100:.0f}%" for a, b, s in out[k]))

    # ---------------------------------------------- 8. clip difficulty shared by humans and models
    DIFF = {}
    print("\n=== 8. Model-model agreement where the annotators agree vs disagree (definite clips) ===")
    for d in DIMS:
        idx = np.array(definite[d])
        hh = AG[d][("A", "B")][idx]
        mm = np.mean([AG[d][p][idx] for p in PAIRS if pair_kind(*p) == "model-model"], axis=0)
        hm = np.mean([AG[d][p][idx] for p in PAIRS if pair_kind(*p) == "human-model"], axis=0)
        same = hh == 1.0
        DIFF[d] = dict(n_agree=int(same.sum()), n_dis=int((~same).sum()),
                       mm_agree=float(mm[same].mean()) if same.any() else NAN,
                       mm_dis=float(mm[~same].mean()) if (~same).any() else NAN,
                       hm_agree=float(hm[same].mean()) if same.any() else NAN,
                       hm_dis=float(hm[~same].mean()) if (~same).any() else NAN)
        x = DIFF[d]
        print(f"  {d:22} humans agree n={x['n_agree']:3d}: M-M {x['mm_agree']*100:5.1f}  H-M {x['hm_agree']*100:5.1f}"
              f"   humans differ n={x['n_dis']:3d}: M-M {x['mm_dis']*100:5.1f}  H-M {x['hm_dis']*100:5.1f}")
    per_clip_hh = np.mean([AG[d][("A", "B")] for d in CODED], axis=0)
    per_clip_mm = np.mean([np.mean([AG[d][p] for p in PAIRS if pair_kind(*p) == "model-model"], axis=0)
                           for d in CODED], axis=0)
    from scipy.stats import spearmanr
    rho, pv = spearmanr(per_clip_hh, per_clip_mm)
    print(f"  clip level, 15 coded dimensions: Spearman rho(H-H, M-M) = {rho:.2f} (p = {pv:.2g})")

    # ---------------------------------------------- 9. rank correlations (not agreement measures)
    from scipy.stats import spearmanr, pearsonr
    from analysis_common import conf_level
    print("\n=== 9. Correlations ===")
    CORR = {}
    for cs in ("all", "definite"):
        hh = [SUM[(d, cs)]["human-human"] for d in DIMS]
        hm = [SUM[(d, cs)]["human-model"] for d in DIMS]
        CORR[cs] = (spearmanr(hh, hm), pearsonr(hh, hm))
        (rho, p), (r, pr) = CORR[cs]
        print(f"  {cs:9} across {len(DIMS)} dimensions, annotator agreement vs model-annotator agreement: "
              f"Spearman {rho:.2f} (p={p:.1e}), Pearson {r:.2f} (p={pr:.1e})")
    A_rows, B_rows = load_human(), {v: with_derived(r) for v, r in load_b().items()}
    M_rows = {m: load_rows(EXP, m) for m in MODEL_ORDER}
    cA = {v: conf_level(A_rows[v]["your_confidence"]) for v in ids}
    cB = {v: conf_level(B_rows[v]["your_confidence"]) for v in ids}
    vs = [v for v in ids if cA[v] and cB[v]]
    rho, p = spearmanr([cA[v] for v in vs], [cB[v] for v in vs])
    print(f"  confidence, Annotator A vs Annotator B: Spearman {rho:.2f} (p={p:.1e}, n={len(vs)})")
    conf_pairs = []
    for m in MODEL_ORDER:
        cm = {v: conf_level(M_rows[m][v].get("your_confidence")) for v in ids}
        for h, ch in (("A", cA), ("B", cB)):
            vv = [v for v in ids if ch[v] and cm[v]]
            rho, p = spearmanr([ch[v] for v in vv], [cm[v] for v in vv])
            conf_pairs.append((m, h, rho, p, len(vv)))
            print(f"    {DISPLAY[m]:18} vs {h}: Spearman {rho:+.2f} (p={p:.3f}, n={len(vv)})")
    print(f"  model-annotator confidence correlations range {min(c[2] for c in conf_pairs):+.2f} to "
          f"{max(c[2] for c in conf_pairs):+.2f}; p >= 0.05 for {sum(c[3] >= 0.05 for c in conf_pairs)} of {len(conf_pairs)} pairs")

    if args.figs:
        import pickle
        import rater_patterns_figs as F
        R = dict(SUM=SUM, SIM=SIM, SIDE=SIDE, MAJ=MAJ, BEH=BEH, LAB=LAB,
                 DIFF=DIFF, labels=labels, RATERS=RATERS, NAME=NAME,
                 per_clip=(per_clip_hh, per_clip_mm, rho), DIMS=DIMS,
                 MULTI=MULTI_DIMS, SINGLE_PLUS=SINGLE_DIMS + DERIVED)
        F.draw_all(FIGS, R, V, ids)
        with open(EXP / "rater_patterns_R.pkl", "wb") as fh:      # read by manuscript_figs.py
            pickle.dump(R, fh)
    if args.sync:
        import rater_patterns_tables as TB
        T = TB.build(dict(SUM=SUM, SIM=SIM, SIDE=SIDE, MAJ=MAJ, BEH=BEH, LAB=LAB, CONF=CONF,
                          DIFF=DIFF, labels=labels, RATERS=RATERS, NAME=NAME, fam=fam, rho=rho))
        found, missing, unplaced = sync(Path(args.sync), T)
        print(f"Synced {len(found)} asset block(s) into {Path(args.sync).name}")
        if unplaced:
            print("   generated but unplaced:", ", ".join(sorted(unplaced)))
        if args.docx:
            import subprocess
            src = Path(args.sync).resolve()
            out = REPO / "paper" / (src.stem + ".docx")
            subprocess.run(["pandoc", src.name, "--resource-path=.:..",
                            "--reference-doc=reference.docx", "-o", str(out)], cwd=src.parent, check=True)
            print(f"Built {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
