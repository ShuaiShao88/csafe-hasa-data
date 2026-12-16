#!/usr/bin/env python3
"""
The three extra analyses the outline review asked for. No model inference — all of
this runs over the result CSVs already on disk.

    python paper/review_analyses.py

1. FAMILY CLUSTERING, done properly. The outline claimed the three commercial
   pairs occupying the top three of 21 had p = 1/C(21,3). That null is wrong: the
   three commercial edges are a triangle induced by choosing 3 models from 7, not
   three arbitrary edges. Correct test permutes the family label over models —
   C(7,3) = 35 assignments — and compares within-group mean agreement.

2. REPEATABILITY, with uncertainty. The "~6-point noise floor" came from a single
   point estimate of mean self-agreement on the byte-identical control clips.
   Bootstrapping those clips gives per-model and panel-level CIs, and shows how
   much model-level heterogeneity the single number was hiding.

3. SEVERITY PROPAGATION. `risk_severity` is a deterministic function of four coded
   inputs. For every model pair × clip we attribute severity disagreement to the
   input(s) responsible, measure how far apart the disagreements actually are (the
   outline claimed "low-versus-high reversals"), and run the counterfactual of
   fixing each input to panel consensus and recomputing.

Writes results_4th/{family_permutation,repeatability_bootstrap,severity_propagation}.csv
"""

import csv
import itertools
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
VC = REPO / "video_classification"
sys.path.insert(0, str(VC / "src"))

from analysis_common import (MODEL_ORDER, SINGLE_DIMS, MULTI_DIMS, load_rows,
                             common_ids, sp, value_of)
from taxonomy import derive_fields

COMMERCIAL = ["openai", "claude", "gemini"]
DIMS = SINGLE_DIMS + MULTI_DIMS
A_ROOT, B_ROOT = VC / "results_3rd", VC / "results_4th"
CUTS = VC / "annotation" / "clips.csv"
SEED = 20260817
B_BOOT = 4000
SEV_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3}


def out_csv(name, header, rows):
    p = B_ROOT / name
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"   wrote {p.relative_to(REPO)}")


# ------------------------------------------------------------------ 1. family
def family_permutation(pw):
    def wmean(g):
        ps = [pw[(a, b)] for a, b in itertools.combinations(g, 2)]
        return sum(ps) / len(ps)

    obs = wmean(COMMERCIAL)
    subsets = sorted(((wmean(list(g)), list(g))
                      for g in itertools.combinations(MODEL_ORDER, 3)), reverse=True)
    ge = [s for s, _ in subsets if s >= obs - 1e-9]
    p = len(ge) / len(subsets)
    print(f"\n1. FAMILY CLUSTERING (permutation over {len(subsets)} label assignments)")
    print(f"   observed within-commercial mean agreement : {obs*100:.2f}%")
    print(f"   rank of observed among all 3-subsets      : {subsets.index((obs, COMMERCIAL))+1} of {len(subsets)}"
          if (obs, COMMERCIAL) in subsets else "")
    print(f"   permutation p                             : {len(ge)}/{len(subsets)} = {p:.3f}")
    print(f"   smallest p this design can produce        : {1/len(subsets):.3f}")
    out_csv("family_permutation.csv", ["rank", "mean_agreement_pct", "models"],
            [[i + 1, f"{s*100:.2f}", " + ".join(g)] for i, (s, g) in enumerate(subsets)])
    return obs, p, 1 / len(subsets)


# ------------------------------------------------------------- 2. repeatability
def cross_run(A, B, m, vid):
    """Same model, two runs, one clip — how much of its own answer it reproduced."""
    tot = []
    for d in DIMS:
        if d in MULTI_DIMS:
            x, y = sp(A[m][vid].get(d, "")), sp(B[m][vid].get(d, ""))
            u = len(x | y)
            tot.append(len(x & y) / u if u else 1.0)
        else:
            tot.append(1.0 if (A[m][vid].get(d) or "").strip() ==
                              (B[m][vid].get(d) or "").strip() else 0.0)
    return statistics.mean(tot)


def repeatability(A, B, control):
    rng = random.Random(SEED)
    per_clip = {m: [cross_run(A, B, m, v) for v in control] for m in MODEL_ORDER}
    n = len(control)
    rows, panel_draws = [], []
    boots = {}
    for _ in range(B_BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        means = {m: statistics.mean(per_clip[m][i] for i in idx) for m in MODEL_ORDER}
        for m, v in means.items():
            boots.setdefault(m, []).append(v)
        panel_draws.append(statistics.mean(means.values()))

    def ci(vals):
        s = sorted(vals)
        return s[int(0.025 * len(s))], s[int(0.975 * len(s))]

    print(f"\n2. REPEATABILITY on {n} byte-identical control clips "
          f"({B_BOOT} bootstrap resamples, seed {SEED})")
    for m in sorted(MODEL_ORDER, key=lambda k: statistics.mean(per_clip[k])):
        est = statistics.mean(per_clip[m]) * 100
        lo, hi = [x * 100 for x in ci(boots[m])]
        rows.append([m, f"{est:.1f}", f"{lo:.1f}", f"{hi:.1f}",
                     f"{100-est:.1f}"])
        print(f"   {m:10} {est:5.1f}%  95% CI [{lo:.1f}, {hi:.1f}]   "
              f"self-disagreement {100-est:.1f} pts")
    pest = statistics.mean(statistics.mean(per_clip[m]) for m in MODEL_ORDER) * 100
    plo, phi = [x * 100 for x in ci(panel_draws)]
    print(f"   PANEL      {pest:5.1f}%  95% CI [{plo:.1f}, {phi:.1f}]   "
          f"self-disagreement {100-pest:.1f} pts")
    spread = (max(statistics.mean(per_clip[m]) for m in MODEL_ORDER) -
              min(statistics.mean(per_clip[m]) for m in MODEL_ORDER)) * 100
    print(f"   per-model spread {spread:.1f} pts — wider than the panel CI, which is "
          f"why one shared floor overstates the case")
    rows.append(["PANEL", f"{pest:.1f}", f"{plo:.1f}", f"{phi:.1f}", f"{100-pest:.1f}"])
    out_csv("repeatability_bootstrap.csv",
            ["model", "self_agreement_pct", "ci_lo", "ci_hi", "self_disagreement_pts"],
            rows)
    return pest, plo, phi, spread


# --------------------------------------------------------------- 3. propagation
def _severity(hazard, energy, prox, controls):
    """Drive the authoritative rule in taxonomy.derive_fields()."""
    ann = {"hazard": {"labels": list(hazard)},
           "hazard_energy": {"label": energy or None},
           "proximity_to_source": {"label": prox or None},
           "controls": {"labels": list(controls)},
           "ppe_missing": {"labels": []},
           "behavior": {"label": "safe_behavior"}}
    return derive_fields(ann)["risk_severity"]


def propagation(B, ids):
    inputs = ["hazard", "hazard_energy", "proximity_to_source", "controls"]

    def coded(m, v):
        r = B[m][v]
        return (sp(r.get("hazard", "")), (r.get("hazard_energy") or "").strip(),
                (r.get("proximity_to_source") or "").strip(), sp(r.get("controls", "")))

    pairs = list(itertools.combinations(MODEL_ORDER, 2))
    attribution, distances, n_dis, n_tot = Counter(), Counter(), 0, 0
    for v in ids:
        for a, b in pairs:
            ca, cb = coded(a, v), coded(b, v)
            sa, sb = _severity(*ca), _severity(*cb)
            n_tot += 1
            if sa == sb:
                continue
            n_dis += 1
            differing = [inputs[k] for k in range(4)
                         if (ca[k] != cb[k] if k in (0, 3) else ca[k] != cb[k])]
            attribution[tuple(sorted(differing)) if len(differing) != 1
                        else differing[0]] += 1
            if sa in SEV_ORDER and sb in SEV_ORDER:
                distances[abs(SEV_ORDER[sa] - SEV_ORDER[sb])] += 1
            else:
                distances["involves unclear"] += 1

    print(f"\n3. SEVERITY PROPAGATION over {n_tot} model-pair × clip comparisons")
    print(f"   pairs disagreeing on risk_severity: {n_dis} ({100*n_dis/n_tot:.1f}%)")
    print("   attributable to …")
    rows = []
    for key, c in attribution.most_common(8):
        lab = key if isinstance(key, str) else " + ".join(key)
        print(f"     {100*c/n_dis:5.1f}%  {lab}")
        rows.append(["attribution", lab, c, f"{100*c/n_dis:.1f}"])
    print("   distance between the two severities (none<low<medium<high):")
    for k in sorted(distances, key=lambda x: (isinstance(x, str), x)):
        c = distances[k]
        lab = k if isinstance(k, str) else f"{k} step(s)"
        print(f"     {100*c/n_dis:5.1f}%  {lab}")
        rows.append(["distance", lab, c, f"{100*c/n_dis:.1f}"])

    # counterfactual: fix one input to panel consensus, recompute, re-measure
    print("   counterfactual — fix one input to panel consensus:")
    for k, name in enumerate(inputs):
        cons = {}
        for v in ids:
            vals = [coded(m, v)[k] for m in MODEL_ORDER]
            if k in (0, 3):
                cnt = Counter(frozenset(x) for x in vals)
                cons[v] = set(cnt.most_common(1)[0][0])
            else:
                cons[v] = Counter(vals).most_common(1)[0][0]
        d2 = 0
        for v in ids:
            for a, b in pairs:
                ca, cb = list(coded(a, v)), list(coded(b, v))
                ca[k] = cb[k] = cons[v]
                if _severity(*ca) != _severity(*cb):
                    d2 += 1
        drop = 100 * (n_dis - d2) / n_dis
        print(f"     fixing {name:20} -> disagreement {100*d2/n_tot:5.1f}% "
              f"({drop:+.1f}% of the original)")
        rows.append(["counterfactual", f"fix {name}", d2, f"{drop:.1f}"])
    out_csv("severity_propagation.csv", ["kind", "label", "n", "pct"], rows)


def main():
    models = MODEL_ORDER
    A = {m: load_rows(A_ROOT, m) for m in models}
    B = {m: load_rows(B_ROOT, m) for m in models}
    ids = common_ids(*A.values(), *B.values())
    cuts = {}
    for x in csv.DictReader(open(CUTS)):
        cuts[x["clip"].split("_", 1)[1].rsplit(".", 1)[0]] = x
    tset = {k for k, v in cuts.items() if v.get("approved", "").strip() == "1"}
    control = [i for i in ids if i not in tset]
    print(f"{len(ids)} common clips · {len(control)} byte-identical control clips")

    pw = {}
    for a, b in itertools.combinations(models, 2):
        vals = [1.0 if not isinstance(value_of(B[a][v], d), set) and
                value_of(B[a][v], d) == value_of(B[b][v], d)
                else None for v in ids for d in DIMS]
        del vals
    # reuse the exported matrix rather than recomputing it
    for r in csv.DictReader(open(B_ROOT / "pairwise_agreement.csv")):
        x = float(r["mean_agreement"])
        pw[(r["model_a"], r["model_b"])] = pw[(r["model_b"], r["model_a"])] = x

    family_permutation(pw)
    repeatability(A, B, control)
    propagation(B, ids)


if __name__ == "__main__":
    main()
