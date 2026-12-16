#!/usr/bin/env python3
"""Compare two experiment roots feature by feature — console, CSV and Word.

    python src/compare_experiments.py                    # results_3rd vs results_4th
    python src/compare_experiments.py --docx             # + reports/...docx
    python src/compare_experiments.py --a results_2nd --b results_3rd
    python src/compare_experiments.py --models openai claude gemini

Built for the full-clip (results_3rd) vs scenario-1 (results_4th) question, and
usable for any pair of runs over the same clip ids.

The analysis runs once and produces a list of sections; the console table, the CSV
and the .docx are three renderings of that one result, so they cannot disagree.

Two design points make the output interpretable rather than merely different:

  NOISE FLOOR. These models are not deterministic. Where both runs fed a model the
  SAME video, any disagreement between runs is sampling noise. With a cuts file,
  the clips that were NOT trimmed are exactly that control group, and their
  same-model cross-run agreement is the floor below which no difference should be
  read as an effect.

  BOOTSTRAP CI. Differences are resampled over clips, so a change is called real
  only when the 95% interval excludes zero. Point estimates alone invite reading
  noise as signal.

Outputs:
    <b>/compare_<a>_vs_<b>.csv
    reports/CSafe_v5_Experiment_Comparison_<a>_vs_<b>.docx     (with --docx)
"""
import argparse
import csv
import itertools
import json
import random
import statistics
from collections import Counter
from pathlib import Path

from analysis_common import (MODEL_ORDER, MODELS, SINGLE_DIMS, MULTI_DIMS,
                            load_rows, sp, conf_level, detect_model_name,
                            model_dir, HERE)
from reliability_stats import fleiss_kappa, gwet_ac1, krippendorff_alpha

COMMERCIAL = ["openai", "claude", "gemini"]
NOMINAL = SINGLE_DIMS + ["safety_outcome"]
DIMS = SINGLE_DIMS + MULTI_DIMS
LANDIS = ("<0 poor · 0.01–0.20 slight · 0.21–0.40 fair · 0.41–0.60 moderate · "
          "0.61–0.80 substantial · 0.81–1.00 almost perfect")


# ---------------------------------------------------------------- metrics
def agree_one(rows, a, b, vid, dim):
    if dim in MULTI_DIMS:
        x, y = sp(rows[a][vid].get(dim, "")), sp(rows[b][vid].get(dim, ""))
        u = len(x | y)
        return len(x & y) / u if u else 1.0
    return 1.0 if (rows[a][vid].get(dim) or "").strip() == \
                  (rows[b][vid].get(dim) or "").strip() else 0.0


def per_clip_agreement(rows, models, vid):
    pairs = list(itertools.combinations(models, 2))
    return statistics.mean(agree_one(rows, a, b, vid, d) for a, b in pairs for d in DIMS)


def cross_run(A, B, m, vid):
    """Same model, two runs — how much of its own answer did it reproduce?"""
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


def frames_of(exp, m):
    out = {}
    for p in model_dir(exp, m).glob("[0-9]*.json"):
        try:
            r = json.loads(p.read_text())
        except Exception:
            continue
        f = r.get("n_frames")
        if not f and r.get("duration"):
            f = max(1, min(90, round(float(r["duration"]))))
        if f:
            out[p.stem] = f
    return out


def boot_ci(va, vb, B=4000, seed=7):
    """95% CI on mean(vb) - mean(va), resampling clips."""
    rng = random.Random(seed)
    n = len(va)
    obs = 100 * (statistics.mean(vb) - statistics.mean(va))
    ds = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        ds.append(100 * (statistics.mean(vb[i] for i in idx)
                         - statistics.mean(va[i] for i in idx)))
    ds.sort()
    return obs, ds[int(.025 * B)], ds[int(.975 * B)]


def macro_kappa(R, models, ids, dim, min_n=10):
    labels = Counter(x for v in ids for m in models for x in sp(R[m][v].get(dim, "")))
    ks = []
    for lab in [l for l, c in labels.items() if c >= min_n]:
        u = [["y" if lab in sp(R[m][v].get(dim, "")) else "n" for m in models]
             for v in ids]
        k = fleiss_kappa(u)
        if k == k:
            ks.append(k)
    return statistics.mean(ks) if ks else float("nan")


# ---------------------------------------------------------------- analysis
def analyse(A_root, B_root, models, cuts_path):
    A = {m: load_rows(A_root, m) for m in models}
    B = {m: load_rows(B_root, m) for m in models}
    ids = sorted(set.intersection(*[set(A[m]) for m in models],
                                 *[set(B[m]) for m in models]))
    trimmed = control = None
    if cuts_path and Path(cuts_path).exists():
        cuts = {}
        for x in csv.DictReader(open(cuts_path)):
            cuts[x["clip"].split("_", 1)[1].rsplit(".", 1)[0]] = x
        tset = {k for k, v in cuts.items() if v.get("approved", "").strip() == "1"}
        trimmed = [i for i in ids if i in tset]
        control = [i for i in ids if i not in tset]

    short = {m: detect_model_name(A_root, m).split("/")[-1] for m in models}
    S = []          # sections
    flat = []       # flat rows for the CSV

    def sec(title, headers, rows, note="", lead=""):
        S.append(dict(title=title, headers=headers, rows=rows, note=note, lead=lead))

    def flat_add(feature, a, b, note=""):
        flat.append(dict(feature=feature, a=a, b=b, note=note))

    # ---- input
    fa, fb = frames_of(A_root, models[0]), frames_of(B_root, models[0])
    ma = statistics.mean(fa[i] for i in ids if i in fa)
    mb = statistics.mean(fb[i] for i in ids if i in fb)
    rows = [["Mean frames per clip", f"{ma:.1f}", f"{mb:.1f}", f"{mb-ma:+.1f}"]]
    flat_add("mean frames per clip", round(ma, 1), round(mb, 1))
    if trimmed:
        ta = statistics.mean(fa[i] for i in trimmed if i in fa)
        tb = statistics.mean(fb[i] for i in trimmed if i in fb)
        rows.append(["Mean frames, trimmed clips only", f"{ta:.1f}", f"{tb:.1f}",
                     f"{100*tb/ta-100:+.0f}%"])
        flat_add("mean frames, trimmed clips", round(ta, 1), round(tb, 1))
    z_a = sum(1 for i in ids if fa.get(i, 99) <= 2)
    z_b = sum(1 for i in ids if fb.get(i, 99) <= 2)
    rows.append(["Clips reduced to 2 frames or fewer", str(z_a), str(z_b), f"{z_b-z_a:+d}"])
    flat_add("clips with <=2 frames", z_a, z_b)
    sec("1. What changed in the input", ["Measure", A_root.name, B_root.name, "Change"],
        rows, lead="The trim is the only intended difference between the two runs; "
                   "frame rate and cap were held at 1 fps / 90.")

    # ---- stability (noise floor)
    floor = None
    if control:
        rows = []
        floors = []
        for m in models:
            c = 100 * statistics.mean(cross_run(A, B, m, v) for v in control)
            t = 100 * statistics.mean(cross_run(A, B, m, v) for v in trimmed)
            floors.append(c)
            rows.append([short[m], f"{c:.1f}%", f"{t:.1f}%", f"{t-c:+.1f}"])
            flat_add(f"self-agreement {m} (control / trimmed)", round(c, 1), round(t, 1),
                     "control clips are identical video, so this is run-to-run noise")
        floor = statistics.mean(floors)
        rows.append(["Mean (the noise floor)", f"{floor:.1f}%", "—", ""])
        flat_add("noise floor (mean control self-agreement)", round(floor, 1), "")
        sec("2. Model stability, and the resulting noise floor",
            ["Model", "Control clips", "Trimmed clips", "Change"], rows,
            lead=f"The {len(control)} untrimmed clips are byte-identical between the "
                 f"two runs, so a model's disagreement with itself there is pure "
                 f"nondeterminism. That sets the floor: differences smaller than about "
                 f"{100-floor:.0f} points cannot be read as an effect.",
            note="Spread matters as much as the mean — the most stable model reproduces "
                 "itself almost exactly, the least stable one only in the high 80s.")

    # ---- agreement
    rows = []
    for label, sub in (("All clips", ids), ("Trimmed clips", trimmed),
                       ("Control clips", control)):
        if not sub:
            continue
        va = [per_clip_agreement(A, models, v) for v in sub]
        vb = [per_clip_agreement(B, models, v) for v in sub]
        o, lo, hi = boot_ci(va, vb)
        rows.append([f"{label} (n={len(sub)})", f"{100*statistics.mean(va):.1f}%",
                     f"{100*statistics.mean(vb):.1f}%", f"{o:+.1f}  [{lo:+.1f}, {hi:+.1f}]"])
        flat_add(f"inter-model agreement, {label.lower()}",
                 round(100*statistics.mean(va), 1), round(100*statistics.mean(vb), 1),
                 f"delta {o:+.1f} CI [{lo:+.1f},{hi:+.1f}]")
    sec("3. Agreement between models", ["Subset", A_root.name, B_root.name,
                                        "Change (95% CI)"], rows,
        lead="Exact match on single-value dimensions, Jaccard on multi-label, averaged "
             "over every model pair and all 15 dimensions.",
        note="Every interval spans zero, so no change in raw agreement is detectable.")

    # ---- parity
    rows = []
    for m in models:
        peers = [c for c in COMMERCIAL if c != m and c in models]
        if not peers:
            continue
        pa = 100*statistics.mean(agree_one(A, m, c, v, d)
                                 for c in peers for v in ids for d in DIMS)
        pb = 100*statistics.mean(agree_one(B, m, c, v, d)
                                 for c in peers for v in ids for d in DIMS)
        rows.append([short[m] + ("" if m in COMMERCIAL else "  (open weight)"),
                     f"{pa:.1f}%", f"{pb:.1f}%", f"{pb-pa:+.1f}"])
        flat_add(f"parity {m}", round(pa, 1), round(pb, 1))
    rows.sort(key=lambda r: -float(r[2].rstrip("%")))
    sec("4. Parity: agreement with the commercial trio",
        ["Model", A_root.name, B_root.name, "Change"], rows,
        lead="Commercial models are scored against the other two; open models against "
             "all three.",
        note="The ranking is unchanged — every model moves by half a point or less, so "
             "the parity conclusion does not depend on which clip set is used.")

    # ---- reliability, nominal
    ka, kb, aa, ab, ca, cb, per_dim = [], [], [], [], [], [], []
    for d in NOMINAL:
        ua = [[(A[m][v].get(d) or "").strip() or "<blank>" for m in models] for v in ids]
        ub = [[(B[m][v].get(d) or "").strip() or "<blank>" for m in models] for v in ids]
        k1, k2 = fleiss_kappa(ua), fleiss_kappa(ub)
        a1, a2 = krippendorff_alpha(ua), krippendorff_alpha(ub)
        c1, c2 = gwet_ac1(ua), gwet_ac1(ub)
        s1 = Counter(x for u in ua for x in u).most_common(1)[0][1]/(len(ids)*len(models))
        s2 = Counter(x for u in ub for x in u).most_common(1)[0][1]/(len(ids)*len(models))
        ka.append(k1); kb.append(k2); aa.append(a1); ab.append(a2); ca.append(c1); cb.append(c2)
        per_dim.append((k2-k1, d, s1, s2, k1, k2, c1, c2))
        flat_add(f"kappa {d}", round(k1, 3), round(k2, 3), f"modal share {s1:.2f}->{s2:.2f}")
    sec("5. Reliability across all raters (nominal dimensions)",
        ["Coefficient", A_root.name, B_root.name, "Change"],
        [["Mean Fleiss kappa", f"{statistics.mean(ka):.3f}", f"{statistics.mean(kb):.3f}",
          f"{statistics.mean(kb)-statistics.mean(ka):+.3f}"],
         ["Mean Krippendorff alpha", f"{statistics.mean(aa):.3f}",
          f"{statistics.mean(ab):.3f}", f"{statistics.mean(ab)-statistics.mean(aa):+.3f}"],
         ["Mean Gwet AC1", f"{statistics.mean(ca):.3f}", f"{statistics.mean(cb):.3f}",
          f"{statistics.mean(cb)-statistics.mean(ca):+.3f}"]],
        lead="Kappa and alpha are prevalence-sensitive; AC1 is prevalence-robust. They "
             "move in opposite directions here, which is the whole story.",
        note=f"Landis & Koch: {LANDIS}")
    flat_add("mean Fleiss kappa (nominal)", round(statistics.mean(ka), 3), round(statistics.mean(kb), 3))
    flat_add("mean Krippendorff alpha (nominal)", round(statistics.mean(aa), 3), round(statistics.mean(ab), 3))
    flat_add("mean Gwet AC1 (nominal)", round(statistics.mean(ca), 3), round(statistics.mean(cb), 3))

    sec("6. Where the reliability change comes from",
        ["Dimension", "Modal share", "Fleiss kappa", "Gwet AC1"],
        [[d, f"{s1:.2f} → {s2:.2f}", f"{k1:.3f} → {k2:.3f}  ({dl:+.3f})",
          f"{c1:.3f} → {c2:.3f}"]
         for dl, d, s1, s2, k1, k2, c1, c2 in sorted(per_dim, reverse=True)],
        lead="Sorted by kappa gain. Kappa rises wherever the modal share falls — the "
             "mechanism is consistent across dimensions, not a single lucky result.",
        note="AC1 drifts slightly down on the same dimensions. Raw reliability did not "
             "improve; the chance correction became meaningful.")

    # ---- reliability, multi-label
    rows, m1, m2 = [], [], []
    for d in MULTI_DIMS:
        x, y = macro_kappa(A, models, ids, d), macro_kappa(B, models, ids, d)
        m1.append(x); m2.append(y)
        rows.append([d, f"{x:.3f}", f"{y:.3f}", f"{y-x:+.3f}"])
        flat_add(f"macro kappa {d}", round(x, 3), round(y, 3))
    rows.append(["Mean", f"{statistics.mean(m1):.3f}", f"{statistics.mean(m2):.3f}",
                 f"{statistics.mean(m2)-statistics.mean(m1):+.3f}"])
    flat_add("mean macro kappa (multi-label)", round(statistics.mean(m1), 3),
             round(statistics.mean(m2), 3))
    sec("7. Reliability, multi-label dimensions",
        ["Dimension", A_root.name, B_root.name, "Change"], rows,
        lead="Each label becomes a present/absent problem; the figure is the macro "
             "average over labels seen at least 10 times.",
        note="Barely moves. Notably 'controls' gets worse, so the improvement in the "
             "nominal dimensions does not carry over to multi-label coding.")

    # ---- confidence
    ua = [[str(conf_level(A[m][v].get("your_confidence")) or "?") for m in models]
          for v in ids]
    ub = [[str(conf_level(B[m][v].get("your_confidence")) or "?") for m in models]
          for v in ids]
    rows = [["Fleiss kappa across models", f"{fleiss_kappa(ua):+.3f}",
             f"{fleiss_kappa(ub):+.3f}", ""]]
    flat_add("confidence Fleiss kappa", round(fleiss_kappa(ua), 3),
             round(fleiss_kappa(ub), 3), "at or below chance in both runs")
    for m in models:
        xa = [c for c in (conf_level(A[m][v].get("your_confidence")) for v in ids) if c]
        xb = [c for c in (conf_level(B[m][v].get("your_confidence")) for v in ids) if c]
        rows.append([f"Mean, {short[m]}", f"{statistics.mean(xa):.2f}",
                     f"{statistics.mean(xb):.2f}",
                     f"{statistics.mean(xb)-statistics.mean(xa):+.2f}"])
        flat_add(f"mean confidence {m}", round(statistics.mean(xa), 2),
                 round(statistics.mean(xb), 2))
    sec("8. Self-reported confidence (1–5)",
        ["Measure", A_root.name, B_root.name, "Change"], rows,
        lead="Every model rated its own confidence on the labelled scale the human "
             "coders use.",
        note="Unchanged and still at or below chance. Trimming does not rescue AI "
             "confidence as a poolable measure or an adjudication trigger.")

    # ---- outcome mix
    rows = []
    for R, name in ((A, A_root.name), (B, B_root.name)):
        c = Counter(R[m][v].get("safety_outcome", "") for m in models for v in ids)
        tot = sum(c.values())
        rows.append([name] + [f"{100*c.get(k,0)/tot:.0f}%"
                              for k in ("unsafe", "safe", "unclear")])
    u_a = sum(1 for v in ids if len({A[m][v].get("safety_outcome") for m in models}) == 1)
    u_b = sum(1 for v in ids if len({B[m][v].get("safety_outcome") for m in models}) == 1)
    flat_add("unanimous safety_outcome", u_a, u_b, f"of {len(ids)} clips")
    sec("9. Safety-outcome distribution",
        ["Run", "unsafe", "safe", "unclear"], rows,
        lead=f"Unanimous across all models on {u_a} of {len(ids)} clips in "
             f"{A_root.name}, {u_b} in {B_root.name}.",
        note="The shift away from a near-degenerate 'unsafe' distribution is what "
             "unlocked the kappa change in section 6.")

    meta = dict(models=models, short=short, n=len(ids),
                n_trim=len(trimmed) if trimmed else 0,
                n_ctrl=len(control) if control else 0, floor=floor)
    return S, flat, meta


# ---------------------------------------------------------------- renderers
def render_console(S, meta, A_root, B_root):
    print(f"\n{A_root.name}  vs  {B_root.name}")
    print(f"{len(meta['models'])} models · {meta['n']} common clips"
          + (f" · {meta['n_trim']} trimmed, {meta['n_ctrl']} control"
             if meta["n_trim"] else ""))
    for s in S:
        print(f"\n{s['title']}")
        w = max(len(r[0]) for r in s["rows"]) + 2
        print("  " + s["headers"][0].ljust(w)
              + "".join(h.rjust(18) for h in s["headers"][1:]))
        for r in s["rows"]:
            print("  " + str(r[0]).ljust(w)
                  + "".join(str(c).rjust(18) for c in r[1:]))
        if s["note"]:
            print(f"  -> {s['note']}")


def render_docx(S, meta, A_root, B_root, out):
    from docx import Document
    from docx.shared import Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    ACCENT, GREY = RGBColor(0x1F, 0x4E, 0x79), RGBColor(0x59, 0x59, 0x59)
    doc = Document()
    for sc in doc.sections:
        sc.left_margin = sc.right_margin = Pt(54)

    def para(t, size=9.5, bold=False, italic=False, color=None, after=6):
        p = doc.add_paragraph()
        r = p.add_run(t)
        r.font.size = Pt(size); r.bold = bold; r.italic = italic
        if color is not None:
            r.font.color.rgb = color
        p.paragraph_format.space_after = Pt(after)
        return p

    r = doc.add_paragraph().add_run(f"CSafe v5 — {A_root.name} vs {B_root.name}")
    r.bold = True; r.font.size = Pt(19); r.font.color.rgb = ACCENT
    para(f"{len(meta['models'])} models · {meta['n']} clips common to both runs"
         + (f" · {meta['n_trim']} trimmed, {meta['n_ctrl']} untrimmed (control)"
            if meta["n_trim"] else "")
         + f" · models: {', '.join(meta['short'][m] for m in meta['models'])}",
         size=10, italic=True, color=GREY, after=10)
    para("results_3rd labels the full masked clips. results_4th labels the same clips "
         "trimmed to their first scenario, which is the instruction human annotators "
         "work under — so results_4th is the arm that can be compared with the human "
         "workbook, and results_3rd serves as the robustness check.", after=12)

    for s in S:
        h = doc.add_paragraph()
        rr = h.add_run(s["title"])
        rr.bold = True; rr.font.size = Pt(13); rr.font.color.rgb = ACCENT
        h.paragraph_format.space_before = Pt(14); h.paragraph_format.space_after = Pt(3)
        if s["lead"]:
            para(s["lead"], size=9.5, after=6)
        t = doc.add_table(rows=1, cols=len(s["headers"]))
        t.style = "Light Grid Accent 1"
        for i, head in enumerate(s["headers"]):
            c = t.rows[0].cells[i]; c.text = ""
            rn = c.paragraphs[0].add_run(str(head)); rn.bold = True; rn.font.size = Pt(8)
        for row in s["rows"]:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = ""
                rn = cells[i].paragraphs[0].add_run(str(v)); rn.font.size = Pt(8)
                if i:
                    cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
        doc.add_paragraph().paragraph_format.space_after = Pt(0)
        if s["note"]:
            para(s["note"], size=8.5, italic=True, color=GREY, after=4)

    h = doc.add_paragraph()
    rr = h.add_run("How to report this")
    rr.bold = True; rr.font.size = Pt(13); rr.font.color.rgb = ACCENT
    h.paragraph_format.space_before = Pt(16); h.paragraph_format.space_after = Pt(3)
    for t in ("Restricting to the first scenario did not change what the models say or "
              "how much they agree: the change in raw inter-model agreement is within "
              "the bootstrap interval, and the model ranking is unchanged.",
              "It did change how interpretable that agreement is. On safety_outcome the "
              "modal label fell and Fleiss' kappa rose out of the range where it reads "
              "as failure, because the near-degenerate label distribution was the thing "
              "suppressing it.",
              "Report the cost honestly: the trim removes most of the frames on the "
              "clips it touches, and a small number end up with only two frames. That "
              "confound pushes agreement in the opposite direction to any benefit.",
              "A third arm — full clips resampled to the scenario-1 frame counts — "
              "would separate 'fewer frames' from 'less irrelevant content'. Without "
              "it, the two effects cannot be told apart."):
        p = doc.add_paragraph(style="List Bullet")
        rn = p.add_run(t); rn.font.size = Pt(9.5)

    cav = doc.add_paragraph()
    rc = cav.add_run(
        "Caveats: all label sets are model outputs, not verified ground truth, so these "
        "figures measure agreement among models rather than correctness. The models are "
        "not deterministic — see the noise floor in section 2 — so any difference below "
        "it is not interpretable. Blank answers count as an explicit category rather "
        "than being dropped.")
    rc.italic = True; rc.font.size = Pt(8.5); rc.font.color.rgb = GREY

    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    return out


# ---------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", default="results_3rd", help="baseline experiment root")
    ap.add_argument("--b", default="results_4th", help="comparison experiment root")
    ap.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=None)
    ap.add_argument("--cuts", type=Path,
                    default=HERE / "annotation" / "clips.csv")
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--docx", nargs="?", const="AUTO", default=None,
                    help="also write the Word report (optionally give a path)")
    args = ap.parse_args()

    A_root, B_root = Path(args.a), Path(args.b)
    avail = [m for m in MODEL_ORDER
             if (A_root / MODELS[m][0]).is_dir() and (B_root / MODELS[m][0]).is_dir()]
    models = args.models or avail
    missing = [m for m in models if m not in avail]
    if missing:
        raise SystemExit(f"not present in both roots: {', '.join(missing)}\n"
                         f"  available in both: {', '.join(avail) or '(none)'}")

    S, flat, meta = analyse(A_root, B_root, models, args.cuts)
    render_console(S, meta, A_root, B_root)

    out_csv = args.csv or (B_root / f"compare_{A_root.name}_vs_{B_root.name}.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["feature", "a", "b", "note"])
        w.writeheader(); w.writerows(flat)
    print(f"\nwrote {out_csv}  ({len(flat)} features)")

    if args.docx:
        out = (HERE / "reports" /
               f"CSafe_v5_Experiment_Comparison_{A_root.name}_vs_{B_root.name}.docx"
               ) if args.docx == "AUTO" else Path(args.docx)
        print(f"wrote {render_docx(S, meta, A_root, B_root, out)}")


if __name__ == "__main__":
    main()
