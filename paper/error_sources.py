#!/usr/bin/env python3
"""
Sources of the models' shortfall (Results 4.4, Fig. 11). Exploratory: defined
after the results were seen.

    python paper/error_sources.py

All counts use judgments that have an annotator-consensus code (see
consensus_reference.py) and pool the seven models.

  extra / missed     incorrect multi-label judgments (Jaccard < 0.50) split by
                     whether they add labels the annotators did not code, miss
                     labels they did code, or both
  missing PPE        items in the consensus that a model did not code as
                     missing, split by whether the model coded them as worn;
                     evidence sentences of 'nothing missing' judgments that
                     cite a rule; vest and harness codes checked against the
                     annotators' own hazard codes (the IF-rule conditions)
  behaviour          incorrect judgments split by reference code, model code,
                     and whether the model coded no workers
  clip length        mean correctness per clip on the four weakest and the five descriptive
                     dimensions, clips up to vs longer than the median length;
                     Mann-Whitney U test on clip means

Writes video_classification/results_4th/error_sources.csv
"""
import csv, json, re
from collections import Counter

import numpy as np
from scipy.stats import mannwhitneyu

from consensus_reference import load, correct, MODEL_ORDER, REPO
from human_comparison import hsplit

RES = REPO / "video_classification" / "results_4th"
DIRS = {"openai": "results_openai", "claude": "results_claude", "gemini": "results_gemini",
        "qwen3vl": "results_oss_qwen3vl", "internvl3": "results_oss_internvl3",
        "llama4v": "results_oss_llama4v", "glm45v": "results_oss_glm45v"}
WEAKEST = ["behavior", "equip", "ppe_missing", "hazard"]
DESCRIPTIVE = ["camera", "workenv", "sector", "video_authenticity", "phase"]


def record(m, v):
    return json.load(open(RES / DIRS[m] / f"{v}.json"))


def main():
    ids, REF, OUT, CONF, A, B = load()
    rows = []

    def add(section, item, value, total=""):
        rows.append({"section": section, "item": item, "value": value, "of": total})
        print(f"{section:12s} {item:58s} {value}{' of ' + str(total) if total != '' else ''}")

    # multi-label errors: extra vs missed labels
    for d in ["equip", "hazard"]:
        k, n = Counter(), 0
        for v in ids:
            r = REF.get((v, d))
            if not r:
                continue
            for m in MODEL_ORDER:
                o = OUT[m][(v, d)]; n += 1
                if not correct(o, r, d):
                    k["extra" if o - r and not r - o else "missed" if r - o and not o - r else "both"] += 1
        wrong = sum(k.values())
        add(d, "incorrect judgments", wrong, n)
        add(d, "incorrect judgments that add a label", k["extra"] + k["both"], wrong)

    # missing PPE
    d = "ppe_missing"; miss = Counter(); none_j = rule_j = 0
    for v in ids:
        r = REF.get((v, d))
        if not r or r == {"none"}:
            continue
        for m in MODEL_ORDER:
            o, worn = OUT[m][(v, d)], OUT[m][(v, "ppe_present")]
            for item in r - o:
                miss["coded as worn" if item in worn else "coded neither worn nor missing"] += 1
            if o == {"none"}:
                none_j += 1
                ev = record(m, v)["annotation"].get(d, {}).get("evidence", "")
                rule_j += bool(re.search(r"\brules?\b|\btrigger", ev, re.I))
    total = sum(miss.values())
    add(d, "consensus items the models missed", total)
    add(d, "missed items coded neither worn nor missing", miss["coded neither worn nor missing"], total)
    add(d, "'nothing missing' judgments whose evidence cites a rule", rule_j, none_j)
    for item, cond in [("vest", "proximity_to_machinery"), ("fall_arrest_harness", "falls_from_height")]:
        clips = [v for v in ids if item in REF.get((v, d), set())]
        for who, H in (("A", A), ("B", B)):
            add(d, f"{item} missing: Annotator {who} also coded {cond}",
                sum(cond in hsplit(H[v], "hazard") for v in clips), len(clips))

    # behaviour
    d = "behavior"; k = Counter(); n = 0
    for v in ids:
        r = REF.get((v, d))
        if not r:
            continue
        for m in MODEL_ORDER:
            o = OUT[m][(v, d)]; n += 1
            if o == r:
                continue
            noworker = OUT[m][(v, "worker_count")] == "no_workers"
            k[(r, o or "blank", noworker)] += 1
            if r == "safe_behavior" and o == "unsafe_behavior":
                pm = OUT[m][(v, "ppe_missing")]
                k["false unsafe with missing PPE coded"] += bool(pm - {"none", "unclear"})
    wrong = sum(c for key, c in k.items() if isinstance(key, tuple))
    add(d, "incorrect judgments", wrong, n)
    add(d, "incorrect, model coded no workers", sum(c for key, c in k.items() if isinstance(key, tuple) and key[2]), wrong)
    add(d, "safe coded for unsafe, workers coded", k[("unsafe_behavior", "safe_behavior", False)], wrong)
    false_unsafe = sum(c for key, c in k.items() if isinstance(key, tuple) and key[0] == "safe_behavior" and key[1] == "unsafe_behavior")
    add(d, "unsafe coded for safe", false_unsafe, wrong)
    add(d, "unsafe coded for safe, with missing PPE coded", k["false unsafe with missing PPE coded"], false_unsafe)

    # clip length
    dur = {v: record("gemini", v)["duration"] for v in ids}
    med = float(np.median(list(dur.values())))
    add("length", "median clip length (s)", med)
    for name, dims in (("weakest four", WEAKEST), ("descriptive five", DESCRIPTIVE)):
        short, long_ = [], []
        for v in ids:
            cs = [correct(OUT[m][(v, x)], REF[(v, x)], x) for x in dims if (v, x) in REF for m in MODEL_ORDER]
            if cs:
                (short if dur[v] <= med else long_).append(np.mean(cs))
        add("length", f"{name}: accuracy, clips up to median", round(float(np.mean(short)), 3), len(short))
        add("length", f"{name}: accuracy, longer clips", round(float(np.mean(long_)), 3), len(long_))
        add("length", f"{name}: Mann-Whitney p", round(float(mannwhitneyu(short, long_).pvalue), 3))

    out = RES / "error_sources.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["section", "item", "value", "of"]); w.writeheader(); w.writerows(rows)
    print("wrote", out)


if __name__ == "__main__":
    main()
