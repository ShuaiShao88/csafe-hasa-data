"""Markdown tables for rater_patterns.py, synced into the report source."""
import re


def md_table(header, rows):
    """Pipe table whose separator dashes set relative column widths in Word
    (pandoc uses them when the table is wider than the text). Code spans are
    dropped inside tables so long dimension names wrap less."""
    clean = lambda c: re.sub(r"`([^`]*)`", r"\1", str(c))
    header = [clean(h).replace("–", " – ") for h in header]
    rows = [[clean(c) for c in r] for r in rows]
    w = [max(8, max(len(x) for x in header[i].split()) + 2,
             min(36, max(len(str(r[i])) for r in rows) + 3)) for i in range(len(header))]
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("-" * x for x in w) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)
from analysis_common import SINGLE_DIMS, MULTI_DIMS
from human_comparison import DERIVED

DIMS = SINGLE_DIMS + MULTI_DIMS + DERIVED


def pct(x):
    return "n/a" if x != x else f"{x*100:.1f}%"


def f2(x):
    return "n/a" if x != x else f"{x:.2f}"


def kind(d):
    return "multi" if d in MULTI_DIMS else ("derived" if d in DERIVED else "single")


def groups(SUM):
    """Assign each dimension to one pattern group, using definite clips, in this order."""
    out = {}
    for d in DIMS:
        s = SUM[(d, "definite")]
        if s["human-human"] >= 0.85 and s["human-model"] >= 0.80:
            out[d] = 1
        elif s["human-human"] - s["human-model"] >= 0.10:
            out[d] = 2
        elif s["model-model_minus_hh_lo"] > 0:
            out[d] = 3
        else:
            out[d] = 4
    return out


GROUP_NAME = {1: "Clear for all raters", 2: "Annotators agree, models fall short",
              3: "Models more consistent than the annotators", 4: "Low or mixed agreement"}
GROUP_RULE = {1: "Agreement A–B at least 85% and mean model–annotator agreement at least 80%",
              2: "Agreement A–B at least 10 points above mean model–annotator agreement",
              3: "Model–model agreement above A–B agreement, with the 95% interval of the difference above zero",
              4: "None of the above"}


def build(R):
    S, T = R["SUM"], {}
    for cs, name in (("all", "tab-p-all"), ("definite", "tab-p-def")):
        rows = []
        for d in DIMS:
            s = S[(d, cs)]
            rows.append([f"`{d}`", s["n"], pct(s["human-human"]), pct(s["models_A"]), pct(s["models_B"]),
                         pct(s["model-model"]), f2(s["kappa_human-human"]), f2(s["kappa_human-model"]),
                         f2(s["kappa_model-model"])])
        T[name] = md_table(["Dimension", "Clips", "A–B", "Models–A", "Models–B", "Model–model",
                            "Kappa A–B", "Kappa model–annotator", "Kappa model–model"], rows)

    G = groups(S)
    T["tab-p-groups"] = md_table(
        ["Group", "Rule (definite clips)", "Dimensions"],
        [[f"{g}. {GROUP_NAME[g]}", GROUP_RULE[g],
          ", ".join(f"`{d}`" for d in DIMS if G[d] == g)] for g in (1, 2, 3, 4)])

    SD = R["SIDE"]
    T["tab-p-side"] = md_table(
        ["Dimension", "Clips", "Closer to A", "Closer to B", "Equal or neither"],
        [[f"`{d}`", SD[d]["clips"], pct(SD[d]["A"]), pct(SD[d]["B"]), pct(SD[d]["neither"])]
         for d in sorted(DIMS, key=lambda d: SD[d]["B"] - SD[d]["A"])])

    MJ = R["MAJ"]
    T["tab-p-maj"] = md_table(
        ["Dimension", "A–B, all", "Majority–A, all", "Majority–B, all",
         "A–B, definite", "Majority–A, definite", "Majority–B, definite"],
        [[f"`{d}`", pct(MJ[d]["all"]["AB"]), pct(MJ[d]["all"]["MA"]), pct(MJ[d]["all"]["MB"]),
          pct(MJ[d]["definite"]["AB"]), pct(MJ[d]["definite"]["MA"]), pct(MJ[d]["definite"]["MB"])]
         for d in DIMS])

    C = R["CONF"]
    def top(d, k):
        a, b, sh = C[d][k][0]
        return f"{(a or 'missing').replace('_', ' ')} / {(b or 'missing').replace('_', ' ')} ({sh*100:.0f}%)"
    T["tab-p-conf"] = md_table(
        ["Dimension", "A–B", "Model–annotator", "Model–model"],
        [[f"`{d}`", top(d, "human-human"), top(d, "human-model"), top(d, "model-model")]
         for d in SINGLE_DIMS + DERIVED])

    D = R["DIFF"]
    T["tab-p-diff"] = md_table(
        ["Dimension", "Clips, annotators agree", "Model–model", "Model–annotator",
         "Clips, annotators differ", "Model–model ", "Model–annotator "],
        [[f"`{d}`", D[d]["n_agree"], pct(D[d]["mm_agree"]), pct(D[d]["hm_agree"]),
          D[d]["n_dis"], pct(D[d]["mm_dis"]), pct(D[d]["hm_dis"])] for d in DIMS])

    L, labs = R["LAB"], R["labels"]
    T["tab-p-labels"] = md_table(
        ["Dimension", "Label", "Clips, A", "Clips, B", "Clips, model mean",
         "Kappa A–B", "Kappa model–annotator", "Kappa model–model"],
        [[f"`{d}`", l.replace("_", " "), L[(d, l)]["prevA"], L[(d, l)]["prevB"],
          f"{L[(d, l)]['prevM']:.0f}", f2(L[(d, l)]["human-human"]), f2(L[(d, l)]["human-model"]),
          f2(L[(d, l)]["model-model"])]
         for d in MULTI_DIMS for l in sorted(labs[d], key=lambda l: -L[(d, l)]["human-human"])])

    fam = R["fam"]
    import statistics
    T["tab-p-family"] = md_table(
        ["Model pairs", "Pairs", "Mean agreement over 15 coded dimensions"],
        [[lab, len(fam[k]), pct(statistics.mean(fam[k]))] for k, lab in
         (("commercial-commercial", "Both commercial"), ("commercial-open", "One commercial, one open-weight"),
          ("open-open", "Both open-weight"))])
    return T
