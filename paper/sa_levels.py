"""Summarise agreement and accuracy by level of situation awareness (CSafe-HASA).

Each coded or derived dimension is assigned to one of Endsley's three levels:
perception (what is in the scene), comprehension (what it means for safety),
or projection (how it may end). The safety outcome counts as comprehension
and the risk severity as projection.

For each level the script reports unweighted means over its dimensions of
  annotator-annotator observed agreement   (human_irr_by_dimension.csv)
  model-model observed agreement           (human_gap.csv, ai_ai)
  model-annotator observed agreement       (mean of the models vs A and vs B)
and the accuracy of the seven models against the annotator consensus,
pooled over the reference judgments of the level (consensus_accuracy.csv).

Writes video_classification/results_4th/sa_level_summary.csv
"""
import csv
import statistics as st
from pathlib import Path

RES = Path(__file__).resolve().parent.parent / "video_classification" / "results_4th"

LEVELS = {
    "perception": ["video_authenticity", "worker_count", "camera", "sector", "workenv",
                   "phase", "trade", "equip", "ppe_present"],
    "comprehension": ["hazard", "hazard_energy", "proximity_to_source", "controls",
                      "ppe_missing", "behavior", "safety_outcome"],
    "projection": ["risk_severity"],
}


def rows(name):
    return {r["dimension"]: r for r in csv.DictReader(open(RES / name))}


def main():
    irr, gap, acc = rows("human_irr_by_dimension.csv"), rows("human_gap.csv"), rows("consensus_accuracy.csv")
    models = [k for k in next(iter(acc.values())) if k not in ("dimension", "reference_judgments")]
    out = []
    for level, dims in LEVELS.items():
        mh = [(float(irr[d]["agreement_models_a"]) + float(irr[d]["agreement_models_b"])) / 2 for d in dims]
        scored = [d for d in dims if d in acc]
        n = sum(int(acc[d]["reference_judgments"]) for d in scored)
        hit = sum(int(acc[d]["reference_judgments"]) * st.mean(float(acc[d][m]) for m in models) for d in scored)
        out.append({
            "level": level,
            "dimensions": len(dims),
            "annotator_annotator": round(st.mean(float(irr[d]["agreement_ab"]) for d in dims), 3),
            "model_model": round(st.mean(float(gap[d]["ai_ai"]) for d in dims), 3),
            "model_annotator": round(st.mean(mh), 3),
            "reference_judgments": n,
            "accuracy": round(hit / n, 3) if n else "",
        })
    with open(RES / "sa_level_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(r)


if __name__ == "__main__":
    main()
