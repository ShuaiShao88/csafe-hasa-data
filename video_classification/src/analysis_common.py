"""
Shared helpers for the CSafe v5 downstream analysis scripts.

Keeps the dimension vocabulary, the results-folder layout, the 1-5 confidence
scale and the video-path lookup in ONE place, imported from taxonomy.py so the
analysis side can never drift from the labeling side.

Results layout (since the v5 runs):
    video_classification/
      results_3rd/                     <- experiment root (--experiment)
        results_openai/_annotations.csv
        results_claude/_annotations_claude.csv
        results_gemini/_annotations_gemini.csv
"""

import csv
import json
from pathlib import Path

from taxonomy import DIMENSIONS, YOUR_CONFIDENCE, ADJUDICATE_LEVELS  # noqa: F401

HERE = Path(__file__).resolve().parent.parent
DEFAULT_EXPERIMENT = HERE / "results_3rd"
MASKED_VIDEO_DIR = HERE / "annotation" / "human_set_200_videos_masked"

# results_4th: same 200 clips trimmed to their FIRST SCENARIO, matching the
# instruction human annotators work under. Built by annotation/make_scene1_set.py
# from the verified windows in annotation/scene1_cuts.csv. 66 of the 200 clips are
# trimmed (33 min removed); the rest are byte-identical copies.
SCENE1_VIDEO_DIR = HERE / "annotation" / "human_set_200_videos_scene1"
SCENE1_EXPERIMENT = HERE / "results_4th"

# provider key -> (results subdir, aggregated CSV name, fallback display name)
# The three commercial runners write fixed subdirs; each open-source model gets
# its own results_oss_<tag>/ so any number of them can be compared side by side.
MODELS = {
    "openai": ("results_openai", "_annotations.csv", "OpenAI"),
    "claude": ("results_claude", "_annotations_claude.csv", "Claude"),
    "gemini": ("results_gemini", "_annotations_gemini.csv", "Gemini"),
    # open-source (served via vLLM/SGLang by oss_classify.py)
    "qwen3vl": ("results_oss_qwen3vl", "_annotations_oss.csv", "Qwen3-VL"),
    "internvl3": ("results_oss_internvl3", "_annotations_oss.csv", "InternVL3"),
    "llama4v": ("results_oss_llama4v", "_annotations_oss.csv", "Llama-4-Vision"),
    "glm45v": ("results_oss_glm45v", "_annotations_oss.csv", "GLM-4.5V"),
}
MODEL_ORDER = ["openai", "claude", "gemini",
               "qwen3vl", "internvl3", "llama4v", "glm45v"]
OSS_MODELS = ["qwen3vl", "internvl3", "llama4v", "glm45v"]

# Dimension names split by cardinality, straight from the v5 registry.
SINGLE_DIMS = [k for k, d in DIMENSIONS.items() if d["card"] == "single"]
MULTI_DIMS = [k for k, d in DIMENSIONS.items() if d["card"] == "multi"]
ALL_DIMS = list(DIMENSIONS.keys())

# Derived (rule-computed) columns present in the CSV but not coded by the model.
DERIVED_COLS = ["risk_severity", "safety_outcome", "adjudication_flag"]

# Human-readable labels for report tables.
DIM_LABELS = {k: d["title"] for k, d in DIMENSIONS.items()}
DIM_LABELS.update({
    "risk_severity": "Risk severity (derived)",
    "safety_outcome": "Safety outcome (derived)",
    "adjudication_flag": "Adjudication flag (derived)",
})

# Values that mean "nothing there" / "can't tell" rather than a substantive label.
ABSENT = {"none", "unclear", ""}


def sp(v):
    """Split a '; '-joined multi-label CSV cell into a set of tokens."""
    return set(x.strip() for x in (v or "").split(";") if x.strip())


def conf_level(value):
    """'3 - Somewhat confident' -> 3.  Returns None if unset/unparseable.

    v5 replaced the old per-dimension 0.0-1.0 float with ONE row-level rating on
    the human annotators' labeled 1-5 scale, so confidence is per CLIP.
    """
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    if s[0].isdigit():
        return int(s[0])
    try:                      # tolerate a legacy float (old runs)
        f = float(s)
    except ValueError:
        return None
    return max(1, min(5, round(f * 5))) if f <= 1.0 else None


def model_dir(experiment, model):
    return Path(experiment) / MODELS[model][0]


def csv_path(experiment, model):
    sub, name, _ = MODELS[model]
    return Path(experiment) / sub / name


def load_rows(experiment, model):
    """video_id -> aggregated-CSV row dict. Raises a clear error if missing."""
    p = csv_path(experiment, model)
    if not p.exists():
        raise SystemExit(
            f"Missing {p}\nRun the aggregator first, e.g.\n"
            f"  python src/{ 'openai' if model=='openai' else model }_classify.py "
            f"--aggregate-only --results-dir {model_dir(experiment, model)}")
    with open(p) as f:
        return {r["video_id"]: r for r in csv.DictReader(f)}


def load_annotation(experiment, model, video_id):
    """Full per-clip annotation JSON (for evidence / behavior_acts)."""
    p = model_dir(experiment, model) / f"{video_id}.json"
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text()).get("annotation", {})
    except Exception:
        return {}


def detect_model_name(experiment, model):
    """Read the actual model id from any result JSON, so reports stay accurate."""
    d = model_dir(experiment, model)
    for p in sorted(d.glob("[0-9]*.json"))[:1]:
        try:
            return json.loads(p.read_text()).get("model") or MODELS[model][2]
        except Exception:
            break
    return MODELS[model][2]


def common_ids(*row_dicts):
    if not row_dicts:
        return []
    s = set(row_dicts[0])
    for r in row_dicts[1:]:
        s &= set(r)
    return sorted(s)


def value_of(row, dim):
    """Comparable value for a dimension: str for single/derived, set for multi."""
    if dim in MULTI_DIMS:
        return sp(row.get(dim, ""))
    return (row.get(dim) or "").strip()


def find_mp4(video_id, video_dir=None):
    """Locate a clip in the masked flat set (files are '<row>_<video_id>.mp4')."""
    vd = Path(video_dir or MASKED_VIDEO_DIR)
    hits = sorted(vd.glob(f"*_{video_id}.mp4"))
    if hits:
        return hits[0]
    direct = vd / f"{video_id}.mp4"
    return direct if direct.exists() else vd / f"{video_id}.mp4"


def add_common_args(ap):
    """--experiment / --models, shared by every analysis script."""
    ap.add_argument("--experiment", type=Path, default=DEFAULT_EXPERIMENT,
                    help=f"experiment root holding results_<provider>/ "
                         f"(default {DEFAULT_EXPERIMENT.name})")
    ap.add_argument("--video-dir", type=Path, default=MASKED_VIDEO_DIR,
                    help="masked clip folder used for mp4 paths")
    return ap
