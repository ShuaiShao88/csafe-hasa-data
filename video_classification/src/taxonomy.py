"""
CSafe v5 construction-safety taxonomy (LLM side).

Single source of truth for the controlled vocabulary the vision-language models
must use. It is aligned column-for-column with the finalized human ground-truth
codebook `annotation/CSafe_human_set_200_Annotator_A_v5.xlsx` (the "Valid codes"
tab), so the AI labels and the human labels share one vocabulary and can be
compared cell-by-cell.

Design points carried over from the v5 codebook:
  * 15 MODEL-CODED dimensions. Some are SINGLE-value (one label) and some are
    MULTI-label (a list) — this mirrors the dropdown vs. multi-select split in
    the Google Sheet. `card` in DIMENSIONS records which is which.
  * PPE is split into two dimensions: ppe_present and ppe_missing (deterministic
    IF-rules, see prompts.py).
  * hazard categories describe worker EXPOSURE, derived from OIICS event types,
    not the source object.
  * risk_severity, safety_outcome and adjudication_flag are NOT produced by the
    model. Exactly as in the human sheet's grey auto-columns, they are DERIVED
    deterministically from the coded fields by `derive_fields()`, which
    guarantees the outcome is always consistent with the assigned codes.

Both the prompt text (prompts.py) and the provider JSON schemas are generated
from the dictionaries here, so the prompt and the schemas can never drift.
"""

# --------------------------------------------------------------------------- #
# Controlled vocabularies (allowed labels per dimension)
# --------------------------------------------------------------------------- #

VIDEO_AUTHENTICITY = [
    "real_work_footage",
    "staged_demonstration",
    "promotional_ad",
    "training_educational",
    "animation_simulation",
    "unclear",
]

WORKER_COUNT = [
    "no_workers",
    "one_worker",
    "small_crew_2_5",
    "large_crew_6_plus",
    "unclear",
]

CAMERA = ["egocentric", "allocentric", "unclear"]

WORKENV = ["indoor", "outdoor", "confined", "unclear"]

SECTOR = [
    "residential",
    "commercial",
    "industrial",
    "heavy_civil_infrastructure",
    "unclear",
]

PHASE = [
    "site_preparation_foundation",
    "demolition_renovation",
    "core_shell_work",
    "mep_fit_out",
    "startup_energization",
    "finishes",
    "unclear",
]

TRADE = [
    "carpenter",
    "electrician",
    "plumber_hvac",
    "roofer",
    "mason_concrete_worker",
    "ironworker_welder",
    "equipment_operator",
    "painter",
    "demolition",
    "laborer_helper",
    "other",
    "unclear",
]

EQUIP = [
    "heavy_machinery",     # EQUIPMENT
    "access_equipment",    # EQUIPMENT (scaffolds, ladders, aerial lifts/MEWPs)
    "power_tools",         # TOOLS
    "hand_tools",          # TOOLS
    "none",
    "unclear",
]

HAZARD = [
    "falls_from_height",
    "slips_trips_same_level",
    "struck_by_object",
    "caught_in_between",
    "exposure_to_electricity",
    "exposure_to_harmful_environment",
    "manual_handling_ergonomic",
    "proximity_to_machinery",
    "other_hazard",
    "none",
    "unclear",
]

HAZARD_ENERGY = ["high_energy", "low_energy", "none", "unclear"]

PROXIMITY_TO_SOURCE = ["close_proximity", "safe_distance", "none", "unclear"]

CONTROLS = [
    "signage_warnings",                 # ADMINISTRATIVE
    "supervision_present",              # ADMINISTRATIVE
    "housekeeping_organized_storage",   # ADMINISTRATIVE
    "guardrails_edge_protection",       # ENGINEERING
    "barriers_fencing",                 # ENGINEERING
    "shoring_trench_protection",        # ENGINEERING
    "machine_guarding",                 # ENGINEERING
    "none",
    "unclear",
]

PPE_ITEMS = [
    "hard_hat",
    "vest",
    "safety_glasses_goggles",
    "gloves",
    "boots",
    "fall_arrest_harness",
    "none",
    "unclear",
]

BEHAVIOR = ["unsafe_behavior", "safe_behavior", "unclear"]


# --------------------------------------------------------------------------- #
# Dimension registry (order matches the Expert sheet columns D..R)
#   card: "single" -> one label string; "multi" -> list of labels
# --------------------------------------------------------------------------- #

DIMENSIONS = {
    "video_authenticity": {
        "title": "Video Authenticity",
        "labels": VIDEO_AUTHENTICITY,
        "card": "single",
        "note": "Exploratory descriptor of the VIDEO type only; does not affect "
                "any safety label.",
    },
    "worker_count": {
        "title": "Worker Count",
        "labels": WORKER_COUNT,
        "card": "single",
        "note": "Exploratory only. Count the MAXIMUM number of workers visible at "
                "the same time.",
    },
    "camera": {
        "title": "Camera Perspective",
        "labels": CAMERA,
        "card": "single",
        "note": "egocentric = first-person (worn camera); allocentric = "
                "third-person. If the view switches, choose the one used for MOST "
                "of the clip.",
    },
    "workenv": {
        "title": "Work Environment",
        "labels": WORKENV,
        "card": "multi",
        "note": "Select EVERY environment shown. A clip that moves between "
                "settings gets indoor AND outdoor (there is no 'mixed').",
    },
    "sector": {
        "title": "Project Sector",
        "labels": SECTOR,
        "card": "single",
        "note": "Construction sector. Subcontractor work is captured under trade, "
                "so there is no 'specialty' value.",
    },
    "phase": {
        "title": "Construction Phase",
        "labels": PHASE,
        "card": "multi",
        "note": "Multi-label: time-lapse clips can span several phases — select "
                "every phase shown. mep_fit_out includes fit-out installation "
                "tasks.",
    },
    "trade": {
        "title": "Trade",
        "labels": TRADE,
        "card": "multi",
        "note": "Code STRICTLY by the task / work being performed, not by "
                "clothing, tools carried, or appearance.",
    },
    "equip": {
        "title": "Equipment & Tools",
        "labels": EQUIP,
        "card": "multi",
        "note": "Two Equipment categories (heavy_machinery, access_equipment) and "
                "two Tools categories (power_tools, hand_tools).",
    },
    "hazard": {
        "title": "Hazard Exposure",
        "labels": HAZARD,
        "card": "multi",
        "note": "Worker EXPOSURE, derived from OIICS event types. The machinery / "
                "material is the SOURCE; code the exposure it creates (e.g. an "
                "excavator nearby -> proximity_to_machinery).",
    },
    "hazard_energy": {
        "title": "Hazard Source Energy",
        "labels": HAZARD_ENERGY,
        "card": "single",
        "note": "Judge the MOST severe source in the clip. high_energy could "
                "realistically kill or maim (fall >4ft, suspended load, mobile "
                "machinery, electricity, trench collapse). Feeds risk_severity. "
                "Use 'none' only when hazard is 'none'.",
    },
    "proximity_to_source": {
        "title": "Proximity to Source",
        "labels": PROXIMITY_TO_SOURCE,
        "card": "single",
        "note": "The closest worker-to-source relationship shown. close_proximity "
                "= a worker is INSIDE the zone the energy could reach. Feeds "
                "risk_severity. Use 'none' only when hazard is 'none'.",
    },
    "controls": {
        "title": "Controls",
        "labels": CONTROLS,
        "card": "multi",
        "note": "3 administrative (signage_warnings, supervision_present, "
                "housekeeping_organized_storage) + 4 engineering "
                "(guardrails_edge_protection, barriers_fencing, "
                "shoring_trench_protection, machine_guarding). Feeds risk_severity.",
    },
    "ppe_present": {
        "title": "PPE Present",
        "labels": PPE_ITEMS,
        "card": "multi",
        "note": "Only items clearly WORN by at least one visible worker.",
    },
    "ppe_missing": {
        "title": "PPE Missing",
        "labels": PPE_ITEMS,
        "card": "multi",
        "note": "DETERMINISTIC: code an item ONLY when its IF-rule fires (rules in "
                "the prompt), tied to the coded exposures. Use 'none' when workers "
                "are visible and no rule fires.",
    },
    "behavior": {
        "title": "Worker Behavior",
        "labels": BEHAVIOR,
        "card": "single",
        "note": "unsafe_behavior if at least one clearly unsafe act is observed. "
                "Also fill behavior_acts.",
    },
}

# Free-text template attached to the behavior dimension.
BEHAVIOR_ACTS_TEMPLATE = "WHO | WHAT ACT | WHY UNSAFE"

# Row-level self-rated confidence — the SAME labeled 1-5 scale the human
# annotators use (Expert-sheet `your_confidence` column), so AI and human
# confidence are directly comparable and the adjudication rule is identical.
YOUR_CONFIDENCE = [
    "1 - Not confident at all / guessing",
    "2 - Slightly confident",
    "3 - Somewhat confident",
    "4 - Very confident",
    "5 - Extremely confident / certain",
]
CONFIDENCE_DEFINITIONS = {
    "1 - Not confident at all / guessing":
        "essentially guessing; the clip gives almost no basis for the labels.",
    "2 - Slightly confident":
        "weak evidence; several labels could easily be wrong.",
    "3 - Somewhat confident":
        "moderate evidence; the main labels are probably right.",
    "4 - Very confident":
        "strong evidence; you would defend these labels.",
    "5 - Extremely confident / certain":
        "the clip leaves no real doubt about the labels.",
}
# your_confidence values that auto-flag a clip for the adjudication round
# (matches the human sheet: scale points 1 or 2).
ADJUDICATE_LEVELS = ("1", "2")

# Derived (auto-computed) fields — NOT produced by the model.
DERIVED_FIELDS = ["risk_severity", "safety_outcome", "adjudication_flag"]


# --------------------------------------------------------------------------- #
# JSON schema (OpenAI strict mode) — generated from the registry above
# --------------------------------------------------------------------------- #

def _enum_array(values, desc):
    return {
        "type": "array",
        "description": desc,
        "items": {"type": "string", "enum": values},
    }


_EVID = {
    "type": "string",
    "description": "One short sentence citing the visual evidence for the label(s).",
}


def _dimension_block(key, d, extra_props=None):
    if d["card"] == "multi":
        core = {"labels": _enum_array(d["labels"], d["note"])}
    else:
        core = {"label": {"type": "string", "enum": d["labels"],
                          "description": d["note"]}}
    props = {**core, "evidence": _EVID}
    if extra_props:
        props.update(extra_props)
    return {
        "type": "object",
        "properties": props,
        "required": list(props.keys()),
        "additionalProperties": False,
    }


def _inner_schema():
    properties = {}
    for key, d in DIMENSIONS.items():
        extra = None
        if key == "behavior":
            extra = {
                "behavior_acts": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "One entry per act, using the template "
                                   f"'{BEHAVIOR_ACTS_TEMPLATE}' (why-unsafe optional "
                                   "for safe acts). Empty list if behavior=unclear.",
                }
            }
        properties[key] = _dimension_block(key, d, extra)

    # Row-level self-rated confidence, on the human 1-5 scale (see YOUR_CONFIDENCE).
    _conf_desc = ("Your overall confidence in this clip's labels, on the SAME 1-5 "
                  "scale the human annotators use. Pick exactly one: " + "; ".join(
                      f"'{lbl}' = {CONFIDENCE_DEFINITIONS[lbl]}"
                      for lbl in YOUR_CONFIDENCE))
    properties["your_confidence"] = {
        "type": "string", "enum": YOUR_CONFIDENCE, "description": _conf_desc,
    }

    properties["overall"] = {
        "type": "object",
        "properties": {
            "scene_summary": {
                "type": "string",
                "description": "2-3 sentence neutral description of the clip.",
            },
        },
        "required": ["scene_summary"],
        "additionalProperties": False,
    }
    # NOTE: safety_outcome / risk_severity / adjudication_flag are intentionally
    # ABSENT from the model schema — they are derived by derive_fields() after the
    # model responds. your_confidence IS model-produced (self-rated, like humans).

    return {
        "type": "object",
        "properties": properties,
        "required": list(properties.keys()),
        "additionalProperties": False,
    }


def build_json_schema():
    """response_format json_schema dict for the OpenAI Chat Completions API."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "csafe_v5_annotation",
            "strict": True,
            "schema": _inner_schema(),
        },
    }


# --------------------------------------------------------------------------- #
# Gemini structured-output schema (OpenAPI subset)
# --------------------------------------------------------------------------- #

_GEMINI_TYPE = {
    "object": "OBJECT", "array": "ARRAY", "string": "STRING",
    "number": "NUMBER", "integer": "INTEGER", "boolean": "BOOLEAN",
}

# NOTE: do NOT add maxItems/maxLength here. Bounding an enum array makes Gemini's
# controlled-generation state space explode (len(enum)^maxItems per dimension ->
# "too many states for serving", HTTP 400). The repetition-loop problem that
# motivated bounds is handled instead with a small decoding temperature in
# gemini_classify.py (greedy decoding at temperature=0 is what causes the loop).


def _to_gemini(node):
    t = node.get("type")
    out = {"type": _GEMINI_TYPE[t]}
    if "description" in node:
        out["description"] = node["description"]
    if t == "object":
        props = node.get("properties", {})
        out["properties"] = {k: _to_gemini(v) for k, v in props.items()}
        out["required"] = list(props.keys())
        out["propertyOrdering"] = list(props.keys())
    elif t == "array":
        out["items"] = _to_gemini(node["items"])
    elif t == "string" and "enum" in node:
        out["enum"] = node["enum"]
    return out


def build_claude_output_format():
    """output_config.format dict for the Anthropic Messages API (structured
    outputs). Reuses the same inner JSON schema as OpenAI."""
    return {"type": "json_schema", "schema": _inner_schema()}


def build_gemini_schema():
    """response_schema dict for the google-genai SDK (with
    response_mime_type='application/json'). See gemini_classify.py for why the
    default path runs schema-LESS on flash; pass --use-schema to force this."""
    return _to_gemini(_inner_schema())


# --------------------------------------------------------------------------- #
# Accessors (single vs multi) + off-vocabulary cleanup
# --------------------------------------------------------------------------- #

def dim_value(block, card):
    """Return the coded value of a dimension block: a str (single) or list (multi)."""
    if not isinstance(block, dict):
        return None if card == "single" else []
    return block.get("label") if card == "single" else (block.get("labels") or [])


def normalize_annotation(ann):
    """Drop labels the model emitted that aren't in the controlled vocabulary
    (used by the schema-less Gemini path). Returns (annotation, n_dropped).
    Free-text fields (behavior_acts, evidence, scene_summary) are left untouched."""
    dropped = 0
    for key, d in DIMENSIONS.items():
        block = ann.get(key)
        if not isinstance(block, dict):
            continue
        vocab = set(d["labels"])
        if d["card"] == "multi":
            vals = block.get("labels")
            if isinstance(vals, list):
                keep = [v for v in vals if v in vocab]
                dropped += len(vals) - len(keep)
                block["labels"] = keep
        else:
            v = block.get("label")
            if v is not None and v not in vocab:
                block["label"] = None
                dropped += 1
    # Top-level your_confidence (self-rated 1-5 scale; not a dimension block).
    yc = ann.get("your_confidence")
    if yc is not None and yc not in set(YOUR_CONFIDENCE):
        ann["your_confidence"] = None
        dropped += 1
    return ann, dropped


# --------------------------------------------------------------------------- #
# Deterministic derived fields (mirror the human sheet's grey auto-columns)
# --------------------------------------------------------------------------- #

_ABSENT = {"none", "unclear"}


def _has_real(labels):
    """True if the multi-label list contains a substantive label (not none/unclear)."""
    return any(v not in _ABSENT for v in (labels or []))


def _is_none(labels):
    """True if the multi-label list codes a genuine absence ([] or only 'none')."""
    labels = labels or []
    return (not labels) or set(labels) <= {"none"}


def derive_fields(ann):
    """Compute risk_severity, safety_outcome and adjudication_flag from the coded
    dimensions and write them onto `ann` (top level). Deterministic, so the
    outcome is always consistent with the assigned codes — identical logic to the
    v5 Expert-sheet formulas.

    risk_severity = source energy level + proximity to source + controls present
    safety_outcome = unsafe if unsafe behavior OR any real hazard OR any PPE missing;
                     safe only if hazard=none AND safe behavior AND nothing missing.
    """
    if not isinstance(ann, dict):
        return ann

    hazard = dim_value(ann.get("hazard"), "multi")
    energy = dim_value(ann.get("hazard_energy"), "single")
    prox = dim_value(ann.get("proximity_to_source"), "single")
    controls = dim_value(ann.get("controls"), "multi")
    ppe_missing = dim_value(ann.get("ppe_missing"), "multi")
    behavior = dim_value(ann.get("behavior"), "single")

    hazard_none = _is_none(hazard)
    hazard_real = _has_real(hazard)
    controls_present = _has_real(controls)
    ppe_missing_real = _has_real(ppe_missing)

    # -- risk_severity --
    if energy is None or prox is None:
        risk = "unclear"
    elif hazard_none or energy == "none" or prox == "none":
        risk = "none"
    elif energy == "unclear" or prox == "unclear":
        risk = "unclear"
    elif energy == "high_energy" and prox == "close_proximity" and not controls_present:
        risk = "high"
    elif energy == "low_energy" and (prox == "safe_distance" or controls_present):
        risk = "low"
    else:
        risk = "medium"

    # -- safety_outcome --
    if behavior == "unsafe_behavior" or hazard_real or ppe_missing_real:
        outcome = "unsafe"
    elif hazard_none and behavior == "safe_behavior" and not ppe_missing_real:
        outcome = "safe"
    else:
        outcome = "unclear"

    # -- adjudication_flag (from your_confidence; matches the human sheet rule) --
    conf = ann.get("your_confidence")
    adjudicate = "adjudicate" if isinstance(conf, str) \
        and conf[:1] in ADJUDICATE_LEVELS else ""

    ann["risk_severity"] = risk
    ann["safety_outcome"] = outcome
    ann["adjudication_flag"] = adjudicate
    # Back-compat: keep overall.safety_outcome populated for older analysis code.
    ann.setdefault("overall", {})["safety_outcome"] = outcome
    return ann


# --------------------------------------------------------------------------- #
# Flat CSV row (shared by all three provider aggregators, so they can't diverge)
# --------------------------------------------------------------------------- #

# Column order matches the v5 Expert sheet (D..R), then the derived columns.
FLAT_COLUMNS = [
    ("video_authenticity", "single"),
    ("worker_count", "single"),
    ("camera", "single"),
    ("workenv", "multi"),
    ("sector", "single"),
    ("phase", "multi"),
    ("trade", "multi"),
    ("equip", "multi"),
    ("hazard", "multi"),
    ("hazard_energy", "single"),
    ("proximity_to_source", "single"),
    ("controls", "multi"),
    ("ppe_present", "multi"),
    ("ppe_missing", "multi"),
    ("behavior", "single"),
]


def _join(x):
    if isinstance(x, list):
        return "; ".join(str(i) for i in x)
    return "" if x is None else str(x)


def flatten_annotation(record):
    """One flat dict per clip for the aggregated CSV. Column order mirrors the
    human Expert sheet so the AI CSV lines up with the ground-truth workbook."""
    a = record.get("annotation", {}) or {}
    if "safety_outcome" not in a:      # defensive: derive if saved before derive_fields
        derive_fields(a)

    row = {
        "video_id": record.get("video_id"),
        "folder": record.get("folder"),
        "human_tags": _join(record.get("human_tags")),
    }
    for col, card in FLAT_COLUMNS:
        row[col] = dim_value(a.get(col), card) if card == "single" \
            else _join(dim_value(a.get(col), card))
    row["behavior_acts"] = _join((a.get("behavior") or {}).get("behavior_acts"))
    row["risk_severity"] = a.get("risk_severity")
    row["safety_outcome"] = a.get("safety_outcome")
    row["your_confidence"] = a.get("your_confidence")
    row["adjudication_flag"] = a.get("adjudication_flag")
    row["scene_summary"] = (a.get("overall", {}) or {}).get("scene_summary")
    return row


if __name__ == "__main__":
    import json
    print(json.dumps(build_json_schema(), indent=2))
