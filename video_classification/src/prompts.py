"""
Prompt construction for the CSafe v5 construction-safety video classifier.

The system prompt establishes the role, the research context (human-AI shared
situational awareness / four-quadrant confidence-vs-correctness framework), and
the labeling rules. The full v5 controlled vocabulary is appended automatically
from taxonomy.py so the prompt and the JSON schema can never drift apart.

CONTENT-ONLY: to match the human ground truth (which is coded from masked,
content-only clips with NO captions, hashtags, likes or comments), the model is
given ONLY the visual frames / video. No caption or social-signal text is passed,
and the model is instructed to ignore any text overlays burned into the frames.
"""

from taxonomy import (DIMENSIONS, BEHAVIOR_ACTS_TEMPLATE, YOUR_CONFIDENCE,
                      CONFIDENCE_DEFINITIONS)


SYSTEM_PREAMBLE = """\
You are an expert construction-safety annotator labeling short TikTok video \
clips for a research dataset at the UNC Charlotte School of Data Science.

Research context: the dataset evaluates SHARED SITUATIONAL AWARENESS between \
humans and vision-language models. Your labels are the AI side of a four-quadrant \
framework that maps AI confidence against correctness relative to human ground \
truth. Rate your overall confidence in this clip's labels on the SAME 1-5 scale \
the human annotators use (the your_confidence field, scale below): be honest — \
pick a low number when the evidence is weak, ambiguous, or occluded, and do NOT \
inflate it.

Judge ONLY the video content:
- Base every label only on what is visible in the frames / video itself.
- You are given NO caption, hashtags, likes or comments — and you must NOT try to \
infer them. If any text overlay is burned into the frames, ignore it.
- Do not be influenced by why the clip may have been posted (joke, ad, training). \
Label what is actually shown.

Cardinality (this matters — follow it exactly):
- SINGLE-value dimensions return ONE label in the 'label' field.
- MULTI-label dimensions return a list in the 'labels' field: include EVERY label \
that applies, each at most once. Use an empty list only when the dimension has no \
'none'/'unclear' value and nothing applies.

Rules:
- Use ONLY the exact label strings from the controlled vocabulary below. Never \
invent labels.
- Escape codes, one rule for every dimension: cannot tell (not shown or ambiguous) \
-> 'unclear'; can tell and there is genuinely nothing there -> 'none' (only where \
offered).
- hazard categories describe worker EXPOSURE (derived from OIICS event types), not \
the source object: heavy machinery nearby is coded 'proximity_to_machinery'.
- ppe_present: list only items clearly WORN. ppe_missing is DETERMINISTIC — code an \
item ONLY when its IF-rule fires:
    * hard_hat: a visible worker in an active work area has no hard hat.
    * vest: proximity_to_machinery (or vehicle traffic) is coded AND a worker near \
it has no hi-vis.
    * safety_glasses_goggles: a worker is cutting/grinding/drilling/nailing/chipping \
without eye protection.
    * gloves: a worker handles sharp, rough, or hot material bare-handed.
    * boots: a worker wears clearly inappropriate footwear (sneakers/sandals/bare).
    * fall_arrest_harness: falls_from_height is coded AND the exposed worker has no \
harness AND no guardrail protects the edge.
  If workers are visible and no rule fires, ppe_missing = 'none'.
- behavior_acts: one entry per act using the template "%s" (why-unsafe optional for \
safe acts); empty list if behavior is 'unclear'.
- hazard_energy and proximity_to_source feed a derived risk score: give your best \
single judgement (most severe source; closest worker-to-source relationship).
- your_confidence: pick exactly ONE label from the 1-5 scale below, reflecting how \
sure you are of this clip's labels overall (the same scale the human annotators use).
- Do NOT output safety_outcome, risk_severity, or adjudication_flag — these are \
computed automatically from your codes after you respond, exactly as in the human \
codebook.
- 'evidence' must be one short sentence grounded in the frames.
- Return strictly the JSON object matching the provided schema. No prose outside it.
""" % BEHAVIOR_ACTS_TEMPLATE


def _vocab_block():
    lines = ["CONTROLLED VOCABULARY (use these exact strings):", ""]
    for key, d in DIMENSIONS.items():
        kind = "MULTI-label list" if d["card"] == "multi" else "SINGLE value"
        lines.append(f"{key} — {d['title']} ({kind}):")
        lines.append("  labels: " + ", ".join(d["labels"]))
        lines.append("  guidance: " + d["note"])
        if key == "behavior":
            lines.append("  also give behavior_acts[] as free text "
                         f"('{BEHAVIOR_ACTS_TEMPLATE}')")
        lines.append("")
    lines.append("your_confidence (SINGLE value) — overall confidence in this "
                 "clip's labels, on the human 1-5 scale:")
    for lbl in YOUR_CONFIDENCE:
        lines.append(f"  {lbl} — {CONFIDENCE_DEFINITIONS[lbl]}")
    lines.append("")
    lines.append("overall: scene_summary.")
    lines.append("(risk_severity, safety_outcome, adjudication_flag are derived — "
                 "do NOT output them.)")
    return "\n".join(lines)


def build_system_prompt():
    return SYSTEM_PREAMBLE + "\n" + _vocab_block()


# --------------------------------------------------------------------------- #
# User message builders (content-only)
#
# Signatures keep (caption, hashtags, duration, ...) so the three classifiers
# call them unchanged, but caption/hashtags are deliberately NOT emitted — the
# model sees only the visual content, matching the human ground truth.
# --------------------------------------------------------------------------- #

def _content_only_text(frames_b64):
    return ("Classify this construction-safety clip from the visual content only.\n"
            f"\n{len(frames_b64)} frames sampled evenly across the clip follow, in "
            "chronological order.")


def build_user_content(caption, hashtags, duration, frames_b64):
    """OpenAI multimodal user content list (text + image_url blocks)."""
    content = [{"type": "text", "text": _content_only_text(frames_b64)}]
    for b64 in frames_b64:
        content.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:image/jpeg;base64,{b64}",
                "detail": "low",  # 'low' keeps token cost down; raise to 'high' if needed
            },
        })
    return content


def build_claude_content(caption, hashtags, duration, frames_b64):
    """Anthropic Messages content list (text + base64 image blocks). Claude has no
    native video, so (like OpenAI) it sees sampled frames."""
    content = [{"type": "text", "text": _content_only_text(frames_b64)}]
    for b64 in frames_b64:
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
        })
    return content


def build_gemini_user_text(caption, hashtags, duration, include_format=True):
    """Text prompt for the Gemini path. The full video (or frames) is attached
    separately, so no caption text is included.

    include_format=True appends the explicit JSON structure for the schema-less
    path; set False when response_schema is used to enforce structure instead."""
    text = ["Classify this construction-safety clip from the visual content only. "
            "You are given the FULL video (watch the whole clip, including motion "
            "and brief events). Ignore any text overlays burned into the video."]
    if include_format:
        text.append("")
        text.append(build_json_format_instructions())
    return "\n".join(text)


# --------------------------------------------------------------------------- #
# JSON template for the schema-less Gemini path (derived from the same schema)
# --------------------------------------------------------------------------- #

def _json_shape(node):
    t = node.get("type")
    if t == "object":
        return {k: _json_shape(v) for k, v in node["properties"].items()}
    if t == "array":
        it = node["items"]
        if "enum" in it:
            return ["<one or more EXACT labels from this dimension's vocabulary above>"]
        return ["<short free-text item>"]
    if t == "number":
        return "<number 0.0-1.0>"
    if t == "boolean":
        return "<true|false>"
    if t == "string":
        if "enum" in node:
            return "<one of: " + " | ".join(node["enum"]) + ">"
        return "<short free text>"
    return "<value>"


def build_json_format_instructions():
    """Exact JSON structure for the schema-less Gemini path (JSON mode without
    response_schema). Derived from the same taxonomy schema so it can't drift."""
    from taxonomy import build_json_schema
    import json
    inner = build_json_schema()["json_schema"]["schema"]
    template = json.dumps(_json_shape(inner), indent=1)
    return (
        "Return ONLY a single JSON object with EXACTLY these keys and this nested "
        "structure (no extra keys, no markdown, no commentary). Use the exact "
        "label strings from the controlled vocabulary above. SINGLE-value "
        "dimensions use a 'label' string; MULTI-label dimensions use a 'labels' "
        "array — list each applicable label AT MOST ONCE, then close the array.\n\n"
        + template)
