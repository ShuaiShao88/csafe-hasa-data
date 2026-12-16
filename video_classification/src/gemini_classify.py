#!/usr/bin/env python3
"""
Classify construction-safety TikTok clips with Google Gemini.

Deliberately DIFFERENT from the OpenAI pipeline (classify.py):
  * OpenAI path  : samples 8-16 still frames per clip -> gpt-5.5 (vision).
  * Gemini path  : uploads the FULL .mp4 via the Files API -> Gemini watches the
                   whole clip natively (motion + brief events), no frame sampling.

Everything else is shared so results are comparable:
  - same 10-dimension taxonomy / controlled vocabulary (taxonomy.py)
  - same system prompt / labeling rules (prompts.py)
  - same folder discovery + metadata (imported from openai_classify.py)

Outputs go to a SEPARATE directory (results_gemini/) so the two models' per-clip
annotations sit side by side for cross-model / cross-modality comparison.

Setup (one time):
    pip install google-genai
    export GEMINI_API_KEY=...          # or GOOGLE_API_KEY
    # ffmpeg only needed for --mode frames

Run:
    python gemini_classify.py --scope annotated --limit 3     # smoke test
    python gemini_classify.py --scope annotated               # full native-video run
    python gemini_classify.py --scope annotated --mode frames # apples-to-apples vs OpenAI
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

from prompts import build_system_prompt, build_gemini_user_text, build_user_content
from taxonomy import (build_gemini_schema, normalize_annotation, derive_fields,
                      flatten_annotation)
# reuse discovery / metadata helpers from the OpenAI pipeline
from openai_classify import (discover, video_id, load_metadata, find_media,
                             DEFAULT_VIDEO_DIR)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results_gemini"


def make_client():
    try:
        from google import genai
    except ImportError:
        sys.exit("google-genai not installed. Run: pip install google-genai")
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        sys.exit("Set GEMINI_API_KEY (or GOOGLE_API_KEY).")
    return genai.Client(api_key=key)


def upload_video(client, path, poll_interval=2.0, timeout=180):
    """Upload an mp4 and wait until the Files API marks it ACTIVE."""
    f = client.files.upload(file=str(path))
    waited = 0.0
    while getattr(f.state, "name", str(f.state)) == "PROCESSING":
        if waited >= timeout:
            raise TimeoutError(f"file {f.name} stuck in PROCESSING")
        time.sleep(poll_interval)
        waited += poll_interval
        f = client.files.get(name=f.name)
    state = getattr(f.state, "name", str(f.state))
    if state != "ACTIVE":
        raise RuntimeError(f"file {f.name} state={state}")
    return f


def _build_config(system_prompt, schema, max_output_tokens, thinking_budget,
                  temperature, use_schema):
    """GenerateContentConfig shared by both modes.

    Two Gemini flash gotchas handled here:
    1. 'Thinking' is on by default and its tokens count against max_output_tokens,
       silently truncating the JSON. We turn it off (thinking_budget=0).
    2. With thinking off, temperature=0 (greedy decoding) can fall into a
       repetition loop that fills max_output_tokens and truncates the JSON. A
       small temperature breaks the loop at no token cost; we cannot bound the
       schema instead because maxItems on enum arrays explodes Gemini's
       constraint state space (HTTP 400 'too many states for serving').
    """
    from google.genai import types
    kwargs = dict(
        system_instruction=system_prompt,
        temperature=temperature,
        response_mime_type="application/json",
        max_output_tokens=max_output_tokens,
    )
    if use_schema:
        # Opt-in only: schema-enforced decoding can over-generate enum arrays on
        # flash and truncate. The default path relies on the prompt's JSON
        # template + normalize_annotation() instead.
        kwargs["response_schema"] = schema
    try:  # ThinkingConfig is unavailable on older SDKs / non-2.5 models
        kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_budget=thinking_budget)
    except Exception:
        pass
    return types.GenerateContentConfig(**kwargs)


def _usage(resp):
    um = getattr(resp, "usage_metadata", None)
    return {
        "prompt_tokens": getattr(um, "prompt_token_count", None),
        "completion_tokens": getattr(um, "candidates_token_count", None),
        "thoughts_tokens": getattr(um, "thoughts_token_count", None),
        "total_tokens": getattr(um, "total_token_count", None),
    }


def _parse_response(resp):
    """Return parsed JSON, raising a clear (diagnostic) error if truncated."""
    cand = (resp.candidates or [None])[0]
    finish = getattr(getattr(cand, "finish_reason", None), "name",
                     str(getattr(cand, "finish_reason", "")))
    txt = getattr(resp, "text", None)
    if finish == "MAX_TOKENS" or not txt:
        u = _usage(resp)
        raise ValueError(
            f"truncated (finish={finish}; thoughts={u['thoughts_tokens']} tok, "
            f"output={u['completion_tokens']} tok). If thoughts>0, thinking is still "
            "on -> lower --thinking-budget; else raise --max-output-tokens.")
    try:
        return json.loads(txt)
    except json.JSONDecodeError as e:
        raise ValueError(f"bad JSON (finish_reason={finish}): {e}")


def classify_native(client, model, system_prompt, schema, video_file, user_text,
                    max_output_tokens=16384, thinking_budget=0, temperature=0.3,
                    use_schema=False, max_retries=4):
    config = _build_config(system_prompt, schema, max_output_tokens,
                           thinking_budget, temperature, use_schema)
    delay, last = 2.0, None
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=model, contents=[video_file, user_text], config=config)
            return _parse_response(resp), _usage(resp)
        except Exception as e:
            last = e
            if attempt < max_retries - 1:
                time.sleep(delay); delay *= 2
    raise last


def classify_frames(client, model, system_prompt, schema, frames_b64, user_text,
                    max_output_tokens=16384, thinking_budget=0, temperature=0.3,
                    use_schema=False, max_retries=4):
    """Optional apples-to-apples mode: send sampled frames instead of the video."""
    from google.genai import types
    import base64
    config = _build_config(system_prompt, schema, max_output_tokens,
                           thinking_budget, temperature, use_schema)
    parts = [user_text]
    for b64 in frames_b64:
        parts.append(types.Part.from_bytes(
            data=base64.b64decode(b64), mime_type="image/jpeg"))
    delay, last = 2.0, None
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=model, contents=parts, config=config)
            return _parse_response(resp), _usage(resp)
        except Exception as e:
            last = e
            if attempt < max_retries - 1:
                time.sleep(delay); delay *= 2
    raise last


def aggregate():
    rows = []
    for f in sorted(RESULTS_DIR.glob("[0-9]*.json")):
        r = json.loads(f.read_text())
        row = flatten_annotation(r)
        row["mode"] = r.get("mode")   # Gemini-only: video vs frames modality
        rows.append(row)
    if not rows:
        print("No Gemini results to aggregate yet.")
        return
    out = RESULTS_DIR / "_annotations_gemini.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Aggregated {len(rows)} Gemini annotations -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video-dir", type=Path, default=DEFAULT_VIDEO_DIR)
    ap.add_argument("--scope", choices=["annotated", "with_bare", "all"],
                    default="annotated")
    ap.add_argument("--model", default="gemini-3.5-flash",
                    help="e.g. gemini-3.5-flash (default) or gemini-3.5-pro")
    ap.add_argument("--mode", choices=["video", "frames"], default="video",
                    help="video=upload full mp4 (default); frames=sampled stills "
                         "(for apples-to-apples comparison with the OpenAI run)")
    ap.add_argument("--frames", type=int, default=12, help="frames mode only")
    ap.add_argument("--fps", type=float, default=0.0,
                    help="--mode frames only: sample at this many frames per "
                         "second (overrides fixed --frames). --fps 1 mirrors "
                         "Gemini's own native-video rate for a fair frames-vs-"
                         "video comparison. Capped by --fps-cap.")
    ap.add_argument("--fps-cap", type=int, default=90,
                    help="max frames per clip in --fps mode (safety cap)")
    ap.add_argument("--max-output-tokens", type=int, default=16384,
                    help="output cap (flash allows up to 65536); raise if truncation persists")
    ap.add_argument("--thinking-budget", type=int, default=0,
                    help="Gemini thinking tokens; 0 disables (default). "
                         "The -pro model requires >0, e.g. 512")
    ap.add_argument("--temperature", type=float, default=0.3,
                    help="small >0 value avoids greedy-decoding repetition loops "
                         "that truncate the JSON; use 0.0 only if loops don't recur")
    ap.add_argument("--use-schema", action="store_true",
                    help="force response_schema (constrained decoding). Default OFF: "
                         "on flash it over-generates enum arrays and truncates; the "
                         "default path uses JSON mode + prompt template + label "
                         "validation instead.")
    ap.add_argument("--keep-uploads", action="store_true",
                    help="don't delete uploaded files after each clip")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-caption", action="store_true",
                    help="ABLATION: do not pass caption/hashtag text (video only); "
                         "results go to results_gemini_nocap/")
    ap.add_argument("--tag", default="",
                    help="suffix the output dir to keep a run separate, e.g. "
                         "--tag fps1 -> results_gemini_fps1/")
    ap.add_argument("--results-dir", type=Path, default=None,
                    help="write results to this exact directory (overrides the "
                         "default and --tag)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--frames-from", type=Path, default=None,
                    help="CSV of video_id,n_frames: sample each clip at its own "
                         "planned count over the whole clip (overrides --fps)")
    args = ap.parse_args()
    if args.frames_from:
        from frames import load_frame_plan
        print(f"Frame plan: {len(load_frame_plan(args.frames_from))} clips "
              f"from {args.frames_from} (overrides --fps)")
        if args.mode != "frames":
            sys.exit("--frames-from needs --mode frames: native video ignores a frame plan")

    global RESULTS_DIR
    if args.results_dir:
        RESULTS_DIR = args.results_dir
    else:
        if args.no_caption:
            RESULTS_DIR = RESULTS_DIR.with_name(RESULTS_DIR.name + "_nocap")
        if args.tag:
            RESULTS_DIR = RESULTS_DIR.with_name(RESULTS_DIR.name + "_" + args.tag)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Writing results to {RESULTS_DIR}")
    if args.aggregate_only:
        aggregate(); return

    folders = discover(args.video_dir, args.scope)
    if args.limit:
        folders = folders[: args.limit]
    print(f"[Gemini/{args.mode}] scope={args.scope}: {len(folders)} folders, "
          f"model={args.model}")

    if args.dry_run:
        for name in folders:
            vid = video_id(name)
            mp4, thumb = find_media(args.video_dir / name, vid)
            done = (RESULTS_DIR / f"{vid}.json").exists()
            status = "done" if done else ("ok" if mp4 else "NO MP4")
            from frames import planned_frames
            pf = planned_frames(str(mp4)) if (mp4 and args.frames_from) else None
            print(f"  [{status:>7}] {(str(pf)+'f') if pf is not None else '':>4} {name}")
        print("\nDry run complete. No API calls.")
        return

    system_prompt = build_system_prompt()
    schema = build_gemini_schema()
    client = make_client()

    totals = {"done": 0, "skipped": 0, "failed": 0}
    for i, name in enumerate(folders, 1):
        vid = video_id(name)
        out_path = RESULTS_DIR / f"{vid}.json"
        if out_path.exists() and not args.overwrite:
            totals["skipped"] += 1
            continue

        folder_path = args.video_dir / name
        mp4, thumb = find_media(folder_path, vid)
        caption, hashtags, duration = load_metadata(folder_path, vid)
        if getattr(args, "no_caption", False):
            caption, hashtags = None, None
        human_tags = (name.split("-", 1)[1].split(":")
                      if "-" in name and not name.startswith("n-") else [])
        # schema-less path needs the JSON structure spelled out in the prompt
        user_text = build_gemini_user_text(
            caption, hashtags, duration, include_format=not args.use_schema)

        uploaded = None
        n_frames = None          # frames mode only; None for native video
        try:
            if args.mode == "video":
                if not mp4:
                    print(f"  [{i}/{len(folders)}] SKIP {vid}: no mp4")
                    totals["failed"] += 1
                    continue
                uploaded = upload_video(client, mp4)
                annotation, usage = classify_native(
                    client, args.model, system_prompt, schema, uploaded, user_text,
                    max_output_tokens=args.max_output_tokens,
                    thinking_budget=args.thinking_budget,
                    temperature=args.temperature, use_schema=args.use_schema)
            else:  # frames mode
                from frames import extract_frames
                frames_b64, probed = extract_frames(
                    str(mp4), sampling="fixed", n_frames=args.frames,
                    fps=args.fps, fps_cap=args.fps_cap)
                duration = duration or (round(probed) if probed else None)
                n_frames = len(frames_b64)   # record it: needed to prove the
                                             # comparison is frame-matched
                annotation, usage = classify_frames(
                    client, args.model, system_prompt, schema, frames_b64, user_text,
                    max_output_tokens=args.max_output_tokens,
                    thinking_budget=args.thinking_budget,
                    temperature=args.temperature, use_schema=args.use_schema)
        except Exception as e:
            print(f"  [{i}/{len(folders)}] FAIL {vid}: {e}")
            totals["failed"] += 1
            continue
        finally:
            if uploaded and not args.keep_uploads:
                try:
                    client.files.delete(name=uploaded.name)
                except Exception:
                    pass

        # schema-less path isn't enum-constrained, so drop any off-vocabulary labels
        dropped = 0
        if not args.use_schema:
            annotation, dropped = normalize_annotation(annotation)
        annotation = derive_fields(annotation)

        record = {
            "video_id": vid, "folder": name,
            "human_tags": [t.strip() for t in human_tags],
            "provider": "gemini", "model": args.model, "mode": args.mode,
            "n_frames": n_frames, "caption": caption, "duration": duration,
            "usage": usage, "labels_dropped": dropped, "annotation": annotation,
        }
        out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
        totals["done"] += 1
        extra = f", {dropped} bad labels dropped" if dropped else ""
        print(f"  [{i}/{len(folders)}] ok {vid} "
              f"(outcome={annotation.get('overall', {}).get('safety_outcome')}{extra})")

    print(f"\nDone: {totals['done']} classified, {totals['skipped']} skipped, "
          f"{totals['failed']} failed")
    aggregate()


if __name__ == "__main__":
    main()
