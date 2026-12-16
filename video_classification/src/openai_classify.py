#!/usr/bin/env python3
"""
Classify construction-safety clips across the CSafe v5 taxonomy using the OpenAI
vision API (gpt-5.5 by default).

For each clip it:
  1. extracts N evenly-spaced frames from the .mp4 (ffmpeg) — content-only, no
     caption/social text is sent (matches the masked human ground truth)
  2. sends the frames to the model with a strict JSON schema
  3. derives risk_severity / safety_outcome / adjudication_flag from the codes
  4. writes results/<id>.json  (one annotation per clip)
Finally it aggregates everything into results/_annotations.csv and
results/_annotations.jsonl.

Setup (one time):
    pip install -r requirements.txt      # openai SDK
    brew install ffmpeg
    export OPENAI_API_KEY=sk-...

Run (defaults to the masked 200-clip human ground-truth set):
    python src/openai_classify.py                 # full run
    python src/openai_classify.py --limit 3       # smoke test on 3 clips
    python src/openai_classify.py --dry-run       # list work, no API calls
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

from prompts import build_system_prompt, build_user_content
from taxonomy import build_json_schema, derive_fields, flatten_annotation
from frames import extract_frames, thumbnail_b64, FFmpegMissing

# Default to the MASKED 200-clip human ground-truth set (content-only: burned-in
# captions blurred, no .info.json sidecars). Its files are flat '<row>_<id>.mp4',
# and discover() auto-detects that layout. Pass --video-dir to point at the legacy
# tagged tiktok_videos folders instead.
DEFAULT_VIDEO_DIR = (
    Path(__file__).resolve().parent.parent / "annotation" / "human_set_200_videos_masked"
)
LEGACY_VIDEO_DIR = Path(__file__).resolve().parent.parent.parent / "tiktok_videos"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results_openai"


# --------------------------------------------------------------------------- #
# Folder discovery
# --------------------------------------------------------------------------- #

def folder_category(name):
    if name.startswith("n-"):
        return "non_related"
    if "-" in name:
        return "construction_safety"   # reviewed + annotated
    return "unreviewed"                 # plain numeric id


# Discovery supports two on-disk layouts, auto-detected by discover():
#   "masked"  — flat '<row>_<id>[_sNN].mp4' files (the masked human_set_200 set)
#   "folders" — legacy tagged folders under tiktok_videos, each with sidecars
_LAYOUT = "folders"


def _detect_layout(video_dir):
    """masked = .mp4 files sitting directly in video_dir; else tagged folders."""
    for entry in os.listdir(video_dir):
        if entry.lower().endswith(".mp4") and (video_dir / entry).is_file():
            return "masked"
    return "folders"


def _is_masked_name(name):
    return str(name).lower().endswith(".mp4")


def video_id(name):
    """Stable clip id for results/<id>.json and for joining to the human sheet.
    Masked flat layout: '<row>_<id>[_sNN].mp4' -> '<id>[_sNN]' (row prefix and
    '.mp4' stripped), matching the Expert-sheet video_id column. Tagged-folder
    layout: the numeric TikTok id before any '-label'."""
    if _is_masked_name(name):
        return re.sub(r"^\d+_", "", name[:-4])
    base = name[2:] if name.startswith("n-") else name
    return base.split("-", 1)[0].strip()


def discover(video_dir, scope):
    global _LAYOUT
    _LAYOUT = _detect_layout(video_dir)
    if _LAYOUT == "masked":
        # Fixed ground-truth benchmark set — scope is not applicable.
        return sorted(e for e in os.listdir(video_dir)
                      if _is_masked_name(e) and (video_dir / e).is_file())
    wanted = {
        "annotated": {"construction_safety"},
        "with_bare": {"construction_safety", "unreviewed"},
        "all": {"construction_safety", "unreviewed", "non_related"},
    }[scope]
    out = []
    for entry in sorted(os.listdir(video_dir)):
        p = video_dir / entry
        if not p.is_dir():
            continue
        if folder_category(entry) in wanted:
            out.append(entry)
    return out


def load_metadata(folder_path, vid):
    # Masked flat layout: folder_path is the .mp4 itself and there is no sidecar
    # info.json -> content-only (nothing to read).
    if _is_masked_name(folder_path):
        return None, None, None
    info = folder_path / f"{vid}.info.json"
    caption = hashtags = duration = None
    if info.exists():
        try:
            d = json.loads(info.read_text())
            caption = d.get("description") or d.get("title")
            duration = d.get("duration")
            if caption:
                hashtags = [w for w in caption.split() if w.startswith("#")]
        except Exception:
            pass
    return caption, hashtags, duration


def find_media(folder_path, vid):
    # Masked flat layout: folder_path is the .mp4 file itself (no thumbnail).
    if _is_masked_name(folder_path):
        p = Path(folder_path)
        return (p if p.exists() else None), None
    mp4 = folder_path / f"{vid}.mp4"
    thumb = None
    for ext in (".jpg", ".image", ".jpeg", ".png", ".webp"):
        cand = folder_path / f"{vid}{ext}"
        if cand.exists():
            thumb = cand
            break
    return (mp4 if mp4.exists() else None), thumb


# --------------------------------------------------------------------------- #
# OpenAI call
# --------------------------------------------------------------------------- #

def make_client():
    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("openai SDK not installed. Run: pip install openai")
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set. export OPENAI_API_KEY=sk-...")
    return OpenAI()


def classify_one(client, model, system_prompt, schema, content,
                 temperature=None, max_retries=4):
    kwargs = dict(
        model=model,
        response_format=schema,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ],
    )
    # Only pin temperature when asked. gpt-5.x / reasoning models reject any value
    # other than the default (1) and 400 on temperature=0; leaving it unset lets
    # every model use its default. If a pinned value is rejected we drop it and retry.
    if temperature is not None:
        kwargs["temperature"] = temperature
    delay = 2.0
    last_err = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(**kwargs)
            data = json.loads(resp.choices[0].message.content)
            usage = resp.usage
            return data, {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            }
        except Exception as e:  # network / rate limit / transient
            last_err = e
            if "temperature" in str(e).lower() and "temperature" in kwargs:
                kwargs.pop("temperature")   # model forbids non-default temp; retry unset
                continue
            if attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2
    raise last_err


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #

def _join(x):
    if isinstance(x, list):
        return "; ".join(str(i) for i in x)
    return "" if x is None else str(x)


def aggregate():
    rows = []
    for f in sorted(RESULTS_DIR.glob("*.json")):
        if f.name.startswith("_"):
            continue
        try:
            r = json.loads(f.read_text())
        except Exception:
            continue
        rows.append(flatten_annotation(r))
    if not rows:
        print("No per-video results to aggregate yet.")
        return
    csv_path = RESULTS_DIR / "_annotations.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    jsonl_path = RESULTS_DIR / "_annotations.jsonl"
    with open(jsonl_path, "w") as f:
        for f2 in sorted(RESULTS_DIR.glob("*.json")):
            if f2.name.startswith("_"):
                continue
            f.write(f2.read_text().strip().replace("\n", " ") + "\n")
    print(f"Aggregated {len(rows)} annotations -> {csv_path}")
    print(f"                              -> {jsonl_path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video-dir", type=Path, default=DEFAULT_VIDEO_DIR)
    ap.add_argument("--scope", choices=["annotated", "with_bare", "all"],
                    default="annotated",
                    help="only applies to the legacy tagged tiktok_videos layout: "
                         "annotated=211 reviewed; with_bare=+unreviewed; all=+n-. "
                         "Ignored for the masked flat set (the default).")
    ap.add_argument("--model", default="gpt-5.5",
                    help="OpenAI vision model (default gpt-5.5). Older frame models "
                         "like gpt-4o also work; pair those with --temperature 0.")
    ap.add_argument("--temperature", type=float, default=None,
                    help="pin sampling temperature (e.g. 0 for gpt-4o determinism). "
                         "Left UNSET by default because gpt-5.x/reasoning models "
                         "reject any non-default value.")
    ap.add_argument("--sampling", choices=["adaptive", "fixed", "scene"],
                    default="adaptive",
                    help="adaptive=~1 frame/4s clamped 8-16 (default); "
                         "fixed=exactly --frames; scene=sample at scene cuts")
    ap.add_argument("--frames", type=int, default=12,
                    help="frame count for --sampling fixed")
    ap.add_argument("--seconds-per-frame", type=int, default=4,
                    help="adaptive/scene: target one frame per N seconds")
    ap.add_argument("--min-frames", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=16)
    ap.add_argument("--fps", type=float, default=0.0,
                    help="if > 0, sample at this many frames per second "
                         "(overrides --sampling). --fps 1 matches Gemini's "
                         "native video rate. Capped by --fps-cap.")
    ap.add_argument("--fps-cap", type=int, default=90,
                    help="max frames per clip in --fps mode (safety cap; keeps "
                         "long clips under per-request image limits)")
    ap.add_argument("--scene-threshold", type=float, default=0.3,
                    help="scene mode: ffmpeg scene-change sensitivity (0-1)")
    ap.add_argument("--max-width", type=int, default=512)
    ap.add_argument("--limit", type=int, default=0, help="0 = no limit")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-classify even if results/<id>.json exists")
    ap.add_argument("--no-caption", action="store_true",
                    help="ABLATION: do not pass caption/hashtag text to the model "
                         "(frames only); results go to <results>_nocap/")
    ap.add_argument("--tag", default="",
                    help="suffix the output dir to keep a run separate, e.g. "
                         "--tag fps1 -> results_openai_fps1/")
    ap.add_argument("--results-dir", type=Path, default=None,
                    help="write results to this exact directory (overrides the "
                         "default and --tag)")
    ap.add_argument("--dry-run", action="store_true",
                    help="list what would be processed; no frame extraction or API calls")
    ap.add_argument("--aggregate-only", action="store_true",
                    help="just rebuild the CSV/JSONL from existing results")
    ap.add_argument("--frames-from", type=Path, default=None,
                    help="CSV of video_id,n_frames: sample each clip at its own "
                         "planned count over the whole clip (overrides --fps)")
    args = ap.parse_args()
    if args.frames_from:
        from frames import load_frame_plan
        print(f"Frame plan: {len(load_frame_plan(args.frames_from))} clips "
              f"from {args.frames_from} (overrides --fps)")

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
        aggregate()
        return

    if not args.video_dir.is_dir():
        sys.exit(f"Video dir not found: {args.video_dir}")

    folders = discover(args.video_dir, args.scope)
    if args.limit:
        folders = folders[: args.limit]
    print(f"Scope={args.scope}: {len(folders)} folders from {args.video_dir}")

    if args.dry_run:
        from frames import adaptive_n_frames, fps_n_frames, probe_duration
        planned = 0
        for name in folders:
            vid = video_id(name)
            folder_path = args.video_dir / name
            mp4, thumb = find_media(folder_path, vid)
            _, _, duration = load_metadata(folder_path, vid)
            if duration is None and mp4:      # masked set has no sidecar; probe it
                duration = probe_duration(str(mp4))
            status = "ok" if mp4 else ("thumb-only" if thumb else "NO MEDIA")
            done = (RESULTS_DIR / f"{vid}.json").exists()
            from frames import planned_frames
            pf = planned_frames(str(mp4)) if mp4 else None
            if pf is not None:
                nf = pf
            elif args.fps > 0:
                nf = fps_n_frames(duration, args.fps, args.fps_cap)
            elif args.sampling == "fixed":
                nf = args.frames
            else:
                nf = adaptive_n_frames(duration, args.seconds_per_frame,
                                       args.min_frames, args.max_frames)
            planned += nf if mp4 else 1
            dur_s = f"{duration}s" if duration else "?s"
            print(f"  [{'done' if done else status:>10}] {nf:>2}f  {dur_s:>5}  {name}")
        print(f"\nDry run complete ({'frame-plan' if args.frames_from else args.sampling} sampling): "
              f"~{planned} frames total across {len(folders)} clips. No API calls.")
        return

    system_prompt = build_system_prompt()
    schema = build_json_schema()
    client = make_client()

    totals = {"done": 0, "skipped": 0, "failed": 0, "tokens": 0}
    t0 = time.time()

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

        # Frames (fall back to thumbnail if extraction fails / no mp4)
        frames_b64 = []
        try:
            if mp4:
                frames_b64, probed = extract_frames(
                    str(mp4),
                    n_frames=args.frames,
                    max_width=args.max_width,
                    sampling=args.sampling,
                    seconds_per_frame=args.seconds_per_frame,
                    min_frames=args.min_frames,
                    max_frames=args.max_frames,
                    scene_threshold=args.scene_threshold,
                    fps=args.fps,
                    fps_cap=args.fps_cap,
                )
                if probed:
                    duration = duration or round(probed)
        except FFmpegMissing as e:
            sys.exit(str(e))
        except Exception as e:
            print(f"  [{i}/{len(folders)}] frame error {vid}: {e}")
        if not frames_b64 and thumb:
            try:
                frames_b64 = [thumbnail_b64(str(thumb), max_width=args.max_width)]
            except Exception:
                pass
        if not frames_b64:
            print(f"  [{i}/{len(folders)}] SKIP {vid}: no usable media")
            totals["failed"] += 1
            continue

        content = build_user_content(caption, hashtags, duration, frames_b64)
        try:
            annotation, usage = classify_one(
                client, args.model, system_prompt, schema, content,
                temperature=args.temperature)
        except Exception as e:
            print(f"  [{i}/{len(folders)}] FAIL {vid}: {e}")
            totals["failed"] += 1
            continue
        annotation = derive_fields(annotation)

        record = {
            "video_id": vid,
            "folder": name,
            "human_tags": [t.strip() for t in human_tags],
            "model": args.model,
            "n_frames": len(frames_b64),
            "caption": caption,
            "duration": duration,
            "usage": usage,
            "annotation": annotation,
        }
        out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
        totals["done"] += 1
        totals["tokens"] += usage["total_tokens"]
        print(f"  [{i}/{len(folders)}] ok {vid} "
              f"({usage['total_tokens']} tok, outcome="
              f"{annotation.get('overall', {}).get('safety_outcome')})")

    dt = time.time() - t0
    print(f"\nDone: {totals['done']} classified, {totals['skipped']} skipped, "
          f"{totals['failed']} failed, {totals['tokens']} tokens, {dt:.0f}s")
    aggregate()


if __name__ == "__main__":
    main()
