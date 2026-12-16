#!/usr/bin/env python3
"""
Classify construction-safety clips with an OPEN-SOURCE VLM served locally
(vLLM / SGLang), across the CSafe v5 taxonomy.

Open-source VLMs are served behind an OpenAI-compatible /v1/chat/completions
endpoint, so this runner reuses the OpenAI message shape, the shared v5 prompt,
and the same derive/flatten logic as the commercial runners. Everything the
comparison depends on is identical; only the endpoint and model change.

Structured output: most open VLMs cannot honour a strict JSON schema, so this
path defaults to SCHEMA-LESS (JSON structure in the prompt +
normalize_annotation() to drop off-vocabulary labels) — the same approach the
Claude and Gemini runners use. Pass --use-schema to try the server's guided
decoding (vLLM supports response_format json_schema on recent versions).

Serving the models (8x H200 example)
------------------------------------
vLLM must be told how many images a single prompt may carry — the default is 1,
which silently breaks multi-frame requests. Set --limit-mm-per-prompt to at
least the frame count you intend to send.

  # Qwen3-VL-235B-A22B (MoE: 235B total / 22B active — fast on H200s)
  vllm serve Qwen/Qwen3-VL-235B-A22B-Instruct \
      --tensor-parallel-size 8 --max-model-len 128000 \
      --limit-mm-per-prompt '{"image": 96}' --port 8000

  # InternVL3-78B. Context is 65,536 (max_position_embeddings) — NOT 128K; vLLM
  # rejects a larger --max-model-len. 448x448 tiles at 256 tok/tile, and
  # max_dynamic_patch defaults to 12 (13 tiles = 3328 tok/frame -> 90 frames
  # would need ~300K). Only mdp=1 (256 tok/frame, ~28K for 90 frames) fits; mdp=2
  # preserves the 16:9 aspect but caps you at 76 frames, breaking frame-matching.
  # --trust-remote-code is REQUIRED (custom modeling code in the repo). A
  # "trust_remote_code ... is ignored" warning during config load comes from
  # HuggingFace's Auto* loader — keep the flag anyway or startup fails.
  vllm serve OpenGVLab/InternVL3-78B \
      --tensor-parallel-size 2 --max-model-len 65536 --trust-remote-code \
      --limit-mm-per-prompt '{"image": 96}' \
      --mm-processor-kwargs '{"max_dynamic_patch": 1}' --port 8000

  # Llama-4 multimodal
  vllm serve meta-llama/Llama-4-Scout-17B-16E-Instruct \
      --tensor-parallel-size 8 --max-model-len 128000 \
      --limit-mm-per-prompt '{"image": 96}' --port 8000

Run:
    python src/oss_classify.py --model Qwen/Qwen3-VL-235B-A22B-Instruct \
        --base-url http://localhost:8000/v1 --tag qwen3vl \
        --fps 1 --fps-cap 90 --limit 3            # smoke test
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

from prompts import (build_system_prompt, build_user_content,
                     build_json_format_instructions)
from taxonomy import (build_json_schema, derive_fields, flatten_annotation,
                      normalize_annotation)
from frames import extract_frames, thumbnail_b64, FFmpegMissing
from openai_classify import (discover, video_id, load_metadata, find_media,
                             DEFAULT_VIDEO_DIR)

RESULTS_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = None          # set in main() from --tag / --results-dir


class _NonRetryable(Exception):
    """Deterministic failure — retrying re-sends every frame for nothing."""


def make_client(base_url, api_key):
    try:
        from openai import OpenAI
    except ImportError:
        sys.exit("openai SDK not installed. Run: pip install openai")
    # vLLM ignores the key but the SDK requires a non-empty string.
    return OpenAI(base_url=base_url, api_key=api_key or "EMPTY", timeout=600.0)


def _extract_json(txt):
    """Parse a JSON object out of the model text, tolerating ``` fences, leading
    prose, AND trailing content after the object.

    Open VLMs are chattier than the commercial models: some emit the annotation
    and then keep going ("Here's my reasoning: ...", or a second JSON object).
    Slicing first-'{' to last-'}' swallows that trailer and json.loads fails with
    "Extra data: line N column 1". raw_decode() instead stops at the end of the
    first complete object and ignores whatever follows.
    """
    s = (txt or "").strip()
    if s.startswith("```"):
        parts = s.split("```")
        if len(parts) > 1:
            s = parts[1]
            if s.lstrip().lower().startswith("json"):
                s = s.lstrip()[4:]
    s = s.strip()

    dec = json.JSONDecoder()
    start = s.find("{")
    while start != -1:
        try:
            obj, _end = dec.raw_decode(s, start)
        except ValueError:
            pass
        else:
            if isinstance(obj, dict):
                return obj
        start = s.find("{", start + 1)

    # Deterministic at temperature 0, so retrying would re-send every frame and
    # get the same text back. Keep a snippet: it is the only record of what the
    # model actually said, since a failed clip writes no result JSON.
    raise _NonRetryable(
        f"no parseable JSON object in response; first 300 chars: {s[:300]!r}")


def classify_one(client, model, system_prompt, content, schema=None,
                 temperature=0.0, max_tokens=4096, max_retries=4,
                 system_in_user=False):
    if system_in_user:
        # Some open VLM chat templates (InternVL's, for one) cannot combine a
        # system message with list-form multimodal content and fail server-side
        # with "can only concatenate str (not \"list\") to str". Folding the
        # system prompt into the user turn as a leading text block avoids the
        # system role entirely without changing what the model reads.
        messages = [{"role": "user",
                     "content": [{"type": "text", "text": system_prompt}] + content}]
    else:
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": content}]
    kwargs = dict(
        model=model,
        max_tokens=max_tokens,
        messages=messages,
    )
    # Open models are served locally, so a pinned temperature is both allowed
    # and desirable for reproducibility.
    if temperature is not None:
        kwargs["temperature"] = temperature
    if schema is not None:
        kwargs["response_format"] = schema

    delay, last = 2.0, None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(**kwargs)
            choice = resp.choices[0]
            if choice.finish_reason == "length":
                raise _NonRetryable("truncated (finish_reason=length) — "
                                    "raise --max-tokens")
            data = _extract_json(choice.message.content)
            u = resp.usage
            usage = {
                "prompt_tokens": getattr(u, "prompt_tokens", None),
                "completion_tokens": getattr(u, "completion_tokens", None),
                "total_tokens": getattr(u, "total_tokens", None),
            }
            return data, usage
        except _NonRetryable:
            raise
        except Exception as e:
            last = e
            if attempt < max_retries - 1:
                time.sleep(delay); delay *= 2
    raise last


def preflight_model(client, base_url, model):
    """Fail immediately if the server is not serving this exact model id.

    vLLM matches --model verbatim against the name it was launched with, so a
    mismatch returns 404 "The model does not exist" on EVERY request. That is a
    configuration error, never transient, but it arrives through the same
    exception path as a network blip - so the retry loop would re-extract frames
    and retry four times per clip, crawling through all 200 and failing every one.
    Check once, up front, and print what the server actually offers.
    """
    try:
        ids = [m.id for m in client.models.list().data]
    except Exception as e:
        sys.exit(f"Cannot reach an OpenAI-compatible server at {base_url}\n"
                 f"  {type(e).__name__}: {e}\n"
                 f"  Is vLLM running, and is --base-url pointing at its port?\n"
                 f"  Check with: curl -s {base_url.rstrip('/')}/models")
    if model not in ids:
        offered = "\n".join(f"     {i}" for i in ids) or "     (none)"
        sys.exit(f"The server at {base_url} is NOT serving '{model}'.\n"
                 f"  It is serving:\n{offered}\n"
                 f"  Either pass --model with one of those exact ids, or start "
                 f"vLLM for the model you want on its own port.\n"
                 f"  A different model may be occupying this port from an earlier "
                 f"run - check before assuming the server is the one you started.")
    print(f"[preflight] server at {base_url} is serving {model}")


def check_not_mixing_clip_sets(results_dir, video_dir, folders, overwrite):
    """Refuse to add results from a DIFFERENT clip set into an existing folder.

    Resume-by-default means a wrong --results-dir/--tag is silently harmless-looking:
    every clip already has a .json, so all 200 are skipped, the run "succeeds" in
    seconds, and the aggregated CSV is the OLD clip set's answers under the new
    experiment's name. That is exactly the mistake to fear now that a full-clip set
    and a scenario-1 (trimmed) set both exist, because their durations differ.

    So compare the duration recorded in existing results against the clip on disk.
    """
    if overwrite:
        return
    existing = sorted(results_dir.glob("[0-9]*.json"))
    if not existing:
        return
    from frames import probe_duration
    checked = mismatched = 0
    examples = []
    for p in existing[:40]:
        try:
            rec = json.loads(p.read_text())
        except Exception:
            continue
        was = rec.get("duration")
        name = rec.get("folder") or ""
        if not was or name not in folders:
            continue
        mp4, _ = find_media(video_dir / name, video_id(name))
        now = probe_duration(str(mp4)) if mp4 else None
        if not now:
            continue
        checked += 1
        if abs(float(was) - now) > 1.0:
            mismatched += 1
            if len(examples) < 5:
                examples.append(f"     {name[:44]:44} stored {float(was):6.1f}s  "
                                f"on disk {now:6.1f}s")
    if checked and mismatched > max(1, checked // 10):
        sys.exit(
            f"REFUSING TO RUN: {results_dir} already holds results for a DIFFERENT "
            f"clip set\n  {mismatched}/{checked} sampled clips have a different "
            f"duration than --video-dir {video_dir}\n" + "\n".join(examples) +
            "\n\n  Those results would be silently kept (resume skips finished "
            "clips) and reported as this run's.\n"
            "  Point --results-dir at a folder for THIS clip set, e.g.\n"
            "     --results-dir results_4th/results_oss_<tag>\n"
            "  or pass --overwrite if you really mean to replace them.")


def aggregate():
    rows = []
    for f in sorted(RESULTS_DIR.glob("[0-9]*.json")):
        try:
            rows.append(flatten_annotation(json.loads(f.read_text())))
        except Exception:
            continue
    if not rows:
        print("No results to aggregate yet.")
        return
    out = RESULTS_DIR / "_annotations_oss.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Aggregated {len(rows)} annotations -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help="model id as served, e.g. Qwen/Qwen3-VL-235B-A22B-Instruct")
    ap.add_argument("--base-url", default=os.environ.get(
        "OSS_VLM_BASE_URL", "http://localhost:8000/v1"),
        help="OpenAI-compatible endpoint (vLLM/SGLang). Default localhost:8000/v1")
    ap.add_argument("--api-key", default=os.environ.get("OSS_VLM_API_KEY", "EMPTY"))
    ap.add_argument("--tag", default=None,
                    help="short name for the output dir: results_oss_<tag>/ "
                         "(default: derived from --model)")
    ap.add_argument("--results-dir", type=Path, default=None,
                    help="exact output directory (overrides --tag)")
    ap.add_argument("--video-dir", type=Path, default=DEFAULT_VIDEO_DIR)
    ap.add_argument("--scope", choices=["annotated", "with_bare", "all"],
                    default="annotated", help="legacy tagged layout only")
    ap.add_argument("--sampling", choices=["adaptive", "fixed", "scene"],
                    default="adaptive")
    ap.add_argument("--frames", type=int, default=12, help="for --sampling fixed")
    ap.add_argument("--fps", type=float, default=0.0,
                    help="sample at this many frames/second (overrides --sampling). "
                         "Must not exceed the server's --limit-mm-per-prompt.")
    ap.add_argument("--fps-cap", type=int, default=90,
                    help="max frames/clip in --fps mode. Keep <= the server's "
                         "--limit-mm-per-prompt image budget.")
    ap.add_argument("--max-width", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="pinned at 0 for reproducibility; set to None-like -1 to omit")
    ap.add_argument("--system-in-user", action="store_true",
                    help="fold the system prompt into the user turn instead of "
                         "sending a system message. REQUIRED for InternVL, whose "
                         "chat template errors with 'can only concatenate str "
                         "(not \"list\") to str' when a system message accompanies "
                         "multimodal content. The model reads identical text.")
    ap.add_argument("--use-schema", action="store_true",
                    help="send response_format json_schema (vLLM guided decoding). "
                         "Default OFF: most open VLMs handle the prompt template "
                         "better than constrained decoding.")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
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

    global RESULTS_DIR
    if args.results_dir:
        RESULTS_DIR = args.results_dir
    else:
        tag = args.tag or args.model.split("/")[-1].lower().replace(".", "-")
        RESULTS_DIR = RESULTS_ROOT / f"results_oss_{tag}"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Writing results to {RESULTS_DIR}")

    if args.aggregate_only:
        aggregate(); return

    if not args.video_dir.is_dir():
        sys.exit(f"--video-dir does not exist: {args.video_dir}")
    folders = discover(args.video_dir, args.scope)
    if not folders:
        # Commonest setup mistake: --video-dir points at a PARENT of the clips.
        # discover() only sees .mp4 files sitting directly inside it, so say so
        # and name the subdirectories that actually hold them.
        hits = {}
        for root, _dirs, files in os.walk(args.video_dir):
            n = sum(1 for f in files if f.lower().endswith(".mp4"))
            if n:
                hits[root] = n
        msg = [f"No clips found in {args.video_dir}",
               "  discover() only looks for .mp4 files directly inside --video-dir."]
        if hits:
            msg.append("  Found .mp4 files in these subdirectories — point --video-dir at one:")
            for p, n in sorted(hits.items(), key=lambda kv: -kv[1])[:5]:
                msg.append(f"     {n:>4} clips   --video-dir {p}")
        else:
            msg.append("  No .mp4 files anywhere under it either — check the upload.")
        sys.exit("\n".join(msg))
    if args.limit:
        folders = folders[: args.limit]
    print(f"[OSS] {args.model} @ {args.base_url}: {len(folders)} clips")

    if args.dry_run:
        from frames import (adaptive_n_frames, fps_n_frames, probe_duration,
                            _require_ffmpeg)
        # Without ffprobe every duration reads as unknown and the frame estimate
        # silently falls back to --fps-cap for every clip — a plausible-looking
        # but wrong number. Fail loudly instead.
        try:
            _require_ffmpeg()
        except FFmpegMissing as e:
            sys.exit(f"{e}\n  (frame extraction and duration probing both need it; "
                     f"on Debian/Ubuntu: sudo apt-get install -y ffmpeg, "
                     f"or: conda install -c conda-forge ffmpeg)")
        planned, unknown = 0, 0
        for name in folders:
            vid = video_id(name)
            mp4, _ = find_media(args.video_dir / name, vid)
            dur = probe_duration(str(mp4)) if mp4 else None
            if dur is None:
                unknown += 1
            from frames import planned_frames
            pf = planned_frames(str(mp4)) if mp4 else None
            nf = (pf if pf is not None
                  else fps_n_frames(dur, args.fps, args.fps_cap) if args.fps > 0
                  else args.frames if args.sampling == "fixed"
                  else adaptive_n_frames(dur))
            planned += nf
            done = (RESULTS_DIR / f"{vid}.json").exists()
            print(f"  [{'done' if done else 'ok':>4}] {nf:>3}f  "
                  f"{(f'{dur:.1f}s' if dur else '?s'):>7}  {name}")
        print(f"\nDry run: ~{planned} frames across {len(folders)} clips. No API calls.")
        if unknown:
            print(f"WARNING: {unknown}/{len(folders)} clips had an unreadable duration, "
                  f"so their frame count fell back to --fps-cap ({args.fps_cap}). "
                  f"That inflates the estimate and would send duplicate frames on a "
                  f"real run — check that the .mp4 files are intact and readable.")
        print(f"Ensure the server was started with --limit-mm-per-prompt "
              f'\'{{"image": {max(args.fps_cap, args.frames)}}}\' or higher.')
        return

    check_not_mixing_clip_sets(RESULTS_DIR, args.video_dir, set(folders),
                               args.overwrite)

    system_prompt = build_system_prompt()
    schema = build_json_schema() if args.use_schema else None
    client = make_client(args.base_url, args.api_key)
    preflight_model(client, args.base_url, args.model)

    totals = {"done": 0, "skipped": 0, "failed": 0, "in_tok": 0, "out_tok": 0}
    failures = []
    for i, name in enumerate(folders, 1):
        vid = video_id(name)
        out_path = RESULTS_DIR / f"{vid}.json"
        if out_path.exists() and not args.overwrite:
            totals["skipped"] += 1
            continue

        folder_path = args.video_dir / name
        mp4, thumb = find_media(folder_path, vid)
        caption, hashtags, duration = load_metadata(folder_path, vid)
        caption, hashtags = None, None          # content-only, always

        frames_b64 = []
        try:
            if mp4:
                frames_b64, probed = extract_frames(
                    str(mp4), sampling=args.sampling, n_frames=args.frames,
                    max_width=args.max_width, fps=args.fps, fps_cap=args.fps_cap)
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
            failures.append({"video_id": vid, "error": "no usable media"})
            continue

        content = build_user_content(None, None, None, frames_b64)
        if not args.use_schema:
            content.append({"type": "text",
                            "text": build_json_format_instructions()})
        try:
            annotation, usage = classify_one(
                client, args.model, system_prompt, content, schema=schema,
                temperature=(None if args.temperature < 0 else args.temperature),
                max_tokens=args.max_tokens,
                system_in_user=args.system_in_user)
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            print(f"  [{i}/{len(folders)}] FAIL {vid}: {msg[:160]}")
            totals["failed"] += 1
            failures.append({"video_id": vid, "error": msg,
                             "n_frames": len(frames_b64)})
            continue

        dropped = 0
        if not args.use_schema:
            annotation, dropped = normalize_annotation(annotation)
        annotation = derive_fields(annotation)

        record = {
            "video_id": vid, "folder": name, "human_tags": [],
            "provider": "open_source", "model": args.model,
            "base_url": args.base_url, "n_frames": len(frames_b64),
            "caption": None, "duration": duration,
            "usage": usage, "labels_dropped": dropped, "annotation": annotation,
        }
        out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
        totals["done"] += 1
        totals["in_tok"] += usage.get("prompt_tokens") or 0
        totals["out_tok"] += usage.get("completion_tokens") or 0
        extra = f", {dropped} bad labels dropped" if dropped else ""
        print(f"  [{i}/{len(folders)}] ok {vid} ({len(frames_b64)}f, "
              f"outcome={annotation.get('safety_outcome')}{extra})")

    print(f"\nDone: {totals['done']} classified, {totals['skipped']} skipped, "
          f"{totals['failed']} failed; {totals['in_tok']:,} in / "
          f"{totals['out_tok']:,} out tokens")
    if failures:
        fp = RESULTS_DIR / "_failures.json"
        fp.write_text(json.dumps(failures, indent=2))
        print(f"\n{len(failures)} clip(s) failed — reasons in {fp.name}:")
        for f in failures[:10]:
            print(f"   {f['video_id']}: {f['error'][:110]}")
        if len(failures) > 10:
            print(f"   ... and {len(failures)-10} more")
        print("Re-run the same command to retry just these.")
        print("If the error mentions image limits, restart the server with a "
              "higher --limit-mm-per-prompt image budget.")
    aggregate()


if __name__ == "__main__":
    main()
