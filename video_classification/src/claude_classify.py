#!/usr/bin/env python3
"""
Classify construction-safety TikTok clips with Anthropic Claude (vision).

Third provider alongside the OpenAI and Gemini pipelines. Claude has no native
video input, so — like the OpenAI path — it classifies from sampled frames
(reusing frames.py adaptive sampling). The differentiator here is the model and
provider, not the modality.

Everything else is shared so results are comparable:
  - same 10-dimension taxonomy / controlled vocabulary (taxonomy.py)
  - same system prompt / labeling rules (prompts.py)
  - same folder discovery + metadata (imported from openai_classify.py)
Structured output is enforced via the Messages API `output_config.format`
(JSON schema), reusing the same inner schema as the OpenAI strict path.

Outputs go to results_claude/ so the three models' per-clip annotations line up.

Setup (one time):
    pip install anthropic
    export ANTHROPIC_API_KEY=sk-ant-...
    brew install ffmpeg          # frame extraction

Run:
    python claude_classify.py --scope annotated --limit 3     # smoke test
    python claude_classify.py --scope annotated               # full run
    python claude_classify.py --scope annotated --model claude-haiku-4-5   # cheaper
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

from prompts import (build_system_prompt, build_claude_content,
                     build_json_format_instructions)
from taxonomy import (build_claude_output_format, derive_fields,
                      flatten_annotation, normalize_annotation)
from frames import extract_frames, thumbnail_b64, FFmpegMissing
from openai_classify import (discover, video_id, load_metadata, find_media,
                             DEFAULT_VIDEO_DIR)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results_claude"
MANIFEST = RESULTS_DIR / "_batch_manifest.json"


def make_client():
    try:
        import anthropic
    except ImportError:
        sys.exit("anthropic SDK not installed. Run: pip install anthropic")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set. export ANTHROPIC_API_KEY=sk-ant-...")
    return anthropic.Anthropic()


class _NonRetryable(Exception):
    """A failure that will recur identically on retry (refusal, truncation).

    Retrying these re-sends every frame for nothing — at ~1 frame/second that
    is ~19k input tokens per attempt, so a refused clip would otherwise burn
    4x the cost to fail 4 times.
    """


def _extract_json(txt):
    """Parse a JSON object from the model text. Tolerates ```json fences / stray
    prose around it (needed for the schema-less path, where the output is not
    grammar-constrained)."""
    try:
        return json.loads(txt)
    except Exception:
        pass
    s = txt.strip()
    if s.startswith("```"):
        s = s.split("```", 2)[1]
        if s.lstrip().lower().startswith("json"):
            s = s.lstrip()[4:]
    i, j = s.find("{"), s.rfind("}")
    if i != -1 and j != -1 and j > i:
        return json.loads(s[i:j + 1])
    raise ValueError("no JSON object in response")


def classify_one(client, model, system_prompt, output_format, content,
                 thinking=False, effort=None, max_tokens=4096, max_retries=4):
    kwargs = dict(
        model=model,
        max_tokens=max_tokens,
        # Prompt caching: the system prompt (role + research context + full
        # controlled vocabulary) is byte-identical on every clip, so mark it as a
        # cacheable prefix. After the first call writes it, subsequent calls in the
        # same ~5-min window read it at ~0.1x instead of full price. NOTE: the
        # cached prefix must exceed the model's minimum (Opus/Haiku 4096 tokens,
        # Sonnet 4.6 2048) or it silently won't cache — verify via the cache_*
        # totals printed at the end of a run.
        system=[{"type": "text", "text": system_prompt,
                 "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": content}],
    )
    # output_format=None -> schema-LESS (JSON described in the prompt). The strict
    # json_schema path compiles the whole schema into one decoding grammar, which
    # exceeds Anthropic's grammar-size cap for the 15-dimension v5 schema on Opus
    # ("compiled grammar is too large"). Schema-less avoids compilation entirely;
    # normalize_annotation() then drops any off-vocabulary labels.
    if output_format is not None:
        output_config = {"format": output_format}
        if effort:
            output_config["effort"] = effort
        kwargs["output_config"] = output_config
    if thinking:
        kwargs["thinking"] = {"type": "adaptive", "display": "summarized"}

    delay, last = 2.0, None
    for attempt in range(max_retries):
        try:
            resp = client.messages.create(**kwargs)
            if resp.stop_reason == "refusal":
                cat = getattr(getattr(resp, "stop_details", None), "category", None)
                raise _NonRetryable(f"model refused (category={cat})")
            if resp.stop_reason == "max_tokens":
                raise _NonRetryable("truncated (max_tokens) — raise --max-tokens")
            txt = next((b.text for b in resp.content if b.type == "text"), None)
            if not txt:
                raise ValueError("no text block in response")
            data = _extract_json(txt)
            u = resp.usage
            usage = {
                "input_tokens": u.input_tokens,
                "output_tokens": u.output_tokens,
                "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", None),
                "cache_creation_input_tokens": getattr(
                    u, "cache_creation_input_tokens", None),
            }
            return data, usage
        except _NonRetryable:
            raise                      # deterministic — don't pay to fail again
        except Exception as e:
            last = e
            if attempt < max_retries - 1:
                time.sleep(delay); delay *= 2
    raise last


def aggregate():
    rows = [flatten_annotation(json.loads(f.read_text()))
            for f in sorted(RESULTS_DIR.glob("[0-9]*.json"))]
    if not rows:
        print("No Claude results to aggregate yet.")
        return
    out = RESULTS_DIR / "_annotations_claude.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"Aggregated {len(rows)} Claude annotations -> {out}")


# --------------------------------------------------------------------------- #
# Message Batches API (50% cheaper; async, ends within ~1h, max 24h).
# Two phases: `submit` builds requests from the same frames + prompt and uploads
# them; `fetch` polls and writes per-clip JSON in the SAME format as the live
# path, then aggregates. A manifest records the batch ids + per-clip metadata so
# `fetch` doesn't need to re-open the videos.
# --------------------------------------------------------------------------- #
def prepare_content(folder_path, name, vid, args):
    """Extract frames + metadata for one clip (shared by live and batch).
    Returns (content, meta) or (None, None) if no usable media."""
    mp4, thumb = find_media(folder_path, vid)
    caption, hashtags, duration = load_metadata(folder_path, vid)
    if getattr(args, "no_caption", False):
        caption, hashtags = None, None
    human_tags = (name.split("-", 1)[1].split(":")
                  if "-" in name and not name.startswith("n-") else [])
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
        print(f"  frame error {vid}: {e}")
    if not frames_b64 and thumb:
        try:
            frames_b64 = [thumbnail_b64(str(thumb), max_width=args.max_width)]
        except Exception:
            pass
    if not frames_b64:
        return None, None
    content = build_claude_content(caption, hashtags, duration, frames_b64)
    if not getattr(args, "use_schema", False):
        content.append({"type": "text", "text": build_json_format_instructions()})
    meta = {"folder": name, "human_tags": [t.strip() for t in human_tags],
            "caption": caption, "duration": duration, "n_frames": len(frames_b64)}
    return content, meta


def _request_params(args, system_prompt, output_format, content):
    params = {
        "model": args.model,
        "max_tokens": args.max_tokens,
        "system": [{"type": "text", "text": system_prompt,
                    "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": content}],
    }
    if output_format is not None:      # strict schema; else schema-less (see classify_one)
        oc = {"format": output_format}
        if args.effort:
            oc["effort"] = args.effort
        params["output_config"] = oc
    return params


def submit_batches(client, folders, args, system_prompt, output_format):
    # chunk to stay under the per-batch limits (100k requests / 256MB);
    # base64 frames dominate size, so cap on bytes well below 256MB.
    MAX_REQ, MAX_BYTES = 1000, 180 * 1024 * 1024
    manifest = {"model": args.model, "batches": [], "clips": {}}
    pending, approx = [], 0

    def flush():
        nonlocal pending, approx
        if not pending:
            return
        batch = client.messages.batches.create(requests=pending)
        manifest["batches"].append(batch.id)
        print(f"  submitted {batch.id}  ({len(pending)} clips, "
              f"~{approx // (1024*1024)} MB)")
        pending, approx = [], 0

    for name in folders:
        vid = video_id(name)
        if (RESULTS_DIR / f"{vid}.json").exists() and not args.overwrite:
            continue
        content, meta = prepare_content(args.video_dir / name, name, vid, args)
        if content is None:
            print(f"  SKIP {vid}: no usable media")
            continue
        size = sum(len(b["source"]["data"]) for b in content if b["type"] == "image")
        if pending and (len(pending) >= MAX_REQ or approx + size > MAX_BYTES):
            flush()
        pending.append({"custom_id": vid,
                        "params": _request_params(args, system_prompt,
                                                  output_format, content)})
        approx += size
        manifest["clips"][vid] = meta
    flush()

    MANIFEST.write_text(json.dumps(manifest, indent=2))
    n = len(manifest["clips"])
    print(f"\nSubmitted {len(manifest['batches'])} batch(es), {n} clips "
          f"(billed at 50%). Manifest -> {MANIFEST.name}")
    if n:
        print("Batches usually finish within ~1h (max 24h). Then run:\n"
              "  python src/claude_classify.py --batch fetch")


def fetch_batches(client, args):
    if not MANIFEST.exists():
        sys.exit(f"No manifest at {MANIFEST}. Run --batch submit first.")
    manifest = json.loads(MANIFEST.read_text())
    clips = manifest.get("clips", {})
    written = 0
    for bid in manifest.get("batches", []):
        b = client.messages.batches.retrieve(bid)
        rc = b.request_counts
        print(f"  {bid}: {b.processing_status} "
              f"(ok={rc.succeeded} err={rc.errored} processing={rc.processing})")
        if b.processing_status != "ended":
            print("    not finished — re-run --batch fetch later.")
            continue
        for result in client.messages.batches.results(bid):
            vid = result.custom_id
            if result.result.type != "succeeded":
                print(f"    {vid}: {result.result.type}")
                continue
            msg = result.result.message
            txt = next((blk.text for blk in msg.content if blk.type == "text"), None)
            if not txt:
                print(f"    {vid}: no text block")
                continue
            try:
                annotation = _extract_json(txt)
            except Exception as e:
                print(f"    {vid}: bad JSON ({e})")
                continue
            annotation, _ = normalize_annotation(annotation)   # no-op if strict
            annotation = derive_fields(annotation)
            u = msg.usage
            meta = clips.get(vid, {})
            record = {
                "video_id": vid, "folder": meta.get("folder"),
                "human_tags": meta.get("human_tags", []),
                "provider": "anthropic", "model": manifest.get("model", args.model),
                "n_frames": meta.get("n_frames"), "caption": meta.get("caption"),
                "duration": meta.get("duration"),
                "usage": {
                    "input_tokens": u.input_tokens,
                    "output_tokens": u.output_tokens,
                    "cache_read_input_tokens": getattr(
                        u, "cache_read_input_tokens", None),
                    "cache_creation_input_tokens": getattr(
                        u, "cache_creation_input_tokens", None),
                },
                "annotation": annotation,
            }
            (RESULTS_DIR / f"{vid}.json").write_text(
                json.dumps(record, indent=2, ensure_ascii=False))
            written += 1
    print(f"\nWrote {written} clip results from batches.")
    if written:
        aggregate()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video-dir", type=Path, default=DEFAULT_VIDEO_DIR)
    ap.add_argument("--scope", choices=["annotated", "with_bare", "all"],
                    default="annotated")
    ap.add_argument("--model", default="claude-opus-4-8",
                    help="claude-opus-4-8 (default), claude-sonnet-4-6, or "
                         "claude-haiku-4-5 (cheaper for a large benchmark)")
    ap.add_argument("--sampling", choices=["adaptive", "fixed", "scene"],
                    default="adaptive")
    ap.add_argument("--frames", type=int, default=12, help="for --sampling fixed")
    ap.add_argument("--max-width", type=int, default=512)
    ap.add_argument("--fps", type=float, default=0.0,
                    help="if > 0, sample at this many frames per second "
                         "(overrides --sampling). --fps 1 matches Gemini's "
                         "native video rate. Capped by --fps-cap.")
    ap.add_argument("--fps-cap", type=int, default=90,
                    help="max frames per clip in --fps mode (safety cap; keeps "
                         "long clips under Anthropic's per-request image limit)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--thinking", action="store_true",
                    help="enable adaptive thinking (more accurate, more tokens)")
    ap.add_argument("--effort", choices=["low", "medium", "high", "max"],
                    default=None, help="reasoning effort (default API setting)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-caption", action="store_true",
                    help="ABLATION: do not pass caption/hashtag text (frames only); "
                         "results go to results_claude_nocap/")
    ap.add_argument("--tag", default="",
                    help="suffix the output dir to keep a run separate, e.g. "
                         "--tag fps1 -> results_claude_fps1/")
    ap.add_argument("--results-dir", type=Path, default=None,
                    help="write results to this exact directory (overrides the "
                         "default and --tag)")
    ap.add_argument("--use-schema", action="store_true",
                    help="force strict structured output (constrained decoding). "
                         "Default OFF: the 15-dimension v5 schema exceeds "
                         "Anthropic's compiled-grammar cap on Opus ('grammar too "
                         "large'); the default path uses JSON mode + prompt "
                         "template + label validation instead. Strict may still "
                         "work on smaller models (haiku/sonnet).")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--batch", choices=["submit", "fetch"], default=None,
                    help="submit clips as a 50%%-off Message Batch, or fetch + "
                         "write completed batch results")
    ap.add_argument("--frames-from", type=Path, default=None,
                    help="CSV of video_id,n_frames: sample each clip at its own "
                         "planned count over the whole clip (overrides --fps)")
    args = ap.parse_args()
    if args.frames_from:
        from frames import load_frame_plan
        print(f"Frame plan: {len(load_frame_plan(args.frames_from))} clips "
              f"from {args.frames_from} (overrides --fps)")

    global RESULTS_DIR, MANIFEST
    if args.results_dir:
        RESULTS_DIR = args.results_dir
    else:
        if args.no_caption:
            RESULTS_DIR = RESULTS_DIR.with_name(RESULTS_DIR.name + "_nocap")
        if args.tag:
            RESULTS_DIR = RESULTS_DIR.with_name(RESULTS_DIR.name + "_" + args.tag)
    MANIFEST = RESULTS_DIR / "_batch_manifest.json"   # follows the (possibly retagged) dir
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Writing results to {RESULTS_DIR}")
    if args.aggregate_only:
        aggregate(); return

    folders = discover(args.video_dir, args.scope)
    if args.limit:
        folders = folders[: args.limit]
    print(f"[Claude] scope={args.scope}: {len(folders)} folders, model={args.model}")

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

    # None -> schema-less (default); strict schema only with --use-schema.
    output_format = build_claude_output_format() if args.use_schema else None

    if args.batch:
        client = make_client()
        if args.batch == "submit":
            submit_batches(client, folders, args,
                           build_system_prompt(), output_format)
        else:
            fetch_batches(client, args)
        return

    system_prompt = build_system_prompt()
    client = make_client()

    totals = {"done": 0, "skipped": 0, "failed": 0, "in_tok": 0, "out_tok": 0,
              "cache_read": 0, "cache_write": 0}
    failures = []          # written to _failures.json so gaps are diagnosable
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

        content = build_claude_content(caption, hashtags, duration, frames_b64)
        if not args.use_schema:
            content.append({"type": "text", "text": build_json_format_instructions()})
        try:
            annotation, usage = classify_one(
                client, args.model, system_prompt, output_format, content,
                thinking=args.thinking, effort=args.effort,
                max_tokens=args.max_tokens)
        except Exception as e:
            print(f"  [{i}/{len(folders)}] FAIL {vid}: {e}")
            totals["failed"] += 1
            failures.append({"video_id": vid, "error": f"{type(e).__name__}: {e}",
                             "n_frames": len(frames_b64)})
            continue
        dropped = 0
        if not args.use_schema:
            annotation, dropped = normalize_annotation(annotation)
        annotation = derive_fields(annotation)

        record = {
            "video_id": vid, "folder": name,
            "human_tags": [t.strip() for t in human_tags],
            "provider": "anthropic", "model": args.model,
            "n_frames": len(frames_b64), "caption": caption, "duration": duration,
            "usage": usage, "annotation": annotation,
        }
        out_path.write_text(json.dumps(record, indent=2, ensure_ascii=False))
        totals["done"] += 1
        totals["in_tok"] += usage.get("input_tokens") or 0
        totals["out_tok"] += usage.get("output_tokens") or 0
        totals["cache_read"] += usage.get("cache_read_input_tokens") or 0
        totals["cache_write"] += usage.get("cache_creation_input_tokens") or 0
        extra = f", {dropped} bad labels dropped" if dropped else ""
        print(f"  [{i}/{len(folders)}] ok {vid} "
              f"(outcome={annotation.get('safety_outcome')}{extra})")

    print(f"\nDone: {totals['done']} classified, {totals['skipped']} skipped, "
          f"{totals['failed']} failed; {totals['in_tok']} in / {totals['out_tok']} out tokens")
    print(f"Prompt cache: {totals['cache_read']} read / {totals['cache_write']} "
          f"written tokens"
          + ("  (0 read → prefix below the model's cache minimum; see notes)"
             if totals["cache_read"] == 0 and totals["done"] > 1 else ""))
    if failures:
        fpath = RESULTS_DIR / "_failures.json"
        fpath.write_text(json.dumps(failures, indent=2))
        print(f"\n{len(failures)} clip(s) failed — reasons written to {fpath.name}:")
        for f in failures[:10]:
            print(f"   {f['video_id']}: {f['error'][:100]}")
        if len(failures) > 10:
            print(f"   ... and {len(failures)-10} more (see {fpath.name})")
        print("Re-run the same command to retry just these (existing results are skipped).")
    aggregate()


if __name__ == "__main__":
    main()
