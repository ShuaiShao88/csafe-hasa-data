#!/usr/bin/env python3
"""
Split multi-scene TikTok clips into per-scene sub-clips.

Finds folders in tagged/ whose tag list contains 'multiscenes' (any spelling),
detects scene cuts with ffmpeg's scene-score filter, and writes each scene as
its own folder following the pipeline convention:

    tagged/<vid>_s01-<tags>/<vid>_s01.mp4     (+ copied info.json)

so every sub-clip becomes an independent annotation/classification unit. The
original folder is left untouched (rename it away or exclude 'multiscenes'
folders downstream once you're happy with the splits).

Rules:
  - scene threshold 0.30 (same as frames.py); merge cuts closer than --min-len
  - segments shorter than --min-len seconds are merged into their neighbor
  - re-encodes (libx264 veryfast, aac) so cuts are frame-accurate

Usage:
    python split_scenes.py --dry-run     # show planned segments
    python split_scenes.py               # actually split
"""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

TAGGED = Path(__file__).resolve().parents[2] / "tiktok_videos" / "tagged"
FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"
MULTI_RE = re.compile(r"multi ?sc[ei]n[cs]?es?", re.I)


def duration_of(path):
    out = subprocess.run(
        [FFPROBE, "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return None


def scene_cuts(path, threshold=0.30):
    proc = subprocess.run(
        [FFMPEG, "-nostdin", "-i", str(path),
         "-vf", f"select='gt(scene,{threshold})',showinfo",
         "-f", "null", "-"],
        capture_output=True, text=True)
    times = []
    for line in proc.stderr.splitlines():
        if "showinfo" in line and "pts_time:" in line:
            try:
                times.append(float(line.split("pts_time:", 1)[1].split()[0]))
            except (IndexError, ValueError):
                pass
    return sorted(set(times))


def build_segments(dur, cuts, min_len):
    bounds = [0.0] + [c for c in cuts if min_len < c < dur - 0.2] + [dur]
    # merge boundaries closer than min_len
    merged = [bounds[0]]
    for b in bounds[1:]:
        if b - merged[-1] >= min_len:
            merged.append(b)
    if merged[-1] < dur:
        merged[-1] = dur
    return [(merged[i], merged[i + 1]) for i in range(len(merged) - 1)]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-len", type=float, default=4.0,
                    help="minimum scene length in seconds (default 4)")
    ap.add_argument("--threshold", type=float, default=0.30)
    ap.add_argument("--max-scenes", type=int, default=12)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    folders = [d for d in sorted(TAGGED.iterdir())
               if d.is_dir() and "-" in d.name and MULTI_RE.search(d.name.split("-", 1)[1])]
    print(f"{len(folders)} multiscenes folders found")

    made = 0
    for d in folders:
        vid = d.name.split("-", 1)[0].strip()
        tags = d.name.split("-", 1)[1]
        clean_tags = ":".join(t for t in tags.split(":") if not MULTI_RE.fullmatch(t.strip()))
        mp4 = d / f"{vid}.mp4"
        if not mp4.exists():
            print(f"  !! {d.name}: no mp4, skipping")
            continue
        dur = duration_of(mp4)
        cuts = scene_cuts(mp4, args.threshold)
        segs = build_segments(dur, cuts, args.min_len)
        if len(segs) > args.max_scenes:
            # keep the first max_scenes-1, merge the rest into one final segment
            head = segs[: args.max_scenes - 1]
            segs = head + [(head[-1][1], dur)]
        print(f"\n{vid} ({dur:.0f}s): {len(cuts)} cuts -> {len(segs)} scenes "
              f"{[f'{a:.0f}-{b:.0f}s' for a, b in segs]}")
        if len(segs) < 2:
            print("   (single scene after merging — not split)")
            continue
        if args.dry_run:
            continue
        for i, (a, b) in enumerate(segs, 1):
            svid = f"{vid}_s{i:02d}"
            out_dir = TAGGED / f"{svid}-{clean_tags}"
            out_dir.mkdir(exist_ok=True)
            out_mp4 = out_dir / f"{svid}.mp4"
            subprocess.run(
                [FFMPEG, "-nostdin", "-loglevel", "error", "-y",
                 "-ss", f"{a:.3f}", "-to", f"{b:.3f}", "-i", str(mp4),
                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                 "-c:a", "aac", "-movflags", "+faststart", str(out_mp4)],
                check=True)
            # copy metadata so pipelines can read caption/url
            src_info = d / f"{vid}.info.json"
            if src_info.exists():
                meta = json.loads(src_info.read_text())
                meta["parent_video_id"] = vid
                meta["scene_index"] = i
                meta["scene_span_s"] = [round(a, 2), round(b, 2)]
                meta["duration"] = round(b - a)
                (out_dir / f"{svid}.info.json").write_text(json.dumps(meta))
            made += 1
            print(f"   wrote {out_dir.name}/{svid}.mp4 ({b-a:.0f}s)")

    print(f"\nDone. {made} scene clips created." + (" (dry run)" if args.dry_run else ""))


if __name__ == "__main__":
    main()
