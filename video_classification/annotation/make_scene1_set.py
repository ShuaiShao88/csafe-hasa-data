#!/usr/bin/env python3
"""Build a scenario-1-only clip set, so the models see what the annotator saw.

Human annotators are told to judge only the FIRST scenario in each clip, but the
frame sampler spreads frames across the WHOLE clip. On any clip holding more than
one scenario the models therefore saw material the annotator ignored. Trimming
each clip to its first scenario removes that mismatch.

    python annotation/make_scene1_set.py --dry-run          # show what would change
    python annotation/make_scene1_set.py                    # write the trimmed set

Reads annotation/scene1_cuts.csv, which must contain: clip, dur,
first_scene_start, first_scene_end, tier, approved. The window is
[first_scene_start, first_scene_end) - a start above 0 skips an intro (title
card, logo, or a presenter talking to camera) so the kept segment is the first
CONSTRUCTION scenario, matching the annotator instruction. Only rows whose `approved` column is 1 are
trimmed; everything else is copied whole. That default is deliberate - the
automatic cut proposals are right roughly half the time on single-scenario clips
shot from several angles, so they must be eyeballed before use. Verify them with:

    python sheets_cut.py <video_dir> scene1_cuts.csv sheet 8

then set approved=1 on the rows whose cut is correct (and fix
`first_scene_end` by hand where it is close but off).

Re-encodes rather than stream-copies: a keyframe-aligned copy would silently
shift the cut by up to a couple of seconds, which is the whole quantity we are
trying to control.
"""
import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuts", type=Path, default=HERE / "clips.csv")
    ap.add_argument("--src", type=Path, default=HERE / "human_set_200_videos_masked")
    ap.add_argument("--dst", type=Path, default=HERE / "human_set_200_videos_scene1")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--crf", type=int, default=20)
    args = ap.parse_args()

    if not args.cuts.exists():
        sys.exit(f"missing {args.cuts}")
    rows = list(csv.DictReader(open(args.cuts)))
    if "approved" not in rows[0]:
        print("NOTE: scene1_cuts.csv has no 'approved' column — nothing will be "
              "trimmed. Add it and set 1 on the cuts you have verified.")

    args.dst.mkdir(parents=True, exist_ok=True)
    trimmed = copied = 0
    saved = 0.0
    for r in rows:
        src = args.src / r["clip"]
        dst = args.dst / r["clip"]
        if not src.exists():
            print(f"  MISSING {r['clip']}")
            continue
        dur = float(r["dur"])
        start = float(r.get("first_scene_start") or 0)
        end = float(r["first_scene_end"])
        keep = end - start
        do_trim = (r.get("approved", "").strip() == "1"
                   and keep > 0.5 and (start > 0.05 or end < dur - 0.15))
        if do_trim:
            saved += dur - keep
            trimmed += 1
            intro = f"skip {start:5.1f}s  " if start > 0.05 else " " * 13
            print(f"  trim  {r['clip'][:40]:40} {intro}keep {start:6.1f}-{end:6.1f}s "
                  f"({keep:5.1f}s of {dur:6.1f}s)")
            if not args.dry_run:
                # -ss before -i seeks fast; -t is then relative to that point.
                subprocess.run(
                    ["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
                     "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{keep:.3f}",
                     "-c:v", "libx264", "-crf", str(args.crf),
                     "-preset", "veryfast", "-an", str(dst)], check=False)
        else:
            copied += 1
            if not args.dry_run:
                shutil.copy2(src, dst)

    nf = lambda s: max(1, min(90, round(s)))
    before = sum(nf(float(r["dur"])) for r in rows)
    after = sum(nf((float(r["first_scene_end"]) - float(r.get("first_scene_start") or 0))
                   if r.get("approved", "").strip() == "1" else float(r["dur"]))
                for r in rows)
    print(f"\n{trimmed} trimmed, {copied} copied whole")
    print(f"footage removed: {saved/60:.1f} min")
    print(f"frames @ --fps 1 --fps-cap 90: {before:,} -> {after:,}")
    if args.dry_run:
        print("\n(dry run — nothing written)")
    else:
        print(f"\nWrote {args.dst}")
        print("Then re-run every model against this folder with --video-dir "
              f"{args.dst.name}, and use a NEW --tag / results root so the "
              "existing full-clip results stay intact for comparison.")


if __name__ == "__main__":
    main()
