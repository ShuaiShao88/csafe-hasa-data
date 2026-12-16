"""
Frame extraction from .mp4 clips using ffmpeg/ffprobe.

Samples N frames evenly across the clip, scales them down, and returns them
as base64-encoded JPEGs ready to embed in an OpenAI vision request.

Requires ffmpeg + ffprobe on PATH (macOS: `brew install ffmpeg`).
"""

import base64
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile


class FFmpegMissing(RuntimeError):
    pass


def _require_ffmpeg():
    """Both binaries are needed: ffmpeg extracts frames, ffprobe reads duration
    (without it every clip silently falls back to the frame cap)."""
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            how = ("brew install ffmpeg" if sys.platform == "darwin" else
                   "sudo apt-get install -y ffmpeg   # or: conda install -c "
                   "conda-forge ffmpeg   # or a static build in ~/bin")
            raise FFmpegMissing(
                f"'{tool}' not found on PATH. Install it with: {how}\n"
                f"  If it IS installed, this shell may not have it on PATH — "
                f"a new terminal/tmux window does not inherit an "
                f"`export PATH=...` from another session. Check with: "
                f"which ffmpeg ffprobe")


def probe_duration(video_path):
    """Return clip duration in seconds (float), or None if unavailable."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "json", video_path],
            capture_output=True, text=True, check=True,
        )
        return float(json.loads(out.stdout)["format"]["duration"])
    except Exception:
        return None


def _b64_jpeg(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def adaptive_n_frames(duration, seconds_per_frame=4, min_frames=8, max_frames=16):
    """Frames to sample for a clip: ~1 every `seconds_per_frame`s, clamped.

    The 211 annotated clips run median 42s / mean 53s (max 340s), so a fixed
    small count under-samples temporal dimensions (unsafe acts, hazard events,
    scene/perspective changes). Scaling with duration keeps coverage roughly
    constant. At image detail:"low" each frame is a flat ~85 tokens, so the
    extra frames are cheap.
    """
    if not duration or duration <= 0:
        return min_frames
    return max(min_frames, min(max_frames, round(duration / seconds_per_frame)))


# --------------------------------------------------------------------------- #
# Per-clip frame plan (the frame-matched condition)
# --------------------------------------------------------------------------- #
# When a plan is loaded (runner flag --frames-from), each clip is sampled at its
# own planned frame count, spread uniformly over the WHOLE clip, and --fps is
# ignored. This is how the frame-matched condition gives a full clip exactly the
# number of frames its scenario-1 version received, so that frame budget and
# content scope can be separated. The sampling method itself (midpoints of N
# equal segments) is the same one every other condition uses.
FRAME_PLAN = {}


def load_frame_plan(csv_path):
    """Load `video_id,n_frames` rows. Returns the plan."""
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            FRAME_PLAN[r["video_id"].strip()] = int(r["n_frames"])
    if not FRAME_PLAN:
        raise ValueError(f"frame plan {csv_path} is empty")
    return FRAME_PLAN


def planned_frames(video_path):
    """Planned frame count for this clip, or None when no plan is loaded.

    Files are named '<row>_<video_id>.mp4', so both the stem and the stem without
    its row prefix are tried. A loaded plan that does not cover a clip is an
    error: silently falling back to --fps would contaminate the condition.
    """
    if not FRAME_PLAN:
        return None
    stem = os.path.splitext(os.path.basename(str(video_path)))[0]
    for key in (stem, re.sub(r"^\d+_", "", stem, count=1)):
        if key in FRAME_PLAN:
            return FRAME_PLAN[key]
    raise KeyError(f"frame plan has no entry for {stem}")


def fps_n_frames(duration, fps, fps_cap):
    """Frames to sample at a fixed rate of `fps` frames/second, capped.

    `fps=1.0` matches Gemini's native 1-frame-per-second video sampling. The
    cap is a hard safety limit: at 1 fps a 5-minute clip would otherwise be 300
    images — beyond per-request image limits and very expensive. When the cap
    bites, frames are still spread uniformly across the WHOLE clip (just sparser
    than the requested rate), never truncated to the first `fps_cap` seconds.
    """
    if not duration or duration <= 0:
        return fps_cap
    return max(1, min(fps_cap, round(duration * fps)))


def _uniform_timestamps(duration, n_frames):
    """Midpoints of n equal segments (avoids black intro/outro frames)."""
    return [duration * (i + 0.5) / n_frames for i in range(n_frames)]


def _grab_at(video_path, ts, out, max_width, jpeg_quality):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
         "-ss", f"{ts:.3f}", "-i", video_path, "-frames:v", "1",
         "-vf", f"scale='min({max_width},iw)':-2",
         "-q:v", str(jpeg_quality), out],
        check=False,
    )
    return os.path.exists(out) and os.path.getsize(out) > 0


def _scene_timestamps(video_path, scene_threshold=0.3):
    """Timestamps of detected scene cuts via ffmpeg's scene-score filter.

    Returns a sorted list of seconds where the visual content changes sharply
    (good for TikTok clips with hard cuts / stacked scenes). May be empty for
    single-shot clips.
    """
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "info", "-i", video_path,
         "-vf", f"select='gt(scene,{scene_threshold})',showinfo",
         "-f", "null", "-"],
        capture_output=True, text=True, check=False,
    )
    times = []
    for line in proc.stderr.splitlines():
        if "showinfo" in line and "pts_time:" in line:
            try:
                seg = line.split("pts_time:", 1)[1].split()[0]
                times.append(float(seg))
            except (IndexError, ValueError):
                continue
    return sorted(set(times))


def extract_frames(video_path, n_frames=None, max_width=512, jpeg_quality=4,
                   sampling="adaptive", seconds_per_frame=4,
                   min_frames=8, max_frames=16, scene_threshold=0.3,
                   fps=None, fps_cap=90):
    """Extract frames as base64 JPEG strings.

    sampling:
      "adaptive" - uniform sampling, count scaled to duration (default).
      "fixed"    - uniform sampling, exactly `n_frames` (n_frames required).
      "scene"    - sample at detected scene cuts, then top up uniformly to the
                   target count so short single-shot clips still get coverage.

    fps:
      When set (> 0), overrides `sampling` and samples at `fps` frames/second
      (uniformly across the clip), capped at `fps_cap` frames. `fps=1.0` matches
      Gemini's native video rate. Use this to pin all runners to a common,
      explicit frame rate for a fair cross-model comparison.

    Returns (frames_b64, duration).
    """
    _require_ffmpeg()
    duration = probe_duration(video_path)

    planned = planned_frames(video_path)
    if planned is not None:            # frame-matched condition: plan overrides fps
        use_fps, sampling = False, "fixed"
    else:
        use_fps = bool(fps and fps > 0)
    if planned is not None:
        target = planned
    elif use_fps:
        target = fps_n_frames(duration, fps, fps_cap)
    elif sampling == "fixed":
        target = n_frames or min_frames
    else:
        target = adaptive_n_frames(duration, seconds_per_frame,
                                   min_frames, max_frames)

    with tempfile.TemporaryDirectory() as tmp:
        # Decide the set of timestamps to grab.
        if duration and duration > 0:
            timestamps = []
            if sampling == "scene" and not use_fps:
                cuts = _scene_timestamps(video_path, scene_threshold)
                # bias each cut slightly forward to land inside the new scene
                timestamps = [min(c + 0.3, duration - 0.05) for c in cuts]
                timestamps = timestamps[:max_frames]
                if len(timestamps) < target:
                    # top up with uniform samples to reach the target count
                    timestamps += _uniform_timestamps(
                        duration, target - len(timestamps))
                timestamps = sorted(set(round(t, 2) for t in timestamps))
            else:
                timestamps = _uniform_timestamps(duration, target)

            for i, ts in enumerate(timestamps):
                out = os.path.join(tmp, f"f{i:03d}.jpg")
                if _grab_at(video_path, ts, out, max_width, jpeg_quality):
                    frames_files = out  # noqa: F841
        else:
            # Unknown duration: periodic grab at the requested rate (fps mode)
            # or 1fps otherwise, capped at the target count.
            rate = fps if use_fps else 1
            pattern = os.path.join(tmp, "f%03d.jpg")
            subprocess.run(
                ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", video_path,
                 "-vf", f"fps={rate},scale='min({max_width},iw)':-2",
                 "-frames:v", str(target), "-q:v", str(jpeg_quality), pattern],
                check=False,
            )

        frames = [_b64_jpeg(os.path.join(tmp, f))
                  for f in sorted(os.listdir(tmp))]
        return frames, duration


def thumbnail_b64(image_path, max_width=512):
    """Fallback: encode an existing thumbnail (.jpg/.image) as base64 JPEG.

    Used when ffmpeg frame extraction yields nothing. Re-encodes via ffmpeg if
    available so non-jpeg '.image' files become valid JPEG; otherwise returns
    the raw bytes base64-encoded (works if the file is already a JPEG).
    """
    if shutil.which("ffmpeg"):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "thumb.jpg")
            subprocess.run(
                ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", image_path,
                 "-vf", f"scale='min({max_width},iw)':-2", "-q:v", "4", out],
                check=False,
            )
            if os.path.exists(out) and os.path.getsize(out) > 0:
                return _b64_jpeg(out)
    return _b64_jpeg(image_path)
