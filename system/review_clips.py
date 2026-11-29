"""
=========================================================
REVIEW CLIPS  (short browser-friendly videos for the Event review page)
=========================================================
The long MFU CCTV files are H.265 (HEVC). OpenCV reads them fine, but Chrome / Edge / VS Code
cannot show H.265 video (sound only). So for every registered event (and every DEBUG Run-off-road /
Head-on episode) we cut a short H.264 clip from the ORIGINAL video:  3 s before -> 3 s after (max 20 s).

  runs/<run>/clips/event_001.mp4
  runs/<run>/debug_runoff/episode_001.mp4
  runs/<run>/debug_headon/episode_001.mp4

The dashboard plays these clips; if a clip is missing it falls back to the original video.

Run:
  python review_clips.py                 -> all runs that still miss clips
  python review_clips.py --run <run_id>  -> one run
New runs make their clips automatically at the end of the run (risk_system.py).

Needs:  pip install imageio-ffmpeg      (a small package that contains ffmpeg)
=========================================================
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RUNS_DIR = BASE_DIR / "runs"
ZONES_DIR = BASE_DIR / "zones"

BEFORE_S = 3.0
AFTER_S = 3.0
MAX_CLIP_S = 20.0
CLIP_WIDTH = 1280
# H.264 encoders to try, in order (the first one that works is used)
ENCODERS = [
    ["-c:v", "libx264", "-preset", "veryfast", "-crf", "26"],
    ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "28"],      # NVIDIA GPU
    ["-c:v", "h264_mf"],                                          # Windows built-in encoder
]
_working_encoder = None


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def cut_clip(ffmpeg, video, start_s, end_s, out_path):
    """Cut [start-3 s, end+3 s] from the original video and save it as H.264 (no sound)."""
    global _working_encoder
    start = max(0.0, start_s - BEFORE_S)
    duration = min(MAX_CLIP_S, (end_s + AFTER_S) - start)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    encoders = [_working_encoder] if _working_encoder else ENCODERS
    for enc in encoders:
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", str(video), "-t", f"{duration:.2f}",
               "-vf", f"scale={CLIP_WIDTH}:-2", "-pix_fmt", "yuv420p", *enc, "-an", "-movflags", "+faststart",
               str(out_path)]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
            _working_encoder = enc
            return True
    return False


def video_of_run(run_dir):
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    return BASE_DIR / summary["video"]


def make_clips_for_run(run_dir, ffmpeg=None, quiet=False):
    """Make the missing clips of one run. Returns the number of new clips."""
    ffmpeg = ffmpeg or ffmpeg_exe()
    if ffmpeg is None:
        print("[review clips] imageio-ffmpeg is not installed -> run:  pip install imageio-ffmpeg")
        return 0
    if not (run_dir / "summary.json").exists():
        return 0
    video = video_of_run(run_dir)
    if not video.exists():
        print(f"[review clips] video not found: {video}")
        return 0

    jobs = []
    for ev in read_csv(run_dir / "events.csv"):
        out = run_dir / "clips" / f"event_{int(ev['event_id']):03d}.mp4"
        jobs.append((ev, out))
    for name in ("debug_runoff", "debug_headon"):             # DEBUG CV episodes (risk_system.DEBUG_EPISODE_CLASSES)
        for ep in read_csv(run_dir / f"{name}_episodes.csv"):
            out = run_dir / name / f"episode_{int(ep['episode']):03d}.mp4"
            jobs.append((ep, out))
    jobs = [(row, out) for row, out in jobs if not out.exists()]

    made = 0
    for i, (row, out) in enumerate(jobs, 1):
        start = float(row["start_s"])
        end = float(row["end_s"]) if row.get("end_s") else start
        if cut_clip(ffmpeg, video, start, end, out):
            made += 1
        elif made == 0 and i == 1:
            print("[review clips] ffmpeg could not make an H.264 clip (no working encoder).")
            return 0
        if not quiet and (i % 20 == 0 or i == len(jobs)):
            print(f"[review clips] {run_dir.name}: {i}/{len(jobs)}")
    return made


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="run folder name, e.g. landao_1600_30min_20261028_055456")
    args = parser.parse_args()
    ffmpeg = ffmpeg_exe()
    if ffmpeg is None:
        print("imageio-ffmpeg is not installed. Run:  pip install imageio-ffmpeg")
        return
    runs = [RUNS_DIR / args.run] if args.run else sorted(p for p in RUNS_DIR.iterdir() if p.is_dir())
    total = 0
    for run_dir in runs:
        total += make_clips_for_run(run_dir, ffmpeg)
    print(f"Done: {total} new clips.")


if __name__ == "__main__":
    main()
