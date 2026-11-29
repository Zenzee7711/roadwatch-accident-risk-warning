"""
=========================================================
CLEAN OLD RUNS  (frees disk space in runs/)
=========================================================
Keeps, for every clip AND every ML model (SMOTE / Random Oversampling):
  - the newest run that processed the whole clip
  - every run that has reviews (review.csv)  -> your evaluation work is never deleted
Deletes all other run folders (test runs, stopped runs, runs of removed clips).

Run:  python clean_old_runs.py          (shows the list and asks before deleting)
=========================================================
"""

import json
import shutil
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parent / "runs"


def folder_size_mb(path):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def main():
    runs = sorted(p for p in RUNS_DIR.iterdir() if p.is_dir()) if RUNS_DIR.exists() else []
    newest_full = {}
    for run in runs:
        summary_path = run / "summary.json"
        if not summary_path.exists():
            continue
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        if s.get("start_seconds", 0) == 0 and (s.get("status") == "finished" or s["processed_seconds"] >= 0.95 * s["video_seconds"]):
            key = (s["clip_key"], s.get("ml_model", "smote"))     # old runs (no model saved) = SMOTE
            if key not in newest_full or run.name[-15:] > newest_full[key].name[-15:]:
                newest_full[key] = run

    keep = set(newest_full.values()) | {run for run in runs if (run / "review.csv").exists()}
    delete = [run for run in runs if run not in keep]

    print("KEEP:")
    for run in sorted(keep):
        print("   ", run.name, "(reviewed)" if (run / "review.csv").exists() else "(newest whole-clip run)")
    if not delete:
        print("Nothing to delete.")
        return
    total = sum(folder_size_mb(r) for r in delete)
    print(f"DELETE {len(delete)} old runs ({total:.0f} MB):")
    for run in delete:
        print("   ", run.name)
    if input("Delete these folders? (y/n): ").strip().lower() == "y":
        for run in delete:
            shutil.rmtree(run)
        print("Deleted.")
    else:
        print("Nothing deleted.")


if __name__ == "__main__":
    main()
