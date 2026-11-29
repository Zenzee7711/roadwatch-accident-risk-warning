"""
=========================================================
SIMPLE FULL-SYSTEM EVALUATION (human review of registered events)
=========================================================
How it works:
  1. Freeze the zones and settings, run every clip completely (run_all_clips.bat).
     The evaluation always uses the NEWEST whole-clip run of each clip = the current zones + settings.
  2. Check the events on the dashboard. Two ways:
       - "Review sample" page: a fixed random sample (15 events per risk class, spread over the
         clips like the events are). Fast, and fair: the sample is drawn by the computer, not picked.
       - "Event review" page: every event of one run.
     Both save the marks in runs/<run>/review.csv:
        correct = "Agree"    on screen: a real risky situation of that risk class was there
        wrong   = "Disagree" on screen: no such risky situation (false alarm)
        (review.csv keeps the values correct / wrong, so older reviews still count)
        unsure  = cannot decide (not used in precision)
  3. python evaluate.py  (or the "Evaluation" page)  -> tables + evaluation/progress3_report.html

What we measure (easy to explain):
  PRECISION         = agree / (agree + disagree)   "when the system warns, does the reviewer agree?"
                      Per risk class from the checked events. The overall precision weights every
                      class by how many events it has (so it estimates the precision of ALL events,
                      even if we only checked a sample). The 95 % range shows how sure we are:
                      few checked events -> wide range; every event checked -> no range.
  CLASSES CONFIRMED = risk classes with at least one correct event
  LED STABILITY     = LED message changes per minute: last semester's rule (raw ML class >= 0.55)
                      vs the new system, on the same ML rows. Flicker reduction = 1 - new / old
  CV + ML AGREEMENT = registered events / CV evidence episodes (how often the ML model supported
                      what the CV check found)
  SPEED             = average processing FPS (and x real time = processing FPS / video FPS)

Not measured: situations the system missed (recall). The ML model is the main model and the CV check
only confirms its output, so we evaluate the warnings the system actually gives.

Run:
  python evaluate.py               -> print the tables, write evaluation/*.csv + progress3_report.html
  python evaluate.py --new-sample  -> draw a new review sample (after new runs with new zones)
  python evaluate.py --model random_over [--new-sample]
                                   -> the same for the runs made with the Random Oversampling model
                                      (own folder evaluation_random_over/, SMOTE results are not touched)

Two ML models: every run saves which model it used (summary.json "ml_model"; old runs = smote).
The evaluation of one model only uses that model's runs. Random Oversampling runs re-use a SMOTE review
when the event is the same moment (same clip, class and track IDs, start within 1 s), marked
"copied from SMOTE review" in the note, so only the new events need checking.

Output: evaluation/evaluation_by_clip.csv, evaluation_by_class.csv, summary.json,
        review_sample.csv, progress3_report.html   (evaluation_random_over/ for the other model)
=========================================================
"""

import argparse
import csv
import html
import json
import math
import random
import re
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RUNS_DIR = BASE_DIR / "runs"
OUT_DIR = BASE_DIR / "evaluation"                    # SMOTE (default model)
SAMPLE_FILE = OUT_DIR / "review_sample.csv"
REPORT_FILE = OUT_DIR / "progress3_report.html"

MODEL_NAMES = {"smote": "LightGBM + SMOTE", "random_over": "LightGBM + Random Oversampling"}
DEFAULT_MODEL = "smote"
COPY_MAX_START_DIFF_S = 1.0  # a SMOTE review is re-used for the same moment (start within 1 s)
COPIED_NOTE = "copied from SMOTE review"


def out_dir(model=DEFAULT_MODEL):
    return OUT_DIR if model == DEFAULT_MODEL else BASE_DIR / f"evaluation_{model}"


def sample_file(model=DEFAULT_MODEL):
    return out_dir(model) / "review_sample.csv"


def report_file(model=DEFAULT_MODEL):
    return out_dir(model) / "progress3_report.html"


def run_model(summary):
    """ML model of a run (runs made before the model choice existed are SMOTE)."""
    return summary.get("ml_model", DEFAULT_MODEL)

RISK_CLASSES = ["Head-on", "Pedestrian", "Rear-end", "Run-off-road", "Side-impact/Intersection"]
VERDICTS = ["correct", "wrong", "unsure"]
REVIEW_COLUMNS = ["event_id", "risk_class", "start_s", "verdict", "note", "reviewed_at"]

SAMPLE_PER_CLASS = 15        # events to check per risk class (all of them if a class has fewer)
SAMPLE_SEED = 2026           # fixed seed: the same runs always give the same sample (no re-drawing until it looks good)
SAMPLE_COLUMNS = ["sample_no", "run_id", "clip", "event_id", "risk_class", "start_s"]


# =========================================================
# READING FILES
# =========================================================
def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def active_clips():
    """Clips that still have a zone file without "enabled": false."""
    keys = set()
    for path in (BASE_DIR / "zones").glob("*.json"):
        if json.loads(path.read_text(encoding="utf-8")).get("enabled", True) is not False:
            keys.add(path.stem)
    return keys


def read_reviews(run_dir):
    """{event_id: {"verdict": ..., "note": ...}}"""
    return {r["event_id"]: r for r in read_csv(run_dir / "review.csv") if r.get("verdict") in VERDICTS}


def write_reviews(run_dir, reviews):
    with open(run_dir / "review.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        for event_id in sorted(reviews, key=lambda k: int(k)):
            writer.writerow({k: reviews[event_id].get(k, "") for k in REVIEW_COLUMNS})


def whole_clip(summary):
    """Run reached the end of the video (or at least 95 % of it). Debug runs started in the middle never count."""
    if summary.get("start_seconds", 0) > 0:
        return False
    return summary.get("status") == "finished" or summary["processed_seconds"] >= 0.95 * summary["video_seconds"]


def runs_to_evaluate(model=DEFAULT_MODEL):
    """
    One run per clip: the NEWEST run that processed the whole clip = current zones and settings,
    made with this ML model. (Older runs and their reviews stay in runs/ but are not used.)
    """
    active = active_clips()
    by_clip = {}
    for summary_path in sorted(RUNS_DIR.glob("*/summary.json")):
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary["clip_key"] not in active or not whole_clip(summary) or run_model(summary) != model:
            continue
        summary["run_dir"] = summary_path.parent
        summary["n_reviews"] = len(read_reviews(summary_path.parent))
        by_clip.setdefault(summary["clip_key"], []).append(summary)
    return [sorted(by_clip[key], key=lambda s: s["run_id"][-15:])[-1] for key in sorted(by_clip)]


# =========================================================
# REVIEW SAMPLE (fixed, random, spread over the clips)
# =========================================================
def share_out(n, sizes):
    """Split n picks over groups in proportion to their size, at least 1 per group (if n allows)."""
    total = sum(sizes.values())
    if n >= total:
        return dict(sizes)
    keys = sorted(sizes, key=lambda k: -sizes[k])
    picks = {k: 0 for k in keys}
    for k in keys[:n]:                                  # every clip with this class gets one first
        picks[k] = 1
    left = n - sum(picks.values())
    while left > 0:                                     # then the biggest "still owed" share
        k = max(keys, key=lambda k: (n * sizes[k] / total - picks[k]) if picks[k] < sizes[k] else -1e9)
        picks[k] += 1
        left -= 1
    return picks


def make_sample(model=DEFAULT_MODEL, per_class=SAMPLE_PER_CLASS, seed=SAMPLE_SEED):
    """Draw the review sample from the evaluated runs and save it to evaluation/review_sample.csv."""
    copy_reviews(model)
    rng = random.Random(seed)
    events_by_class = {}
    for s in runs_to_evaluate(model):
        for ev in read_csv(s["run_dir"] / "events.csv"):
            events_by_class.setdefault(ev["risk_class"], {}).setdefault(s["run_id"], []).append(
                {"run_id": s["run_id"], "clip": s["clip_key"], "event_id": ev["event_id"],
                 "risk_class": ev["risk_class"], "start_s": ev["start_s"]})
    rows = []
    for cls in RISK_CLASSES:
        by_run = events_by_class.get(cls, {})
        picks = share_out(per_class, {run: len(evs) for run, evs in by_run.items()})
        chosen = []
        for run in sorted(by_run):
            chosen += rng.sample(by_run[run], picks[run])
        rows += sorted(chosen, key=lambda e: (e["clip"], float(e["start_s"])))
    for i, r in enumerate(rows, 1):
        r["sample_no"] = i
    out_dir(model).mkdir(exist_ok=True)
    with open(sample_file(model), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SAMPLE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def load_sample(model=DEFAULT_MODEL, create=True):
    """The saved sample; drawn once automatically if there is none yet."""
    rows = read_csv(sample_file(model))
    if not rows and create:
        rows = make_sample(model)
    return rows


def sample_is_current(rows, model=DEFAULT_MODEL):
    """True if the sample was drawn from the runs that are evaluated now."""
    current = {s["run_id"] for s in runs_to_evaluate(model) if s.get("events_total", 0) > 0}
    return bool(rows) and {r["run_id"] for r in rows} == current


# =========================================================
# RE-USE SMOTE REVIEWS FOR THE OTHER MODEL
# =========================================================
def copy_reviews(model):
    """
    Detection and tracking do not depend on the ML model, so many events of a Random Oversampling run
    are the same moment as an event of the SMOTE run of that clip. If that SMOTE event was reviewed,
    copy the verdict: same clip, same risk class, same track IDs, start within 1 s.
    Only fills events without a review (your own marks are never changed). Returns the number copied.
    """
    if model == DEFAULT_MODEL:
        return 0
    smote_runs = {s["clip_key"]: s for s in runs_to_evaluate(DEFAULT_MODEL)}
    copied = 0
    for s in runs_to_evaluate(model):
        src = smote_runs.get(s["clip_key"])
        if src is None:
            continue
        src_reviews = read_reviews(src["run_dir"])
        src_events = [e for e in read_csv(src["run_dir"] / "events.csv") if e["event_id"] in src_reviews]
        reviews = read_reviews(s["run_dir"])
        changed = False
        for ev in read_csv(s["run_dir"] / "events.csv"):
            if ev["event_id"] in reviews:
                continue
            ids = set(ev["track_ids"].split())
            for se in src_events:
                if (se["risk_class"] == ev["risk_class"] and set(se["track_ids"].split()) == ids
                        and abs(float(se["start_s"]) - float(ev["start_s"])) <= COPY_MAX_START_DIFF_S):
                    old = src_reviews[se["event_id"]]
                    note = f"{COPIED_NOTE} (event {se['event_id']})" + (f": {old['note']}" if old.get("note") else "")
                    reviews[ev["event_id"]] = {"event_id": ev["event_id"], "risk_class": ev["risk_class"],
                                               "start_s": ev["start_s"], "verdict": old["verdict"], "note": note,
                                               "reviewed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
                    copied += 1
                    changed = True
                    break
        if changed:
            write_reviews(s["run_dir"], reviews)
    return copied


# =========================================================
# METRICS
# =========================================================
def empty_stats():
    return {"events": 0, "reviewed": 0, "correct": 0, "wrong": 0, "unsure": 0}


def add(total, part):
    for k, v in part.items():
        total[k] += v


def precision(stats):
    judged = stats["correct"] + stats["wrong"]
    return round(stats["correct"] / judged, 3) if judged else None


def wilson_range(correct, judged, population):
    """95 % range of a precision measured on `judged` of `population` events (Wilson score interval)."""
    if judged == 0:
        return None, None
    p = correct / judged
    if judged >= population:                           # every event checked -> exact
        return round(p, 3), round(p, 3)
    z = 1.96
    centre = (p + z * z / (2 * judged)) / (1 + z * z / judged)
    half = z * math.sqrt(p * (1 - p) / judged + z * z / (4 * judged * judged)) / (1 + z * z / judged)
    return round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)


def overall_estimate(by_class):
    """
    Precision of ALL events, from the checked events of each class:
      estimate = sum(events_c * precision_c) / sum(events_c)   (classes with checked events)
    95 % range = estimate +- 1.96 * standard error (stratified sample; (x+2)/(n+4) keeps the range
    honest when a class had 15 of 15 correct).
    """
    used = [r for r in by_class if r["correct"] + r["wrong"] > 0]
    total = sum(r["events"] for r in used)
    if not total:
        return None, None, None
    est, var = 0.0, 0.0
    for r in used:
        n, x, N = r["correct"] + r["wrong"], r["correct"], r["events"]
        w = N / total
        est += w * x / n
        if n < N:
            p_adj = (x + 2) / (n + 4)
            var += w * w * p_adj * (1 - p_adj) / n * (1 - n / N)
    half = 1.96 * math.sqrt(var)
    return round(est, 3), round(max(0.0, est - half), 3), round(min(1.0, est + half), 3)


def evaluate_all(write_files=True, model=DEFAULT_MODEL):
    copy_reviews(model)
    clip_rows, class_rows = [], []
    overall_by_class = {c: empty_stats() for c in RISK_CLASSES}
    overall = empty_stats()
    n_copied = 0

    for s in runs_to_evaluate(model):
        events = read_csv(s["run_dir"] / "events.csv")
        reviews = read_reviews(s["run_dir"])
        n_copied += sum(1 for r in reviews.values() if r.get("note", "").startswith(COPIED_NOTE))

        clip_stats = empty_stats()
        per_class = {c: empty_stats() for c in RISK_CLASSES}
        for ev in events:
            st = per_class.setdefault(ev["risk_class"], empty_stats())
            st["events"] += 1
            verdict = reviews.get(ev["event_id"], {}).get("verdict")
            if verdict in VERDICTS:
                st["reviewed"] += 1
                st[verdict] += 1

        cv_eps = s.get("cv_episodes_by_class", {})
        for cls in RISK_CLASSES:
            st = per_class[cls]
            add(clip_stats, st)
            add(overall_by_class[cls], st)
            class_rows.append({"clip": s["clip_key"], "risk_class": cls, "cv_episodes": cv_eps.get(cls, 0),
                               **st, "precision": precision(st)})
        add(overall, clip_stats)

        old_led = s.get("baseline_led_changes_per_min", 0)
        new_led = s.get("led_changes_per_min", 0)
        hours = max(s["processed_seconds"], 1e-6) / 3600.0
        cv_total = sum(cv_eps.values())
        video_fps = s.get("frames_processed", 0) / max(s["processed_seconds"], 1e-6)
        clip_rows.append({
            "clip": s["clip_key"],
            "clip_name": s["clip_name"],
            "run_id": s["run_id"],
            "start_time": s.get("context", {}).get("start_time", ""),
            "minutes": round(s["processed_seconds"] / 60.0, 1),
            "avg_fps": s.get("avg_processing_fps"),
            "video_fps": round(video_fps, 1),
            "x_real_time": round(s.get("avg_processing_fps", 0) / video_fps, 1) if video_fps else None,
            "rows_sent": s.get("rows_sent"),
            "road_users": sum(s.get("unique_road_users_counted", {}).values()),
            "old_rule_led_changes_per_min": old_led,
            "led_changes_per_min": new_led,
            "flicker_reduction": round(1 - new_led / old_led, 3) if old_led else None,
            "cv_episodes": cv_total,
            "ml_agreement": round(clip_stats["events"] / cv_total, 3) if cv_total else None,
            "events_per_hour": round(clip_stats["events"] / hours, 1),
            "events_by_class": {c: per_class[c]["events"] for c in RISK_CLASSES},
            **clip_stats,
            "precision": precision(clip_stats),
        })

    by_class = []
    for cls in RISK_CLASSES:
        st = overall_by_class[cls]
        cv = sum(r["cv_episodes"] for r in class_rows if r["risk_class"] == cls)
        low, high = wilson_range(st["correct"], st["correct"] + st["wrong"], st["events"])
        by_class.append({"risk_class": cls, "cv_episodes": cv, **st, "precision": precision(st),
                         "range_low": low, "range_high": high,
                         "ml_agreement": round(st["events"] / cv, 3) if cv else None})

    est, low, high = overall_estimate(by_class)
    old_total = sum(c["old_rule_led_changes_per_min"] * c["minutes"] for c in clip_rows)
    new_total = sum(c["led_changes_per_min"] * c["minutes"] for c in clip_rows)
    minutes = sum(c["minutes"] for c in clip_rows)
    frames = sum(c["avg_fps"] * c["minutes"] for c in clip_rows if c["avg_fps"])
    cv_all = sum(r["cv_episodes"] for r in by_class)
    sample = read_csv(sample_file(model))
    summary = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "ml_model": model,
        "ml_model_name": MODEL_NAMES.get(model, model),
        "reviews_copied": n_copied,
        "clips": clip_rows,
        "by_class": by_class,
        "overall": {**overall,
                    "precision": est, "range_low": low, "range_high": high,
                    "precision_checked": precision(overall),
                    "estimated_correct": round(est * overall["events"]) if est is not None else None,
                    "video_hours": round(minutes / 60.0, 2),
                    "avg_fps": round(frames / minutes, 1) if minutes else None,
                    "cv_episodes": cv_all,
                    "ml_agreement": round(overall["events"] / cv_all, 3) if cv_all else None,
                    "events_per_hour": round(overall["events"] / (minutes / 60.0), 1) if minutes else None,
                    "old_rule_led_changes_per_min": round(old_total / minutes, 2) if minutes else None,
                    "led_changes_per_min": round(new_total / minutes, 2) if minutes else None,
                    "flicker_reduction": round(1 - new_total / old_total, 3) if old_total else None},
        "settings": (runs_to_evaluate(model) or [{}])[-1].get("settings", {}),
        "classes_with_events": [r["risk_class"] for r in by_class if r["events"] > 0],
        "classes_confirmed": [r["risk_class"] for r in by_class if r["correct"] > 0],
        "sample": {"size": len(sample), "per_class": SAMPLE_PER_CLASS, "seed": SAMPLE_SEED,
                   "current": sample_is_current(sample, model) if sample else False},
        "notes": [
            "Each clip uses its newest whole-clip run (= current zones and settings).",
            "Precision = agree / (agree + disagree); 'unsure' is not used.",
            "Overall precision weights each class by its number of events (estimate for all events).",
            "95 % range: Wilson interval per class; stratified-sample range overall.",
            "Not measured: situations the system missed (recall).",
        ] + ([f"{n_copied} reviews copied from the SMOTE run (same clip, class and track IDs, start within 1 s)."]
             if n_copied else []),
    }

    if write_files:
        folder = out_dir(model)
        folder.mkdir(exist_ok=True)
        clip_fields = ["clip", "run_id", "start_time", "minutes", "avg_fps", "video_fps", "x_real_time", "rows_sent",
                       "road_users", "old_rule_led_changes_per_min", "led_changes_per_min", "flicker_reduction",
                       "cv_episodes", "ml_agreement", "events", "events_per_hour", "reviewed", "correct", "wrong",
                       "unsure", "precision"]
        with open(folder / "evaluation_by_clip.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=clip_fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(clip_rows)
        class_fields = ["clip", "risk_class", "cv_episodes", "events", "reviewed", "correct", "wrong", "unsure",
                        "precision"]
        with open(folder / "evaluation_by_class.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=class_fields)
            writer.writeheader()
            writer.writerows(class_rows)
        (folder / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        write_report(summary)

    return summary


# =========================================================
# PRESENTATION REPORT (one HTML file with tables + simple SVG charts)
# =========================================================
BLUE, BLUE_LIGHT, GREY = "#2a78d6", "#b7d3f6", "#b9b8b2"


def camera_name(clip_name):
    """'U-Turn RO-01 · 07:30 (30 min)' -> 'U-Turn RO-01'"""
    return re.split(r" · | \(", clip_name)[0].strip()


def run_label(c):
    """Short chart label: camera · start time · length."""
    start = c["start_time"][11:16] if len(c["start_time"]) >= 16 else ""
    return f'{camera_name(c["clip_name"])} · {start} · {c["minutes"]:.0f} min'


def pc(x):
    return "—" if x is None else f"{x * 100:.0f}%"


def short_cls(c):
    return c.replace("/Intersection", " / Intersection")


def precision_chart(by_class, overall):
    """Horizontal bars: precision per class with the 95 % range as a thin line."""
    rows = [r for r in by_class if r["events"] > 0] + [{"risk_class": "All events (estimate)", **overall, "all": True}]
    left, width, bar_h, gap = 210, 700, 24, 18
    h = 30 + len(rows) * (bar_h + gap)
    x = lambda v: left + v * width
    out = [f'<svg viewBox="0 0 {left + width + 70} {h}" class="chart" role="img" aria-label="Precision by risk class">']
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        out.append(f'<line x1="{x(t)}" y1="10" x2="{x(t)}" y2="{h - 18}" class="grid"/>'
                   f'<text x="{x(t)}" y="{h - 4}" class="tick" text-anchor="middle">{t * 100:.0f}%</text>')
    for i, r in enumerate(rows):
        y = 16 + i * (bar_h + gap)
        judged = r["correct"] + r["wrong"]
        label = html.escape(short_cls(r["risk_class"]))
        weight = ' font-weight="600"' if r.get("all") else ""
        out.append(f'<text x="{left - 10}" y="{y + bar_h / 2 + 4}" class="lbl" text-anchor="end"{weight}>{label}</text>')
        if r.get("precision") is None:
            out.append(f'<text x="{left + 6}" y="{y + bar_h / 2 + 4}" class="muted">not checked yet</text>')
            continue
        p = r["precision"]
        tip = f'{label}: {pc(p)} (agreed with {r["correct"]} of {judged} checked, {r["events"]} events)'
        out.append(f'<g><title>{tip}</title><path d="M{left},{y} h{max(0, p * width - 4)} a4,4 0 0 1 4,4 v{bar_h - 8} '
                   f'a4,4 0 0 1 -4,4 h-{max(0, p * width - 4)} z" fill="{BLUE}"/></g>')
        if r.get("range_low") is not None and r["range_high"] != r["range_low"]:
            yl = y + bar_h / 2
            out.append(f'<line x1="{x(r["range_low"])}" y1="{yl}" x2="{x(r["range_high"])}" y2="{yl}" class="whisker"/>'
                       f'<line x1="{x(r["range_low"])}" y1="{yl - 6}" x2="{x(r["range_low"])}" y2="{yl + 6}" class="whisker"/>'
                       f'<line x1="{x(r["range_high"])}" y1="{yl - 6}" x2="{x(r["range_high"])}" y2="{yl + 6}" class="whisker"/>')
        out.append(f'<text x="{x(max(p, r.get("range_high") or p)) + 8}" y="{y + bar_h / 2 + 4}" class="val">{pc(p)}</text>')
    out.append("</svg>")
    return "".join(out)


def led_chart(clips):
    """Grouped horizontal bars per run: LED changes per minute, last semester's rule vs new LED."""
    left, width, bar_h, pair_gap, group_gap = 280, 650, 11, 2, 14
    vmax = max([c["old_rule_led_changes_per_min"] for c in clips] + [1])
    vmax = math.ceil(vmax / 5) * 5
    h = 24 + len(clips) * (2 * bar_h + pair_gap + group_gap)
    x = lambda v: left + v / vmax * width
    out = [f'<svg viewBox="0 0 {left + width + 50} {h}" class="chart" role="img" aria-label="LED changes per minute">']
    for t in range(0, vmax + 1, 5):
        out.append(f'<line x1="{x(t)}" y1="6" x2="{x(t)}" y2="{h - 18}" class="grid"/>'
                   f'<text x="{x(t)}" y="{h - 4}" class="tick" text-anchor="middle">{t}</text>')

    def bar(y, v, color, tip):
        w = max(0.0, x(v) - left)
        r = min(4, w)
        return (f'<g><title>{tip}</title><path d="M{left},{y} h{max(0, w - r)} a{r},{r} 0 0 1 {r},{r} v{bar_h - 2 * r} '
                f'a{r},{r} 0 0 1 -{r},{r} h-{max(0, w - r)} z" fill="{color}"/></g>')
    for i, c in enumerate(clips):
        y = 8 + i * (2 * bar_h + pair_gap + group_gap)
        name = html.escape(run_label(c))
        out.append(f'<text x="{left - 10}" y="{y + bar_h + 4}" class="lbl" text-anchor="end">{name}</text>')
        out.append(bar(y, c["old_rule_led_changes_per_min"], GREY, f'{name}: last semester rule {c["old_rule_led_changes_per_min"]}/min'))
        out.append(bar(y + bar_h + pair_gap, c["led_changes_per_min"], BLUE, f'{name}: new LED {c["led_changes_per_min"]}/min'))
    out.append("</svg>")
    return "".join(out)


def write_report(summary):
    o = summary["overall"]
    clips = summary["clips"]
    by_class = summary["by_class"]
    checked = o["correct"] + o["wrong"]
    if o["precision"] is None:
        prec_value, prec_note = "—", "no events checked yet"
    else:
        rng = f"95 % range {pc(o['range_low'])}–{pc(o['range_high'])} · " if o["range_low"] != o["range_high"] else ""
        prec_value, prec_note = pc(o["precision"]), f"{rng}{checked} of {o['events']} events checked"
    cameras = {re.sub(r"-\d+$", "", camera_name(c["clip_name"])) for c in clips}   # LanDao-Junction-05 = LanDao-Junction
    tiles = [
        ("Video processed", f"{o['video_hours']:.1f} h", f"{len(clips)} runs · {len(cameras)} cameras"),
        ("Processing speed", f"{o['avg_fps']:.0f} FPS" if o["avg_fps"] else "—", "YOLO11m + ByteTrack on RTX GPU"),
        ("Registered events", f"{o['events']}", f"{o['events_per_hour']} per hour of video"),
        ("Precision", prec_value, prec_note),
        ("LED flicker reduction", pc(o["flicker_reduction"]),
         f"{o['old_rule_led_changes_per_min']} → {o['led_changes_per_min']} changes / min"),
        ("Classes confirmed", f"{len(summary['classes_confirmed'])} / 5",
         f"{len(summary['classes_with_events'])} classes produced events"),
    ]
    tile_html = "".join(f'<div class="tile"><div class="t-label">{k}</div><div class="t-value">{v}</div>'
                        f'<div class="t-note">{html.escape(d)}</div></div>' for k, v, d in tiles)

    class_rows = ""
    for r in by_class:
        judged = r["correct"] + r["wrong"]
        rng = (f'{pc(r["range_low"])}–{pc(r["range_high"])}' if r["range_low"] is not None and r["range_low"] != r["range_high"]
               else ("exact" if judged else "—"))
        class_rows += (f'<tr{" class=dim" if r["events"] == 0 else ""}><td><b>{html.escape(short_cls(r["risk_class"]))}</b></td>'
                       f'<td>{r["cv_episodes"]}</td><td>{r["events"]}</td>'
                       f'<td>{r["reviewed"]}</td><td>{r["correct"]}</td><td>{r["wrong"]}</td><td>{r["unsure"]}</td>'
                       f'<td class="big">{pc(r["precision"])}</td><td class="muted">{rng}</td></tr>')
    rng_all = f'{pc(o["range_low"])}–{pc(o["range_high"])}' if o["range_low"] is not None and o["range_low"] != o["range_high"] else "—"
    class_rows += (f'<tr class="total"><td><b>All classes</b></td><td>{o["cv_episodes"]}</td><td>{o["events"]}</td>'
                   f'<td>{o["reviewed"]}</td><td>{o["correct"]}</td><td>{o["wrong"]}</td>'
                   f'<td>{o["unsure"]}</td><td class="big">{pc(o["precision"])}</td><td class="muted">{rng_all}</td></tr>')

    abbr = {"Head-on": "HO", "Pedestrian": "Ped", "Rear-end": "RE", "Run-off-road": "ROR", "Side-impact/Intersection": "Side"}
    clip_rows = ""
    for c in clips:
        start = c["start_time"][11:16] if len(c["start_time"]) >= 16 else ""
        mix = " · ".join(f'{abbr[k]} {v}' for k, v in c["events_by_class"].items() if v) or "—"
        clip_rows += (f'<tr><td><b>{html.escape(c["clip_name"])}</b></td><td>{start}</td><td>{c["minutes"]}</td>'
                      f'<td>{c["road_users"]}</td><td>{c["avg_fps"]}</td><td>{c["x_real_time"]}×</td>'
                      f'<td>{c["events"]}</td><td>{c["events_per_hour"]}</td><td class="muted small">{mix}</td>'
                      f'<td class="nw">{c["old_rule_led_changes_per_min"]} → {c["led_changes_per_min"]}</td>'
                      f'<td class="nw">{c["correct"]} / {c["correct"] + c["wrong"]}</td></tr>')

    missing = [short_cls(r["risk_class"]) for r in by_class if r["events"] == 0]
    no_event_text = (" and ".join(missing) + (" did" if len(missing) > 1 else " did") +
                     " not occur as registered events in these clips.") if missing else ""
    sample = summary["sample"]
    all_checked = o["events"] > 0 and o["reviewed"] >= o["events"]
    if all_checked:
        sample_text = f"All {o['events']} registered events were checked by a team member."
        weight_text = f"Every event was checked, so this is the precision of all {o['events']} events (no sampling range needed)."
    else:
        sample_text = (f"A fixed random sample of up to {sample['per_class']} events per risk class (seed {sample['seed']}), "
                       f"spread over the clips in proportion to their events, was checked by a team member "
                       f"({o['reviewed']} of {o['events']} events checked)." if sample["size"] else
                       f"{o['reviewed']} of {o['events']} events were checked on the Event review page.")
        weight_text = (f"The overall precision weights each risk class by its number of events, so it estimates the "
                       f"precision of all {o['events']} events.")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RoadWatch evaluation</title>
<style>
:root {{ --bg:#f6f6f4; --card:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --muted:#7d7c76; --line:#e4e3de; --blue:{BLUE}; --grey:{GREY}; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }}
main {{ max-width:1180px; margin:0 auto; padding:32px 24px 48px; }}
h1 {{ font-size:28px; margin:4px 0 4px; letter-spacing:-0.01em; }}
h2 {{ font-size:18px; margin:0 0 4px; }}
.eyebrow {{ color:var(--blue); font-weight:600; font-size:12px; letter-spacing:.08em; }}
.sub {{ color:var(--ink2); margin:0 0 24px; }}
.tiles {{ display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin-bottom:16px; }}
.tile {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px; }}
.t-label {{ color:var(--ink2); font-size:13px; }}
.t-value {{ font-size:34px; font-weight:600; margin:2px 0; letter-spacing:-0.01em; }}
.t-note {{ color:var(--muted); font-size:13px; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:20px 22px; margin-bottom:16px; }}
.card p.cap {{ color:var(--ink2); margin:0 0 14px; font-size:14px; }}
.grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; }}
table {{ width:100%; border-collapse:collapse; font-size:14px; }}
th {{ text-align:left; color:var(--ink2); font-weight:500; font-size:12.5px; border-bottom:1px solid var(--line); padding:8px 8px; }}
td {{ border-bottom:1px solid var(--line); padding:8px 8px; }}
td.big {{ font-weight:600; font-size:16px; }}
tr.total td {{ border-top:2px solid var(--ink2); border-bottom:none; }}
tr.dim td {{ color:var(--muted); }}
.nw {{ white-space:nowrap; }}
.muted {{ color:var(--muted); }} .small {{ font-size:12.5px; }}
.scroll {{ overflow-x:auto; }}
.chart {{ width:100%; height:auto; display:block; }}
.chart .grid {{ stroke:var(--line); stroke-width:1; }}
.chart .tick {{ fill:var(--muted); font-size:12px; }}
.chart .lbl {{ fill:var(--ink); font-size:13.5px; }}
.chart .val {{ fill:var(--ink); font-size:14px; font-weight:600; }}
.chart .muted {{ fill:var(--muted); font-size:12px; }}
.chart .whisker {{ stroke:var(--ink2); stroke-width:1.5; }}
.legend {{ display:flex; gap:18px; font-size:13px; color:var(--ink2); margin:0 0 10px; }}
.legend i {{ display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:6px; vertical-align:-1px; }}
ul.notes {{ margin:0; padding-left:18px; color:var(--ink2); font-size:14px; }}
ul.notes li {{ margin:4px 0; }}
.flow {{ display:flex; align-items:stretch; gap:8px; flex-wrap:wrap; }}
.flow div {{ flex:1; min-width:150px; background:var(--bg); border-radius:10px; padding:10px 12px; font-size:13px; color:var(--ink2); }}
.flow b {{ display:block; color:var(--ink); font-size:14px; }}
@media (max-width:800px) {{ .tiles {{ grid-template-columns:1fr 1fr; }} .grid2 {{ grid-template-columns:1fr; }} }}
@page {{ size:A4; margin:10mm; }}
@media print {{
  body {{ background:#fff; font-size:12px; -webkit-print-color-adjust:exact; print-color-adjust:exact; }}
  main {{ max-width:none; padding:0; }}
  h1 {{ font-size:22px; }} .sub {{ margin-bottom:12px; }}
  .tiles {{ grid-template-columns:repeat(3,1fr); gap:8px; margin-bottom:10px; }}
  .tile {{ padding:10px 12px; }} .t-value {{ font-size:24px; }} .t-note, .t-label {{ font-size:11px; }}
  .card {{ padding:12px 14px; margin-bottom:10px; break-inside:avoid; }}
  .card p.cap {{ font-size:11.5px; margin-bottom:8px; }}
  table {{ font-size:11px; }} th {{ font-size:10.5px; padding:5px 6px; }} td {{ padding:5px 6px; }} td.big {{ font-size:12.5px; }}
  .flow div {{ min-width:0; font-size:11px; padding:8px; }} .flow b {{ font-size:12px; }}
  .grid2 {{ grid-template-columns:1fr; }}
}}
</style></head>
<body><main>
<div class="eyebrow">PROGRESS 3 · FULL-SYSTEM EVALUATION</div>
<h1>Real-Time Smart Road Accident Risk Warning — results</h1>
<p class="sub">ML model: <b>{html.escape(summary["ml_model_name"])}</b> · recorded MFU CCTV · current zones and settings · generated {summary["generated"]}</p>

<div class="tiles">{tile_html}</div>

<div class="card">
  <h2>How a warning is made</h2>
  <p class="cap">The ML model ({html.escape(summary["ml_model_name"])}) is the core; computer vision counts road users and confirms the ML output.</p>
  <div class="flow">
    <div><b>1 · Detect &amp; track</b>YOLO11m + ByteTrack, IDs and direction</div>
    <div><b>2 · Count in zones</b>road users inside the road zones only (no parked cars)</div>
    <div><b>3 · ML row every 1 s</b>10 features → 5 risk-class probabilities</div>
    <div><b>4 · CV check ≥ 1 s</b>simple geometry check for that class</div>
    <div><b>5 · Registered event</b>CV check + ML support → LED warning 8 s</div>
  </div>
</div>

<div class="card">
    <h2>Precision by risk class</h2>
    <p class="cap">When the system warns, is it right? Bar = precision of the checked events, line = 95 % range.</p>
    {precision_chart(by_class, o)}
</div>
<div class="card">
    <h2>LED stability: message changes per minute</h2>
    <div class="legend"><span><i style="background:{GREY}"></i>Last semester rule (raw ML class ≥ 55 %)</span><span><i style="background:{BLUE}"></i>New LED (registered events only)</span></div>
    <p class="cap">Same ML rows, two LED rules. Fewer changes = a calmer, more readable sign.</p>
    {led_chart(clips)}
</div>

<div class="card">
  <h2>Results by risk class</h2>
  <p class="cap">CV episodes = CV check true for ≥ 1 s (only those the ML model also supported became events) · checked = events a person marked.</p>
  <div class="scroll"><table>
    <tr><th>Risk class</th><th>CV episodes</th><th>Events</th><th>Checked</th><th>Agree</th><th>Disagree</th><th>Unsure</th><th>Precision</th><th>95 % range</th></tr>
    {class_rows}
  </table></div>
</div>

<div class="card">
  <h2>Results by clip</h2>
  <p class="cap">Road users = unique tracks counted on the road · × real time = processing FPS ÷ video FPS · LED = changes per minute (old → new).</p>
  <div class="scroll"><table>
    <tr><th>Camera / clip</th><th>Start</th><th>Minutes</th><th>Road users</th><th>FPS</th><th>× real time</th><th>Events</th><th>Per hour</th><th>Event types</th><th>LED / min</th><th>Agree / checked</th></tr>
    {clip_rows}
  </table></div>
</div>

<div class="card">
  <h2>Method and limits</h2>
  <ul class="notes">
    <li><b>Precision</b> = agree ÷ (agree + disagree): how often the reviewer agreed that the warning was a real risky situation of that class; “unsure” is not used. {sample_text}</li>
    <li>{weight_text}</li>
    <li><b>Flicker reduction</b> compares two LED rules on the same ML rows: 1 − new changes ÷ old changes.</li>
    <li>Each clip uses its newest whole-clip run (current zones and settings). Distances and speeds are measured in the image (box heights), not metres.</li>
    <li>Not measured: risky situations the system missed (recall). {no_event_text}</li>
  </ul>
</div>
</main>
<script>if (new URLSearchParams(location.search).get("print") === "1") window.addEventListener("load", () => setTimeout(() => window.print(), 400));</script>
</body></html>"""
    out_dir(summary["ml_model"]).mkdir(exist_ok=True)
    report_file(summary["ml_model"]).write_text(page, encoding="utf-8")


# =========================================================
# PRINT
# =========================================================
def fmt(x):
    return "-" if x is None else f"{x:.2f}"


def print_report(summary):
    print("=" * 86)
    print(f"FULL SYSTEM EVALUATION  ({summary['ml_model_name']} · human review of registered events, newest whole-clip runs)")
    print("=" * 86)
    if not summary["clips"]:
        print(f"No whole-clip runs with {summary['ml_model_name']} found in runs/. Run the system on the clips first.")
        return
    print(f"{'clip':<22}{'min':>6}{'fps':>7}{'events':>8}{'checked':>9}{'agree':>9}{'disagr.':>8}"
          f"{'prec':>7}{'oldLED/min':>12}{'newLED/min':>12}")
    for c in summary["clips"]:
        print(f"{c['clip']:<22}{c['minutes']:>6}{c['avg_fps'] or 0:>7}{c['events']:>8}{c['reviewed']:>9}"
              f"{c['correct']:>9}{c['wrong']:>8}{fmt(c['precision']):>7}"
              f"{c['old_rule_led_changes_per_min']:>12}{c['led_changes_per_min']:>12}")
    print("-" * 86)
    print(f"{'risk class':<26}{'CV ep.':>8}{'events':>8}{'checked':>9}{'agree':>9}{'disagr.':>8}{'prec':>7}{'95% range':>14}")
    for r in summary["by_class"]:
        rng = f"{fmt(r['range_low'])}-{fmt(r['range_high'])}" if r["range_low"] is not None else "-"
        print(f"{r['risk_class']:<26}{r['cv_episodes']:>8}{r['events']:>8}{r['reviewed']:>9}{r['correct']:>9}"
              f"{r['wrong']:>8}{fmt(r['precision']):>7}{rng:>14}")
    o = summary["overall"]
    rng = f"{fmt(o['range_low'])}-{fmt(o['range_high'])}" if o["range_low"] is not None else "-"
    print(f"{'ALL (weighted estimate)':<26}{o['cv_episodes']:>8}{o['events']:>8}{o['reviewed']:>9}{o['correct']:>9}"
          f"{o['wrong']:>8}{fmt(o['precision']):>7}{rng:>14}")
    print("-" * 86)
    print(f"Video: {o['video_hours']} h | avg {o['avg_fps']} FPS | {o['events_per_hour']} events/hour | "
          f"flicker reduction {fmt(o['flicker_reduction'])} | classes confirmed {len(summary['classes_confirmed'])}/5")
    s = summary["sample"]
    if s["size"]:
        print(f"Review sample: {s['size']} events ({'current runs' if s['current'] else 'OLD runs -> python evaluate.py --new-sample'})")
    if summary.get("reviews_copied"):
        print(f"Reviews copied from the SMOTE run: {summary['reviews_copied']} (only the other events need checking)")
    print(f"Saved: {out_dir(summary['ml_model'])}  (open progress3_report.html for the presentation)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-sample", action="store_true", help="draw a new review sample from the newest runs")
    parser.add_argument("--model", default="random_over", choices=list(MODEL_NAMES),
                        help="evaluate the runs of this ML model: random_over (default) or smote")
    args = parser.parse_args()
    if args.new_sample or not sample_file(args.model).exists():
        rows = make_sample(args.model)
        print(f"Review sample: {len(rows)} events -> {sample_file(args.model)}")
    print_report(evaluate_all(model=args.model))
