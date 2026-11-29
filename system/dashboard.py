"""
=========================================================
LOCALHOST DASHBOARD  (Flask)
=========================================================
Starts a small web server, opens the browser and plays the processed clip
in real time with the live data (counts, ML row, risk output, LED, events).

Run:
    python dashboard.py                      -> pick a clip in the page and press Start
    python dashboard.py --clip guardhouse    -> start that clip immediately
    python dashboard.py --fast               -> process as fast as possible (not real time)
    python dashboard.py --model random_over  -> start with the Random Oversampling model selected
                                                (the "ML model" list in the page switches models too)

Open: http://localhost:5000
=========================================================
"""

import argparse
import json
import threading
import time
import traceback
import webbrowser
from datetime import datetime

from flask import Flask, Response, abort, jsonify, request, send_from_directory

import evaluate
import risk_system as rs

app = Flask(__name__, static_folder="web", static_url_path="/static")

LIVE = {"status": "idle", "show_zones": False}   # filled by risk_system.run_clip()
RUN = {"thread": None, "stop": None, "realtime": True}


# =========================================================
# START / STOP A CLIP (runs in a background thread)
# =========================================================
def worker(clip_key, stop_flag, realtime, start_s=None, ml_model=None, end_s=None):
    try:
        rs.run_clip(clip_key, live=LIVE, stop_flag=stop_flag, realtime=realtime, start_s=start_s, ml_model=ml_model,
                    max_seconds=end_s)
    except Exception as exc:
        traceback.print_exc()
        LIVE["status"] = "error"
        LIVE["error"] = repr(exc)


def start_clip(clip_key, realtime=True, start_s=None, ml_model=None, end_s=None):
    stop_clip()
    show_zones = LIVE.get("show_zones", False)
    LIVE.clear()
    LIVE.update({"status": "starting", "clip_key": clip_key, "show_zones": show_zones, "frame_counter": 0})
    stop_flag = threading.Event()
    thread = threading.Thread(target=worker, args=(clip_key, stop_flag, realtime, start_s, ml_model, end_s), daemon=True)
    RUN.update({"thread": thread, "stop": stop_flag, "realtime": realtime})
    thread.start()


def stop_clip():
    if RUN["thread"] is not None and RUN["thread"].is_alive():
        RUN["stop"].set()
        RUN["thread"].join(timeout=10)


# =========================================================
# PAGES + API
# =========================================================
@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/clips")
def api_clips():
    return jsonify(rs.list_clips())


@app.route("/api/models")
def api_models():
    """The ML models the system can use (models/<name>/), default first."""
    return jsonify({"default": rs.ML_MODEL,
                    "models": [{"key": k, "name": m["name"], "found": (m["folder"] / "best_pipeline.pkl").exists()}
                               for k, m in rs.ML_MODELS.items()]})


def model_arg():
    """?model=... of a request (evaluation pages); unknown or missing = the default model."""
    model = request.args.get("model") or (request.get_json(silent=True) or {}).get("model")
    return model if model in rs.ML_MODELS else rs.ML_MODEL


@app.route("/api/start", methods=["POST"])
def api_start():
    data = request.get_json(force=True)
    clip_key = data.get("clip")
    if clip_key not in [c["key"] for c in rs.list_clips()]:
        return jsonify({"ok": False, "error": "unknown clip"}), 400
    try:   # optional start / stop time (camera clock HH:MM:SS, video MM:SS or seconds)
        scene = rs.load_scene(clip_key)
        start_s = rs.parse_time_arg(data.get("start"), scene)
        end_s = rs.parse_time_arg(data.get("end"), scene)
    except ValueError:
        return jsonify({"ok": False, "error": "time: use 07:41:30 (camera clock), 11:10 or seconds"}), 400
    if end_s is not None and end_s <= (start_s or 0):
        return jsonify({"ok": False, "error": "the stop time must be after the start time"}), 400
    ml_model = data.get("model") or rs.ML_MODEL
    if ml_model not in rs.ML_MODELS or not (rs.ML_MODELS[ml_model]["folder"] / "best_pipeline.pkl").exists():
        return jsonify({"ok": False, "error": f"ML model not found: models/{ml_model}/"}), 400
    start_clip(clip_key, realtime=data.get("realtime", True), start_s=start_s, ml_model=ml_model, end_s=end_s)
    return jsonify({"ok": True, "start_s": start_s, "end_s": end_s, "model": ml_model})


@app.route("/api/demo")
def api_demo():
    """Demo moments (demo_moments.json): short windows that show several risk classes, for presentations."""
    path = rs.BASE_DIR / "demo_moments.json"
    if not path.exists():
        return jsonify([])
    clips = {c["key"] for c in rs.list_clips()}
    return jsonify([d for d in json.loads(path.read_text(encoding="utf-8")) if d.get("clip") in clips])


@app.route("/api/stop", methods=["POST"])
def api_stop():
    stop_clip()
    return jsonify({"ok": True})


@app.route("/api/zones", methods=["POST"])
def api_zones():
    LIVE["show_zones"] = bool(request.get_json(force=True).get("show"))
    return jsonify({"ok": True, "show_zones": LIVE["show_zones"]})


@app.route("/api/state")
def api_state():
    state = {k: v for k, v in LIVE.items() if k != "jpeg"}
    state["settings"] = {
        "LED_MIN_PROB": rs.LED_MIN_PROB, "LED_KEEP_PROB": rs.LED_KEEP_PROB, "SMOOTH_ROWS": rs.SMOOTH_ROWS, "STABLE_ROWS": rs.STABLE_ROWS,
        "LED_MIN_HOLD_S": rs.LED_MIN_HOLD_S, "CV_HOLD_S": rs.CV_HOLD_S,
        "EVENT_ML_MIN_PROB": rs.EVENT_ML_MIN_PROB, "EVENT_ML_MIN_PROB_BY_CLASS": rs.EVENT_ML_MIN_PROB_BY_CLASS,
        "ROW_INTERVAL_S": rs.ROW_INTERVAL_S,
        "ROW_COUNT_WINDOW_S": rs.ROW_COUNT_WINDOW_S,
        "DEFAULT_LED_MESSAGE": rs.DEFAULT_LED_MESSAGE,
        "LED_SHOW_ML_ADVISORY": rs.LED_SHOW_ML_ADVISORY, "EVENT_LED_HOLD_S": rs.EVENT_LED_HOLD_S,
    }
    state["realtime"] = RUN["realtime"]
    return jsonify(state)


@app.route("/video_feed")
def video_feed():
    """MJPEG stream of the annotated frames."""
    def stream():
        last = -1
        while True:
            counter = LIVE.get("frame_counter", 0)
            jpg = LIVE.get("jpeg")
            if jpg is not None and counter != last:
                last = counter
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
            time.sleep(0.01)
    return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/zone_preview/<clip_key>")
def api_zone_preview(clip_key):
    """A frame of the clip with its zones drawn (for the Camera details page)."""
    if clip_key not in [c["key"] for c in rs.list_clips()]:
        abort(404)
    scene = rs.load_scene(clip_key)
    cap = rs.cv2.VideoCapture(str(rs.BASE_DIR / scene["video"]))
    cap.set(rs.cv2.CAP_PROP_POS_MSEC, 5000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        abort(404)
    h, w = frame.shape[:2]
    rs.scene_to_pixels(scene, w, h)
    scale = rs.STREAM_WIDTH / w
    img = rs.cv2.resize(frame, (rs.STREAM_WIDTH, int(h * scale)))
    rs.draw_zones(img, scene, scale)
    ok, jpg = rs.cv2.imencode(".jpg", img, [rs.cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(jpg.tobytes(), mimetype="image/jpeg")


@app.route("/api/runs")
def api_runs():
    active = evaluate.active_clips()
    runs = []
    for path in rs.RUNS_DIR.glob("*/summary.json"):
        summary = json.loads(path.read_text(encoding="utf-8"))
        if summary["clip_key"] not in active:
            continue                       # clip removed / disabled
        summary["n_reviews"] = len(evaluate.read_reviews(path.parent))
        summary["ml_model"] = evaluate.run_model(summary)
        summary["ml_model_name"] = evaluate.MODEL_NAMES.get(summary["ml_model"], summary["ml_model"])
        summary["run_time"] = summary["run_id"][-15:]       # "YYYYMMDD_HHMMSS" at the end of the folder name
        summary["whole_clip"] = evaluate.whole_clip(summary)
        runs.append(summary)
    runs.sort(key=lambda r: r["run_time"], reverse=True)    # newest run first, all clips mixed
    return jsonify(runs)


@app.route("/api/run/<run_id>")
def api_run(run_id):
    run_dir = rs.RUNS_DIR / run_id
    if not run_dir.exists():
        abort(404)
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
    events = evaluate.read_csv(run_dir / "events.csv")
    reviews = evaluate.read_reviews(run_dir)
    for ev in events:
        r = reviews.get(ev["event_id"], {})
        ev["verdict"] = r.get("verdict", "")
        ev["review_note"] = r.get("note", "")
        clip = f"clips/event_{int(ev['event_id']):03d}.mp4"           # short H.264 clip (review_clips.py)
        ev["clip"] = clip if (run_dir / clip).exists() else ""
    video = ""
    if summary and (rs.ZONES_DIR / f"{summary['clip_key']}.json").exists():
        video = rs.load_scene(summary["clip_key"])["video"]
    return jsonify({"summary": summary, "events": events, "video": video})


@app.route("/api/debug_episodes/<run_id>")
def api_debug_episodes(run_id):
    """DEBUG (temporary): Run-off-road + Head-on CV episodes of a run, also the ones the ML did not confirm."""
    run_dir = rs.RUNS_DIR / run_id
    episodes = []
    for cls, name in rs.DEBUG_EPISODE_CLASSES.items():
        for ep in evaluate.read_csv(run_dir / f"{name}_episodes.csv"):
            ep["risk_class"] = ep.get("risk_class") or cls            # older runs: Run-off-road file had no class column
            clip = f"{name}/episode_{int(ep['episode']):03d}.mp4"
            ep["clip"] = clip if (run_dir / clip).exists() else ""
            ep["key"] = f"{name}-{ep['episode']}"
            episodes.append(ep)
    episodes.sort(key=lambda ep: float(ep["start_s"]))
    return jsonify(episodes)


@app.route("/api/review", methods=["POST"])
def api_review():
    """Save the human verdict of one registered event: correct / wrong / unsure ('' = clear)."""
    data = request.get_json(force=True)
    run_dir = rs.RUNS_DIR / str(data.get("run_id", ""))
    if not (run_dir / "events.csv").exists():
        return jsonify({"ok": False, "error": "unknown run"}), 400
    events = {e["event_id"]: e for e in evaluate.read_csv(run_dir / "events.csv")}
    event_id = str(data.get("event_id", ""))
    verdict = data.get("verdict", "")
    if event_id not in events or verdict not in evaluate.VERDICTS + [""]:
        return jsonify({"ok": False, "error": "bad event or verdict"}), 400
    reviews = evaluate.read_reviews(run_dir)
    if verdict == "":
        reviews.pop(event_id, None)
    else:
        ev = events[event_id]
        reviews[event_id] = {"event_id": event_id, "risk_class": ev["risk_class"], "start_s": ev["start_s"],
                             "verdict": verdict, "note": data.get("note", ""),
                             "reviewed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    evaluate.write_reviews(run_dir, reviews)
    return jsonify({"ok": True, "n_reviews": len(reviews)})


@app.route("/api/sample")
def api_sample():
    """The review sample: a fixed random set of events (15 per risk class) from the newest whole-clip runs."""
    model = model_arg()
    return jsonify(sample_payload(evaluate.load_sample(model), model))


@app.route("/api/sample/new", methods=["POST"])
def api_sample_new():
    """Draw a new sample (after new runs, e.g. with redrawn zones). Reviews already made are kept."""
    model = model_arg()
    return jsonify(sample_payload(evaluate.make_sample(model), model))


def sample_payload(rows, model):
    items, cache = [], {}
    for r in rows:
        run_dir = rs.RUNS_DIR / r["run_id"]
        if r["run_id"] not in cache:
            summary_path = run_dir / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
            scene_file = rs.ZONES_DIR / f"{summary.get('clip_key', '')}.json"
            cache[r["run_id"]] = {
                "events": {e["event_id"]: e for e in evaluate.read_csv(run_dir / "events.csv")},
                "reviews": evaluate.read_reviews(run_dir),
                "clip_name": summary.get("clip_name", r["clip"]),
                "video": rs.load_scene(summary["clip_key"])["video"] if scene_file.exists() else "",
            }
        run = cache[r["run_id"]]
        ev = run["events"].get(r["event_id"])
        if ev is None:
            continue                                   # run deleted / changed
        review = run["reviews"].get(r["event_id"], {})
        clip = f"clips/event_{int(r['event_id']):03d}.mp4"
        items.append({**ev, "sample_no": r["sample_no"], "run_id": r["run_id"], "clip_name": run["clip_name"],
                      "video": run["video"], "verdict": review.get("verdict", ""), "review_note": review.get("note", ""),
                      "clip": clip if (run_dir / clip).exists() else ""})
    return {"items": items, "current": evaluate.sample_is_current(rows, model), "per_class": evaluate.SAMPLE_PER_CLASS,
            "model": model}


@app.route("/report")
def report():
    """Presentation report (made by evaluate.py)."""
    model = model_arg()
    evaluate.evaluate_all(write_files=True, model=model)
    return send_from_directory(evaluate.out_dir(model), evaluate.report_file(model).name)


@app.route("/videos/<path:filename>")
def video_files(filename):
    """Original clips, so the reviewer can watch the moment of an event."""
    return send_from_directory(rs.BASE_DIR / "videos", filename, conditional=True)


@app.route("/runs/<path:filename>")
def run_files(filename):
    return send_from_directory(rs.RUNS_DIR, filename)


@app.route("/api/evaluation")
def api_evaluation():
    return jsonify(json.loads(json.dumps(evaluate.evaluate_all(write_files=True, model=model_arg()), default=str)))


@app.route("/api/capture", methods=["POST"])
def api_capture():
    """'Capture for review': save the current frame + live data of this moment."""
    run_id = LIVE.get("run_id")
    jpg = LIVE.get("jpeg")
    if not run_id or jpg is None:
        return jsonify({"ok": False, "error": "nothing is playing"}), 400
    folder = rs.RUNS_DIR / run_id / "captures"
    folder.mkdir(parents=True, exist_ok=True)
    name = f"capture_{LIVE.get('video_t', 0):07.2f}s_{datetime.now():%H%M%S}"
    (folder / f"{name}.jpg").write_bytes(jpg)
    state = {k: LIVE.get(k) for k in ("video_t", "clock", "counts", "last_row", "smoothed",
                                      "smooth_top", "stable_class", "led", "cv_checks")}
    (folder / f"{name}.json").write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    return jsonify({"ok": True, "file": f"runs/{run_id}/captures/{name}.jpg"})


# =========================================================
# MAIN
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", default=None, help="start this clip right away (e.g. guardhouse)")
    parser.add_argument("--fast", action="store_true", help="do not wait for real time")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--model", default=rs.ML_MODEL, choices=list(rs.ML_MODELS),
                        help="ML model selected at start: smote (default) or random_over")
    args = parser.parse_args()
    rs.ML_MODEL = args.model                      # the page's "ML model" list starts on this one

    print("Loading models ...")
    rs.load_models(args.model)
    print("Device:", rs.device_name(), "| ML model:", rs.ML_MODELS[args.model]["name"])

    if args.clip:
        start_clip(args.clip, realtime=not args.fast, ml_model=args.model)
    RUN["realtime"] = not args.fast

    url = f"http://localhost:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    print(f"Dashboard: {url}   (Ctrl+C to quit)")
    app.run(host="127.0.0.1", port=args.port, threaded=True, debug=False)
