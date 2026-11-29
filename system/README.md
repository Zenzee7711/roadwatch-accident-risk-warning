# RoadWatch system — technical notes

The short user manual is the [main README](../README.md). This page explains how the system works inside.

Simple version of our proposal: **ML model is the core** (one of 5 risk types every second).
CV = YOLO11m detection + ByteTrack IDs + zone filtering for accurate counting, plus a few
simple checks that confirm the ML output.

## How to run (Windows, uses the RTX GPU automatically)

| What | Command |
|---|---|
| Dashboard (normal use) | double-click `run_dashboard.bat` → browser opens `http://localhost:5000` → pick a clip → **Start** |
| Dashboard, start a clip directly | `run_dashboard.bat --clip guardhouse` |
| Dashboard with the Random Oversampling model selected | `run_dashboard.bat --model random_over` (or the "ML model" list in the page) |
| All clips, no dashboard (for evaluation) | `run_all_clips.bat` (other model: `run_all_clips.bat --model random_over`) |
| Only the long CCTV clips (Progress 3 evaluation) | `run_long_clips.bat` |
| The same long clips with the Random Oversampling ML model | `run_long_clips_random_over.bat` |
| Evaluation table only | `yolo_env\Scripts\python.exe evaluate.py` |
| Unit tests of the logic | `run_tests.bat` |
| Fix / redraw zones | `yolo_env\Scripts\python.exe draw_zones.py --clip guardhouse --time 30` |
| Adjust zones (drag corners, keys in the window / top of draw_zones.py) | `python draw_zones.py --clip guardhouse --time 60 --width 1600` |

Clip names: `guardhouse`, `uturn`, `landao`, `bridge` (one file each in `zones/`).

## Two ML models (SMOTE and Random Oversampling)

```
models/smote/         LightGBM + SMOTE                (default)
models/random_over/   LightGBM + Random Oversampling  (trained in `ml-training/lightgbm-random-oversampling`)
```
Both have the same 10 inputs and 5 classes, and use the same thresholds (fair comparison).

- Choose: `python risk_system.py --clip landao --model random_over`, or the **ML model** list in the dashboard
  (one choice for new runs, Review sample, Evaluation and the report). Default: `ML_MODEL = "smote"` in `risk_system.py`.
- Runs: Random Oversampling runs are `runs/<clip>_ro_<date>_<time>`; every `summary.json` has `ml_model`
  (old runs without it = SMOTE).
- Evaluation: `python evaluate.py --model random_over [--new-sample]` → `evaluation_random_over/`.
  It only uses that model's runs; the SMOTE results in `evaluation/` are not touched.
- Reviews re-used: detection and tracking do not depend on the ML model, so a Random Oversampling event at the
  same moment as a reviewed SMOTE event (same clip, class and track IDs, start within 1 s) gets that verdict,
  with the note "copied from SMOTE review". Only the other events need checking. Your own marks are never changed.

## Files

```
risk_system.py   all logic: tracking, filtering, ML row, selector, CV checks, events, logs
dashboard.py     Flask server (live video stream + JSON for the page)
web/             dashboard page (index.html, style.css, app.js) — plain HTML/JS
evaluate.py      full-system evaluation (review sample, precision, presentation report)
draw_zones.py    click tool: drag / insert / delete corners, draw new zones, set lane directions
test_logic.py    54 unit tests with made-up tracks (no video needed)
zones/*.json     one per clip: road zones (+ traffic direction), turning areas, safe zones, context
clean_old_runs.py  deletes old test runs (keeps the newest whole-clip run per clip AND per ML model, and reviewed runs)
models/smote/, models/random_over/   the two ML models
runs/<clip>_<time>/   saved automatically for every run (see below); <clip>_ro_<time> = Random Oversampling
evaluation/      tables written by evaluate.py (SMOTE); evaluation_random_over/ for the other model
```

## Logic, step by step (all settings are at the top of `risk_system.py`)

1. **YOLO11m + ByteTrack** on every frame (GPU, FP16, imgsz 1280). Each road user keeps an ID.
2. **Track confirmation**: counted only after 5 frames and a good average confidence
   (removes one-frame false boxes). Class = majority vote over the track (no car↔truck flicker).
3. **Zones (hidden on screen, always used)** — foot point = bottom-centre of the box:
   - *Road zone* (red): counted. Moving, slow traffic, or stopped (label `STOPPED`, e.g. queue) — all counted.
     A vehicle standing still in a road zone for **60 s** is `PARKED ON ROAD` (parked illegally): grey box,
     **not counted** for the ML row (not part of the traffic), counted again as soon as it drives off.
     "Standing still" = stays within ½ box height of where it stopped; a short jump of its box when a
     vehicle passes in front (< 1 s) does not restart the timer.
   - *Outside* (shops, sidewalk, parking): never counted; stopped ≥ 3 s → `PARKED` (grey box).
   - *Safe zone* (green: median, island, coned area): pedestrians here are not counted.
   - *Turning area* (orange part of a road zone): row road type becomes `Intersection_Junction`.
4. **Pedestrians vs riders** (for every person):
   - *On a bike this frame*: the bottom of the person box is on a motorcycle/bicycle box and the person
     is standing still (queue), or walks together with that bike (speed difference < 0.7 box heights/s).
     A bike passing a walking pedestrian moves at a different speed, so she is not a rider.
   - *Rider* = on a bike in ≥ 50 % of the last 15 frames (≥ 80 % for someone already a pedestrian),
     or faster than 1.8 box heights/s for 1 s in a row, measured on the head (bike not detected, e.g. in the
     shadow; walking is ~0.8–1). The head is used because a bike or car passing in front of a walker hides
     her feet, her box gets shorter and the foot point jumps.
   - A bike that drives *past* a person (moves differently from her) is not a riding sign: it only hides her
     feet, so the pedestrian timer pauses. A bike under a standing person that also stands still, or a bike
     that moves together with her, is a riding sign.
   - Once a person is a confirmed pedestrian, one riding sign does not reset her: she only becomes a rider
     with 80 % of the last 15 frames saying "riding", or by moving together with a driving bike for 1 s.
   - *Feet hidden by a vehicle*: the bottom of the person box is inside a car/truck/bus box, more than ¼ of
     the car height above its bottom (rider whose bike is behind a car, someone in a pickup). The 2 s
     pedestrian timer only **pauses** then, so a real pedestrian walking between cars still counts once she
     has been visible on the road for 2 s in total.
   - *In vehicle (passenger)*: person box ≥ 60 % inside a moving car/truck/bus box and moving together with
     it for 1 s → `IN VEHICLE` for the whole track, never a pedestrian.
   - *Proven rider*: moved together with a driving bike for 1 s → stays a rider for the whole track,
     even when YOLO loses the bike box in a dense queue.
   - Not counted: people smaller than 4 % of the frame height (too far), a "person" that never moves
     for 10 s (post, sign; its spot is remembered).
   - `has_pedestrian = 1` only if a non-rider has been inside a road zone for ≥ 2 s with no sign of
     riding (no bike box under her feet, not too fast). Once confirmed, only the motion check can
     turn her into a rider, so a bike passing a pedestrian does not reset her.
   - Everything that is not counted is drawn grey.
5. **ML row every 1 s**: max counts seen at the same time during the last 2 s + context
   (hour/weekday from the camera clock, Chiang Rai, weather, road type).
   **Empty road → no row sent** (the model only knows accidents; an empty row gives Run-off-road 0.92).
6. **Risk selector (LED advisory)**: average the last 5 rows → the same top class 3 rows in a row
   and ≥ 0.55 → LED message; a message stays ≥ 5 s and stays on while its class is still the top one
   and ≥ 0.45 (hysteresis); nothing qualifies for 3 s → `DRIVE CAREFULLY`.
7. **Simple CV checks** (image based, ByteTrack direction = foot movement over the last 1 s):

   | Class | CV check |
   |---|---|
   | Rear-end | 2 moving vehicles, same lane zone, ≤ 30° apart, follower ≤ 2 box heights behind, not side by side, **and catching up** (≥ 0.2 box heights/s faster; a slow queue at the same speed is not counted) |
   | Head-on | in one lane zone, a vehicle moving against the lane arrow toward a normal vehicle (≤ 8 box heights) |
   | Side-impact | 2 moving vehicles crossing (45–135°), ≤ 3 box heights apart, one in a turning area, **and not moving apart** (approaching or passing; stops when they separate faster than 0.25 box heights/s) |
   | Pedestrian | pedestrian on the road + moving vehicle approaching within 3 box heights |
   | Run-off-road | vehicle that was on the road < 1.5 s ago drives **into a green zone** (grass, median, kerb, shoulder) still moving ≥ 1 box height/s, not at the frame edge. Leaving the counting area anywhere else (exit, side road, parking, end of zone) does not count |

8. **Registered event** = CV check true for ≥ 1 s **and** the latest ML row gives that class ≥ 0.55
   (`EVENT_ML_MIN_PROB`, the same "strong output" level as the LED rule). Exception: Run-off-road ≥ 0.20
   (`EVENT_ML_MIN_PROB_BY_CLASS`), because the model gives Run-off-road only when about one vehicle is on
   the road (a lone motorbike gets ~0.35).
   One Pedestrian event per person (`PED_ONE_EVENT_PER_PERSON`): a pedestrian who already had an event
   does not start a new one (e.g. stops in the middle of the road and the next bike comes).
   A Pedestrian event is **withdrawn** if, within 10 s, its pedestrian is proven to be a rider (moves together
   with a driving bike for 1 s, e.g. the bike comes out of the shadow) or a passenger. Withdrawn events are
   removed from `events.csv` and listed in `withdrawn_events.csv` (count in `summary.json`).
9. **Virtual LED** (`LED_SHOW_ML_ADVISORY = False`): shows a registered event's message for 8 s
   (`EVENT_LED_HOLD_S`, longer while the event is still going on); a Pedestrian event stays on the board while its
   pedestrian is still on the road (at most 30 s, `PED_LED_KEEP_MAX_S`); a newer event takes over the board;
   otherwise `DRIVE CAREFULLY`. The smoothed ML tendency (step 6) is shown on the dashboard only.
   Set `LED_SHOW_ML_ADVISORY = True` to also show the stable ML advisory on the LED (older behaviour).

## What every run saves (`runs/<clip>_<date>_<time>/`)

| File | Content |
|---|---|
| `rows.csv` | every ML row: counts, context, 5 probabilities, raw top, smoothed top, stable class, LED, and what last semester's LED rule would show |
| `events.csv` | registered events: time, camera clock, class, track IDs, ML probability, CV evidence, LED message at that moment, snapshot |
| `snapshots/` | annotated frame at each event registration, with the virtual LED board below it |
| `summary.json` | totals: rows, events per class, CV episodes, LED changes/min (new vs last semester's rule), FPS |
| `captures/` | frames saved with “Capture for review” on the dashboard |
| `debug_runoff_episodes.csv`, `debug_headon_episodes.csv` + folders | DEBUG: every Run-off-road / Head-on CV episode (also without ML support): time, track IDs, evidence, highest ML value, snapshot, short clip. Shown on Event review. Switch off: `DEBUG_SAVE_EPISODES = False` |

## Evaluation

The ML model is the main model and the CV checks only confirm its output, so we evaluate the
**warnings the system actually gives**: every registered event is checked by a person.

1. **Freeze the settings and zones**, then run every clip completely (`run_all_clips.bat`).
2. **Check the events.** Two ways (both save to `runs/<run>/review.csv`):
   - **Review sample** page (fast, for Progress 3): the computer draws a fixed random sample of up to
     15 events per risk class from the newest run of every clip, spread over the clips like the events
     are (`evaluation/review_sample.csv`, seed 2026). Press **Start checking**; the window plays the
     clip, press `1` Agree · `2` Disagree · `3` Unsure and the next one opens. About 45 events ≈ 15 min.
     It is random, not hand-picked, so the precision is fair. After new runs (e.g. redrawn zones) the page
     says the sample is old → **Draw new sample** (or `python evaluate.py --new-sample`).
   - **Event review** page: every event of one run.

   - **Agree**: the reviewer agrees a real risky situation of that risk class was there
   - **Disagree**: no such risky situation (false alarm)
   - **Unsure**: cannot decide (not used in precision)
   - Precision = agree ÷ (agree + disagree). `review.csv` still stores `correct` / `wrong` for
     Agree / Disagree, so all older reviews keep counting.

   Use the same definitions for everyone:

   | Class | Agree when… |
   |---|---|
   | Rear-end | a vehicle closes in very close behind another in the same lane |
   | Side-impact | two road users' paths cross close together (turning, pulling out, U-turn) |
   | Pedestrian | a person on the road surface with a vehicle coming toward them |
   | Head-on | a vehicle moving against the lane direction toward another vehicle |
   | Run-off-road | a moving vehicle leaves the road surface (median, grass, shoulder) |

3. `python evaluate.py` (or the **Evaluation** page) → tables in `evaluation/` and the presentation
   report **`evaluation/progress3_report.html`** (also: dashboard → Evaluation → *Open presentation report*,
   or `http://localhost:5000/report`). Open it in Chrome and screenshot the parts for the slides.

| Metric | Meaning |
|---|---|
| Precision | correct ÷ (correct + wrong) — "when the system warns, is it right?" per class |
| Overall precision (estimate) | each class weighted by its number of events → estimate for **all** events, with a 95 % range (few checked events = wide range; all checked = exact) |
| Classes confirmed | risk classes with at least one event checked as correct |
| Flicker reduction | same ML rows: 1 − new LED changes ÷ changes with last semester's LED rule (raw class if ≥ 0.55) |
| CV episodes | CV evidence held ≥ 1 s; only those the ML model also supported became events |
| FPS / × real time | processing speed on our GPU; × real time = processing FPS ÷ video FPS |

Each clip uses its **newest whole-clip run** = current zones and settings. Older runs and their reviews
stay in `runs/` but are not used. Situations the system missed (recall) are not measured — say this in
the report.

## Disk space

Every run saves `rows.csv` (one row per second, about 1 MB per hour of video), `events.csv`,
`summary.json` and one snapshot per event (about 0.4 MB each). Test runs add up, so from time to time
run `python clean_old_runs.py`: it keeps the newest whole-clip run of each clip and every reviewed run,
lists the rest and deletes them after you type `y`.

## Known limitations

- The ML model was trained only on accident records: it always outputs an accident type, and its
  output follows the counts (1 vehicle → Run-off-road, any pedestrian → Pedestrian, 2+ vehicles at a
  junction → Side-impact). The CV checks are what turn an ML tendency into a confirmed event.
- Distances/speeds are in the image (box heights), not metres; thresholds tuned by eye on our clips.
- YOLO labels Thai pickups and songthaews as `truck`, so they count as heavy vehicles.
- Zones are drawn by hand per clip; a new camera needs a new zone file (no code change).
- The bridge clip has no on-screen clock; its time comes from the video file metadata.

## Setting up on another PC

1. Install **Python 3.10** from python.org (tick "Add python.exe to PATH").
2. Download or clone this repository and open the `system` folder.
3. Put the clips in its `videos\` folder (the file names are listed in `videos\VIDEOS_NEEDED.txt`).
   The CCTV videos are not in this repository (PDPA).
4. Double-click **`setup_env.bat`** once (10–20 min). It creates `yolo_env` and installs the same versions we use.
5. Double-click `run_tests.bat` (all tests should say OK), then `run_dashboard.bat`.

No NVIDIA GPU? It still works on CPU, but much slower (the dashboard plays slowly).
In VS Code / PowerShell, run `.bat` files with `.\` in front, e.g. `.\run_dashboard.bat`.

## Long CCTV videos (30 min – 1 h)

Long videos of a camera we already have use a tiny zone file that reuses that clip's zones:

```json
{ "clip_name": "U-Turn RO-01 · 07:30 (30 min)",
  "video": "videos/uturn_R0-01_001_2026-08-26-07-30-01_2026-08-26-08-00-02.mp4",
  "zones_from": "uturn",
  "start_time": "from_filename" }
```

- `zones_from`: road / green zones, province, weather and road type come from that clip's file.
- `start_time: from_filename`: the start time is read from the file name (`2026-08-26-07-30-01` or
  `20260826073033`), so `hour_sin` / `hour_cos` follow the real time of day.
- Current long clips: `guardhouse2_0730_1h`, `guardhouse_1130_long`, `landao_0730_30min`, `landao_1600_30min`,
  `uturn_0730_30min`, `uturn_1130_30min`, `uturn_1600_30min` (about 4 h of video, about 4–5 h to process).
- Broken frames are skipped; if one video fails, `run_all_clips.bat` continues with the next one.
- Run one only: `python risk_system.py --clip uturn_0730_30min`

## Dashboard tips (presentations)

- **Demo moments**: the "Demo moments…" list next to the clip list fills in model, clip, start and stop time
  for short windows that show several risk classes. Edit them in `demo_moments.json`
  (`label`, `model`, `clip`, `from`, `to`; times = camera clock). Test each window once before a presentation.
- **from / to**: start in the middle and stop automatically (camera clock `07:41:30`, video time `11:10` or seconds).
  The box turns red if the time is not valid; Enter starts the clip.
- **Presentation mode** (top right): hides the technical cards (ML row, status, debug). Click again to show them.
- New events pop up at the bottom right and their row flashes; the LED shows how long the message stays.
- **Event review**: filter by risk class and review state, "Next unchecked", keys 1 / 2 / 3 and ← → in the event
  window, Undo after every verdict. "COPIED" = verdict copied from the SMOTE review of the same moment.
- **Evaluation**: "Save report as PDF" opens the report with the print window (choose "Save as PDF").
- The "Model:" chip at the top shows which ML model the pages use; a yellow note warns when the clip on the
  Overview used the other model.

## Debug: run only a moment of a clip

No need to process a whole 1-hour video to check one incident. Start at the time shown in the event:

```powershell
python risk_system.py --clip guardhouse2_0730_1h --from 07:41:30 --to 07:42:30
```

- `--from` / `--to`: camera clock `HH:MM:SS` (as in the events), video time `MM:SS`, or seconds.
- Dashboard: type the time in the **from** box next to the clip list, then Start (Stop when you have seen enough).
- Start ~20 s before the incident so ByteTrack and the 2 s pedestrian timer have time to build up.
- Such runs are marked `partial` / "debug" and are **never used in the evaluation**; `clean_old_runs.py` deletes them.

## Review clips (H.265 videos)

The long MFU CCTV files are H.265 (HEVC): the system reads them, but browsers only play their sound.
So every run cuts a short **H.264 clip** (3 s before → 3 s after, max 20 s) for each event and each
DEBUG Run-off-road / Head-on episode: `runs/<run>/clips/event_001.mp4`. The Event review window plays it.

- Needs once: `pip install imageio-ffmpeg`
- For runs made before this: `python review_clips.py` (only missing clips are made)
- Switch off: `MAKE_REVIEW_CLIPS = False` at the top of `risk_system.py`
