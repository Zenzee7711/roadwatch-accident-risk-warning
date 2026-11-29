# RoadWatch

**Real-Time Smart Road Accident Risk Warning using Fusion-Model**

RoadWatch watches a road camera and gives an early warning on a virtual LED board when a risky traffic situation appears. A LightGBM model trained on Thai accident records predicts the risk type every second, and simple computer-vision checks (YOLO11m + ByteTrack) confirm it before a warning is registered.

<p align="center">
  <img src="docs/overview.webp" width="840" alt="RoadWatch dashboard overview page with the virtual LED board, the video panel and the current risk assessment">
</p>

<p align="center">
  <sub>The dashboard with no clip running. The CCTV video is not shown in this repository (PDPA).</sub>
</p>

Senior project, Computer Engineering, Mae Fah Luang University (2026).

## Contents

- [How it works](#how-it-works)
- [What is in this repository](#what-is-in-this-repository)
- [User manual](#user-manual)
- [Results](#results)
- [About the videos (PDPA)](#about-the-videos-pdpa)
- [License](#license)

## How it works

```mermaid
flowchart LR
    V[CCTV video] --> Y[YOLO11m + ByteTrack]
    Y --> Z[Road zones: count road users]
    Z --> M[LightGBM: risk type every 1 s]
    Y --> C[CV checks: distance, direction, crossing]
    M --> E{Both agree?}
    C --> E
    E -- yes --> L[Event + LED warning]
    E -- no --> D[DRIVE CAREFULLY]
```

Five risk types: **Head-on, Pedestrian, Rear-end, Run-off-road, Side-impact/Intersection**.

## What is in this repository

| Folder | What it holds |
|---|---|
| `system/` | The working system: Python code, dashboard (`web/`), zone files, both trained ML models, YOLO weights, `.bat` launchers. Technical notes: [system/README.md](system/README.md) |
| `ml-training/` | The ML training notebooks, step 1 to 4, with their data splits, saved models and results. Two versions: **LightGBM + SMOTE** and **LightGBM + Random Oversampling** |
| `dataset/` | The raw Thai road accident dataset, 2019–2025 (zipped) |
| `evaluation/` | Full-system evaluation results for both models (tables and the HTML report) |

## User manual

### 1. Install (once)

You need Windows, **Python 3.10** ([python.org](https://www.python.org/downloads/), tick *Add python.exe to PATH*) and, for full speed, an NVIDIA GPU. A CPU also works, but more slowly.

1. Download this repository (**Code → Download ZIP**) and unzip it.
2. Open the `system` folder.
3. Double-click **`setup_env.bat`**. It installs everything into `yolo_env`, which takes 10–20 minutes.
4. Double-click **`run_tests.bat`**. Every test should say OK.

### 2. Add your videos

Put the video files in `system/videos/`. The file names the system expects are in `videos/VIDEOS_NEEDED.txt`.
For a new camera, draw its road zones first:

```
yolo_env\Scripts\python.exe draw_zones.py --clip <name> --time 30
```

### 3. Run the dashboard

Double-click **`run_dashboard.bat`**. The browser opens `http://localhost:5000`.

1. Choose the **ML model** and a **clip** (or a *Demo moment*), then press **Start**.
2. Watch the **Overview**: the LED board, the live video with boxes, the current risk assessment and the road-user counts.
3. New events pop up at the bottom right.

| Page | Use it to |
|---|---|
| Overview | Watch a clip live with the LED board |
| Event review | Check each event: **Agree**, **Disagree** or **Unsure** (keys `1` `2` `3`) |
| Model inputs | See the row sent to the ML model every second |
| Camera details | See the zones and the settings of the clip |
| Review sample | Check a fair random sample of events quickly |
| Evaluation | See precision, LED flicker reduction and per-clip results; save the report as PDF |

### 4. Without the dashboard

| Task | Command (inside `system/`) |
|---|---|
| Process every clip | `run_all_clips.bat` |
| Use the SMOTE model instead | add `--model smote` (the default is Random Oversampling) |
| Process one moment only | `yolo_env\Scripts\python.exe risk_system.py --clip <name> --from 07:41:30 --to 07:42:30` |
| Recompute the evaluation | `yolo_env\Scripts\python.exe evaluate.py` |

Every run is saved in `system/runs/`: ML rows, events, snapshots and short review clips.

### 5. Retrain the ML model (optional)

Open a folder in `ml-training/` and run the notebooks in order:
`step1_split_data` → `step2_data_preprocessing` → `step3_train_and_validate_model` → `step4_evaluate_result`.
Copy the new `model/` files into `system/models/<name>/` to use them in the system.

## Results

Results come from 4 hours of MFU campus CCTV (3 cameras, 8 clips). Every registered warning was checked by a person.

<p align="center">
  <img src="docs/evaluation.webp" width="840" alt="Evaluation page with precision, checked events, LED flicker reduction and a table of results per clip">
</p>

| | LightGBM + Random Oversampling |
|---|---|
| Precision of warnings | **83 %** (101 of 122 agreed) |
| LED flicker reduction | **86 %** (7.88 → 1.08 changes per minute) |
| Processing speed | ~43 FPS on an RTX GPU (faster than real time) |

The SMOTE model results are in `evaluation/smote/`. Missed situations (recall) were not measured.

## About the videos (PDPA)

The CCTV recordings show real people and vehicles on the MFU campus, so they are protected under Thailand's Personal Data Protection Act (PDPA). This repository does **not** include the videos, the run snapshots or the review clips. The code, the zone files (polygons only), the models and the evaluation numbers are included.

## License

The code is released under the [AGPL-3.0](LICENSE) license, because it uses Ultralytics YOLO (AGPL-3.0).
The accident dataset is public open data from Thailand's Ministry of Transport.
