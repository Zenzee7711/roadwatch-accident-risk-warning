"""
=========================================================
REAL-TIME ROAD ACCIDENT RISK SYSTEM  (Senior Project, semester 2)
=========================================================
Pipeline (same idea as last semester's realtime_demo.py):

  YOLO11m + ByteTrack      -> detect road users and give each one a stable ID
  Zones (hidden on screen)  -> which objects are ON THE ROAD (counted) and which are
                               parked / on the sidewalk / in a safe area (not counted)
  ML row every 1 second     -> counts + context -> LightGBM model -> one of 5 risk types
  Risk selector             -> smooths the ML output so the LED does not flicker
  Simple CV checks          -> basic geometry with track IDs and movement direction
                               (e.g. two vehicles moving opposite ways in one lane)
  Confirmed event           -> CV check true for 1 s AND the ML model supports that class
  Logs                      -> runs/<clip>_<time>/ (rows, events, snapshots, summary)

How to run:
  With dashboard (normal):   python dashboard.py
  Without dashboard (logs):  python risk_system.py --clip guardhouse
                             python risk_system.py --all

Prototype assumptions:
  - Fixed recorded camera clips, one zone file per clip (zones/<clip>.json)
  - Distances and speeds are measured in the image (box heights), not metres
  - Thresholds are prototype values, tuned by looking at our own clips
  - No face recognition, no plate recognition, no personal data stored
=========================================================
"""

import argparse
import csv
import json
import math
import pickle
import re
import threading
import time
from collections import Counter, deque
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO


# =========================================================
# CONFIG
# =========================================================
BASE_DIR = Path(__file__).resolve().parent

YOLO_MODEL_PATH = BASE_DIR / "yolo11m.pt"
# ML models: one folder per model, each with best_pipeline.pkl + label_encoder.pkl (same 10 inputs, same 5 classes)
ML_MODELS = {
    "smote":       {"name": "LightGBM + SMOTE",                "folder": BASE_DIR / "models" / "smote",       "run_tag": ""},
    "random_over": {"name": "LightGBM + Random Oversampling",  "folder": BASE_DIR / "models" / "random_over", "run_tag": "_ro"},
}
ML_MODEL = "smote"           # default model. Other model: --model random_over (or the dashboard's "ML model" list)
ZONES_DIR = BASE_DIR / "zones"
RUNS_DIR = BASE_DIR / "runs"

# GPU if available (RTX), otherwise CPU. Half precision (FP16) only on GPU.
DEVICE = 0 if torch.cuda.is_available() else "cpu"
USE_HALF = DEVICE == 0

YOLO_IMGSZ = 1280            # our clips are 2560x1440, so 1280 keeps far objects visible
YOLO_TRACK_CONF = 0.25       # low on purpose: ByteTrack needs weak boxes to keep IDs
TRACKER_CONFIG = "bytetrack.yaml"

# COCO class id -> our group (same groups as the ML training data)
COCO_GROUPS = {
    0: "person",
    1: "motorcycle",   # bicycle counted with two-wheelers
    2: "light",        # car
    3: "motorcycle",
    5: "heavy",        # bus
    7: "heavy",        # truck (note: YOLO also calls Thai pickups "truck")
}
COCO_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# A track is CONFIRMED (allowed to be counted) after this many frames
# and when its average confidence is high enough. Removes one-frame false boxes.
CONFIRM_FRAMES = 5
MIN_AVG_CONF = {"light": 0.40, "heavy": 0.40, "motorcycle": 0.32, "person": 0.45}
FORGET_TRACK_AFTER_S = 2.0

# Movement (measured in the image). Speed unit = box heights per second,
# so it works for objects near and far from the camera.
SPEED_WINDOW_S = 1.0
MOVING_MIN_SPEED = 0.30
PARKED_AFTER_S = 3.0          # stopped OUTSIDE road zones this long -> PARKED (not counted)
STOPPED_LABEL_AFTER_S = 3.0   # stopped INSIDE a road zone -> label "STOPPED" (still counted: queue, waiting to turn)
PARKED_ON_ROAD_AFTER_S = 60.0 # stopped INSIDE a road zone this long -> "PARKED ON ROAD" (illegally parked):
                              # shown, but NOT counted for the ML row (it is not part of the traffic any more)
STILL_RADIUS_BH = 0.5         # "standing still" = foot point stays within 0.5 box heights of where it stopped ...
STILL_BREAK_S = 1.0           # ... a jump away shorter than 1 s is ignored (a vehicle passing in front makes the
                              # parked car's box jitter for a moment; that must not restart its timer)

# Rider filter: a person sitting on a motorcycle/bicycle is not a pedestrian
RIDER_IOU = 0.05
RIDER_HISTORY_FRAMES = 15
PERSON_MAX_WALK_SPEED = 1.8   # a "person" faster than this (box heights/s) is riding a bike we did not detect
                              # (walking ~0.8-1; a rider whose bike is hidden has a short box -> 2-3 even in a slow queue)
PERSON_FAST_FOR_S = 1.0       # ... measured on the HEAD (top of the box) and fast for 1 s in a row: when a bike or car
                              # hides a walker's feet her box gets shorter and the foot point jumps (one short spike)
RIDER_MAX_REL_SPEED = 0.7     # a rider moves WITH the bike: speed difference person-bike below this (box heights/s)
PED_TO_RIDER_VOTES = 0.8      # a confirmed pedestrian becomes a rider only if 80 % of the last 15 frames say "riding"
RIDER_LOCK_S = 1.0            # seen moving together with a MOVING bike for 1 s -> rider for the rest of the track
RIDER_LOCK_BIKE_SPEED = 1.0   # "moving bike" = at least 1 bike box height per second (faster than walking)
PED_CONFIRM_S = 2.0           # a person must be on the road for 2 s with NO sign of riding before counting as pedestrian
FEET_HIDDEN_MARGIN = 0.25     # feet hidden by a vehicle: bottom of the person box inside a car/truck/bus box and more than
                              # 25 % of that vehicle's height above its bottom (rider behind a car, passenger in a pickup).
                              # The 2 s pedestrian timer PAUSES while the feet are hidden (a real pedestrian between cars
                              # still counts once she has been visible on the road for 2 s in total)
PASSENGER_INSIDE_RATIO = 0.6  # person box at least 60 % inside a car/truck/bus box ...
PASSENGER_LOCK_S = 1.0        # ... and moving together with that (moving) vehicle for 1 s -> IN VEHICLE for the whole track
WITHDRAW_PED_EVENT_S = 10.0   # a Pedestrian event is withdrawn if its "pedestrian" is proven to be a rider / passenger
                              # within 10 s of the event (e.g. the bike comes out of the shadow)
PED_MIN_BOX_H_RATIO = 0.04    # people smaller than 4 % of the frame height are too far to judge -> not counted
STATIC_PERSON_S = 10.0        # a "person" that has not moved at all for 10 s is an object (post, sign) -> not counted
STATIC_MAX_SPEED = 0.10       # "not moved at all" = slower than this (box heights/s)

# ML rows
ROW_INTERVAL_S = 1.0          # a row is sent every second
ROW_COUNT_WINDOW_S = 2.0      # ... using the max counts of the last 2 seconds (stops 0/1/0/1 flicker)

# Risk selector (LED advisory)
SMOOTH_ROWS = 5               # average ML probabilities over the last 5 rows (5 s)
STABLE_ROWS = 3               # same top class 3 rows in a row
LED_MIN_PROB = 0.55           # "strong" ML output needed to TURN ON an LED advisory
LED_KEEP_PROB = 0.45          # once on, it stays while the class is still the top one and >= 45 %
LED_MIN_HOLD_S = 5.0          # once shown, a message stays at least 5 s
LED_CLEAR_AFTER_S = 3.0       # no qualifying class for 3 s -> back to default
EMPTY_ROAD_RESET_S = 3.0      # nobody on the road for 3 s -> forget ML history
DEFAULT_LED_MESSAGE = "DRIVE CAREFULLY"

# Confirmed events
CV_HOLD_S = 1.0               # CV check must stay true for 1 s
EVENT_ML_MIN_PROB = 0.55      # ML must give this class at least 55 % in the latest row ("strong" output, same as the LED rule)
EVENT_ML_MIN_PROB_BY_CLASS = {   # exceptions to EVENT_ML_MIN_PROB
    "Run-off-road": 0.20,        # the model gives Run-off-road only when ~1 vehicle is on the road (lone motorbike ~0.35)
}
ROW_MAX_AGE_S = 1.5           # the ML row used for support must be this recent
EVENT_END_AFTER_S = 2.0       # event ends when CV check is false for 2 s
EVENT_LED_HOLD_S = 8.0        # LED shows a registered event for 8 s (longer while the event is still going on)
PED_ONE_EVENT_PER_PERSON = True   # a pedestrian who already had a Pedestrian event does not start another one
PED_LED_KEEP_MAX_S = 30.0     # ... but the LED keeps "PEDESTRIAN AHEAD" while she is still on the road,
                              # at most 30 s after the event (a guard / worker standing on the road for minutes)

# Virtual LED mode:
#   False = LED shows ONLY registered events (CV + ML agree), otherwise the normal message  <- default
#   True  = also show the stable ML advisory when there is no event (older behaviour)
LED_SHOW_ML_ADVISORY = False

# ---- DEBUG (temporary, not part of the final system) ----
# True = save every CV episode (CV check held 1 s) of these classes, also the ones the ML did not confirm:
#   runs/<run>/debug_runoff_episodes.csv + debug_runoff/   and   debug_headon_episodes.csv + debug_headon/
# Shown on the Event review page. Only writes debug files; decisions and results do not change.
DEBUG_SAVE_EPISODES = True
DEBUG_EPISODE_CLASSES = {"Run-off-road": "debug_runoff", "Head-on": "debug_headon"}   # class -> file / folder name

# Short H.264 review clips for every event (the long CCTV files are H.265, which browsers cannot show).
# Made at the end of each run with review_clips.py (needs: pip install imageio-ffmpeg).
MAKE_REVIEW_CLIPS = True

# Simple CV check thresholds (image based)
REAR_MAX_ANGLE = 30           # degrees between the two directions (same direction)
REAR_MAX_GAP_BH = 2.0         # follower foot to leader foot, in box heights
HEADON_MAX_DIST_BH = 8.0
SIDE_MIN_ANGLE = 45
SIDE_MAX_ANGLE = 135
SIDE_MAX_DIST_BH = 3.0
MIN_CLOSING_SPEED = 0.2       # Rear-end only when the follower is CATCHING UP (box heights/s)
SIDE_MAX_SEPARATING = 0.25    # Side-impact stops when the two MOVE APART faster than this (box heights/s)
PED_MAX_DIST_BH = 3.0
RUNOFF_MIN_SPEED = 1.0        # must still be moving clearly when it leaves the road
RUNOFF_RECENT_ROAD_S = 1.5    # was on the road within the last 1.5 s
BORDER_MARGIN = 0.02          # ignore boxes touching the frame edge (2 %)

# Display / logging
STREAM_WIDTH = 1280           # width of the video shown on the dashboard
JPEG_QUALITY = 80

RISK_CLASSES = ["Head-on", "Pedestrian", "Rear-end", "Run-off-road", "Side-impact/Intersection"]

def event_ml_min(cls):
    """ML probability a class needs for a registered event."""
    return EVENT_ML_MIN_PROB_BY_CLASS.get(cls, EVENT_ML_MIN_PROB)


LED_MESSAGES = {
    "Head-on": "KEEP LEFT / DO NOT OVERTAKE",
    "Pedestrian": "PEDESTRIAN AHEAD / SLOW DOWN",
    "Rear-end": "SLOW DOWN / KEEP DISTANCE",
    "Run-off-road": "STAY IN LANE / REDUCE SPEED",
    "Side-impact/Intersection": "SLOW DOWN / CHECK BOTH SIDES",
}

# If two events are registered at the very same moment, the LED shows the first one in this list
LED_PRIORITY = ["Pedestrian", "Head-on", "Side-impact/Intersection", "Rear-end", "Run-off-road"]


# =========================================================
# COLORS - BGR FORMAT
# =========================================================
COLOR_MOTORCYCLE = (0, 165, 255)
COLOR_LIGHT = (0, 220, 0)
COLOR_HEAVY = (255, 140, 0)
COLOR_PED_ROAD = (0, 0, 255)
COLOR_PED_SAFE = (220, 120, 255)
COLOR_PARKED = (150, 150, 150)
COLOR_ROAD_ZONE = (60, 60, 255)
COLOR_TURN_ZONE = (0, 170, 255)
COLOR_SAFE_ZONE = (0, 200, 0)
COLOR_CHECK = (0, 255, 255)       # CV check true (waiting 1 s / ML support)
COLOR_EVENT = (0, 0, 255)         # confirmed event
COLOR_TEXT = (255, 255, 255)

GROUP_COLORS = {"motorcycle": COLOR_MOTORCYCLE, "light": COLOR_LIGHT, "heavy": COLOR_HEAVY}


# =========================================================
# ZONE FILES (one per clip)
# =========================================================
def list_clips():
    """All clips that have a zone file. Returns list of dicts for the dashboard.
    A zone file with "enabled": false is skipped (clip not used any more)."""
    clips = []
    for path in sorted(ZONES_DIR.glob("*.json")):
        scene = json.loads(path.read_text(encoding="utf-8"))
        if scene.get("enabled", True) is False:
            continue
        try:                                   # camera clock at the start of the video (for the dashboard's time boxes)
            start_time = load_scene(path.stem)["start_time"]
        except Exception:
            start_time = ""
        clips.append(
            {
                "key": path.stem,
                "name": scene["clip_name"],
                "video": scene["video"],
                "video_found": (BASE_DIR / scene["video"]).exists(),
                "start_time": start_time,
            }
        )
    return clips


def start_time_from_filename(video_path):
    """Recording start time written in the file name, e.g. ..._2026-08-26-07-30-06_... or ..._20260826073033_..."""
    m = re.search(r"(20\d{2})[-_]?(\d{2})[-_]?(\d{2})[-_]?(\d{2})[-_]?(\d{2})[-_]?(\d{2})", Path(video_path).name)
    if m is None:
        raise ValueError(f"No date/time found in the file name: {video_path}")
    return datetime(*[int(v) for v in m.groups()])


def load_scene(clip_key):
    """
    Zone file of a clip. Long videos of the same camera use  "zones_from": "<other clip>"
    to reuse that clip's zones and context, and  "start_time": "from_filename".
    """
    path = ZONES_DIR / f"{clip_key}.json"
    scene = json.loads(path.read_text(encoding="utf-8"))
    if scene.get("zones_from"):
        base = json.loads((ZONES_DIR / f"{scene['zones_from']}.json").read_text(encoding="utf-8"))
        for key in ("road_zones", "safe_zones", "province", "weather", "road_type"):
            scene.setdefault(key, base[key])
    scene["key"] = clip_key
    if scene["start_time"] == "from_filename":
        scene["start_dt"] = start_time_from_filename(scene["video"])
        scene["start_time"] = scene["start_dt"].strftime("%Y-%m-%d %H:%M:%S")
        scene.setdefault("time_source", "video file name")
    else:
        scene["start_dt"] = datetime.strptime(scene["start_time"], "%Y-%m-%d %H:%M:%S")
    return scene


def scene_to_pixels(scene, frame_w, frame_h):
    """Convert ratio polygons / arrows to pixel coordinates of this video."""
    def to_px(points):
        return np.array([(x * frame_w, y * frame_h) for x, y in points], dtype=np.float32)

    scene["frame_h"] = frame_h
    for zone in scene["road_zones"]:
        zone["poly_px"] = to_px(zone["polygon"])
        zone["dir_unit"] = None
        if zone.get("direction"):
            (x1, y1), (x2, y2) = to_px(zone["direction"])
            length = math.hypot(x2 - x1, y2 - y1)
            zone["dir_unit"] = ((x2 - x1) / length, (y2 - y1) / length)

    for zone in scene["safe_zones"]:
        zone["poly_px"] = to_px(zone["polygon"])

    return scene


def point_in_poly(point, poly_px):
    return cv2.pointPolygonTest(poly_px, (float(point[0]), float(point[1])), False) >= 0


def find_zone(scene, point):
    """
    Returns (zone_type, zone_index)
      zone_type = "road"    -> inside a red road zone (turning areas are checked first)
                  "safe"    -> inside a green zone (median, island, coned area)
                  "outside" -> anywhere else (shops, sidewalk, parking, other road)
    """
    order = sorted(
        range(len(scene["road_zones"])),
        key=lambda i: 0 if scene["road_zones"][i].get("turning_area") else 1,
    )
    for i in order:
        if point_in_poly(point, scene["road_zones"][i]["poly_px"]):
            return "road", i

    for i, zone in enumerate(scene["safe_zones"]):
        if point_in_poly(point, zone["poly_px"]):
            return "safe", i

    return "outside", -1


# =========================================================
# GEOMETRY HELPERS
# =========================================================
def box_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_w = max(0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def foot_point(box):
    """Bottom-centre of the box = where the wheels / feet touch the road."""
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, y2)


def angle_between(dir_a, dir_b):
    dot = dir_a[0] * dir_b[0] + dir_a[1] * dir_b[1]
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


def distance_in_box_heights(track_a, track_b):
    (ax, ay), (bx, by) = track_a["foot"], track_b["foot"]
    mean_h = (track_a["box_h"] + track_b["box_h"]) / 2.0
    return math.hypot(ax - bx, ay - by) / max(1.0, mean_h)


def is_ahead(track_from, track_to):
    """True if track_to is in front of track_from (along track_from's direction)."""
    dx = track_to["foot"][0] - track_from["foot"][0]
    dy = track_to["foot"][1] - track_from["foot"][1]
    d = track_from["direction"]
    return dx * d[0] + dy * d[1] > 0


def touches_border(box, frame_w, frame_h):
    x1, y1, x2, y2 = box
    mx, my = frame_w * BORDER_MARGIN, frame_h * BORDER_MARGIN
    return x1 <= mx or y1 <= my or x2 >= frame_w - mx or y2 >= frame_h - my


def person_is_riding(person_box, bike_boxes):
    px1, py1, px2, py2 = person_box
    pcx = (px1 + px2) / 2.0
    for bx1, by1, bx2, by2 in bike_boxes:
        if box_iou(person_box, (bx1, by1, bx2, by2)) >= RIDER_IOU:
            return True
        bike_h = by2 - by1
        # bottom of the person box is on the bike (riders are often boxed only from the waist up,
        # so the box bottom can be near the top of the bike). Walking pedestrians next to a bike
        # are separated later by the motion check in person_rides_bike().
        if bx1 <= pcx <= bx2 and (by1 - 0.1 * bike_h) <= py2 <= (by2 + 0.1 * bike_h):
            return True
    return False


def matching_bike(box, bike_tracks):
    """The tracked bike (with speed) that belongs to this bike box, or None."""
    for bt in bike_tracks:
        if box_iou(bt["box"], box) >= 0.7:
            return bt
    return None


def bike_passing_person(person, bike_boxes, bike_tracks):
    """
    Every bike box under this person's feet belongs to a bike that moves DIFFERENTLY from her
    (drives past / turns past). Then the bike only hides her feet: the pedestrian timer pauses.
    Unknown bike speed or a bike moving with her -> False (that is a riding sign).
    """
    under = [box for box in bike_boxes if person_is_riding(person["box"], [box])]
    if not under:
        return False
    for box in under:
        bike = matching_bike(box, bike_tracks)
        if bike is None or bike["vel"] is None or bike["speed"] is None:
            return False
        if person["vel"] is None:                      # person speed unknown: only a clearly driving bike is "passing"
            if bike["speed"] < RIDER_LOCK_BIKE_SPEED:
                return False
            continue
        rel_speed = math.hypot(person["vel"][0] - bike["vel"][0], person["vel"][1] - bike["vel"][1])
        if rel_speed / person["box_h"] <= RIDER_MAX_REL_SPEED:
            return False                               # moves together with the bike -> rider sign
    return True


def person_rides_bike(person, bike_boxes, bike_tracks):
    """
    Returns (on_bike, rides_moving_bike)
      on_bike           : this frame the person looks like a rider
      rides_moving_bike : the person moves together with a bike that drives at motorbike speed
                          (strong proof: a pedestrian cannot do that)
    Rules:
      - position: the bottom of the person box is on a bike box
      - a person standing still on a bike box = rider (riders waiting in a queue)
      - a WALKING person on a bike box is a rider only if she moves together with that bike
        (a bike passing a walking pedestrian moves at a very different speed)
    """
    person_moving = person["speed"] is not None and person["speed"] >= MOVING_MIN_SPEED
    on_bike = False
    for box in bike_boxes:
        if not person_is_riding(person["box"], [box]):
            continue
        bike = matching_bike(box, bike_tracks)
        if not person_moving:
            # standing on a standing bike = rider waiting in a queue; a bike DRIVING past a standing person is not hers
            if not (bike is not None and bike["speed"] is not None and bike["speed"] >= RIDER_LOCK_BIKE_SPEED):
                on_bike = True
            continue
        if bike is None or person["vel"] is None or bike["vel"] is None:
            continue                   # walking person, bike speed not known yet -> no proof of riding
        rel_speed = math.hypot(person["vel"][0] - bike["vel"][0], person["vel"][1] - bike["vel"][1])
        if rel_speed / person["box_h"] <= RIDER_MAX_REL_SPEED:
            on_bike = True             # moves together with the bike
            if bike["speed"] is not None and bike["speed"] >= RIDER_LOCK_BIKE_SPEED:
                return True, True      # ... and the bike is really driving
    return on_bike, False


def feet_hidden_by_vehicle(person_box, vehicle_boxes):
    """
    The bottom of the person box is inside a car/truck/bus box, well above the bottom of that vehicle
    -> we cannot see her feet (rider whose bike is behind a car, passenger in a pickup, someone behind a car).
    A real pedestrian standing on the road in front of or next to a car has her feet at about the
    bottom of the car box or lower.
    """
    px1, _, px2, py2 = person_box
    pcx = (px1 + px2) / 2.0
    for vx1, vy1, vx2, vy2 in vehicle_boxes:
        if vx1 <= pcx <= vx2 and vy1 <= py2 <= vy2 - FEET_HIDDEN_MARGIN * (vy2 - vy1):
            return True
    return False


def inside_ratio(inner, outer):
    """Share of the inner box area that lies inside the outer box."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    area = max(1.0, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1) / area


def person_moves_with_vehicle(person, vehicle_tracks):
    """Person box mostly inside a MOVING car/truck/bus box and moving together with it (passenger)."""
    if person["vel"] is None:
        return False
    for veh in vehicle_tracks:
        if veh["vel"] is None or veh["speed"] is None or veh["speed"] < MOVING_MIN_SPEED:
            continue
        if inside_ratio(person["box"], veh["box"]) < PASSENGER_INSIDE_RATIO:
            continue
        rel_speed = math.hypot(person["vel"][0] - veh["vel"][0], person["vel"][1] - veh["vel"][1])
        if rel_speed / person["box_h"] <= RIDER_MAX_REL_SPEED:
            return True
    return False


# =========================================================
# TRACKING + FILTERING (one dict per ByteTrack ID)
# =========================================================
def new_track(track_id, t):
    return {
        "id": track_id,
        "votes": Counter(),          # class votes -> majority class (stops car/truck flicker)
        "conf_sum": 0.0,
        "seen": 0,
        "first_t": t,
        "last_t": t,
        "history": deque(maxlen=120),  # (t, foot_x, foot_y, box_h)
        "head_history": deque(maxlen=120),  # (t, head_x, head_y, box_h)  top-centre of the box (people)
        "head_speed": None,          # speed of the head point (box heights / s)
        "fast_since": None,          # when this person started moving faster than walking
        "last_bike_passing_t": None, # last time a bike drove past over this person's feet
        "rider_votes": deque(maxlen=RIDER_HISTORY_FRAMES),
        "ride_together_since": None,  # when this person started moving together with a driving bike
        "rider_locked": False,        # True = proven rider, stays a rider (even if the bike box is lost)
        "last_ride_hint_t": None,     # last time this person looked like riding (on a bike / too fast)
        "ped_road_time": 0.0,        # seconds this person has been on the road with feet visible and no riding sign
        "passenger_since": None,     # when this person started moving together with a car/truck/bus around her
        "passenger_locked": False,   # True = person inside a vehicle (pickup bed, behind the windshield)
        "prev_t": None,              # time of the previous frame this track was seen
        "still_since": None,         # when this person stopped moving completely
        "stopped_since": None,
        "park_anchor": None,         # (x, y) where this vehicle stopped (foot point)
        "park_since": None,          # since when it has stayed near park_anchor
        "park_away_since": None,     # since when it is away from park_anchor (moved, or box jitter)
        "last_road_t": None,
        "group": None,
        "coco_name": "",
        "box": None,
        "foot": None,
        "box_h": 1.0,
        "box_w": 1.0,
        "speed": None,
        "vel": None,                 # velocity of the foot point in pixels/s (vx, vy)
        "moving": False,
        "direction": None,
        "zone_type": "outside",
        "zone_idx": -1,
        "turning": False,
        "confirmed": False,
        "counted": False,
        "is_rider": False,
        "status": "",
    }


def parse_yolo_result(result):
    """Tracked boxes (with ByteTrack IDs) + all two-wheeler boxes (for the rider filter)."""
    tracked = []
    bike_boxes = []
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return tracked, bike_boxes

    xyxy = boxes.xyxy.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    conf = boxes.conf.cpu().numpy()
    ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

    for i in range(len(xyxy)):
        if cls[i] not in COCO_GROUPS:
            continue
        box = tuple(float(v) for v in xyxy[i])
        if cls[i] in (1, 3):
            bike_boxes.append(box)
        if ids is not None:
            tracked.append({"id": int(ids[i]), "cls": int(cls[i]), "conf": float(conf[i]), "box": box})

    return tracked, bike_boxes


def detect_and_track(yolo_model, frame, first_frame, imgsz):
    """
    YOLO11m + ByteTrack on one frame.
    IMPORTANT: persist must ALWAYS be True. Ultralytics remembers the persist value of the
    very first call; persist=False there would reset the tracker on every frame (new IDs
    each frame). To start a new clip we reset the tracker ourselves instead.
    """
    if first_frame and getattr(yolo_model, "predictor", None) is not None:
        for tracker in getattr(yolo_model.predictor, "trackers", []):
            tracker.reset()
    results = yolo_model.track(
        frame, persist=True, tracker=TRACKER_CONFIG,
        conf=YOLO_TRACK_CONF, imgsz=imgsz, classes=list(COCO_GROUPS.keys()),
        device=DEVICE, half=USE_HALF, verbose=False,
    )
    return parse_yolo_result(results[0])


def point_speed(history, t):
    """Speed (box heights / s) of a tracked point over the last SPEED_WINDOW_S, or None."""
    points = [p for p in history if t - p[0] <= SPEED_WINDOW_S]
    if len(points) < 6 or points[-1][0] - points[0][0] < 0.4:
        return None
    x0, y0 = np.mean([p[1] for p in points[:3]]), np.mean([p[2] for p in points[:3]])
    x1, y1 = np.mean([p[1] for p in points[-3:]]), np.mean([p[2] for p in points[-3:]])
    dt = np.mean([p[0] for p in points[-3:]]) - np.mean([p[0] for p in points[:3]])
    return math.hypot(x1 - x0, y1 - y0) / max(1.0, np.mean([p[3] for p in points])) / max(1e-3, dt)


def update_movement(track, t):
    """Speed (box heights / s), moving flag, direction and how long it has been stopped."""
    track["head_speed"] = point_speed(track["head_history"], t)
    points = [p for p in track["history"] if t - p[0] <= SPEED_WINDOW_S]
    track["speed"] = None
    track["vel"] = None

    if len(points) >= 6 and points[-1][0] - points[0][0] >= 0.4:
        # average first 3 and last 3 points to reduce box jitter
        x_start = np.mean([p[1] for p in points[:3]])
        y_start = np.mean([p[2] for p in points[:3]])
        x_end = np.mean([p[1] for p in points[-3:]])
        y_end = np.mean([p[2] for p in points[-3:]])
        dt = np.mean([p[0] for p in points[-3:]]) - np.mean([p[0] for p in points[:3]])
        mean_h = np.mean([p[3] for p in points])
        dx, dy = x_end - x_start, y_end - y_start
        dist = math.hypot(dx, dy)
        track["speed"] = dist / max(1.0, mean_h) / max(1e-3, dt)
        track["vel"] = (dx / max(1e-3, dt), dy / max(1e-3, dt))
        if track["speed"] >= MOVING_MIN_SPEED and dist > 0:
            track["direction"] = (dx / dist, dy / dist)

    track["moving"] = track["speed"] is not None and track["speed"] >= MOVING_MIN_SPEED

    if track["moving"]:
        track["stopped_since"] = None
    elif track["speed"] is not None and track["stopped_since"] is None:
        track["stopped_since"] = t


def update_standing_still(track, t):
    """
    How long a vehicle has been standing still (seconds), robust to passing traffic:
    it counts as still while its foot point stays within STILL_RADIUS_BH box heights of the place
    where it stopped. Being away for less than STILL_BREAK_S (box jitter when something passes in
    front of it) does not restart the timer; really driving away does.
    """
    fx, fy = track["foot"]
    if track["park_anchor"] is None:
        track["park_anchor"], track["park_since"], track["park_away_since"] = (fx, fy), t, None
        return 0.0
    ax, ay = track["park_anchor"]
    if math.hypot(fx - ax, fy - ay) <= STILL_RADIUS_BH * track["box_h"]:
        track["park_away_since"] = None
    else:
        if track["park_away_since"] is None:
            track["park_away_since"] = t
        if t - track["park_away_since"] >= STILL_BREAK_S:       # really moved: new place, timer from now
            track["park_anchor"], track["park_since"], track["park_away_since"] = (fx, fy), t, None
    return t - track["park_since"]


def near_static_spot(track, static_spots):
    """Is this person standing where we already found a fake 'person' (post, sign)?"""
    fx, fy = track["foot"]
    for sx, sy, sh in static_spots:
        if math.hypot(fx - sx, fy - sy) <= 0.5 * sh:
            return True
    return False


def update_tracks(tracks, detections, bike_boxes, t, scene, static_spots=None):
    """static_spots: list of places where a 'person' never moved (filled during the run)."""
    if static_spots is None:
        static_spots = []

    # ---- pass 1: position, movement, zone of every object in this frame ----
    updated = []
    for det in detections:
        track = tracks.get(det["id"])
        if track is None:
            track = new_track(det["id"], t)
            tracks[det["id"]] = track

        track["votes"][det["cls"]] += 1
        majority_cls = track["votes"].most_common(1)[0][0]
        track["group"] = COCO_GROUPS[majority_cls]
        track["coco_name"] = COCO_NAMES[majority_cls]

        track["conf_sum"] += det["conf"]
        track["seen"] += 1
        track["prev_t"] = track["last_t"] if track["seen"] > 1 else None
        track["last_t"] = t
        track["box"] = det["box"]
        track["foot"] = foot_point(det["box"])
        track["box_h"] = max(1.0, det["box"][3] - det["box"][1])
        track["box_w"] = max(1.0, det["box"][2] - det["box"][0])
        track["history"].append((t, track["foot"][0], track["foot"][1], track["box_h"]))
        track["head_history"].append((t, (det["box"][0] + det["box"][2]) / 2.0, det["box"][1], track["box_h"]))

        update_movement(track, t)

        zone_type, zone_idx = find_zone(scene, track["foot"])
        track["zone_type"] = zone_type
        track["zone_idx"] = zone_idx
        track["turning"] = zone_type == "road" and scene["road_zones"][zone_idx].get("turning_area", False)
        if zone_type == "road":
            track["last_road_t"] = t

        avg_conf = track["conf_sum"] / track["seen"]
        track["confirmed"] = track["seen"] >= CONFIRM_FRAMES and avg_conf >= MIN_AVG_CONF[track["group"]]
        updated.append(track)

    # two-wheelers in this frame (with their speed) for the rider check
    bike_tracks = [tr for tr in updated if tr["group"] == "motorcycle"]
    # cars / trucks / buses in this frame (for hidden feet and passengers)
    vehicle_tracks = [tr for tr in updated if tr["group"] in ("light", "heavy")]
    vehicle_boxes = [tr["box"] for tr in vehicle_tracks]

    # ---- pass 2: status (counted or not) ----
    for track in updated:
        zone_type = track["zone_type"]

        if track["group"] == "person":
            # too fast to walk: the HEAD moves faster than walking for 1 s in a row
            if track["head_speed"] is not None and track["head_speed"] >= PERSON_MAX_WALK_SPEED:
                if track["fast_since"] is None:
                    track["fast_since"] = t
            else:
                track["fast_since"] = None
            too_fast_to_walk = track["fast_since"] is not None and t - track["fast_since"] >= PERSON_FAST_FOR_S
            on_bike, rides_moving_bike = person_rides_bike(track, bike_boxes, bike_tracks)
            track["rider_votes"].append(on_bike or too_fast_to_walk)

            # riding sign: before a person is confirmed as pedestrian, ANY bike box under her feet counts
            # (riders whose bike is half hidden); after confirmation only the motion-checked vote counts,
            # so a bike passing a pedestrian does not reset her
            bike_under_feet = person_is_riding(track["box"], bike_boxes)
            bike_passing = bike_under_feet and bike_passing_person(track, bike_boxes, bike_tracks)
            if bike_passing:
                track["last_bike_passing_t"] = t
            elif bike_under_feet and track["last_bike_passing_t"] is not None and t - track["last_bike_passing_t"] <= 0.5:
                bike_passing = True        # same passing bike, its speed was unclear for a few frames
            not_confirmed_yet = track["status"] != "PED ON ROAD"
            if on_bike or too_fast_to_walk or (bike_under_feet and not bike_passing and not_confirmed_yet):
                track["last_ride_hint_t"] = t

            # proven rider: moved together with a driving bike for 1 s -> stays a rider
            # (keeps riders correct while they wait in a queue and YOLO loses their bike box)
            if rides_moving_bike:
                if track["ride_together_since"] is None:
                    track["ride_together_since"] = t
                if t - track["ride_together_since"] >= RIDER_LOCK_S:
                    track["rider_locked"] = True
            else:
                track["ride_together_since"] = None

            # passenger: inside a car/truck/bus box and moving together with it for 1 s -> IN VEHICLE
            if person_moves_with_vehicle(track, vehicle_tracks):
                if track["passenger_since"] is None:
                    track["passenger_since"] = t
                if t - track["passenger_since"] >= PASSENGER_LOCK_S:
                    track["passenger_locked"] = True
            else:
                track["passenger_since"] = None
            feet_hidden = feet_hidden_by_vehicle(track["box"], vehicle_boxes)

            # a confirmed pedestrian needs stronger proof (80 %) to be switched to rider
            needed = PED_TO_RIDER_VOTES if track["status"] == "PED ON ROAD" else 0.5
            track["is_rider"] = track["rider_locked"] or sum(track["rider_votes"]) >= needed * len(track["rider_votes"])
            too_small = track["box_h"] < PED_MIN_BOX_H_RATIO * scene.get("frame_h", 1440)

            # a "person" that never moves for 10 s is an object YOLO mistakes for a person (post, sign)
            if track["speed"] is not None and track["speed"] < STATIC_MAX_SPEED:
                if track["still_since"] is None:
                    track["still_since"] = t
            elif track["speed"] is not None:
                track["still_since"] = None
            is_static_object = track["still_since"] is not None and t - track["still_since"] >= STATIC_PERSON_S
            # YOLO often loses the post and finds it again with a NEW ID: remember the spot
            if is_static_object and not near_static_spot(track, static_spots):
                static_spots.append((track["foot"][0], track["foot"][1], track["box_h"]))
            elif not track["moving"] and near_static_spot(track, static_spots):
                is_static_object = True

            # pedestrian timer: on the road, not a rider, and no sign of riding -> any riding sign restarts it.
            # While the feet are hidden (behind a car/truck/bus, or a bike drives past her) the timer only PAUSES.
            # A CONFIRMED pedestrian is not reset by one riding sign: only by really becoming a rider
            # (80 % of the last 15 frames, or moving together with a driving bike for 1 s).
            dt = min(0.5, t - track["prev_t"]) if track["prev_t"] is not None else 0.0
            confirmed_ped = track["status"] == "PED ON ROAD"
            if zone_type == "road" and not track["is_rider"] and (confirmed_ped or track["last_ride_hint_t"] != t):
                if not feet_hidden and not bike_passing:
                    track["ped_road_time"] += dt
            else:
                track["ped_road_time"] = 0.0

            if track["passenger_locked"]:
                track["status"] = "IN VEHICLE"
                track["counted"] = False
            elif track["is_rider"]:
                track["status"] = "RIDER"
                track["counted"] = False
            elif is_static_object:
                track["status"] = "STATIC OBJECT"
                track["counted"] = False
            elif too_small:
                track["status"] = "PERSON TOO FAR"
                track["counted"] = False
            elif zone_type == "road":
                # counted only after 2 s on the road with no riding sign (riders whose bike box is missed)
                on_road_long_enough = track["ped_road_time"] >= PED_CONFIRM_S - 1e-6
                track["status"] = "PED ON ROAD" if on_road_long_enough else "PED ENTERING ROAD"
                track["counted"] = on_road_long_enough
            elif zone_type == "safe":
                track["status"] = "PED SAFE AREA"
                track["counted"] = False
            else:
                track["status"] = "PED SIDEWALK"
                track["counted"] = False
        else:
            still_for = update_standing_still(track, t)
            if zone_type == "road":
                # Inside the road zone: counted (moving traffic, traffic jam, waiting to turn) ...
                # ... except a vehicle standing still for 60 s: parked on the road, not part of the traffic
                if still_for >= PARKED_ON_ROAD_AFTER_S:
                    track["status"] = "PARKED ON ROAD"
                    track["counted"] = False
                else:
                    track["status"] = "STOPPED ON ROAD" if still_for >= STOPPED_LABEL_AFTER_S else "ON ROAD"
                    track["counted"] = True
            else:
                # Outside the road zone: parked if it stays still, never counted
                track["status"] = "PARKED" if still_for >= PARKED_AFTER_S else "OFF ROAD"
                track["counted"] = False

        track["counted"] = track["counted"] and track["confirmed"]

    # forget tracks that are gone
    for track_id in [k for k, v in tracks.items() if t - v["last_t"] > FORGET_TRACK_AFTER_S]:
        del tracks[track_id]


def visible_tracks(tracks, t):
    """Confirmed tracks seen in the current frame."""
    return [tr for tr in tracks.values() if tr["last_t"] == t and tr["confirmed"]]


def count_now(tracks, t):
    counts = {
        "motorcycle": 0, "light": 0, "heavy": 0, "pedestrian": 0,   # used for the ML row
        "parked": 0, "off_road": 0, "stopped_on_road": 0,
        "ped_safe_area": 0, "ped_sidewalk": 0, "riders": 0, "turning_area": 0,
    }
    for tr in visible_tracks(tracks, t):
        if tr["group"] == "person":
            if tr["status"] in ("RIDER", "IN VEHICLE"):
                counts["riders"] += 1             # riders + passengers (not pedestrians)
            elif tr["counted"]:
                counts["pedestrian"] += 1
            elif tr["status"] == "PED SAFE AREA":
                counts["ped_safe_area"] += 1
            elif tr["status"] in ("PED SIDEWALK", "STATIC OBJECT", "PERSON TOO FAR"):
                counts["ped_sidewalk"] += 1
            continue

        if tr["counted"]:
            counts[tr["group"]] += 1
            if tr["status"] == "STOPPED ON ROAD":
                counts["stopped_on_road"] += 1
            if tr["turning"]:
                counts["turning_area"] += 1
        elif tr["status"] in ("PARKED", "PARKED ON ROAD"):
            counts["parked"] += 1
        else:
            counts["off_road"] += 1
    return counts


# =========================================================
# ML ROW + PREDICTION
# =========================================================
def new_row_window():
    return {"motorcycle": 0, "light": 0, "heavy": 0, "pedestrian": 0, "turning_area": 0}


def update_row_window(window, counts):
    """Keep the MAX count seen during the 1-second window (same as last semester)."""
    for key in window:
        window[key] = max(window[key], counts[key])


def merge_windows(windows):
    """Max of each count over the last few 1-second windows."""
    merged = new_row_window()
    for w in windows:
        update_row_window(merged, w)
    return merged


def build_ml_row(scene, video_t, window):
    clock = scene["start_dt"] + timedelta(seconds=video_t)
    hour = clock.hour

    road_type = scene["road_type"]
    if window["turning_area"] > 0:
        road_type = "Intersection_Junction"   # a road user is inside a junction / U-turn area

    row = {
        "hour_sin": round(math.sin(2 * math.pi * hour / 24.0), 4),
        "hour_cos": round(math.cos(2 * math.pi * hour / 24.0), 4),
        "is_weekend": int(clock.weekday() >= 5),
        "province_clean": scene["province"],
        "weather_group": scene["weather"],
        "road_type_group": road_type,
        "motorcycle_count": int(window["motorcycle"]),
        "total_light_vehicles": int(window["light"]),
        "total_heavy_vehicles": int(window["heavy"]),
        "has_pedestrian": int(window["pedestrian"] > 0),
    }
    return row, clock


def road_is_empty(row):
    return (row["motorcycle_count"] + row["total_light_vehicles"]
            + row["total_heavy_vehicles"] + row["has_pedestrian"]) == 0


def ml_predict(ml_pipe, label_encoder, row):
    proba = ml_pipe.predict_proba(pd.DataFrame([row]))[0]
    names = list(label_encoder.classes_)
    return {cls: float(proba[names.index(cls)]) for cls in RISK_CLASSES}


# =========================================================
# RISK SELECTOR (makes the ML output stable for the LED)
# =========================================================
def new_selector():
    return {
        "prob_history": deque(maxlen=SMOOTH_ROWS),
        "top_history": deque(maxlen=STABLE_ROWS),
        "smoothed": None,
        "smooth_top": None,
        "stable_class": None,
        "led_class": None,
        "led_since": 0.0,
        "led_last_ok": 0.0,
        "empty_since": None,
    }


def update_selector(sel, probs, t):
    """
    1. Smooth: average of the last 5 ML rows
    2. Stable: same top class for 3 rows and smoothed probability >= 0.55
    3. Hold: an LED advisory stays at least 5 s; it stays on while its class is still the top
       one and >= 0.45 (hysteresis); cleared after 3 s without that
    probs = None means the road was empty (no row sent to the ML).
    """
    if probs is None:
        if sel["empty_since"] is None:
            sel["empty_since"] = t
        if t - sel["empty_since"] >= EMPTY_ROAD_RESET_S:
            sel["prob_history"].clear()
            sel["top_history"].clear()
            sel["smoothed"] = None
            sel["smooth_top"] = None
        stable = None
    else:
        sel["empty_since"] = None
        sel["prob_history"].append([probs[c] for c in RISK_CLASSES])
        avg = np.mean(np.array(sel["prob_history"]), axis=0)
        sel["smoothed"] = {c: float(avg[i]) for i, c in enumerate(RISK_CLASSES)}
        top = RISK_CLASSES[int(np.argmax(avg))]
        sel["smooth_top"] = top
        sel["top_history"].append(top)

        same_top = len(sel["top_history"]) == STABLE_ROWS and len(set(sel["top_history"])) == 1
        stable = top if same_top and sel["smoothed"][top] >= LED_MIN_PROB else None

    sel["stable_class"] = stable

    # hysteresis: the shown class stays "ok" while it is still the top class and >= LED_KEEP_PROB
    if (sel["led_class"] is not None and sel["smoothed"] is not None
            and sel["smooth_top"] == sel["led_class"] and sel["smoothed"][sel["led_class"]] >= LED_KEEP_PROB):
        sel["led_last_ok"] = t

    if stable is not None:
        if sel["led_class"] is None:
            sel["led_class"] = stable
            sel["led_since"] = t
            sel["led_last_ok"] = t
        elif stable == sel["led_class"]:
            sel["led_last_ok"] = t
        elif t - sel["led_since"] >= LED_MIN_HOLD_S:
            sel["led_class"] = stable
            sel["led_since"] = t
            sel["led_last_ok"] = t
    elif sel["led_class"] is not None:
        if t - sel["led_last_ok"] >= LED_CLEAR_AFTER_S and t - sel["led_since"] >= LED_MIN_HOLD_S:
            sel["led_class"] = None


# =========================================================
# SIMPLE CV CHECKS (one small function per risk class)
# Each returns a list of evidence: {"ids": [...], "text": "..."}
# =========================================================
def closing_speed(a, b):
    """How fast two road users get closer to each other (box heights per second).
    > 0 = getting closer, < 0 = moving apart. Uses the ByteTrack movement of both."""
    if a["vel"] is None or b["vel"] is None:
        return 0.0
    dx = b["foot"][0] - a["foot"][0]
    dy = b["foot"][1] - a["foot"][1]
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return 0.0
    dvx = b["vel"][0] - a["vel"][0]
    dvy = b["vel"][1] - a["vel"][1]
    closing_px = -(dx * dvx + dy * dvy) / dist
    return closing_px / ((a["box_h"] + b["box_h"]) / 2.0)


def check_rear_end(vehicles):
    """Two moving vehicles, same direction, same zone, one close behind the other AND catching up
    (a slow queue where everybody moves at the same speed is not a rear-end risk)."""
    evidence = []
    for i, a in enumerate(vehicles):
        for b in vehicles[i + 1:]:
            if a["zone_idx"] != b["zone_idx"]:
                continue
            if angle_between(a["direction"], b["direction"]) > REAR_MAX_ANGLE:
                continue
            gap = distance_in_box_heights(a, b)
            if gap > REAR_MAX_GAP_BH:
                continue
            follower, leader = (b, a) if is_ahead(b, a) else (a, b)
            # side offset must be small (same lane, not side by side)
            dx = leader["foot"][0] - follower["foot"][0]
            dy = leader["foot"][1] - follower["foot"][1]
            d = follower["direction"]
            side_offset = abs(dx * d[1] - dy * d[0])
            if side_offset > 0.8 * (a["box_w"] + b["box_w"]) / 2.0:
                continue
            closing = closing_speed(follower, leader)
            if closing < MIN_CLOSING_SPEED:
                continue          # not catching up (same speed or the gap is opening)
            evidence.append({
                "ids": [follower["id"], leader["id"]],
                "text": f"#{follower['id']} closing in on #{leader['id']} (gap {gap:.1f} bh, closing {closing:.1f} bh/s)",
            })
    return evidence


def check_head_on(vehicles, scene):
    """In one lane zone: a vehicle moving AGAINST the lane direction toward a normal vehicle."""
    evidence = []
    for wrong in vehicles:
        zone = scene["road_zones"][wrong["zone_idx"]]
        if zone["dir_unit"] is None or zone.get("turning_area"):
            continue
        if angle_between(wrong["direction"], zone["dir_unit"]) < 120:
            continue   # not going the wrong way
        for normal in vehicles:
            if normal is wrong or normal["zone_idx"] != wrong["zone_idx"]:
                continue
            if angle_between(normal["direction"], zone["dir_unit"]) > 60:
                continue
            dist = distance_in_box_heights(wrong, normal)
            if dist <= HEADON_MAX_DIST_BH and is_ahead(wrong, normal):
                evidence.append({
                    "ids": [wrong["id"], normal["id"]],
                    "text": f"#{wrong['id']} moving against lane direction toward #{normal['id']} ({dist:.1f} bh)",
                })
    return evidence


def check_side_impact(vehicles):
    """Crossing / turning paths: directions 45-135 degrees apart, close, one in a turning area,
    AND not moving apart (approaching or passing each other; once they separate it is over,
    and one that already passed and drives away is not a conflict)."""
    evidence = []
    for i, a in enumerate(vehicles):
        for b in vehicles[i + 1:]:
            if not (a["turning"] or b["turning"]):
                continue
            angle = angle_between(a["direction"], b["direction"])
            if not (SIDE_MIN_ANGLE <= angle <= SIDE_MAX_ANGLE):
                continue
            dist = distance_in_box_heights(a, b)
            if dist > SIDE_MAX_DIST_BH:
                continue
            closing = closing_speed(a, b)
            if closing < -SIDE_MAX_SEPARATING:
                continue          # moving apart / already passed
            evidence.append({
                "ids": [a["id"], b["id"]],
                "text": f"#{a['id']} and #{b['id']} crossing paths ({angle:.0f} deg, {dist:.1f} bh, not moving apart)",
            })
    return evidence


def check_pedestrian(vehicles, pedestrians):
    """Pedestrian on the road and a moving vehicle approaching close by."""
    evidence = []
    for ped in pedestrians:
        for veh in vehicles:
            dist = math.hypot(ped["foot"][0] - veh["foot"][0], ped["foot"][1] - veh["foot"][1]) / veh["box_h"]
            if dist <= PED_MAX_DIST_BH and is_ahead(veh, ped):
                evidence.append({
                    "ids": [ped["id"], veh["id"]],
                    "text": f"pedestrian #{ped['id']} on road, #{veh['id']} approaching ({dist:.1f} bh)",
                })
    return evidence


def check_run_off_road(all_vehicles, t, frame_w, frame_h):
    """A vehicle that was on the road a moment ago drives INTO a green zone (grass, median, kerb,
    shoulder) while still moving. Leaving the road anywhere else (out of the counting area, into a
    side road, exit or parking) is normal driving and does not count."""
    evidence = []
    for veh in all_vehicles:
        if veh["zone_type"] != "safe" or veh["last_road_t"] is None:
            continue          # only driving into a green (off-road) zone counts
        if t - veh["last_road_t"] > RUNOFF_RECENT_ROAD_S:
            continue
        if veh["speed"] is None or veh["speed"] < RUNOFF_MIN_SPEED:
            continue
        if touches_border(veh["box"], frame_w, frame_h):
            continue
        evidence.append({"ids": [veh["id"]], "text": f"#{veh['id']} left the road onto grass / median"})
    return evidence


def run_cv_checks(tracks, scene, t, frame_w, frame_h):
    current = visible_tracks(tracks, t)
    all_vehicles = [tr for tr in current if tr["group"] != "person"]
    moving_on_road = [tr for tr in all_vehicles if tr["counted"] and tr["moving"] and tr["direction"]]
    peds_on_road = [tr for tr in current if tr["group"] == "person" and tr["counted"]]

    return {
        "Head-on": check_head_on(moving_on_road, scene),
        "Pedestrian": check_pedestrian(moving_on_road, peds_on_road),
        "Rear-end": check_rear_end(moving_on_road),
        "Run-off-road": check_run_off_road(all_vehicles, t, frame_w, frame_h),
        "Side-impact/Intersection": check_side_impact(moving_on_road),
    }


# =========================================================
# DRAWING
# =========================================================
def draw_zones(img, scene, scale):
    overlay = img.copy()
    for zone in scene["road_zones"]:
        pts = (zone["poly_px"] * scale).astype(np.int32)
        color = COLOR_TURN_ZONE if zone.get("turning_area") else COLOR_ROAD_ZONE
        cv2.polylines(overlay, [pts], True, color, 2)
        if zone["dir_unit"] is not None:
            (x1, y1), (x2, y2) = (np.array(zone["direction"]) * [img.shape[1], img.shape[0]]).astype(int)
            cv2.arrowedLine(overlay, (x1, y1), (x2, y2), color, 2, tipLength=0.08)
    for zone in scene["safe_zones"]:
        pts = (zone["poly_px"] * scale).astype(np.int32)
        cv2.polylines(overlay, [pts], True, COLOR_SAFE_ZONE, 2)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)


def draw_tracks(img, tracks, t, scale):
    for tr in visible_tracks(tracks, t):
        if tr["status"] in ("RIDER", "IN VEHICLE"):
            continue
        x1, y1, x2, y2 = [int(v * scale) for v in tr["box"]]

        if tr["group"] == "person":
            color = COLOR_PED_ROAD if tr["counted"] else COLOR_PARKED   # grey = not counted
            label = f"{tr['id']} person"
        elif tr["status"] in ("PARKED", "OFF ROAD", "PARKED ON ROAD"):
            color = COLOR_PARKED
            label = f"{tr['id']} {tr['coco_name']}"
        else:
            color = GROUP_COLORS[tr["group"]]
            label = f"{tr['id']} {tr['coco_name']}"

        if tr["status"] == "PARKED":
            label += " PARKED"
        elif tr["status"] == "PARKED ON ROAD":
            label += " PARKED ON ROAD"
        elif tr["status"] == "STOPPED ON ROAD":
            label += " STOPPED"
        elif tr["status"] == "PED ON ROAD":
            label += " ON ROAD"

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, y1), color, -1)
        cv2.putText(img, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

        # small arrow = movement direction from ByteTrack history
        if tr["moving"] and tr["direction"] and tr["group"] != "person":
            fx, fy = tr["foot"][0] * scale, tr["foot"][1] * scale
            length = 0.6 * tr["box_h"] * scale
            end = (int(fx + tr["direction"][0] * length), int(fy + tr["direction"][1] * length))
            cv2.arrowedLine(img, (int(fx), int(fy)), end, color, 2, tipLength=0.3)


def draw_evidence(img, tracks, checks, active_events, scale):
    event_ids = {tid for ev in active_events.values() for tid in ev["ids_set"]}
    for cls, evidence in checks.items():
        for ev in evidence:
            points = [tracks[i]["foot"] for i in ev["ids"] if i in tracks]
            if not points:
                continue
            color = COLOR_EVENT if any(i in event_ids for i in ev["ids"]) else COLOR_CHECK
            pts = [(int(x * scale), int(y * scale)) for x, y in points]
            for p in pts:
                cv2.circle(img, p, 6, color, -1)
            if len(pts) == 2:
                cv2.line(img, pts[0], pts[1], color, 3)
            cv2.putText(img, cls.split("/")[0], (pts[0][0] + 8, pts[0][1] + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def add_led_band(img, led_state, clock_text):
    """Snapshot = video frame + the virtual LED board as it looked at that moment (below the frame)."""
    h, w = img.shape[:2]
    band_h = 90
    band = np.zeros((band_h, w, 3), dtype=np.uint8)
    band[:] = (39, 42, 19)                                         # dark green (LED board)
    colors = {"confirmed": (92, 138, 255), "advisory": (102, 209, 255), "default": (176, 236, 230)}
    color = colors.get(led_state["kind"], (176, 236, 230))
    cv2.putText(band, "VIRTUAL LED  |  " + clock_text, (14, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (150, 170, 160), 1, cv2.LINE_AA)
    text = led_state["message"]
    scale = 1.1
    while cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 2)[0][0] > w - 40 and scale > 0.5:
        scale -= 0.05
    tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 2)[0][0]
    cv2.putText(band, text, ((w - tw) // 2, 68), cv2.FONT_HERSHEY_DUPLEX, scale, color, 2, cv2.LINE_AA)
    return np.vstack([img, band])


# =========================================================
# MODEL LOADING (once, shared by every run)
# =========================================================
_MODELS = {}
_MODEL_LOCK = threading.Lock()


def load_models(ml_model=None):
    """YOLO + the chosen ML model (each loaded once, then kept in memory)."""
    ml_model = ml_model or ML_MODEL
    if ml_model not in ML_MODELS:
        raise ValueError(f"unknown ML model {ml_model!r}, use one of {list(ML_MODELS)}")
    with _MODEL_LOCK:
        if "yolo" not in _MODELS:
            print(f"Loading YOLO: {YOLO_MODEL_PATH.name} on {'GPU' if DEVICE == 0 else 'CPU'}")
            _MODELS["yolo"] = YOLO(str(YOLO_MODEL_PATH))
        if ml_model not in _MODELS:
            folder = ML_MODELS[ml_model]["folder"]
            with open(folder / "best_pipeline.pkl", "rb") as f:
                pipe = pickle.load(f)
            with open(folder / "label_encoder.pkl", "rb") as f:
                labels = pickle.load(f)
            if list(labels.classes_) != RISK_CLASSES:
                raise RuntimeError(f"{folder}: classes {list(labels.classes_)} differ from {RISK_CLASSES}")
            _MODELS[ml_model] = (pipe, labels)
            print(f"ML pipeline loaded ({ML_MODELS[ml_model]['name']}).")
    pipe, labels = _MODELS[ml_model]
    return _MODELS["yolo"], pipe, labels


def device_name():
    if DEVICE == 0:
        return f"GPU - {torch.cuda.get_device_name(0)}"
    return "CPU"


# =========================================================
# LOG FILES (runs/<clip>_<date_time>/)
# =========================================================
ROW_COLUMNS = [
    "video_s", "clock", "sent_to_ml",
    "hour_sin", "hour_cos", "is_weekend", "province_clean", "weather_group", "road_type_group",
    "motorcycle_count", "total_light_vehicles", "total_heavy_vehicles", "has_pedestrian",
    "p_head_on", "p_pedestrian", "p_rear_end", "p_run_off_road", "p_side_impact",
    "raw_top_class", "smoothed_top_class", "stable_class", "led_message", "led_kind",
    "baseline_led_message",
]
PROB_KEYS = dict(zip(RISK_CLASSES, ["p_head_on", "p_pedestrian", "p_rear_end", "p_run_off_road", "p_side_impact"]))

EVENT_COLUMNS = [
    "event_id", "clip", "risk_class", "start_s", "end_s", "duration_s", "start_clock",
    "track_ids", "participants", "ml_probability", "ml_top_class", "cv_evidence",
    "motorcycle_count", "total_light_vehicles", "total_heavy_vehicles", "has_pedestrian",
    "road_type_group", "led_message", "led_kind", "snapshot",
]


def write_events_csv(path, events, columns=None):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns or EVENT_COLUMNS)
        writer.writeheader()
        for ev in events:
            writer.writerow({k: ev.get(k, "") for k in (columns or EVENT_COLUMNS)})


def participants_text(tracks, ids):
    names = []
    for i in ids:
        tr = tracks.get(i)
        names.append(f"{tr['coco_name'] if tr else 'object'}#{i}")
    return " + ".join(names)


# =========================================================
# MAIN LOOP (one clip)
# =========================================================
def parse_time_arg(text, scene):
    """
    Debug start / end time -> seconds in the video.
      "07:41:30"  (HH:MM:SS)  = CAMERA CLOCK, the time shown in the events / on the video
      "11:10"     (MM:SS)     = time in the video file
      "670"                   = seconds in the video file
    """
    if text is None or str(text).strip() == "":
        return None
    parts = str(text).strip().split(":")
    if len(parts) == 3:
        h, m, s = (float(p) for p in parts)
        start = scene["start_dt"]
        clock_s = h * 3600 + m * 60 + s
        start_s = start.hour * 3600 + start.minute * 60 + start.second
        return max(0.0, (clock_s - start_s) % 86400)
    if len(parts) == 2:
        return max(0.0, float(parts[0]) * 60 + float(parts[1]))
    return max(0.0, float(parts[0]))


def run_clip(clip_key, live=None, stop_flag=None, realtime=False, max_seconds=None,
             imgsz=YOLO_IMGSZ, frame_step=1, start_s=None, ml_model=None):
    """
    live        : dict shared with the dashboard (None = no dashboard)
    stop_flag   : threading.Event to stop early
    realtime    : play at the video's own speed (dashboard). False = as fast as possible.
    max_seconds : stop at this time in the video (seconds)
    start_s     : DEBUG - start at this time in the video (seconds) instead of the beginning.
                  Such a run is "partial": it is not used by the evaluation.
    ml_model    : "smote" (default, ML_MODEL) or "random_over"
    """
    ml_model = ml_model or ML_MODEL
    yolo_model, ml_pipe, label_encoder = load_models(ml_model)
    scene = load_scene(clip_key)
    video_path = BASE_DIR / scene["video"]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_s = total_frames / fps
    if max_seconds:
        duration_s = min(duration_s, max_seconds)
    start_s = min(start_s or 0.0, max(0.0, duration_s - 1.0))
    start_frame = int(start_s * fps)
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)   # DEBUG: jump to the moment we want to look at

    scene_to_pixels(scene, frame_w, frame_h)
    scale = STREAM_WIDTH / frame_w

    # ---- run folder ----
    run_id = f"{clip_key}{ML_MODELS[ml_model]['run_tag']}_{datetime.now():%Y%m%d_%H%M%S}"   # e.g. landao_ro_2026...
    run_dir = RUNS_DIR / run_id
    (run_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    rows_file = open(run_dir / "rows.csv", "w", newline="", encoding="utf-8")
    rows_writer = csv.DictWriter(rows_file, fieldnames=ROW_COLUMNS)
    rows_writer.writeheader()

    # ---- state ----
    tracks = {}
    static_spots = []          # places where a "person" never moves (e.g. a post) -> never counted
    window = new_row_window()
    recent_windows = deque(maxlen=max(1, int(round(ROW_COUNT_WINDOW_S / ROW_INTERVAL_S))))
    selector = new_selector()
    next_row_t = start_frame / fps + ROW_INTERVAL_S
    last_row = None            # last row sent to the ML: {"t", "row", "probs"}
    rows_tail = deque(maxlen=40)
    cv_since = {c: None for c in RISK_CLASSES}
    cv_episodes = {c: 0 for c in RISK_CLASSES}   # how many times each CV check held for 1 s
    cv_was_active = {c: False for c in RISK_CLASSES}
    debug_eps = {c: [] for c in DEBUG_EPISODE_CLASSES}       # DEBUG: CV episodes of Run-off-road / Head-on
    debug_new = {c: None for c in DEBUG_EPISODE_CLASSES}     # DEBUG: episode that started in this frame (snapshot after drawing)
    active_events = {}         # class -> event dict
    warned_pedestrians = set() # person IDs that already had a Pedestrian event (PED_ONE_EVENT_PER_PERSON)
    events = []
    withdrawn_events = []      # Pedestrian events whose "pedestrian" turned out to be a rider / passenger
    next_event_id = 1
    led_state = {"message": DEFAULT_LED_MESSAGE, "kind": "default", "class": None}
    led_changes = 0            # new system: LED message changes (checked every row)
    baseline_changes = 0       # last semester's rule on the same rows (raw ML class if >= 0.55)
    raw_changes = 0
    last_raw_top = None
    last_led_msg = DEFAULT_LED_MESSAGE
    last_baseline_msg = DEFAULT_LED_MESSAGE
    rows_sent = 0
    rows_empty = 0
    unique_ids = {"motorcycle": set(), "light": set(), "heavy": set(), "person": set()}

    frame_idx = start_frame - 1
    processed = 0
    start_wall = time.time()
    fps_timer = time.time()
    proc_fps = 0.0
    status = "running"

    if live is not None:
        live.update({
            "status": "running", "clip_key": clip_key, "clip_name": scene["clip_name"],
            "video": scene["video"], "run_id": run_id, "device": device_name(),
            "ml_model": ml_model, "ml_model_name": ML_MODELS[ml_model]["name"],
            "fps_video": round(fps, 2), "total_frames": total_frames, "duration_s": round(duration_s, 1),
            "frame_size": f"{frame_w}x{frame_h}", "scene": {
                k: scene[k] for k in ("clip_name", "start_time", "time_source", "province", "weather", "road_type")
            },
            "zones": {
                "road": [{"name": z["name"], "turning_area": z.get("turning_area", False),
                          "has_direction": z.get("direction") is not None} for z in scene["road_zones"]],
                "safe": [z["name"] for z in scene["safe_zones"]],
            },
            "events": [], "rows_tail": [], "error": None,
        })

    try:
        while True:
            if stop_flag is not None and stop_flag.is_set():
                status = "stopped"
                break

            ok, frame = cap.read()
            if not ok:
                # long CCTV files sometimes have a few broken frames: skip them instead of stopping
                skipped = 0
                while not ok and skipped < 100 and frame_idx + skipped + 1 < total_frames - 1:
                    skipped += 1
                    ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += skipped
            frame_idx += 1
            t = frame_idx / fps
            if max_seconds and t > max_seconds:
                status = "partial"          # test run with --max-seconds / --to (not the whole clip)
                break
            if frame_step > 1 and frame_idx % frame_step != 0:
                continue

            # ---------- 1. YOLO + ByteTrack ----------
            detections, bike_boxes = detect_and_track(yolo_model, frame, processed == 0, imgsz)
            processed += 1

            # ---------- 2. tracks, zones, filtering ----------
            update_tracks(tracks, detections, bike_boxes, t, scene, static_spots)
            counts = count_now(tracks, t)
            update_row_window(window, counts)
            for tr in visible_tracks(tracks, t):
                if tr["counted"]:
                    unique_ids[tr["group"]].add(tr["id"])

            # ---------- 3. ML row every 1 second ----------
            if t >= next_row_t:
                recent_windows.append(window)
                row, clock = build_ml_row(scene, t, merge_windows(recent_windows))
                if road_is_empty(row):
                    probs = None
                    rows_empty += 1
                else:
                    probs = ml_predict(ml_pipe, label_encoder, row)
                    rows_sent += 1
                    last_row = {"t": t, "row": row, "probs": probs}
                    raw_top = max(probs, key=probs.get)
                    if last_raw_top is not None and raw_top != last_raw_top:
                        raw_changes += 1
                    last_raw_top = raw_top

                update_selector(selector, probs, t)

                log_row = {"video_s": round(t, 2), "clock": clock.strftime("%H:%M:%S"),
                           "sent_to_ml": int(probs is not None), **row}
                for cls, key in PROB_KEYS.items():
                    log_row[key] = round(probs[cls], 4) if probs else ""
                log_row["raw_top_class"] = max(probs, key=probs.get) if probs else ""
                log_row["smoothed_top_class"] = selector["smooth_top"] or ""
                log_row["stable_class"] = selector["stable_class"] or ""
                log_row["led_message"] = led_state["message"]
                log_row["led_kind"] = led_state["kind"]

                # last semester's LED rule on the same row, for the stability comparison
                if probs and probs[max(probs, key=probs.get)] >= LED_MIN_PROB:
                    baseline_msg = LED_MESSAGES[max(probs, key=probs.get)]
                else:
                    baseline_msg = DEFAULT_LED_MESSAGE
                log_row["baseline_led_message"] = baseline_msg
                baseline_changes += int(baseline_msg != last_baseline_msg)
                led_changes += int(led_state["message"] != last_led_msg)
                last_baseline_msg, last_led_msg = baseline_msg, led_state["message"]
                rows_writer.writerow(log_row)
                rows_file.flush()               # long runs: keep rows on disk even if the PC stops
                rows_tail.append(log_row)

                window = new_row_window()
                next_row_t += ROW_INTERVAL_S

            # ---------- 4. simple CV checks ----------
            checks = run_cv_checks(tracks, scene, t, frame_w, frame_h)
            if PED_ONE_EVENT_PER_PERSON:
                # pedestrians already warned about are ignored, except while their own event is still going on
                ongoing = active_events["Pedestrian"]["ids_set"] if "Pedestrian" in active_events else set()
                checks["Pedestrian"] = [item for item in checks["Pedestrian"]
                                        if item["ids"][0] not in warned_pedestrians or item["ids"][0] in ongoing]
            cv_active = {}
            for cls in RISK_CLASSES:
                if checks[cls]:
                    if cv_since[cls] is None:
                        cv_since[cls] = t
                else:
                    cv_since[cls] = None
                cv_active[cls] = cv_since[cls] is not None and t - cv_since[cls] >= CV_HOLD_S
                if cv_active[cls] and not cv_was_active[cls]:
                    cv_episodes[cls] += 1
                    if DEBUG_SAVE_EPISODES and cls in DEBUG_EPISODE_CLASSES:
                        debug_new[cls] = debug_start_episode(cls, debug_eps[cls], checks[cls], tracks, cv_since[cls], scene)
                if DEBUG_SAVE_EPISODES and cls in DEBUG_EPISODE_CLASSES and cv_was_active[cls] and not cv_active[cls]:
                    debug_end_episode(cls, debug_eps[cls], t, run_dir)
                cv_was_active[cls] = cv_active[cls]

            # ---------- 5. confirmed events (CV check + ML support) ----------
            row_recent = last_row is not None and t - last_row["t"] <= ROW_MAX_AGE_S
            new_events = []
            for cls in RISK_CLASSES:
                ev = active_events.get(cls)
                if ev is not None:
                    if checks[cls]:
                        ev["last_true"] = t
                        for item in checks[cls]:
                            ev["ids_set"].update(item["ids"])
                    elif t - ev["last_true"] > EVENT_END_AFTER_S:
                        ev["end_s"] = round(ev["last_true"], 2)
                        ev["duration_s"] = round(ev["last_true"] - ev["start_t"], 2)
                        ev["status"] = "closed"
                        del active_events[cls]
                        write_events_csv(run_dir / "events.csv", events)
                    continue

                if cv_active[cls] and row_recent and last_row["probs"][cls] >= event_ml_min(cls):
                    ids = sorted({i for item in checks[cls] for i in item["ids"]})
                    row = last_row["row"]
                    clock = scene["start_dt"] + timedelta(seconds=cv_since[cls])
                    ev = {
                        "event_id": next_event_id,
                        "clip": clip_key,
                        "risk_class": cls,
                        "start_t": cv_since[cls],
                        "start_s": round(cv_since[cls], 2),
                        "end_s": "",
                        "duration_s": "",
                        "start_clock": clock.strftime("%Y-%m-%d %H:%M:%S"),
                        "track_ids": " ".join(str(i) for i in ids),
                        "participants": participants_text(tracks, ids),
                        "ml_probability": round(last_row["probs"][cls], 3),
                        "ml_top_class": max(last_row["probs"], key=last_row["probs"].get),
                        "cv_evidence": checks[cls][0]["text"],
                        "motorcycle_count": row["motorcycle_count"],
                        "total_light_vehicles": row["total_light_vehicles"],
                        "total_heavy_vehicles": row["total_heavy_vehicles"],
                        "has_pedestrian": row["has_pedestrian"],
                        "road_type_group": row["road_type_group"],
                        "snapshot": f"snapshots/event_{next_event_id:03d}.jpg",
                        "ped_ids": {item["ids"][0] for item in checks[cls]} if cls == "Pedestrian" else set(),
                        "registered_t": t,
                        "last_true": t,
                        "ids_set": set(ids),
                        "status": "active",
                    }
                    next_event_id += 1
                    active_events[cls] = ev
                    events.append(ev)
                    if cls == "Pedestrian":
                        warned_pedestrians.update(item["ids"][0] for item in checks[cls])
                    new_events.append(ev)

            # ---------- 5b. withdraw a Pedestrian event if its "pedestrian" was a rider / passenger ----------
            # (e.g. the bike was in the shadow or behind a car and shows up later)
            for ev in [e for e in events if e["risk_class"] == "Pedestrian" and t - e["registered_t"] <= WITHDRAW_PED_EVENT_S]:
                people = [tracks.get(i) for i in ev["ped_ids"]]
                if people and all(p is not None and (p["rider_locked"] or p["passenger_locked"]) for p in people):
                    events.remove(ev)
                    if active_events.get("Pedestrian") is ev:
                        del active_events["Pedestrian"]
                    ev["status"] = "withdrawn"
                    ev["end_s"] = round(t, 2)
                    ev["withdrawn_reason"] = "pedestrian " + " ".join(
                        f"#{p['id']} = {'passenger' if p['passenger_locked'] else 'rider'}" for p in people)
                    withdrawn_events.append(ev)
                    write_events_csv(run_dir / "events.csv", events)
                    write_events_csv(run_dir / "withdrawn_events.csv", withdrawn_events,
                                     EVENT_COLUMNS + ["withdrawn_reason"])

            # ---------- 6. LED decision ----------
            # A registered event is shown for EVENT_LED_HOLD_S seconds (or while it is still active).
            # If another event is registered meanwhile, the NEWEST event takes the board.
            showing_events = [ev for ev in events if event_on_led(ev, tracks, t)]
            if showing_events:
                newest = max(showing_events, key=lambda ev: (ev["registered_t"], -LED_PRIORITY.index(ev["risk_class"])))
                cls = newest["risk_class"]
                new_led = {"message": LED_MESSAGES[cls], "kind": "confirmed", "class": cls}
            elif LED_SHOW_ML_ADVISORY and selector["led_class"]:
                cls = selector["led_class"]
                new_led = {"message": LED_MESSAGES[cls], "kind": "advisory", "class": cls}
            else:
                new_led = {"message": DEFAULT_LED_MESSAGE, "kind": "default", "class": None}
            led_state = new_led
            for ev in new_events:          # the LED message shown when the event was registered
                ev["led_message"] = led_state["message"]
                ev["led_kind"] = led_state["kind"]

            # ---------- 7. draw the stream frame ----------
            show = cv2.resize(frame, (STREAM_WIDTH, int(frame_h * scale)))
            show_zones = live is not None and live.get("show_zones", False)
            if show_zones:
                draw_zones(show, scene, scale)
            draw_tracks(show, tracks, t, scale)
            draw_evidence(show, tracks, checks, active_events, scale)

            for ev in new_events:
                clock_text = (scene["start_dt"] + timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M:%S")
                cv2.imwrite(str(run_dir / ev["snapshot"]), add_led_band(show, led_state, clock_text))
                write_events_csv(run_dir / "events.csv", events)

            # DEBUG: Run-off-road / Head-on episode bookkeeping (ML support, event or not) + snapshot with zones
            for cls in (DEBUG_EPISODE_CLASSES if DEBUG_SAVE_EPISODES else ()):
                eps = debug_eps[cls]
                if not eps or eps[-1]["end_s"] != "":
                    continue
                ep = eps[-1]
                if row_recent:
                    ep["ml_max"] = max(ep["ml_max"] or 0.0, round(last_row["probs"][cls], 3))
                    ep["ml_row"] = (f"moto {last_row['row']['motorcycle_count']} light {last_row['row']['total_light_vehicles']} "
                                    f"heavy {last_row['row']['total_heavy_vehicles']} ped {last_row['row']['has_pedestrian']} "
                                    f"{last_row['row']['road_type_group']}")
                if cls in active_events:
                    ep["became_event"] = 1
                if debug_new[cls] is not None:
                    (run_dir / DEBUG_EPISODE_CLASSES[cls]).mkdir(exist_ok=True)
                    img = show.copy()
                    draw_zones(img, scene, scale)
                    for tid in debug_new[cls]["ids"]:
                        if tid in tracks:
                            fx, fy = tracks[tid]["foot"]
                            cv2.circle(img, (int(fx * scale), int(fy * scale)), 12, (255, 0, 255), 3)
                    cv2.imwrite(str(run_dir / debug_new[cls]["snapshot"]), img)
                    debug_new[cls] = None
                write_debug_episodes(cls, run_dir, eps)

            # ---------- 8. processing speed + realtime pacing ----------
            now = time.time()
            dt = now - fps_timer
            fps_timer = now
            if dt > 0:
                proc_fps = 0.9 * proc_fps + 0.1 * (1.0 / dt) if proc_fps else 1.0 / dt

            if realtime:
                wait = start_wall + (t - start_frame / fps) - time.time()   # time since OUR start, not since 0:00
                if wait > 0:
                    time.sleep(wait)

            # ---------- 9. share with the dashboard ----------
            if live is not None:
                ok_jpg, jpg = cv2.imencode(".jpg", show, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                clock_now = scene["start_dt"] + timedelta(seconds=t)
                live.update({
                    "jpeg": jpg.tobytes() if ok_jpg else live.get("jpeg"),
                    "frame_no": frame_idx,
                    "video_t": round(t, 2),
                    "clock": clock_now.strftime("%Y-%m-%d %H:%M:%S"),
                    "proc_fps": round(proc_fps, 1),
                    "counts": counts,
                    "last_row": None if last_row is None else {
                        "video_s": round(last_row["t"], 1),
                        "row": last_row["row"],
                        "probs": {k: round(v, 3) for k, v in last_row["probs"].items()},
                    },
                    "row_window": dict(window),
                    "road_empty": rows_tail[-1]["sent_to_ml"] == 0 if rows_tail else True,
                    "smoothed": None if selector["smoothed"] is None else
                    {k: round(v, 3) for k, v in selector["smoothed"].items()},
                    "smooth_top": selector["smooth_top"],
                    "stable_class": selector["stable_class"],
                    "led": led_state,
                    "cv_checks": {
                        cls: {
                            "true_now": bool(checks[cls]),
                            "held": cv_active[cls],
                            "ml_support": None if last_row is None else round(last_row["probs"][cls], 3),
                            "evidence": [e["text"] for e in checks[cls][:3]],
                        } for cls in RISK_CLASSES
                    },
                    "events": [public_event(ev) for ev in reversed(events)],
                    "rows_tail": list(rows_tail)[::-1],
                    "totals": {
                        "rows_sent": rows_sent, "rows_empty": rows_empty,
                        "led_changes": led_changes, "baseline_led_changes": baseline_changes,
                        "raw_changes": raw_changes,
                        "cv_episodes": dict(cv_episodes),
                        "unique_counted": {k: len(v) for k, v in unique_ids.items()},
                    },
                })
                live["frame_counter"] = live.get("frame_counter", 0) + 1

    except Exception as exc:
        status = "error"
        if live is not None:
            live["error"] = repr(exc)
        raise
    finally:
        cap.release()
        rows_file.close()
        for cls, eps in debug_eps.items():
            if DEBUG_SAVE_EPISODES and eps:
                debug_end_episode(cls, eps, frame_idx / fps if frame_idx >= 0 else 0.0, run_dir)

        last_t = frame_idx / fps if frame_idx >= 0 else 0.0
        for ev in events:
            if ev["status"] == "active":
                ev["end_s"] = round(ev["last_true"], 2)
                ev["duration_s"] = round(ev["last_true"] - ev["start_t"], 2)
                ev["status"] = "closed"
        write_events_csv(run_dir / "events.csv", events)

        if start_frame > 0 and status == "running":
            status = "partial"              # started in the middle (debug run) -> not a whole clip
        processed_s = max(0.0, last_t - start_frame / fps)
        minutes = max(processed_s, 1e-6) / 60.0
        summary = {
            "run_id": run_id,
            "clip_key": clip_key,
            "clip_name": scene["clip_name"],
            "ml_model": ml_model,
            "ml_model_name": ML_MODELS[ml_model]["name"],
            "video": scene["video"],
            "finished": status == "running",
            "status": "finished" if status == "running" else status,
            "processed_seconds": round(processed_s, 1),
            "start_seconds": round(start_frame / fps, 1),
            "video_seconds": round(total_frames / fps, 1),
            "frames_processed": processed,
            "avg_processing_fps": round(processed / max(1e-6, time.time() - start_wall), 1),
            "device": device_name(),
            "imgsz": imgsz,
            "rows_total": rows_sent + rows_empty,
            "rows_sent": rows_sent,
            "rows_empty_road": rows_empty,
            "raw_ml_changes": raw_changes,
            "baseline_led_changes": baseline_changes,
            "led_changes": led_changes,
            "raw_ml_changes_per_min": round(raw_changes / minutes, 2),
            "baseline_led_changes_per_min": round(baseline_changes / minutes, 2),
            "led_changes_per_min": round(led_changes / minutes, 2),
            "cv_episodes_by_class": cv_episodes,
            "events_total": len(events),
            "events_withdrawn": len(withdrawn_events),   # Pedestrian events withdrawn (pedestrian was a rider / passenger)
            "events_by_class": {c: sum(1 for e in events if e["risk_class"] == c) for c in RISK_CLASSES},
            "unique_road_users_counted": {k: len(v) for k, v in unique_ids.items()},
            "settings": {
                "LED_MIN_PROB": LED_MIN_PROB, "SMOOTH_ROWS": SMOOTH_ROWS, "STABLE_ROWS": STABLE_ROWS,
                "LED_KEEP_PROB": LED_KEEP_PROB, "LED_MIN_HOLD_S": LED_MIN_HOLD_S, "CV_HOLD_S": CV_HOLD_S,
                "LED_SHOW_ML_ADVISORY": LED_SHOW_ML_ADVISORY, "EVENT_LED_HOLD_S": EVENT_LED_HOLD_S,
                "EVENT_ML_MIN_PROB": EVENT_ML_MIN_PROB,
                "EVENT_ML_MIN_PROB_BY_CLASS": EVENT_ML_MIN_PROB_BY_CLASS,
                "PED_ONE_EVENT_PER_PERSON": PED_ONE_EVENT_PER_PERSON, "PED_LED_KEEP_MAX_S": PED_LED_KEEP_MAX_S,
                "PERSON_MAX_WALK_SPEED": PERSON_MAX_WALK_SPEED, "PERSON_FAST_FOR_S": PERSON_FAST_FOR_S,
                "FEET_HIDDEN_MARGIN": FEET_HIDDEN_MARGIN, "PARKED_ON_ROAD_AFTER_S": PARKED_ON_ROAD_AFTER_S,
                "PASSENGER_INSIDE_RATIO": PASSENGER_INSIDE_RATIO, "WITHDRAW_PED_EVENT_S": WITHDRAW_PED_EVENT_S,
            },
            "context": {k: scene[k] for k in ("start_time", "time_source", "province", "weather", "road_type")},
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Run saved: {run_dir}")

        if live is not None:
            live["status"] = summary["status"]
            live["events"] = [public_event(ev) for ev in reversed(events)]
            live["summary"] = summary

    if MAKE_REVIEW_CLIPS:
        try:
            import review_clips
            n = review_clips.make_clips_for_run(run_dir)
            if n:
                print(f"Review clips saved: {n}")
        except Exception as exc:          # clips are only for reviewing; never stop the system for them
            print(f"[review clips] skipped: {exc!r}")

    return run_dir


# =========================================================
# DEBUG: Run-off-road + Head-on CV episodes (temporary, switch off with DEBUG_SAVE_EPISODES = False)
# =========================================================
DEBUG_EPISODE_COLUMNS = ["episode", "risk_class", "start_s", "end_s", "start_clock", "track_ids", "vehicle",
                         "cv_evidence", "ml_max", "ml_row", "became_event", "result", "snapshot"]


def debug_start_episode(cls, episodes, evidence, tracks, start_t, scene):
    tid = evidence[0]["ids"][0]          # Run-off-road: the vehicle; Head-on: the one against the lane arrow
    n = len(episodes) + 1
    ep = {
        "episode": n, "risk_class": cls, "start_s": round(start_t, 2), "end_s": "",
        "start_clock": (scene["start_dt"] + timedelta(seconds=start_t)).strftime("%Y-%m-%d %H:%M:%S"),
        "track_ids": " ".join(str(i) for e in evidence for i in e["ids"]),
        "vehicle": tracks[tid]["coco_name"] if tid in tracks else "",
        "cv_evidence": evidence[0]["text"], "ml_max": None, "ml_row": "", "became_event": 0, "result": "",
        "snapshot": f"{DEBUG_EPISODE_CLASSES[cls]}/episode_{n:03d}.jpg",
    }
    episodes.append(ep)
    return {"ids": evidence[0]["ids"], "snapshot": ep["snapshot"]}


def debug_end_episode(cls, episodes, t, run_dir):
    ep = episodes[-1]
    if ep["end_s"] == "":
        ep["end_s"] = round(t, 2)
    write_debug_episodes(cls, run_dir, episodes)


def write_debug_episodes(cls, run_dir, episodes):
    name = DEBUG_EPISODE_CLASSES[cls]
    (run_dir / name).mkdir(exist_ok=True)
    for ep in episodes:
        if ep["became_event"]:
            ep["result"] = "registered event"
        elif ep["ml_max"] is None:
            ep["result"] = "no recent ML row"
        else:
            ep["result"] = f"ML too low (max {ep['ml_max'] * 100:.0f}% < {event_ml_min(cls) * 100:.0f}%)"
    with open(run_dir / f"{name}_episodes.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=DEBUG_EPISODE_COLUMNS)
        writer.writeheader()
        for ep in episodes:
            writer.writerow({k: ep.get(k, "") for k in DEBUG_EPISODE_COLUMNS})


def event_on_led(ev, tracks, t):
    """
    Is this registered event still shown on the virtual LED?
      - while it is active (CV check still true) or for EVENT_LED_HOLD_S after it was registered
      - Pedestrian: also while one of its pedestrians is still on the road (PED ON ROAD),
        at most PED_LED_KEEP_MAX_S after the event. (A newer event still takes the board.)
    """
    if ev["status"] == "active" or t - ev["registered_t"] <= EVENT_LED_HOLD_S:
        return True
    if ev["risk_class"] == "Pedestrian" and t - ev["registered_t"] <= PED_LED_KEEP_MAX_S:
        for pid in ev.get("ped_ids", ()):
            tr = tracks.get(pid)
            if tr is not None and tr["status"] == "PED ON ROAD" and t - tr["last_t"] <= 1.0:
                return True
    return False


def public_event(ev):
    """Event fields for the dashboard (no python sets)."""
    return {k: ev.get(k, "") for k in EVENT_COLUMNS + ["status"]}


# =========================================================
# COMMAND LINE (no dashboard)
# =========================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the risk system on a clip and save logs (no dashboard).")
    parser.add_argument("--clip", help="zone file name, e.g. guardhouse, uturn, landao, bridge")
    parser.add_argument("--all", action="store_true", help="run every clip in zones/")
    parser.add_argument("--max-seconds", type=float, default=None, help="only process the first N seconds")
    parser.add_argument("--from", dest="time_from", default=None,
                        help="DEBUG: start here. Camera clock HH:MM:SS (e.g. 07:41:30), video MM:SS or seconds")
    parser.add_argument("--to", dest="time_to", default=None,
                        help="DEBUG: stop here (same formats as --from)")
    parser.add_argument("--imgsz", type=int, default=YOLO_IMGSZ)
    parser.add_argument("--frame-step", type=int, default=1, help="process every Nth frame (testing only)")
    parser.add_argument("--model", default=ML_MODEL, choices=list(ML_MODELS),
                        help="ML model: smote (default) or random_over")
    args = parser.parse_args()
    print("ML model:", ML_MODELS[args.model]["name"])

    keys = [c["key"] for c in list_clips()] if args.all else [args.clip]
    if keys == [None]:
        parser.error("use --clip <name> or --all")
    for key in keys:
        print("=" * 60)
        print("Clip:", key, datetime.now().strftime("(started %H:%M:%S)"))
        try:
            scene_for_times = load_scene(key)
            start_s = parse_time_arg(args.time_from, scene_for_times)
            end_s = parse_time_arg(args.time_to, scene_for_times) or args.max_seconds
            if start_s is not None:
                print(f"DEBUG run: video {start_s:.0f} s" + (f" -> {end_s:.0f} s" if end_s else " -> end"))
            run_clip(key, max_seconds=end_s, imgsz=args.imgsz, frame_step=args.frame_step, start_s=start_s,
                     ml_model=args.model)
        except Exception as exc:          # one broken video must not stop the whole overnight run
            print(f"[ERROR] {key}: {exc!r} -> skipped, continuing with the next clip")
