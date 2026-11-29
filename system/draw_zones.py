"""
=========================================================
ZONE DRAWING TOOL  (adjust, fix or redraw the zones of a clip)
=========================================================
Run:  python draw_zones.py --clip guardhouse                  (frame at 0 s)
      python draw_zones.py --clip guardhouse --time 40        (frame at 40 s)
      python draw_zones.py --clip guardhouse2_0730_1h --time 600
           -> a long video: shows ITS frame, edits the zones of the clip it uses (zones_from)
      --width 1600   bigger window = more precise clicks

ADJUST existing zones (mouse):
  drag a corner point      = move it
  i                        = insert a new corner on the nearest edge (at the mouse)
  Del / BackSpace          = delete the corner under the mouse
  d                        = delete the WHOLE zone under the mouse
  a                        = set the traffic direction of the road zone under the mouse
                             (click FROM, then TO; n = no direction)
DRAW a new zone:
  left click (not on a corner) = add a point; then
  r = ROAD zone (red, then 2 clicks for the direction or n)
  t = TURNING AREA (orange)      s = SAFE zone (green: median, grass, kerb, shoulder)
  u = undo last point
OTHER:
  [ / ]  = frame 5 s earlier / later (see where traffic really drives)
  h      = hide / show the zone fill
  w      = write (save) zones/<clip>.json        q = quit (press twice if not saved)

Coordinates are saved as ratios (0-1), so they work at any video size.
=========================================================
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PICK_RADIUS = 9          # pixels: how close the mouse must be to a corner to grab it

parser = argparse.ArgumentParser()
parser.add_argument("--clip", required=True)
parser.add_argument("--time", type=float, default=0.0, help="video time (s) of the frame to draw on")
parser.add_argument("--width", type=int, default=1280, help="window width in pixels")
args = parser.parse_args()
DISPLAY_WIDTH = args.width

# a long video reuses the zones of another clip ("zones_from"): show its frame, edit that clip's zones
clip_file = BASE_DIR / "zones" / f"{args.clip}.json"
clip_scene = json.loads(clip_file.read_text(encoding="utf-8"))
zone_path = BASE_DIR / "zones" / f"{clip_scene['zones_from']}.json" if clip_scene.get("zones_from") else clip_file
scene = json.loads(zone_path.read_text(encoding="utf-8"))
scene.setdefault("road_zones", [])
scene.setdefault("safe_zones", [])
video_path = BASE_DIR / clip_scene["video"]
if zone_path != clip_file:
    print(f"{args.clip} uses the zones of '{zone_path.stem}' -> editing zones/{zone_path.name} "
          f"(also used by every clip with zones_from = {zone_path.stem})")

state = {"time": args.time, "points": [], "direction": [], "pending": None, "mode": "polygon",
         "drag": None, "mouse": (0, 0), "fill": True, "dirty": False, "quit_warned": False, "dir_zone": None}


def load_frame(t):
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    h, w = frame.shape[:2]
    return cv2.resize(frame, (DISPLAY_WIDTH, int(h * DISPLAY_WIDTH / w)))


base = load_frame(state["time"])
if base is None:
    raise SystemExit("Cannot read the video frame")
disp_h = base.shape[0]


def to_ratio(p):
    return [round(min(max(p[0] / DISPLAY_WIDTH, 0.0), 1.0), 4), round(min(max(p[1] / disp_h, 0.0), 1.0), 4)]


def to_px(r):
    return int(round(r[0] * DISPLAY_WIDTH)), int(round(r[1] * disp_h))


def all_zones():
    """(zone dict, kind) for every zone; kind = road / turning / safe."""
    out = [(z, "turning" if z.get("turning_area") else "road") for z in scene["road_zones"]]
    return out + [(z, "safe") for z in scene["safe_zones"]]


COLORS = {"road": (60, 60, 255), "turning": (0, 170, 255), "safe": (0, 200, 0)}


def zone_under(p):
    """The smallest zone containing point p (display px)."""
    best = None
    for z, kind in all_zones():
        poly = np.array([to_px(q) for q in z["polygon"]], dtype=np.int32)
        if cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), False) >= 0:
            area = cv2.contourArea(poly)
            if best is None or area < best[2]:
                best = (z, kind, area)
    return (best[0], best[1]) if best else (None, None)


def corner_under(p):
    """(zone, index) of the corner within PICK_RADIUS of p, or None."""
    best = None
    for z, _ in all_zones():
        for i, q in enumerate(z["polygon"]):
            d = np.hypot(to_px(q)[0] - p[0], to_px(q)[1] - p[1])
            if d <= PICK_RADIUS and (best is None or d < best[2]):
                best = (z, i, d)
    return (best[0], best[1]) if best else None


def nearest_edge(z, p):
    """Index after which a new corner at p should be inserted (closest edge of polygon z)."""
    pts = [np.array(to_px(q), dtype=float) for q in z["polygon"]]
    best_i, best_d = 0, None
    for i in range(len(pts)):
        a, b = pts[i], pts[(i + 1) % len(pts)]
        ab = b - a
        s = 0.0 if not ab.any() else float(np.clip(np.dot(np.array(p) - a, ab) / np.dot(ab, ab), 0, 1))
        d = np.linalg.norm(np.array(p) - (a + s * ab))
        if best_d is None or d < best_d:
            best_i, best_d = i, d
    return best_i


def redraw():
    img = base.copy()
    hover_zone, _ = zone_under(state["mouse"])
    if state["fill"]:
        overlay = img.copy()
        for z, kind in all_zones():
            cv2.fillPoly(overlay, [np.array([to_px(p) for p in z["polygon"]], dtype=np.int32)], COLORS[kind])
        cv2.addWeighted(overlay, 0.18, img, 0.82, 0, img)
    for z, kind in all_zones():
        pts = np.array([to_px(p) for p in z["polygon"]], dtype=np.int32)
        thick = 3 if z is hover_zone else 2
        cv2.polylines(img, [pts], True, COLORS[kind], thick)
        for q in pts:
            cv2.circle(img, tuple(int(v) for v in q), 4, COLORS[kind], -1)
            cv2.circle(img, tuple(int(v) for v in q), 4, (255, 255, 255), 1)
        if z.get("direction"):
            cv2.arrowedLine(img, to_px(z["direction"][0]), to_px(z["direction"][1]), COLORS[kind], 2, tipLength=0.08)
        cv2.putText(img, z["name"], to_px(z["polygon"][0]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[kind], 1)
    for p in state["points"]:
        cv2.circle(img, p, 4, (255, 255, 0), -1)
    if len(state["points"]) > 1:
        cv2.polylines(img, [np.array(state["points"])], False, (255, 255, 0), 1)
    for p in state["direction"]:
        cv2.circle(img, p, 5, (255, 0, 255), -1)
    if state["mode"] == "direction":
        text = "click 2 points: traffic direction FROM -> TO   (n = no direction)"
    else:
        text = ("drag corners | i insert  Del corner  d zone  a direction | click+r/t/s new zone | "
                "[ ] frame  h fill  w save  q quit")
    status = f"video {state['time']:.0f}s{'  *unsaved*' if state['dirty'] else ''}"
    if hover_zone is not None:
        status += f"  | under mouse: {hover_zone['name']}"
    cv2.rectangle(img, (0, disp_h - 46), (DISPLAY_WIDTH, disp_h), (0, 0, 0), -1)
    cv2.putText(img, text, (8, disp_h - 27), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(img, status, (8, disp_h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1)
    cv2.imshow("Draw zones", img)


def changed():
    state["dirty"] = True
    state["quit_warned"] = False


def on_mouse(event, x, y, flags, param):
    state["mouse"] = (x, y)
    if event == cv2.EVENT_LBUTTONDOWN:
        if state["mode"] == "direction":
            state["direction"].append((x, y))
            if len(state["direction"]) == 2:
                d = [to_ratio(state["direction"][0]), to_ratio(state["direction"][1])]
                if state["dir_zone"] is not None:            # new direction for an existing zone
                    state["dir_zone"]["direction"] = d
                else:                                        # direction of a just-drawn road zone
                    state["pending"]["direction"] = d
                    scene["road_zones"].append(state["pending"])
                state["direction"].clear()
                state["pending"], state["dir_zone"], state["mode"] = None, None, "polygon"
                changed()
        elif not state["points"] and corner_under((x, y)):
            state["drag"] = corner_under((x, y))            # grab an existing corner
        else:
            state["points"].append((x, y))                  # new zone point
    elif event == cv2.EVENT_MOUSEMOVE and state["drag"] is not None:
        z, i = state["drag"]
        z["polygon"][i] = to_ratio((x, y))
        changed()
    elif event == cv2.EVENT_LBUTTONUP:
        state["drag"] = None
    redraw()


cv2.namedWindow("Draw zones")
cv2.setMouseCallback("Draw zones", on_mouse)
redraw()

while True:
    key = cv2.waitKeyEx(50)
    if key == -1:
        continue
    k = chr(key & 0xFF) if (key & 0xFF) < 128 else ""
    mouse = state["mouse"]
    delete_key = key in (8, 127, 3014656, 0x2E0000, 65535, 65288)   # BackSpace / Delete on Windows & Linux

    if state["mode"] == "direction":
        if k == "n":
            if state["dir_zone"] is not None:
                state["dir_zone"]["direction"] = None
            else:
                state["pending"]["direction"] = None
                scene["road_zones"].append(state["pending"])
            state["pending"], state["dir_zone"], state["mode"] = None, None, "polygon"
            state["direction"].clear()
            changed()
    elif k in ("r", "t", "s") and len(state["points"]) >= 3:
        poly = [to_ratio(p) for p in state["points"]]
        state["points"].clear()
        if k == "s":
            scene["safe_zones"].append({"name": f"Safe {len(scene['safe_zones']) + 1}", "polygon": poly})
        elif k == "t":
            scene["road_zones"].insert(0, {"name": f"Turning area {len(scene['road_zones']) + 1}",
                                           "turning_area": True, "direction": None, "polygon": poly})
        else:
            state["pending"] = {"name": f"Road {len(scene['road_zones']) + 1}", "turning_area": False,
                                "polygon": poly}
            state["mode"] = "direction"
        changed()
    elif k == "u" and state["points"]:
        state["points"].pop()
    elif k == "i":
        z, _ = zone_under(mouse)
        if z is None:                       # mouse just outside: use the zone with the nearest corner
            near = min(((zz, min(np.hypot(to_px(q)[0] - mouse[0], to_px(q)[1] - mouse[1]) for q in zz["polygon"]))
                        for zz, _ in all_zones()), key=lambda a: a[1], default=(None, 0))
            z = near[0]
        if z is not None:
            z["polygon"].insert(nearest_edge(z, mouse) + 1, to_ratio(mouse))
            changed()
    elif delete_key:
        hit = corner_under(mouse)
        if hit and len(hit[0]["polygon"]) > 3:
            hit[0]["polygon"].pop(hit[1])
            changed()
    elif k == "d":
        z, kind = zone_under(mouse)
        if z is not None:
            (scene["safe_zones"] if kind == "safe" else scene["road_zones"]).remove(z)
            print("Deleted zone:", z["name"])
            changed()
    elif k == "a":
        z, kind = zone_under(mouse)
        if z is not None and kind == "road":     # lanes only (turning areas and safe zones have no direction)
            state["dir_zone"], state["mode"] = z, "direction"
            state["direction"].clear()
    elif k in ("[", "]"):
        new_t = max(0.0, state["time"] + (5 if k == "]" else -5))
        frame = load_frame(new_t)
        if frame is not None:
            base, state["time"] = frame, new_t
    elif k == "h":
        state["fill"] = not state["fill"]
    elif k == "w":
        zone_path.write_text(json.dumps(scene, indent=2), encoding="utf-8")
        state["dirty"] = False
        print("Saved", zone_path)
    elif k == "q":
        if state["dirty"] and not state["quit_warned"]:
            print("Unsaved changes! Press w to save, or q again to quit without saving.")
            state["quit_warned"] = True
        else:
            break
    redraw()

cv2.destroyAllWindows()
