"""
Unit tests for the simple logic (no video, no YOLO needed).
Each CV check has one case that SHOULD trigger and one that should NOT.

Run:  python test_logic.py
"""
import unittest

import numpy as np

import risk_system as rs


def make_scene():
    """Fake 1000x1000 frame: top half = road (traffic goes DOWN), left strip = turning area,
    bottom-right square = safe area (median). Everything else = outside."""
    scene = {
        "road_zones": [
            {"name": "turning", "turning_area": True, "direction": None,
             "polygon": [[0.0, 0.0], [0.2, 0.0], [0.2, 0.5], [0.0, 0.5]]},
            {"name": "lane down", "turning_area": False, "direction": [[0.5, 0.1], [0.5, 0.4]],
             "polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [0.0, 0.5]]},
            {"name": "lane up", "turning_area": False, "direction": [[0.5, 0.9], [0.5, 0.6]],
             "polygon": [[0.0, 0.5], [0.5, 0.5], [0.5, 1.0], [0.0, 1.0]]},
        ],
        "safe_zones": [{"name": "median", "polygon": [[0.6, 0.6], [0.9, 0.6], [0.9, 0.9], [0.6, 0.9]]}],
    }
    return rs.scene_to_pixels(scene, 1000, 1000)


def make_track(track_id, foot, direction=(0.0, 1.0), zone_idx=1, group="light",
               turning=False, moving=True, box_h=100.0, box_w=80.0, speed=1.0, zone_type="road"):
    x, y = foot
    return {
        "id": track_id, "group": group, "coco_name": "car", "foot": foot,
        "box": (x - box_w / 2, y - box_h, x + box_w / 2, y),
        "box_h": box_h, "box_w": box_w, "direction": direction, "moving": moving,
        "speed": speed, "zone_idx": zone_idx, "zone_type": zone_type, "turning": turning,
        "counted": zone_type == "road", "last_road_t": None,
        "vel": (direction[0] * speed * box_h, direction[1] * speed * box_h) if moving else None,
    }


class TestCvChecks(unittest.TestCase):
    def setUp(self):
        self.scene = make_scene()

    def test_rear_end_close_following(self):
        a = make_track(1, (500, 300), speed=1.0)   # follower, faster
        b = make_track(2, (500, 440), speed=0.5)   # leader 1.4 box heights ahead (traffic goes down)
        self.assertEqual(len(rs.check_rear_end([a, b])), 1)

    def test_rear_end_not_slow_queue_same_speed(self):
        a = make_track(1, (500, 300), speed=0.5)
        b = make_track(2, (500, 440), speed=0.5)   # close, but nobody is catching up
        self.assertEqual(rs.check_rear_end([a, b]), [])

    def test_rear_end_not_side_by_side(self):
        a = make_track(1, (300, 300))
        b = make_track(2, (500, 300))          # next to each other, different lanes
        self.assertEqual(rs.check_rear_end([a, b]), [])

    def test_rear_end_not_far_apart(self):
        a = make_track(1, (500, 100))
        b = make_track(2, (500, 450))          # 3.5 box heights
        self.assertEqual(rs.check_rear_end([a, b]), [])

    def test_head_on_wrong_way_in_one_lane(self):
        wrong = make_track(1, (500, 450), direction=(0.0, -1.0))   # going UP in a DOWN lane
        normal = make_track(2, (500, 150), direction=(0.0, 1.0))
        self.assertEqual(len(rs.check_head_on([wrong, normal], self.scene)), 1)

    def test_head_on_not_normal_two_way_traffic(self):
        down = make_track(1, (500, 300), direction=(0.0, 1.0), zone_idx=1)
        up = make_track(2, (300, 800), direction=(0.0, -1.0), zone_idx=2)   # its own lane goes up
        self.assertEqual(rs.check_head_on([down, up], self.scene), [])

    def test_side_impact_crossing_in_turning_area(self):
        a = make_track(1, (100, 300), direction=(1.0, 0.0), zone_idx=0, turning=True)
        b = make_track(2, (250, 200), direction=(0.0, 1.0))
        self.assertEqual(len(rs.check_side_impact([a, b])), 1)

    def test_side_impact_not_when_moving_apart(self):
        a = make_track(1, (100, 300), direction=(-1.0, 0.0), zone_idx=0, turning=True)   # going away left
        b = make_track(2, (250, 200), direction=(0.0, -1.0))                             # going away up
        self.assertEqual(rs.check_side_impact([a, b]), [])

    def test_side_impact_not_outside_turning_area(self):
        a = make_track(1, (400, 300), direction=(1.0, 0.0))
        b = make_track(2, (500, 200), direction=(0.0, 1.0))
        self.assertEqual(rs.check_side_impact([a, b]), [])

    def test_pedestrian_vehicle_approaching(self):
        ped = make_track(10, (500, 400), group="person", box_h=120)
        car = make_track(1, (500, 200), direction=(0.0, 1.0))      # moving toward the person
        self.assertEqual(len(rs.check_pedestrian([car], [ped])), 1)

    def test_pedestrian_vehicle_moving_away(self):
        ped = make_track(10, (500, 400), group="person", box_h=120)
        car = make_track(1, (500, 200), direction=(0.0, -1.0))     # moving away
        self.assertEqual(rs.check_pedestrian([car], [ped]), [])

    def test_run_off_road_into_median(self):
        car = make_track(1, (750, 750), zone_idx=0, zone_type="safe", speed=1.5)
        car["last_road_t"] = 9.5
        self.assertEqual(len(rs.check_run_off_road([car], 10.0, 1000, 1000)), 1)

    def test_run_off_road_not_when_leaving_counting_area(self):
        car = make_track(1, (750, 980), zone_idx=-1, zone_type="outside", speed=1.5)
        car["last_road_t"] = 9.5          # left the road into an area that is not green (exit, side road)
        self.assertEqual(rs.check_run_off_road([car], 10.0, 1000, 1000), [])

    def test_run_off_road_not_slow_parking(self):
        car = make_track(1, (750, 750), zone_idx=0, zone_type="safe", speed=0.4)
        car["last_road_t"] = 9.5
        self.assertEqual(rs.check_run_off_road([car], 10.0, 1000, 1000), [])


class TestParkedAndRider(unittest.TestCase):
    """Uses update_tracks() with fake ByteTrack detections over 5 seconds (10 fps)."""

    def run_frames(self, detections_per_frame, seconds=5.0, fps=10):
        scene = make_scene()
        tracks = {}
        for i in range(int(seconds * fps)):
            t = i / fps
            dets, bikes = detections_per_frame(t)
            rs.update_tracks(tracks, dets, bikes, t, scene)
        return tracks

    def test_stopped_outside_road_is_parked_not_counted(self):
        def frames(t):   # car standing still at (700, 980) -> outside all zones
            return [{"id": 1, "cls": 2, "conf": 0.9, "box": (660, 900, 740, 980)}], []
        tr = self.run_frames(frames)[1]
        self.assertEqual(tr["status"], "PARKED")
        self.assertFalse(tr["counted"])

    def test_stopped_inside_road_is_still_counted(self):
        def frames(t):   # car standing still on the road (traffic jam / illegal stop)
            return [{"id": 1, "cls": 2, "conf": 0.9, "box": (460, 200, 540, 300)}], []
        tr = self.run_frames(frames)[1]
        self.assertEqual(tr["status"], "STOPPED ON ROAD")
        self.assertTrue(tr["counted"])

    def test_car_parked_on_the_road_for_a_minute_is_not_counted(self):
        def frames(t):   # car standing in a lane for 65 s
            return [{"id": 1, "cls": 2, "conf": 0.9, "box": (460, 200, 540, 300)}], []
        tr = self.run_frames(frames, seconds=65.0)[1]
        self.assertEqual(tr["status"], "PARKED ON ROAD")
        self.assertFalse(tr["counted"])

    def test_passing_traffic_does_not_restart_the_parked_timer(self):
        def frames(t):   # parked car; every 5 s a passing truck makes its box jump up for 0.4 s
            jitter = 60 if (t % 5.0) < 0.4 else 0
            return [{"id": 1, "cls": 2, "conf": 0.9, "box": (460, 200, 540, 300 - jitter)}], []
        tr = self.run_frames(frames, seconds=65.0)[1]
        self.assertEqual(tr["status"], "PARKED ON ROAD")

    def test_parked_car_that_drives_off_is_counted_again(self):
        def frames(t):   # parked 62 s, then drives down the lane
            y = 300 if t < 62 else 300 + 150 * (t - 62)
            return [{"id": 1, "cls": 2, "conf": 0.9, "box": (460, y - 100, 540, y)}], []
        tr = self.run_frames(frames, seconds=64.5)[1]
        self.assertTrue(tr["counted"])
        self.assertEqual(tr["status"], "ON ROAD")

    def test_queue_creeping_forward_is_still_counted(self):
        def frames(t):   # traffic jam: moves 60 px (0.6 box heights) every 10 s, stands still in between, 70 s
            y = 120 + 60 * int(t // 10)
            return [{"id": 1, "cls": 2, "conf": 0.9, "box": (460, y - 100, 540, y)}], []
        tr = self.run_frames(frames, seconds=70.0)[1]
        self.assertTrue(tr["counted"])

    def test_slow_moving_traffic_is_counted_and_moving(self):
        def frames(t):   # car creeping forward 50 px/s (0.5 box heights per second)
            y = 150 + 50 * t
            return [{"id": 1, "cls": 2, "conf": 0.9, "box": (460, y - 100, 540, y)}], []
        tr = self.run_frames(frames)[1]
        self.assertTrue(tr["moving"])
        self.assertTrue(tr["counted"])
        self.assertEqual(tr["status"], "ON ROAD")

    def test_person_on_motorcycle_is_rider(self):
        def frames(t):
            person = {"id": 5, "cls": 0, "conf": 0.9, "box": (480, 180, 520, 290)}
            bike = (470, 230, 530, 300)
            return [person], [bike]
        tr = self.run_frames(frames)[5]
        self.assertEqual(tr["status"], "RIDER")
        self.assertFalse(tr["counted"])

    def test_fast_person_without_bike_box_is_rider(self):
        def frames(t):   # far rider: bike not detected, but moving 3 box heights per second
            y = 100 + 300 * t
            return [{"id": 6, "cls": 0, "conf": 0.9, "box": (480, y - 100, 520, y)}], []
        tr = self.run_frames(frames, seconds=2.5)[6]
        self.assertEqual(tr["status"], "RIDER")
        self.assertFalse(tr["counted"])

    def test_pedestrian_walking_past_a_bike_is_not_rider_forever(self):
        def frames(t):   # 0-1 s next to a parked bike, then walks away on the road
            x = 480 - 60 * t
            person = {"id": 5, "cls": 0, "conf": 0.9, "box": (x, 180, x + 40, 290)}
            bike = (470, 230, 530, 300) if t < 1.0 else (900, 900, 950, 950)
            return [person], [bike]
        tr = self.run_frames(frames, seconds=4.0)[5]
        self.assertEqual(tr["status"], "PED ON ROAD")
        self.assertTrue(tr["counted"])

    def test_bike_passing_a_walking_pedestrian_does_not_make_her_rider(self):
        def frames(t):
            # woman walks slowly to the left on the road; from 2.0 to 3.0 s a scooter drives
            # past right in front of her (boxes overlap, but the scooter is much faster)
            x = 600 - 40 * t
            person = {"id": 5, "cls": 0, "conf": 0.9, "box": (x, 200, x + 40, 300)}
            dets = [person]
            bikes = []
            if 2.0 <= t <= 3.0:
                bx = 300 + 500 * (t - 2.0)
                bike = {"id": 7, "cls": 3, "conf": 0.9, "box": (bx, 230, bx + 70, 310)}
                dets.append(bike)
                bikes.append(bike["box"])
            return dets, bikes
        tr = self.run_frames(frames, seconds=4.0)[5]
        self.assertEqual(tr["status"], "PED ON ROAD")

    def test_rider_moving_with_bike_is_rider(self):
        def frames(t):
            x = 300 + 300 * t * 0.5          # both move together at 150 px/s
            person = {"id": 5, "cls": 0, "conf": 0.9, "box": (x + 15, 180, x + 55, 290)}
            bike = {"id": 7, "cls": 3, "conf": 0.9, "box": (x, 230, x + 70, 300)}
            return [person, bike], [bike["box"]]
        tr = self.run_frames(frames, seconds=3.0)[5]
        self.assertEqual(tr["status"], "RIDER")

    def test_waiting_rider_stays_rider_when_bike_box_is_lost(self):
        def frames(t):
            # 0-2 s: rides a bike at 200 px/s; 2-6 s: waits in a queue, bike hidden by other bikes
            x = 300 + 200 * min(t, 2.0)
            person = {"id": 5, "cls": 0, "conf": 0.9, "box": (x + 15, 180, x + 55, 290)}
            dets, bikes = [person], []
            if t < 2.0:
                bike = {"id": 7, "cls": 3, "conf": 0.9, "box": (x, 230, x + 70, 300)}
                dets.append(bike)
                bikes.append(bike["box"])
            return dets, bikes
        tr = self.run_frames(frames, seconds=6.0)[5]
        self.assertTrue(tr["rider_locked"])
        self.assertEqual(tr["status"], "RIDER")
        self.assertFalse(tr["counted"])

    def test_standing_person_on_a_standing_bike_is_rider(self):
        def frames(t):
            person = {"id": 5, "cls": 0, "conf": 0.9, "box": (500, 180, 540, 290)}
            bike = {"id": 7, "cls": 3, "conf": 0.9, "box": (485, 230, 555, 300)}
            return [person, bike], [bike["box"]]
        tr = self.run_frames(frames, seconds=4.0)[5]
        self.assertEqual(tr["status"], "RIDER")

    def test_rider_with_half_hidden_bike_not_counted(self):
        def frames(t):   # moves at walking speed, a bike box appears under the feet now and then
            y = 150 + 60 * t
            person = {"id": 5, "cls": 0, "conf": 0.9, "box": (480, y - 100, 520, y)}
            bikes = [(470, y - 50, 530, y + 5)] if int(t * 10) % 10 in (0, 5) else []
            return [person], bikes
        tr = self.run_frames(frames, seconds=4.0)[5]
        self.assertFalse(tr["counted"])

    def test_person_crossing_the_lane_is_counted(self):
        def frames(t):   # walks ACROSS the "lane down" zone (sideways)
            x = 700 - 60 * t
            return [{"id": 5, "cls": 0, "conf": 0.9, "box": (x, 200, x + 40, 300)}], []
        tr = self.run_frames(frames, seconds=4.0)[5]
        self.assertTrue(tr["counted"])

    def test_tiny_far_person_not_counted(self):
        def frames(t):   # 30 px tall in a 1000 px frame (< 4 %)
            return [{"id": 5, "cls": 0, "conf": 0.9, "box": (480, 260, 490, 290)}], []
        tr = self.run_frames(frames, seconds=4.0)[5]
        self.assertEqual(tr["status"], "PERSON TOO FAR")
        self.assertFalse(tr["counted"])

    def test_person_that_never_moves_is_static_object(self):
        def frames(t):   # a post detected as "person" on the road, never moves
            return [{"id": 8, "cls": 0, "conf": 0.6, "box": (480, 180, 500, 290)}], []
        tr = self.run_frames(frames, seconds=12.0)[8]
        self.assertEqual(tr["status"], "STATIC OBJECT")
        self.assertFalse(tr["counted"])

    def test_static_spot_remembered_when_post_gets_new_id(self):
        scene = make_scene()
        tracks, spots = {}, []
        post = (480, 180, 500, 290)
        for i in range(120):                      # 12 s as ID 8 -> becomes static, spot remembered
            rs.update_tracks(tracks, [{"id": 8, "cls": 0, "conf": 0.6, "box": post}], [], i / 10, scene, spots)
        for i in range(120, 150):                 # YOLO lost it; now it is ID 9 at the same place
            rs.update_tracks(tracks, [{"id": 9, "cls": 0, "conf": 0.6, "box": post}], [], i / 10, scene, spots)
        self.assertEqual(len(spots), 1)
        self.assertEqual(tracks[9]["status"], "STATIC OBJECT")
        self.assertFalse(tracks[9]["counted"])

    def test_person_on_road_less_than_2s_not_counted(self):
        def frames(t):
            return [{"id": 5, "cls": 0, "conf": 0.9, "box": (480, 180, 520, 290)}], []
        tr = self.run_frames(frames, seconds=1.8)[5]
        self.assertFalse(tr["counted"])

    def test_pedestrian_on_road_is_counted(self):
        def frames(t):
            return [{"id": 5, "cls": 0, "conf": 0.9, "box": (480, 180, 520, 290)}], []
        tr = self.run_frames(frames)[5]
        self.assertEqual(tr["status"], "PED ON ROAD")
        self.assertTrue(tr["counted"])

    # ---- hidden riders, passengers, pedestrians between cars (2026-10-28) ----
    def test_rider_behind_a_car_is_not_pedestrian(self):
        def frames(t):   # slow queue: only the rider's upper body is seen above a car, bike hidden
            y = 260 + 40 * t
            person = {"id": 5, "cls": 0, "conf": 0.9, "box": (500, y - 80, 540, y)}
            car = {"id": 9, "cls": 2, "conf": 0.9, "box": (420, y - 110, 620, y + 70)}
            return [person, car], []
        tr = self.run_frames(frames, seconds=5.0)[5]
        self.assertFalse(tr["counted"])

    def test_passenger_in_a_pickup_is_in_vehicle(self):
        def frames(t):   # person in the back of a moving pickup (box inside the truck box, moves with it)
            y = 200 + 80 * t
            person = {"id": 5, "cls": 0, "conf": 0.9, "box": (500, y - 60, 540, y)}
            truck = {"id": 9, "cls": 7, "conf": 0.9, "box": (440, y - 90, 640, y + 120)}
            return [person, truck], []
        tr = self.run_frames(frames, seconds=3.0)[5]
        self.assertEqual(tr["status"], "IN VEHICLE")
        self.assertFalse(tr["counted"])

    def test_pedestrian_walking_between_cars_is_still_counted(self):
        def frames(t):   # crosses the lane; from 1.5 to 2.5 s she walks behind a stopped car (feet hidden)
            x = 800 - 50 * t
            person = {"id": 5, "cls": 0, "conf": 0.9, "box": (x, 190, x + 40, 300)}
            dets = [person]
            if 1.5 <= t <= 2.5:
                dets.append({"id": 9, "cls": 2, "conf": 0.9, "box": (600, 150, 820, 400)})
            return dets, []
        tr = self.run_frames(frames, seconds=4.0)[5]
        self.assertEqual(tr["status"], "PED ON ROAD")
        self.assertTrue(tr["counted"])

    def test_pedestrian_in_front_of_a_car_is_counted(self):
        def frames(t):   # standing in front of a stopped car: her feet are at the bottom of the car box
            person = {"id": 5, "cls": 0, "conf": 0.9, "box": (500, 200, 540, 330)}
            car = {"id": 9, "cls": 2, "conf": 0.9, "box": (420, 150, 620, 320)}
            return [person, car], []
        tr = self.run_frames(frames, seconds=4.0)[5]
        self.assertTrue(tr["counted"])

    def test_person_at_queue_speed_without_bike_is_rider(self):
        def frames(t):   # 2 box heights per second (rider whose bike is in the shadow)
            y = 100 + 160 * t
            return [{"id": 6, "cls": 0, "conf": 0.9, "box": (480, y - 80, 520, y)}], []
        tr = self.run_frames(frames, seconds=2.5)[6]
        self.assertEqual(tr["status"], "RIDER")
        self.assertFalse(tr["counted"])

    def test_brisk_walker_is_still_pedestrian(self):
        def frames(t):   # 1.2 box heights per second across the lane
            x = 900 - 130 * t
            return [{"id": 6, "cls": 0, "conf": 0.9, "box": (x, 190, x + 40, 300)}], []
        tr = self.run_frames(frames, seconds=4.0)[6]
        self.assertTrue(tr["counted"])

    def test_scooter_hiding_her_feet_does_not_make_pedestrian_a_rider(self):
        # guardhouse 16:43:08: she walks across (0.7 box heights/s); from 3.0 to 3.7 s a scooter drives past in front
        # of her and hides her feet -> her box gets shorter (foot point jumps up = one short speed spike)
        scene, tracks, seen = make_scene(), {}, []
        for i in range(60):
            t = i / 10
            x = 800 - 70 * t
            bottom = 300 - (60 if 3.0 <= t <= 3.7 else 0)
            dets = [{"id": 5, "cls": 0, "conf": 0.9, "box": (x, 200, x + 40, bottom)}]
            bikes = []
            if 3.0 <= t <= 3.7:
                bx = 950 - 600 * (t - 3.0)
                bike = {"id": 7, "cls": 3, "conf": 0.9, "box": (bx, bottom - 40, bx + 80, bottom + 30)}
                dets.append(bike)
                bikes.append(bike["box"])
            rs.update_tracks(tracks, dets, bikes, t, scene)
            if t >= 2.5:
                seen.append(tracks[5]["status"])
        self.assertTrue(all(st == "PED ON ROAD" for st in seen), seen)

    def test_bike_driving_past_before_confirmation_only_pauses(self):
        # turning area: she walks slowly; from 1.0 to 1.5 s a bike drives past over her feet
        def frames(t):
            x = 800 - 60 * t
            dets = [{"id": 5, "cls": 0, "conf": 0.9, "box": (x, 190, x + 40, 300)}]
            bikes = []
            if 1.0 <= t <= 1.5:
                bx = 300 + 700 * (t - 1.0)
                bike = {"id": 7, "cls": 3, "conf": 0.9, "box": (bx, 240, bx + 80, 310)}
                dets.append(bike)
                bikes.append(bike["box"])
            return dets, bikes
        tr = self.run_frames(frames, seconds=2.8)[5]   # 2.8 s - 0.6 s paused > 2 s visible -> counted
        self.assertEqual(tr["status"], "PED ON ROAD")

    def test_one_frame_false_detection_not_counted(self):
        def frames(t):
            return ([{"id": 9, "cls": 2, "conf": 0.9, "box": (460, 200, 540, 300)}] if t == 0 else []), []
        tracks = self.run_frames(frames, seconds=1.0)
        self.assertTrue(9 not in tracks or not tracks[9]["counted"])


class TestLedHold(unittest.TestCase):
    """Virtual LED: how long a registered event stays on the board."""

    def ped_event(self, registered_t=0.0):
        return {"risk_class": "Pedestrian", "status": "closed", "registered_t": registered_t, "ped_ids": {5}}

    def ped_track(self, status="PED ON ROAD", last_t=20.0):
        return {5: {"status": status, "last_t": last_t}}

    def test_pedestrian_still_on_road_keeps_led(self):
        self.assertTrue(rs.event_on_led(self.ped_event(), self.ped_track(last_t=20.0), 20.0))

    def test_pedestrian_left_the_road_led_goes_off(self):
        self.assertFalse(rs.event_on_led(self.ped_event(), self.ped_track("PED SIDEWALK"), 20.0))

    def test_pedestrian_led_stops_after_30_s(self):
        self.assertFalse(rs.event_on_led(self.ped_event(), self.ped_track(last_t=31.0), 31.0))

    def test_other_events_only_8_s(self):
        ev = {"risk_class": "Rear-end", "status": "closed", "registered_t": 0.0}
        self.assertTrue(rs.event_on_led(ev, {}, 7.0))
        self.assertFalse(rs.event_on_led(ev, {}, 9.0))


class TestSelector(unittest.TestCase):
    def probs(self, cls, p):
        rest = (1.0 - p) / 4
        return {c: (p if c == cls else rest) for c in rs.RISK_CLASSES}

    def test_flickering_ml_output_does_not_reach_led(self):
        sel = rs.new_selector()
        sequence = ["Rear-end", "Head-on", "Rear-end", "Side-impact/Intersection", "Head-on", "Rear-end"]
        for i, cls in enumerate(sequence):
            rs.update_selector(sel, self.probs(cls, 0.6), float(i))
        self.assertIsNone(sel["led_class"])

    def test_stable_strong_output_reaches_led(self):
        sel = rs.new_selector()
        for i in range(3):
            rs.update_selector(sel, self.probs("Rear-end", 0.7), float(i))
        self.assertEqual(sel["led_class"], "Rear-end")

    def test_weak_output_does_not_reach_led(self):
        sel = rs.new_selector()
        for i in range(5):
            rs.update_selector(sel, self.probs("Head-on", 0.45), float(i))
        self.assertIsNone(sel["led_class"])

    def test_message_held_at_least_5_seconds(self):
        sel = rs.new_selector()
        for i in range(3):
            rs.update_selector(sel, self.probs("Rear-end", 0.7), float(i))      # shown at t=2
        for i in range(3, 6):
            rs.update_selector(sel, self.probs("Pedestrian", 0.99), float(i))   # stable at t=5
        self.assertEqual(sel["led_class"], "Rear-end")                          # only 3 s held
        for i in range(6, 9):
            rs.update_selector(sel, self.probs("Pedestrian", 0.99), float(i))
        self.assertEqual(sel["led_class"], "Pedestrian")                        # switched after hold

    def test_hysteresis_keeps_message_between_45_and_55(self):
        sel = rs.new_selector()
        for i in range(3):
            rs.update_selector(sel, self.probs("Rear-end", 0.6), float(i))      # on at t=2
        for i in range(3, 15):
            rs.update_selector(sel, self.probs("Rear-end", 0.5), float(i))      # 50 %: below 55, above 45
        self.assertEqual(sel["led_class"], "Rear-end")

    def test_empty_road_clears_history(self):
        sel = rs.new_selector()
        for i in range(3):
            rs.update_selector(sel, self.probs("Rear-end", 0.7), float(i))
        for i in range(3, 12):
            rs.update_selector(sel, None, float(i))
        self.assertIsNone(sel["led_class"])
        self.assertEqual(len(sel["prob_history"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
