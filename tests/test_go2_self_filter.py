"""Distinguish a body return from an adjacent obstacle before ray casting."""
from importlib.util import find_spec
import math
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from scripts.go2.control.guard import Obstructed, check_range, cloud_ranges
from scripts.go2.control.self_filter import LegFilter, SelfFilter, accessory_boxes
from scripts.go2.explore.slam import _project


def cloud(*extra):
    xyz = list(extra) + [(2., i/30., .05) for i in range(40)]
    data = b"".join(struct.pack("<fff4x", *p) for p in xyz)
    return NS(header=NS(frame_id="base_link"), width=len(xyz), height=1, point_step=16, data=data,
              is_bigendian=False, fields=[NS(name=n, offset=4*i, datatype=7) for i, n in enumerate("xyz")])


def joints(tick, angles):
    return NS(tick=tick, motor_state=[NS(q=q) for q in (*angles, *([0., .8, -1.6]*3))])


def timed_cloud(knee, times=(0., .030, .063)):
    msg = cloud()
    msg.header.stamp = NS(sec=10, nanosec=0)
    msg.fields.append(NS(name="time", offset=12, datatype=7))
    msg.width = len(times)
    msg.data = b"".join(struct.pack("<ffff", *knee, t) for t in times)
    return msg


@unittest.skipUnless(find_spec("numpy"), "requires numpy")
class SelfReturns(unittest.TestCase):
    knee = (.3832, -.142, -.0966)  # Front right knee outside the static crop.
    extended = (0., -1.1, -1.)

    def test_offset_lower_calf_cover_does_not_mask_adjacent_object(self):
        legs = LegFilter()
        legs.update(joints(1, self.extended))
        q = -2.1
        # FR_calflower centre, offset 20 mm from the calf axis.
        x = .1934 + .213*math.sin(1.1) + .020*math.cos(q) - .148*math.sin(q)
        z = -.213*math.cos(1.1) - .020*math.sin(q) - .148*math.cos(q)
        scan = cloud((x, -.142, z), (x, -.172, z))
        self.assertEqual(legs.classify(scan), {0})
        legs.update(joints(2, (0., .8, -1.6)))
        self.assertFalse(legs.classify(scan))

    def test_fixed_attachment_only_removes_its_measured_volume(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "attachment.yaml"
            config.write_text("frame_id: base_link\nboxes:\n"
                              "- min_xyz_m: [0.36, -0.04, 0.12]\n  max_xyz_m: [0.39, 0.04, 0.16]\n")
            with patch.dict(os.environ, GO2_ACCESSORY_FILE=str(config)):
                filt = SelfFilter(LegFilter())
        pts = [(.37, 0., .14), (.41, 0., .14), (.31, 0., 0.), (.43, 0., .18)]
        scan = cloud(*pts)
        removed = filt.classify(scan)
        self.assertEqual(removed, {0, 2})
        self.assertEqual((filt.accessory_count, filt.body_count), (1, 1))
        self.assertEqual(filt.classify_xyz(np.array(pts)), removed)
        self.assertAlmostEqual(cloud_ranges(scan, removed)["forward"], .41)
        self.assertAlmostEqual(min(_project(scan, removed)), .41)
        scan.header.frame_id = "lidar"
        self.assertFalse(filt.classify(scan))

    def test_reject_unknown_frames_and_invalid_attachment_boxes(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "attachment.yaml"
            for frame, hi in (("lidar", "1"), ("base_link", "-1"), ("base_link", ".inf")):
                config.write_text(f"frame_id: {frame}\nboxes:\n"
                                  f"- min_xyz_m: [0, 0, 0]\n  max_xyz_m: [{hi}, 1, 1]\n")
                with patch.dict(os.environ, GO2_ACCESSORY_FILE=str(config)), self.assertRaises(ValueError):
                    accessory_boxes()

    def test_leg_vs_adjacent_returns_at_both_consumers(self):
        scan = cloud((.30, 0., 0.), self.knee, (.43, -.142, -.0966), (.682, 0., -.19))
        legs = LegFilter()
        legs.update(joints(1, self.extended))
        removed = legs.classify(scan)
        self.assertEqual(removed, {1})
        self.assertAlmostEqual(cloud_ranges(scan, removed)["forward"], .43)
        self.assertAlmostEqual(min(_project(scan, removed)), math.hypot(.43, .142))
        legs.update(joints(2, (0., .8, -1.6)))
        self.assertEqual(legs.classify(scan), set())

    def test_unknown_or_old_joint_state_retains_returns(self):
        scan = cloud(self.knee)
        legs = LegFilter()
        self.assertFalse(legs.classify(scan))
        with patch("scripts.go2.control.self_filter.time.monotonic", return_value=1.) as clock:
            legs.update(joints(1, self.extended))
            clock.return_value += .081
            legs.update(joints(1, self.extended))
            self.assertFalse(legs.classify(scan))
            legs.update(joints(2, (math.nan, 0., 0.)))
            self.assertFalse(legs.classify(scan))
        self.assertAlmostEqual(cloud_ranges(scan)["forward"], self.knee[0])

    @patch("scripts.go2.control.self_filter.time.monotonic")
    def test_match_knee_at_ray_time_and_keep_unmatched_points(self, clock):
        msg = timed_cloud(self.knee)
        legs = LegFilter()
        clock.return_value = 100.
        legs.update(joints(1, self.extended))
        clock.return_value += .063
        legs.update(joints(2, (0., -.9, -1.)))
        clock.return_value += .008
        self.assertFalse(legs.classify(msg))  # No common time reference yet.
        legs.note_odom(NS(header=NS(stamp=NS(sec=10, nanosec=71_000_000))))
        self.assertEqual(legs.classify(msg), {0})
        self.assertEqual(legs.count, 1)
        # Reverse the stance. The first ray is far from the leg and the
        # 30 ms ray lacks feedback even though the latest pose matches.
        legs.update(joints(3, self.extended))
        self.assertEqual(legs.classify(timed_cloud(self.knee, (.030, .071))), {1})
        for times in [(0., 0.), (0., math.nan), (0., 63.)]:
            self.assertFalse(legs.classify(timed_cloud(self.knee, times)))
        legs.update(joints(1, self.extended))
        self.assertFalse(legs.classify(msg))

    @patch("scripts.go2.control.self_filter.time.monotonic")
    def test_expired_odom_cannot_mask_a_timed_hit(self, clock):
        legs = LegFilter()
        clock.return_value = 100.
        legs.note_odom(NS(header=NS(stamp=NS(sec=10, nanosec=0))))
        clock.return_value += .2
        legs.update(joints(1, self.extended))
        msg = timed_cloud(self.knee)
        msg.header.stamp.nanosec = 200_000_000
        self.assertFalse(legs.classify(msg))

    def test_body_masks_do_not_clear_high_objects_or_unexplained_hits(self):
        for x, z in ((.30, .16), (.36, .01), (.682, -.19)):
            scan = cloud((.3, 0., 0.), (x, 0., z))
            self.assertAlmostEqual(min(_project(scan)), x)
            with self.assertRaises(Obstructed):
                check_range(cloud_ranges(scan), "forward")
