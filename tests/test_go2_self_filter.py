"""Distinguish a body return from an adjacent obstacle before ray casting."""
from importlib.util import find_spec
import math
import struct
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from scripts.go2.control.guard import Obstructed, check_range, cloud_ranges
from scripts.go2.control.self_filter import LegFilter
from scripts.go2.explore.slam import _project


def cloud(*extra):
    xyz = list(extra) + [(2., i/30., .05) for i in range(40)]
    data = b"".join(struct.pack("<fff4x", *p) for p in xyz)
    return NS(header=NS(frame_id="base_link"), width=len(xyz), height=1, point_step=16, data=data,
              is_bigendian=False, fields=[NS(name=n, offset=4*i, datatype=7) for i, n in enumerate("xyz")])


def joints(tick, angles):
    return NS(tick=tick, motor_state=[NS(q=q) for q in (*angles, *([0., .8, -1.6]*3))])


@unittest.skipUnless(find_spec("numpy"), "requires numpy")
class SelfReturns(unittest.TestCase):
    knee = (.3832, -.142, -.0966)  # Front right knee outside the static crop.
    extended = (0., -1.1, -1.)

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

    def test_body_masks_do_not_clear_high_objects_or_unexplained_hits(self):
        for x, z in ((.30, .16), (.36, .01), (.682, -.19)):
            scan = cloud((.3, 0., 0.), (x, 0., z))
            self.assertAlmostEqual(min(_project(scan)), x)
            with self.assertRaises(Obstructed):
                check_range(cloud_ranges(scan), "forward")
