"""Offline UTLidar scan-pair checks. No ROS or robot interfaces."""
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from scripts.go2.control.floor import FloorPairs, floor_filter

try:
    import numpy as np
except ImportError:
    np = None


def scan(frame, *, point=(.64, 0., -.20), intensity=120., support="both"):
    # Three 21-sample mirror sweeps at 25 us intervals. The first two
    # intersect the ground under the target and farther along its ray.
    data = np.zeros((63, 8), dtype="<f4")
    data[:, 6] = np.arange(63)*.000025
    data[:, 4] = 60
    for start, x, kind in ((0, .64, "under"), (21, .28216+1.5*(.64-.28216), "ray")):
        data[start:start+21, 0] = x - np.arange(-10, 11)*.008
        data[start:start+21, 1] = 0. if support in (kind, "both") else .4
        data[start:start+21, 2] = -.30
    data[42:, :3] = point
    data[42:, 0] += np.arange(-10, 11)*.008
    data[52, 4] = intensity
    fields = [NS(name=n, offset=o, datatype=t) for n, o, t in (
        ("x", 0, 7), ("y", 4, 7), ("z", 8, 7), ("intensity", 16, 7),
        ("ring", 20, 4), ("time", 24, 7))]
    stamp = NS(sec=10, nanosec=frame*60_000_000)
    return NS(header=NS(frame_id="base_link", stamp=stamp), height=1, width=len(data),
              is_bigendian=False, point_step=32, fields=fields, data=data.tobytes())


@unittest.skipIf(np is None, "requires numpy")
class FloorPairsTest(unittest.TestCase):
    def warm(self, support="both"):
        pairs = FloorPairs()
        for frame in range(5):
            pairs.classify(scan(frame, support=support, intensity=30))
        return pairs

    def test_explicit_opt_in_and_supported_return(self):
        with patch.dict(os.environ, GO2_PAIRED_SWEEP_FLOOR="0"):
            self.assertIsNone(floor_filter())
        pairs = self.warm()
        self.assertTrue(pairs.ready)
        self.assertEqual(pairs.classify(scan(5)), {52})
        self.assertEqual(pairs.count, 1)

    def test_retains_closer_higher_or_unmatched_returns(self):
        for case in [dict(point=(.49, 0., -.2)), dict(point=(.64, 0., -.14)),
                     dict(point=(.64, .12, -.2)), dict(intensity=40)]:
            with self.subTest(case=case):
                self.assertEqual(self.warm().classify(scan(5, **case)), set())

    def test_needs_both_kinds_of_support(self):
        self.assertEqual(FloorPairs().classify(scan(0)), set())
        for support in ("under", "ray", "neither"):
            with self.subTest(support=support):
                self.assertEqual(self.warm(support).classify(scan(5)), set())

    def test_malformed_cloud_or_stale_history_cannot_reject(self):
        for change in (dict(point_step=24), dict(is_bigendian=True), dict(fields=[])):
            pairs = self.warm()
            bad = scan(5)
            vars(bad).update(change)
            self.assertEqual(pairs.classify(bad), set())
            self.assertFalse(pairs.ready)
            self.assertEqual(pairs.classify(scan(6)), set())
        for frame in (2, 4, 12):
            self.assertEqual(self.warm().classify(scan(frame)), set())
