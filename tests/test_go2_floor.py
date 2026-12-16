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
    def test_unpaired_sweeps_support_only_their_own_cloud_indices(self):
        from scripts.go2.explore.slam import Slam
        slam = Slam(None, "/go2_init_test")
        slam.floor = FloorPairs()
        scans = [scan(i, intensity=30.) for i in range(5)]
        for msg in scans:
            slam._observe_floor(msg)
        hit = scan(5)
        slam._observe_floor(hit)
        # No previous scan was paired with odometry. The mask must still
        # use those sweeps and remain bound to the exact cloud instance.
        self.assertEqual(slam._floor_for(hit), ({52}, False))
        self.assertEqual(slam._floor_for(scans[0]), (set(), True))
        self.assertEqual(slam._floor_for(scan(5)), ((), False))
        self.assertEqual(slam.floor.count, 1)

    def warm(self, support="both"):
        pairs = FloorPairs()
        for frame in range(5):
            pairs.classify(scan(frame, support=support, intensity=30))
        return pairs

    def test_default_and_explicit_disable(self):
        with patch.dict(os.environ, clear=True):
            self.assertIsInstance(floor_filter(), FloorPairs)
        with patch.dict(os.environ, GO2_PAIRED_SWEEP_FLOOR="0"):
            self.assertIsNone(floor_filter())
        pairs = self.warm()
        self.assertTrue(pairs.ready)
        self.assertEqual(pairs.classify(scan(5)), {52})
        self.assertEqual(pairs.count, 1)

    def paired_scan(self, point, below, beyond):
        # Reconstruct measured geometry, including ascending rays on the
        # floor below each point and beyond it.
        pairs = FloorPairs()
        for frame in range(5):
            msg = scan(frame, intensity=30.)
            data = np.frombuffer(msg.data, "<f4").reshape(-1, 8).copy()
            data[:21, 0] += point[0]-.64
            data[:21, 1:3] = (point[1], below)
            scale = beyond/point[2]
            data[21:42, 0] = .28216 + scale*(point[0]-.28216) - np.arange(-10, 11)*.008
            data[21:42, 1:3] = (scale*point[1], beyond)
            msg.data = data.tobytes()
            pairs.classify(msg)
        return pairs

    def test_session_006_bright_down_sweep(self):
        point = (.682, .048, -.2038)
        pairs = self.paired_scan(point, -.3349, -.3438)
        for frame, intensity in enumerate((170., 171.), 5):
            msg = scan(frame, point=point, intensity=intensity)
            self.assertEqual(pairs.classify(msg), {52})
            self.assertFalse(self.warm("neither").classify(scan(5, point=point, intensity=intensity)))

    def test_stationary_turn_envelope_needs_local_ground_proof(self):
        point = (.5324, -.1183, -.1684)
        for intensity in (82., 83., 85.):
            msg = scan(5, point=point, intensity=intensity)
            self.assertEqual(self.paired_scan(point, -.3676, -.3232).classify(msg), {52})
            self.assertFalse(self.paired_scan(point, -.39, -.3232).classify(msg))

    def test_keeps_low_object_observed_in_both_directions(self):
        pairs = self.warm()
        msg = scan(5, intensity=171.)
        data = np.frombuffer(msg.data, "<f4").reshape(-1, 8).copy()
        data[:21, 2] = -.20
        msg.data = data.tobytes()
        self.assertFalse(pairs.classify(msg))
        self.assertFalse(pairs.classify(scan(6, intensity=171.)))

    def test_different_heights_are_not_a_flat_surface(self):
        pairs = FloorPairs()
        for frame in range(5):
            msg = scan(frame, intensity=30.)
            data = np.frombuffer(msg.data, "<f4").reshape(-1, 8).copy()
            data[:21, 2] = -.36
            msg.data = data.tobytes()
            pairs.classify(msg)
        self.assertFalse(pairs.classify(scan(5)))

    def test_retains_closer_higher_or_unmatched_returns(self):
        for case in [dict(point=(.49, 0., -.2)), dict(point=(.64, 0., -.14)),
                     dict(point=(.64, .12, -.2)), dict(intensity=40), dict(intensity=999)]:
            with self.subTest(case=case):
                self.assertEqual(self.warm().classify(scan(5, **case)), set())

    def test_needs_both_kinds_of_support(self):
        self.assertEqual(FloorPairs().classify(scan(0)), set())
        for support in ("under", "ray", "neither"):
            with self.subTest(support=support):
                self.assertEqual(self.warm(support).classify(scan(5)), set())

    def test_malformed_cloud_or_stale_history_cannot_reject(self):
        for change in (dict(point_step=24), dict(is_bigendian=True), dict(fields=[]),
                       dict(data=b"short"), dict(data=bytes(63*32))):
            pairs = self.warm()
            bad = scan(5)
            vars(bad).update(change)
            self.assertEqual(pairs.classify(bad), set())
            self.assertFalse(pairs.ready)
            self.assertFalse(pairs.warming_up)
            self.assertEqual(pairs.classify(scan(6)), set())
        for frame in (2, 4, 12):
            self.assertEqual(self.warm().classify(scan(frame)), set())

    def test_slow_or_interrupted_clouds_do_not_starve_slam(self):
        pairs = FloorPairs()
        pairs.classify(scan(0))
        self.assertTrue(pairs.warming_up)
        for frame in (2, 4, 6, 8, 15):
            pairs.classify(scan(frame))
        self.assertFalse(pairs.ready)
        self.assertFalse(pairs.warming_up)
