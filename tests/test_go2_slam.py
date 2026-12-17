"""SLAM unit tests and an isolated, real Humble slam_toolbox integration test.

docker run --rm --network none -v "$PWD:/repo:ro" -w /repo --entrypoint bash \
    -e RMW_IMPLEMENTATION=rmw_cyclonedds_cpp robonix-mapping:latest -ec \
    'source /opt/ros/humble/setup.bash; python3 -B -m unittest discover -s tests -p test_go2_slam.py'
"""
from importlib.util import find_spec
import math
from pathlib import Path
import socket
import struct
import tempfile
import time
from types import SimpleNamespace as NS
import unittest

from scripts.go2.explore.slam import BEAMS, Slam, _project
from scripts.go2.control.guard import Pose


class SlamUnit(unittest.TestCase):
    @unittest.skipUnless(find_spec("numpy"), "NumPy required")
    def test_near_beam_keeps_a_close_external_hit_above_the_body(self):
        import numpy as np
        from scripts.go2.explore.slam import _beams, MIN_RANGE

        self.assertEqual(MIN_RANGE, .10)
        ranges = _beams(np.array([.09, .15, 1.8]), np.zeros(3), minimum=1)
        self.assertAlmostEqual(ranges[BEAMS//2], .15, places=5)

    @unittest.skipUnless(find_spec("numpy"), "NumPy required")
    def test_support_index_matches_all_pairs_across_grid_edges(self):
        import numpy as np
        from scripts.go2.explore.slam import MAP_RESOLUTION, _supported

        rng = np.random.default_rng(42)
        d = rng.uniform(.22, 12., size=BEAMS)
        angle = np.arange(BEAMS)*math.tau/BEAMS
        x, y = d*np.cos(angle)-2.7, d*np.sin(angle)+1.3
        self.assertFalse(_supported(x, y, d, []).any())
        self.assertFalse(_supported(x, y, d, [(0, x[:0], y[:0])]).any())
        for prev_x in [x+.06, np.full_like(x, -2.7)]:
            prev_y = y+rng.uniform(-.07, .07, size=BEAMS)
            history = [(0, prev_x[:300], prev_y[:300]), (1, prev_x[300:], prev_y[300:])]
            dist = (x[:, None]-prev_x)**2 + (y[:, None]-prev_y)**2
            want = dist.min(axis=1) <= MAP_RESOLUTION**2 + (d*math.tau/BEAMS)**2
            np.testing.assert_array_equal(_supported(x, y, d, history), want)

    @unittest.skipUnless(find_spec("numpy"), "NumPy required")
    def test_support_follows_world_point_and_expires_without_recycling(self):
        import numpy as np
        from scripts.go2.explore.slam import SUPPORT_NS

        slam = Slam(None, "/go2_init_echo")
        none = np.full(BEAMS, np.inf)
        still = Pose(0., 0., 0., 0., 0.)
        front, right = BEAMS//2, BEAMS//4

        def frame(ms, pose, i=None, r=None):
            ranges = none.copy()
            if i is not None:
                ranges[i] = r
            return slam._mapping_ranges(ms*1_000_000, pose, ranges, none)

        self.assertTrue(math.isinf(frame(0, still, front, 2.)[front]))
        self.assertTrue(math.isinf(frame(0, still, front, 2.)[front]))
        # The same wall appears on another beam after a translation and turn.
        turn = Pose(.15, 0., math.pi/2, 0., .1)
        self.assertAlmostEqual(frame(80, turn, right, 1.85)[right], 1.85)
        # A point that travels with the chassis is not support at the new pose.
        self.assertTrue(math.isinf(frame(150, Pose(.25, 0., math.pi/2, .1, 0.), right, 1.85)[right]))
        for ms in range(250, SUPPORT_NS//1_000_000+201, 100):
            frame(ms, turn)
        expired = SUPPORT_NS//1_000_000+300
        self.assertTrue(math.isinf(frame(expired, turn, right, 1.85)[right]))

    @unittest.skipUnless(find_spec("numpy"), "NumPy required")
    def test_unstable_near_hit_cannot_clear_through_a_cached_wall(self):
        import numpy as np

        slam = Slam(None, "/go2_init_echo")
        still = Pose(0., 0., 0., 0., 0.)
        body = np.full(BEAMS, np.inf)
        scan = [math.inf]*BEAMS
        for i, distance in enumerate([3., 3., 1., 1.25, 1.5, 3.]):
            scan[360] = distance
            current = slam._mapping_ranges(i*60_000_000, still, scan, body)
            self.assertEqual(current[360], 3. if i in (1, 5) else math.inf)
            self.assertEqual(scan[360], distance)
        self.assertEqual(slam.unconfirmed_map_hits, 4)

    @unittest.skipUnless(find_spec("numpy"), "NumPy required")
    def test_map_only_footprint_respects_height_and_width(self):
        import numpy as np
        from scripts.go2.control.guard import cloud_ranges

        still = Pose(0., 0., 0., 0., 0.)
        for point, suppressed in [
                ((.38, 0., .01), True), ((-.39, 0., -.19), True),
                ((0., .24, -.05), True), ((0., -.26, -.05), False),
                ((.38, 0., .16), False), ((.41, 0., -.15), False),
                ((.18, .38, -.14), False)]:
            with self.subTest(point=point):
                slam = Slam(None, "/go2_init_echo")
                pts = [point]+[(1.5, i*.04, .0) for i in range(40)]
                cloud = NS(header=NS(frame_id="base_link"), height=1, point_step=12,
                           is_bigendian=False, width=len(pts), data=np.asarray(pts, "<f4").tobytes(),
                           fields=[NS(name=n, offset=i*4, datatype=7) for i, n in enumerate("xyz")])
                body = np.full(BEAMS, np.inf, dtype=np.float32)
                live = _project(cloud, self_hits=body)
                beam = int(np.argmin(live))
                for t in (0, 60_000_000):
                    keyframe = slam._mapping_ranges(t, still, live, body)
                self.assertEqual(slam.map_self_hits, 2 if suppressed else 0)
                self.assertEqual(keyframe[beam], math.inf if suppressed else live[beam])
                self.assertAlmostEqual(live[beam], math.hypot(*point[:2]))
                self.assertAlmostEqual(cloud_ranges(cloud)["turn-left"], live[beam])

    @unittest.skipUnless(find_spec("numpy"), "NumPy required")
    def test_motion_compensation_preserves_acquisition_body_classification(self):
        import numpy as np

        twist = NS(linear=NS(x=.25, y=0.), angular=NS(z=0.))
        points = [(1.5, i*.04, 0., 0.) for i in range(40)]+[(.398, 0., 0., .064)]
        cloud = NS(header=NS(frame_id="base_link"), height=1, point_step=16,
                   is_bigendian=False, width=len(points), data=np.asarray(points, "<f4").tobytes(),
                   fields=[NS(name=n, offset=i*4, datatype=7) for i, n in enumerate((*"xyz", "time"))])
        body = np.full(BEAMS, np.inf, dtype=np.float32)
        live = _project(cloud, twist=twist, self_hits=body)
        self.assertAlmostEqual(live[360], .414)
        self.assertEqual(body[360], live[360])

    @unittest.skipUnless(find_spec("numpy"), "NumPy required")
    def test_only_independent_scans_confirm_returns_at_any_height(self):
        import numpy as np
        from scripts.go2.control.guard import Obstructed, check_range, cloud_ranges

        still = Pose(0., 0., 0., 0., 0.)
        def sample(*extra):
            points = [(math.cos(i*.1), math.sin(i*.1), 0.) for i in range(40)] + list(extra)
            cloud = NS(header=NS(frame_id="base_link"), height=1, point_step=12,
                       is_bigendian=False, width=len(points), data=np.array(points, "<f4").tobytes(),
                       fields=[NS(name=n, offset=i*4, datatype=7) for i, n in enumerate("xyz")])
            hits = np.full(BEAMS, np.inf, dtype=np.float32)
            scan = _project(cloud, self_hits=hits)
            return cloud, scan, hits

        # Actual single right-rear ray from the blocked exploration recording.
        hit = (-.1706, -.3745, -.2074)
        cloud, scan, body = sample(hit)
        beam = 131
        slam = Slam(None, "/go2_init_unit")
        first = slam._mapping_ranges(0, still, scan, body)
        self.assertAlmostEqual(scan[beam], .4115, places=3)
        self.assertTrue(math.isinf(first[beam]))
        with self.assertRaises(Obstructed):
            check_range(cloud_ranges(cloud), "turn-left")
        self.assertEqual(slam._mapping_ranges(60_000_000, still, scan, body)[beam], scan[beam])
        self.assertTrue(math.isinf(slam._mapping_ranges(500_000_000, still, scan, body)[beam]))
        moved = Pose(.12, 0., 0., .1, 0.)
        self.assertTrue(math.isinf(slam._mapping_ranges(550_000_000, moved, scan, body)[beam]))
        for extra in ((hit, (-.18, -.373, -.20)), ((hit[0], hit[1], -.10),)):
            slam = Slam(None, "/go2_init_unit")
            _, scan, body = sample(*extra)
            # A simultaneous burst (even on neighbouring beams) is one observation.
            self.assertTrue(math.isinf(slam._mapping_ranges(0, still, scan, body)[beam]))
            self.assertEqual(slam._mapping_ranges(60_000_000, still, scan, body)[beam], scan[beam])

    @unittest.skipUnless(find_spec("numpy") and find_spec("sensor_msgs"), "ROS messages required")
    def test_fused_scan_routes_only_confirmed_external_returns_to_slam(self):
        import numpy as np
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import PointCloud2, PointField
        from scripts.go2.control.guard import Obstructed

        odom = Odometry()
        odom.header.frame_id, odom.child_frame_id = "odom", "base_link"
        odom.pose.pose.orientation.w = 1.
        points = [(1.5, i*.04, 0.) for i in range(40)]+[(-.39, 0., -.15)]
        cloud = PointCloud2(height=1, width=len(points), point_step=12)
        cloud.header.frame_id = "base_link"
        cloud.fields = [PointField(name=k, offset=i*4, datatype=7, count=1) for i, k in enumerate("xyz")]
        cloud.data = np.asarray(points, "<f4").tobytes()
        clock = NS(now=lambda: NS(to_msg=lambda: cloud.header.stamp))
        slam = Slam(NS(get_clock=lambda: clock), "/go2_init_fusion", tracking=True)
        live, mapped = [], []
        slam._tf = slam._nav_odom = NS(publish=lambda msg: None)
        slam._scan = NS(publish=lambda msg: live.append(list(msg.ranges)))
        slam._slam_scan = NS(publish=lambda msg: mapped.append(list(msg.ranges)))
        extra = np.array([[.38, 0., .02], [0., .39, 0.]])
        slam.mid360 = NS(observations=lambda *_: extra)
        for frame in range(2):
            odom.header.stamp.sec = cloud.header.stamp.sec = 10
            odom.header.stamp.nanosec = cloud.header.stamp.nanosec = frame*60_000_000
            slam._on_pair(cloud, odom)
        self.assertEqual((len(live), len(mapped), slam.map_self_hits), (2, 1, 4))
        for scan in live:
            self.assertAlmostEqual(scan[0], .39)
            self.assertAlmostEqual(scan[360], .38)
        self.assertTrue(math.isinf(mapped[0][0]))
        self.assertTrue(math.isinf(mapped[0][360]))  # No wall through the nearer hit.
        self.assertAlmostEqual(mapped[0][540], .39)
        with self.assertRaises(Obstructed):
            slam.check_clearance("forward")

    @unittest.skipUnless(find_spec("numpy") and find_spec("sensor_msgs"), "ROS messages required")
    def test_sparse_xyz_scan_still_vetoes_clearance_without_publishing_a_map_scan(self):
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import PointCloud2, PointField
        from scripts.go2.control.guard import Obstructed

        slam = Slam(None, "/go2_init_sparse", tracking=True)
        odom = Odometry()
        odom.header.frame_id, odom.child_frame_id = "odom", "base_link"
        odom.pose.pose.orientation.w = 1.
        msg = PointCloud2(height=1, width=40, point_step=12)
        msg.header.frame_id = "base_link"
        msg.fields = [PointField(name=k, offset=i*4, datatype=7, count=1) for i, k in enumerate("xyz")]
        for frame, distance in enumerate((2., .52)):
            odom.header.stamp.sec = msg.header.stamp.sec = 10
            odom.header.stamp.nanosec = msg.header.stamp.nanosec = frame*60_000_000
            msg.data = struct.pack("<fff", distance, .05, 0.)*40
            slam._on_pair(msg, odom)
        with self.assertRaises(Obstructed):
            slam.check_clearance("forward")
        self.assertIsNone(slam._odom)
        self.assertTrue(all(math.isinf(v) for v in slam._recent[-1][2]))

    def test_refresh_rejects_old_map_and_pre_stop_match(self):
        slam = Slam(None, "/go2_init_unit")
        slam._matched = slam._odom = Pose(0., 0., 0., 0., 0.)
        grid = NS(header=NS(frame_id="map", stamp=NS(sec=10, nanosec=0)),
                  info=NS(resolution=.05, width=1, height=1), data=[0])
        stopped = 10_000_000_000
        slam._matched_stamp = stopped + 1
        slam._on_grid(grid)
        self.assertFalse(slam.updated_since(stopped))
        grid.header.stamp.nanosec = 2
        slam._matched_stamp = stopped
        slam._on_grid(grid)
        self.assertFalse(slam.updated_since(stopped))
        slam._matched_stamp = stopped + 1
        slam._on_grid(grid)
        self.assertTrue(slam.updated_since(stopped))

    def test_sparse_scans_keep_nearer_returns_and_expire(self):
        slam = Slam(None, "/go2_init_unit")
        still = Pose(0., 0., 0., 0., 0.)
        a, b = [.42, math.inf, math.inf], [1.1, .9, math.inf]
        self.assertEqual(slam._keyframe_ranges(0, still, a), a)
        self.assertEqual(slam._keyframe_ranges(60_000_000, still, b), [.42, .9, math.inf])
        self.assertEqual(slam._keyframe_ranges(360_000_000, still, b), b)
        self.assertEqual(slam._keyframe_ranges(380_000_000, Pose(.01, 0., 0., 0., 0.), a), a)
        self.assertEqual(slam._keyframe_ranges(400_000_000, Pose(.01, 0., 0., .1, 0.), b), b)
        self.assertEqual(slam._keyframe_ranges(420_000_000, still, a), a)

    def test_correction_fault_latched_at_body_not_map_origin(self):
        slam = Slam(None, "/go2_init_unit")
        def correct(x, y, a):
            q = NS(x=0., y=0., z=math.sin(a/2), w=math.cos(a/2))
            t = NS(translation=NS(x=x, y=y), rotation=q)
            slam._on_tf(NS(transforms=[NS(header=NS(frame_id="map"), child_frame_id="odom", transform=t)]))
        slam._odom = Pose(10., 0., math.pi-.01, 0., 0.)
        correct(0., 0., 0.)
        with self.assertRaisesRegex(RuntimeError, "连续匹配"):
            slam.check_motion_ready()
        slam.grid, slam._match_count = object(), 2
        correct(10-10*math.cos(.02), -10*math.sin(.02), .02)
        slam.check_motion_ready()
        slam._odom = Pose(10.2, 0., 0., 0., 0.)
        correct(0., 0., 0.)
        slam.check_motion_ready()
        correct(.23, 0., 0.)
        correct(0., 0., 0.)
        with self.assertRaisesRegex(RuntimeError, "SLAM 校正跳变"):
            slam.check_motion_ready()

    def test_requires_private_namespace(self):
        for ns in ("/", "/map", "/go2_init_", "/go2_init_test/", "/go2_init_x/other"):
            with self.assertRaises(ValueError):
                Slam(None, ns)

    def test_map_to_odom_rotates_the_local_position(self):
        slam = Slam(None, "/go2_init_unit")
        self.assertIsNone(slam.pose)
        slam._odom = NS(x=.5, y=1., yaw=math.pi)
        slam._correction = (3., 4., math.pi/2)
        for actual, expected in zip(slam.pose, (2., 4.5, -math.pi/2)):
            self.assertAlmostEqual(actual, expected)

    @unittest.skipUnless(find_spec("numpy"), "NumPy required")
    def test_projection_handles_stride_and_ignores_floor_body_and_blind_sectors(self):
        fields = [NS(name=n, offset=i*4, datatype=7) for i, n in enumerate("xyz")]
        cloud = NS(header=NS(frame_id="base_link"), height=1, point_step=16, fields=fields)
        points = [(1., i/30, .1) for i in range(1, 40)]
        points += [(.3, 0., 0.), (.5, 0., -.3), (.6, 0., .5), (math.nan, 0., .2),
                   (.9, 0., .2), (1.2, 0., .1), (-1., 0., 0.), (0., 13., .1),
                   (0., -.19, 0.), (0., -.23, .1), (0., -2., .1)]
        for endian in ("<", ">"):
            cloud.is_bigendian = endian == ">"
            cloud.data = b"".join(struct.pack(endian + "fff4x", *p) for p in points)
            cloud.width = len(points)
            ranges = _project(cloud)
            self.assertAlmostEqual(ranges[BEAMS//2], .9)
            self.assertAlmostEqual(ranges[0], 1.)
            self.assertTrue(math.isinf(ranges[3*BEAMS//4]))
            self.assertAlmostEqual(ranges[BEAMS//4], .23)
            cloud.width = 3
            self.assertIsNone(_project(cloud))
        cloud.header.frame_id = "utlidar"
        with self.assertRaises(RuntimeError):
            _project(cloud)


@unittest.skipUnless(Path("/.dockerenv").exists() and {n for _, n in socket.if_nameindex()} == {"lo"}
                     and find_spec("rclpy"), "requires loopback-only ROS Docker container")
class SlamIntegration(unittest.TestCase):
    def test_stationary_start_short_step_serialize_and_stale_input(self):
        self.run_room()

    def test_sparse_room_with_missing_front_sector(self):
        self.run_room(blind=True)

    def test_in_place_turn_adds_keyframe_and_reduces_unknown_area(self):
        self.run_room(turn=True)

    def test_map_transform_covers_new_odometry_while_stopped_between_turns(self):
        self.run_room(tracking=True)

    def run_room(self, blind=False, turn=False, tracking=False):
        import rclpy
        from builtin_interfaces.msg import Time
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import LaserScan, PointCloud2
        from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
        from std_msgs.msg import Header
        from tf2_msgs.msg import TFMessage

        rclpy.init()
        self.addCleanup(rclpy.shutdown)
        node = rclpy.create_node("synthetic_slam_test")
        self.addCleanup(node.destroy_node)
        ns = "/go2_init_isolated"
        odom = node.create_publisher(Odometry, "/utlidar/robot_odom", 10)
        cloud = node.create_publisher(PointCloud2, "/utlidar/cloud_base", 10)
        scans, transforms, matches = [], [], []
        node.create_subscription(LaserScan, ns + "/scan", scans.append, 10)
        node.create_subscription(TFMessage, ns + "/tf", transforms.append, 100)
        node.create_subscription(PoseWithCovarianceStamped, ns + "/pose", matches.append, 10)
        x, yaw, tick, skew = 0., 0., 0, 60

        def sensors():
            # Source epoch deliberately differs from the host. Initially the
            # feeds are also 60s apart, so no matched pair may be forwarded.
            nonlocal tick
            tick += 1
            stamp = Time(sec=100 + tick//10, nanosec=100_000_000*(tick % 10))
            msg = Odometry(header=Header(frame_id="odom", stamp=stamp), child_frame_id="base_link")
            msg.pose.pose.orientation.w = math.cos(yaw/2)
            msg.pose.pose.orientation.z = math.sin(yaw/2)
            msg.pose.pose.position.x = x
            odom.publish(msg)
            points = []
            for i in range(0, BEAMS, 10 if blind else 1):
                a = i * math.tau / BEAMS
                if blind and abs(math.remainder(a, math.tau)) < math.pi/6:
                    continue
                if turn and abs(math.remainder(a, math.tau)) < .33 and i % 4:
                    continue
                c, s = math.cos(a+yaw), math.sin(a+yaw)
                r = min((3.-x if c > 0 else 2.+x) / max(abs(c), 1e-9),
                        (2.5 if s > 0 else 2.) / max(abs(s), 1e-9))
                points.append((r*math.cos(a), r*math.sin(a), .05))
            stamp.sec += skew
            stamp.nanosec += 4_000_000
            cloud.publish(create_cloud_xyz32(Header(stamp=stamp, frame_id="base_link"), points))

        def spin_until(condition, timeout=3.):
            deadline = time.monotonic() + timeout
            while not condition():
                rclpy.spin_once(node, timeout_sec=.04)
                slam.check()
                self.assertLess(time.monotonic(), deadline, "SLAM did not make progress")

        timer = node.create_timer(.1, sensors)
        with tempfile.TemporaryDirectory() as tmp, Slam(node, ns, tracking=tracking) as slam:
            spin_until(lambda: tick >= 6)
            self.assertEqual(scans, [])
            skew = 0
            spin_until(lambda: slam.grid is not None and slam.pose is not None, timeout=8.)
            topics = dict(node.get_topic_names_and_types())
            for name in ("/map", "/map_metadata", "/tf", "/tf_static", "/scan"):
                self.assertIn(ns + name, topics)
                self.assertNotIn(name, topics)
            first = slam.grid
            self.assertEqual(first.header.frame_id, "map")
            self.assertIn(100, first.data)
            self.assertIn(0, first.data)
            self.assertAlmostEqual(slam.pose[0], 0., delta=.01)
            self.assertGreater(scans[0].header.stamp.sec, 1000)
            self.assertIn(scans[0].header.stamp, [t.header.stamp for msg in transforms
                                                  for t in msg.transforms if t.child_frame_id == "base_link"])
            if blind:
                self.assertTrue(math.isinf(scans[0].ranges[BEAMS//2]))
                # A 60-degree hole is not a row of free cells or a virtual wall.
                info = first.info
                row = int(-info.origin.position.y / info.resolution)
                for metres in (.25, .5, 1., 2., 2.5):
                    col = int((metres-info.origin.position.x) / info.resolution)
                    self.assertEqual(first.data[row * info.width + col], -1)
                self.assertGreater(first.data.count(-1), len(first.data)//2)
                return
            spin_until(lambda: slam.grid is not first and len(matches) >= 2)
            if tracking:
                # Pose is unchanged for longer than the transform timeout.
                # Nav2 must still be able to transform each new odometry sample.
                previous = len(scans)
                spin_until(lambda: len(scans) > previous+12)
                latest = None
                for msg in transforms:
                    for t in msg.transforms:
                        stamp = t.header.stamp.sec*10**9 + t.header.stamp.nanosec
                        if t.header.frame_id == "map":
                            latest = stamp
                        elif t.header.frame_id == "odom" and latest is not None:
                            self.assertLessEqual(stamp, latest)
                self.assertIsNotNone(latest)
                return
            if turn:
                yaw = .2
                spin_until(lambda: abs(matches[-1].pose.pose.orientation.z) > .075)
                spin_until(lambda: slam.grid.data.count(-1) < first.data.count(-1))
                self.assertAlmostEqual(slam.pose[2], yaw, delta=.02)
                return
            # Require a new keyframe from the real matcher, independent of TF.
            previous_match_count, x = len(matches), .02
            spin_until(lambda: len(matches) > previous_match_count and matches[-1].pose.pose.position.x > .01)
            self.assertAlmostEqual(matches[-1].pose.pose.position.x, x, delta=.01)
            previous = slam.grid
            spin_until(lambda: slam.grid is not previous and abs(slam.pose[0] - x) < .01)
            prefix = Path(tmp) / "map" / "map"
            slam.save(prefix)
            for suffix in (".posegraph", ".data"):
                self.assertGreater(prefix.with_suffix(suffix).stat().st_size, 0)
            with self.assertRaisesRegex(RuntimeError, "覆盖"):
                slam.save(prefix)
            # A second namespace and process must load the old graph, match
            # fresh scans, and write a new graph without modifying the first.
            original = prefix.with_suffix(".data").read_bytes()
            with Slam(node, ns+"_next", resume=prefix, initial_pose=(x, 0., 0.)) as resumed:
                spin_until(lambda: resumed.grid is not None and resumed.pose is not None
                           and resumed._match_count >= 2, timeout=8.)
                self.assertAlmostEqual(resumed.pose[0], x, delta=.06)
                new = Path(tmp) / "fresh" / "map"
                resumed.save(new)
                self.assertGreater(new.with_suffix(".data").stat().st_size, len(original))
                self.assertEqual(prefix.with_suffix(".data").read_bytes(), original)
            timer.cancel()
            with self.assertRaisesRegex(RuntimeError, "同步点云"):
                spin_until(lambda: False)
        self.assertIsNotNone(slam._process.poll())
