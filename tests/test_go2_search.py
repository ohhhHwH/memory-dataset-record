"""Cross-check the Robonix policy, live observations and motion evidence."""
from array import array
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
import json
import math
import socket
import struct
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from scripts.go2.control.guard import Pose, check_arc, Obstructed
from scripts.go2.control.self_filter import LegFilter
from scripts.go2.explore.fusion import Mid360, calibration, merge_clearance
from scripts.go2.explore.mission import _plan, goal_budget
from scripts.go2.explore.nav2 import Navigator
from scripts.go2.explore.slam import BEAMS, Slam, cover, _deskew

if find_spec("numpy"):
    import numpy as np
    from scripts.go2.explore.planner import sweep_clear, turn_touches_obstacle
    from scripts.go2.explore.search import Search, XY_GOAL_TOLERANCE_M
    from scripts.go2.explore.vendor.frontier import GridView


def grid(data, x=-2., y=-3., res=.05):
    origin = NS(position=NS(x=x, y=y), orientation=NS(x=0., y=0., z=0., w=1.))
    return NS(header=NS(frame_id="map"), data=array("b", data.tobytes()),
              info=NS(width=data.shape[1], height=data.shape[0], origin=origin, resolution=res))


@unittest.skipUnless(find_spec("numpy"), "requires numpy")
class Policy(unittest.TestCase):
    def setUp(self):
        self.data = np.zeros((120, 280), np.int8)
        self.data[:, 120:] = -1
        self.map = GridView(self.data, .05, -2., -3., 280, 120)
        self.pose = (0., 0., 0.)

    def test_prefer_translation_to_turning_inside_nav2_arrival_radius(self):
        import yaml
        from scripts.go2.explore import nav2
        params = yaml.safe_load(Path(nav2.__file__).with_suffix(".yaml").read_text())
        arrival = params["__NS__"]["controller_server"]["ros__parameters"]["arrival"]
        self.assertEqual(XY_GOAL_TOLERANCE_M, arrival["xy_goal_tolerance"])
        self.data[:, :31] = -1
        search = Search()
        choice = search.choose(self.map, self.pose)
        view = search._observe(self.map, self.pose, None)
        original = search._next_step(view).target
        self.assertLess(math.dist(view.pose, original.drive_to), XY_GOAL_TOLERANCE_M)
        self.assertGreater(choice["goal"][0], 3.)
        self.assertEqual(search.failed + search.reached + search.close_visits, [])
        self.data[:, 120:] = 0
        self.assertEqual(search.choose(self.map, self.pose)["goal"], list(original.drive_to))

    def test_path_probe_skips_an_unroutable_frontier_without_spending_a_drive_attempt(self):
        self.data[:, :12] = -1
        search = Search()
        rt = NS(search=search, slam=NS(grid=grid(self.data), pose=self.pose))
        first = search.choose(self.map, self.pose)
        nav = Mock()
        nav.tick.side_effect = lambda: time.sleep(.001)
        nav.fresh_costmap.return_value = None
        nav.path_length.side_effect = [math.inf, 4.1]
        nav.turn_blocked.return_value = False
        with ThreadPoolExecutor(max_workers=1) as pool:
            chosen, _ = _plan(rt, nav, pool)
        self.assertEqual(chosen["selection_strategy"], "mrtsp")
        self.assertEqual(chosen["deferred_paths"], 1)
        self.assertEqual(chosen["path_m"], 4.1)
        self.assertNotEqual(first["goal"], chosen["goal"])
        self.assertEqual(search.failed + search.reached + search.close_visits, [])
        self.assertEqual(search.choose(self.map, self.pose), first)
        nav.navigate.assert_not_called()

    def test_alignment_uses_swept_corner_and_initial_path_heading(self):
        self.data[70, 40] = 100
        turn = [(0., -.47), (2., 0.)]
        straight = [(.47, 0.), (0., -2.)]
        self.assertTrue(turn_touches_obstacle(grid(self.data), self.pose, turn, .45, .24))
        self.assertFalse(turn_touches_obstacle(grid(self.data), self.pose, straight, .45, .24))
        self.data[70, 40] = -1
        self.assertFalse(turn_touches_obstacle(grid(self.data), self.pose, turn, .45, .24))

    def test_tight_turn_prefers_an_alternative_but_keeps_the_only_route(self):
        self.data[:, :12] = -1
        for alternative in (math.inf, 4.1):
            search = Search()
            rt = NS(search=search, slam=NS(grid=grid(self.data), pose=self.pose))
            first = search.choose(self.map, self.pose)
            nav = Mock()
            nav.tick.side_effect = lambda: time.sleep(.001)
            nav.fresh_costmap.return_value = None
            nav.path_length.side_effect = lambda goal: 3. if goal[:2] == first["goal"] else alternative
            nav.turn_blocked.side_effect = [True, False]
            with ThreadPoolExecutor(max_workers=1) as pool:
                chosen, _ = _plan(rt, nav, pool)
            self.assertEqual(chosen["goal"] == first["goal"], math.isinf(alternative))
            self.assertEqual(chosen["deferred_turns"], int(math.isfinite(alternative)))
            self.assertFalse(search.failed or search.reached)
            nav.navigate.assert_not_called()

    def test_probe_alone_cannot_block_the_only_frontier(self):
        search = Search()
        rt = NS(search=search, slam=NS(grid=grid(self.data), pose=self.pose))
        first = search.choose(self.map, self.pose)
        nav = Mock()
        nav.tick.side_effect = lambda: time.sleep(.001)
        nav.fresh_costmap.return_value = None
        nav.path_length.return_value = math.inf
        with ThreadPoolExecutor(max_workers=1) as pool:
            chosen, _ = _plan(rt, nav, pool)
        self.assertEqual(chosen["goal"], first["goal"])
        self.assertFalse(search.failed)

    def test_both_strategies_global_then_second_look(self):
        self.data[:, 120:210] = 0
        for strategy in ("frontier_greedy", "mrtsp"):
            search = Search(strategy)
            first = search.choose(self.map, self.pose)
            self.assertEqual(first["phase"], "global")
            self.assertGreater(first["goal"][0], 6.)
            json.dumps(first, allow_nan=False)
            if strategy == "mrtsp":
                self.assertGreater(first["path_m"], 6.)
            search.record(first, True)
            second = search.choose(self.map, self.pose)
            self.assertEqual(second["phase"], "close")
            self.assertGreater(second["goal"][0], first["goal"][0])
            search.record(second, True)
            self.assertEqual(search.choose(self.map, self.pose)["reason"], "visited")
        self.assertGreater(goal_budget(dict(goal=[50., 0.], reason="frontier"), self.pose), 180.)

    def test_trajectory_survives_grid_resize_without_changing_map(self):
        search = Search()
        self.data[58:62, 36:44] = -1
        old = self.data.copy()
        for x in np.arange(0., 3., .04):
            search.track((x, 0., 0.))
        search.choose(self.map, self.pose)
        self.assertTrue(np.array_equal(old, self.data))
        for g in (self.map, GridView(old, .10, -1., -2., 280, 120)):
            self.assertIn(g.world_to_cell(2., .12), search.visited_cells(g))
        self.data[60, 40] = 100
        self.assertEqual(search.choose(self.map, self.pose)["reason"], "unsafe_start")

    def test_new_lethal_cells_change_goal_then_expire(self):
        search = Search()
        nav = Navigator(None, None, [], "")
        first = search.choose(self.map, self.pose)
        x, y = self.map.world_to_cell(*first["goal"])
        costs = np.zeros_like(self.data)
        costs[y, x] = 100
        nav.receive_costmap(grid(costs))
        self.assertTrue(nav.lethal(first["goal"]))
        changed = search.choose(self.map, self.pose, nav.fresh_costmap())
        self.assertNotEqual(first["goal"], changed["goal"])
        self.assertEqual(self.data[y, x], 0)
        nav.costmap = time.monotonic()-6., nav.costmap[1]
        self.assertIsNone(nav.fresh_costmap())
        self.assertFalse(nav.lethal(first["goal"]))

    def test_progress_and_sweep_recovery(self):
        search = Search()
        with patch("scripts.go2.explore.vendor.strategies.pick", return_value=None):
            self.assertEqual(search.choose(self.map, self.pose)["reason"], "sweep")
            search.empty_sweeps = 2
            self.assertEqual(search.choose(self.map, self.pose)["reason"], "scan_exhausted")
        search.progress_time -= 181.
        self.assertEqual(search.choose(self.map, self.pose)["reason"], "no_progress")
        self.data[:, 120:140] = 0
        self.assertEqual(search.choose(self.map, self.pose)["reason"], "frontier")

    def test_origin_confirmation_covers_only_original_pivot_and_never_a_hit(self):
        self.data[:, :40] = -1
        for yaw in np.linspace(-math.pi, math.pi, 90):
            self.assertTrue(sweep_clear(grid(self.data), (0., 0., yaw), 0., .22, confirmed_origin=self.pose))
            for w in (-.22, .22):
                self.assertTrue(sweep_clear(grid(self.data), (-.03, -.005, yaw), 0., w,
                                            confirmed_origin=self.pose))
        self.assertFalse(sweep_clear(grid(self.data), (-.12, 0., 0.), 0., .22, confirmed_origin=self.pose))
        self.assertFalse(sweep_clear(grid(self.data), (-1., 0., 0.), 0., .22, confirmed_origin=self.pose))
        self.data[61, 34] = 100
        self.assertFalse(sweep_clear(grid(self.data), self.pose, 0., .22, confirmed_origin=self.pose,
                                     observed=lambda *_: True))

    def test_only_fresh_rays_crossing_unknown_cells_count(self):
        slam = Slam(None, "/go2_init_sweep", tracking=True)
        slam._odom = Pose(0., 0., 0., 0., 0.)
        rays = np.full(BEAMS, np.inf)
        stamp = time.monotonic()
        self.data[60, 50] = -1
        def clear():
            return sweep_clear(grid(self.data), self.pose, .1, 0., observed=slam._observed)
        slam._recent.append((stamp, slam._odom, rays, []))
        self.assertFalse(clear())
        rays[:] = .20
        self.assertFalse(clear())
        rays[:] = 3.
        self.assertTrue(clear())
        self.data[60, 50] = 100
        self.assertFalse(clear())
        self.data[60, 50] = -1
        slam._recent[0] = (stamp-1., slam._odom, rays, [])
        self.assertFalse(clear())

    def test_unknown_padding_does_not_translate_observations(self):
        old = grid(np.array([[0, 100], [-1, 0]], np.int8), .25, -.25, .25)
        padded = cover(old, (-.5, -.5, .5, .5))
        self.assertEqual((padded.info.width, padded.info.height), (5, 4))
        self.assertEqual(padded.info.origin.position.x, -.5)
        self.assertEqual(padded.data[9], 100)
        self.assertEqual(padded.data.count(-1), 17)
        self.assertEqual(len(old.data), 4)


@unittest.skipUnless(find_spec("numpy"), "requires numpy")
class MappingInputs(unittest.TestCase):
    def test_deskew_to_odometry_stamp_and_keep_raw(self):
        raw = np.array([[1., 0., 0., 0.], [1., 0., 0., .06]], np.float32)
        msg = NS(data=raw.tobytes(), width=2, point_step=16, fields=[NS(name="time", datatype=7, offset=12)])
        twist = NS(linear=NS(x=.1, y=0.), angular=NS(z=0.))
        out = _deskew(msg, raw[:, :3], twist, -.01)
        np.testing.assert_allclose(out[:, 0], [.999, 1.005], atol=1e-6)
        self.assertEqual(raw[1, 0], 1.)
        twist.linear.x, twist.angular.z = 0., .25
        out = _deskew(msg, raw[:, :3], twist, 0.)
        self.assertAlmostEqual(out[1, 1], math.sin(.015))
        msg.fields = []
        np.testing.assert_array_equal(_deskew(msg, raw[:, :3], twist, 0.), raw[:, :3])

    def test_motion_merge_reprojects_and_does_not_smear_current_beams(self):
        slam = Slam(None, "/go2_init_test", tracking=True)
        old = [2.]*BEAMS
        new = [math.inf]*BEAMS
        new[30] = .5
        slam._keyframe_ranges(0, Pose(0., 0., 0., .1, 0.), old)
        merged = slam._keyframe_ranges(100_000_000, Pose(.01, 0., 0., .1, 0.), new)
        self.assertAlmostEqual(merged[360], 1.99, places=5)
        self.assertTrue(math.isinf(new[360]))
        self.assertEqual(merged[30], .5)
        self.assertEqual(slam._keyframe_ranges(500_000_000, Pose(.05, 0., 0., .1, 0.), new), new)

    def test_calibration_udp_and_near_body_points(self):
        from scripts.mid360 import PACKET_HEADER
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "lidar.yaml"
            config = dict(source_frame="mid", translation_xyz_m=[.1, 0, 0], rotation_xyzw=[0, 0, 0, 1])
            path.write_text(json.dumps(config))
            sensor = Mid360(calibration(path))
            path.write_text(json.dumps(dict(config, rotation_xyzw=[0]*4)))
            with self.assertRaises(ValueError):
                calibration(path)
        tx, rx = socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM)
        with tx, rx:
            rx.setblocking(False)
            sensor.channel = rx
            payload = b"".join(struct.pack("<iiiBB", x, 0, 0, 5, 0) for x in (0, 100, 550))
            packet = PACKET_HEADER.pack(0, len(payload)+PACKET_HEADER.size, 0, 3, 0, 0, 1, 0, 0, 1)+payload
            tx.send(struct.pack("<Q", 1)+packet)
            self.assertIsNone(sensor.observations(LegFilter(), 1_000_000_000))
            tx.send(struct.pack("<Q", 1_000_000_000)+packet)
            xyz = sensor.observations(LegFilter(), 1_000_000_001)
            np.testing.assert_allclose(xyz, [[.65, 0., 0.]], atol=1e-6)
            near = dict.fromkeys(("forward", "left", "right", "backward", "turn-left", "turn-right"), math.inf)
            merge_clearance(near, xyz)
            self.assertAlmostEqual(near["forward"], .65, places=5)

    def test_steering_between_door_posts_and_obstacle_on_arc(self):
        check_arc([(.03, .5), (.03, -.5)], .1, .015)
        with self.assertRaises(Obstructed):
            check_arc([(.49, .37)], .1, .22)
