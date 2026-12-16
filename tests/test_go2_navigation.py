"""Motion, planning and recording invariants without a robot or ROS installation."""
from collections import deque
from copy import deepcopy
from importlib.util import find_spec
import math
import socket
import struct
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from scripts.go2.control.guard import Obstructed, Pose
from scripts.go2.control.tracking import TrackingStream
from scripts.go2.explore import launch, mission, nav2
from scripts.validate_go2_dataset import _explore_motion, _navigation_poses


def twist(v, w, lateral=0.):
    return NS(linear=NS(x=v, y=lateral, z=0.), angular=NS(x=0., y=0., z=w))


class Bridge(unittest.TestCase):
    def test_preserves_curvature_and_refuses_unsafe_velocity(self):
        self.assertEqual(nav2.velocity(twist(.10, -.5)), (.05, -.25))
        for command in (twist(-.01, 0.), twist(.13, 0.), twist(.1, math.nan),
                        twist(.10, 0., .001), twist(0., math.inf)):
            with self.assertRaises(RuntimeError):
                nav2.velocity(command)

    def test_send_uses_live_feedback_and_does_not_repeat_on_veto(self):
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        with a, b:
            session, rt = Mock(), Mock()
            m = session.m
            m.pose = Pose(0., 0., 0., 0., 0.)
            m.low.bms_state.soc = 80
            m.tracking, m.stop_count, m.writers.return_value = deque(), 1, {42}
            m.ranges.return_value = {"forward": 2., "turn-left": 1.}
            stream = TrackingStream(rt, session, a, {42})
            stream.send(.1, .2)
            _, v, w = struct.unpack("=Qff", b.recv(16))
            self.assertAlmostEqual(v, .1)
            self.assertAlmostEqual(w, .2)
            rt.slam.check_sweep.assert_called_once_with(.1, .2)
            self.assertEqual(m.tracking.popleft()[1], (.1, 0., .2))
            m.ranges.return_value["forward"] = .682
            with self.assertRaises(Obstructed):
                stream.send(.1, 0.)
            m.low.bms_state.soc = 26
            with self.assertRaises(Obstructed):
                stream.send(0., .1)
            m.stop_count += 1
            with self.assertRaises(RuntimeError):
                stream.send(0., 0.)
            b.setblocking(False)
            with self.assertRaises(BlockingIOError):
                b.recv(16)

    def test_velocity_allowed_only_during_a_goal_with_one_publisher(self):
        rt = Mock()
        rt.slam.namespace = "/private"
        one = NS(node_name="controller_server", node_namespace="/private", endpoint_gid=[1])
        rt.node.get_publishers_info_by_topic.return_value = [one]
        nav = nav2.Navigator(rt, None, [], "/private/tracking_velocity")
        nav.receive(twist(.1, 0.))
        self.assertIsNone(nav.pending)
        self.assertEqual(nav.publisher_id(), bytes([1]))
        rt.node.get_publishers_info_by_topic.return_value = [one, one]
        with self.assertRaises(RuntimeError):
            nav.publisher_id()

    def test_opposite_motion_and_pivot_drift_stop_tracking(self):
        session = Mock()
        session.m.pose = Pose(0., 0., 0., 0., 0.)
        for pose in (Pose(-.03, 0., 0., 0., 0.), Pose(0., .04, 0., 0., 0.), Pose(0., 0., -.1, 0., 0.)):
            stream = TrackingStream(None, session, None, None)
            stream.w = .20
            with self.assertRaises(RuntimeError):
                stream.check_progress(pose, stream.last+.45)


@unittest.skipUnless(find_spec("numpy"), "requires numpy")
class NavigationPlanning(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.data = np.zeros((120, 160), np.int8)
        self.data[:, 120:] = -1
        self.pose = (0., 0., 0.)

    def decide(self, **kwargs):
        from scripts.go2.explore.planner import plan
        return plan(self.data, .05, (-2, -3), self.pose, navigation=True, **kwargs)

    def clear(self, v, w):
        from scripts.go2.explore.planner import sweep_clear
        grid = NS(data=self.data.tobytes(), info=NS(resolution=.05, width=160, height=120,
                                                   origin=NS(position=NS(x=-2., y=-3.))))
        return sweep_clear(grid, self.pose, v, w)

    def test_face_frontier_and_avoid_failed_neighbourhood(self):
        first = self.decide()
        self.assertEqual(first["action"], "navigate")
        dx, dy = (a-b for a, b in zip(first["frontier"], first["goal"]))
        self.assertAlmostEqual(first["goal_yaw"], math.atan2(dy, dx))
        second = self.decide(failed=[first["frontier"]])
        self.assertGreater(math.dist(second["frontier"], first["frontier"]), 1.)

    def test_blind_rear_departure_then_check_for_actual_obstacles(self):
        self.data[:, :40] = -1
        first = self.decide()
        self.assertEqual(first["reason"], "departure")
        self.assertEqual(first["goal_yaw"], 0.)
        self.assertTrue(self.clear(.10, 0.))
        self.assertFalse(self.clear(0., .22))
        self.data[60, 38] = 100
        self.assertEqual(self.decide()["reason"], "unsafe_start")
        self.assertFalse(self.clear(.10, 0.))

    def test_new_unknown_or_occupied_ground_cannot_be_swept(self):
        for cell in (-1, 100):
            self.data[60, 50] = cell
            self.assertFalse(self.clear(.1, 0.))
            self.assertFalse(self.clear(.1, .02))


class Mission(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.meta = dict(control_exit_code=0, stop_reason="mapping_finished", motion_source="explore",
                         map_ref=dict(observed=dict(generation=2, mode="mapping", map_id="m")),
                         map_id="m", session_id="s", capture_start_ns=10, capture_end_ns=10000)
        self.rt = Mock()
        self.rt.args = NS(confirm_clear=True, observe=0)
        self.rt.slam.pose = [0., 0., 0.]
        self.rt.emit = self.emit
        self.rt.save.side_effect = lambda: self.emit("map_saved", generation=2)
        self.driver, self.nav = Mock(), Mock()
        self.driver.reserve.return_value = False
        self.nav.navigate.side_effect = self.navigate
        self.stop_ack = True

    def emit(self, event, **fields):
        self.events.append(dict(run_id="s", session_id="s", map_id="m", event=event,
                                timestamp_ns=100*(1+len(self.events)), **fields))

    def navigate(self, goal, driver, timeout):
        start = self.events[-1]["timestamp_ns"] + 10
        ok = goal[0] == 2.
        if ok:
            self.rt.slam.pose = goal
        return dict(start_ns=start, stop_ns=start+50, stopped=True, sdk_stop_ack=self.stop_ack,
                    sdk_exit=0, commands=400 if ok else 0, move_seen=ok, outcome="reached" if ok else "blocked",
                    delta_xy_m_yaw_rad=[2. if ok else 0., 0., 0.])

    def execute(self, retry=True):
        def choose(slam, visited, navigation, failed):
            self.assertTrue(navigation)
            if visited or (failed and not retry):
                return dict(action=None, reason="no_frontiers" if visited else "unreachable",
                            area_m2=12., frontiers=0 if visited else 1)
            x = 2. if failed else 4.
            return dict(action="navigate", reason="frontier", goal=[x, 0.], goal_yaw=0.,
                        frontier=[x+.8, 0.], area_m2=10., frontiers=2)
        with patch.object(mission, "decision", side_effect=choose):
            mission.navigate_frontiers(self.rt, self.nav, self.driver)
        return launch.result(self.events, self.meta, -1)

    def test_blocked_goal_then_alternative_and_independent_odom(self):
        summary = self.execute()
        self.assertEqual((summary["attempts"], summary["steps"], summary["goals_reached"]), (2, 1, 1))
        self.assertEqual(summary["status"], "PASS")
        leg = self.events[4]
        rows = [dict(t=leg["start_ns"]+i*10, x=float(i), y=0., qx=0., qy=0., qz=0., qw=1.)
                for i in range(3)]
        self.assertEqual(_explore_motion(self.events, rows)[0]["forward_m"], 2.)
        point = dict(rows[-1], t=leg["stop_ns"]+10)
        _navigation_poses(self.events, [point])
        with self.assertRaises(ValueError):
            _navigation_poses(self.events, [dict(point, x=1.)])
        with self.assertRaises(ValueError):
            _navigation_poses(self.events, [dict(point, t=leg["start_ns"])])
        rows[-1]["x"] = 0.
        with self.assertRaises(ValueError):
            _explore_motion(self.events, rows)
        for change in (dict(move_seen=False), dict(stop_ns=9999), dict(sdk_stop_ack=False),
                       dict(pose=[1., 0., 0.]), dict(delta_xy_m_yaw_rad=[0., 0., 0.])):
            events = deepcopy(self.events)
            events[4].update(change)
            with self.assertRaises(ValueError):
                launch.result(events, self.meta, -1)

    def test_no_move_does_not_become_completion(self):
        self.meta["motion_source"] = None
        result = self.execute(retry=False)
        self.assertEqual((result["status"], result["steps"], result["attempts"]), ("BLOCKED", 0, 1))
        self.events[-1].update(status="PASS")
        with self.assertRaises(ValueError):
            launch.result(self.events, self.meta, -1)

    def test_missing_stop_ack_never_retries(self):
        self.stop_ack = False
        with self.assertRaisesRegex(RuntimeError, "停车"):
            self.execute()
        self.assertEqual(self.nav.navigate.call_count, 1)
        self.rt.save.assert_not_called()
