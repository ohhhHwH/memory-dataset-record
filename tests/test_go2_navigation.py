"""Motion, planning and recording invariants without a robot or ROS installation."""
from collections import deque
from copy import deepcopy
from importlib.util import find_spec
import math
import socket
import struct
import subprocess
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from scripts.go2.control.guard import Obstructed, Pose
from scripts.go2.control.tracking import TrackingDriver, TrackingStream
from scripts.go2.explore import launch, mission, nav2
from scripts.validate_go2_dataset import _explore_motion, _navigation_poses, _navigation_summary


def twist(v, w, lateral=0.):
    return NS(linear=NS(x=v, y=lateral, z=0.), angular=NS(x=0., y=0., z=w))


class Bridge(unittest.TestCase):
    def test_probe_and_replan_use_the_same_fallback(self):
        from pathlib import Path
        from xml.etree import ElementTree
        import yaml

        folder = Path(nav2.__file__).parent
        config = yaml.safe_load(nav2.parameters(folder, "/test", .25))
        planners = config["/test"]["planner_server"]["ros__parameters"]
        tree = ElementTree.parse(folder / "navigate.xml")
        ids = [n.attrib["planner_id"] for n in tree.findall(".//Fallback/ComputePathToPose")]
        self.assertEqual(ids, planners["planner_plugins"])
        self.assertEqual(planners[ids[1]]["plugin"], "nav2_smac_planner/SmacPlanner2D")
        nav = nav2.Navigator(NS(), None, [], "/test")
        nav.planner = Mock()
        for results in ([3.], [math.inf, 4.5], [math.inf, math.inf], [None]):
            nav._probe = Mock(side_effect=results)
            self.assertEqual(nav.path_length([1., 0., 0.]), results[-1])
            self.assertEqual([c.args[1] for c in nav._probe.call_args_list], ids[:len(results)])

    def test_speed_request_reaches_controller_and_ramp_without_raising_low_limits(self):
        from pathlib import Path
        import yaml

        folder = Path(nav2.__file__).parent
        for v in (.25, .18, .075):
            params = yaml.safe_load(nav2.parameters(folder, "/go2", v))
            follow = params["/go2"]["controller_server"]["ros__parameters"]["FollowPath"]
            self.assertEqual(follow["desired_linear_vel"], v)
            self.assertLessEqual(follow["min_approach_linear_velocity"], v)
            self.assertLessEqual(follow["regulated_linear_scaling_min_speed"], v)
            self.assertAlmostEqual(nav2.velocity(twist(.25, 0.), v)[0], v)
        cmd = (.25, .4)
        actual = (0., 0.)
        for i in range(20):
            new = nav2.ramp(cmd, actual, .05)
            self.assertLessEqual(new[0]-actual[0], .015001)
            self.assertLessEqual(new[1]-actual[1], .040001)
            self.assertAlmostEqual(new[1]/new[0], 1.6)
            actual = new
        self.assertEqual(actual, cmd)
        self.assertEqual(nav2.ramp((0., 0.), actual, .05), (0., 0.))
        self.assertEqual(mission.goal_budget({"reason": "frontier", "path_m": 10.}, (0., 0.)), 70.)

    @unittest.skipUnless(find_spec("action_msgs"), "needs ROS action types")
    def test_nav_recovery_silence_keeps_only_a_stopped_stream(self):
        from action_msgs.msg import GoalStatus
        for moving in (False, True):
            nav = nav2.Navigator(NS(), None, [], "/test")
            nav.publisher_id = lambda: nav.publisher
            result, stream = Mock(), Mock()
            result.result.return_value.status = GoalStatus.STATUS_SUCCEEDED
            result.done.side_effect = lambda: index == 6
            stream.send.side_effect = lambda v, w: (v, w)
            index = 0
            def tick():
                nonlocal index
                index += 1
                if index in (1, 5):
                    nav.receive(twist(.1 if moving or index == 5 else 0., 0.))
            nav.tick = tick
            with patch.object(nav2.time, "monotonic", side_effect=lambda: index*.10):
                if moving:
                    outcome, detail = nav._follow(stream, result, 10., [0., 0., 0.])
                    self.assertEqual(outcome, "relocalized")
                    self.assertIn("速度接收超时", detail)
                    stream.send.assert_called_once()
                else:
                    self.assertEqual(nav._follow(stream, result, 10., [0., 0., 0.])[0], "reached")
                    calls = stream.send.call_args_list
                    self.assertEqual(len(calls), 5)
                    self.assertTrue(all(c.args == (0., 0.) for c in calls[:-1]))
                    self.assertAlmostEqual(calls[-1].args[0], .015)
                    self.assertEqual(nav.trace[-1]["nav2"], (.1, 0.))
                    self.assertAlmostEqual(nav.trace[-1]["worker"][0], .015)
                    self.assertIsNone(nav.trace[1]["nav2"])

    @unittest.skipUnless(find_spec("action_msgs"), "needs ROS action types")
    def test_missing_coverage_during_nav_silence_only_blocks_one_leg(self):
        from scripts.go2.control.guard import Unobserved

        nav = nav2.Navigator(NS(slam=NS()), None, [], "/test")
        nav.publisher_id = lambda: nav.publisher
        stream, result = Mock(), Mock()
        stream.send.side_effect = [(0., 0.), Unobserved("no ray")]
        result.done.return_value = False
        def receive_once():
            nav.receive(twist(.1, 0.))
            nav.tick = lambda: None
        nav.tick = receive_once
        with patch.object(nav2.time, "monotonic", side_effect=[0., .1, .1, .2]):
            self.assertEqual(nav._follow(stream, result, 10., [0., 0., 0.]), ("blocked", "no ray"))
        stream.send.assert_called_with(0., 0.)
        self.assertEqual(nav.trace[0]["worker"], (0., 0.))
        self.assertIsNone(nav.trace[-1]["worker"])
        self.assertEqual(nav.trace[-1]["error"], "no ray")

    def test_missing_ray_holds_stop_until_confirmed_and_rechecks_current_command(self):
        s, rt, channel = Mock(), Mock(), Mock()
        m = s.m
        m.pose = Pose(0., 0., 0., 0., 0.)
        m.stop_count, m.tracking, m.writers.return_value = 1, deque(), {42}
        m.ranges.return_value = {"forward": 2.}
        stream = TrackingStream(rt, s, channel, {42})
        stream.send(.1, 0.)
        m.tracking.clear()
        m.ranges.return_value["forward"] = math.inf
        self.assertEqual(stream.send(.1, 0.), (0., 0.))
        self.assertEqual(stream.stops, 2)
        m.ranges.return_value["forward"] = 2.
        m.stopped.return_value = True
        self.assertEqual(stream.send(.1, 0.), (0., 0.))  # StopMove still outstanding
        m.stop_count += 1
        m.stopped.return_value = False
        self.assertEqual(stream.send(.1, 0.), (0., 0.))
        m.stopped.return_value = True
        self.assertEqual(stream.send(.09, .02), (.09, .02))
        self.assertEqual(stream.commands, 2)
        self.assertEqual(stream.coverage_stops, 1)
        for call in channel.send.call_args_list[1:-1]:
            self.assertEqual(struct.unpack("=Qff", call.args[0])[1:], (0., 0.))
        m.ranges.return_value["forward"] = math.inf
        stream.send(.1, 0.)
        stream.waiting_since -= 2.
        with self.assertRaisesRegex(Obstructed, "未恢复"):
            stream.send(.1, 0.)

    def test_stale_slam_waits_only_when_disarmed_and_requires_new_grid(self):
        from scripts.go2.explore.worker import Runtime
        from scripts.go2.explore.slam import StaleMap
        import os
        rt = Runtime(NS(parent=os.getppid(), steps=-1, confirm_clear=True), Mock(), Mock(), Mock())
        rt.session = "recording"
        rt._spin = Mock()
        rt.tracking_active = True
        rt.slam.check.side_effect = StaleMap("lost")
        with self.assertRaises(StaleMap):
            rt.check()
        rt._spin.assert_not_called()
        rt.tracking_active = False
        rt.slam.check.side_effect = [StaleMap("lost"), StaleMap("lost"), None, None]
        rt.slam.updated_since.side_effect = [False, True]
        rt.check()
        self.assertEqual(rt.map_recoveries, 1)
        self.assertEqual(rt._spin.call_count, 3)
        rt.slam.check_motion_ready.assert_called_once()
        rt.slam.check.side_effect = RuntimeError("SLAM 已退出")
        with self.assertRaisesRegex(RuntimeError, "SLAM 已退出"):
            rt.check()
        self.assertEqual(rt._spin.call_count, 3)

    def test_stationary_recovery_does_not_ignore_cancel_or_permanent_loss(self):
        from scripts.go2.explore.worker import Runtime
        from scripts.go2.explore.slam import StaleMap
        import os
        rt = Runtime(NS(parent=os.getppid(), steps=-1, confirm_clear=True), Mock(), Mock(), Mock())
        rt.session, rt._spin = "recording", Mock()
        rt.slam.check.side_effect = StaleMap("lost")
        with patch("scripts.go2.explore.worker.time.monotonic", side_effect=[0., 0., 4.1]), \
                self.assertRaisesRegex(StaleMap, "未恢复"):
            rt.check()
        rt._spin.side_effect = rt.cancel
        with self.assertRaisesRegex(RuntimeError, "取消"):
            rt.check()
        self.assertEqual(rt.map_recoveries, 0)

    def test_sdk_shutdown_keeps_sensor_executor_running_and_checks_stop(self):
        for receipt, cancelled in ((b"STOPPED\n", False), (b"", False), (b"STOPPED\n", True)):
            with self.subTest(receipt=receipt, cancelled=cancelled):
                session, proc = Mock(), Mock()
                proc.poll.side_effect = [None, None, 0]
                proc.communicate.return_value = (receipt, None)
                session.m.stopped.side_effect = [False, True, True]
                driver = TrackingDriver(None, session)
                if cancelled:
                    session.spin.side_effect = [RuntimeError("取消"), None, None]
                if not receipt or cancelled:
                    with self.assertRaisesRegex(RuntimeError, "取消" if cancelled else "停车"):
                        driver._finish_stop(proc)
                else:
                    driver._finish_stop(proc)
                self.assertEqual(session.spin.call_count, 3)
                proc.communicate.assert_called_once()
                session.tick.assert_not_called()

    def test_unresponsive_sdk_is_terminated_after_stop_timeout(self):
        session, proc = Mock(), Mock()
        proc.poll.return_value = None
        proc.communicate.side_effect = proc.wait.side_effect = subprocess.TimeoutExpired("sdk", 3.)
        with patch("scripts.go2.control.tracking.time.monotonic", side_effect=[0., 3.1, 3.1]), \
                self.assertRaisesRegex(RuntimeError, "未确认停车"):
            TrackingDriver(None, session)._finish_stop(proc)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()

    def test_stop_receipt_does_not_hide_avoidance_restore_failure(self):
        session, proc = Mock(), Mock()
        proc.poll.return_value = 1
        proc.communicate.return_value = (b"AVOID_RESTORE_FAILED\nSTOPPED\n", None)
        session.m.stopped.return_value = True
        with self.assertRaisesRegex(RuntimeError, "未确认 GO2 板载避障恢复"):
            TrackingDriver(None, session)._finish_stop(proc)

    def test_old_worker_stop_during_nav2_setup_is_not_lost(self):
        from scripts.go2.control.session import Session
        session, proc = Session(Mock(), Mock(), None, None, "test"), Mock()
        session.tick = Mock()
        session.m.stopped.return_value = True
        proc.poll.return_value = 1
        proc.stdout.readline.return_value = b"STOPPED\n"
        proc.communicate.return_value = (b"", None)
        with patch("scripts.go2.control.session.select.select", return_value=([proc.stdout], [], [])):
            with self.assertRaisesRegex(RuntimeError, "go2_move.sh build"):
                session.wait_reply(proc, None, b"AVOID_OFF", 1.5)
        TrackingDriver(None, session)._finish_stop(proc)

    def test_planning_pause_requires_fresh_standstill_and_unchanged_writers(self):
        session = Mock()
        session.m.writers.return_value = session.baseline = {1}
        session.m.stopped.side_effect = [False, False, True]
        driver = TrackingDriver(None, session)
        driver._wait_stopped()
        self.assertEqual(session.tick.call_count, 2)
        session.m.stopped.side_effect = [False, True]
        session.m.writers.side_effect = [{1}, {2}]
        with self.assertRaisesRegex(RuntimeError, "发布者变化"):
            driver._wait_stopped()
        session.m.writers.side_effect = None
        session.m.stopped.side_effect = [False]
        with patch("scripts.go2.control.tracking.time.monotonic", side_effect=[0., 2.1]), \
                self.assertRaisesRegex(RuntimeError, "连续静止"):
            driver._wait_stopped()

    def test_pivot_starts_from_rest_without_exceeding_nav2_or_delaying_a_stop(self):
        w = 0.
        for i in range(1, 9):
            v, w = nav2.pivot_command((0., -.22), w, .05)
            self.assertEqual(v, 0.)
            self.assertAlmostEqual(w, -min(i*.04, .22))
        self.assertAlmostEqual(nav2.pivot_command((0., .22), w, .15)[1], .04)
        self.assertAlmostEqual(nav2.pivot_command((0., -.22), -.04, .01)[1], -.048)
        for command in ((.08, .15), (0., 0.), (0., -.008)):
            self.assertEqual(nav2.pivot_command(command, w, .05), command)

    def test_pose_jitter_does_not_starve_nav2_and_corrections_replan(self):
        from scripts.go2.explore.worker import Runtime
        import time

        slam = NS(pose=(.016, 0., .03), _near=[], tracking=True, _correction_fault=None)
        rt = Runtime(None, None, slam, None)
        rt.tick = lambda: slam._near.append((time.monotonic(), {}))
        rt.refresh = Mock()
        self.assertFalse(rt.review_motion((0., 0., 0.)))
        self.assertTrue(rt.review_motion((.5, 0., 0.)))
        slam._correction_fault = "map correction"
        self.assertTrue(rt.review_motion(slam.pose))
        rt.refresh.assert_called_once()

    def test_planning_scan_gap_discards_goal_and_waits_instead_of_aborting(self):
        from scripts.go2.explore.worker import Runtime
        slam = NS(pose=(0., 0., 0.), _near=[], tracking=True)
        rt = Runtime(None, None, slam, None)
        rt._recover_map = Mock()
        with patch("scripts.go2.explore.worker.time.monotonic", side_effect=[0., .65]):
            self.assertTrue(rt.review_motion(slam.pose))
        rt._recover_map.assert_called_once()

    def test_preserves_curvature_and_refuses_unsafe_velocity(self):
        self.assertEqual(nav2.velocity(twist(.25, -.5)), (.2, -.4))
        for command in (twist(-.01, 0.), twist(.251, 0.), twist(.1, math.nan),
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
            stream.send(0., .1)
            self.assertTrue(b.recv(16))
            m.tracking.clear()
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

    def test_sustained_low_command_with_no_translation_returns_to_planner(self):
        session = Mock()
        session.m.pose = Pose(0., 0., 0., 0., 0.)
        stream = TrackingStream(None, session, None, None)
        stream.v, stream.w = .07, -.111
        with self.assertRaisesRegex(Obstructed, "未起步"):
            for _ in range(60):
                stream.check_progress(Pose(.00025, 0., 0., 0., 0.), stream.last+.05)
        stream = TrackingStream(None, session, None, None)
        stream.v = .07
        for i in range(100):
            stream.check_progress(Pose(.002*i, 0., 0., .04, 0.), stream.last+.05)
        stream = TrackingStream(None, session, None, None)
        stream.v = .10
        with self.assertRaisesRegex(Obstructed, "未起步"):
            for _ in range(50):
                stream.check_progress(Pose(.014, 0., 0., 0., 0.), stream.last+.05)

    @unittest.skipUnless(find_spec("numpy"), "requires numpy")
    def test_turn_direction_and_reprojection_on_both_live_guards(self):
        import time
        from scripts.go2.control.state import Monitor
        from scripts.go2.explore.slam import Slam
        rear = (-.16641384, -.3721634)  # field session 005, right rear
        origin = Pose(0., 0., 0., 0., 0.)
        distance = math.hypot(*rear)
        ranges = {"turn-right": distance, "turn-left": distance}
        m = Monitor.__new__(Monitor)
        slam = Slam(None, "/go2_init_turn", tracking=True)
        for points, pose, right_clear in (
                ([rear], origin, True),
                ([rear, (.36, .3)], origin, False),
                ([rear], Pose(0., -.05, 0., 0., 0.), False),
                ([], origin, False)):
            t = time.monotonic()
            m.pose = slam._odom = pose
            m.clouds = [(t, ranges, origin, points)]*2
            slam._near = [(t, ranges)]*2
            slam._recent = [(t, origin, None, points)]*2
            for guard in (lambda a: m.ranges(pivot=a), slam.check_clearance):
                with self.assertRaises(Obstructed):
                    guard("turn-left")
                if right_clear:
                    guard("turn-right")
                else:
                    with self.assertRaises(Obstructed):
                        guard("turn-right")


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
        self.assertEqual(second["reason"], "unreachable")

    def test_blind_rear_departure_then_check_for_actual_obstacles(self):
        self.data[:, :40] = -1
        first = self.decide()
        self.assertEqual(first["reason"], "frontier")
        self.assertIsNotNone(first["frontier"])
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
    def test_stationary_move_requests_do_not_count_as_travel(self):
        # Reproduce the sustained Move stream and millimetre odometry drift
        # observed on the board. Even a single outlier is not sustained travel.
        leg = dict(event="navigation_leg", move_seen=True, step=1, attempt=1,
                   start_ns=1, stop_ns=8, commands=192, outcome="aborted",
                   delta_xy_m_yaw_rad=[.005, 0., .018])
        ledger = [dict(reason="frontier", event="frontier_plan"), leg]
        def measure(xs):
            return _explore_motion(ledger, [dict(t=i+1, x=x, y=0., qx=0., qy=0., qz=0., qw=1.)
                                             for i, x in enumerate(xs)])
        records = measure([0., .004, .0103, .05, .005])
        result = dict(status="BLOCKED", reason="unreachable", goals_reached=0)
        self.assertEqual(_navigation_summary(result, records), dict(
            commanded_legs=1, translation_legs=0, verified_frontiers=0, complete=False))
        result.update(status="PASS", reason="visited", goals_reached=1)
        self.assertFalse(_navigation_summary(result, records)["complete"])
        leg["delta_xy_m_yaw_rad"] = [.08, 0., 0.]
        xs = [0., .01, .04, .06, .08]
        self.assertFalse(_navigation_summary(result, measure(xs))["complete"])
        leg["outcome"] = "reached"
        self.assertTrue(_navigation_summary(result, measure(xs))["complete"])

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
        self.nav.path_length.return_value = None
        from scripts.go2.explore.vendor.controller import ExploreController
        self.rt.search = ExploreController(strategy="frontier_greedy", robot_radius_m=.30, mrtsp={})
        self.rt.review_motion.return_value = False
        self.nav.navigate.side_effect = self.navigate
        self.nav.spinner.navigate.side_effect = self.navigate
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
        def choose(slam, visited, navigation, failed, **kwargs):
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

    def test_initial_sweep_precedes_a_valid_frontier_and_replans_after_a_block(self):
        self.rt.args.initial_sweep = True
        summary = self.execute()
        plans = [event for event in self.events if event["event"] == "frontier_plan"]
        self.assertTrue(plans[0]["initial_sweep"])
        self.assertEqual(plans[0]["navigation_action"], "Spin")
        self.nav.spinner.navigate.assert_called_once()
        self.assertEqual(plans[0]["reason"], "sweep")
        self.assertEqual(plans[0]["goal"], [0., 0.])
        self.assertAlmostEqual(plans[0]["goal_yaw"], math.pi/2)
        self.assertEqual(plans[1]["reason"], "frontier")
        self.assertEqual((summary["attempts"], summary["goals_reached"]), (3, 1))

    def test_initial_sweep_cannot_enable_motion(self):
        for all_goals, confirm in ((False, True), (True, False)):
            with self.assertRaisesRegex(ValueError, "initial-sweep"):
                launch.check_options(NS(initial_sweep=True, explore_all=all_goals, confirm_clear=confirm))

    def test_four_quarters_replan_and_verify_angular_motion_in_bag(self):
        sweep = dict(action="navigate", reason="sweep", goal=[0., 0.], goal_yaw=math.pi/2,
                     frontier=None, area_m2=10., frontiers=1)
        done = dict(action=None, reason="scan_exhausted", area_m2=10., frontiers=1)
        rows = []

        def navigate(goal, driver, timeout):
            self.assertEqual(timeout, 15.)
            stamp = self.events[-1]["timestamp_ns"]+10
            initial = self.rt.slam.pose[2]
            for i in range(3):
                angle = initial+i*math.pi/4
                rows.append(dict(t=stamp+10*i, x=0., y=0., qx=0., qy=0.,
                                 qz=math.sin(angle/2), qw=math.cos(angle/2)))
            self.rt.slam.pose = goal
            return dict(start_ns=stamp, stop_ns=stamp+50, stopped=True, sdk_stop_ack=True, sdk_exit=0,
                        commands=150, move_seen=True, outcome="reached", delta_xy_m_yaw_rad=[0., 0., math.pi/2])

        self.nav.spinner.navigate.side_effect = navigate
        with patch.object(mission, "decision", side_effect=[sweep, done]):
            mission.navigate_frontiers(self.rt, self.nav, self.driver)
        result = launch.result(self.events, self.meta, -1)
        self.assertEqual((result["status"], result["steps"], result["goals_reached"]), ("BLOCKED", 4, 0))
        self.assertEqual(len(_explore_motion(self.events, rows)), 4)
        self.events[2]["delta_xy_m_yaw_rad"][2] *= -1
        with self.assertRaises(ValueError):
            launch.result(self.events, self.meta, -1)
        with self.assertRaises(ValueError):
            _explore_motion(self.events, rows)
