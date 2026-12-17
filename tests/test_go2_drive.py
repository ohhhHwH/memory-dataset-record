"""Pure Python tests for the onboard motion supervisor. No ROS, DDS or SDK."""
from collections import deque
import math
import struct
import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, patch

from scripts.go2 import drive
from scripts.go2.control import session
from scripts.go2.control.guard import Pose, check_health, check_range, cloud_ranges, plan, progress
from scripts.go2.control.state import Monitor, StaleCloud, timestamp


def pose(x=0, y=0, yaw=0):
    return Pose(x, y, yaw, 0, 0)


def odom(tick, x=0):
    body = NS(position=NS(x=x, y=0), orientation=NS(x=0, y=0, z=0, w=1))
    twist = NS(linear=NS(x=0, y=0), angular=NS(z=0))
    return NS(header=NS(frame_id="odom", stamp=NS(sec=1, nanosec=tick)),
              child_frame_id="base_link", pose=NS(pose=body), twist=NS(twist=twist))


class DriveGuard(unittest.TestCase):
    def test_turn_swept_radius_and_drift(self):
        for direction in ("turn-left", "turn-right"):
            for distance in (.408, .540, .579):
                with self.assertRaises(RuntimeError):
                    check_range({direction: distance}, direction, operator_clear=True)
            check_range({direction: .58}, direction)
            with self.assertRaises(RuntimeError):
                progress(pose(), pose(x=.036), direction)

    def test_axes_and_body_frame(self):
        axes = {"forward": (1, 0, 0), "backward": (-1, 0, 0),
                "left": (0, 1, 0), "right": (0, -1, 0),
                "turn-left": (0, 0, 1), "turn-right": (0, 0, -1)}
        for action, (a, b, w) in axes.items():
            with self.subTest(action=action):
                self.assertEqual(plan(action, .1, 1)[0]["move"], [.1*a, .1*b, .1*w])
                origin = pose(yaw=math.pi/2)
                end = pose(-.08*b, .08*a, origin.yaw + .08*w)
                self.assertAlmostEqual(progress(origin, end, action), .08)
                with self.assertRaises(RuntimeError):
                    progress(end, origin, action)
        self.assertAlmostEqual(progress(pose(yaw=3.1), pose(yaw=-3.1), "turn-left"), 2*math.pi-6.2)

    def test_limits(self):
        plan("forward", .12, .8)
        plan("turn-left", .25, 1)
        for action, speed, duration in [
            ("jump", .1, 1), ("forward", .121, .2), ("left", .1, 1.01),
            ("turn-right", .251, .2), ("turn-left", .2, 1.3),
            ("backward", .05, .19), ("backward", .05, 1.51),
            ("left", 0, 1), ("forward", math.nan, .5), ("right", .1, math.inf),
        ]:
            with self.subTest(action=action, speed=speed, duration=duration), self.assertRaises(ValueError):
                plan(action, speed, duration)

    def test_blind_spot_and_obstacle(self):
        cloud = NS(header=NS(frame_id="base_link"), height=1, width=32, is_bigendian=False,
                   point_step=12, data=struct.pack("<fff", 1, 0, 0)*32,
                   fields=[NS(name=n, offset=i*4, datatype=7) for i, n in enumerate("xyz")])
        ranges = cloud_ranges(cloud)
        check_range(ranges, "forward")
        with self.assertRaises(RuntimeError):
            check_range(ranges, "backward")
        check_range(ranges, "backward", operator_clear=True)
        cloud.data = struct.pack("<fff", -.6, 0, 0)*32
        with self.assertRaises(RuntimeError):
            check_range(cloud_ranges(cloud), "backward", operator_clear=True)

    def test_distant_rays_crossing_the_forward_corridor(self):
        # None of these returns ends in the narrow strip. A centre ray
        # and both flanks traverse it up to the front clearance plane.
        def measure(*points, excluded=()):
            data = points + ((0., 1., 0.),)*32
            msg = NS(header=NS(frame_id="base_link"), height=1, width=len(data), is_bigendian=False,
                     point_step=12, data=b"".join(struct.pack("<fff", *p) for p in data),
                     fields=[NS(name=n, offset=i*4, datatype=7) for i, n in enumerate("xyz")])
            return cloud_ranges(msg, excluded)

        a, b, c = (2., .8, 0.), (9., .40, 0.), (2., -.8, 0.)
        self.assertEqual(measure(a, b, c)["forward"], 9.)
        for points in [(a, b), (b, c), (a, c), (a, c, (9., .4, -.32)), (a, c, (20., .4, 0.))]:
            with self.subTest(points=points), self.assertRaises(RuntimeError):
                check_range(measure(*points), "forward")
        self.assertTrue(math.isinf(measure(a, b, c, excluded={1})["forward"]))
        self.assertTrue(math.isinf(measure(a, b, c)["backward"]))
        with self.assertRaises(RuntimeError):
            check_range(measure(a, b, c, (.68, .2, -.2)), "forward")

    def test_posture(self):
        body = NS(mode=3, error_code=0, body_height=.3, imu_state=NS(rpy=(0, 0, 0)))
        motor = NS(temperature=35, mode=1, q=0, dq=0, tau_est=0)
        low = NS(bms_state=NS(soc=75), motor_state=[motor]*12, wireless_remote=bytes(40))
        check_health(body, low, {3}, {0})
        for height, pitch in ((.1, 0), (.3, .3), (.3, math.nan)):
            body.body_height, body.imu_state.rpy = height, (0, pitch, 0)
            with self.assertRaises(RuntimeError):
                check_health(body, low, {3}, {0})


class Feedback(unittest.TestCase):
    def setUp(self):
        # Construct only callback state, without ROS subscriptions.
        self.m = Monitor.__new__(Monitor)
        self.m.odom_history = deque(maxlen=64)
        self.m.velocity_peak = None
        self.m.legs = Mock()
        self.m.stamps, self.m.arrivals = {}, {}
        self.m.idle_since = self.m.low = self.m.joint_limits = None
        self.m.interference = self.m.stop_only = False

    def test_queued_cloud_cannot_become_fresh_at_callback_time(self):
        with patch("scripts.go2.control.state.time.monotonic", return_value=2.):
            for name in ("odom", "low", "sport", "cloud"):
                self.m.advance(name, 1_000_000_000)
            self.m.advance("odom", 1_260_000_000)
            with self.assertRaisesRegex(RuntimeError, "点云采集时间"):
                self.m.validate()

    def test_stale_timestamp(self):
        self.assertEqual(timestamp(NS(sec=2, nanosec=3)), 2_000_000_003)
        with self.assertRaises(RuntimeError):
            timestamp(NS(sec=2, nanosec=10**9))
        with patch("scripts.go2.control.state.time.monotonic", side_effect=[10, 11]):
            self.assertTrue(self.m.advance("cloud", 5))
            self.assertFalse(self.m.advance("cloud", 5))
            self.assertEqual(self.m.arrivals["cloud"], 10)
            with self.assertRaises(RuntimeError):
                self.m.advance("cloud", 4)

    @patch("scripts.go2.control.state.time.monotonic")
    def test_standstill_requires_uninterrupted_stable_odom(self, clock):
        for tick, t in enumerate((0, .5, .6, .7, .8, .9, 1.0)):
            clock.return_value = t
            self.m.odom(odom(tick))
            if t == .5:
                self.assertFalse(self.m.stopped())
        self.assertTrue(self.m.stopped())
        clock.return_value = 1.1
        self.m.odom(odom(7, x=.02))
        self.m.legs.note_odom.assert_called_with(odom(7, x=.02))
        self.assertFalse(self.m.stopped())

    def test_remote_takeover_latches_after_release(self):
        for offset, value in [(2, 1), (4, .3), (20, -.2), (8, math.nan)]:
            with self.subTest(offset=offset):
                self.m.interference = False
                raw = bytearray(40)
                struct.pack_into("<B" if offset == 2 else "<f", raw, offset, value)
                for payload in (raw, bytes(40)):
                    self.m.joints(NS(tick=self.m.stamps.get("low", 0)+1,
                                     wireless_remote=payload, motor_state=[NS(lost=0)]*12))
                self.assertTrue(self.m.interference)

    def test_knee_trace_and_lost_packets(self):
        def sample(tick, lost=0):
            joints = [NS(q=0, lost=lost) for _ in range(12)]
            joints[5].q = .1*tick
            self.m.joints(NS(tick=tick, motor_state=joints, wireless_remote=bytes(40)))
        sample(1)
        self.m.start_joint_trace()
        sample(2)
        self.assertEqual(self.m.knee_swing(), [0, .1, 0, 0])
        with self.assertRaises(RuntimeError):
            sample(3, lost=1)

    def test_other_lease_and_wrong_velocity(self):
        self.m.node = Mock()
        self.m.node.count_publishers.return_value = 1
        with self.assertRaises(RuntimeError):
            self.m.writers()
        self.m.worker_active, self.m.expected = True, [.1, 0, 0]
        self.m.request(NS(header=NS(identity=NS(api_id=1008), lease=NS(id=0)),
                          parameter='{"x":-0.1,"y":0,"z":0}'))
        self.assertTrue(self.m.interference)


@patch.object(session, "emit")
class SessionTests(unittest.TestCase):
    def setUp(self):
        m = Mock(pose=pose(), stop_only=False, interference=False)
        m.stopped.return_value, m.writers.return_value = True, set()
        self.s = drive.Session(m, Mock(), Mock(), Mock(), "mock")
        self.s.preflight, self.s.baseline = Mock(), set()
        self.moves = plan("round-trip", .06, 1.5)

    def test_prepare_drains_queued_cloud_before_allowing_tracking(self, emit):
        m = self.s.m
        m.tracking, m.move_seen, m.stamps = [], False, {"cloud": 1}
        m.validate.side_effect = [StaleCloud("lag"), StaleCloud("lag"), None]
        stamps = iter((1, 1, 2))
        self.s._poll = Mock(side_effect=lambda: m.stamps.update(cloud=next(stamps)))
        self.s.tick()
        self.assertEqual(self.s._poll.call_count, 3)
        self.assertEqual(emit.call_args.kwargs["status"], "CLOUD_RESUMED")

    def test_cloud_wait_does_not_mask_loss_cancel_motion_or_other_faults(self, emit):
        m = self.s.m
        m.tracking, m.move_seen, m.stamps = [], False, {"cloud": 1}
        self.s._poll = Mock()
        m.validate.side_effect = StaleCloud("lag")
        with patch.object(session.time, "monotonic", side_effect=[0., .41]), self.assertRaises(StaleCloud):
            self.s.tick()
        self.s._poll.side_effect = [None, RuntimeError("取消")]
        with self.assertRaisesRegex(RuntimeError, "取消"):
            self.s.tick()
        self.s._poll = Mock()
        m.move_seen = True
        with self.assertRaises(StaleCloud):
            self.s.tick()
        self.s._poll.assert_called_once()
        m.move_seen = False
        m.validate.side_effect = [StaleCloud("lag"), RuntimeError("接管")]
        with self.assertRaisesRegex(RuntimeError, "接管"):
            self.s.tick()

    def test_tracking_waits_for_settling_without_accepting_a_new_writer(self, emit):
        m = self.s.m
        self.s.wait_reply, self.s.tick = Mock(), Mock()
        m.stop_count, m.move_seen, m.classic_count, m.tracking = 1, False, 1, []
        for new_writer in (False, True):
            m.writers.side_effect = [{7}, {8} if new_writer else {7}, {7}]
            m.stopped.side_effect = [True, False, True, True]
            with patch.object(session.time, "monotonic", side_effect=[0., .4, .4, 1.3, 1.3, 1.4]):
                if new_writer:
                    with self.assertRaisesRegex(RuntimeError, "发布者变化"):
                        self.s.prepare(Mock(), Mock(), None, set())
                else:
                    self.assertEqual(self.s.prepare(Mock(), Mock(), None, set()), {7})
                    self.s.tick.assert_called_once_with(None)

    def test_reverse_limited_by_measured_forward_step(self, emit):
        for measured in (.04, .12):
            self.s.segment = Mock(side_effect=[measured, .04])
            self.s.execute("round-trip", self.moves)
            calls = self.s.segment.call_args_list
            self.assertEqual([c.args[0]["action"] for c in calls], ["forward", "backward"])
            self.assertAlmostEqual(calls[1].args[1], min(measured, .09))

    def test_cancel_before_reverse(self, emit):
        segment = self.s.segment

        def cancel_after_forward(move, target):
            if move["action"] != "forward":
                return segment(move, target)
            self.s.interrupt()
            return .04

        self.s.segment = cancel_after_forward
        with patch.object(session, "subprocess") as processes, patch.object(session, "socket"):
            with self.assertRaisesRegex(RuntimeError, "停车请求"):
                self.s.execute("round-trip", self.moves)
            processes.Popen.assert_not_called()

    def test_no_displacement_or_missing_ack_blocks_reverse(self, emit):
        def observed(*_):
            self.s.m.stop_count, self.s.m.move_seen = 2, True
            return pose()
        self.s.tick, self.s.drive = Mock(), Mock(side_effect=observed)
        for reply, error in [(b"STOPPED\n", "未证实"), (b"", "停车回执")]:
            with patch.object(session, "socket") as sockets, patch.object(session, "subprocess") as processes:
                channel = MagicMock()
                sockets.socketpair.return_value = channel, MagicMock()
                proc = processes.Popen.return_value
                proc.returncode, proc.communicate.return_value = 0, (reply, None)
                with self.assertRaisesRegex(RuntimeError, error):
                    self.s.execute("round-trip", self.moves)
                processes.Popen.assert_called_once()
                channel.send.assert_called_once_with(b"STOP")

    def test_cli_requires_confirmation(self, emit):
        with patch.object(drive, "emit") as emit, patch.object(drive, "run") as run, patch.object(drive.sys, "argv", ["drive", "forward"]):
            self.assertEqual(drive.main(), 0)
            run.assert_not_called()
            self.assertFalse(emit.call_args.kwargs["real_motion"])
            self.assertTrue(emit.call_args.kwargs["classic_walk"])
            drive.sys.argv.append("--confirm-clear")
            self.assertEqual(drive.main(), 0)
            self.assertTrue(run.call_args.kwargs["operator_clear"])
            self.assertTrue(run.call_args.kwargs["classic"])
            drive.sys.argv.append("--no-classic-walk")
            self.assertEqual(drive.main(), 0)
            self.assertFalse(run.call_args.kwargs["classic"])


if __name__ == "__main__":
    unittest.main()
