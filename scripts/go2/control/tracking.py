"""Bridge a single Nav2 goal to SDK2 through the existing supervised socket."""
from collections import deque
from contextlib import contextmanager, ExitStack, suppress
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import time

from .camera import FrontCamera, StaleCamera
from .guard import (TRACK_MAX_V, TRACK_MAX_W, AwaitClearance, MotionPause, TURN_DRIFT_M, Unobserved,
                    check_range, high_velocity, isolated_velocity_peak, tracking_action)
from .session import Session, WORKER, worker_env
from .state import Monitor, StaleFeedback
from ..drive import onboard_interface
from ..explore.slam import StaleMap
from ..motion import check_idle, inspect_graph


@contextmanager
def tracking_driver(runtime):
    if not runtime.args.confirm_clear or runtime.owner is None or runtime.stop_socket is None:
        raise RuntimeError("连续跟踪缺少控制权、停车通道或现场确认")
    check_idle(inspect_graph(runtime.node))
    deploy = Path(os.getenv("GO2_DEPLOY_DIR", Path.home()/".local/share/robonix-console/deployments/default"))
    monitor = Monitor(runtime.node, deploy, tracking=True)
    session = Session(monitor, runtime.tick, runtime.owner, runtime.stop_socket, onboard_interface())
    with ExitStack() as stack:
        # The short-action Session treats every stale frame as fatal, including
        # while waiting for SDK discovery. In Explore the stream checks every
        # packet and the driver owns recovery outside the SDK context.
        camera = FrontCamera()
        camera.start(stack, runtime.node, runtime.tick, deploy, session.iface, recording=True,
                     compressed_topic=getattr(runtime, "compressed_topic", None))
        session.preflight(None)
        driver = TrackingDriver(runtime, session, camera)
        driver.after_stop()
        yield driver


class TrackingDriver:
    """Keep subscriptions warm. One watchdog and verified stop per navigation leg."""

    def __init__(self, runtime, session, camera=None):
        self.rt, self.session = runtime, session
        self.camera = camera if camera is not None else session.camera

    def after_stop(self, *, interrupted=False):
        """Called before the first plan or after SDK stop and action cancellation."""
        if not interrupted:
            try:
                self.camera.fresh()
                return
            except StaleCamera:
                pass
        self._wait_stopped()
        self.camera.wait_after_stop(self.session)

    def _wait_stopped(self):
        """Allow a full standstill window after planning, before starting SDK2."""
        s = self.session
        deadline = time.monotonic() + 2.
        while True:
            try:
                s.m.validate()
            except StaleFeedback:
                if time.monotonic() >= deadline:
                    raise
                s._poll()
                continue
            current = s.m.writers()
            if current != s.baseline:
                raise RuntimeError(f"跟踪前运动发布者变化，新增 {len(current-s.baseline)}，退出 {len(s.baseline-current)}")
            if s.m.stopped():
                return
            if time.monotonic() >= deadline:
                raise RuntimeError("跟踪前未取得连续静止的里程计反馈")
            s.tick(parked=True)

    def _finish_stop(self, proc):
        """Drain ROS callbacks while the SDK handles the already submitted STOP."""
        s = self.session
        deadline = time.monotonic() + 3.
        fault = None
        # A stop during SDK discovery can take longer than the SLAM watchdog.
        # Do not block the only sensor executor, or send another heartbeat.
        try:
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    s.spin()
                except StaleMap:
                    # STOP is pending. The next navigation check requires a
                    # fresh match after the worker and odometry confirm rest.
                    continue
                except Exception as exc:
                    # Finish collecting the stop receipt even on cancellation.
                    fault = fault or exc
            out = proc.communicate(timeout=max(0., deadline-time.monotonic()))[0]
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise RuntimeError("跟踪工作进程未确认停车")
        s.m.idle_since = None
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline and not s.m.stopped():
            try:
                s.spin()
            except StaleMap:
                continue
            except Exception as exc:
                fault = fault or exc
        replies = out.splitlines()
        sdk_stopped = b"STOPPED" in replies or s.stopped_during_setup is True
        if not sdk_stopped or not s.m.stopped():
            raise RuntimeError("跟踪缺少 SDK 停车或里程计静止确认") from fault
        if b"AVOID_RESTORE_FAILED" in replies:
            raise RuntimeError("已停车，但未确认 GO2 板载避障恢复，请核实开关状态") from fault
        if fault:
            raise fault

    @contextmanager
    def stream(self):
        s = self.session
        m = s.m
        self.rt.check()
        check_idle(inspect_graph(self.rt.node))
        self._wait_stopped()
        check_idle(inspect_graph(self.rt.node))
        m.move_seen, m.stop_count, m.classic_count = False, 0, 0
        m.velocity_peak = None
        m.tracking = deque()
        m.worker_active = True
        channel, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        cmd = [str(WORKER), s.iface, "track", "0", "0"]
        with channel, child, subprocess.Popen(cmd, stdin=child, stdout=subprocess.PIPE, bufsize=0,
                                               pass_fds=(s.owner.fileno(),), env=worker_env(s.owner)) as proc:
            child.close()
            channel.setblocking(False)
            try:
                writers = s.prepare(channel, proc, None, s.baseline)
                # The SDK switch belongs only to this supervised Nav2 leg.
                # Wait while still parked, before accepting any velocity.
                channel.send(b"NAV2")
                s.wait_reply(proc, None, b"AVOID_OFF", 1.5)
                if not m.stopped() or m.writers() != writers or m.stop_count != 1 or m.move_seen:
                    raise RuntimeError("设置 GO2 板载避障期间底盘或控制权发生变化")
                stream = TrackingStream(self.rt, s, channel, writers, self.camera)
                self.rt.tracking_active = True
                yield stream
            finally:
                self.rt.tracking_active = True
                with suppress(OSError):
                    channel.send(b"STOP")
                channel.close()
                try:
                    self._finish_stop(proc)
                finally:
                    m.worker_active = False
                    self.rt.tracking_active = False
            # A lost RPC, unobserved Move, or another controller's stop cannot
            # be downgraded to a retryable navigation failure.
            try:
                m.validate()
            except StaleFeedback:
                self._wait_stopped()
            if (proc.returncode or m.tracking or m.stop_count != stream.stops+1
                    or m.move_seen != bool(stream.commands)):
                raise RuntimeError("跟踪控制回执异常，停止探索")
            m.tracking = None
            if m.velocity_peak is not None:
                trigger, samples = m.velocity_peak
                m.velocity_peak = None
                window = [(round((t-trigger)/1e6, 2), round(p.speed, 4), round(p.omega, 4))
                          for t, p in samples if abs(t-trigger) <= 100_000_000]
                print("GO2_ODOM_PEAK_WINDOW ms,v,w", window, flush=True)
                if not isolated_velocity_peak(samples, trigger):
                    raise RuntimeError(f"里程计越界持续、位移不符或采样不足，禁止重试。{stream.feedback_fault}")
                print("GO2_ODOM_PEAK_STOPPED", stream.feedback_fault, flush=True)
            stream.receipt = dict(start_ns=stream.start_ns, stop_ns=time.time_ns(),
                                  stopped=True, sdk_stop_ack=True, sdk_exit=proc.returncode,
                                  onboard_avoidance_off_at_start=True,
                                  move_seen=m.move_seen, commands=stream.commands,
                                  coverage_stops=stream.coverage_stops,
                                  verified_velocity_peak=bool(stream.feedback_fault),
                                  peak_command_m_s=stream.peak_v, peak_command_rad_s=stream.peak_w,
                                  peak_displacement_m=stream.peak_distance, peak_yaw_rad=stream.peak_yaw,
                                  delta_xy_m_yaw_rad=list(stream.initial.delta(m.pose)))


class TrackingStream:
    def __init__(self, runtime, session, channel, writers, camera=None):
        self.rt, self.s, self.channel, self.writers = runtime, session, channel, writers
        self.camera = camera if camera is not None else session.camera
        self.initial, self.start_ns = session.m.pose, time.time_ns()
        self.commands, self.stops, self.moving = 0, 1, False
        self.origin = self.initial
        self.since = self.last = time.monotonic()
        self.v = self.w = self.travel = self.rotation = 0.
        self.peak_v = self.peak_w = self.peak_distance = self.peak_yaw = 0.
        self.drive_origin = self.initial
        self.drive_request = 0.
        self.waiting_since = None
        self.waiting_reason = ""
        self.coverage_stops = 0
        self.feedback_fault = None

    def feedback(self):
        """Pair the sample used for dispatch with the previous command."""
        m = self.s.m
        pose = m.pose
        return dict(odom_ns=m.stamps.get("odom"), cloud_ns=m.stamps.get("cloud"),
                    odom_xy_yaw=[pose.x, pose.y, pose.yaw], speed_m_s=pose.speed,
                    yaw_rate_rad_s=pose.omega, previous=[self.v, self.w],
                    last_camera_ns=self.camera.last_stamp)

    def send(self, v, w):
        """Withhold motion on a missed sweep. Only a new Nav2 sample can resume."""
        if self.waiting_since is not None:
            if time.monotonic() - self.waiting_since >= 2.:
                raise Unobserved(f"停车后未恢复连续有效回波，{self.waiting_reason}")
            m = self.s.m
            if not m.stopped() or m.stop_count != self.stops:
                self._dispatch(0., 0.)
                return 0., 0.
        try:
            self._dispatch(v, w)
        except AwaitClearance as exc:
            self.waiting_reason = str(exc)
            if self.waiting_since is None:
                self.waiting_since = time.monotonic()
                self.coverage_stops += 1
                print("GO2_WAIT_RETURN", str(exc), flush=True)
            self._dispatch(0., 0.)
            return 0., 0.
        if (v or w) and self.waiting_since is not None:
            self.waiting_since = None
            print("GO2_RETURN_RESUMED", flush=True)
        return v, w

    def check_progress(self, pose, now):
        """Compare short-window odometry with the previous commands, including curves."""
        requested = self.v * (now-self.last)
        self.travel += requested
        self.rotation += self.w * (now-self.last)
        self.last = now
        x, y, yaw = self.initial.delta(pose)
        self.peak_distance = max(self.peak_distance, math.hypot(x, y))
        self.peak_yaw = max(self.peak_yaw, abs(yaw))
        dx, dy, angle = self.origin.delta(pose)
        if (dx < -.025 or abs(dy) > .055 or math.hypot(dx, dy) > self.travel + TURN_DRIFT_M
                or abs(angle) > abs(self.rotation) + .18
                or (abs(self.rotation) > .05 and angle*math.copysign(1., self.rotation) < -.045)):
            phase = "停车复核" if self.waiting_since is not None and not self.moving else "跟踪"
            raise RuntimeError(f"{phase}实际位移、漂移或转向与指令不符，"
                               f"窗口 {now-self.since:.3f} s，实测 dx={dx:.4f} dy={dy:.4f} m "
                               f"yaw={angle:.4f} rad，指令累计 {self.travel:.4f} m {self.rotation:.4f} rad，"
                               f"前一指令 v={self.v:.4f} w={self.w:.4f}")
        if now-self.since >= .6:
            self.origin, self.since = pose, now
            self.travel = self.rotation = 0.
        # A steady low command can leave SportClient at rest. The short
        # drift window above resets before it can detect that failure.
        # Look for actual forward progress over a separate drive interval.
        # Return control to Explore instead of scaling Nav2's velocity up.
        self.drive_request += requested
        forward, _, _ = self.drive_origin.delta(pose)
        if not self.v or forward >= .02 or (self.drive_request >= .10 and forward >= .01):
            self.drive_origin, self.drive_request = pose, 0.
        elif self.drive_request >= .10:
            raise MotionPause(f"持续前进指令未起步，期望 {self.drive_request:.3f} m，实测 {forward:.3f} m，"
                              f"上条指令 v={self.v:.3f} w={self.w:.3f}")

    def _dispatch(self, v, w):
        m = self.s.m
        self.rt.check()
        m.validate()
        self.camera.fresh()
        if (not 0 <= v <= TRACK_MAX_V or not abs(w) <= TRACK_MAX_W or m.writers() != self.writers
                or m.stop_count > self.stops or (m.tracking and time.monotonic()-m.tracking[0][0] > .15)):
            raise RuntimeError("跟踪速度、发布者或运动回执异常")
        if high_velocity(m.pose):
            stamp = m.stamps["odom"]
            self.feedback_fault = (f"跟踪期间里程计速度异常 t={stamp} v={m.pose.speed:.4f} m/s "
                                   f"w={m.pose.omega:.4f} rad/s，前一指令 v={self.v:.4f} w={self.w:.4f}")
            # No further packet is sent. Collect the other side of the
            # excursion while _finish_stop is draining the ROS callbacks.
            m.velocity_peak = stamp, list(m.odom_history)
            raise MotionPause(self.feedback_fault)
        self.check_progress(m.pose, time.monotonic())
        if v or w:
            if m.stop_count != self.stops:
                raise RuntimeError("缺少中途停车反馈")
            action = tracking_action(v, w)
            if v:
                check_range(m.ranges(forward=True, since=self.waiting_since), action)
            else:
                m.ranges(pivot=action)
            m.check_arc(v, w)
            self.rt.slam.check_clearance(action, since=self.waiting_since)
            self.rt.slam.check_sweep(v, w)
            self.commands += 1
            self.moving = True
            m.tracking.append((time.monotonic(), (v, 0., w)))
        elif self.moving:
            self.stops += 1
            self.moving = False
        self.channel.send(struct.pack("=Qff", time.monotonic_ns(), v, w))
        self.peak_v = max(self.peak_v, v)
        self.peak_w = max(self.peak_w, abs(w))
        self.v, self.w = v, w
