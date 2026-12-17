"""Own a bounded action session and verify each step before changing direction."""
import contextlib
from contextvars import ContextVar
import json
import math
import os
from pathlib import Path
import select
import socket
import subprocess
import time

from .camera import StaleCamera
from .guard import AXES, PAIRS, check_range, progress
from .state import StaleCloud, StaleFeedback
from .vision import estimate_motion

WORKER = Path(__file__).resolve().parents[3] / "build/go2/go2_sport_worker"
CANCEL = "\0memory-go2-short-move-stop"
EXPLORE_CANCEL = "\0memory-go2-exploration-stop"
EVENTS = ContextVar("go2_events", default=None)


def emit(event="control_status", **values):
    payload = dict(event=event, timestamp_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(), **values)
    line = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    if EVENTS.get():
        print(line, file=EVENTS.get(), flush=True)
    print(line, flush=True)


def notify_stop():
    notified = False
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as client:
        client.settimeout(.1)
        for endpoint in (EXPLORE_CANCEL, CANCEL):
            try:
                client.sendto(b"STOP", endpoint)
                notified = True
            except ConnectionRefusedError:
                continue
    if notified:
        emit(status="STOP_REQUESTED", detail="请在动作终端核实停车反馈")
    return notified


def worker_env(owner):
    env = os.environ.copy()
    for k in ("CYCLONEDDS_URI", "LD_LIBRARY_PATH", "LD_PRELOAD"):
        env.pop(k, None)
    env["GO2_OWNER_FD"] = str(owner.fileno())
    return env


class Session:
    def __init__(self, monitor, spin, owner, cancel, iface, classic=True):
        self.m, self.spin = monitor, spin
        self.owner, self.cancel, self.iface = owner, cancel, iface
        self.abort = False
        self.classic = classic
        self.camera = None
        self.stopped_during_setup = False

    def interrupt(self, *_):
        self.abort = True

    def _poll(self):
        self.spin()
        if os.environ.get("GO2_RECORDER_PID") not in (None, str(os.getppid())):
            raise RuntimeError("录制进程已退出")
        if self.abort or select.select([self.cancel], [], [], 0)[0]:
            raise RuntimeError("收到停车请求")
        if self.camera:
            self.camera.fresh()

    def tick(self, action=None, *, parked=False):
        self._poll()
        if self.m.stop_only:
            return
        try:
            self.m.validate(action)
        except StaleCloud as exc:
            # spin_once dispatches one callback. Odometry can be current while
            # the next cloud is still queued during SDK discovery/ClassicWalk.
            # Never spin here with a Move in flight or repeat a velocity.
            m = self.m
            preparing = m.tracking is not None and not m.move_seen and not m.tracking
            if action is not None or not (parked or preparing) or not m.pose.idle:
                raise
            previous = m.stamps.get("cloud", 0)
            deadline = time.monotonic() + .4
            emit(status="WAIT_CLOUD", detail=str(exc))
            while time.monotonic() < deadline:
                self._poll()
                if not m.pose.idle or (not parked and (m.move_seen or m.tracking)):
                    raise RuntimeError("等待点云期间底盘状态变化") from exc
                try:
                    m.validate()
                except StaleCloud:
                    continue
                if m.stamps["cloud"] > previous:
                    emit(status="CLOUD_RESUMED", stamp_ns=m.stamps["cloud"])
                    return
            raise

    def preflight(self, action):
        deadline = time.monotonic() + 1.6
        while time.monotonic() < deadline:
            self.spin()
        # No SDK process exists here. Let delayed startup feedback arrive
        # inside the existing settling budget, without relaxing any limit.
        deadline = time.monotonic() + 2
        while True:
            try:
                self.tick(action)
            except (StaleCamera, StaleFeedback):
                if action is not None or self.m.worker_active or time.monotonic() >= deadline:
                    raise
                continue
            if self.m.stopped():
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("尚未连续静止")
        if self.m.node.count_publishers("/go2_chassis/status"):
            raise RuntimeError("已有底盘适配器")
        self.baseline = self.m.writers()
        emit(status="CHECK", **self.m.summary())
        if self.camera:
            emit("control_camera", **self.camera.summary())

    def wait_reply(self, proc, action, expected, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.tick(action)
            if select.select([proc.stdout], [], [], 0)[0]:
                line = proc.stdout.readline().strip()
                if line == b"AVOID_FAILED":
                    raise RuntimeError("GO2 板载避障未确认关闭，未启动本段运动，详见 GO2_AVOIDANCE")
                if line == b"STOPPED":
                    # Keep this receipt for the stop audit even on an older
                    # worker which exits when it sees the new NAV2 command.
                    self.stopped_during_setup = True
                    if expected == b"AVOID_OFF":
                        raise RuntimeError("SDK 未返回板载避障确认，请核实已在 GO2 执行 ./bin/go2_move.sh build")
                if not line or line == b"STOPPED":
                    raise RuntimeError(f"SDK 未返回 {expected.decode()}")
                if line == expected:
                    return
        raise RuntimeError(f"等待 SDK {expected.decode()} 超时")

    def prepare(self, channel, proc, action, baseline):
        m = self.m
        self.stopped_during_setup = False
        self.wait_reply(proc, action, b"READY", 4)
        # Verify SDK discovery, a successful initial StopMove, and a quiet body.
        deadline = time.monotonic() + .35
        while time.monotonic() < deadline:
            self.tick(action)
        writers = m.writers()
        if not baseline < writers or len(writers - baseline) != 1:
            raise RuntimeError("SDK 发布者数量异常")
        if not m.stopped() or m.stop_count != 1 or m.move_seen:
            raise RuntimeError("初始停车或运动请求独占检查失败")
        if self.classic:
            if not m.classic_allowed:
                raise RuntimeError("板载配置未启用经典步态")
            before = m.sport.error_code
            m.classic_requested = True
            channel.send(b"CLASSIC")
            self.wait_reply(proc, action, b"CLASSIC_OK", 1)
            m.idle_since = None
            deadline = time.monotonic() + .85
            while time.monotonic() < deadline:
                self.tick(action)
            m.classic_requested = False
            emit(classic_walk_ack=True, marker_before=before, marker_after=m.sport.error_code)
            # A stance adjustment can take longer than the fixed settling
            # interval. Keep checking health and ownership while waiting for
            # a full idle window, within the SDK tracking startup watchdog.
            if m.tracking is not None:
                deadline = time.monotonic() + 2.
                while not m.stopped() and time.monotonic() < deadline:
                    if m.stop_count != 1 or m.move_seen or m.classic_count != 1 or m.writers() != writers:
                        raise RuntimeError("等待步态稳定时运动请求或发布者变化")
                    self.tick(action)
                if m.writers() != writers:
                    raise RuntimeError("步态切换后运动发布者变化")
            if not m.stopped() or m.stop_count != 1 or m.move_seen or m.classic_count != 1:
                raise RuntimeError("步态切换后未满足静止或独占条件")
        return writers

    def drive(self, channel, proc, move, target, baseline):
        m, action = self.m, move["action"]
        writers = self.prepare(channel, proc, action, baseline)
        initial = m.pose
        if self.camera:
            self.camera.fresh()
        m.start_joint_trace()
        m.expected = move["move"]
        initial_stops = m.stop_count
        emit("control_step_started", **move, target=target)
        self.started_ns = time.monotonic_ns()
        first = next_send = time.monotonic()
        deadline = first + move["seconds"]
        while True:
            self.tick(action)
            now = time.monotonic()
            if now >= deadline or progress(initial, m.pose, action) >= target:
                return initial
            if now >= next_send:
                if m.stop_count != initial_stops or m.writers() != writers:
                    raise RuntimeError("外部停车请求或运动发布者变化")
                channel.send(str(time.monotonic_ns()).encode())
                next_send = now + .045
            if now-first > .15 and not m.move_seen:
                raise RuntimeError("未观测到 SDK Move 请求")

    def segment(self, move, target=None):
        m, action = self.m, move["action"]
        stop_only = action == "stop"
        if not stop_only:
            self.tick(action)
            if not m.stopped():
                raise RuntimeError("底盘未停稳")
        m.expected, m.move_seen, m.stop_count, m.classic_count = None, False, 0, 0
        baseline = m.writers()
        if not stop_only and baseline != self.baseline:
            raise RuntimeError("两段之间 SDK 发布者变化")
        m.worker_active = True
        cmd = [str(WORKER), self.iface, action, str(move["speed"]), str(move["seconds"])]
        channel, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        initial = failure = None
        with child, channel:
            channel.setblocking(False)
            proc = subprocess.Popen(cmd, stdin=child, stdout=subprocess.PIPE, bufsize=0,
                                    pass_fds=(self.owner.fileno(),), env=worker_env(self.owner))
            child.close()
            try:
                if not stop_only:
                    initial = self.drive(channel, proc, move, target, baseline)
            except Exception as exc:
                failure = exc
            finally:
                if not stop_only:
                    with contextlib.suppress(OSError):
                        channel.send(b"STOP")
                ended_ns = time.monotonic_ns()
                channel.close()
                try:
                    out = proc.communicate(timeout=5 if stop_only else 3)[0]
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    raise RuntimeError("SDK 未按时退出，请使用官方急停核实停车")
        m.idle_since = None
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline and not m.stopped():
            self.spin()
        m.worker_active = False
        stopped = m.stopped()
        ack = b"STOPPED" in out.splitlines()
        delta = initial.delta(m.pose) if initial else None
        emit("control_step_stopped", action=action, sdk_stop_ack=ack, stopped=stopped, move_seen=m.move_seen,
             stop_requests=m.stop_count, sdk_exit=proc.returncode, delta_xy_m_yaw_rad=delta,
             stop_requested_ns=ended_ns,
             knee_swing_rad=m.knee_swing() if initial else None)
        if not ack or not stopped:
            raise RuntimeError("停车回执或静止反馈缺失，请立即使用官方急停确认")
        if failure:
            raise failure
        if proc.returncode or m.interference or m.move_seen == stop_only or m.stop_count != (1 if stop_only else 2):
            raise RuntimeError("SDK 退出或命令观测异常")
        if not stop_only:
            distance = progress(initial, m.pose, action)
            if self.camera:
                until = time.monotonic() + .5
                while self.camera.frames[-1][0] < ended_ns and time.monotonic() < until:
                    self.tick()
                observed = self.camera.observe(self.started_ns, ended_ns, action)
                emit("control_visual_motion", action=action, **observed)
                if observed.get("consistent") is False:
                    raise RuntimeError("视觉方向与转向命令冲突")
                if action.startswith("turn-") and observed.get("consistent") is not True:
                    raise RuntimeError("前摄未确认转向，停止后续动作")
            if distance < (.035 if action.startswith("turn-") else .02):
                raise RuntimeError("未证实指定方向的实际运动，不继续执行")
            return distance

    def execute(self, action, moves):
        if action == "stop":
            self.segment(dict(action="stop", speed=0, seconds=0))
            return
        self.preflight(moves[0]["action"] if moves else None)
        if action == "check":
            issues = {}
            for direction in AXES:
                try:
                    check_range(self.m.ranges(), direction)
                except RuntimeError as exc:
                    issues[direction] = str(exc)
            emit("control_clearance", issues=issues)
            if self.camera:
                emit("control_visual_motion", action="check",
                     **estimate_motion(list(self.camera.frames), "check"))
            return
        start = self.m.pose
        previous = None
        for move in moves:
            target = move["speed"] * move["seconds"]
            if previous is not None:
                target = min(target, previous)
            previous = self.segment(move, target)
        if action in PAIRS:
            dx, dy, yaw = start.delta(self.m.pose)
            emit(return_offset_xy_m=[dx, dy], heading_change_rad=yaw)
            if math.hypot(dx, dy) > .05 or abs(yaw) > .18:
                raise RuntimeError("往返后偏差较大，不自动纠偏")
