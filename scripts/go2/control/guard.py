"""Body-frame measurements for brief, supervised Unitree SportClient commands."""
from dataclasses import dataclass
import math
import struct

from .self_filter import LIDAR_X, body_mask, cloud_xyz


AXES = {
    "forward": (1, 0, 0), "backward": (-1, 0, 0),
    "left": (0, 1, 0), "right": (0, -1, 0),
    "turn-left": (0, 0, 1), "turn-right": (0, 0, -1),
}
PAIRS = {"round-trip": ("forward", "backward"), "turn-pair": ("turn-left", "turn-right")}
# Board soma.yaml footprint ±0.40 by ±0.25 m. The enclosing disk is
# deliberately conservative. Check actual contacts by Euclidean clearance.
HALF_LENGTH, HALF_WIDTH, MARGIN = .40, .25, .05
TURN_DRIFT_M = .035
TURN_RADIUS_M = math.ceil((math.hypot(HALF_LENGTH+MARGIN, HALF_WIDTH+MARGIN) + TURN_DRIFT_M) * 100) / 100
# Robonix GO2 chassis envelope. Standalone short actions use plan() below.
TRACK_MAX_V = .25
TRACK_MAX_W = .40
TRACK_ACCEL_V = .30
TRACK_ACCEL_W = .80
FEEDBACK_MAX_V, FEEDBACK_MAX_W = .30, .55
FORWARD_LIMIT_M = .72
CORRIDOR_HALF_WIDTH_M = .36


def plan(action, speed, duration):
    parts = PAIRS.get(action, (action,))
    if parts[0] not in AXES:
        raise ValueError("unknown motion")
    turn = parts[0].startswith("turn-")
    if speed is None:
        speed = 0.25 if turn else 0.10
    if not 0.2 <= duration <= 1.5 or not 0 < speed <= (0.25 if turn else 0.12):
        raise ValueError("速度或时长超限，平移 ≤0.12 m/s，转向 ≤0.25 rad/s，单段 0.2–1.5 s")
    if speed * duration > (0.25 if turn else 0.10) + 1e-9:
        raise ValueError("短动作单段名义上限 0.10 m 或 0.25 rad，请减小速度或时长")
    return [dict(action=p, speed=speed, seconds=duration,
                 move=[v * speed for v in AXES[p]]) for p in parts]


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float
    speed: float
    omega: float

    @classmethod
    def from_odom(cls, msg):
        p, q, t = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist
        if msg.header.frame_id != "odom" or msg.child_frame_id != "base_link":
            raise RuntimeError("里程计坐标系异常")
        if not .98 < q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w < 1.02:
            raise RuntimeError("里程计四元数异常")
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        data = (p.x, p.y, yaw, math.hypot(t.linear.x, t.linear.y), t.angular.z)
        if not all(map(math.isfinite, data)):
            raise RuntimeError("里程计存在非有限值")
        return cls(*data)

    def delta(self, other):
        dx, dy = other.x - self.x, other.y - self.y
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return c*dx + s*dy, -s*dx + c*dy, math.remainder(other.yaw-self.yaw, 2*math.pi)

    @property
    def idle(self):
        return self.speed < .025 and abs(self.omega) < .08


def progress(origin, pose, action):
    dx, dy, yaw = origin.delta(pose)
    a, b, w = AXES[action]
    along = a*dx + b*dy + w*yaw
    if w:
        unsafe = math.hypot(dx, dy) > TURN_DRIFT_M or abs(yaw) > .35 or along < -.045
    else:
        unsafe = abs(a*dy - b*dx) > .055 or abs(yaw) > .18 or along < -.025 or along > .16
    if unsafe:
        raise RuntimeError("位移方向或幅度异常")
    return along


def cloud_ranges(msg, floor=(), *, nearby=None):
    """Nearest non-floor returns in each short swept corridor, in base_link."""
    import numpy as np

    # The mapping and control subscriptions share one executor. Keep both
    # callbacks short without dropping near points or changing threshold math.
    xyz = cloud_xyz(msg)
    if xyz is None:
        raise RuntimeError("cloud_base 格式或坐标系异常")
    x, y, z = xyz.astype(np.float64).T
    valid = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & ~body_mask(x, y, z)
    if np.count_nonzero(valid) < 30:
        raise RuntimeError("有效机身点云不足")
    valid &= (z > -.21) & (z < .45)
    if floor:
        valid[np.fromiter(floor, dtype=np.intp)] = False
    x, y, z = x[valid], y[valid], z[valid]
    if nearby is not None:
        close = (np.abs(x) < .75) & (np.abs(y) < .75)
        nearby.extend(zip(x[close].tolist(), y[close].tolist()))
    radius = float(np.min(np.hypot(x, y), initial=np.inf))
    longitudinal = x[np.abs(y) < CORRIDOR_HALF_WIDTH_M]
    lateral = y[np.abs(x) < .51]
    front = float(np.min(longitudinal[longitudinal > 0], initial=np.inf))
    back = float(np.min(-longitudinal[longitudinal <= 0], initial=np.inf))
    left = float(np.min(lateral[lateral > 0], initial=np.inf))
    right = float(np.min(-lateral[lateral <= 0], initial=np.inf))
    if math.isinf(front):
        # Distant rays can cross the front plane before ending outside the
        # strip. Retain the same-scan centre and both outer thirds rule.
        rays = (x >= FORWARD_LIMIT_M) & ((x-LIDAR_X)**2+y*y+z*z <= 12.**2)
        crossing = y[rays] * (FORWARD_LIMIT_M-LIDAR_X) / (x[rays]-LIDAR_X)
        side = crossing[np.abs(crossing) < CORRIDOR_HALF_WIDTH_M]
        if np.any(side > CORRIDOR_HALF_WIDTH_M/3) and np.any(side < -CORRIDOR_HALF_WIDTH_M/3):
            front = float(np.min(x[rays][np.abs(crossing) <= .025], initial=np.inf))
    return dict(zip(AXES, (front, back, left, right, radius, radius)))


class Obstructed(RuntimeError):
    """A live, valid measurement vetoed this direction."""


class AwaitClearance(Obstructed):
    """Withhold motion while fresh observations resolve an uncertain reading."""


class Unobserved(AwaitClearance):
    """No ray in the requested direction, distinct from a measured obstacle."""


class MotionPause(Obstructed):
    """Stop and check the feedback before deciding whether a goal failed."""


def high_velocity(pose):
    return pose.speed > FEEDBACK_MAX_V or abs(pose.omega) > FEEDBACK_MAX_W


def check_forward_scans(scans, source, *, since=None):
    """Check both UTLidar and fused forward histories without clearing a hit.

    The caller supplies one entry per independent scan in the live window.
    A single return stops immediately, but does not blacklist the frontier.
    Require the hit to leave the window and fresh free rays before resuming.
    """
    hits = []
    clear = 0
    for received, distance, points in scans:
        if distance == math.inf:
            continue
        if not math.isfinite(distance) or distance <= 0:
            raise RuntimeError(f"{source} 前方测距无效 {distance}")
        if distance >= FORWARD_LIMIT_M:
            clear += int(since is None or received > since)
            continue
        xy = next(((x, y) for x, y in points if abs(x-distance) < 1e-5
                   and abs(y) < CORRIDOR_HALF_WIDTH_M), None)
        hits.append((distance, xy))
    if hits:
        distance, xy = min(hits, key=lambda hit: hit[0])
        detail = f"{source} forward 近场回波 {distance:.3f} m，命中 {len(hits)} 帧"
        if xy is not None:
            detail += f"，base_link x={xy[0]:.3f} y={xy[1]:.3f}"
        if len(hits) == 1 and xy is not None:
            raise AwaitClearance(detail)
        raise Obstructed(detail)
    if clear < (1 if since is None else 2):
        raise Unobserved(f"{source} forward 方向有效新扫描不足，当前 {clear} 帧")


def isolated_velocity_peak(samples, trigger):
    """Check both sides of a peak, after the SDK has already stopped.

    Use robot timestamps, not Python scheduling. Require a full 20 Hz command
    period of positional evidence on either side. A gap, sustained excursion
    or a displacement consistent with excessive speed cannot be retried.
    """
    period = 50_000_000
    before = [row for row in samples if row[0] <= trigger-period]
    after = [row for row in samples if row[0] >= trigger+period]
    if not before or not after:
        return False
    lo, hi = before[-1], after[0]
    window = [(t, p) for t, p in samples if lo[0] <= t <= hi[0]]
    if any(not 0 < b[0]-a[0] < period for a, b in zip(window, window[1:])):
        return False
    peaks = [t for t, pose in window if high_velocity(pose)]
    if (trigger not in peaks or peaks[-1]-peaks[0] >= period
            or high_velocity(lo[1]) or high_velocity(hi[1])):
        return False
    centre = next(p for t, p in window if t == trigger)
    for stamp, pose in (lo, hi):
        dt = abs(stamp-trigger)*1e-9
        dx, dy, yaw = centre.delta(pose)
        if math.hypot(dx, dy) > FEEDBACK_MAX_V*dt or abs(yaw) > FEEDBACK_MAX_W*dt:
            return False
    return True


def tracking_action(v, w):
    # A translating command also checks the live curved envelope, below.
    if v:
        return "forward"
    return "turn-left" if w > 0 else "turn-right"


def body_distance(x, y):
    """Shortest distance to the unpadded chassis rectangle in base_link."""
    import numpy as np
    return np.hypot(np.maximum(0., np.abs(x)-HALF_LENGTH),
                    np.maximum(0., np.abs(y)-HALF_WIDTH))


def padded_footprint():
    """Circumscribe each 5 cm corner arc with tangents for Nav2's polygon.

    Nav2's axis-wise vertex padding would add sqrt(2) times the requested
    clearance along a diagonal. The tangent polygon never cuts inside the
    requested clearance. Axis-aligned extents are unchanged.
    """
    step = math.pi/8
    radius = MARGIN/math.cos(step/2)
    vertices = []
    for i in range(16):
        a = (i+.5)*step
        c, s = math.cos(a), math.sin(a)
        vertices.append([math.copysign(HALF_LENGTH, c)+radius*c,
                         math.copysign(HALF_WIDTH, s)+radius*s])
    return vertices


def pivot_gap(x, y, direction, cell_pad):
    """Lower bound on distance to the swept padded body throughout one pivot.

    Cover the whole yaw excursion allowed by the SDK supervisor, including
    reverse drift. The arc-length term encloses motion between samples.
    """
    import numpy as np
    length, width = HALF_LENGTH+MARGIN, HALF_WIDTH+MARGIN
    angles, stride = np.linspace(-.045, .35, 41, retstep=True)
    gap = np.full_like(x, np.inf, dtype=float)
    for angle in direction*angles:
        c, s = math.cos(angle), math.sin(angle)
        gap = np.minimum(gap, body_distance(c*x+s*y, c*y-s*x))
    return gap - (MARGIN + cell_pad + TURN_DRIFT_M + .5*stride*math.hypot(length, width))


def check_pivot(ranges, action, pose, scans):
    """Check the requested turn against recent returns in the current body frame.

    The circumscribed circle is a broad-phase filter. A range without its
    coordinates cannot prove clearance and falls back to the full disk.
    """
    import numpy as np

    distance = ranges[action]
    if pose is None or not math.isfinite(distance) or distance <= 0:
        return check_range(ranges, action)
    points = []
    matched = False
    for origin, hits in scans:
        if origin is None:
            return check_range(ranges, action)
        dx, dy, yaw = pose.delta(origin)
        c, s = math.cos(yaw), math.sin(yaw)
        for x, y in hits:
            matched |= abs(math.hypot(x, y)-distance) < 1e-5
            u, v = dx+c*x-s*y, dy+s*x+c*y
            if math.hypot(u, v) <= TURN_RADIUS_M:
                points.append((u, v))
    if not matched:
        check_range(ranges, action)
    if points:
        x, y = np.asarray(points).T
        gap = pivot_gap(x, y, AXES[action][2], 0.)
        if not np.all(gap > 0):
            raise Obstructed(f"{action} 转向扫过近场回波，停止")


def check_arc(points, v, w):
    """Bound all four corners during the next 0.6 s of a forward curve.

    Include the padded footprint, centre drift and the lateral travel of
    the centre. A small steering correction does not sweep a full disc.
    """
    if not (v and w):
        return
    angle = abs(w)*.6
    extent = .45 + .30*math.sin(angle) + TURN_DRIFT_M
    side = .30 + .45*math.sin(angle) + .6*v*math.sin(angle/2) + TURN_DRIFT_M
    if any(-extent <= x <= extent+.6*v and abs(y) <= side for x, y in points):
        raise Obstructed("曲线行进范围内有近场回波")


def check_range(ranges, action, *, operator_clear=False):
    # Never infer that the rear blind spot is free from an absent return.
    if ranges[action] == math.inf and not operator_clear:
        raise Unobserved(f"{action} 方向无有效回波，需要现场检查盲区")
    if math.isnan(ranges[action]):
        raise RuntimeError("近场距离无效")
    limit = (FORWARD_LIMIT_M if action in ("forward", "backward") else
             TURN_RADIUS_M if action.startswith("turn-") else .56)
    if ranges[action] < limit:
        raise Obstructed(f"{action} 近场回波 {ranges[action]:.3f} m，停止")


def check_health(sport, low, allowed_modes, allowed_markers):
    if sport.mode not in allowed_modes or sport.error_code not in allowed_markers:
        raise RuntimeError(f"未审核的运动状态 mode={sport.mode} marker={sport.error_code} "
                           f"机身高度 {sport.body_height:.3f} m，请检查是否已站稳")
    roll, pitch, _ = sport.imu_state.rpy
    if not (.24 <= sport.body_height <= .40 and abs(roll) < .24 and abs(pitch) < .24):
        raise RuntimeError("机身高度或倾角异常")
    if not 20 <= low.bms_state.soc <= 100 or len(low.motor_state) < 12:
        raise RuntimeError("电量或关节反馈异常")
    if any(not 0 <= m.temperature < 65 or m.mode != 1
           or not all(map(math.isfinite, (m.q, m.dq, m.tau_est))) for m in low.motor_state[:12]):
        raise RuntimeError("关节温度或通信异常")
    if remote_active(low.wireless_remote):
        raise RuntimeError("检测到手柄接管")


def remote_active(raw):
    # Unitree SDK2 unitree_joystick.hpp, BtnDataStruct
    if len(raw) < 24 or any(raw[2:4]):
        return True
    return any(not abs(x) <= .08 for x in struct.unpack_from("<5f", bytes(raw), 4))
