"""Body-frame measurements for brief, supervised Unitree SportClient commands."""
from dataclasses import dataclass
import math
import struct

from .self_filter import LIDAR_X, body_mask


AXES = {
    "forward": (1, 0, 0), "backward": (-1, 0, 0),
    "left": (0, 1, 0), "right": (0, -1, 0),
    "turn-left": (0, 0, 1), "turn-right": (0, 0, -1),
}
PAIRS = {"round-trip": ("forward", "backward"), "turn-pair": ("turn-left", "turn-right")}
# Board soma.yaml footprint ±0.40 by ±0.25 m. Include Nav2's 0.05 m axis
# padding, then the permitted center drift. Round outwards to a centimeter.
HALF_LENGTH, HALF_WIDTH, MARGIN = .40, .25, .05
TURN_DRIFT_M = .035
TURN_RADIUS_M = math.ceil((math.hypot(HALF_LENGTH+MARGIN, HALF_WIDTH+MARGIN) + TURN_DRIFT_M) * 100) / 100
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
    if (msg.header.frame_id != "base_link" or msg.height != 1 or msg.is_bigendian
            or msg.point_step < 12 or len(msg.data) < msg.width*msg.point_step
            or [(f.name, f.offset, f.datatype) for f in msg.fields[:3]]
            != [("x", 0, 7), ("y", 4, 7), ("z", 8, 7)]):
        raise RuntimeError("cloud_base 格式或坐标系异常")
    front = back = left = right = radius = math.inf
    center = math.inf
    crossed_left = crossed_right = False
    valid = 0
    for i in range(0, msg.width*msg.point_step, msg.point_step):
        x, y, z = struct.unpack_from("<fff", msg.data, i)
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        if body_mask(x, y, z):
            continue
        valid += 1
        if not -.21 < z < .45:
            continue
        if floor and i // msg.point_step in floor:
            continue
        if nearby is not None and abs(x) < .75 and abs(y) < .75:
            nearby.append((x, y))
        radius = min(radius, math.hypot(x, y))
        if abs(y) < CORRIDOR_HALF_WIDTH_M:
            if x > 0:
                front = min(front, x)
            else:
                back = min(back, -x)
        # In an open corridor the distant endpoints may all lie outside
        # the strip. Check where each measured ray crossed its front edge.
        # Require the centre cell and both outer thirds in the same scan.
        if math.isinf(front) and x >= FORWARD_LIMIT_M and (x-LIDAR_X)**2+y*y+z*z <= 12.**2:
            crossing = y * (FORWARD_LIMIT_M-LIDAR_X) / (x-LIDAR_X)
            if abs(crossing) <= .025:
                center = min(center, x)
            elif CORRIDOR_HALF_WIDTH_M/3 < abs(crossing) < CORRIDOR_HALF_WIDTH_M:
                crossed_left |= crossing > 0
                crossed_right |= crossing < 0
        if abs(x) < .51:
            if y > 0:
                left = min(left, y)
            else:
                right = min(right, -y)
    if valid < 30:
        raise RuntimeError("有效机身点云不足")
    if math.isinf(front) and crossed_left and crossed_right:
        front = center
    return dict(zip(AXES, (front, back, left, right, radius, radius)))


class Obstructed(RuntimeError):
    """A live, valid measurement vetoed this direction."""


def tracking_action(v, w):
    # A translating command also checks the live curved envelope, below.
    if v:
        return "forward"
    return "turn-left" if w > 0 else "turn-right"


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
        u, v = np.abs(c*x+s*y)-length, np.abs(c*y-s*x)-width
        gap = np.minimum(gap, np.hypot(np.maximum(0., u), np.maximum(0., v)))
    return gap - (cell_pad + TURN_DRIFT_M + .5*stride*math.hypot(length, width))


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
        raise Obstructed("该方向无有效回波，需要现场检查盲区")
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
