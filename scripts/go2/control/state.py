"""Read-only DDS feedback for the SDK2 controller. No ROS velocity publisher."""
from collections import deque
import json
import math
import time

from .floor import floor_filter
from .self_filter import LegFilter, SelfFilter
from .guard import (Pose, check_arc, check_forward_scans, check_health, check_pivot,
                    check_range, cloud_ranges, remote_active)


def timestamp(stamp):
    if stamp.sec <= 0 or not 0 <= stamp.nanosec < 10**9:
        raise RuntimeError("无效传感器时间戳")
    return stamp.sec * 10**9 + stamp.nanosec


class StaleFeedback(RuntimeError):
    """A required sensor has not delivered a timely sample."""


class StaleCloud(StaleFeedback):
    """Odometry advanced before the executor delivered the next sweep."""


class Monitor:
    def __init__(self, node, deploy, stop_only=False, operator_clear=False, *, tracking=False):
        import yaml
        from nav_msgs.msg import Odometry
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from sensor_msgs.msg import PointCloud2
        from unitree_go.msg import LowState, SportModeState
        from unitree_api.msg import Request

        self.node = node
        self.stamps, self.arrivals = {}, {}
        self.pose = self.sport = self.low = None
        self.odom_history = deque(maxlen=64)
        self.velocity_peak = None
        self.floor = floor_filter()
        self.legs = LegFilter()
        self.self_filter = SelfFilter(self.legs) if not stop_only else None
        self.clouds = []
        self.idle_since = None
        self.stop_only = stop_only
        self.operator_clear = operator_clear
        self.worker_active = False
        self.expected = None
        self.tracking = None
        self.classic_requested = False
        self.classic_count = 0
        self.joint_limits = None
        self.move_seen = False
        self.stop_count = 0
        self.interference = False
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        # At 150 Hz several samples can arrive during one cloud callback.
        # Keep the bracketing samples for the post-stop velocity check.
        odom_qos = QoSProfile(depth=8, reliability=ReliabilityPolicy.BEST_EFFORT) if tracking else qos
        node.create_subscription(Odometry, "/utlidar/robot_odom", self.odom, odom_qos)
        node.create_subscription(Request, "/api/sport/request", self.request, 16)
        if not stop_only:
            profile = yaml.safe_load((deploy / "robonix_manifest.console.yaml").read_text())
            env = profile["env"]
            self.classic_allowed = any(
                item.get("name") == "go2_chassis" and item.get("config", {}).get("preserve_classic_walk") is True
                for item in profile.get("primitive", []))
            self.modes = {int(x) for x in str(env["GO2_ALLOWED_MODES"]).split(",")}
            self.markers = {0} | {int(x) for x in str(env.get("GO2_ALLOWED_STATE_MARKERS", "")).split(",") if x}
            node.create_subscription(SportModeState, "/sportmodestate", self.body, qos)
            node.create_subscription(LowState, "/lowstate", self.joints, qos)
            # Keep the preceding sweep across a single busy executor cycle.
            # A queued cloud must still be fresh on the shared odometry clock.
            scans = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
            node.create_subscription(PointCloud2, "/utlidar/cloud_base", self.cloud, scans)

    def writers(self):
        if not self.stop_only and self.node.count_publishers("/api/sport_lease/request"):
            raise RuntimeError("检测到运动租约发布者")
        return {bytes(p.endpoint_gid) for p in self.node.get_publishers_info_by_topic("/api/sport/request")}

    def request(self, msg):
        # Humble's rclpy callback carries no publisher GID. Check graph changes
        # separately, then compare every observed velocity to the current step.
        api = msg.header.identity.api_id
        if api == 2 and self.worker_active and not msg.header.lease.id:
            return  # SDK2 internal_api.hpp ROBOT_API_ID_INTERNAL_API_NOOP during Init
        if (api == 2049 and self.worker_active and self.classic_requested
                and not msg.header.lease.id and json.loads(msg.parameter) == {"data": True}):
            self.classic_count += 1
            return
        if not self.worker_active or api not in (1003, 1008) or msg.header.lease.id:
            self.interference = True
        if api == 1003:
            self.stop_count += 1
        if api == 1008:
            self.move_seen = True
            data = json.loads(msg.parameter)
            expected = self.expected
            if getattr(self, "tracking", None) is not None:
                expected = self.tracking.popleft()[1] if self.tracking else None
            if expected is None or not all(
                    math.isclose(data[k], value, abs_tol=1e-6)
                    for k, value in zip("xyz", expected)):
                self.interference = True

    def advance(self, key, stamp):
        if stamp < self.stamps.get(key, 0):
            raise RuntimeError(f"{key} 时间倒退")
        if stamp == self.stamps.get(key, 0):
            return False
        self.stamps[key] = stamp
        self.arrivals[key] = time.monotonic()
        return True

    def body(self, msg):
        if self.advance("sport", timestamp(msg.stamp)):
            self.sport = msg

    def joints(self, msg):
        if self.advance("low", msg.tick):
            if remote_active(msg.wireless_remote):
                self.interference = True
            # Lost is a counter. Compare every sample to the preceding sample,
            # including during discovery, instead of treating it as a boolean.
            if self.low is not None and any(
                    a.lost != b.lost for a, b in zip(self.low.motor_state[:12], msg.motor_state[:12])):
                raise RuntimeError("关节通信丢包计数发生变化")
            self.low = msg
            self.legs.update(msg)
            if self.joint_limits is not None:
                for limits, joint in zip(self.joint_limits, msg.motor_state[:12]):
                    limits[0] = min(limits[0], joint.q)
                    limits[1] = max(limits[1], joint.q)

    def start_joint_trace(self):
        self.joint_limits = [[j.q, j.q] for j in self.low.motor_state[:12]]

    def knee_swing(self):
        return [round(hi-lo, 4) for lo, hi in self.joint_limits[2::3]]

    def odom(self, msg):
        last = self.arrivals.get("odom", -math.inf)
        if not self.advance("odom", timestamp(msg.header.stamp)):
            return
        self.legs.note_odom(msg)
        pose = Pose.from_odom(msg)
        now = time.monotonic()
        if self.idle_since is not None:
            x, y, angle = self.idle_origin.delta(pose)
            if now-last > .15 or math.hypot(x, y) > .01 or abs(angle) > .04:
                self.idle_since = None
        if not pose.idle:
            self.idle_since = None
        elif self.idle_since is None:
            self.idle_since = now
            self.idle_origin = pose
        self.pose = pose
        stamp = self.stamps["odom"]
        self.odom_history.append((stamp, pose))
        if self.velocity_peak is not None:
            trigger, samples = self.velocity_peak
            if samples and samples[-1][0] < trigger + 50_000_000:
                samples.append((stamp, pose))

    def cloud(self, msg):
        if self.advance("cloud", timestamp(msg.header.stamp)):
            excluded = self.self_filter.classify(msg)
            if self.floor:
                excluded.update(self.floor.classify(msg))
            nearby = []
            ranges = cloud_ranges(msg, excluded, nearby=nearby)
            self.clouds.append((time.monotonic(), ranges, self.pose, nearby))
            self.clouds = self.clouds[-8:]

    def check_arc(self, v, w):
        now = time.monotonic()
        for stamp, _, _, points in self.clouds:
            if now-stamp <= .4:
                check_arc(points, v, w)

    def ranges(self, *, pivot=None, forward=False, since=None):
        now = time.monotonic()
        recent = [(v, pose, hits) for t, v, pose, hits in self.clouds if now-t <= .40]
        if len(recent) < 2:
            raise StaleCloud("缺少连续点云")
        result = {key: min(r[key] for r, _, _ in recent) for key in recent[0][0]}
        if forward:
            check_forward_scans(((t, r["forward"], hits) for t, r, _, hits in self.clouds
                                 if now-t <= .40), "运控雷达", since=since)
        if pivot:
            check_pivot(result, pivot, self.pose, ((p, h) for _, p, h in recent))
        return result

    def validate(self, action=None):
        now = time.monotonic()
        for k, timeout in (("odom", .15), ("sport", .15), ("low", .2)):
            if now - self.arrivals.get(k, -math.inf) > timeout:
                raise StaleFeedback(f"{k} 缺失或过期")
        if self.interference:
            raise RuntimeError("检测到其他运动请求")
        if now - self.arrivals.get("cloud", -math.inf) > .25:
            raise StaleCloud("cloud 缺失或过期")
        lag = self.stamps["odom"] - self.stamps["cloud"]
        if lag > 250_000_000:
            raise StaleCloud(f"点云采集时间落后于里程计 {lag / 1e6:.1f} ms")
        check_health(self.sport, self.low, self.modes, self.markers)
        if action:
            check_range(self.ranges(), action, operator_clear=self.operator_clear)

    def stopped(self):
        now = time.monotonic()
        return (self.idle_since is not None and now-self.idle_since >= .4
                and now-self.arrivals.get("odom", -math.inf) <= .15)

    def summary(self):
        return dict(floor_pairs=self.floor.count if self.floor else 0, leg_returns=self.legs.count,
                    thigh_occlusions=self.legs.occluded_count,
                    body_returns=self.self_filter.body_count, accessory_returns=self.self_filter.accessory_count,
                    mode=self.sport.mode, marker=self.sport.error_code,
                    height_m=round(self.sport.body_height, 3), battery_pct=self.low.bms_state.soc,
                    stopped=self.stopped(),
                    nearest_returns_m={k: round(v, 3) if math.isfinite(v) else None
                                       for k, v in self.ranges().items()})
