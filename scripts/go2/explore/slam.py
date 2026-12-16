"""Session-private, online 2D SLAM from the GO2 body cloud and odometry."""
from collections import deque
from contextlib import ExitStack
from copy import copy
import math
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from ..control.floor import floor_filter
from ..control.guard import Obstructed, Pose, check_range, cloud_ranges
from ..control.state import timestamp
from ..control.self_filter import LegFilter, body_mask


BEAMS = 720
# Keep returns just outside the 22 cm body half-width. A larger minimum
# could let a distant return hide the nearer side obstacle in the same beam.
MIN_RANGE, MAX_RANGE = .22, 12.
LASER = "go2_init_laser"


def _project(cloud, floor=()):
    """Nearest return per half-degree beam. Leave unobserved sectors unknown."""
    import numpy as np

    if (cloud.header.frame_id != "base_link" or cloud.height != 1
            or cloud.point_step < 12 or len(cloud.data) < cloud.width * cloud.point_step
            or [(f.name, f.offset, f.datatype) for f in cloud.fields[:3]]
            != [("x", 0, 7), ("y", 4, 7), ("z", 8, 7)]):
        raise RuntimeError("建图点云必须为 base_link 单行 XYZ float32")
    xyz = np.ndarray((cloud.width, 3), dtype=">f4" if cloud.is_bigendian else "<f4",
                     buffer=cloud.data, strides=(cloud.point_step, 4))
    x, y, z = xyz.T
    valid = (np.isfinite(xyz).all(axis=1) & ~body_mask(x, y, z)
             & (z > -.21) & (z < .45))
    if floor:
        valid[list(floor)] = False
    x, y = x[valid], y[valid]
    distance = np.hypot(x, y)
    indices = np.rint((np.arctan2(y, x) + math.pi) * (BEAMS / math.tau)).astype(int) % BEAMS
    valid = (distance > MIN_RANGE) & (distance < MAX_RANGE)
    # Karto rejects infinity. A finite max-range placeholder can clear unseen cells.
    ranges = np.full(BEAMS, np.inf, dtype=np.float32)
    np.minimum.at(ranges, indices[valid], distance[valid])
    return ranges.tolist() if np.isfinite(ranges).sum() >= 20 else None


def _command(namespace):
    from ament_index_python.packages import get_package_prefix

    exe = Path(get_package_prefix("slam_toolbox")) / "lib/slam_toolbox/async_slam_toolbox_node"
    args = [str(exe), "--ros-args", "-r", "__ns:=" + namespace]
    # These four Humble topics use absolute names even when __ns is set.
    for topic in ("/tf", "/tf_static", "/map", "/map_metadata"):
        args.extend(["-r", topic + ":=" + namespace + topic])
    # Follow service-map-rbnx's online mapping profile. No map_file_name,
    # deserialize call or localization mode. Accept short steps and turns.
    params = {
        "mode": "mapping", "use_map_saver": "false", "enable_interactive_mode": "false",
        "scan_topic": namespace + "/slam_scan", "map_frame": "map", "odom_frame": "odom",
        "base_frame": "base_link", "resolution": .05, "max_laser_range": MAX_RANGE,
        "min_laser_range": MIN_RANGE, "transform_publish_period": .05,
        "transform_timeout": .5,
        "map_update_interval": .5, "minimum_time_interval": .05,
        # Humble 2.6.10 rejects pure turns before checking heading if this
        # distance is nonzero. Gate both axes in the bridge instead.
        "minimum_travel_distance": 0., "minimum_travel_heading": .025,
        # Short, odometry-triggered keyframes in corridors. Long parallel walls
        # and sparse rotating scans can otherwise yield a distant false match.
        "correlation_search_space_dimension": .04, "correlation_search_space_resolution": .01,
        "distance_variance_penalty": .04, "angle_variance_penalty": .04,
        "coarse_search_angle_offset": .035, "coarse_angle_resolution": .0175,
        "use_response_expansion": "false",
        "scan_buffer_size": 30, "scan_buffer_maximum_scan_distance": 3.,
        "link_match_minimum_response_fine": .15, "loop_search_maximum_distance": 3.,
        "loop_match_minimum_response_fine": .5, "loop_match_minimum_response_coarse": .4,
        "loop_match_maximum_variance_coarse": 2., "stack_size_to_use": 40000000,
        "min_pass_through": 0,  # Give the stationary first scan a visible grid.
    }
    for name, value in params.items():
        args.extend(["-p", f"{name}:={value}"])
    return args


def _transform(stamp, parent, child, x=0., y=0., yaw=0.):
    from geometry_msgs.msg import TransformStamped
    from tf2_msgs.msg import TFMessage

    msg = TransformStamped()
    msg.header.frame_id, msg.child_frame_id, msg.header.stamp = parent, child, stamp
    msg.transform.translation.x, msg.transform.translation.y = x, y
    msg.transform.rotation.z, msg.transform.rotation.w = math.sin(yaw/2), math.cos(yaw/2)
    return TFMessage(transforms=[msg])


class Slam:
    """Spin the supplied node while this context owns the private SLAM process."""

    def __init__(self, node, namespace: str, *, tracking=False):
        if not re.fullmatch(r"/go2_init_[A-Za-z0-9_]+", namespace):
            raise ValueError("需要独立的 /go2_init_<id> 命名空间")
        self.node, self.namespace = node, namespace
        # Humble stamps map->odom at the last input scan plus transform_timeout.
        # Maintain overlap with live odometry even while Nav2 slows or pivots.
        self._match_interval = .2 if tracking else 1.
        self.grid = self._odom = self._correction = None
        self.pose_stamp = None
        self._pending = deque(maxlen=32)
        self._still_scans = deque(maxlen=6)
        self._near = deque(maxlen=10)
        self.floor = floor_filter()
        self.legs = LegFilter()
        self.leg_returns = 0
        self._correction_fault = None
        self._matched = None
        self._match_count = 0
        self._matched_stamp = self._grid_match_stamp = 0
        self._last_source = (0, 0)
        self._seen = {}
        self._cleanup = ExitStack()

    def __enter__(self):
        try:
            self._start()
            return self
        except BaseException:
            self._cleanup.close()
            raise

    def __exit__(self, *exc):
        self._cleanup.close()

    def _start(self):
        from geometry_msgs.msg import PoseWithCovarianceStamped
        from message_filters import ApproximateTimeSynchronizer, Subscriber
        from nav_msgs.msg import OccupancyGrid, Odometry
        from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
        from sensor_msgs.msg import LaserScan, PointCloud2
        from slam_toolbox.srv import SerializePoseGraph
        from tf2_msgs.msg import TFMessage

        node, ns = self.node, self.namespace
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._tf = node.create_publisher(TFMessage, ns + "/tf", 100)
        self._cleanup.callback(node.destroy_publisher, self._tf)
        static = node.create_publisher(TFMessage, ns + "/tf_static", latched)
        self._cleanup.callback(node.destroy_publisher, static)
        static.publish(_transform(node.get_clock().now().to_msg(), "base_link", LASER))
        self._scan = node.create_publisher(LaserScan, ns + "/scan", 5)
        self._nav_odom = node.create_publisher(Odometry, ns + "/odom", 5)
        self._cleanup.callback(node.destroy_publisher, self._nav_odom)
        try:
            from unitree_go.msg import LowState
        except ImportError:
            pass  # A sensor-only ROS replay can lack the Unitree IDL.
        else:
            low = node.create_subscription(LowState, "/lowstate", self.legs.update, qos_profile_sensor_data)
            self._cleanup.callback(node.destroy_subscription, low)
        self._cleanup.callback(node.destroy_publisher, self._scan)
        self._slam_scan = node.create_publisher(LaserScan, ns + "/slam_scan", 5)
        self._cleanup.callback(node.destroy_publisher, self._slam_scan)
        for typ, topic, callback, qos in ((TFMessage, "/tf", self._on_tf, 100),
                                          (PoseWithCovarianceStamped, "/pose", self._on_match, 10),
                                          (OccupancyGrid, "/map", self._on_grid, latched)):
            sub = node.create_subscription(typ, ns + topic, callback, qos)
            self._cleanup.callback(node.destroy_subscription, sub)
        streams = []
        for typ, topic in ((PointCloud2, "/utlidar/cloud_base"), (Odometry, "/utlidar/robot_odom")):
            stream = Subscriber(node, typ, topic, qos_profile=qos_profile_sensor_data)
            self._cleanup.callback(node.destroy_subscription, stream.sub)
            streams.append(stream)
        sync = ApproximateTimeSynchronizer(streams, queue_size=20, slop=.05)
        sync.registerCallback(self._on_pair)
        self._client = node.create_client(SerializePoseGraph, ns + "/slam_toolbox/serialize_map")
        self._cleanup.callback(node.destroy_client, self._client)
        self._started = time.monotonic()
        # Stay in the worker's process group so its supervisor can also reap
        # this process if the worker stops responding.
        self._process = subprocess.Popen(_command(ns), stdin=subprocess.DEVNULL, stdout=sys.stderr)
        self._cleanup.callback(self._stop)

    def _stop(self):
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
            if self._process.poll() is not None:
                return
            self._process.send_signal(sig)
            try:
                self._process.wait(timeout=2)
                return
            except subprocess.TimeoutExpired:
                continue

    def _on_pair(self, cloud, odom):
        from sensor_msgs.msg import LaserScan

        # Compare uncorrected source stamps only to one another. Both outgoing
        # messages share a single stamp in the local clock used by slam_toolbox.
        stamps = timestamp(cloud.header.stamp), timestamp(odom.header.stamp)
        if any(t <= previous for t, previous in zip(stamps, self._last_source)):
            return
        pose = Pose.from_odom(odom)
        excluded = self.legs.classify(cloud)
        self.leg_returns += len(excluded)
        if self.floor:
            excluded.update(self.floor.classify(cloud))
        if self.floor and not self.floor.ready:
            return
        ranges = _project(cloud, excluded)
        if ranges is None:
            return
        self._near.append((time.monotonic(), cloud_ranges(cloud, excluded)))
        scan = LaserScan()
        scan.header.frame_id, scan.header.stamp = LASER, self.node.get_clock().now().to_msg()
        scan.angle_min, scan.angle_increment = -math.pi, math.tau / BEAMS
        scan.angle_max = scan.angle_min + (BEAMS - 1) * scan.angle_increment
        scan.range_min, scan.range_max, scan.ranges = MIN_RANGE, MAX_RANGE, ranges
        self._tf.publish(_transform(scan.header.stamp, "odom", "base_link", pose.x, pose.y, pose.yaw))
        local_odom = copy(odom)
        local_odom.header = copy(odom.header)
        local_odom.header.stamp = scan.header.stamp
        self._nav_odom.publish(local_odom)
        self._scan.publish(scan)
        keyframe = self._keyframe_ranges(stamps[0], pose, ranges)
        self.pose_stamp = scan.header.stamp
        self._last_source, self._odom = stamps, pose
        self._seen["同步点云和里程计"] = time.monotonic()
        # Record all /scan messages. Feed the mapper through startup, then
        # integrate short translations, in-place turns and periodic stationary
        # samples. Retry until /pose confirms the scan was actually accepted.
        if (self._match_count < 2 or self._moved()
                or time.monotonic() - self._seen["SLAM 匹配"] >= self._match_interval):
            self._pending.append((timestamp(scan.header.stamp), pose))
            scan.ranges = keyframe
            self._slam_scan.publish(scan)

    def _keyframe_ranges(self, stamp, pose, ranges):
        """Fill sparse beams only at standstill. Keep the closest real return."""
        if not pose.idle:
            self._still_scans.clear()
            return ranges
        while self._still_scans:
            start, previous, _ = self._still_scans[0]
            dx, dy, angle = previous.delta(pose)
            if (0 <= stamp-start <= 350_000_000 and
                    math.hypot(dx, dy) < .003 and abs(angle) < .002):
                break
            self._still_scans.popleft()
        self._still_scans.append((stamp, pose, ranges))
        if len(self._still_scans) == 1:
            return ranges
        return list(map(min, *(row for _, _, row in self._still_scans)))

    def _moved(self):
        if self._matched is None:
            return True
        dx, dy, yaw = self._matched.delta(self._odom)
        return math.hypot(dx, dy) >= .015 or abs(yaw) >= .025

    def _on_match(self, msg):
        stamp = timestamp(msg.header.stamp)
        while self._pending and self._pending[0][0] <= stamp:
            sent, pose = self._pending.popleft()
            if sent == stamp:
                self._matched = pose
                self._matched_stamp = stamp
                self._match_count += 1
                self._seen["SLAM 匹配"] = time.monotonic()

    def _on_tf(self, msg):
        for t in msg.transforms:
            if (t.header.frame_id, t.child_frame_id) == ("map", "odom"):
                p, q = t.transform.translation, t.transform.rotation
                yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
                if not all(map(math.isfinite, (p.x, p.y, yaw))):
                    raise RuntimeError("无效的 SLAM map→odom")
                # Compare both map transforms at the *same* odometry pose.
                # Neither real movement nor distance to the odom origin counts
                # as a localization jump.
                before = self.pose
                self._correction = p.x, p.y, yaw
                if before is not None and self._correction_fault is None:
                    after = self.pose
                    shift = math.dist(before[:2], after[:2])
                    angle = abs(math.remainder(after[2]-before[2], math.tau))
                    if shift > .05 or angle > .05:
                        self._correction_fault = f"SLAM 校正跳变 {shift:.3f} m / {angle:.3f} rad"
                self._seen["map→odom"] = time.monotonic()

    def check_clearance(self, action):
        """Require current raw returns for the proposed action before dispatch."""
        now = time.monotonic()
        values = [row[action] for t, row in self._near if now-t <= .4]
        if len(values) < 2 or now-self._near[-1][0] > .25:
            raise RuntimeError("运动前缺少连续新鲜点云")
        check_range({action: min(values)}, action)

    def check_motion_ready(self):
        if self._correction_fault:
            raise RuntimeError(self._correction_fault)
        if self.pose is None or self.grid is None or self._match_count < 2:
            raise RuntimeError("SLAM 尚无连续匹配，禁止移动")

    def check_sweep(self, v, w):
        from .planner import sweep_clear
        if not sweep_clear(self.grid, self.pose, v, w):
            raise Obstructed("机身即将扫过占据格或未观测区域")

    @property
    def pose(self):
        if self._correction is None or self._odom is None:
            return None
        x, y, yaw = self._correction
        c, s, p = math.cos(yaw), math.sin(yaw), self._odom
        return (x + c*p.x - s*p.y, y + s*p.x + c*p.y, math.remainder(yaw+p.yaw, math.tau))

    def _on_grid(self, grid):
        if (grid.header.frame_id != "map" or not grid.info.resolution > 0
                or len(grid.data) != grid.info.width * grid.info.height):
            raise RuntimeError("无效的 SLAM 栅格")
        # A periodic republish of the previous grid cannot confirm a turn.
        if any(cell >= 0 for cell in grid.data):
            self.grid = grid
            if not self._moved():
                self._grid_match_stamp = min(self._matched_stamp, timestamp(grid.header.stamp))
            self._seen["栅格"] = time.monotonic()

    def updated_since(self, stamp):
        return self._grid_match_stamp > stamp

    def check(self):
        if self._process.poll() is not None:
            raise RuntimeError(f"slam_toolbox 已退出，状态 {self._process.returncode}")
        now = time.monotonic()
        for name, limit in (("同步点云和里程计", .8), ("map→odom", 1.), ("SLAM 匹配", 2.5), ("栅格", 2.)):
            if ((name not in self._seen and now - self._started > 8.)
                    or (name in self._seen and now - self._seen[name] > limit)):
                raise RuntimeError("SLAM 数据缺失或超时：" + name)
        if (self.grid is not None or now - self._started > 8.) and not self._client.service_is_ready():
            raise RuntimeError("SLAM 序列化服务不可用")

    def save(self, prefix: Path):
        import rclpy
        from slam_toolbox.srv import SerializePoseGraph

        self.check()
        if self.grid is None or self.pose is None:
            raise RuntimeError("SLAM 尚未就绪")
        prefix = prefix.absolute()
        files = [Path(str(prefix) + suffix) for suffix in (".posegraph", ".data")]
        if any(path.exists() for path in files):
            raise RuntimeError("拒绝覆盖已有位姿图")
        prefix.parent.mkdir(parents=True, exist_ok=True)
        request = SerializePoseGraph.Request(filename=str(prefix))
        future = self._client.call_async(request)
        deadline = time.monotonic() + 8.
        while not future.done():
            if not rclpy.ok() or time.monotonic() >= deadline:
                future.cancel()
                raise RuntimeError("保存位姿图超时或中断")
            rclpy.spin_once(self.node, timeout_sec=.05)
            self.check()
        if (future.result().result != SerializePoseGraph.Response.RESULT_SUCCESS
                or not all(p.is_file() and p.stat().st_size for p in files)):
            raise RuntimeError("未能生成完整的 SLAM 位姿图")
