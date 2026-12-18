"""Session-private, online 2D SLAM from the GO2 body cloud and odometry."""
from collections import deque
from contextlib import ExitStack
from copy import copy, deepcopy
import math
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from ..control.floor import floor_filter
from ..control.guard import (HALF_LENGTH, HALF_WIDTH, Obstructed, Pose, Unobserved, check_arc,
                             check_forward_scans, check_pivot, check_range, cloud_ranges)
from ..control.state import timestamp
from ..control.self_filter import LIDAR_X, LegFilter, SelfFilter, body_mask


BEAMS = 720
SYNC_QUEUE = 20
# Minimum range for a projected laser beam in base_link, independent of
# body classification, physical footprint and stopping distance.
MIN_RANGE, MAX_RANGE = .10, 12.
MAP_RESOLUTION = .05
# Sparse distant walls take longer to revisit than the short scan merge window.
SUPPORT_NS = 3_000_000_000
MERGE_NS = 350_000_000
LASER = "go2_init_laser"


class StaleMap(RuntimeError):
    """A missing live update. A parked controller may wait for a fresh match."""


def cover(grid, bounds):
    """Extend a forward-looking SLAM grid to include the robot's path.

    Like service-map-rbnx's map_cover_robot, use only unknown padding. Keep
    every measured cell at its world coordinates, including occupied cells.
    """
    from array import array
    import numpy as np

    info = grid.info
    p, res = info.origin.position, info.resolution
    x0, y0, x1, y1 = bounds
    left = max(0, math.ceil((p.x-x0)/res))
    bottom = max(0, math.ceil((p.y-y0)/res))
    right = max(0, math.ceil((x1-p.x)/res-info.width))
    top = max(0, math.ceil((y1-p.y)/res-info.height))
    if not (left or bottom or right or top):
        return grid
    data = np.frombuffer(grid.data, np.int8).reshape(info.height, info.width)
    out = copy(grid)
    out.info = deepcopy(info)
    out.info.origin.position.x -= left*res
    out.info.origin.position.y -= bottom*res
    out.info.width += left+right
    out.info.height += bottom+top
    out.data = array("b", np.pad(data, ((bottom, top), (left, right)), constant_values=-1).tobytes())
    return out


def isolated_cells(grid):
    """Find single occupied cells with no edge or diagonal neighbour."""
    import numpy as np

    info = grid.info
    data = np.frombuffer(grid.data, dtype=np.int8).reshape(info.height, info.width)
    rows, cols = np.nonzero(data > 0)
    # No wrapping at row boundaries. A lone cell at the map boundary
    # cannot be distinguished from a partially observed surface.
    inner = (rows > 0) & (rows < info.height-1) & (cols > 0) & (cols < info.width-1)
    rows, cols = rows[inner], cols[inner]
    single = np.ones(len(rows), dtype=bool)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                single &= data[rows+dr, cols+dc] <= 0
    return rows[single], cols[single]


def _deskew(cloud, xyz, twist, offset_s):
    """Transform each return at cloud_stamp + time into the paired odometry frame."""
    import numpy as np

    field = next((f for f in cloud.fields if f.name == "time" and f.datatype == 7), None)
    if twist is None or field is None or not 12 <= field.offset <= cloud.point_step-4 or not len(xyz):
        return xyz
    times = np.ndarray((cloud.width,), dtype=xyz.dtype, buffer=cloud.data, offset=field.offset,
                       strides=(cloud.point_step,))
    # Unitree sends increasing relative seconds. Do not guess units or an
    # epoch for drivers that use absolute stamps or unsigned counters.
    if not (0 <= times[0] < times[-1] < 1 and np.all(np.diff(times) >= 0)):
        return xyz
    vx, vy, wz = twist.linear.x, twist.linear.y, twist.angular.z
    if not all(map(math.isfinite, (vx, vy, wz, offset_s))):
        raise RuntimeError("去畸变里程计速度或时间无效")
    dt = times.astype(float)+offset_s
    angle = wz*dt
    c, s = np.cos(angle), np.sin(angle)
    # Constant body twist integrated over each point's time offset, including
    # its straight-line limit. Do not mutate the cloud used by raw guards.
    a = dt*np.sinc(angle/math.pi)
    b = dt*np.sin(angle/2)*np.sinc(angle/math.tau)
    out = xyz.copy()
    x, y = xyz[:, 0], xyz[:, 1]
    out[:, 0] = x*c-y*s+a*vx-b*vy
    out[:, 1] = x*s+y*c+b*vx+a*vy
    return out


def map_body_mask(xyz):
    """Unpadded GO2 footprint at trunk height, in the acquisition body frame."""
    return body_mask(*xyz.T, half_length=HALF_LENGTH, half_width=HALF_WIDTH)


def _project(cloud, floor=(), *, twist=None, offset_s=0., rays=None, self_hits=None):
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
    x, y, _ = _deskew(cloud, xyz, twist, offset_s).T
    if rays is not None:
        _insert(rays, x[valid]-LIDAR_X, y[valid], 0.)
    if self_hits is not None:
        # Classify before deskew, but tag the corresponding deskewed beam.
        # Never substitute a farther return on that beam in the map.
        inside = valid & map_body_mask(xyz)
        _insert(self_hits, x[inside], y[inside], MIN_RANGE)
    return _beams(x[valid], y[valid])


def _insert(ranges, x, y, minimum):
    import numpy as np

    distance = np.hypot(x, y)
    indices = np.rint((np.arctan2(y, x) + math.pi) * (BEAMS / math.tau)).astype(int) % BEAMS
    valid = (distance > minimum) & (distance < MAX_RANGE)
    np.minimum.at(ranges, indices[valid], distance[valid])


def _beams(x, y, minimum=20):
    import numpy as np

    # Karto rejects infinity. A finite max-range placeholder can clear unseen cells.
    ranges = np.full(BEAMS, np.inf, dtype=np.float32)
    _insert(ranges, x, y, MIN_RANGE)
    return ranges.tolist() if np.isfinite(ranges).sum() >= minimum else None


def _supported(x, y, distances, history):
    """Find a prior endpoint within one cell plus beam quantization error."""
    import numpy as np

    found = np.zeros(len(x), dtype=bool)
    if not history or not len(x):
        return found
    previous_x = np.concatenate([u for _, u, _ in history])
    previous_y = np.concatenate([v for _, _, v in history])
    if not len(previous_x):
        return found

    # Bin once per scan. The largest test radius fits in one bin, so search
    # three strips of three bins rather than allocating a beams x history matrix.
    step = math.tau/BEAMS
    side = math.hypot(MAP_RESOLUTION, MAX_RANGE*step)
    col = np.floor(previous_x/side).astype(np.int64)
    stride = col.max()-col.min()+3
    keys = np.floor(previous_y/side).astype(np.int64)*stride + col
    order = keys.argsort()
    centre = np.floor(y/side).astype(np.int64)*stride + np.floor(x/side).astype(np.int64)
    rows = (centre[:, None] + np.array([-stride, 0, stride])).ravel()
    start = np.searchsorted(keys, rows-1, sorter=order)
    count = np.searchsorted(keys, rows+2, sorter=order) - start
    # Expand only candidate pairs and check the actual Euclidean distance.
    current = np.repeat(np.arange(len(rows))//3, count)
    prev = order[np.arange(len(current)) + np.repeat(start-(count.cumsum()-count), count)]
    d2 = (x[current]-previous_x[prev])**2 + (y[current]-previous_y[prev])**2
    tolerance_sq = MAP_RESOLUTION**2 + (distances*step)**2
    found[current[d2 <= tolerance_sq[current]]] = True
    return found


def _command(namespace):
    from ament_index_python.packages import get_package_prefix

    exe = Path(get_package_prefix("slam_toolbox")) / "lib/slam_toolbox/async_slam_toolbox_node"
    args = [str(exe), "--ros-args", "-r", "__ns:=" + namespace]
    # These four Humble topics use absolute names even when __ns is set.
    for topic in ("/tf", "/tf_static", "/map", "/map_metadata"):
        args.extend(["-r", topic + ":=" + namespace + topic])
    # Stay in mapping mode when continuing a previously saved graph.
    params = {
        "mode": "mapping", "use_map_saver": "false", "enable_interactive_mode": "false",
        "scan_topic": namespace + "/slam_scan", "map_frame": "map", "odom_frame": "odom",
        "base_frame": "base_link", "resolution": MAP_RESOLUTION, "max_laser_range": MAX_RANGE,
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

    def __init__(self, node, namespace: str, *, tracking=False, resume=None, initial_pose=None):
        if not re.fullmatch(r"/go2_init_[A-Za-z0-9_]+", namespace):
            raise ValueError("需要独立的 /go2_init_<id> 命名空间")
        self.node, self.namespace = node, namespace
        self.tracking = tracking
        self.resume, self.initial_pose = resume, initial_pose
        self._loading = resume is not None
        self.confirmed_odom = None
        self.verified_start_turn = False
        self._bounds = None
        self.mid360 = None
        # Humble stamps map->odom at the last input scan plus transform_timeout.
        # Maintain overlap with live odometry even while Nav2 slows or pivots.
        self._match_interval = .2 if tracking else 1.
        self.grid = self._odom = self._correction = None
        self.pose_stamp = None
        self._pending = deque(maxlen=32)
        self._still_scans = deque(maxlen=6)
        self._moving_scans = deque(maxlen=4)
        self._map_hits = deque(maxlen=48)  # 3 s of UTLidar scans at 16 Hz
        self.map_self_hits = 0
        self.unconfirmed_map_hits = 0
        self.isolated_cleared = 0
        self.isolated_candidates = 0
        self._near = deque(maxlen=10)
        self._recent = deque(maxlen=10)
        self.floor = floor_filter()
        self._floor_scans = deque(maxlen=SYNC_QUEUE)
        self.legs = LegFilter()
        self.self_filter = SelfFilter(self.legs)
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
            if typ is Odometry:
                # Record arrival before the synchronizer queues this message.
                stream.registerCallback(self.legs.note_odom)
            elif self.floor:
                # A cloud with no matching odometry can still supply the
                # opposite sweep needed to check the next floor return.
                stream.registerCallback(self._observe_floor)
            streams.append(stream)
        sync = ApproximateTimeSynchronizer(streams, queue_size=SYNC_QUEUE, slop=.05)
        sync.registerCallback(self._on_pair)
        self._client = node.create_client(SerializePoseGraph, ns + "/slam_toolbox/serialize_map")
        self._cleanup.callback(node.destroy_client, self._client)
        self._started = time.monotonic()
        # Stay in the worker's process group so its supervisor can also reap
        # this process if the worker stops responding.
        self._process = subprocess.Popen(_command(ns), stdin=subprocess.DEVNULL, stdout=sys.stderr)
        self._cleanup.callback(self._stop)
        if self._loading:
            self._restore()

    def _restore(self):
        import rclpy
        from slam_toolbox.srv import DeserializePoseGraph

        service = self.namespace + "/slam_toolbox/deserialize_map"
        client = self.node.create_client(DeserializePoseGraph, service)
        try:
            request = DeserializePoseGraph.Request()
            request.filename = str(self.resume)
            request.match_type = request.START_AT_FIRST_NODE
            if self.initial_pose is not None:
                request.match_type = request.START_AT_GIVEN_POSE
                request.initial_pose.x, request.initial_pose.y, request.initial_pose.theta = self.initial_pose
            if not client.wait_for_service(timeout_sec=8.):
                raise RuntimeError("SLAM 续建服务未就绪")
            pending = client.call_async(request)
            rclpy.spin_until_future_complete(self.node, pending, timeout_sec=12.)
            if not pending.done() or pending.result() is None:
                raise RuntimeError("SLAM 位姿图恢复失败")
            self._started = time.monotonic()
            self._loading = False
        finally:
            self.node.destroy_client(client)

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

    def _observe_floor(self, cloud):
        excluded = self.floor.classify(cloud)
        self._floor_scans.append((cloud, excluded, self.floor.warming_up))

    def _floor_for(self, cloud):
        # The synchronizer forwards the same message object. Never transfer
        # indices between scans, even if their timestamps are identical.
        for original, excluded, warming_up in reversed(self._floor_scans):
            if original is cloud:
                return excluded, warming_up
        return (), False

    def _on_pair(self, cloud, odom):
        from sensor_msgs.msg import LaserScan

        if self._loading:
            return

        # Compare uncorrected source stamps only to one another. Both outgoing
        # messages share a single stamp in the local clock used by slam_toolbox.
        stamps = timestamp(cloud.header.stamp), timestamp(odom.header.stamp)
        if any(t <= previous for t, previous in zip(stamps, self._last_source)):
            return
        self._last_source = stamps
        pose = Pose.from_odom(odom)
        excluded = self.self_filter.classify(cloud)
        floor, warming_up = self._floor_for(cloud)
        if warming_up:
            return
        excluded.update(floor)
        import numpy as np
        rays = np.full(BEAMS, np.inf) if self.tracking else None
        self_hits = np.full(BEAMS, np.inf, dtype=np.float32)
        ranges = _project(cloud, excluded, twist=odom.twist.twist, offset_s=(stamps[0]-stamps[1])*1e-9,
                          rays=rays, self_hits=self_hits)
        # A scan can have too few distinct beams for SLAM while still
        # measuring a nearby obstruction or crossing the forward corridor.
        nearby = []
        near = cloud_ranges(cloud, excluded, nearby=nearby)
        if self.mid360 is not None:
            from .fusion import merge_clearance
            extra = self.mid360.observations(self.self_filter, time.time_ns())
            if extra is not None:
                merge_clearance(near, extra)
                nearby.extend(extra[(abs(extra[:, 0]) < .75) & (abs(extra[:, 1]) < .75), :2].tolist())
                if ranges is not None:
                    inside = extra[map_body_mask(extra)]
                    _insert(self_hits, inside[:, 0], inside[:, 1], MIN_RANGE)
                    other = _beams(extra[:, 0], extra[:, 1], minimum=0)
                    ranges = list(map(min, ranges, other))
        received = time.monotonic()
        self._near.append((received, near))
        if rays is not None:
            if ranges is None:
                rays.fill(np.inf)  # Sparse scans cannot clear unknown map cells.
            self._recent.append((received, pose, rays, nearby))
        if ranges is None:
            return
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
        keyframe = self._mapping_ranges(stamps[0], pose, ranges, self_hits)
        self.pose_stamp = scan.header.stamp
        self._odom = pose
        self._seen["同步点云和里程计"] = time.monotonic()
        if not any(map(math.isfinite, keyframe)):
            return
        # Record all /scan messages. Feed the mapper through startup, then
        # integrate short translations, in-place turns and periodic stationary
        # samples. Retry until /pose confirms the scan was actually accepted.
        if (self._match_count < 2 or self._moved()
                or time.monotonic() - self._seen["SLAM 匹配"] >= self._match_interval):
            self._pending.append((timestamp(scan.header.stamp), pose))
            scan.ranges = keyframe
            self._slam_scan.publish(scan)

    def _mapping_ranges(self, stamp, pose, ranges, self_hits):
        """Require independent observations of each endpoint before SLAM fusion.

        Positions are in odom, so a turn can move a wall to a different beam.
        The confirmation window holds only original observations. Older ranges
        never enter the keyframe through this window or vote for themselves.
        """
        import numpy as np

        history = self._map_hits
        if history and not 0 < stamp-history[-1][0] <= MERGE_NS:
            history.clear()
            self._still_scans.clear()
            self._moving_scans.clear()
        while history and stamp-history[0][0] > SUPPORT_NS:
            history.popleft()

        scan = np.asarray(ranges)
        seen = np.isfinite(scan)
        body = seen & (self_hits == scan)
        self.map_self_hits += int(body.sum())
        indices = np.flatnonzero(seen & ~body)
        distances = scan[indices]
        angles = indices * (math.tau/BEAMS) - math.pi + pose.yaw
        x = pose.x + distances*np.cos(angles)
        y = pose.y + distances*np.sin(angles)
        pending = ~_supported(x, y, distances, history)
        history.append((stamp, x, y))
        self.unconfirmed_map_hits += int(pending.sum())

        blocked = body.copy()
        blocked[indices[pending]] = True
        single = np.where(blocked, np.inf, scan)
        merged = self._keyframe_ranges(stamp, pose, single.tolist())
        # Never clear through an occlusion, including via a cached wall.
        for index in np.flatnonzero(blocked):
            merged[index] = math.inf
        return merged

    def _keyframe_ranges(self, stamp, pose, ranges):
        """Fill holes in SLAM keyframes, leaving Nav2's live scan unmerged."""
        if not pose.idle:
            self._still_scans.clear()
            return self._merge_motion(stamp, pose, ranges)
        self._moving_scans.clear()
        while self._still_scans:
            start, previous, _ = self._still_scans[0]
            dx, dy, angle = previous.delta(pose)
            if (0 <= stamp-start <= MERGE_NS and
                    math.hypot(dx, dy) < .003 and abs(angle) < .002):
                break
            self._still_scans.popleft()
        self._still_scans.append((stamp, pose, ranges))
        if len(self._still_scans) == 1:
            return ranges
        return list(map(min, *(row for _, _, row in self._still_scans)))

    def _merge_motion(self, stamp, pose, ranges):
        if len(ranges) != BEAMS:
            self._moving_scans.clear()
            return ranges
        import numpy as np

        history = self._moving_scans
        while history and not 0 < stamp-history[0][0] <= MERGE_NS:
            history.popleft()
        current = np.asarray(ranges)
        indices = np.flatnonzero(np.isfinite(current))
        angles = indices*(math.tau/len(current))-math.pi
        history.append((stamp, pose, current[indices]*np.cos(angles), current[indices]*np.sin(angles)))
        if len(history) == 1:
            return ranges
        previous = np.full(BEAMS, np.inf)
        for t, old, x, y in history:
            if t == stamp:
                continue
            dx, dy, yaw = pose.delta(old)
            c, s = math.cos(yaw), math.sin(yaw)
            beams = _beams(dx+c*x-s*y, dy+s*x+c*y)
            if beams is not None:
                np.minimum(previous, beams, out=previous)
        return np.where(np.isfinite(current), current, previous).tolist()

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

    def check_clearance(self, action, *, since=None):
        """Require current raw returns for the proposed action before dispatch."""
        now = time.monotonic()
        values = [row[action] for t, row in self._near if now-t <= .4]
        if len(values) < 2 or now-self._near[-1][0] > .25:
            raise StaleMap("运动前缺少连续新鲜点云")
        if self.tracking and action.startswith("turn-"):
            scans = ((p, hits) for t, p, _, hits in self._recent if now-t <= .4)
            check_pivot({action: min(values)}, action, self._odom, scans)
        elif self.tracking and action == "forward":
            points = {t: hits for t, _, _, hits in self._recent if now-t <= .4}
            check_forward_scans(((t, row[action], points.get(t, ())) for t, row in self._near
                                 if now-t <= .4), "建图雷达", since=since)
        else:
            check_range({action: min(values)}, action)

    def check_motion_ready(self):
        if self._correction_fault and not self.tracking:
            raise RuntimeError(self._correction_fault)
        if self.pose is None or self.grid is None or self._match_count < 2:
            raise RuntimeError("SLAM 尚无连续匹配，禁止移动")

    def check_sweep(self, v, w):
        from .planner import sweep_clear
        from .search import XY_GOAL_TOLERANCE_M
        if self._correction_fault:
            raise Obstructed(self._correction_fault)
        now = time.monotonic()
        for stamp, _, _, nearby in self._recent:
            if now-stamp <= .4:
                check_arc(nearby, v, w)
        origin = self.map_pose(self.confirmed_odom)
        # An on-site rotation check only covers a pivot at the start.
        # Retire it permanently on departure. Never cover translation,
        # occupied cells or live returns with this observation.
        if self.verified_start_turn and (v or not origin or
                math.dist(self.pose[:2], origin[:2]) >= XY_GOAL_TOLERANCE_M):
            self.verified_start_turn = False
        conflict = {}
        if not sweep_clear(self.grid, self.pose, v, w, confirmed_origin=origin,
                           verified_pivot=self.verified_start_turn,
                           observed=self._ray_coverage, conflict=conflict):
            detail = (f"格 ({conflict['col']},{conflict['row']}) 值 {conflict['value']}，"
                      f"base_link x={conflict['x']:.3f} y={conflict['y']:.3f}")
            if conflict["kind"] == "unknown":
                raise Unobserved(f"机身扫掠区缺少有效射线，{detail}")
            raise Obstructed(f"机身扫掠区存在占据格，{detail}")

    def _observed(self, x, y, resolution):
        return bool(self._ray_coverage(x, y, resolution).all())

    def _ray_coverage(self, x, y, resolution, *, clearing=False):
        """Only real rays crossing each unknown cell can cover a lagging grid."""
        import numpy as np

        now = time.monotonic()
        votes = np.zeros(len(x), dtype=np.int32)
        hit = np.zeros(len(x), dtype=bool)
        for stamp, old, rays, _ in reversed(self._recent):
            if now-stamp > .25:
                break
            dx, dy, yaw = old.delta(self._odom)
            c, s = math.cos(yaw), math.sin(yaw)
            a, b = dx+c*x-s*y-LIDAR_X, dy+s*x+c*y
            distance = np.hypot(a, b)
            beam = (np.arctan2(b, a)+math.pi)*(BEAMS/math.tau)
            seen = np.zeros(len(x), dtype=bool)
            for offset in (0, -1, 1):
                index = np.rint(beam).astype(int)+offset
                reach = rays[index % BEAMS]
                error = (abs(index-beam)+.5)*(math.tau/BEAMS)*distance
                seen |= (np.isfinite(reach) & (reach > distance+resolution/math.sqrt(2))
                         & (error < resolution/2))
                if clearing:
                    hit |= np.abs(reach-distance) <= resolution/math.sqrt(2)
            votes += seen
            if not clearing and votes.all():
                break
        return (votes >= 2) & ~hit if clearing else votes > 0

    def _navigation_grid(self, grid):
        """Clear isolated speckle only when different raw scans see through it."""
        import numpy as np
        from array import array

        rows, cols = isolated_cells(grid)
        self.isolated_candidates += len(rows)
        if not len(rows):
            return grid
        x, y, yaw = self.pose
        origin, res = grid.info.origin.position, grid.info.resolution
        dx, dy = origin.x+(cols+.5)*res-x, origin.y+(rows+.5)*res-y
        c, s = math.cos(yaw), math.sin(yaw)
        clear = self._ray_coverage(c*dx+s*dy, c*dy-s*dx, res, clearing=True)
        if not clear.any():
            return grid
        nav = copy(grid)
        nav.data = array("b", grid.data)
        cells = np.frombuffer(nav.data, dtype=np.int8).reshape(grid.info.height, grid.info.width)
        cells[rows[clear], cols[clear]] = 0
        self.isolated_cleared += int(clear.sum())
        return nav

    @property
    def pose(self):
        return self.map_pose(self._odom)

    def map_pose(self, p):
        if self._correction is None or p is None:
            return None
        x, y, yaw = self._correction
        c, s = math.cos(yaw), math.sin(yaw)
        return (x + c*p.x - s*p.y, y + s*p.x + c*p.y, math.remainder(yaw+p.yaw, math.tau))

    def _on_grid(self, grid):
        if (grid.header.frame_id != "map" or not grid.info.resolution > 0
                or len(grid.data) != grid.info.width * grid.info.height):
            raise RuntimeError("无效的 SLAM 栅格")
        # A periodic republish of the previous grid cannot confirm a turn.
        if any(cell >= 0 for cell in grid.data):
            if self.tracking and self.pose is not None:
                x, y, _ = self.pose
                a, b, c, d = self._bounds or (x, y, x, y)
                self._bounds = min(a, x-.5), min(b, y-.5), max(c, x+.5), max(d, y+.5)
                grid = cover(grid, self._bounds)
                grid = self._navigation_grid(grid)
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
                raise StaleMap("SLAM 数据缺失或超时：" + name)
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
