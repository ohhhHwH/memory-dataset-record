"""Optional calibrated MID-360 observations for the GO2 scan.

Both transports use host receipt times. The Livox device uptime and the
Unitree clock cannot be compared without independent clock calibration.
"""
import math
import struct
import time

from ..control.self_filter import body_mask


def calibration(path):
    import yaml

    try:
        config = yaml.safe_load(path.expanduser().read_text(encoding="utf-8"))
        source = config["source_frame"]
        p = list(map(float, config["translation_xyz_m"]))
        q = list(map(float, config["rotation_xyzw"]))
        if (not isinstance(source, str) or not source.strip() or len(p) != 3 or len(q) != 4
                or not all(map(math.isfinite, p+q)) or abs(math.hypot(*q)-1.) > 1e-4):
            raise ValueError("需指定传感器坐标系、三维平移和单位四元数")
        return dict(source_frame=source, translation_xyz_m=p, rotation_xyzw=q)
    except (KeyError, TypeError, ValueError, OSError, yaml.YAMLError) as exc:
        raise ValueError(f"MID-360 到 base_link 的外参无效，{exc}") from exc


class Mid360:
    def __init__(self, config):
        import numpy as np

        self.frame = config["source_frame"]
        self.offset = np.asarray(config["translation_xyz_m"])
        x, y, z, w = np.asarray(config["rotation_xyzw"])/math.hypot(*config["rotation_xyzw"])
        self.rotation = np.array([
            [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        self.channel = self.latest = None
        self.samples = 0
        self.last_stamp = None

    def subscribe(self, node, topic, cleanup):
        from rclpy.qos import qos_profile_sensor_data
        from rosidl_runtime_py.utilities import get_message

        types = dict(node.get_topic_names_and_types()).get(topic, ())
        supported = ("sensor_msgs/msg/PointCloud2", "livox_ros_driver2/msg/CustomMsg")
        if len(types) != 1 or types[0] not in supported:
            raise RuntimeError("MID-360 点云类型缺失或不唯一")
        sub = node.create_subscription(get_message(types[0]), topic, self.receive, qos_profile_sensor_data)
        cleanup.callback(node.destroy_subscription, sub)

    def receive(self, msg):
        import numpy as np

        received = time.time_ns()
        if msg.header.frame_id != self.frame:
            raise RuntimeError("MID-360 点云坐标系与外参不一致")
        stamp = msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
        if stamp and stamp == self.last_stamp:
            return
        self.last_stamp = stamp
        if hasattr(msg, "points"):
            points = np.array([(p.x, p.y, p.z) for p in msg.points], dtype=np.float32).reshape(-1, 3)
        else:
            offsets = {f.name: f.offset for f in msg.fields if f.datatype == 7}
            if any(k not in offsets or not 0 <= offsets[k] <= msg.point_step-4 for k in "xyz"):
                raise RuntimeError("MID-360 点云缺少 XYZ float32")
            points = np.stack([np.ndarray((msg.height, msg.width), ">f4" if msg.is_bigendian else "<f4",
                                         buffer=msg.data, offset=offsets[k], strides=(msg.row_step, msg.point_step))
                               for k in "xyz"], axis=-1).reshape(-1, 3)
        self.latest = received, points

    def _udp(self, now):
        import numpy as np
        from ...mid360 import parse_packet, POINT_FORMATS

        parts = []
        while True:
            try:
                data = self.channel.recv(65536)
            except BlockingIOError:
                break
            if not data:
                break
            received, = struct.unpack_from("<Q", data)
            if not 0 <= now-received <= 100_000_000:
                continue
            packet = parse_packet(data[8:], "points")
            fmt, scale = POINT_FORMATS[packet.data_type]
            width = 4 if packet.data_type == 1 else 2
            xyz = np.ndarray((packet.sample_count, 3), f"<i{width}", buffer=packet.samples,
                             strides=(fmt.size, width))
            parts.append(xyz.astype(np.float32)*scale)
        return np.vstack(parts) if parts else None

    def observations(self, legs, now):
        """Reject invalid zero returns before applying the sensor translation."""
        import numpy as np

        if self.channel is not None:
            points = self._udp(now)
        elif self.latest and 0 <= now-self.latest[0] <= 100_000_000:
            points = self.latest[1]
            self.latest = None
        else:
            return None
        if points is None or not points.size:
            return None
        points = points[np.all(np.isfinite(points), axis=1) & np.any(points != 0, axis=1)]
        xyz = np.einsum("ij,kj->ki", self.rotation, points) + self.offset
        x, y, z = xyz.T
        valid = ~body_mask(x, y, z) & (z > -.21) & (z < .45)
        rejected = legs.classify_xyz(xyz)
        if rejected:
            valid[list(rejected)] = False
        points = xyz[valid]
        self.samples += len(points)
        return points if len(points) else None


def merge_clearance(near, xyz):
    import numpy as np

    x, y = xyz[:, 0], xyz[:, 1]
    for direction, values in (("forward", x[abs(y) < .36]), ("backward", -x[abs(y) < .36]),
                              ("left", y[abs(x) < .51]), ("right", -y[abs(x) < .51])):
        near[direction] = min(near[direction], float(np.min(values[values > 0], initial=math.inf)))
    radius = float(np.min(np.hypot(x, y)))
    for turn in ("turn-left", "turn-right"):
        near[turn] = min(near[turn], radius)
