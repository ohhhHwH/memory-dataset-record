"""Read-only stationary SLAM snapshot with independent raw UTLidar return layers.

The raw cloud is diagnostic only. Nothing in this module publishes velocity or
feeds the raw cloud, accessory labels or unknown points back into navigation.
"""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from ..control.self_filter import LegFilter
from ..control.state import timestamp
from .slam import Slam, map_body_mask


def _data(cloud, frame):
    fields = [(f.name, f.offset, f.datatype) for f in cloud.fields]
    if (cloud.header.frame_id != frame or cloud.height != 1 or cloud.point_step != 32
            or cloud.is_bigendian or len(cloud.data) < cloud.width*32 or fields != [
                ("x", 0, 7), ("y", 4, 7), ("z", 8, 7), ("intensity", 16, 7),
                ("ring", 20, 4), ("time", 24, 7)]):
        raise ValueError(f"不支持的 {frame} 点云布局")
    return np.ndarray((cloud.width, 8), "<f4", buffer=cloud.data)


def rigid_pair(raw, base):
    """Recover the driver transform using common ray times and reflectivity."""
    _, a, b = np.intersect1d(raw[:, 6], base[:, 6], return_indices=True)
    common = (raw[a, 4] == base[b, 4]) & np.isfinite(raw[a, 6])
    p, q = raw[a[common], :3].astype(float), base[b[common], :3].astype(float)
    if len(p) < 3 or not np.isfinite(p+q).all():
        raise ValueError("同帧有效公共射线不足")
    p0, q0 = p.mean(axis=0), q.mean(axis=0)
    u, singular, vt = np.linalg.svd((p-p0).T @ (q-q0))
    rot = u @ vt
    offset = q0 - p0 @ rot
    # A mistimed pair or a different driver layout must not draw guessed hits.
    if (singular[1] < 1e-8 or np.linalg.det(rot) < 0
            or np.max(np.linalg.norm(p @ rot + offset - q, axis=1)) > .001):
        raise ValueError("两路点云无法按刚体变换对齐")
    return rot, offset


def cells(xy, meta):
    """Map world points to map-server rows and columns without clamping."""
    dx, dy = (xy-np.array(meta["origin"][:2])).T
    yaw = meta["origin_yaw"]
    c, s = math.cos(yaw), math.sin(yaw)
    col, row = np.floor(np.array([dx*c+dy*s, dy*c-dx*s])/meta["resolution"]).astype(int)
    keep = (row >= 0) & (row < meta["height"]) & (col >= 0) & (col < meta["width"])
    result = np.zeros((meta["height"], meta["width"]), dtype=np.uint32)
    np.add.at(result, (row[keep], col[keep]), 1)
    return result


class Echoes:
    def __init__(self, slam):
        self.slam = slam
        self.counts = Counter()
        self.hits = []
        self.uncertain = []
        self.legs = LegFilter()

    def pair(self, raw, base):
        slam = self.slam
        if slam.pose is None:
            return
        stamp = timestamp(raw.header.stamp)
        if stamp != timestamp(base.header.stamp):
            return
        src, dst = _data(raw, "utlidar_lidar"), _data(base, "base_link")
        try:
            rot, offset = rigid_pair(src, dst)
        except ValueError:
            self.counts["unaligned"] += 1
            return
        self.counts["pairs"] += 1
        self.counts["raw_points"] += len(src)
        self.counts["base_points"] += len(dst)
        xyz = src[:, :3] @ rot + offset
        x, y, z = xyz.T
        # Use exactly the mapping height band. The 50 cm reference is for
        # highlighting unresolved points only, never for declaring free space.
        visible = (z > -.21) & (z < .45) & np.isfinite(x+y+z)
        body, mounts = slam.self_filter.fixed(xyz)
        leg = np.zeros(len(xyz), dtype=bool)
        anchor = slam.legs.anchor
        t = src[:, 6]
        if (anchor and time.monotonic()-anchor[1] <= .15 and
                np.all((t >= 0) & (t < .1)) and t[-1] > t[0]):
            self.legs.samples = slam.legs.samples.copy()
            times = anchor[1] + (stamp-anchor[0])*1e-9 + t.astype(float)
            leg[list(self.legs.classify_xyz(xyz, times=times, utlidar=True))] = True
        # Include the additional mapping footprint in the green layer, but
        # count it separately from returns matching the smaller fixed body.
        envelope = visible & map_body_mask(xyz) & ~(body | mounts | leg)
        rejected = (visible & (body | mounts | leg)) | envelope
        near = visible & ~rejected & (np.hypot(x, y) <= .5)
        self.counts.update(raw_body=int((visible & body).sum()), raw_envelope=int(envelope.sum()),
                           raw_accessory=int((visible & mounts).sum()),
                           raw_leg=int((visible & leg & ~mounts).sum()), unresolved=int(near.sum()))
        px, py, angle = slam.pose
        c, s = math.cos(angle), math.sin(angle)
        for dest, mask in ((self.hits, rejected), (self.uncertain, near)):
            dest.append(np.column_stack([px+c*x[mask]-s*y[mask], py+s*x[mask]+c*y[mask]]))

    def save(self, path):
        s = self.slam
        if not self.hits or s.observed_grid is None or s.pose is None:
            raise RuntimeError("缺少配对原始点云或 SLAM 地图")
        self_hits, uncertain = np.vstack(self.hits), np.vstack(self.uncertain)
        grid = s.observed_grid
        info, stamp = grid.info, grid.header.stamp
        p, q = info.origin.position, info.origin.orientation
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        a = np.asarray(grid.data, dtype=np.int8).reshape(info.height, info.width)
        meta = dict(stamp=timestamp(stamp)/1e9, frame=grid.header.frame_id, width=info.width,
                    height=info.height, resolution=info.resolution, origin=[p.x, p.y, p.z],
                    origin_yaw=yaw, pose=list(s.pose), matches=s._match_count, known=int((a>=0).sum()),
                    occupied=int((a>=65).sum()), body=s.self_filter.body_count,
                    map_self_hits=s.map_self_hits, unconfirmed_map_hits=s.unconfirmed_map_hits,
                    accessory=s.self_filter.accessory_count, legs=s.legs.count,
                    floor=s.floor.count if s.floor else 0, **self.counts)
        green, other = cells(self_hits, meta), cells(uncertain, meta)
        meta.update(self_cells=int(np.count_nonzero(green)),
                    occupied_overlap=int(np.count_nonzero((green>0) & (a>=65))))
        with path.open("xb") as f:
            np.savez_compressed(f, data=a, self_hits=green, uncertain=other, meta=json.dumps(meta))
        return meta


def capture(path, seconds):
    import rclpy
    from message_filters import Subscriber, TimeSynchronizer
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2

    if path.exists():
        raise FileExistsError(path)
    rclpy.init(args=[])
    node = rclpy.create_node("go2_echo_snapshot", enable_rosout=False, start_parameter_services=False)
    try:
        with Slam(node, f"/go2_init_echo_{os.getpid()}", tracking=True) as slam:
            layers = Echoes(slam)
            streams = [Subscriber(node, PointCloud2, topic, qos_profile=qos_profile_sensor_data)
                       for topic in ("/utlidar/cloud", "/utlidar/cloud_base")]
            sync = TimeSynchronizer(streams, queue_size=10)
            sync.registerCallback(layers.pair)
            deadline = time.monotonic()+seconds
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.02)
                slam.check()
            return layers.save(path)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GO2 原地建图及回波分层，不下发运动命令")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=float, default=25.)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("需要正数采集时长")
    print(json.dumps(capture(args.output, args.seconds), ensure_ascii=False))
