"""Paired-sweep floor consistency for this GO2's base_link UTLidar only.

Opt in on verified level floors. A downward-range anomaly on one half of
the mirror scan must be contradicted both along the ray and at the footprint
by the opposite sweep. No filled ranges or synthetic free-space returns.
"""
from collections import deque
import os

from .self_filter import LIDAR_X


def floor_filter():
    return FloorPairs() if os.getenv("GO2_PAIRED_SWEEP_FLOOR") == "1" else None


class FloorPairs:
    def __init__(self):
        self.history = deque(maxlen=7)
        self.count = 0

    def classify(self, cloud):
        import numpy as np
        if (cloud.header.frame_id != "base_link" or cloud.point_step != 32 or
                cloud.is_bigendian or cloud.height != 1 or cloud.width < 32 or
                [(f.name, f.offset, f.datatype) for f in cloud.fields] !=
                [('x', 0, 7), ('y', 4, 7), ('z', 8, 7), ('intensity', 16, 7),
                 ('ring', 20, 4), ('time', 24, 7)]):
            self.history.clear()
            return set()
        stamp = cloud.header.stamp.sec * 10**9 + cloud.header.stamp.nanosec
        if self.history and not 0 < stamp-self.history[-1][0] < 155_000_000:
            self.history.clear()
        while self.history and stamp-self.history[0][0] > 365_000_000:
            self.history.popleft()
        data = np.ndarray((cloud.width, 8), '<f4', buffer=cloud.data)
        xyz = data[:, :3]
        x, y, z = xyz.T
        # Measured rigid transform from paired raw/cloud_base points.
        v = xyz - np.array([LIDAR_X, 0., 0.], np.float32)
        d = np.linalg.norm(v, axis=1)
        az = (v[:, 0]*.25861965 - z*.965979) / np.maximum(d, 1e-6)
        t = data[:, 6]
        later = np.roll(az, -7)
        earlier = np.roll(az, 7)
        span = np.roll(t, -7) - np.roll(t, 7)
        ordered = (span > 0) & (span < .0007)
        ordered[:7] = ordered[-7:] = False
        down = ordered & (later < az-.01) & (earlier > az+.01)
        up = ordered & (later > az+.01) & (earlier < az-.01)
        ground = up & (x > .35) & (x < 1.15) & (abs(y) < .55) & (z < -.24) & (z > -.40)
        # Restrict to the short-range return lobe seen on the down sweep.
        suspects = np.flatnonzero(down & (x > .40) & (x < .80) & (abs(y) < .30)
                                  & (z > -.21) & (z <= -.17) & (az > .61) & (az < .76)
                                  & (d > .32) & (d < .55) & (data[:, 4] > 85)
                                  & (data[:, 4] < 170))
        reject = set()
        if len(suspects) and len(self.history) >= 3:
            floor = np.vstack([pts for _, pts in self.history])
            ray = floor - np.array([LIDAR_X, 0., 0.], np.float32)
            r = np.linalg.norm(ray, axis=1)
            unit = ray / r[:, None]
            for i in suspects:
                delta = floor[:, :2]-xyz[i, :2]
                through = unit*d[i] - v[i]
                if (np.count_nonzero(np.sum(delta*delta, axis=1) < .035**2) >= 2 and
                        np.count_nonzero((r > d[i]+.05) &
                                         (np.sum(through*through, axis=1) < .025**2)) >= 2):
                    reject.add(int(i))
        self.history.append((stamp, xyz[ground]))
        self.count += len(reject)
        return reject

    @property
    def ready(self):
        return len(self.history) >= 5
