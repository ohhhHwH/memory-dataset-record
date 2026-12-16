"""Paired-sweep floor consistency for this GO2's base_link UTLidar only.

On locally verified level ground, a downward-range anomaly on one half of
the mirror scan must be contradicted both along the ray and at the footprint
by the opposite sweep. No filled ranges or synthetic free-space returns.
"""
from collections import deque
import os

from .self_filter import LIDAR_X

HISTORY_NS = 365_000_000


def floor_filter():
    return FloorPairs() if os.getenv("GO2_PAIRED_SWEEP_FLOOR", "1") == "1" else None


class FloorPairs:
    def __init__(self):
        self.history = deque(maxlen=7)
        self.first_stamp = None
        self.count = 0

    def classify(self, cloud):
        import numpy as np
        if (cloud.header.frame_id != "base_link" or cloud.point_step != 32 or
                cloud.is_bigendian or cloud.height != 1 or cloud.width < 32 or
                len(cloud.data) < cloud.width * cloud.point_step or
                [(f.name, f.offset, f.datatype) for f in cloud.fields] !=
                [('x', 0, 7), ('y', 4, 7), ('z', 8, 7), ('intensity', 16, 7),
                 ('ring', 20, 4), ('time', 24, 7)]):
            self.history.clear()
            return set()
        data = np.ndarray((cloud.width, 8), '<f4', buffer=cloud.data)
        t = data[:, 6]
        if not (np.all((t >= 0) & (t < .1)) and t[-1] > t[0]):
            self.history.clear()
            return set()
        stamp = cloud.header.stamp.sec * 10**9 + cloud.header.stamp.nanosec
        if self.first_stamp is None:
            self.first_stamp = stamp
        if self.history and not 0 < stamp-self.history[-1][0] < 155_000_000:
            self.history.clear()
        while self.history and stamp-self.history[0][0] > HISTORY_NS:
            self.history.popleft()
        xyz = data[:, :3]
        x, y, z = xyz.T
        # Measured rigid transform from paired raw/cloud_base points.
        v = xyz - np.array([LIDAR_X, 0., 0.], np.float32)
        d = np.linalg.norm(v, axis=1)
        az = (v[:, 0]*.25861965 - z*.965979) / np.maximum(d, 1e-6)
        later = np.roll(az, -7)
        earlier = np.roll(az, 7)
        span = np.roll(t, -7) - np.roll(t, 7)
        ordered = (span > 0) & (span < .0007)
        ordered[:7] = ordered[-7:] = False
        down = ordered & (later < az-.01) & (earlier > az+.01)
        up = ordered & (later > az+.01) & (earlier < az-.01)
        ground = up & (x > .35) & (x < 1.15) & (abs(y) < .55) & (z < -.24) & (z > -.40)
        objects = xyz[up & (x > .35) & (x < .85) & (abs(y) < .35) & (z >= -.25) & (z < -.12)]
        # This unit's near-floor lobe included 82-85 in the turn envelope
        # and 170-171 straight ahead. Retain weak and invalid intensities.
        suspects = np.flatnonzero(down & (x > .40) & (x < .80) & (abs(y) < .30)
                                  & (z > -.21) & (z <= -.16) & (az > .61) & (az < .76)
                                  & (d > .32) & (d < .55) & (data[:, 4] >= 80)
                                  & (data[:, 4] <= 255))
        reject = set()
        if len(suspects) and len(self.history) >= 3:
            floor = np.vstack([pts for _, pts, _ in self.history])
            seen = np.vstack([objects] + [pts for _, _, pts in self.history])
            ray = floor - np.array([LIDAR_X, 0., 0.], np.float32)
            r = np.linalg.norm(ray, axis=1)
            unit = ray / r[:, None]
            for i in suspects:
                # A return at the same height on both sweeps can be a real
                # low obstacle even when there is visible ground around it.
                if len(seen) and np.any(np.sum((seen-xyz[i])**2, axis=1) < .035**2):
                    continue
                delta = floor[:, :2]-xyz[i, :2]
                through = unit*d[i] - v[i]
                below = floor[np.sum(delta*delta, axis=1) < .035**2, 2]
                beyond = floor[(r > d[i]+.05) & (np.sum(through*through, axis=1) < .025**2), 2]
                # The two independent ground patches must agree to within
                # one 5 cm map cell in height.
                if (len(below) >= 2 and len(beyond) >= 2 and
                        abs(np.median(below)-np.median(beyond)) <= .05):
                    reject.add(int(i))
        self.history.append((stamp, xyz[ground], objects))
        self.count += len(reject)
        return reject

    @property
    def ready(self):
        return len(self.history) >= 5

    @property
    def warming_up(self):
        # Keep the initial unverified lobe out of the first SLAM keyframe.
        # Slow, interrupted or non-Unitree scans must still reach the mapper.
        return (bool(self.history) and not self.ready and
                self.history[-1][0]-self.first_stamp < HISTORY_NS)
