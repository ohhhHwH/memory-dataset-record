"""GO2 body returns in base_link. Never carve a disc in the occupancy grid."""
from collections import deque
import time

# Measured origin of this unit's UTLidar in cloud_base (see floor.py).
LIDAR_X = .28216


def body_mask(x, y, z):
    # Fixed returns including hip motors. Keep objects above/below the body.
    return (abs(x) <= .35) & (abs(y) <= .22) & (z >= -.21) & (z <= .12)


class LegFilter:
    """Match returns to live thigh, calf and foot positions outside the trunk."""

    def __init__(self):
        self.samples = deque(maxlen=128)
        self.tick = None
        self.anchor = None
        self.count = 0

    def note_odom(self, odom):
        # Cloud and odometry stamps share the robot clock. LowState.tick
        # measures uptime, so bridge them via local monotonic arrival times.
        stamp = odom.header.stamp
        ns = stamp.sec * 10**9 + stamp.nanosec
        if self.anchor and ns < self.anchor[0]:
            self.samples.clear()
        if not self.anchor or ns != self.anchor[0]:
            self.anchor = ns, time.monotonic()

    def update(self, low):
        if self.tick is not None and low.tick <= self.tick:
            if low.tick < self.tick:
                self.samples.clear()
                self.tick = None
            return
        self.tick = low.tick
        joints = tuple(j.q for j in low.motor_state[:12])
        # Values outside the URDF joint limits cannot be used to hide a hit.
        if len(joints) != 12:
            self.samples.clear()
            return
        for i in range(4):
            hip, thigh, calf = joints[3*i:3*i+3]
            lo, hi = (-1.5708, 3.4907) if i < 2 else (-.5236, 4.5379)
            if not (abs(hip) <= 1.0472 and lo <= thigh <= hi and -2.7227 <= calf <= -.83776):
                self.samples.clear()
                return
        self.samples.append((time.monotonic(), joints))

    def classify(self, cloud):
        if not self.samples:
            return set()
        import numpy as np

        if (cloud.header.frame_id != "base_link" or cloud.is_bigendian
                or cloud.point_step < 12 or cloud.height != 1
                or len(cloud.data) < cloud.width * cloud.point_step
                or [(f.name, f.offset, f.datatype) for f in cloud.fields[:3]]
                != [("x", 0, 7), ("y", 4, 7), ("z", 8, 7)]):
            return set()
        xyz = np.ndarray((cloud.width, 3), "<f4", buffer=cloud.data, strides=(cloud.point_step, 4))
        field = next((f for f in cloud.fields if f.name == "time"), None)
        if field is None:
            return self.classify_xyz(xyz)
        if (not self.anchor or time.monotonic() - self.anchor[1] > .15 or
                field.datatype != 7 or not 12 <= field.offset <= cloud.point_step-4 or not cloud.width):
            return set()
        stamp = cloud.header.stamp
        start = self.anchor[1] + (stamp.sec * 10**9 + stamp.nanosec - self.anchor[0]) * 1e-9
        offsets = np.ndarray((cloud.width,), "<f4", buffer=cloud.data, offset=field.offset,
                             strides=(cloud.point_step,))
        # Packets can arrive slightly out of order. Match each time directly.
        if not (np.all((offsets >= 0.) & (offsets < .1)) and offsets[-1] > offsets[0]):
            return set()
        return self.classify_xyz(xyz, times=start+offsets.astype(float))

    def classify_xyz(self, xyz, *, times=None):
        if not self.samples or time.monotonic() - self.samples[-1][0] > .08:
            return set()
        import numpy as np

        x, y, z = xyz.T
        indices = np.flatnonzero(~body_mask(x, y, z) & (abs(x) < .66) & (abs(y) < .61)
                                 & (z > -.21) & (z < .05))
        if not len(indices):
            return set()
        if times is None:
            q = np.broadcast_to(self.samples[-1][1], (len(indices), 12))
        else:
            # A scan spans ~63 ms. The newest pose can already belong to
            # a different part of the stride when the first ray arrives.
            stamps, angles = zip(*self.samples)
            stamps = np.asarray(stamps)
            t = times[indices]
            right = np.minimum(np.searchsorted(stamps, t), len(stamps)-1)
            left = np.maximum(right-1, 0)
            nearest = np.where(abs(t-stamps[left]) < abs(t-stamps[right]), left, right)
            matched = abs(stamps[nearest]-t) <= .012
            if not matched.any():
                return set()
            indices = indices[matched]
            q = np.asarray(angles)[nearest[matched]]
        points = xyz[indices]
        reject = np.zeros(len(points), dtype=bool)
        # Unitree GO2 URDF, SDK motor order FR FL RR RL. Hip rotates around
        # X, both leg joints around local Y. Never inflate to the gait envelope.
        for i, (front, left) in enumerate(((1, -1), (1, 1), (-1, -1), (-1, 1))):
            hip, thigh, calf = q[:, 3*i:3*i+3].T
            c, s = np.cos(hip), np.sin(hip)
            start = np.column_stack((np.full_like(c, front*.1934), left*(.0465+.0955*c), left*.0955*s))
            for angle, radius in ((thigh, .021), (thigh + calf, .017)):
                length = .213
                d = np.cos(angle)
                unit = np.column_stack((-np.sin(angle), s*d, -c*d))
                offset = points-start
                along = np.clip(np.sum(offset*unit, axis=1), 0., length)
                reject |= np.sum((offset-along[:, None]*unit)**2, axis=1) <= radius**2
                start = start + length*unit
            reject |= np.sum((points-start)**2, axis=1) <= .022**2
        self.count += int(reject.sum())
        return set(indices[reject].tolist())
