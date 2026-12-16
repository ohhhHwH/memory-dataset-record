"""GO2 body returns in base_link. Never carve a disc in the occupancy grid."""
import math
import time

# Measured origin of this unit's UTLidar in cloud_base (see floor.py).
LIDAR_X = .28216


def body_mask(x, y, z):
    # Fixed returns including hip motors. Keep objects above/below the body.
    return (abs(x) <= .35) & (abs(y) <= .22) & (z >= -.21) & (z <= .12)


class LegFilter:
    """Match returns to live thigh, calf and foot positions outside the trunk."""

    def __init__(self):
        self.sample = None
        self.tick = None

    def update(self, low):
        if self.tick is not None and low.tick <= self.tick:
            if low.tick < self.tick:
                self.sample = None
            return
        self.tick = low.tick
        joints = tuple(j.q for j in low.motor_state[:12])
        # Values outside the URDF joint limits cannot be used to hide a hit.
        self.sample = None
        if len(joints) != 12:
            return
        for i in range(4):
            hip, thigh, calf = joints[3*i:3*i+3]
            lo, hi = (-1.5708, 3.4907) if i < 2 else (-.5236, 4.5379)
            if not (abs(hip) <= 1.0472 and lo <= thigh <= hi and -2.7227 <= calf <= -.83776):
                return
        self.sample = (time.monotonic(), joints)

    def classify(self, cloud):
        if not self.sample or time.monotonic() - self.sample[0] > .08:
            return set()
        import numpy as np

        if (cloud.header.frame_id != "base_link" or cloud.is_bigendian
                or cloud.point_step < 12 or cloud.height != 1
                or len(cloud.data) < cloud.width * cloud.point_step
                or [(f.name, f.offset, f.datatype) for f in cloud.fields[:3]]
                != [("x", 0, 7), ("y", 4, 7), ("z", 8, 7)]):
            return set()
        xyz = np.ndarray((cloud.width, 3), "<f4", buffer=cloud.data, strides=(cloud.point_step, 4))
        return self.classify_xyz(xyz)

    def classify_xyz(self, xyz):
        if not self.sample or time.monotonic() - self.sample[0] > .08:
            return set()
        import numpy as np

        x, y, z = xyz.T
        indices = np.flatnonzero(~body_mask(x, y, z) & (abs(x) < .66) & (abs(y) < .61)
                                 & (z > -.21) & (z < .05))
        if not len(indices):
            return set()
        points = xyz[indices]
        reject = np.zeros(len(points), dtype=bool)
        # Unitree GO2 URDF, SDK motor order FR FL RR RL. Hip rotates around
        # X, both leg joints around local Y. Never inflate to the gait envelope.
        q = self.sample[1]
        for i, (front, left) in enumerate(((1, -1), (1, 1), (-1, -1), (-1, 1))):
            hip, thigh, calf = q[3*i:3*i+3]
            c, s = math.cos(hip), math.sin(hip)
            start = np.array([front*.1934, left*(.0465+.0955*c), left*.0955*s])
            for angle, radius in ((thigh, .021), (thigh + calf, .017)):
                length = .213
                d = math.cos(angle)
                unit = np.array([-math.sin(angle), s*d, -c*d])
                offset = points-start
                along = np.clip(offset @ unit, 0., length)
                reject |= np.sum((offset-along[:, None]*unit)**2, axis=1) <= radius**2
                start = start + length*unit
            reject |= np.sum((points-start)**2, axis=1) <= .022**2
        return set(indices[reject].tolist())
