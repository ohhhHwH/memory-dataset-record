"""GO2 body returns in base_link. Never carve a disc in the occupancy grid."""
from collections import deque
import math
import os
from pathlib import Path
import time

# Measured origin of this unit's UTLidar in cloud_base (see floor.py).
LIDAR_X = .28216

# GO2 URDF calf, calflower and calflower1 cylinders in the knee frame.
# Centre x, centre z, rotation about y, half length and radius (metres/radians).
_CALF_PARTS = (
    (.010, -.060, -.20, .060, .013),
    (.020, -.148, .05, .0325, .011),
    (.020-.010*math.cos(.05)-.040*math.sin(.05),
     -.148+.010*math.sin(.05)-.040*math.cos(.05), .53, .015, .0155),
)


def body_mask(x, y, z, *, half_length=.35, half_width=.22):
    # Fixed returns including hip motors. Keep objects above/below the body.
    return (abs(x) <= half_length) & (abs(y) <= half_width) & (z >= -.21) & (z <= .12)


def cloud_xyz(cloud):
    import numpy as np

    if (cloud.header.frame_id != "base_link" or cloud.is_bigendian
            or cloud.point_step < 12 or cloud.height != 1
            or len(cloud.data) < cloud.width * cloud.point_step
            or [(f.name, f.offset, f.datatype) for f in cloud.fields[:3]]
            != [("x", 0, 7), ("y", 4, 7), ("z", 8, 7)]):
        return None
    return np.ndarray((cloud.width, 3), "<f4", buffer=cloud.data, strides=(cloud.point_step, 4))


def accessory_boxes():
    """Only measured, rigid accessories can extend the stock body geometry."""
    path = os.getenv("GO2_ACCESSORY_FILE")
    if not path:
        return ()
    import yaml

    try:
        config = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8"))
        if config["frame_id"] != "base_link" or not isinstance(config["boxes"], list):
            raise ValueError("需要 base_link 坐标系和 boxes 列表")
        boxes = []
        for box in config["boxes"]:
            lo, hi = (tuple(map(float, box[key])) for key in ("min_xyz_m", "max_xyz_m"))
            if (len(lo) != 3 or len(hi) != 3 or not all(map(math.isfinite, lo+hi))
                    or any(a >= b for a, b in zip(lo, hi))):
                raise ValueError("每个附件都需要有限、逐轴递增的三维边界")
            boxes.append((lo, hi))
        return tuple(boxes)
    except (OSError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise ValueError(f"GO2 附件标定文件无效，{exc}") from exc


class SelfFilter:
    """Keep fixed, accessory and joint masks separate from ground rejection."""

    def __init__(self, legs):
        self.legs = legs
        self.boxes = accessory_boxes()
        self.body_count = self.accessory_count = 0

    def fixed(self, xyz):
        import numpy as np

        body = body_mask(*xyz.T)
        mounts = np.zeros(len(xyz), dtype=bool)
        for lo, hi in self.boxes:
            mounts |= np.all((xyz >= lo) & (xyz <= hi), axis=1)
        return body, mounts & ~body

    def _merge(self, xyz, excluded):
        import numpy as np

        body, mounts = self.fixed(xyz)
        self.body_count += int(body.sum())
        self.accessory_count += int(mounts.sum())
        excluded.update(np.flatnonzero(body | mounts).tolist())
        return excluded

    def classify(self, cloud):
        xyz = cloud_xyz(cloud)
        return set() if xyz is None else self._merge(xyz, self.legs.classify(cloud, xyz=xyz))

    def classify_xyz(self, xyz):
        return self._merge(xyz, self.legs.classify_xyz(xyz))


class LegFilter:
    """Match endpoints and occluded UTLidar rays to the measured leg pose."""

    def __init__(self):
        self.samples = deque(maxlen=128)
        self.tick = None
        self.anchor = None
        self.count = 0
        self.occluded_count = 0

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

    def classify(self, cloud, *, xyz=None):
        if not self.samples:
            return set()
        import numpy as np

        if xyz is None:
            xyz = cloud_xyz(cloud)
        if xyz is None:
            return set()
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
        # The ray origin below was measured on the GO2's cloud_base stream.
        # Other sensors (in particular MID-360) have a different viewpoint.
        utlidar = (cloud.header.frame_id == "base_link" and cloud.point_step == 32
                   and field.offset == 24 and not cloud.is_bigendian)
        return self.classify_xyz(xyz, times=start+offsets.astype(float), utlidar=utlidar)

    def classify_xyz(self, xyz, *, times=None, utlidar=False):
        if not self.samples or time.monotonic() - self.samples[-1][0] > .08:
            return set()
        import numpy as np

        x, y, z = xyz.T
        indices = np.flatnonzero(~body_mask(x, y, z) & (abs(x) < .66) & (abs(y) < .61)
                                 & (z > -.21) & (z < .05))
        if not len(indices):
            return set()
        bracket = None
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
            angles = np.asarray(angles)
            q = angles[nearest[matched]]
            if utlidar:
                # Never extrapolate a limb shadow into blind space. Require two
                # fresh samples on either side of this beam, even at stance.
                valid = ((stamps[left] <= t) & (t <= stamps[right]) & (left != right)
                         & (stamps[right]-stamps[left] <= .012))
                bracket = valid[matched], angles[left[matched]], angles[right[matched]]
        points = xyz[indices]
        reject = np.zeros(len(points), dtype=bool)
        # Unitree GO2 URDF, SDK motor order FR FL RR RL. Hip rotates around
        # X, both leg joints around local Y. Never inflate to the gait envelope.
        for i, (front, left) in enumerate(((1, -1), (1, 1), (-1, -1), (-1, 1))):
            hip, thigh, calf = q[:, 3*i:3*i+3].T
            c, s = np.cos(hip), np.sin(hip)
            start = np.column_stack((np.full_like(c, front*.1934), left*(.0465+.0955*c), left*.0955*s))
            for joint, (angle, radius) in enumerate(((thigh, .021), (thigh + calf, .017))):
                length = .213
                d = np.cos(angle)
                unit = np.column_stack((-np.sin(angle), s*d, -c*d))
                offset = points-start
                along = np.clip(np.sum(offset*unit, axis=1), 0., length)
                reject |= np.sum((offset-along[:, None]*unit)**2, axis=1) <= radius**2
                if joint == 1:
                    # The lower covers sit off the calf centreline. Match
                    # their individual cylinders without enlarging the leg.
                    dx, dy, dz = offset.T
                    sx = np.sin(angle)
                    lx = dx*d + (s*dy-c*dz)*sx
                    ly = c*dy + s*dz
                    lz = dx*sx - (s*dy-c*dz)*d
                    for ox, oz, pitch, half, r in _CALF_PARTS:
                        cp, sp = math.cos(pitch), math.sin(pitch)
                        across = (lx-ox)*cp - (lz-oz)*sp
                        axial = (lx-ox)*sp + (lz-oz)*cp
                        reject |= (abs(axial) <= half) & (across**2+ly**2 <= r*r)
                start = start + length*unit
            reject |= np.sum((points-start)**2, axis=1) <= .022**2
        if bracket is not None:
            valid, before, after = bracket
            # A reflection can end well outside the leg even though its
            # direct line of sight runs through the thigh. Require both
            # poses to occlude the same ray through the same solid part.
            check = np.flatnonzero(valid & ~reject & (points[:, 0] < LIDAR_X) & (points[:, 2] < 0))
            if len(check):
                for i in (0, 1):
                    shadow = (_thigh_shadow(points[check], before[check], i)
                              & _thigh_shadow(points[check], after[check], i))
                    reject[check[shadow]] = True
                self.occluded_count += int(reject[check].sum())
        self.count += int(reject.sum())
        return set(indices[reject].tolist())


def _thigh_shadow(points, joints, leg):
    """Intersect UTLidar segments with the interior of the URDF front thigh.

    Express both ends in the rotating thigh frame, then clip the finite
    segment against each slab. Inset the 34 x 24.5 x 213 mm box by 3 mm
    and require 5 mm of interior travel to preserve grazing measurements.
    The discarded ray supplies neither an obstacle nor free-space evidence.
    """
    import numpy as np

    side = -1 if leg == 0 else 1
    hip, thigh = joints[:, 3*leg:3*leg+2].T
    c, s = np.cos(hip), np.sin(hip)
    a, b = np.cos(thigh), np.sin(thigh)

    def local(x, y, z):
        x = x-.1934
        y = y-side*.0465
        up = c*z-s*y
        return np.column_stack((a*x-b*up, c*y+s*z-side*.0955, -b*x-a*up))

    origin = local(LIDAR_X, 0., 0.)
    ray = local(*points.T)-origin
    lo = np.array([-.014, -.00925, .003])-origin
    hi = np.array([.014, .00925, .210])-origin
    parallel = np.abs(ray) < 1e-9
    outside = (parallel & ((lo > 0) | (hi < 0))).any(axis=1)
    direction = np.where(parallel, 1., ray)
    start, end = lo/direction, hi/direction
    enter = np.maximum(0., np.where(parallel, -np.inf, np.minimum(start, end)).max(axis=1))
    leave = np.minimum(1., np.where(parallel, np.inf, np.maximum(start, end)).min(axis=1))
    return ~outside & ((leave-enter)*np.linalg.norm(ray, axis=1) >= .005)
