"""Measure the fixed rear sector on raw SLAM cells, before Explore fills its blind zone."""
import math

from .vendor.controller import ExploreController


RANGE_M = 1.6
MIN_COVERAGE = .70
BEARINGS = 61


def sector_coverage(grid, pose, relative=math.pi):
    """Fraction of rays observed to a return or at least 80% known to RANGE_M.

    A measured wall ends the ray. Space beyond it and the artificially
    filled blind disk cannot contribute evidence in either direction.
    """
    import numpy as np
    from .vendor.frontier import OCC_THRESH

    info = grid.info
    p = info.origin.position
    x, y, yaw = pose
    data = np.frombuffer(grid.data, dtype=np.int8).reshape(info.height, info.width)
    angle = yaw + relative + np.linspace(-math.pi/4, math.pi/4, BEARINGS)[:, None]
    radius = np.arange(ExploreController.BLIND_RADIUS_M + info.resolution/2, RANGE_M, info.resolution)
    if not radius.size:
        return 0.
    cols = np.floor((x - p.x + np.cos(angle)*radius)/info.resolution).astype(int)
    rows = np.floor((y - p.y + np.sin(angle)*radius)/info.resolution).astype(int)
    valid = (cols >= 0) & (rows >= 0) & (cols < info.width) & (rows < info.height)
    values = np.full(rows.shape, -1, dtype=np.int8)
    values[valid] = data[rows[valid], cols[valid]]
    hit = values >= OCC_THRESH
    # Include the first obstacle, exclude any unobservable cells behind it.
    visible = (hit.cumsum(axis=1) - hit) == 0
    coverage = ((values >= 0) & visible).sum(axis=1) / visible.sum(axis=1)
    return float((coverage >= .80).mean())
