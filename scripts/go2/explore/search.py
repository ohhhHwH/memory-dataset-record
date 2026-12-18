# SPDX-License-Identifier: MulanPSL-2.0
"""GO2 footprint and event format for the standalone Explore controller."""
from copy import copy
import math

from ..control.guard import HALF_LENGTH, HALF_WIDTH, MARGIN, TRACK_MAX_V, TRACK_MAX_W
from ..motion import MOTION_MIN_DISTANCE_M
from .vendor import frontier, strategies
from .vendor.controller import ExploreController


# Match SimpleGoalChecker in nav2.yaml. Inside this distance Nav2 can
# finish a pose goal by turning in place without sending a forward command.
XY_GOAL_TOLERANCE_M = .12


class Search(ExploreController):
    def __init__(self, strategy="frontier_greedy", *, max_speed=TRACK_MAX_V):
        super().__init__(strategy=strategies.validate(strategy), robot_radius_m=HALF_WIDTH + MARGIN,
                         mrtsp={"vmax_m_s": max_speed, "wmax_rad_s": TRACK_MAX_W})

    def visited_cells(self, grid):
        return self._visited_cells(grid, self.trail.copy())

    def _navigation_step(self, view, deferred):
        deferred = set(deferred)
        first = step = self._next_step(view, deferred=deferred)
        while step.target is not None:
            # Leave room for observable travel before the arrival radius.
            if math.dist(view.pose, step.target.drive_to) >= XY_GOAL_TOLERANCE_M + MOTION_MIN_DISTANCE_M:
                return step
            point = tuple(step.target.centroid_xy)
            if point in deferred:
                break
            deferred.add(point)
            step = self._next_step(view, deferred=deferred)
        # Keep the original observation if no translation is available.
        # Never persist a deferral as a failure or a visited frontier.
        return first

    def choose(self, raw, pose, costmap=None, *, deferred=(), measured_area=None):
        if deferred and self.strategy == "frontier_greedy":
            # The first route failed or needs a tight initial turn. Prefer the
            # upstream path-cost strategy for the next candidate on this
            # snapshot. Keep a single visit history and the original policy.
            alternate = copy(self)
            alternate.strategy = "mrtsp"
            candidate = alternate._choose(raw, pose, costmap, deferred, measured_area)
            if candidate["reason"] == "frontier":
                candidate["selection_strategy"] = alternate.strategy
                return candidate
        return self._choose(raw, pose, costmap, deferred, measured_area)

    def _choose(self, raw, pose, costmap, deferred, measured_area):
        import numpy as np

        x, y, yaw = pose
        self.track(pose)
        view = self._observe(raw, pose, costmap, measured_area=measured_area)
        info = dict(area_m2=view.area_m2, frontiers=view.frontiers, action=None,
                    goal=None, frontier=None, min_size=view.min_size,
                    trail_positions=len(self.trail), costmap_used=costmap is not None)
        if view.raw_frontiers is not None:
            info["raw_frontiers"] = view.raw_frontiers
        cx, cy = raw.world_to_cell(x, y)
        if not raw.in_bounds(cx, cy) or x < raw.origin_x or y < raw.origin_y:
            return dict(info, reason="unsafe_start")
        if not view.area_m2:
            return dict(info, reason="no_free_space")
        # A measured hit under the physical body is a conflicting observation.
        # No turning-circle clearance test is imposed on a translation.
        r = math.ceil(math.hypot(HALF_LENGTH, HALF_WIDTH)/raw.resolution)
        x0, y0 = max(0, cx-r), max(0, cy-r)
        rows, cols = np.nonzero(raw.data[y0:cy+r+1, x0:cx+r+1] >= frontier.OCC_THRESH)
        dx = raw.origin_x + (cols+x0+.5)*raw.resolution - x
        dy = raw.origin_y + (rows+y0+.5)*raw.resolution - y
        c, s = math.cos(yaw), math.sin(yaw)
        if ((abs(c*dx+s*dy) <= HALF_LENGTH) & (abs(c*dy-s*dx) <= HALF_WIDTH)).any():
            return dict(info, reason="unsafe_start")
        if self.failures >= self.MAX_CONSECUTIVE_NAV_FAILURES:
            return dict(info, reason="unreachable")
        step = self._navigation_step(view, deferred)
        if step.end:
            return dict(info, reason=step.end)
        if step.sweep:
            return dict(info, action="navigate", reason="sweep", goal=[x, y], goal_yaw=yaw+math.pi/2)
        target, phase = step.target, step.phase
        fx, fy = target.centroid_xy
        gx, gy = target.drive_to
        hx, hy = (gx, gy) if math.hypot(fx-gx, fy-gy) > .1 else (x, y)
        return dict(info, action="navigate", reason="frontier", phase=phase, close=phase == "close",
                    frontier=[float(fx), float(fy)], goal=[float(gx), float(gy)], size=target.size,
                    goal_yaw=math.atan2(fy-hy, fx-hx), path_m=target.path_m)
