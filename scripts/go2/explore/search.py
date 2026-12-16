# SPDX-License-Identifier: MulanPSL-2.0
"""Robonix ExploreController observation and next-step policy for GO2.

Adapted from explore_skill/controller.py at the revision in vendor/__init__.py.
No ROS or SDK I/O. Only the planning view receives inferred free cells.
"""
import math
import time

import numpy as np

from .vendor import frontier, map_opt, strategies

# Robonix controller defaults. The padded inscribed radius comes from the same
# GO2 footprint used by Nav2, not the radius needed for a full pivot.
VISITED_STEP_M, VISITED_RADIUS_M, BLIND_RADIUS_M = .2, .4, .6
MIN_SIZE, CLOSE_SIZE = 8, 20
NEAR_M, TRIED_M = 6., 1.
EMPTY_SWEEPS, MAX_FAILURES = 2, 5
PROGRESS_AREA_M2, NO_PROGRESS_S = 1., 180.


def _disk(radius, resolution):
    r = max(1, round(radius/resolution))
    return [(x, y) for x in range(-r, r+1) for y in range(-r, r+1) if x*x+y*y <= r*r]


class Search:
    def __init__(self, strategy="frontier_greedy"):
        self.strategy = strategies.validate(strategy)
        self.trail = set()
        self.reached, self.failed, self.close_visits = [], [], []
        self.empty_sweeps = self.failures = 0
        self.progress_area = self.progress_time = None
        self.mrtsp = {"vmax_m_s": .12, "wmax_rad_s": .25}

    def track(self, pose):
        # Store metres quantised like upstream. Re-project after a map resize.
        self.trail.add((round(pose[0]/VISITED_STEP_M), round(pose[1]/VISITED_STEP_M)))

    def visited_cells(self, grid):
        offsets = _disk(VISITED_RADIUS_M, grid.resolution)
        visited = set()
        for qx, qy in self.trail.copy():
            x, y = grid.world_to_cell(qx*VISITED_STEP_M, qy*VISITED_STEP_M)
            visited.update((x+dx, y+dy) for dx, dy in offsets)
        return visited

    def record(self, choice, reached):
        if choice["reason"] == "sweep":
            return
        point = tuple(choice["frontier"])
        if choice.get("close"):
            self.close_visits.append(point)
        if reached:
            self.failures = 0
            self.reached.append(point)
        else:
            self.failures += 1
            self.failed.append(point)

    def choose(self, raw, pose, costmap=None):
        from .planner import HALF_LENGTH, HALF_WIDTH, MARGIN

        x, y, yaw = pose
        self.track(pose)
        area = frontier.mapped_free_area_m2(raw)
        now = time.monotonic()
        if self.progress_area is None or area-self.progress_area > PROGRESS_AREA_M2:
            self.progress_area, self.progress_time = area, now
        info = dict(area_m2=area, frontiers=0, action=None, goal=None, frontier=None,
                    trail_positions=len(self.trail), costmap_used=costmap is not None)
        cx, cy = raw.world_to_cell(x, y)
        if not raw.in_bounds(cx, cy) or x < raw.origin_x or y < raw.origin_y:
            return dict(info, reason="unsafe_start")
        if not area:
            return dict(info, reason="no_free_space")

        visited = self.visited_cells(raw)
        blind = {(cx+dx, cy+dy) for dx, dy in _disk(BLIND_RADIUS_M, raw.resolution)}
        view = frontier.fill_traversed(raw, visited | blind)
        view = frontier.overlay_lethal(view, costmap)
        min_size = MIN_SIZE
        if self.strategy == "mrtsp":
            info["raw_frontiers"] = frontier.total_frontier_count(view, min_size)
            view = map_opt.optimize(view)
            length = strategies.MRTSP_DEFAULTS["min_frontier_m"]
            min_size = max(min_size, round(length/view.resolution))
        count = frontier.total_frontier_count(view, min_size)
        info.update(frontiers=count, min_size=min_size)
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
        if self.failures >= MAX_FAILURES:
            return dict(info, reason="unreachable")
        if not count:
            return dict(info, reason="no_frontiers")
        if now-self.progress_time > NO_PROGRESS_S:
            return dict(info, reason="no_progress")
        tried = self.failed + self.reached
        radius = HALF_WIDTH + MARGIN

        def goal(strategy=None, **kwargs):
            params = dict(min_size=min_size, visited_cells=visited, blocked_xy=tried,
                          blocked_radius_m=TRIED_M, clearance_m=radius, max_distance_m=math.inf)
            params.update(kwargs)
            return strategies.pick(strategy or self.strategy, view, (x, y), robot_yaw=yaw,
                                   robot_radius_m=radius, mrtsp=self.mrtsp, **params)

        phase = "near"
        target = goal(max_distance_m=NEAR_M)
        if target is None:
            phase, target = "global", goal()
        if target is None and self.reached:
            phase = "close"
            target = goal(close=True, min_size=CLOSE_SIZE, blocked_xy=self.failed+self.close_visits)
        if target is None and tried and goal(blocked_xy=None) is not None:
            return dict(info, reason="visited" if self.reached else "unreachable")
        if target is None and self.strategy == "mrtsp":
            phase, target = "doorway", goal(room_margin_m=0.)
            if target is None:
                phase = "greedy_fallback"
                target = goal("frontier_greedy", blocked_xy=tried+[(x, y)], standoff_m=1.)
            if target is None:
                return dict(info, reason="unreachable")
        if target is None:
            if self.empty_sweeps >= EMPTY_SWEEPS:
                return dict(info, reason="scan_exhausted")
            return dict(info, action="navigate", reason="sweep", goal=[x, y], goal_yaw=yaw+math.pi/2)
        fx, fy = target.centroid_xy
        gx, gy = target.drive_to
        hx, hy = (gx, gy) if math.hypot(fx-gx, fy-gy) > .1 else (x, y)
        return dict(info, action="navigate", reason="frontier", phase=phase, close=phase == "close",
                    frontier=[float(fx), float(fy)], goal=[float(gx), float(gy)], size=target.size,
                    goal_yaw=math.atan2(fy-hy, fx-hx), path_m=target.path_m)
