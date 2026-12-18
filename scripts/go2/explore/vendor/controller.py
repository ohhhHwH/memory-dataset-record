# SPDX-License-Identifier: MulanPSL-2.0
"""Standalone port of explore_skill/controller.py, upstream e30faa7.

One instance per recorded task. The caller supplies map snapshots, a local
navigation action, an interruptible wait and the event log. There is no RPC
server. Cancellation and the task deadline are checked by the caller during
planning, waits and navigation. A navigation result includes the verified stop.
"""
from dataclasses import dataclass
import math
import time
from typing import Any, Optional


@dataclass
class _View:
    grid: Any
    pose: tuple
    yaw: float
    area_m2: float
    frontiers: int
    min_size: int
    visited: set
    raw_frontiers: Optional[int]


@dataclass
class _Step:
    target: Any = None
    phase: str = ""
    end: Optional[str] = None
    sweep: bool = False


class ExploreController:
    # Frontier search
    FRONTIER_MIN_SIZE_CELLS = 8           # smaller clusters are lidar speckle
    MAX_FRONTIER_DISTANCE_M = 6.0         # preferred radius; farther when none is nearer
    CLOSE_LOOK_MIN_SIZE_CELLS = 20        # frontiers this long get a second, close look
    FAILED_TARGET_RADIUS_M = 1.0          # skip frontiers this close to a failed one
    VISITED_RADIUS_M = 0.4                # cells around each pose marked visited
    VISITED_STEP_M = 0.2                  # poses are kept this far apart
    # The lidar's blind zone leaves the ground around the robot unknown;
    # these cells count as free so the robot is not ringed by frontiers.
    BLIND_RADIUS_M = 0.6
    # Goal clearance and standoff; None takes the robot radius and
    # frontier.DEFAULT_STANDOFF_M.
    TARGET_CLEARANCE_M = None
    TARGET_STANDOFF_M = None

    # When a task ends
    NO_PROGRESS_TIMEOUT_S = 180.0         # map not grown this long: stop
    PROGRESS_AREA_DELTA_M2 = 1.0          # growth that counts as progress
    MAX_CONSECUTIVE_NAV_FAILURES = 5
    MAX_EMPTY_SWEEPS = 2                  # in-place turns in a row with no goal
    LOOP_QUIET_PERIOD_S = 2.0

    def __init__(self, *, strategy, robot_radius_m, mrtsp):
        self.strategy = strategy
        self.robot_radius_m = robot_radius_m
        self.mrtsp = dict(mrtsp)
        self.trail = set()
        self.reached, self.failed, self.close_visits = [], [], []
        self.failures = self.empty_sweeps = 0
        self.progress_area = self.progress_time = None

    def track(self, pose):
        # Keep map metres, not cell indices. Growing maps change their origin.
        self.trail.add((round(pose[0]/self.VISITED_STEP_M), round(pose[1]/self.VISITED_STEP_M)))

    def _blind_cells(self, gv, pose) -> set:
        """Cells within BLIND_RADIUS_M of `pose`; empty without a pose."""
        if pose is None:
            return set()
        cx, cy = gv.world_to_cell(pose[0], pose[1])
        r = max(1, int(round(self.BLIND_RADIUS_M / gv.resolution)))
        return {(cx + dx, cy + dy)
                for dy in range(-r, r + 1) for dx in range(-r, r + 1)
                if dx * dx + dy * dy <= r * r}

    def _visited_cells(self, gv, visited_xy: set) -> set:
        """The cells of `gv` within VISITED_RADIUS_M of where the robot has
        been, found on this map from the recorded positions."""
        r = max(1, int(round(self.VISITED_RADIUS_M / gv.resolution)))
        disk = [(dx, dy) for dy in range(-r, r + 1) for dx in range(-r, r + 1)
                if dx * dx + dy * dy <= r * r]
        cells = set()
        for qx, qy in visited_xy:
            cx, cy = gv.world_to_cell(qx * self.VISITED_STEP_M, qy * self.VISITED_STEP_M)
            cells.update((cx + dx, cy + dy) for dx, dy in disk)
        return cells

    def _observe(self, gv, pose_xyyaw, costmap, *, measured_area=None):
        """Use the original map for progress and a copy for frontier search."""
        from .frontier import fill_traversed, mapped_free_area_m2, overlay_lethal, total_frontier_count

        pose = pose_xyyaw[:2]
        visited = self._visited_cells(gv, self.trail.copy())
        area = mapped_free_area_m2(gv) if measured_area is None else measured_area
        if self.progress_area is None or area - self.progress_area > self.PROGRESS_AREA_DELTA_M2:
            self.progress_time = time.monotonic()
            self.progress_area = area

        gv = fill_traversed(gv, visited | self._blind_cells(gv, pose))
        gv = overlay_lethal(gv, costmap)
        raw = None
        min_size = self.FRONTIER_MIN_SIZE_CELLS
        if self.strategy == "mrtsp":
            from .map_opt import optimize
            from .strategies import MRTSP_DEFAULTS
            raw = total_frontier_count(gv, min_size=min_size)
            gv = optimize(gv)
            min_frontier_m = {**MRTSP_DEFAULTS, **self.mrtsp}["min_frontier_m"]
            min_size = max(min_size, int(round(min_frontier_m / gv.resolution)))
        frontiers = total_frontier_count(gv, min_size=min_size)
        return _View(gv, pose, pose_xyyaw[2], area, frontiers, min_size, visited, raw)

    def _next_step(self, view, *, deferred=()):
        """Try near, global and close looks, then doorway/greedy fallback or a sweep."""
        from . import strategies

        if view.frontiers == 0:
            return _Step(end="no_frontiers")
        if time.monotonic() - self.progress_time > self.NO_PROGRESS_TIMEOUT_S:
            return _Step(end="no_progress")
        tried = self.failed + self.reached + list(deferred)

        def goal(strategy: Optional[str] = None, **overrides):
            args = {"min_size": view.min_size,
                    "visited_cells": view.visited, "blocked_xy": tried,
                    "blocked_radius_m": self.FAILED_TARGET_RADIUS_M,
                    "clearance_m": self.TARGET_CLEARANCE_M or self.robot_radius_m,
                    "max_distance_m": math.inf}
            if self.TARGET_STANDOFF_M is not None:
                args["standoff_m"] = self.TARGET_STANDOFF_M
            args.update(overrides)
            return strategies.pick(strategy or self.strategy, view.grid, view.pose,
                                   robot_yaw=view.yaw, robot_radius_m=self.robot_radius_m,
                                   mrtsp=self.mrtsp, **args)

        phase = "near"
        target = goal(max_distance_m=self.MAX_FRONTIER_DISTANCE_M)
        if target is None:
            phase = "global"
            target = goal()
        if target is not None:
            return _Step(target, phase)
        if self.reached:
            target = goal(close=True, blocked_xy=self.failed + self.close_visits + list(deferred),
                          min_size=self.CLOSE_LOOK_MIN_SIZE_CELLS)
            if target is not None:
                return _Step(target, "close")
        if tried and goal(blocked_xy=None) is not None:
            return _Step(end="visited" if self.reached else "unreachable")
        if self.strategy != "frontier_greedy":
            target = goal(room_margin_m=0.0)
            if target is not None:
                return _Step(target, "doorway")
            target = goal("frontier_greedy", blocked_xy=tried + [view.pose], standoff_m=1.0)
            if target is not None:
                return _Step(target, "greedy_fallback")
            return _Step(end="unreachable")
        if self.empty_sweeps >= self.MAX_EMPTY_SWEEPS:
            return _Step(end="scan_exhausted")
        return _Step(sweep=True)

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
            self.failed.append(point)
            self.failures += 1

    def _drive(self, io, choice):
        outcome = io.navigate(choice)
        if outcome == "relocalized":
            # A corrected pose invalidated the plan, not the frontier.
            return
        self.record(choice, outcome == "reached")
        if self.failures < self.MAX_CONSECUTIVE_NAV_FAILURES:
            io.wait(self.LOOP_QUIET_PERIOD_S)

    def _sweep_360(self, io, choice, yaw):
        """Four absolute quarter-turn goals at the same position."""
        for quarter in range(1, 5):
            target_yaw = math.remainder(yaw + quarter*math.pi/2, math.tau)
            part = dict(choice, goal_yaw=target_yaw, quarter=quarter, sweep=self.empty_sweeps)
            if io.navigate(part) != "reached":
                return
            io.wait(.5)

    def explore(self, io):
        """Observe, dispatch one step, and select again with updated map and memory."""
        while True:
            io.check()
            choice, planned_at = io.plan()
            if not choice["action"]:
                return choice
            if io.review_motion(planned_at):
                continue
            if choice["reason"] == "sweep":
                self.empty_sweeps += 1
                self._sweep_360(io, choice, planned_at[2])
            else:
                self.empty_sweeps = 0
                self._drive(io, choice)
