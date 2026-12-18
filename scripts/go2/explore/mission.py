"""Run Robonix frontier selection, revisits and observation sweeps on Nav2."""
from concurrent.futures import ThreadPoolExecutor
import math
from types import SimpleNamespace

from ..control.guard import Obstructed, TRACK_MAX_V
from ..motion import MOTION_MIN_DISTANCE_M
from .controller import decision
from .launch import EXPLORE_ALL, verified_motion
from .rear import MIN_COVERAGE, sector_coverage
from .search import XY_GOAL_TOLERANCE_M


def arrived(pose, goal):
    return (math.dist(pose[:2], goal[:2]) <= .18
            and abs(math.remainder(pose[2]-goal[2], math.tau)) <= .22)


def goal_budget(choice, pose, max_speed=TRACK_MAX_V):
    # Upstream budgets 7 s/m and a 60 s minimum. Scale for a slower request.
    # A long route can take more than the old per-leg or mission timeouts.
    if choice["reason"] == "sweep":
        return 15.
    path = choice.get("path_m") or 1.5*math.dist(pose[:2], choice["goal"])
    return max(60., 7.*path*TRACK_MAX_V/max_speed)


def _plan(runtime, nav, pool):
    search = runtime.search
    # The ROS executor must keep consuming live scans even during a global
    # search. OccupancyGrid messages are replaced, never edited in place.
    while True:
        revision = getattr(runtime, "map_recoveries", 0)
        snapshot = SimpleNamespace(grid=runtime.slam.grid, pose=runtime.slam.pose,
                                   observed_grid=getattr(runtime.slam, "observed_grid", None))
        costmap = nav.fresh_costmap()
        deferred = set()
        fallback = None
        tight_turns = 0
        while revision == getattr(runtime, "map_recoveries", 0):
            request = pool.submit(decision, snapshot, search.reached, navigation=True, failed=search.failed,
                                  search=search, costmap=costmap, deferred=deferred)
            while not request.done():
                nav.tick()
            choice = request.result()
            if revision != getattr(runtime, "map_recoveries", 0):
                break
            if not deferred:
                original = choice
            # A failed probe never marks a goal visited or ends the mission.
            # If no alternative has a path, keep normal NavigateToPose recovery.
            if choice["reason"] != "frontier" or not choice["action"]:
                return fallback or original, snapshot.pose
            point = tuple(choice["frontier"])
            if point in deferred:
                return fallback or original, snapshot.pose
            length = nav.path_length([*choice["goal"], choice["goal_yaw"]])
            if revision != getattr(runtime, "map_recoveries", 0):
                break
            if length is None:
                return fallback or choice, snapshot.pose
            if math.isfinite(length):
                choice.update(path_m=length, deferred_paths=len(deferred), deferred_turns=tight_turns)
                if not nav.turn_blocked(snapshot.grid, snapshot.pose):
                    return choice, snapshot.pose
                # Try another frontier before committing to a pivot that
                # would sweep an occupied cell. Retain the first route if
                # none is better. Live Nav2 still owns the final decision.
                tight_turns += 1
                fallback = fallback or choice
            deferred.add(point)


class LocalNavigation:
    """Bind the Explore task to this recording's live map and private Nav2 action."""

    def __init__(self, runtime, nav, driver, pool):
        self.rt, self.nav, self.driver, self.pool = runtime, nav, driver, pool
        self.steps = self.attempts = 0
        self.scan_origins = []

    def check(self):
        self.rt.check()

    def wait(self, seconds):
        self.rt.wait(seconds)

    def plan(self):
        choice, pose = self._choose()
        if (not choice.get("initial_sweep") and self.rt.slam.tracking is True
                and choice["reason"] not in ("unsafe_start", "no_free_space")
                and self.scan_rear(choice, pose)):
            # A stopped spin produces a new matched map. Drop the entire old
            # plan, including any "no frontiers" result or cached path.
            choice, pose = self._choose()
        return choice, pose

    def _choose(self):
        choice, pose = _plan(self.rt, self.nav, self.pool)
        if choice["reason"] in ("no_frontiers", "unsafe_start", "no_free_space"):
            self.rt.refresh()
            choice, pose = _plan(self.rt, self.nav, self.pool)
        if (self.attempts == 0 and getattr(self.rt.args, "initial_sweep", False)
                and choice["reason"] not in ("unsafe_start", "no_free_space")):
            # Let the upstream loop review the pose and execute its normal
            # four quarter turns. Discard any pre-sweep frontier. On a failed
            # quarter, the next plan must use the latest pose and map.
            choice = dict(action="navigate", reason="sweep", initial_sweep=True,
                          goal=list(pose[:2]), goal_yaw=pose[2]+math.pi/2,
                          costmap_used=choice.get("costmap_used", False),
                          area_m2=choice["area_m2"], frontiers=choice["frontiers"])
        return choice, pose

    def scan_rear(self, choice, planned_at):
        """Turn to the original rear in two measured quarters, once per area."""
        slam = self.rt.slam
        start = slam._odom
        if any(math.hypot(start.x-p.x, start.y-p.y) < 2*self.rt.search.BLIND_RADIUS_M
               for p in self.scan_origins):
            return False
        before = sector_coverage(slam.observed_grid, slam.pose)
        print(f"GO2_REAR before={before:.3f}", flush=True)
        if before >= MIN_COVERAGE:
            return False
        if self.review_motion(planned_at):
            return True
        self.scan_origins.append(start)

        # Face the more open side first. A missing return is not evidence
        # of clearance. Preserve both choices and recheck on every command.
        def side_score(direction):
            side = "left" if direction > 0 else "right"
            ranges = [row[side] for _, row in list(slam._near)[-3:] if math.isfinite(row[side])]
            return min(ranges, default=0.), sector_coverage(slam.observed_grid, slam.pose, direction*math.pi/2)

        for sign in sorted((1, -1), key=side_score, reverse=True):
            try:
                slam.check_clearance("turn-left" if sign > 0 else "turn-right")
                slam.check_sweep(0., sign*.22)
            except Obstructed as exc:
                print("GO2_REAR unavailable", sign, exc, flush=True)
                continue
            break
        else:
            return False
        for quarter in (1, 2):
            resume = None
            while True:
                if (quarter == 2 or resume) and self.review_motion(slam.pose):
                    # A fresh SLAM alignment may replace the map while
                    # parked. Keep the original odometry bearing in that case.
                    self.rt.refresh()
                    if self.review_motion(slam.pose):
                        return True
                # Reproject the original bearing after every SLAM correction.
                # An interrupted spin must never add another full quarter.
                anchor = slam.map_pose(start)
                yaw = math.remainder(anchor[2] + sign*quarter*math.pi/2, math.tau)
                remaining = sign*math.remainder(yaw-slam.pose[2], math.tau)
                if abs(remaining) <= .10:
                    break
                if not 0. < remaining <= math.pi/2+.25:
                    return True
                goal = dict(action="navigate", reason="sweep", rear_scan=True,
                            rear_coverage_before=before, quarter=quarter, resume_of=resume,
                            goal=list(slam.pose[:2]), goal_yaw=yaw,
                            area_m2=choice["area_m2"], frontiers=choice["frontiers"])
                outcome = self.navigate(goal, rear_anchor=start)
                anchor = slam.map_pose(start)
                after = sector_coverage(slam.observed_grid, anchor)
                error = math.remainder(slam.pose[2]-anchor[2]-sign*quarter*math.pi/2, math.tau)
                print(f"GO2_REAR quarter={quarter} outcome={outcome} coverage={after:.3f} "
                      f"error_rad={error:.3f}", flush=True)
                if outcome == "reached" and abs(error) <= .22:
                    break
                if outcome != "relocalized" or (resume and abs(error) >= remaining-.035):
                    return True
                resume = self.attempts
        return True

    def review_motion(self, pose):
        return self.rt.review_motion(pose)

    def emit_plan(self, choice, pose):
        self.rt.emit("frontier_plan", step=self.steps, attempt=self.attempts, pose=pose, **choice)

    def depart(self):
        """One Nav2 staging goal. Never mark the discarded frontier visited or failed."""
        from .planner import departure_distance

        choice, _ = self._choose()
        if not choice["action"] or not choice["frontiers"]:
            print("GO2_DEPARTURE no_target", choice["reason"], flush=True)
            return
        slam = self.rt.slam
        revision = self.rt.map_recoveries
        x, y, yaw = pose = slam.pose
        c, s = math.cos(yaw), math.sin(yaw)
        res = slam.grid.info.resolution
        distance = departure_distance(slam.grid, pose)
        print("GO2_DEPARTURE available_m", round(distance, 3), flush=True)
        # NavFn may bend around an inflated cell even for a straight goal.
        # Try the next nearer cell before abandoning this approach.
        while distance >= XY_GOAL_TOLERANCE_M + MOTION_MIN_DISTANCE_M:
            goal = [x+distance*c, y+distance*s]
            length = self.nav.path_length([*goal, yaw])
            if length is None or revision != self.rt.map_recoveries:
                print("GO2_DEPARTURE stale_plan", flush=True)
                return
            offset = max((abs(c*(b-y)-s*(a-x)) for a, b in self.nav.path), default=math.inf)
            if math.isfinite(length) and length <= distance+res and offset <= res:
                break
            print("GO2_DEPARTURE retry", distance, length, offset, flush=True)
            distance -= res
        else:
            print("GO2_DEPARTURE no_straight_route", flush=True)
            return
        if self.review_motion(pose) or revision != self.rt.map_recoveries:
            print("GO2_DEPARTURE changed_pose", flush=True)
            return
        try:
            slam.check_clearance("forward")
            slam.check_sweep(self.nav.max_speed, 0.)
        except Obstructed as exc:
            print("GO2_DEPARTURE blocked", exc, flush=True)
            return
        self.navigate(dict(action="navigate", reason="departure", goal=goal, goal_yaw=yaw,
                           path_m=length, area_m2=choice["area_m2"], frontiers=choice["frontiers"]))

    def navigate(self, choice, *, rear_anchor=None):
        pose = self.rt.slam.pose
        if choice["reason"] == "sweep":
            choice = dict(choice, goal=list(pose[:2]), navigation_action="Spin")
        self.emit_plan(choice, pose)
        goal = [*choice["goal"], choice["goal_yaw"]]
        speed = getattr(self.rt.args, "max_speed", TRACK_MAX_V)
        action = self.nav.spinner if choice["reason"] == "sweep" else self.nav
        receipt = action.navigate(goal, self.driver, timeout=goal_budget(choice, pose, speed))
        if (receipt.get("stopped") is not True or receipt.get("sdk_stop_ack") is not True
                or receipt.get("sdk_exit") != 0):
            raise RuntimeError("未确认导航停车，禁止重试")
        self.rt.refresh()
        after = self.rt.slam.pose
        if rear_anchor is not None:
            anchor = self.rt.slam.map_pose(rear_anchor)
            receipt["rear_coverage_after"] = sector_coverage(self.rt.slam.observed_grid, anchor)
            receipt["rear_heading_error_rad"] = math.remainder(after[2]-anchor[2]-math.pi, math.tau)
            receipt["rear_observed"] = receipt["rear_coverage_after"] >= MIN_COVERAGE
        if receipt["outcome"] == "reached" and (
                not receipt["move_seen"] or not arrived(after, goal)
                or not verified_motion(choice["reason"], receipt["delta_xy_m_yaw_rad"], pose, goal,
                                       resumed=bool(choice.get("resume_of")))):
            receipt["outcome"] = "missed"
        self.steps += int(receipt["move_seen"])
        self.attempts += 1
        self.rt.emit("navigation_leg", step=self.steps, attempt=self.attempts, goal=goal, pose=after, **receipt)
        return receipt["outcome"]


def navigate_frontiers(runtime, nav, driver):
    if not runtime.args.confirm_clear or runtime.owner is None:
        raise RuntimeError("缺少探索授权")
    search = runtime.search
    runtime.emit("exploration_started", step_limit=EXPLORE_ALL, strategy=search.strategy,
                 navigation="nav2", controller="standalone_explore", upstream="e30faa7",
                 verified_start_turn=getattr(runtime.args, "verified_start_turn", False),
                 max_speed_m_s=getattr(runtime.args, "max_speed", TRACK_MAX_V))
    runtime.wait(runtime.args.observe)
    with ThreadPoolExecutor(max_workers=1) as pool:
        adapter = LocalNavigation(runtime, nav, driver, pool)
        if getattr(runtime.args, "initial_forward", False):
            adapter.depart()
        choice = search.explore(adapter)
    if adapter.steps and not search.reached and choice["reason"] == "no_frontiers":
        choice["reason"] = "scan_exhausted"
    adapter.emit_plan(choice, runtime.slam.pose)
    reason = choice["reason"]
    complete = bool(search.reached) and reason in ("no_frontiers", "visited")
    runtime.save()
    runtime.emit("exploration_finished", status="PASS" if complete else "BLOCKED",
                 reason=reason, steps=adapter.steps, attempts=adapter.attempts,
                 goals_reached=len(search.reached), area_m2=choice["area_m2"], frontiers=choice["frontiers"])
