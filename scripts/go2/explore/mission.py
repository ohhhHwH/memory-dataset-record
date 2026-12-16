"""Run Robonix frontier selection, revisits and observation sweeps on Nav2."""
from concurrent.futures import ThreadPoolExecutor
import math
from types import SimpleNamespace

from .controller import decision
from .launch import EXPLORE_ALL, verified_motion


def arrived(pose, goal):
    return (math.dist(pose[:2], goal[:2]) <= .18
            and abs(math.remainder(pose[2]-goal[2], math.tau)) <= .22)


def goal_budget(choice, pose):
    # Budget for GO2's 0.10 m/s follower, turning and approach deceleration.
    # A long route can take more than the old per-leg or mission timeouts.
    if choice["reason"] == "sweep":
        return 15.
    path = choice.get("path_m") or 1.5*math.dist(pose[:2], choice["goal"])
    return max(60., 35.+13.*path)


def _plan(runtime, nav, pool):
    search = runtime.search
    # The ROS executor must keep consuming live scans even during a global
    # search. OccupancyGrid messages are replaced, never edited in place.
    snapshot = SimpleNamespace(grid=runtime.slam.grid, pose=runtime.slam.pose)
    request = pool.submit(decision, snapshot, search.reached, navigation=True, failed=search.failed,
                          search=search, costmap=nav.fresh_costmap())
    while not request.done():
        nav.tick()
    return request.result(), snapshot.pose


def navigate_frontiers(runtime, nav, driver):
    if not runtime.args.confirm_clear or runtime.owner is None:
        raise RuntimeError("缺少探索授权")
    search = runtime.search
    runtime.emit("exploration_started", step_limit=EXPLORE_ALL, strategy=search.strategy,
                 navigation="nav2")
    runtime.wait(runtime.args.observe)
    steps = attempts = 0
    with ThreadPoolExecutor(max_workers=1) as pool:
        while True:
            runtime.check()
            choice, planned_at = _plan(runtime, nav, pool)
            if not choice["action"]:
                # Give a just-revealed frontier a chance to settle after a stop.
                if choice["reason"] in ("no_frontiers", "unsafe_start", "no_free_space"):
                    runtime.refresh()
                    choice, planned_at = _plan(runtime, nav, pool)
                if not choice["action"]:
                    if steps and not search.reached and choice["reason"] == "no_frontiers":
                        choice["reason"] = "scan_exhausted"
                    runtime.emit("frontier_plan", step=steps, attempt=attempts, pose=planned_at, **choice)
                    break
            if runtime.review_motion(planned_at):
                continue

            sweep = choice["reason"] == "sweep"
            if sweep:
                direction = 1 if search.empty_sweeps == 0 else -1
                search.empty_sweeps += 1
            else:
                search.empty_sweeps = 0
            for part in range(1, 5 if sweep else 2):
                pose = runtime.slam.pose
                if sweep:
                    yaw = math.remainder(planned_at[2]+direction*part*math.pi/2, math.tau)
                    choice = dict(choice, goal_yaw=yaw, quarter=part, sweep=search.empty_sweeps)
                runtime.emit("frontier_plan", step=steps, attempt=attempts, pose=pose, **choice)
                goal = [*choice["goal"], choice["goal_yaw"]]
                receipt = nav.navigate(goal, driver, timeout=goal_budget(choice, pose))
                if (receipt.get("stopped") is not True or receipt.get("sdk_stop_ack") is not True
                        or receipt.get("sdk_exit") != 0):
                    raise RuntimeError("未确认导航停车，禁止重试")
                runtime.refresh()
                after = runtime.slam.pose
                if receipt["outcome"] == "reached" and (
                        not receipt["move_seen"] or not arrived(after, goal)
                        or not verified_motion(choice["reason"], receipt["delta_xy_m_yaw_rad"], pose, goal)):
                    receipt["outcome"] = "missed"
                steps += int(receipt["move_seen"])
                attempts += 1
                runtime.emit("navigation_leg", step=steps, attempt=attempts, goal=goal, pose=after, **receipt)
                reached = receipt["outcome"] == "reached"
                if receipt["outcome"] != "relocalized":
                    search.record(choice, reached)
                if not reached:
                    runtime.refresh()
                    break
                if sweep:
                    runtime.wait(.5)

    reason = choice["reason"]
    complete = bool(search.reached) and reason in ("no_frontiers", "visited")
    runtime.save()
    runtime.emit("exploration_finished", status="PASS" if complete else "BLOCKED",
                 reason=reason, steps=steps, attempts=attempts, goals_reached=len(search.reached),
                 area_m2=choice["area_m2"], frontiers=choice["frontiers"])
