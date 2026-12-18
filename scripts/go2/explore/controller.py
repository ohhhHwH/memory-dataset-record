"""Bounded GO2 adaptation of the Robonix frontier_greedy exploration loop."""
import json
import math
import os
from pathlib import Path
import subprocess

from ..control.guard import AXES
from ..motion import check_idle, inspect_graph
from ..record_control import DRIVER
from .launch import BLOCK_REASONS, EXPLORE_ALL


def decision(slam, visited, *, rescan=False, confirmed_origin=None, navigation=False, failed=(),
             search=None, costmap=None, deferred=()):
    import numpy as np
    from .planner import plan

    grid = slam.grid
    info = grid.info
    p, q = info.origin.position, info.origin.orientation
    if (grid.header.frame_id != "map" or not all(math.isfinite(x) for x in (p.x, p.y))
            or not (abs(q.x)+abs(q.y)+abs(q.z) < 1e-5 and abs(abs(q.w)-1) < 1e-5)):
        raise RuntimeError("不支持旋转或非 map 坐标的栅格")
    array = np.frombuffer(grid.data, dtype=np.int8).reshape(info.height, info.width)
    observed = getattr(slam, "observed_grid", None)
    # Ignoring a static return must not earn exploration progress.
    measured_area = None
    if observed is not None and observed is not grid:
        cells = np.frombuffer(observed.data, dtype=np.int8)
        measured_area = float(np.count_nonzero(cells == 0)) * info.resolution**2
    return plan(array, info.resolution, (p.x, p.y), slam.pose, visited=visited,
                rescan=rescan, confirmed_origin=confirmed_origin, navigation=navigation, failed=failed,
                search=search, costmap=costmap, deferred=deferred, measured_area=measured_area)


def step_command(choice, log: Path):
    action = choice["action"]
    if action == "forward":
        seconds = choice["step_m"] / .10
    elif action in ("turn-left", "turn-right"):
        seconds = choice["turn_rad"] / (.25 * AXES[action][2])
    else:
        raise ValueError("不支持的探索动作")
    if not .2 - 1e-8 <= seconds <= .8 + 1e-8:
        raise ValueError("探索动作超出短步范围")
    return [str(DRIVER), action, "--seconds", f"{seconds:.6f}",
            "--events-out", str(log), "--camera", "--confirm-clear"]


def verify_step(events, action):
    if not events or (events[-1].get("event"), events[-1].get("action"),
                      events[-1].get("status")) != ("control_finished", action, "PASS"):
        raise RuntimeError("探索缺少本次动作成功回执")
    starts = [e for e in events if e["event"] == "control_step_started"]
    if len(starts) != 1 or starts[0]["action"] != action:
        raise RuntimeError("探索缺少唯一的本次动作起点")
    stops = [e for e in events if e["event"] == "control_step_stopped"]
    if len(stops) != 1 or stops[0]["action"] != action:
        raise RuntimeError("动作停车回执不唯一或方向不符")
    stop = stops[0]
    if (not all(stop.get(k) is True for k in ("sdk_stop_ack", "stopped", "move_seen"))
            or stop.get("sdk_exit") != 0):
        raise RuntimeError("探索动作未确认停车")
    delta = stop["delta_xy_m_yaw_rad"]
    turn = action.startswith("turn-")
    if (len(delta) != 3 or not all(math.isfinite(x) for x in delta)
            or sum(x*y for x, y in zip(delta, AXES[action])) < (.035 if turn else .02)):
        raise RuntimeError("里程计未证实探索动作")
    if turn and not any(e["event"] == "control_visual_motion" and e.get("action") == action
                        and e.get("reliable") is True and e.get("consistent") is True
                        for e in events):
        raise RuntimeError("前摄未确认探索转向")
    return stop


def execute_step(runtime, choice, step):
    """Never drive through cmd_vel. Reuse the checked, heartbeating SportClient path."""
    runtime.check()
    if not runtime.args.confirm_clear or runtime.owner is None:
        raise RuntimeError("缺少现场确认或运动控制权")
    check_idle(inspect_graph(runtime.node))
    runtime.slam.check_motion_ready()
    log = runtime.session / f"explore_step_{step:03d}.jsonl"
    command = step_command(choice, log)
    fd = runtime.owner.fileno()
    env = dict(os.environ, GO2_RECORDER_PID=str(os.getpid()), GO2_EXPLORE_OWNER_FD=str(fd))
    with subprocess.Popen(command, stdin=subprocess.DEVNULL, pass_fds=(fd,), env=env) as proc:
        try:
            while proc.poll() is None:
                runtime.tick()
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=6)
                except subprocess.TimeoutExpired:
                    proc.kill()
    events = [json.loads(line) for line in log.read_text().splitlines()]
    if proc.returncode:
        raise RuntimeError(f"短动作失败，详见 {log.name}")
    stop = verify_step(events, choice["action"])
    return dict(action=choice["action"], stopped=True, sdk_stop_ack=True,
                delta_xy_m_yaw_rad=stop["delta_xy_m_yaw_rad"], control=events)


class _Progress:
    """Require a new best, not just motion or a different planning target."""

    def __init__(self):
        self.last = 0
        self.area = -1.
        self.routes = {}

    def check(self, step, pose, choice):
        if choice["area_m2"] > self.area + .05:
            self.area, self.last = choice["area_m2"], step
            self.routes.clear()
        path = choice.get("path")
        if path and len(path) >= 2:
            # Replanning can change the approach point. Compare against the
            # original bearing and waypoint so moving a goal cannot earn credit.
            key = tuple(choice.get("frontier") or choice["goal"])
            target = next((k for k in self.routes if math.dist(k, key) <= .25), key)
            length = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
            best = self.routes.get(target)
            if best:
                remaining, waypoint, distance, heading, error = best
                angle = abs(math.remainder(heading - pose[2], math.tau))
                if (length <= remaining - .04 and math.dist(pose[:2], waypoint) <= distance - .025):
                    self.last = step
                    best = None  # New route segment, including a possible corner.
                elif angle <= error - .06:
                    self.last = step
                    self.routes[target] = remaining, waypoint, distance, heading, angle
            if not best:
                waypoint = tuple(path[1])
                heading = math.atan2(waypoint[1]-pose[1], waypoint[0]-pose[0])
                self.routes[target] = (length, waypoint, math.dist(pose[:2], waypoint),
                                       heading, abs(math.remainder(heading-pose[2], math.tau)))
        if step - self.last >= 6:
            raise RuntimeError("连续六段未拓展自由区域、缩短路线或改善航向，停止探索")


def _checked_plan(runtime, seen, origin, turns):
    """Wait for a new match and replan before reconsidering a blocked action."""
    for attempt in range(3):
        if attempt:
            runtime.refresh()
        choice = decision(runtime.slam, seen, rescan=(attempt == 2 and turns < 2),
                          confirmed_origin=origin)
        if choice["action"]:
            try:
                runtime.review_motion()
                runtime.slam.check_clearance(choice["action"])
            except RuntimeError as exc:
                choice = dict(choice, proposed_action=choice["action"], action=None, turn_rad=0.,
                              step_m=0., reason="clearance_blocked", detail=str(exc))
            else:
                break
        if choice.get("reason") not in ("unsafe_start", "unreachable", "blocked_step", "clearance_blocked"):
            break
    return dict(choice, reobservations=attempt)


def explore(runtime, limit, observe, move=execute_step, *, armed=True):
    """Record every decision. Budget exhaustion is never reported as full coverage."""
    previous = []
    progress = _Progress()
    steps = 0
    search = getattr(runtime, "search", None) if limit == EXPLORE_ALL and not armed else None
    runtime.emit("exploration_started", step_limit=limit, strategy=getattr(search, "strategy", "frontier_greedy"))
    if not limit or limit == EXPLORE_ALL:
        runtime.wait(observe)
    origin = runtime.slam.pose if armed and limit == EXPLORE_ALL else None
    turns = 0
    while True:
        runtime.check()
        choice = (_checked_plan(runtime, previous, origin, turns) if armed and limit == EXPLORE_ALL
                  else decision(runtime.slam, previous, navigation=limit == EXPLORE_ALL, search=search))
        pose = runtime.slam.pose
        runtime.check()
        if choice["action"] and not armed and limit == EXPLORE_ALL:
            choice = dict(choice, proposed_action=choice["action"], action=None, reason="confirmation_required")
        runtime.emit("frontier_plan", step=steps, pose=pose, **choice)
        if limit != EXPLORE_ALL and steps >= limit:
            reason = "step_limit" if limit else "observe_only"
            break
        if not choice["action"]:
            if (limit == EXPLORE_ALL and choice["reason"] in BLOCK_REASONS
                    and (not steps or choice["reason"] != "no_frontiers")):
                runtime.save()
                runtime.emit("exploration_finished", steps=steps, status="BLOCKED", reason=choice["reason"],
                             area_m2=choice["area_m2"], frontiers=choice["frontiers"])
                return
            if not steps or choice["reason"] not in ("no_frontiers", "visited"):
                raise RuntimeError("未找到可执行的安全前沿路径：" + choice["reason"])
            if limit == EXPLORE_ALL:
                runtime.slam.check_motion_ready()
            reason = choice["reason"]
            break
        progress.check(steps, pose, choice)
        result = move(runtime, choice, steps + 1)
        if choice.get("reason") == "observation_turn":
            turns += 1
        else:
            origin = None  # An operator check at the start never follows a route.
        steps += 1
        runtime.emit("exploration_step", step=steps, **result)
        # Wait for scans taken after standstill, not just a shifted odometry estimate.
        runtime.refresh()
        if choice["goal"] is not None and math.dist(runtime.slam.pose[:2], choice["goal"]) <= .12:
            previous.append(choice["goal"])
    runtime.save()
    runtime.emit("exploration_finished", steps=steps, status="PASS", reason=reason,
                 area_m2=choice["area_m2"], frontiers=choice["frontiers"])
