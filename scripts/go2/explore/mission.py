"""Select observation poses, leaving tracking and replanning to Nav2."""
import math

from .controller import decision
from .launch import EXPLORE_ALL


def arrived(pose, goal):
    return (math.dist(pose[:2], goal[:2]) <= .18
            and abs(math.remainder(pose[2]-goal[2], math.tau)) <= .22)


def navigate_frontiers(runtime, nav, driver):
    if not runtime.args.confirm_clear or runtime.owner is None:
        raise RuntimeError("缺少探索授权")
    runtime.emit("exploration_started", step_limit=EXPLORE_ALL, strategy="frontier_greedy",
                 navigation="nav2")
    runtime.wait(runtime.args.observe)
    visited, failed = [], []
    steps = attempts = consecutive = departures = 0
    while True:
        runtime.check()
        for observation in range(3):
            if observation:
                runtime.refresh()
            choice = decision(runtime.slam, visited, navigation=True, failed=failed)
            if choice["action"] or choice["reason"] == "visited":
                break
        if driver.reserve():
            choice.update(action=None, reason="battery_reserve")
        elif consecutive >= 5 or (departures >= 2 and choice["reason"] == "departure"):
            choice.update(action=None, reason="unreachable")
        elif not visited and (choice["reason"] == "visited" or (steps and choice["reason"] == "no_frontiers")):
            choice["reason"] = "unreachable"
        if choice["action"]:
            runtime.review_motion()
        runtime.emit("frontier_plan", step=steps, attempt=attempts, pose=runtime.slam.pose,
                     reobservations=observation, **choice)
        if not choice["action"]:
            break

        goal = [*choice["goal"], choice["goal_yaw"]]
        distance = math.dist(runtime.slam.pose[:2], goal[:2])
        receipt = nav.navigate(goal, driver, timeout=min(165., 35.+13.*distance))
        if (receipt.get("stopped") is not True or receipt.get("sdk_stop_ack") is not True
                or receipt.get("sdk_exit") != 0):
            raise RuntimeError("未确认导航停车，禁止重试")
        runtime.refresh()
        pose = runtime.slam.pose
        if receipt["outcome"] == "reached" and (not receipt["move_seen"] or not arrived(pose, goal)
                or math.hypot(*receipt["delta_xy_m_yaw_rad"][:2]) < .02):
            receipt["outcome"] = "missed"
        steps += int(receipt["move_seen"])
        attempts += 1
        runtime.emit("navigation_leg", step=steps, attempt=attempts, goal=goal, pose=pose, **receipt)
        if choice["reason"] == "departure":
            departures += 1
        if receipt["outcome"] == "reached":
            consecutive = 0
            if choice["reason"] == "frontier":
                visited.append(choice["goal"])
        else:
            consecutive += 1
            if choice["frontier"] is not None:
                failed.append(choice["frontier"])
            # The just-stopped scan may still contain a transient obstruction.
            runtime.refresh()

    reason = choice["reason"]
    complete = bool(visited) and reason in ("no_frontiers", "visited")
    runtime.save()
    runtime.emit("exploration_finished", status="PASS" if complete else "BLOCKED",
                 reason=reason, steps=steps, attempts=attempts, goals_reached=len(visited),
                 area_m2=choice["area_m2"], frontiers=choice["frontiers"])
