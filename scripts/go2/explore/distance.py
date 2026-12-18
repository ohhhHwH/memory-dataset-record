"""Distance evidence for a recorded GO2 map, independent of goal tolerances."""
import csv
import json
import math
from collections import deque

from ..motion import MOTION_MIN_DISTANCE_M

MIN_MAPPING_DISTANCE_M = 10.0


def _track(path, meta, intervals):
    legs = [0.] * len(intervals)
    idx = 0
    anchor = None
    tail = deque(maxlen=3)
    window = deque(maxlen=3)
    origin = None
    maximum = sustained = 0.
    last = 0

    def finish_leg():
        if len(tail) == tail.maxlen:
            chord = min(d for _, d in tail)
            if chord >= MOTION_MIN_DISTANCE_M:
                legs[idx] += chord

    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            t = int(row["t"])
            if (row["session_id"] != meta["session_id"]
                    or not meta["capture_start_ns"] <= t < meta["capture_end_ns"] or t <= last):
                raise ValueError(f"{path.name} 会话或采样时间无效")
            last = t
            xy = float(row["x"]), float(row["y"])
            if not all(map(math.isfinite, xy)):
                raise ValueError(f"{path.name} 坐标非有限数")
            origin = origin or xy
            distance = math.dist(origin, xy)
            maximum = max(maximum, distance)
            window.append(distance)
            if len(window) == window.maxlen:
                sustained = max(sustained, min(window))
            # Only count translation during commanded legs. Use chords
            # between sustained positions; never integrate stationary jitter.
            while idx < len(intervals) and t > intervals[idx][1]:
                finish_leg()
                idx += 1
                anchor = None
                tail.clear()
            if idx >= len(intervals) or t < intervals[idx][0]:
                continue
            anchor = anchor or xy
            tail.append((xy, math.dist(anchor, xy)))
            if len(tail) == tail.maxlen:
                point, chord = min(tail, key=lambda sample: sample[1])
                if chord >= .25:
                    legs[idx] += chord
                    anchor = point
                    tail.clear()
    finish_leg()
    return dict(max_m=maximum, sustained_m=sustained, leg_travel_m=legs)


def _translation_windows(root, meta):
    plan = None
    with (root / "recording_events.jsonl").open(encoding="utf-8") as stream:
        for event in map(json.loads, stream):
            if event["event"] == "frontier_plan":
                plan = event
            elif event["event"] == "navigation_leg" and plan:
                if (plan["reason"] in ("frontier", "departure") and event["move_seen"]
                        and event["run_id"] == plan["run_id"] == meta["session_id"]
                        and event.get("peak_command_m_s", 0.) > 0
                        and meta["capture_start_ns"] <= event["start_ns"] < event["stop_ns"] < meta["capture_end_ns"]
                        and event["stopped"] and event["sdk_stop_ack"]):
                    yield event["start_ns"], event["stop_ns"]
                plan = None
            elif (event["event"] == "exploration_step" and event["action"] == "forward"
                  and event["run_id"] == meta["session_id"]):
                begin, end = [entry["timestamp_ns"] for entry in event["control"]
                              if entry["event"] in ("control_step_started", "control_step_stopped")]
                yield begin, end


def mapping_distance(root, meta):
    """Use a fixed origin even after return to start. Never sum odometry noise."""
    intervals = list(_translation_windows(root, meta))
    if any(a[1] >= b[0] for a, b in zip(intervals, intervals[1:])):
        raise ValueError("平移记录时间重叠")
    odom = _track(root / "odometry.csv", meta, intervals)
    slam = _track(root / "map_pose.csv", meta, intervals)
    travel = math.fsum(map(min, odom["leg_travel_m"], slam["leg_travel_m"]))
    translated = travel >= MOTION_MIN_DISTANCE_M
    distance = min(odom["sustained_m"], slam["sustained_m"])
    ok = translated and distance >= MIN_MAPPING_DISTANCE_M
    return dict(session_id=meta["session_id"], distance_valid=ok, minimum_m=MIN_MAPPING_DISTANCE_M,
                distance_m=distance, translation_observed=translated, verified_travel_m=travel,
                odometry=odom, map_pose=slam)


def write_distance(root, meta):
    evidence = mapping_distance(root, meta)
    (root / "map_validity.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    return evidence
