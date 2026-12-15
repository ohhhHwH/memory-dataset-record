"""Index patrol observations against the recorded RGB and point cloud frames."""

from collections import defaultdict
import csv
import json
from pathlib import Path


VISIT_EVENTS = {"goal_sent", "goal_result", "arrived", "observation_start", "observation_end"}
FIELDS = (
    "session_id", "visit_id", "waypoint_id", "goal_id", "target_pose", "actual_pose",
    "goal_sent_ns", "arrival_ns", "observation_start_ns", "observation_end_ns",
    "navigation_result", "rgb_frames", "go2_lidar_frames", "mid360_frames", "observation_status",
)


def _read_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def extract_visits(output: Path, session_id: str) -> int:
    import yaml

    route = yaml.safe_load((output / "route.yaml").read_text(encoding="utf-8"))
    route_points = {waypoint["id"] for waypoint in route["waypoints"]}
    attempts = defaultdict(dict)
    with (output / "recording_events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            if event.get("event") not in VISIT_EVENTS or event.get("session_id") != session_id:
                continue
            visit = event.get("visit_id")
            if not isinstance(visit, str) or not visit or not isinstance(event.get("waypoint_id"), str):
                raise ValueError("巡检过程事件需要 visit_id 和 waypoint_id")
            if event["waypoint_id"] not in route_points:
                raise ValueError(f"事件引用了路线中不存在的巡检点: {event['waypoint_id']}")
            if event["event"] in attempts[visit]:
                raise ValueError(f"巡检访问 {visit} 的 {event['event']} 事件重复")
            attempts[visit][event["event"]] = event

    rgb = [int(row["ts"]) for row in _read_csv(output / "images_index.csv")]
    lidar = [(row["sensor_id"], int(row["receive_start_ns"]), int(row["receive_end_ns"]))
             for row in _read_csv(output / "lidar_index.csv")]
    pending = output / ".visits.csv.tmp"
    with pending.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for visit, events in attempts.items():
            waypoint_ids = {event["waypoint_id"] for event in events.values()}
            if len(waypoint_ids) != 1:
                raise ValueError(f"巡检访问 {visit} 包含多个 waypoint_id")

            sent, arrived = events.get("goal_sent", {}), events.get("arrived", {})
            result = events.get("goal_result", {}).get("result") or arrived.get("result")
            start_ns = events.get("observation_start", {}).get("timestamp_ns")
            end_ns = events.get("observation_end", {}).get("timestamp_ns")
            counts = {"rgb_frames": 0, "go2_lidar_frames": 0, "mid360_frames": 0}
            if start_ns is not None and end_ns is not None and start_ns < end_ns:
                counts["rgb_frames"] = sum(start_ns <= timestamp < end_ns for timestamp in rgb)
                for sensor, receive_start, receive_end in lidar:
                    if start_ns <= receive_start < receive_end <= end_ns:
                        counts["mid360_frames" if sensor == "mid360" else "go2_lidar_frames"] += 1

            target, actual = sent.get("target_pose"), arrived.get("actual_pose")
            ordered = sent and arrived and start_ns is not None and sent["timestamp_ns"] <= arrived["timestamp_ns"] <= start_ns
            complete = result == "SUCCEEDED" and target is not None and actual is not None and ordered and all(counts.values())
            writer.writerow({
                "session_id": session_id, "visit_id": visit, "waypoint_id": waypoint_ids.pop(),
                "goal_id": sent.get("goal_id"), "target_pose": json.dumps(target) if target is not None else None,
                "actual_pose": json.dumps(actual) if actual is not None else None,
                "goal_sent_ns": sent.get("timestamp_ns"), "arrival_ns": arrived.get("timestamp_ns"),
                "observation_start_ns": start_ns, "observation_end_ns": end_ns, "navigation_result": result,
                **counts, "observation_status": "complete" if complete else "incomplete",
            })
    pending.replace(output / "visits.csv")
    return len(attempts)
