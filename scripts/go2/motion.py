"""Read-only ROS observations and the result contract for a supervised first move."""

import json
import math
import os
import select
import sys
import time

if __package__ == "scripts.go2":
    from ..session_metadata import MOTION_MIN_DISTANCE_M
else:
    from session_metadata import MOTION_MIN_DISTANCE_M


COMMAND_TOPIC = "/go2/commissioning/cmd_vel"


def inspect_graph(node):
    # Graph queries only. Even subscribing to the private command channel
    # would break the controller's one-publisher / one-subscriber contract.
    services = dict(node.get_service_names_and_types())
    return {
        "chassis_nodes": node.get_node_names().count("go2_chassis_adapter"),
        "arm_service": "std_srvs/srv/SetBool" in services.get("/go2_chassis/arm", ()),
        "velocity_publishers": {name: node.count_publishers(name) for name in (
            "/cmd_vel", COMMAND_TOPIC, "/go2/second_motion/cmd_vel", "/go2/staged_nav2/cmd_vel")},
        "commissioning_subscribers": node.count_subscribers(COMMAND_TOPIC),
    }


def check_idle(graph):
    if (graph["chassis_nodes"] or graph["arm_service"] or graph["commissioning_subscribers"]
            or any(graph["velocity_publishers"].values())):
        raise RuntimeError("首测前已存在底盘适配器或速度通道占用")


class Displacement:
    """Require sustained displacement from the first finite horizontal position."""

    def __init__(self):
        self.origin = None
        self.maximum = 0.0
        self.consecutive = 0
        self.samples = 0

    def observe(self, x, y):
        if not (math.isfinite(x) and math.isfinite(y)):
            self.consecutive = 0
            return
        if self.origin is None:
            self.origin = (x, y)
        distance = math.hypot(x - self.origin[0], y - self.origin[1])
        self.samples += 1
        self.maximum = max(self.maximum, distance)
        self.consecutive = self.consecutive + 1 if distance >= MOTION_MIN_DISTANCE_M else 0

    @property
    def moved(self):
        return self.consecutive >= 3


def verify_result(evidence):
    """Accept only the upstream probe's successful, stopped and disarmed result."""
    expected = {
        "schema": "robonix-go2-first-motion-v1", "command_topic": COMMAND_TOPIC,
        "status": "PASS", "command_ownership": "PASS",
        "commissioning_motion_active_observed": True,
        "disarm_success": True, "post_stop_success": True,
    }
    if not isinstance(evidence, dict) or any(
            type(evidence.get(key)) is not type(value) or evidence.get(key) != value
            for key, value in expected.items()):
        raise ValueError("首测缺少独占控制、实际运动、解除使能或停车确认")
    result = dict(expected)
    for name, low, high in (("measured_odom_distance_m", 0.02, 0.10),
                            ("commanded_duration_s", 0.000001, 2.0)):
        value = evidence.get(name)
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f"首测证据缺失或越界 {name}")
        result[name] = value
    return result


def read_result(session_id, timeout=40):
    deadline = time.monotonic() + timeout
    line = b""
    while not line.endswith(b"\n"):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([sys.stdin], [], [], remaining)[0]:
            raise RuntimeError("等待工作站停车结果超时")
        chunk = os.read(sys.stdin.fileno(), 4096 - len(line))
        if not chunk:
            raise RuntimeError("工作站未返回完整的首测结果")
        line += chunk
    message = json.loads(line)
    if not isinstance(message, dict) or message.get("session_id") != session_id:
        raise ValueError("工作站返回的会话 ID 不匹配")
    result = verify_result(message.get("result"))
    result["received_ns"] = time.time_ns()
    return result
