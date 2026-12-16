#!/usr/bin/env python3
"""Docker-only command stub. Never interfaces with ROS, a chassis or an SDK."""
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import sys
import time


def emit(event, **fields):
    print(json.dumps(dict(event=event, timestamp_ns=time.time_ns(), fixture="synthetic-room", **fields)),
          file=out, flush=True)


if (Path.cwd() != Path("/work") or not Path("/.dockerenv").is_file()
        or {n for _, n in socket.if_nameindex()} != {"lo"}
        or Path("build/go2/go2_sport_worker").resolve() != Path("/bin/false").resolve()):
    raise SystemExit("Only run in the isolated integration fixture")

if sys.argv[1:] == ["check", "--camera"]:
    out = sys.stdout
    emit("control_status", status="CHECK", stopped=True, height_m=.315, battery_pct=70)
    emit("control_camera", frames=20)
    # An earlier blocked snapshot must not abort recording. The live synthetic
    # room's new scans and SLAM must determine whether any action is possible.
    emit("control_clearance", issues={d: "near" for d in ("forward", "turn-left", "turn-right")})
    emit("control_finished", action="check", status="PASS")
    raise SystemExit(0)

if __name__ == "__main__":
    raise SystemExit("Only the read-only preflight command is supported")


@contextmanager
def tracking_driver(runtime):
    assert runtime.owner.getsockname() == b"\0robonix-go2-sport-owner-lo"
    yield SimulatedChassis(runtime)


class SimulatedChassis:
    def __init__(self, runtime):
        self.runtime = runtime

    def reserve(self):
        return False

    def send(self, v, w):
        assert 0 <= v <= .12 and abs(w) <= .25
        if v or w:
            if v:
                self.runtime.slam.check_clearance("forward")
            if w:
                self.runtime.slam.check_clearance("turn-left" if w > 0 else "turn-right")
            self.runtime.slam.check_sweep(v, w)
            self.commands += 1
        request = Path("simulation-velocity.tmp")
        request.write_text(json.dumps([time.monotonic(), v, w]))
        request.replace("simulation-velocity.json")

    @contextmanager
    def stream(self):
        initial, start = self.runtime.slam._odom, time.time_ns()
        self.commands = 0
        try:
            yield self
        finally:
            self.send(0., 0.)
        self.runtime.wait(.5)
        pose = self.runtime.slam._odom
        assert pose.idle
        self.receipt = dict(start_ns=start, stop_ns=time.time_ns(), stopped=True, sdk_stop_ack=True,
                            sdk_exit=0, fixture="synthetic-room", commands=self.commands,
                            move_seen=bool(self.commands), delta_xy_m_yaw_rad=list(initial.delta(pose)))
