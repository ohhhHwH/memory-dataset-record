"""Build the C++ worker against only local header stubs. No DDS or robot SDK."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import errno
from pathlib import Path
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest


CHANNEL = r"""
#pragma once
#include <cstdio>
#include <string>
namespace unitree::robot {
struct ChannelFactory {
    static ChannelFactory* Instance() { static ChannelFactory factory; return &factory; }
    void Init(int, const std::string&) { std::fprintf(stderr, "INIT\n"); }
};
}
"""

SPORT = r"""
#pragma once
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
namespace unitree::robot::go2 {
struct SportClient {
    const std::string fault = std::getenv("TEST_FAULT");
    bool moved = false;
    int stops = 0;
    void SetTimeout(float) {}
    void Init() {}
    int ClassicWalk(bool on) {
        std::fprintf(stderr, "CLASSIC %d\n", on);
        return fault == "classic_error" ? -1 : 0;
    }
    int Move(float x, float y, float yaw) {
        moved = true;
        std::fprintf(stderr, "MOVE %g %g %g\n", x, y, yaw);
        if (fault == "move_throw") throw std::runtime_error("move");
        return fault == "move_error" ? -1 : 0;
    }
    int StopMove() {
        std::fprintf(stderr, "STOP\n");
        if (moved && fault == "stop_throw_once" && stops++ == 0)
            throw std::runtime_error("stop");
        return fault == "startup_error" || (moved && fault == "stop_error") ? -1 : 0;
    }
};
}
"""

AVOIDANCE = r"""
#pragma once
#include <cstdio>
#include <cstdlib>
#include <string>
namespace unitree::robot::go2 {
struct ObstaclesAvoidClient {
    const std::string fault = std::getenv("TEST_FAULT");
    bool enabled = fault != "already_off";
    void SetTimeout(float) {}
    void Init() {}
    int SwitchGet(bool& value) {
        value = enabled;
        return fault == "avoid_read_error" ? -1 : 0;
    }
    int SwitchSet(bool value) {
        std::fprintf(stderr, "SWITCH %d\n", value);
        if (value && fault == "restore_error") return -1;
        if (fault != "stuck_on") enabled = value;
        // The server may have applied the change before losing the reply.
        return !value && fault == "lost_reply" ? -1 : 0;
    }
};
}
"""


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux abstract sockets and prctl required")
class SportWorker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        for name, text in (("channel/channel_factory.hpp", CHANNEL), ("go2/sport/sport_client.hpp", SPORT),
                           ("go2/obstacles_avoid/obstacles_avoid_client.hpp", AVOIDANCE)):
            header = root / "unitree/robot" / name
            header.parent.mkdir(parents=True)
            header.write_text(text)
        source = Path(__file__).resolve().parents[1] / "sdk/go2/go2_sport_worker.cpp"
        cls.binary = root / "fake_worker"
        subprocess.run(["g++", "-std=c++17", "-pthread", "-I", root, source, "-o", cls.binary],
                       check=True, timeout=30)

    @contextmanager
    def worker(self, action="forward", speed=0.12, duration=0.8, *, fault="", owner="ok",
               socket_type=socket.SOCK_SEQPACKET):
        iface = f"mock{threading.get_native_id()}"
        name = "\0robonix-go2-sport-owner-" + iface
        env = {"TEST_FAULT": fault}
        control, child = socket.socketpair(socket.AF_UNIX, socket_type)
        with control, child, socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as lock:
            lock.bind(name + ("-wrong" if owner == "wrong" else ""))
            if owner != "missing":
                env["GO2_OWNER_FD"] = str(lock.fileno())
            with subprocess.Popen([self.binary, iface, action, str(speed), str(duration)],
                                  stdin=child, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  bufsize=0, env=env, pass_fds=(lock.fileno(),)) as proc:
                child.close()
                lock.close()
                try:
                    yield proc, control, name
                finally:
                    if proc.poll() is None:
                        proc.kill()

    def read(self, stream):
        self.assertTrue(select.select([stream], [], [], 3)[0], "worker stalled")
        return stream.readline().strip()

    def ready(self, proc):
        self.assertEqual(self.read(proc.stdout), b"READY")
        self.assertEqual(self.read(proc.stderr), b"INIT")
        self.assertEqual(self.read(proc.stderr), b"STOP")

    def nav2_ready(self, proc, channel, *, already_off=False):
        channel.send(b"CLASSIC")
        self.assertEqual(self.read(proc.stderr), b"CLASSIC 1")
        self.assertEqual(self.read(proc.stdout), b"CLASSIC_OK")
        channel.send(b"NAV2")
        self.assertEqual(self.read(proc.stdout), b"AVOID_OFF")
        self.assertIn(b"enabled=false" if already_off else b"enabled=true", self.read(proc.stderr))
        if not already_off:
            self.assertEqual(self.read(proc.stderr), b"SWITCH 0")
            self.assertIn(b"disable code=0", self.read(proc.stderr))
            self.assertIn(b"verify code=0 enabled=false", self.read(proc.stderr))

    def pulse(self, proc, control):
        stamp = str(time.monotonic_ns()).encode()
        control.send(stamp)
        call = self.read(proc.stderr).split()
        self.assertEqual(call[:1], [b"MOVE"])
        return stamp, tuple(map(float, call[1:]))

    def finish(self, proc, *, ok, stopped=True, stops=1, timeout=1):
        out, err = proc.communicate(timeout=timeout)
        self.assertEqual(proc.returncode, 0 if ok else 1, (out, err))
        self.assertEqual(out.splitlines(), [b"STOPPED"] if stopped else [])
        self.assertEqual(err.splitlines().count(b"STOP"), stops, err)
        self.assertNotIn(b"MOVE ", err)
        return err

    def test_directions_and_explicit_stop(self):
        actions = dict(forward=(0.12, 0, 0), backward=(-0.12, 0, 0), left=(0, 0.12, 0), right=(0, -0.12, 0))
        actions.update({"turn-left": (0, 0, 0.25), "turn-right": (0, 0, -0.25)})

        def check(action):
            expected = actions[action]
            with self.worker(action, max(map(abs, expected))) as (proc, control, name):
                self.ready(proc)
                with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as competitor:
                    with self.assertRaises(OSError) as ex:
                        competitor.bind(name)
                    self.assertEqual(ex.exception.errno, errno.EADDRINUSE)
                for _ in range(2):
                    self.assertEqual(self.pulse(proc, control)[1], expected)
                control.send(b"STOP")
                self.assertIn(b"moves=2", self.finish(proc, ok=True))
                with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as competitor:
                    competitor.bind(name)

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(check, actions))

    def test_stop_without_motion(self):
        with self.worker("stop", 0, 0) as (proc, _, _):
            self.ready(proc)
            self.finish(proc, ok=True, stops=0)

    def test_classic_requires_ack_and_a_separate_pulse(self):
        for fault in ("", "classic_error"):
            with self.worker(fault=fault) as (proc, channel, _):
                self.ready(proc)
                channel.send(b"CLASSIC")
                self.assertEqual(self.read(proc.stderr), b"CLASSIC 1")
                if not fault:
                    self.assertEqual(self.read(proc.stdout), b"CLASSIC_OK")
                    self.pulse(proc, channel)
                    channel.send(b"STOP")
                self.finish(proc, ok=not fault)

    def test_duration_limit(self):
        with self.worker(duration=0.2) as (proc, control, _):
            self.ready(proc)
            start = time.monotonic()
            for _ in range(4):
                self.pulse(proc, control)
                time.sleep(0.035)
            self.finish(proc, ok=True)
            self.assertTrue(0.19 <= time.monotonic() - start < 0.5)

    def test_tracking_veto_before_first_move_still_confirms_stop(self):
        with self.worker("track", 0, 30) as (proc, channel, _):
            self.ready(proc)
            self.nav2_ready(proc, channel)
            channel.send(b"STOP")
            err = self.finish(proc, ok=True)
            self.assertIn(b"moves=0", err)
            self.assertIn(b"STOP\nSWITCH 1\n", err)
            self.assertIn(b"restored code=0 enabled=true", err)

    def test_tracking_preserves_off_and_reports_restore_failure(self):
        for fault in ("already_off", "restore_error"):
            with self.subTest(fault=fault), self.worker("track", 0, 0, fault=fault) as (proc, channel, _):
                self.ready(proc)
                self.nav2_ready(proc, channel, already_off=fault == "already_off")
                channel.send(b"STOP")
                if fault == "restore_error":
                    self.assertEqual(self.read(proc.stdout), b"AVOID_RESTORE_FAILED")
                err = self.finish(proc, ok=fault == "already_off")
                if fault == "already_off":
                    self.assertNotIn(b"SWITCH", err)

    def test_unverified_switch_prevents_move_and_recovers_uncertain_writes(self):
        for fault in ("avoid_read_error", "lost_reply", "stuck_on", "no_nav2"):
            with self.subTest(fault=fault), self.worker("track", 0, 0, fault=fault) as (proc, channel, _):
                self.ready(proc)
                channel.send(b"CLASSIC")
                self.assertEqual(self.read(proc.stdout), b"CLASSIC_OK")
                if fault == "no_nav2":
                    channel.send(struct.pack("=Qff", time.monotonic_ns(), .1, 0.))
                else:
                    channel.send(b"NAV2")
                    self.assertEqual(self.read(proc.stdout), b"AVOID_FAILED")
                err = self.finish(proc, ok=False)
                if fault in ("avoid_read_error", "no_nav2"):
                    self.assertNotIn(b"SWITCH", err)
                else:
                    self.assertIn(b"STOP\nSWITCH 1\n", err)
                    self.assertIn(b"restored code=0 enabled=true", err)

    def test_tracking_accepts_new_bounded_commands_and_stops_on_loss(self):
        for fault in ("none", "drop", "repeat", "before_classic", "reverse", "nan", "limit", "yaw_limit"):
            with self.subTest(fault=fault), self.worker("track", 0, 0) as (proc, channel, _):
                self.ready(proc)
                if fault != "before_classic":
                    self.nav2_ready(proc, channel)
                v = {"reverse": -.1, "nan": float("nan"), "limit": .251}.get(fault, .1)
                packet = struct.pack("=Qff", time.monotonic_ns(), v, .401 if fault == "yaw_limit" else .2)
                channel.send(packet)
                if fault in ("none", "drop", "repeat"):
                    self.assertEqual(self.read(proc.stderr), b"MOVE 0.1 0 0.2")
                    if fault == "repeat":
                        channel.send(packet)
                    if fault == "none":
                        channel.send(struct.pack("=Qff", time.monotonic_ns(), .25, -.40))
                        self.assertEqual(self.read(proc.stderr), b"MOVE 0.25 0 -0.4")
                        channel.send(struct.pack("=Qff", time.monotonic_ns(), 0., 0.))
                        self.assertEqual(self.read(proc.stderr), b"STOP")
                        channel.send(struct.pack("=Qff", time.monotonic_ns(), 0., -.22))
                        self.assertEqual(self.read(proc.stderr), b"MOVE 0 0 -0.22")
                        channel.send(b"STOP")
                err = self.finish(proc, ok=fault == "none")
                if fault != "before_classic":
                    self.assertIn(b"STOP\nSWITCH 1\n", err)

    def test_reject_before_sdk_init(self):
        for options in [dict(owner="missing"), dict(owner="wrong"), dict(socket_type=socket.SOCK_STREAM),
                        dict(action="track", speed=0, duration=-1), dict(action="track", speed=0, duration=1e18),
                        dict(action="jump"), dict(action="turn-right", speed=0.251),
                        dict(duration=1.0), dict(action="turn-left", speed=0.25, duration=1.5),
                        *(dict(speed=v) for v in (0, -0.1, 0.121, "inf", "nan", "0.1x")),
                        *(dict(duration=t) for t in (0.199, 1.501, "nan", "inf"))]:
            with self.subTest(options=options), self.worker(**options) as (proc, _, _):
                err = self.finish(proc, ok=False, stopped=False, stops=0)
                self.assertNotIn(b"INIT", err)

    def test_control_loss_and_sdk_failures(self):
        def check(case):
            with self.worker(fault=case) as (proc, control, _):
                self.ready(proc)
                stamp, _ = self.pulse(proc, control)
                if case == "disconnect":
                    control.close()
                elif case.startswith("SIG"):
                    proc.send_signal(getattr(signal, case))
                elif case == "replay":
                    control.send(stamp)
                elif case in ("stop_error", "stop_throw_once"):
                    control.send(b"STOP")
                attempts = {"stop_error": 3, "stop_throw_once": 2}.get(case, 1)
                err = self.finish(proc, ok=case == "stop_throw_once", stopped=case != "stop_error", stops=attempts)
                if case == "timeout":
                    self.assertIn(b"heartbeat timeout", err)
                    self.assertTrue(0.16 <= (time.monotonic_ns() - int(stamp)) / 1e9 < 0.5)

        with ThreadPoolExecutor(max_workers=10) as pool:
            list(pool.map(check, ("disconnect", "SIGTERM", "SIGHUP", "SIGINT", "timeout", "replay", "move_error", "move_throw",
                                  "stop_error", "stop_throw_once")))

    def test_initial_stop_failure(self):
        with self.worker(fault="startup_error") as (proc, _, _):
            self.assertEqual(self.read(proc.stderr), b"INIT")
            self.assertTrue(select.select([proc.stdout], [], [], 3)[0])
            self.finish(proc, ok=False, stopped=False, stops=3)

    def test_no_move_without_valid_heartbeat(self):
        def check(packet):
            with self.worker() as (proc, control, _):
                self.ready(proc)
                if packet is not None:
                    control.send(packet)
                err = self.finish(proc, ok=False, timeout=3)
                self.assertIn(b"moves=0", err)
                if packet is None:
                    self.assertIn(b"heartbeat timeout", err)

        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(check, (None, b"STOP", b"invalid", str(time.monotonic_ns()).encode(),
                                  str(time.monotonic_ns() + 10_000_000_000).encode())))


if __name__ == "__main__":
    unittest.main()
