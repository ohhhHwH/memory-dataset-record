"""Short-window front camera observations. No control decisions on individual frames."""
from collections import deque
import os
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import time

from .state import timestamp
from ..camera_stream import packets

TOPIC = "/camera/color/image_raw"


class StaleCamera(RuntimeError):
    """No current frame. A tracking session can recover only after stopping."""


class FrontCamera:
    def __init__(self, output=None):
        import cv2
        cv2.setNumThreads(1)
        self.output = output
        self.topic = TOPIC
        self.frames = deque(maxlen=96)
        self.last_stamp = 0
        self.source = None
        self.peer = None
        self.buffer = bytearray()

    def receive(self, msg):
        import cv2
        import numpy as np
        stamp = timestamp(msg.header.stamp)
        if stamp <= self.last_stamp:
            return
        self.last_stamp = stamp
        channels = {"rgb8": 3, "bgr8": 3, "mono8": 1}.get(msg.encoding)
        if (not channels or msg.width < 160 or msg.height < 100 or msg.step < msg.width*channels
                or len(msg.data) < msg.height*msg.step):
            raise RuntimeError("不支持的前摄格式")
        received = time.monotonic_ns()
        image = np.ndarray((msg.height, msg.width, channels), np.uint8,
                           buffer=msg.data, strides=(msg.step, channels, 1))
        # Limit retained pixels and feature extraction cost on the Jetson.
        width = min(480, msg.width)
        gray = cv2.resize(image, (width, round(width*msg.height/msg.width)))
        if channels == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY if msg.encoding == "bgr8" else cv2.COLOR_RGB2GRAY)
        self.source = [msg.width, msg.height, msg.encoding]
        self.frames.append((received, gray))

    def poll(self):
        """Read bounded JPEGs without blocking a motion heartbeat on a frame."""
        if self.peer is None:
            return
        try:
            block = self.peer.recv(512 * 1024)
        except BlockingIOError:
            return
        if not block:
            raise RuntimeError("前摄连接关闭")
        self.buffer.extend(block)
        for _, stamp, w, h, jpeg in packets(self.buffer):
            if stamp > self.last_stamp:
                self._jpeg(jpeg, stamp, stamp, (w, h))

    def receive_compressed(self, msg):
        stamp = timestamp(msg.header.stamp)
        age = time.time_ns() - stamp
        if stamp <= self.last_stamp or not 0 <= age < 1_000_000_000:
            return
        if "jpeg" not in msg.format or not msg.data:
            raise RuntimeError("不支持的前摄压缩格式")
        # The private bridge timestamps at acquisition. DDS queueing must
        # never make an old frame appear current to the motion supervisor.
        self._jpeg(msg.data, stamp, time.monotonic_ns()-age)

    def _jpeg(self, jpeg, stamp, observed, size=None):
        import cv2
        import numpy as np
        gray = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        if gray is None or (size and gray.shape != ((size[1]+3)//4, (size[0]+3)//4)):
            raise RuntimeError("前摄 JPEG 解码失败")
        self.source = [*size, "jpeg"] if size else [gray.shape[1], gray.shape[0], "jpeg_preview"]
        self.last_stamp = stamp
        self.frames.append((observed, gray))

    def start(self, stack, node, spin, deploy, interface, *, recording=False, compressed_topic=None):
        from rclpy.qos import ReliabilityPolicy, QoSProfile
        from sensor_msgs.msg import CompressedImage, Image
        from ..sensors import start_camera_daemon
        self.topic = compressed_topic or TOPIC
        recording = recording or bool(os.environ.get("GO2_RECORDER_PID"))
        deadline = time.monotonic() + (5. if recording else 1.6)
        while time.monotonic() < deadline and not node.count_publishers(self.topic):
            spin()
        if not node.count_publishers(self.topic):
            if recording:
                raise RuntimeError("未发现录制器的前摄话题，停止本次运动")
            scratch = Path(stack.enter_context(TemporaryDirectory(prefix="go2-view-")))
            path = start_camera_daemon(stack, deploy, scratch, interface, 0, 10)
            deadline = time.monotonic() + 4
            while not path.exists() and time.monotonic() < deadline:
                spin()
            self.peer = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
            self.peer.connect(str(path))
            self.peer.setblocking(False)
        else:
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            if compressed_topic:
                node.create_subscription(CompressedImage, self.topic, self.receive_compressed, qos)
            else:
                node.create_subscription(Image, self.topic, self.receive, qos)
        deadline = time.monotonic() + 10
        while len(self.frames) < 4 and time.monotonic() < deadline:
            spin()
            self.poll()
        if len(self.frames) < 4 or node.count_publishers(self.topic) != int(self.peer is None):
            raise RuntimeError("要求唯一的 GO2 前摄发布者和连续画面")
        self.fresh()

    def fresh(self):
        if not self.frames or not 0 <= time.monotonic_ns() - self.frames[-1][0] <= 1_000_000_000:
            raise StaleCamera("前摄画面已中断")

    def wait_after_stop(self, session):
        """Require a new burst from the same topic. Never replay pre-stop frames."""
        since = time.monotonic_ns()
        deadline = since + 10_000_000_000  # same budget as initial acquisition
        print("GO2_CAMERA_WAIT 已停车，等待连续新画面", flush=True)
        while time.monotonic_ns() < deadline:
            session.tick(parked=True)
            m = session.m
            if not m.stopped() or m.writers() != session.baseline:
                raise RuntimeError("等待前摄恢复时底盘或运动发布者变化")
            if len(self.frames) < 4 or self.frames[-4][0] <= since:
                continue
            times = [self.frames[i][0] for i in range(-4, 0)]
            if (all(0 < b-a <= 1_000_000_000 for a, b in zip(times, times[1:]))
                    and 0 <= time.monotonic_ns()-times[-1] <= 1_000_000_000
                    and m.node.count_publishers(self.topic) == 1):
                print(f"GO2_CAMERA_RESUMED waited_ms={(time.monotonic_ns()-since)//10**6}", flush=True)
                return
        raise StaleCamera(f"停车后前摄未恢复连续画面，话题 {self.topic}")

    def summary(self):
        frames = list(self.frames)
        return dict(topic=self.topic if self.peer is None else "camera_ipc", source=self.source, frames=len(frames),
                    fps=round((len(frames)-1)*1e9 / max(1, frames[-1][0]-frames[0][0]), 2))

    def observe(self, start_ns, end_ns, action):
        import cv2
        from .vision import estimate_motion
        frames = [(t, img) for t, img in self.frames
                  if start_ns-700_000_000 <= t <= end_ns+700_000_000]
        if self.output:
            folder = self.output / action
            folder.mkdir()
            for t, img in frames:
                if not cv2.imwrite(str(folder / f"{t}.jpg"), img):
                    raise RuntimeError("写入前摄证据失败")
        if len(frames) < 3 or frames[0][0] > start_ns or frames[-1][0] < end_ns:
            return dict(reliable=False, consistent=None, frames=len(frames),
                        explanation="运动前后的画面不完整")
        return estimate_motion(frames, action)
