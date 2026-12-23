# Apache-2.0
"""A ROS 2 node: camera pictures in, detections out.

    easydetect ros model=ed-s image=/camera/image_raw
    easydetect ros model=best.onnx image=/image_raw/compressed follow=person
    easydetect ros model=best.npz image=/camera/image_raw

Subscribes to ``sensor_msgs/Image`` (or ``CompressedImage`` when the topic ends
in ``/compressed``) and publishes ``vision_msgs/Detection2DArray`` on
``/detections``. With ``follow=<class>`` it also publishes the velocity that
goes to that object, ``geometry_msgs/Twist`` on ``/cmd_vel``. An inspector
(``.npz``) publishes whether the product is good, ``std_msgs/Bool`` on ``/ok``,
and where the defects are on ``/detections``. Pictures need
no cv_bridge. Run it in a shell where ROS 2 is sourced, with
``ros-<distro>-vision-msgs`` installed (docs/robots.md has the commands).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .errors import EasyDetectError

#: encodings read as they are: channels, and the cv2 conversion to BGR
_ENCODINGS = {
    "bgr8": (3, None), "8UC3": (3, None), "rgb8": (3, "COLOR_RGB2BGR"),
    "bgra8": (4, "COLOR_BGRA2BGR"), "rgba8": (4, "COLOR_RGBA2BGR"),
    "mono8": (1, "COLOR_GRAY2BGR"), "8UC1": (1, "COLOR_GRAY2BGR"),
    "yuv422_yuy2": (2, "COLOR_YUV2BGR_YUYV"), "yuyv": (2, "COLOR_YUV2BGR_YUYV"),
    "yuv422": (2, "COLOR_YUV2BGR_UYVY"), "uyvy": (2, "COLOR_YUV2BGR_UYVY"),
}


def to_bgr(msg) -> np.ndarray:
    """The BGR picture of a ``sensor_msgs/Image`` or ``CompressedImage``."""
    import cv2

    data = np.frombuffer(msg.data, np.uint8)
    if not hasattr(msg, "encoding"):                        # CompressedImage
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise EasyDetectError(f"a compressed picture that cannot be read ({msg.format})")
        return img
    if msg.encoding not in _ENCODINGS:
        raise EasyDetectError(f"pictures come as {msg.encoding!r}, which is not one of "
                              f"{', '.join(_ENCODINGS)}")
    channels, code = _ENCODINGS[msg.encoding]
    # a row can be longer than its pixels (step), and is cut to them
    img = data.reshape(msg.height, msg.step)[:, :msg.width * channels]
    img = img.reshape(msg.height, msg.width, channels)
    return cv2.cvtColor(img, getattr(cv2, code)) if code else img


def from_bgr(img: np.ndarray, header):
    """A ``sensor_msgs/Image`` (bgr8) of a BGR picture."""
    from sensor_msgs.msg import Image

    msg = Image()
    msg.header = header
    msg.height, msg.width = img.shape[:2]
    msg.encoding, msg.step = "bgr8", img.shape[1] * 3
    msg.data = np.ascontiguousarray(img).tobytes()
    return msg


def to_detections(result, header):
    """The ``vision_msgs/Detection2DArray`` of a :class:`Results`: class names in
    ``class_id``, the track id in ``id``, boxes in pixels."""
    from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

    out = Detection2DArray()
    out.header = header
    boxes = result.boxes
    ids = boxes.id
    for i, (cx, cy, w, h) in enumerate(boxes.xywh.tolist()):
        det = Detection2D()
        det.header = header
        det.bbox.center.position.x, det.bbox.center.position.y = cx, cy
        det.bbox.size_x, det.bbox.size_y = w, h
        det.id = str(int(ids[i])) if ids is not None else ""
        guess = ObjectHypothesisWithPose()
        guess.hypothesis.class_id = result.name_of(boxes.cls[i])
        guess.hypothesis.score = float(boxes.conf[i])
        det.results.append(guess)
        out.detections.append(det)
    return out


def to_defects(result, header):
    """The ``vision_msgs/Detection2DArray`` of an :class:`InspectResult`: a box of
    class ``defect`` a region, none for a good product."""
    from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

    out = Detection2DArray()
    out.header = header
    for region in [] if result.moving else result.regions:
        x1, y1, x2, y2 = region["box"]
        det = Detection2D()
        det.header = header
        det.bbox.center.position.x, det.bbox.center.position.y = (x1 + x2) / 2, (y1 + y2) / 2
        det.bbox.size_x, det.bbox.size_y = x2 - x1, y2 - y1
        guess = ObjectHypothesisWithPose()
        guess.hypothesis.class_id, guess.hypothesis.score = "defect", region["score"]
        det.results.append(guess)
        out.detections.append(det)
    return out


def make_node(model="ed-s", image: str = "/camera/image_raw", detections: str = "/detections",
              conf: float = 0.5, device: str = "AUTO", follow=None, cmd_vel: str = "/cmd_vel",
              stamped: bool = False, speed: float = 0.2, steer: float = 0.8, fov: float = 60.0,
              height: float | None = None, stop: float | None = None, plot: str | None = None,
              timeout: float = 0.5, ok: str = "/ok"):
    """The node, for a program that spins its own (see :func:`run` for the settings)."""
    try:
        from geometry_msgs.msg import Twist, TwistStamped
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CompressedImage, Image
        from std_msgs.msg import Bool
        from vision_msgs.msg import Detection2DArray
    except ImportError as exc:
        raise EasyDetectError(
            f"ROS 2 is not in this Python ({exc}). Source it first (source "
            "/opt/ros/<distro>/setup.bash) and install vision_msgs "
            "(sudo apt install ros-<distro>-vision-msgs)") from exc
    from .inspector import Inspector, Steady
    from .model import Detector
    from .robot import Follower, draw_move

    if isinstance(model, (str, Path)) and str(model).endswith(".npz"):
        model = Inspector(model, device=device, verbose=False)
    inspects = isinstance(model, Inspector)
    if inspects and follow:
        raise EasyDetectError("follow needs a detector: an inspector (.npz) says whether a "
                              "product is good, not what to go to")
    detector = model if inspects or hasattr(model, "track") else Detector(
        model, device=device, verbose=False)
    steady = Steady()
    velocity = TwistStamped if stamped else Twist

    class DetectorNode(Node):
        def __init__(self) -> None:
            super().__init__("easydetect")
            self.follower = Follower(follow if follow is not True else None, fov=fov,
                                     height=height, stop=stop) if follow else None
            self.said = ""
            self.heard = None               # when the last picture came
            kind = CompressedImage if image.endswith("/compressed") else Image
            self.pub = self.create_publisher(Detection2DArray, detections, 10)
            self.pub_plot = self.create_publisher(Image, plot, 1) if plot else None
            self.pub_ok = self.create_publisher(Bool, ok, 10) if inspects else None
            self.pub_vel = self.create_publisher(velocity, cmd_vel, 1) if follow else None
            # the newest picture only: a slow model skips frames, it does not lag
            qos = type(qos_profile_sensor_data)(
                depth=1, reliability=qos_profile_sensor_data.reliability,
                history=qos_profile_sensor_data.history)
            self.create_subscription(kind, image, self.on_image, qos)
            if follow:
                self.create_timer(timeout / 2, self.watch)
            self.get_logger().info(f"{image} -> {detections}"
                                   + (f", {ok}" if inspects else "")
                                   + (f", following on {cmd_vel}" if follow else ""))

        def drive(self, forward: float, turn: float) -> None:
            msg = velocity()
            twist = msg.twist if stamped else msg
            if stamped:
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.header.frame_id = "base_link"
            twist.linear.x = float(forward * speed)
            twist.angular.z = float(-turn * steer) + 0.0    # ROS turns left on positive
            self.pub_vel.publish(msg)

        def watch(self) -> None:
            """No picture for ``timeout`` seconds: stand still."""
            now = self.get_clock().now().nanoseconds / 1e9
            if self.heard is not None and now - self.heard > timeout:
                self.heard = None
                self.drive(0.0, 0.0)
                self.get_logger().warning(f"no picture for {timeout} s: stopped")

        def on_image(self, msg) -> None:
            try:
                img = to_bgr(msg)
            except EasyDetectError as exc:
                if str(exc) != self.said:                   # once, not at every frame
                    self.said = str(exc)
                    self.get_logger().error(self.said)
                return
            if inspects:
                result = steady(detector(img)[0])
                self.pub.publish(to_defects(result, msg.header))
                if not result.moving:               # nothing is said of one being put down
                    self.pub_ok.publish(Bool(data=result.ok))
            else:
                result = detector.track(img, conf=conf, persist=True)[0]
                self.pub.publish(to_detections(result, msg.header))
            self.heard = self.get_clock().now().nanoseconds / 1e9
            move = None
            if self.follower is not None:
                move = self.follower(result)
                self.drive(move.forward, move.turn)
            if self.pub_plot is not None and self.pub_plot.get_subscription_count():
                drawn = result.plot()
                self.pub_plot.publish(from_bgr(draw_move(drawn, move) if move else drawn,
                                               msg.header))

    return DetectorNode()


def run(**settings) -> None:
    """Start the node and stay in it until Ctrl+C.

    * ``model``, ``conf``, ``device``: the detector (a name, a file, ``hub:…``),
      or an inspector (a ``.npz`` that ``Inspector.train`` wrote): then ``ok`` is
      the topic that says whether the product is good, true or false, and
      ``detections`` has a ``defect`` box for each odd place.
    * ``image``: the camera's topic; ``detections``: where the answers go.
    * ``plot``: a topic for the picture with its boxes drawn (none by default).
    * ``follow``: a class to go to, on ``cmd_vel`` (``stamped=True`` for a base
      that takes ``TwistStamped``); ``speed`` in m/s and ``steer`` in rad/s are
      the most it asks for; ``fov``, ``height``, ``stop`` as in
      :class:`easydetect.Follower`. It stands still when the object is not
      seen or no picture came for ``timeout`` seconds, and when the node ends."""
    import signal
    import threading

    try:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.signals import SignalHandlerOptions
    except ImportError as exc:
        raise EasyDetectError("ROS 2 is not in this Python: source it first "
                              "(source /opt/ros/<distro>/setup.bash)") from exc
    # Ctrl+C ends the loop below between two messages. ROS 2's own handler would close
    # everything at once, before the robot could be told to stand still.
    ended, before = threading.Event(), {}
    for name in (signal.SIGINT, signal.SIGTERM):
        try:
            before[name] = signal.signal(name, lambda *_: ended.set())
        except ValueError:                      # not the main thread: whoever started it ends it
            break
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = make_node(**settings)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        while rclpy.ok() and not ended.is_set():
            executor.spin_once(timeout_sec=0.1)
    finally:
        if node is not None:
            if node.pub_vel is not None and rclpy.ok():
                node.drive(0.0, 0.0)
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        for name, handler in before.items():
            signal.signal(name, handler)
