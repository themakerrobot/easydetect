# Apache-2.0
"""The ROS 2 node against a camera that is a picture: run where ROS 2 is sourced.

    python tests/ros_check.py [model]

It starts ``easydetect ros``, publishes a road with cars as ``sensor_msgs/Image``
and then as ``CompressedImage``, and checks the detections, the velocity that
goes to a car, and that it stops when the pictures do."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image
from vision_msgs.msg import Detection2DArray

ROAD = Path(__file__).resolve().parents[1] / "site" / "samples" / "road.jpg"


def message(img: np.ndarray, compressed: bool):
    if compressed:
        msg = CompressedImage()
        msg.format, msg.data = "jpeg", cv2.imencode(".jpg", img)[1].tobytes()
        return msg
    msg = Image()                           # rgb8, each row longer than its pixels
    rows = np.pad(img[:, :, ::-1].reshape(len(img), -1), ((0, 0), (0, 16)))
    msg.height, msg.width, msg.encoding = img.shape[0], img.shape[1], "rgb8"
    msg.step, msg.data = rows.shape[1], rows.tobytes()
    return msg


def check(model: str, compressed: bool) -> None:
    topic = "/cam/image_raw" + ("/compressed" if compressed else "")
    node = rclpy.create_node("feed")
    camera = node.create_publisher(CompressedImage if compressed else Image, topic,
                                   qos_profile_sensor_data)
    found, moves, drawn = [], [], []
    node.create_subscription(Detection2DArray, "/detections", found.append, 10)
    node.create_subscription(Twist, "/cmd_vel", moves.append, 10)
    node.create_subscription(Image, "/drawn", drawn.append, 1)
    run = subprocess.Popen([sys.executable, "-m", "easydetect.cli", "ros", f"model={model}",
                            f"image={topic}", "follow=car", "plot=/drawn", "conf=0.4"],
                           env=dict(os.environ))
    msg, until = message(cv2.imread(str(ROAD)), compressed), time.time() + 90
    msg.header.frame_id = "cam"
    try:
        while len(found) < 15 and time.time() < until:
            msg.header.stamp = node.get_clock().now().to_msg()
            camera.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.1)
        assert len(found) >= 15, "no detections came"
        last = found[-1]
        names = [d.results[0].hypothesis.class_id for d in last.detections]
        print(topic, names)
        assert "car" in names and last.header.frame_id == "cam"
        assert all(d.id and d.bbox.size_x > 0 for d in last.detections)
        assert drawn and drawn[-1].encoding == "bgr8"
        assert any(m.linear.x > 0 for m in moves), "it did not go to the car"
        assert max(m.linear.x for m in moves) <= 0.2
        until = time.time() + 2                             # the camera falls silent
        while time.time() < until:
            rclpy.spin_once(node, timeout_sec=0.1)
        assert moves[-1].linear.x == 0 and moves[-1].angular.z == 0, "it did not stop"
        until = time.time() + 20                            # ended while it drives
        while moves[-1].linear.x == 0 and time.time() < until:
            camera.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.1)
        assert moves[-1].linear.x > 0, "it did not go on"
        run.send_signal(signal.SIGINT)
        until = time.time() + 2
        while time.time() < until:
            camera.publish(msg)
            rclpy.spin_once(node, timeout_sec=0.05)
        assert moves[-1].linear.x == 0 and moves[-1].angular.z == 0, "it ended still driving"
    finally:
        run.send_signal(signal.SIGINT)
        code = run.wait(timeout=20)
        node.destroy_node()
    assert code == 0, f"the node ended with {code}"


def inspect() -> None:
    """An inspector's node: true for the product it learnt, false with a spot on it."""
    from std_msgs.msg import Bool

    from easydetect import Inspector

    good = cv2.resize(cv2.imread(str(ROAD)), (640, 480))
    bad = good.copy()
    bad[200:280, 280:380] = (30, 30, 220)
    model = Inspector(verbose=False).train([good] * 5, imgsz=140, vary=2, project=mkdtemp())
    node = rclpy.create_node("feed")
    camera = node.create_publisher(Image, "/cam/image_raw", qos_profile_sensor_data)
    said, found = [], []
    node.create_subscription(Bool, "/ok", said.append, 10)
    node.create_subscription(Detection2DArray, "/detections", found.append, 10)
    run = subprocess.Popen([sys.executable, "-m", "easydetect.cli", "ros", f"model={model}",
                            "image=/cam/image_raw"], env=dict(os.environ))
    try:
        for img, want in ((good, True), (bad, False)):
            said.clear()
            until = time.time() + 90
            while [m.data for m in said[-5:]] != [want] * 5 and time.time() < until:
                camera.publish(message(img, False))
                rclpy.spin_once(node, timeout_sec=0.1)
            assert [m.data for m in said[-5:]] == [want] * 5, f"/ok is not {want}"
            print("/ok", want, len(found[-1].detections))
        assert found[-1].detections[0].results[0].hypothesis.class_id == "defect"
    finally:
        run.send_signal(signal.SIGINT)
        code = run.wait(timeout=20)
        node.destroy_node()
    assert code == 0, f"the node ended with {code}"


if __name__ == "__main__":
    rclpy.init()
    inspect()
    for kind in (False, True):
        check(sys.argv[1] if len(sys.argv) > 1 else "ed-n", kind)
    rclpy.shutdown()
    print("ROS 2 node: ok")
