# Apache-2.0
"""Follower: a frame's boxes to a robot's move; and the ROS 2 node's messages."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from easydetect import Follower, Results
from easydetect.robot import draw_move

W, H = 640, 480


def seen(*rows, ids=None) -> Results:
    """A frame of 640x480 with ``(cx, cy, w, h, class)`` boxes."""
    data = [[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
            + ([ids[i]] if ids else []) + [0.9, c] for i, (cx, cy, w, h, c) in enumerate(rows)]
    boxes = np.array(data, np.float32) if data else np.zeros((0, 7 if ids else 6), np.float32)
    return Results(np.zeros((H, W, 3), np.uint8), names={0: "person", 1: "ball"}, boxes=boxes)


def test_straight_ahead_goes_forward_only():
    move = Follower("person")(seen((320, 240, 60, 100, 0)))
    assert move.found and move.turn == 0 and move.forward > 0.5 and move.pan == 0


def test_turns_to_the_side_it_is_on():
    follow = Follower("person")
    right, left = follow(seen((600, 240, 60, 100, 0))), Follower()(seen((40, 240, 60, 100, 0)))
    assert right.turn > 0 and right.pan > 0 and left.turn < 0 and left.pan < 0
    assert right.turn == pytest.approx(-left.turn, abs=1e-6)
    ahead = Follower("person")(seen((330, 240, 60, 100, 0)))
    assert right.forward < ahead.forward


def test_the_edge_of_the_picture_is_half_the_field_of_view():
    assert Follower(fov=60)(seen((640, 240, 20, 20, 0))).pan == pytest.approx(30, abs=0.01)


def test_distance_from_the_real_height():
    focal = 320 / np.tan(np.radians(30))
    move = Follower("person", height=1.7, stop=1.0)(seen((320, 240, 80, 200, 0)))
    assert move.distance == pytest.approx(1.7 * focal / 200, rel=1e-4) and not move.near
    move = Follower("person", height=0.5, stop=1.5)(seen((320, 240, 80, 200, 0)))
    assert move.near and move.forward == 0


def test_stops_when_near_and_when_not_seen():
    follow = Follower("person")
    near = follow(seen((320, 240, 200, 400, 0)))
    assert near.near and near.forward == 0 and near.found
    for frame in (seen(), seen((320, 240, 60, 100, 1)), None):
        move = follow(frame)
        assert not move.found and move.forward == 0 and move.turn == 0


def test_stays_with_the_one_it_began_with():
    follow = Follower("person", patience=2)
    assert follow(seen((200, 240, 80, 160, 0), (500, 240, 40, 80, 0), ids=[4, 7])).id == 4
    # the other one comes nearer: still 4
    assert follow(seen((210, 240, 80, 160, 0), (500, 240, 200, 300, 0), ids=[4, 7])).id == 4
    # 4 is gone: waits for it, then takes the other
    alone = seen((500, 240, 200, 300, 0), ids=[7])
    assert [follow(alone).found for _ in range(3)] == [False, False, True]


def test_the_same_one_under_a_new_id_is_followed_on():
    follow = Follower("person")
    follow(seen((200, 240, 80, 160, 0), (500, 240, 40, 80, 0), ids=[4, 7]))
    assert follow(seen((205, 240, 80, 160, 0), ids=[9])).id == 9
    # one that was there before is another, even in its place
    follow = Follower("person")
    follow(seen((200, 240, 80, 160, 0), ids=[4]))
    assert not follow(seen((205, 240, 80, 160, 0), ids=[2])).found


def test_stays_by_overlap_without_ids():
    follow = Follower("person")
    follow(seen((200, 240, 80, 160, 0)))
    move = follow(seen((500, 240, 200, 300, 0), (215, 240, 80, 160, 0)))
    assert move.box[0] == pytest.approx(175)


@pytest.mark.parametrize("bad", [{"fov": 0}, {"fov": 200}, {"height": 0}, {"stop": 2}])
def test_wrong_settings_are_refused(bad):
    with pytest.raises(ValueError):
        Follower(**bad)


def test_summary_is_json_and_the_picture_is_a_copy():
    frame = seen((500, 240, 60, 100, 0))
    move = Follower("person", height=1.7)(frame)
    assert json.loads(json.dumps(move.summary()))["name"] == "person"
    assert draw_move(frame.orig_img, move).any() and not frame.orig_img.any()


# ---------------------------------------------------------------- ROS 2


def picture(encoding: str, data: np.ndarray, pad: int = 0) -> SimpleNamespace:
    rows = data.reshape(data.shape[0], -1)
    rows = np.pad(rows, ((0, 0), (0, pad)))
    return SimpleNamespace(encoding=encoding, height=data.shape[0], width=data.shape[1],
                           step=rows.shape[1], data=rows.tobytes())


def test_camera_pictures_become_bgr():
    from easydetect.errors import EasyDetectError
    from easydetect.ros import to_bgr

    bgr = np.random.default_rng(0).integers(0, 255, (4, 6, 3), np.uint8)
    assert (to_bgr(picture("bgr8", bgr)) == bgr).all()
    assert (to_bgr(picture("rgb8", bgr[..., ::-1], pad=5)) == bgr).all()     # padded rows
    assert to_bgr(picture("mono8", bgr[..., :1])).shape == (4, 6, 3)
    assert to_bgr(picture("yuv422_yuy2", bgr[..., :2])).shape == (4, 6, 3)
    with pytest.raises(EasyDetectError, match="16UC1"):
        to_bgr(picture("16UC1", bgr[..., :2]))


def test_ros_without_ros_says_what_to_do(monkeypatch, capsys):
    from easydetect.cli import main

    monkeypatch.setitem(sys.modules, "rclpy", None)
    assert main(["ros", "model=ed-s"]) == 1
    assert "source" in capsys.readouterr().err
    assert main(["ros", "camera=/x"]) == 2


def test_follow_prints_one_line_a_frame(monkeypatch, capsys):
    from easydetect import cli, model

    class Fake:
        def __init__(self, *a, **k): ...
        def track(self, source, stream, **k):
            return iter([seen((500, 240, 60, 100, 0), ids=[1]), seen(ids=[])])

    monkeypatch.setattr(model, "Detector", Fake)
    assert cli.main(["follow", "source=0", "target=person", "height=1.7"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines[0]["turn"] > 0 and lines[0]["distance"] and not lines[1]["found"]
    assert cli.main(["follow"]) == 2
