# Apache-2.0
"""From what a camera sees to how a robot moves.

    from easydetect import Detector, Follower

    model, follow = Detector("ed-s"), Follower("person")
    for result in model.track(source=0, stream=True):
        move = follow(result)
        robot.drive(move.forward, move.turn)      # your robot's own call

``Follower`` keeps one object in the middle of the picture and goes to it:
``turn`` is -1 (left) to 1 (right), ``forward`` 0 (stand) to 1. Both are 0 the
moment the object is not seen, and ``forward`` is 0 once it is near. Given the
object's real height it also says how far away it is.

It answers with numbers and moves nothing by itself. A robot needs its own
stop: bumpers, a speed limit, a switch within reach.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from .results import Results


@dataclass
class Move:
    """What to do about one frame."""

    turn: float = 0.0               #: -1 (left) … 1 (right)
    forward: float = 0.0            #: 0 (stand) … 1 (full speed)
    found: bool = False             #: whether the object is in this frame
    near: bool = False              #: close enough: it stopped going forward
    pan: float = 0.0                #: degrees from the middle of the picture, right positive
    tilt: float = 0.0               #: degrees from the middle of the picture, up positive
    distance: float | None = None   #: metres, when the object's height is known
    name: str = ""
    id: int | None = None           #: its track id, with Detector.track
    box: tuple[float, float, float, float] | None = None    #: x1 y1 x2 y2 in pixels

    def summary(self) -> dict:
        """As plain numbers, for JSON or a serial line."""
        row = asdict(self)
        for key, digits in (("turn", 3), ("forward", 3), ("pan", 1), ("tilt", 1)):
            row[key] = round(row[key], digits)
        if self.distance is not None:
            row["distance"] = round(self.distance, 2)
        if self.box is not None:
            row["box"] = [round(v, 1) for v in self.box]
        return row


class Follower:
    """Follows one object. Call it with each frame's :class:`Results`.

    * ``target``: a class name, or several; ``None`` follows anything.
    * ``fov``: the camera's horizontal field of view in degrees (a webcam or a
      Pi camera is about 60). The angles and the distance rest on it.
    * ``height``: the object's real height in metres. Needed for ``distance``,
      and for ``stop`` in metres. Right only while all of it is in the picture.
    * ``stop``: where to stand: metres with ``height``, otherwise the share of
      the picture's height its box fills (0.6 by default, 1 m with ``height``).
    * ``center``: how far off the middle, in half-widths, is still straight
      ahead, so it does not twitch.
    * ``speed`` and ``steer``: the largest ``forward`` and ``turn``.

    It stays with the object it began with (by track id with ``Detector.track``,
    by overlap otherwise) until that one is gone for ``patience`` frames."""

    def __init__(self, target: str | list[str] | tuple[str, ...] | None = None,
                 fov: float = 60.0, height: float | None = None, stop: float | None = None,
                 center: float = 0.08, speed: float = 1.0, steer: float = 1.0,
                 patience: int = 15) -> None:
        if not 0 < fov < 180:
            raise ValueError(f"fov is in degrees, between 0 and 180, not {fov}")
        if height is not None and height <= 0:
            raise ValueError(f"height is in metres, above 0, not {height}")
        self.target = None if target is None else (
            {target} if isinstance(target, str) else set(target))
        self.fov, self.height = float(fov), height
        self.stop = float(stop) if stop is not None else (1.0 if height else 0.6)
        if self.stop <= 0 or (height is None and self.stop > 1):
            raise ValueError("stop is a share of the picture's height (0 to 1), or metres "
                             f"together with height=, not {self.stop}")
        self.center, self.speed, self.steer = float(center), float(speed), float(steer)
        self.patience = int(patience)
        self.reset()

    def reset(self) -> None:
        """Forget the object it follows."""
        self._id: int | None = None
        self._box = None
        self._gone = 0

    def _pick(self, result: Results) -> int | None:
        """The row of the object to follow, or ``None``."""
        boxes = result.boxes
        rows = [i for i in range(len(boxes))
                if self.target is None or result.name_of(boxes.cls[i]) in self.target]
        ids = boxes.id
        if self._box is not None:               # already following one
            if ids is not None and self._id is not None:
                # its id, or a newer one in the same place: a tracker may number it anew
                same = [i for i in rows if int(ids[i]) == self._id] or sorted(
                    (i for i in rows if int(ids[i]) > self._id
                     and _overlap(boxes.xyxy[i], self._box) > 0.5),
                    key=lambda i: -_overlap(boxes.xyxy[i], self._box))
            else:
                same = sorted((i for i in rows if _overlap(boxes.xyxy[i], self._box) > 0.2),
                              key=lambda i: -_overlap(boxes.xyxy[i], self._box))
            if same:
                return same[0]
            self._gone += 1
            if self._gone <= self.patience:
                return None                     # stand still, it may come back
            self.reset()
        if not rows:
            return None
        x = boxes.xyxy                          # the biggest one: usually the nearest
        return max(rows, key=lambda i: (x[i, 2] - x[i, 0]) * (x[i, 3] - x[i, 1]))

    def __call__(self, result: Results | None) -> Move:
        """The move for this frame; ``None`` (no picture) stands still."""
        if result is None:
            return Move()
        i = self._pick(result)
        if i is None:
            return Move()
        box = tuple(float(v) for v in result.boxes.xyxy[i])
        ids = result.boxes.id
        self._id, self._box, self._gone = (int(ids[i]) if ids is not None else None), box, 0
        h, w = result.orig_shape
        off = ((box[0] + box[2]) / 2 - w / 2) / (w / 2)         # -1 left edge … 1 right edge
        focal = (w / 2) / math.tan(math.radians(self.fov) / 2)  # in pixels
        pan = math.degrees(math.atan(off * (w / 2) / focal))
        tilt = math.degrees(math.atan((h / 2 - (box[1] + box[3]) / 2) / focal))
        tall = max(box[3] - box[1], 1.0)
        distance = self.height * focal / tall if self.height else None

        # how much of the way is left, 0 at the stop: slows down as it arrives
        left = 1 - self.stop / distance if distance else 1 - (tall / h) / self.stop
        near = left <= 0.02
        straight = abs(off) <= self.center
        turn = 0.0 if straight else math.copysign(
            min((abs(off) - self.center) / (1 - self.center), 1.0), off) * self.steer
        # an object at the edge is turned to first, then gone to
        forward = 0.0 if near else min(left * 2, 1.0) * max(1 - abs(off), 0.0) * self.speed
        return Move(turn=turn, forward=forward, found=True, near=near, pan=pan, tilt=tilt,
                    distance=distance, name=result.name_of(result.boxes.cls[i]), id=self._id,
                    box=box)


def _overlap(a, b) -> float:
    """Intersection over union of two boxes."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    both = w * h
    return float(both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both))


def draw_move(img, move: Move):
    """``img`` with the object, the way to it and the move written on it (a copy)."""
    import cv2

    from .plotting import draw_text

    out = img.copy()
    h, w = out.shape[:2]
    scale = max(max(h, w) / 960, 0.5)
    thick = max(2, round(3 * scale))
    if move.box is not None:
        x1, y1, x2, y2 = (round(v) for v in move.box)
        color = (80, 200, 80) if move.near else (0, 165, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        cv2.arrowedLine(out, (w // 2, h - 1), ((x1 + x2) // 2, (y1 + y2) // 2), color, thick,
                        cv2.LINE_AA, tipLength=0.08)
    if not move.found:
        words = "stop: not seen"
    else:
        words = f"forward {move.forward:.2f}  turn {move.turn:+.2f}"
        if move.distance is not None:
            words += f"  {move.distance:.1f} m"
        if move.near:
            words += "  near"
    draw_text(out, words, 0, 0, 0.8 * scale)
    return out
