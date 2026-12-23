# Apache-2.0
"""Box drawing. Deliberately small: OpenCV rectangles and labels, and one font
for the letters OpenCV's own does not have (Hangul: OpenCV 4 and 5.1 write "?")."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

#: Pretendard (SIL Open Font License, fonts/OFL.txt): every Hangul syllable, Latin, kana
FONT = Path(__file__).with_name("fonts") / "Pretendard-SemiBold.otf"
#: its size beside OpenCV's own font at scale 1
_FONT_SIZE = 30
_own = threading.local()                    # a FontFace keeps glyphs: one a thread

#: A 20-colour palette (BGR), cycled by class index.
PALETTE = [
    (56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207),
    (10, 249, 72), (23, 204, 146), (134, 219, 61), (52, 147, 26), (187, 212, 0),
    (168, 153, 44), (255, 194, 0), (147, 69, 52), (255, 115, 100), (236, 24, 0),
    (255, 56, 132), (133, 0, 82), (255, 56, 203), (200, 149, 255), (199, 55, 255),
]


def color_for(index: int) -> tuple[int, int, int]:
    return PALETTE[int(index) % len(PALETTE)]


def _face():
    """The package's font for OpenCV 5; None on OpenCV 4, which takes no font files."""
    import cv2

    from .utils.imageio import cv2_path

    if not hasattr(_own, "face"):
        try:
            _own.face = cv2.FontFace(cv2_path(FONT))
        except (AttributeError, cv2.error):
            _own.face = None
    return _own.face


def _pil_font(size: int):
    """The same font through Pillow, where it is installed (torchvision brings it)."""
    try:
        from PIL import ImageFont

        return ImageFont.truetype(str(FONT), size)
    except (ImportError, OSError):
        return None


def text_size(text: str, scale: float, thick: int) -> tuple[int, int, int]:
    """(width, height above the baseline, height below it) of ``text`` as put_text draws it."""
    import cv2

    size = max(8, round(_FONT_SIZE * scale))
    if not text.isascii():
        if (face := _face()) is not None:
            _, y, w, h = cv2.getTextSize((0, 0), text, (0, 0), face, size)
            return w, -y, y + h
        if (font := _pil_font(size)) is not None:
            x0, y0, x1, y1 = font.getbbox(text, anchor="ls")
            return x1, -y0, max(y1, 0)
    (w, above), below = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    return w, above, below


def put_text(img: np.ndarray, text: str, org: tuple[int, int], scale: float,
             color: tuple[int, int, int], thick: int) -> None:
    """``cv2.putText`` that writes Hangul too, whatever the OpenCV."""
    import cv2

    size = max(8, round(_FONT_SIZE * scale))
    if not text.isascii():
        if (face := _face()) is not None:
            cv2.putText(img, text, org, color, face, size)
            return
        if (font := _pil_font(size)) is not None:
            _pil_text(img, text, org, font, color)
            return
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _pil_text(img: np.ndarray, text: str, org: tuple[int, int], font, color) -> None:
    from PIL import Image, ImageDraw

    x0, y0, x1, y1 = font.getbbox(text, anchor="ls")
    ink = Image.new("L", (x1 - x0, y1 - y0))
    ImageDraw.Draw(ink).text((-x0, -y0), text, fill=255, font=font, anchor="ls")
    left, top = org[0] + x0, org[1] + y0
    cut = img[max(top, 0):max(top + ink.height, 0), max(left, 0):max(left + ink.width, 0)]
    alpha = np.asarray(ink, np.float32)[max(-top, 0):, max(-left, 0):]
    alpha = alpha[: cut.shape[0], : cut.shape[1], None] / 255
    cut[:] = (cut * (1 - alpha) + np.array(color, np.float32) * alpha).astype(img.dtype)


def draw_boxes(
    img: np.ndarray,
    boxes,
    names: dict[int, str] | None = None,
    conf: bool = True,
    labels: bool = True,
    line_width: int | None = None,
    color: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Draw ``boxes`` (a :class:`~easydetect.results.Boxes`) onto a copy of ``img``.

    ``color`` (BGR) overrides the per-class palette — what you want when two
    sets of boxes share a frame and the distinction is truth versus prediction
    rather than one class versus another.
    """
    import cv2

    out = np.ascontiguousarray(img.copy())
    names = names or {}
    h, w = out.shape[:2]
    lw = line_width or max(round((h + w) / 2 * 0.003), 2)
    font_scale = lw / 3.0

    ids = boxes.id if boxes.is_track else None
    placed: list[tuple[int, int, int, int]] = []
    for i in range(len(boxes)):
        x1, y1, x2, y2 = (int(round(v)) for v in boxes.xyxy[i])
        cls = int(boxes.cls[i])
        box_color = color or color_for(cls)
        cv2.rectangle(out, (x1, y1), (x2, y2), box_color, lw, cv2.LINE_AA)
        if not labels:
            continue
        text = names.get(cls, f"class_{cls}")
        if ids is not None:
            text = f"id:{int(ids[i])} {text}"
        if conf:
            text += f" {float(boxes.conf[i]):.2f}"
        tw, th, _ = text_size(text, font_scale, max(lw - 1, 1))
        left, top = _label_position(x1, y1, y2, tw, th + 3, (h, w), placed)
        placed.append((left, top, left + tw, top + th + 3))
        cv2.rectangle(out, (left, top), (left + tw, top + th + 3), box_color, -1, cv2.LINE_AA)
        put_text(out, text, (left, top + th), font_scale, (255, 255, 255), max(lw - 1, 1))
    return out


def draw_text(img: np.ndarray, text: str, left: int, top: int, scale: float = 0.8) -> int:
    """Write ``text`` in white on a dark plate, onto ``img`` itself; returns the
    plate's bottom edge. An outline drawn under the text would not do: glyph
    widths follow the thickness in OpenCV 5, and the two drift apart."""
    import cv2

    thick, pad = max(1, round(2 * scale)), max(3, round(8 * scale))
    tw, th, base = text_size(text, scale, thick)
    bottom = top + th + base + pad
    cv2.rectangle(img, (left, top), (left + tw + 2 * pad, bottom), (32, 32, 32), -1)
    put_text(img, text, (left + pad, top + th + (pad + 1) // 2 + base // 4), scale,
             (255, 255, 255), thick)
    return bottom


def draw_masks(img: np.ndarray, masks: np.ndarray, classes, alpha: float = 0.45) -> np.ndarray:
    """Tint each mask with its class colour (a copy of ``img``).

    Blends in uint8 and only inside each mask's bounding rectangle: a 4K frame
    with 30 masks is 30 small rectangles, not 30 passes over a float copy of
    the whole frame.
    """
    import cv2

    out = np.ascontiguousarray(img.copy())
    for mask, cls in zip(masks, classes, strict=True):
        rows = np.flatnonzero(mask.any(1))
        if not len(rows):
            continue
        y1, y2 = rows[0], rows[-1] + 1
        cols = np.flatnonzero(mask[y1:y2].any(0))
        x1, x2 = cols[0], cols[-1] + 1
        roi, inside = out[y1:y2, x1:x2], mask[y1:y2, x1:x2]
        tint = np.empty_like(roi)
        tint[:] = color_for(int(cls))
        blended = cv2.addWeighted(roi, 1 - alpha, tint, alpha, 0)
        np.copyto(roi, blended, where=inside[..., None])
    return out


#: limb colours (BGR): face, arms, body, legs
_LIMB_COLOURS = {"face": (255, 200, 80), "arm": (80, 220, 255), "body": (120, 255, 120),
                 "leg": (255, 120, 200)}


#: line colours (BGR) for a keypoint set of a model's own, in skeleton order
_EDGE_COLOURS = ((255, 200, 80), (80, 220, 255), (120, 255, 120), (255, 120, 200),
                 (80, 160, 255), (200, 120, 255), (255, 255, 120), (120, 200, 200))


def _limb_kind(a: int, b: int) -> str:
    pair = {a, b}
    if pair in ({5, 6}, {5, 11}, {6, 12}, {11, 12}):
        return "body"
    if pair <= set(range(5, 11)):
        return "arm"
    if pair <= set(range(11, 17)):
        return "leg"
    return "face"  # the face, and ears to shoulders


def draw_keypoints(img: np.ndarray, keypoints: np.ndarray, threshold: float = 0.3,
                   line_width: int | None = None, spec=None) -> np.ndarray:
    """Draw each box's keypoints (``(N, K, 3)`` x, y, conf) and the lines of
    ``spec``'s skeleton (COCO's body by default) onto a copy of ``img``,
    leaving out keypoints under ``threshold``."""
    import cv2

    from .pose import COCO

    spec = spec or COCO
    out = np.ascontiguousarray(img.copy())
    h, w = out.shape[:2]
    lw = line_width or max(round((h + w) / 2 * 0.003), 2)
    for person in keypoints:
        seen = person[:, 2] >= threshold
        for n, (a, b) in enumerate(spec.skeleton):
            if seen[a] and seen[b]:
                colour = (_LIMB_COLOURS[_limb_kind(a, b)] if spec.is_coco
                          else _EDGE_COLOURS[n % len(_EDGE_COLOURS)])
                cv2.line(out, (int(person[a, 0]), int(person[a, 1])),
                         (int(person[b, 0]), int(person[b, 1])), colour, lw, cv2.LINE_AA)
        for x, y, _ in person[seen]:
            cv2.circle(out, (int(x), int(y)), lw + 1, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, (int(x), int(y)), lw + 1, (40, 40, 40), 1, cv2.LINE_AA)
    return out


def _label_position(x1, y1, y2, tw, th, shape, placed):
    """Where to put one label: inside the frame, and clear of its neighbours.

    Crowded scenes are the normal case for a detector, and labels that land on
    top of each other are unreadable ("personperson 0.87n 0.87"). Try above the
    box, then below it, then just inside it, and take the first free slot.
    """
    h, w = shape
    left = max(0, min(int(x1), w - tw))
    for top in (y1 - th, y2, y1, y1 + th):
        top = max(0, min(int(top), h - th))
        box = (left, top, left + tw, top + th)
        if not any(_overlaps(box, other) for other in placed):
            return left, top
    return left, max(0, min(int(y1 - th), h - th))


def _overlaps(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]
