# Apache-2.0
"""Mask drawing: a uint8 blend inside each mask, as the float one was."""

from __future__ import annotations

import numpy as np
import pytest

from easydetect.plotting import color_for, draw_masks


def _float_blend(img, masks, classes, alpha=0.45):
    out = img.astype(np.float32)
    for mask, cls in zip(masks, classes, strict=True):
        out[mask] = out[mask] * (1 - alpha) + np.array(color_for(int(cls)), np.float32) * alpha
    return out


def test_masks_are_tinted_as_a_float_blend_would():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (120, 160, 3), np.uint8)
    masks = np.zeros((3, 120, 160), bool)
    yy, xx = np.mgrid[:120, :160]
    masks[0] = (yy - 50) ** 2 + (xx - 60) ** 2 < 30 ** 2
    masks[1, 40:100, 50:150] = True                          # overlaps the first
    masks[2, 0, 159] = True                                  # one pixel in a corner
    out = draw_masks(img, masks, [0, 3, 7])
    assert out.dtype == np.uint8 and out.shape == img.shape
    assert np.abs(out.astype(float) - _float_blend(img, masks, [0, 3, 7])).max() <= 1
    outside = ~masks.any(0)
    assert (out[outside] == img[outside]).all()


def test_empty_masks_and_the_original_are_left_alone():
    img = np.full((20, 30, 3), 77, np.uint8)
    out = draw_masks(img, np.zeros((2, 20, 30), bool), [0, 1])
    assert (out == img).all() and out is not img
    masks = np.zeros((1, 20, 30), bool)
    masks[5:10, 5:10] = True
    draw_masks(img, masks, [0])
    assert (img == 77).all()


def test_text_sits_on_its_plate():
    from easydetect.plotting import draw_text

    img = np.full((120, 400, 3), 200, np.uint8)
    bottom = draw_text(img, "gyp 0.98", 10, 5, 0.8)
    changed = np.argwhere((img != 200).any(axis=2))
    (y0, x0), (y1, x1) = changed.min(axis=0), changed.max(axis=0)
    assert (x0, y0) == (10, 5) and y1 == bottom
    white = np.argwhere((img > 230).all(axis=2))             # the letters, inside the plate
    assert len(white) and white[:, 0].min() > y0 and white[:, 0].max() < y1
    assert white[:, 1].min() > x0 and white[:, 1].max() < x1


@pytest.mark.parametrize("way", ["opencv", "pillow"])
def test_a_name_in_hangul_is_written_not_question_marks(way, monkeypatch):
    from easydetect import plotting

    if way == "pillow":                          # OpenCV 4 takes no font files
        pytest.importorskip("PIL")
        monkeypatch.setattr(plotting, "_face", lambda: None)
    elif plotting._face() is None:
        pytest.skip("OpenCV 4")

    def drawn(text):
        img = np.zeros((60, 200, 3), np.uint8)
        plotting.put_text(img, text, (5, 40), 1.0, (255, 255, 255), 2)
        return img

    a, b = drawn("컵"), drawn("곰")
    assert a.any() and b.any() and (a != b).any()       # two "?" would be the same picture
    w, above, below = plotting.text_size("컵", 1.0, 2)
    ys, xs = np.nonzero(a.max(axis=2) > 60)
    assert xs.min() >= 4 and xs.max() <= 5 + w + 1
    assert ys.min() >= 40 - above - 1 and ys.max() <= 40 + below + 1
    # half off the picture: cut, not an error
    plotting.put_text(np.zeros((20, 20, 3), np.uint8), "가나다", (-8, 8), 1.0, (9, 9, 9), 2)
