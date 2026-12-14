#!/usr/bin/env python3
# Apache-2.0
"""Quick, Draw! drawings placed several to a canvas, with their boxes: a
detection set made from a classification one (easydetect-hub's quickdraw-det).

    python tools/quickdraw_det.py                    # all 345: ~/datasets/hub/quickdraw-det
    python tools/quickdraw_det.py --set quickdraw-det-100  # the classroom's 100
    python tools/quickdraw_det.py --preview 12       # and 12 pictures with their boxes
    python tools/quickdraw_det.py --out /tmp/qd --train 200 --val 40 --classes cat sun

The drawings are the simplified strokes of The Quick, Draw! Dataset (Google,
CC BY 4.0), drawn again at the size each needs, so a drawing a fifth of the
canvas wide has the same clean lines as one that fills it (the 28 x 28
bitmaps the classifier learnt from would only blur when made larger).

* classes: quickdraw-det, all 345 (as the hub's quickdraw classifier);
  quickdraw-det-100, the classroom's 100 (``QUICKDRAW_100`` in hub_cls.py, as
  quickdraw-100); sorted, the classifiers' order
* drawings: the first ``RAW_PER_CLASS`` of each class's file, those the game
  recognised; drawings 2,001 to 2,200 of each (the classifier's val split)
  only on val canvases, the rest only on train ones
* a canvas: 640 x 640, white with black lines (sometimes paper-grey with dark
  grey lines, sometimes a little soft), one line width for all its drawings
  (3 to 30 px, as one pen draws them: the try page's pad draws 27; at most a
  tenth of a drawing's longer side), 0 to 6 drawings that barely overlap, each
  turned a little and squashed or stretched a little; a few canvases are empty
* each canvas follows from its number alone (a seed), so a canvas made again
  is the same picture

Everything resumes: the strokes of each class are kept once fetched
(``strokes/<class>.npz``), canvases are made a thousand at a time and a chunk
made already is not made again; ``.ready`` marks a finished set.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

STROKES = "https://storage.googleapis.com/quickdraw_dataset/full/simplified/"
#: drawings read from the start of each class's file, and where its val ones are
RAW_PER_CLASS = 3400
VAL_AT, VAL_COUNT = 2000, 200
CANVAS = 640
#: the sets: (train canvases, val canvases), about 1,600 drawings a class to learn from
SETS = {"quickdraw-det": (170_000, 6_000), "quickdraw-det-100": (50_000, 2_000)}
CHUNK = 1000
#: drawings a canvas, and how often: (count, weight)
COUNTS = [(0, 2), (1, 10), (2, 18), (3, 24), (4, 20), (5, 15), (6, 11)]
#: the longer side of a drawing, as a share of the canvas, by how many share it
SCALE = {1: (0.30, 0.85), 2: (0.25, 0.60), 3: (0.18, 0.48)}
LINE = (3, 30)
LINE_MAX = 0.10      # of a drawing's longer side: a small drawing is not drawn as a blot
ROTATE = 12          # degrees, either way
SQUASH = 0.15        # width / height changed up to this much
OVERLAP = 0.04       # of the smaller box, at most, covered by another drawing
SEED = 20261206


def class_names(name: str = "quickdraw-det", only: list[str] | None = None) -> list[str]:
    """The set's classes, sorted: all 345 (Quick, Draw!'s categories.txt) or the 100."""
    from hub_cls import QUICKDRAW_100, QUICKDRAW_NAMES

    if name == "quickdraw-det-100":
        names = sorted(QUICKDRAW_100)
    else:
        with urllib.request.urlopen(QUICKDRAW_NAMES, timeout=60) as r:
            names = sorted(n.strip() for n in r.read().decode().splitlines() if n.strip())
        assert len(names) == 345, len(names)
    if only:
        missing = [n for n in only if n not in names]
        if missing:
            raise SystemExit(f"not in {name}: {', '.join(missing)}")
        names = sorted(only)
    return names


# ---------------------------------------------------------------- strokes


def _fetch(url: str, start: int, end: int) -> bytes:
    """Bytes ``start`` to ``end`` of ``url`` (fewer at the end of the file)."""
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}",
                                                       "User-Agent": "easydetect-hub"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 416:                     # past the end of the file
                return b""
            if attempt == 4:
                raise
        except OSError:
            if attempt == 4:
                raise
        time.sleep(5 * (attempt + 1))
    return b""


def _pack(drawings: list[list], recognised: list[bool]) -> dict:
    """Drawings as flat arrays: points (uint8 x, y), where each stroke ends in
    the points, where each drawing ends in the strokes."""
    pts, stroke_ends, drawing_ends = [], [], []
    n = 0
    for strokes in drawings:
        for xs, ys in strokes:
            pts.extend(zip(xs, ys, strict=False))
            n += len(xs)
            stroke_ends.append(n)
        drawing_ends.append(len(stroke_ends))
    return {"pts": np.asarray(pts, np.uint8).reshape(-1, 2),
            "stroke_ends": np.asarray(stroke_ends, np.int32),
            "drawing_ends": np.asarray(drawing_ends, np.int32),
            "recognised": np.asarray(recognised, bool)}


def fetch_class(name: str, folder: Path) -> Path:
    """The first RAW_PER_CLASS drawings of ``name``, kept in
    ``folder/strokes/<name>.npz`` (read once, with range requests)."""
    from hub_cls import folder_name

    out = folder / "strokes" / f"{folder_name(name)}.npz"
    if out.exists():
        return out
    url = STROKES + urllib.parse.quote(name) + ".ndjson"
    lines: list[bytes] = []
    rest, at, step = b"", 0, 4 << 20
    while len(lines) < RAW_PER_CLASS:
        part = _fetch(url, at, at + step - 1)
        if not part:
            break
        at += len(part)
        *whole, rest = (rest + part).split(b"\n")
        lines += [w for w in whole if w.strip()]
        if len(part) < step:                        # the end of the file
            if rest.strip():
                lines.append(rest)
            break
    drawings, recognised = [], []
    for line in lines[:RAW_PER_CLASS]:
        d = json.loads(line)
        drawings.append([s[:2] for s in d["drawing"] if len(s) >= 2 and len(s[0])])
        recognised.append(bool(d.get("recognized", True)))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.npz")
    np.savez_compressed(tmp, **_pack(drawings, recognised))
    tmp.replace(out)
    print(f"{name}: {len(drawings)} drawings ({sum(recognised)} recognised)", flush=True)
    return out


class Drawings:
    """One class's drawings, by split: ``get(split, k)`` the k-th one's
    strokes, each an (n, 2) float array in 0..255."""

    def __init__(self, path: Path):
        z = np.load(path)
        self.pts, self.stroke_ends = z["pts"], z["stroke_ends"]
        self.drawing_ends = z["drawing_ends"]
        ok = z["recognised"]
        index = np.arange(len(ok))
        val = (index >= VAL_AT) & (index < VAL_AT + VAL_COUNT)
        self.split = {"train": index[ok & ~val], "val": index[ok & val]}

    def strokes(self, i: int) -> list[np.ndarray]:
        s0 = self.drawing_ends[i - 1] if i else 0
        out, p0 = [], (self.stroke_ends[s0 - 1] if s0 else 0)
        for s in range(s0, self.drawing_ends[i]):
            p1 = self.stroke_ends[s]
            out.append(self.pts[p0:p1].astype(np.float32))
            p0 = p1
        return out


# ---------------------------------------------------------------- canvases


def _placed(strokes: list[np.ndarray], longer: float, angle: float, squash: float):
    """The strokes turned by ``angle``, squashed, scaled so the longer side is
    ``longer`` px, with their top-left corner at 0, 0; and (width, height)."""
    pts = np.concatenate(strokes)
    centre = (pts.min(0) + pts.max(0)) / 2
    c, s = math.cos(angle), math.sin(angle)
    turn = np.array([[c, -s], [s, c]], np.float32) * np.array([squash, 1 / squash], np.float32)
    out = [(st - centre) @ turn.T for st in strokes]
    allp = np.concatenate(out)
    lo, hi = allp.min(0), allp.max(0)
    k = longer / max(float((hi - lo).max()), 1.0)
    out = [(st - lo) * k for st in out]
    return out, (float(hi[0] - lo[0]) * k, float(hi[1] - lo[1]) * k)


def _overlap(a, b) -> float:
    """How much of the smaller of boxes ``a`` and ``b`` (x0, y0, x1, y1) the other covers."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / max(small, 1.0)


def canvas(number: int, split: str, sets: list[Drawings]):
    """Canvas ``number`` of ``split``: (grey picture, [(class, x0, y0, x1, y1)])."""
    import cv2

    rng = random.Random(SEED * 7 + number * 2 + (split == "val"))
    W = H = CANVAS
    paper, ink = 255, 0
    if rng.random() < 0.15:
        paper, ink = rng.randint(228, 250), rng.randint(20, 80)
    img = np.full((H, W), paper, np.uint8)
    width = rng.randint(*LINE)
    count = rng.choices([c for c, _ in COUNTS], [w for _, w in COUNTS])[0]
    lo, hi = SCALE[min(max(count, 1), 3)]
    boxes: list[tuple] = []
    for _ in range(count):
        cls = rng.randrange(len(sets))
        pool = sets[cls].split[split]
        if not len(pool):
            continue
        strokes = sets[cls].strokes(int(pool[rng.randrange(len(pool))]))
        if not strokes:
            continue
        longer = rng.uniform(lo, hi) * min(W, H)
        lw = max(LINE[0], min(width, round(longer * LINE_MAX)))
        pts, (w, h) = _placed(strokes, longer, math.radians(rng.uniform(-ROTATE, ROTATE)),
                              1 + rng.uniform(-SQUASH, SQUASH))
        pad = lw / 2 + 1
        if w + 2 * pad >= W or h + 2 * pad >= H:
            continue
        for _try in range(40):
            x = rng.uniform(pad, W - w - pad)
            y = rng.uniform(pad, H - h - pad)
            b = (x - pad, y - pad, x + w + pad, y + h + pad)
            if all(_overlap(b, o[1:]) <= OVERLAP for o in boxes):
                break
        else:
            continue                                    # no room left for it
        lines = [np.round((st + (x, y)) * 16).astype(np.int32) for st in pts]
        for line in lines:
            if len(line) == 1:
                line = np.concatenate([line, line + 1])
            cv2.polylines(img, [line.reshape(-1, 1, 2)], False, ink, lw, cv2.LINE_AA, shift=4)
        boxes.append((cls, max(0.0, b[0]), max(0.0, b[1]), min(W, b[2]), min(H, b[3])))
    if boxes and rng.random() < 0.1:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 1.4))
    return img, boxes


def _chunk(job) -> int:
    """Canvases ``start`` to ``end`` of ``split`` written as PNG, their boxes
    in ``boxes-<split>-<start>.json`` (written last: it marks the chunk done)."""
    import cv2

    folder, split, start, end = job
    done = folder / "chunks" / f"boxes-{split}-{start:06d}.json"
    if done.exists():
        return 0
    pictures = folder / "pictures" / split
    pictures.mkdir(parents=True, exist_ok=True)
    rows = {}
    for i in range(start, end):
        img, boxes = canvas(i, split, _SETS)
        cv2.imwrite(str(pictures / f"{i:06d}.png"), img)
        rows[f"{i:06d}"] = [[c, round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]
                            for c, x0, y0, x1, y1 in boxes]
    tmp = done.with_suffix(".part")
    tmp.write_text(json.dumps(rows))
    tmp.replace(done)
    return end - start


_SETS: list[Drawings] = []


def make(folder: str | Path, name: str = "quickdraw-det", train: int | None = None,
         val: int | None = None, only: list[str] | None = None,
         workers: int | None = None) -> Path:
    """The set ``name`` under ``folder``: ``images``, ``labels``, ``data.yaml`` (as
    hub_data.py lays every dataset out), made only once; a finished set of other
    classes there (the 100, where the 345 go) is refused, not trained on."""
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

    from hub_data import Layout

    global _SETS
    import os

    workers = workers or min(16, os.cpu_count() or 4)
    folder = Path(folder).expanduser()
    names = class_names(name, only)
    train, val = train or SETS[name][0], val or SETS[name][1]
    if (folder / ".ready").exists():
        import yaml

        made = yaml.safe_load((folder / "data.yaml").read_text())["names"]
        made = list(made.values()) if isinstance(made, dict) else list(made)
        if made != names:
            raise SystemExit(f"{folder} holds {len(made)} other classes, not {name}'s "
                             f"{len(names)}: move it aside first")
        return folder / "data.yaml"
    (folder / "chunks").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(min(16, workers)) as pool:
        paths = list(pool.map(lambda n: fetch_class(n, folder), names))
    _SETS = [Drawings(p) for p in paths]           # shared with the workers (fork)
    jobs = [(folder, split, s, min(s + CHUNK, n))
            for split, n in (("val", val), ("train", train)) for s in range(0, n, CHUNK)]
    made, t0 = 0, time.time()
    with ProcessPoolExecutor(max(1, workers)) as pool:
        for k in pool.map(_chunk, jobs):
            made += k
            if k:
                print(f"{made} canvases ({time.time() - t0:.0f} s)", flush=True)
    lay = Layout(folder)
    for split in ("train", "val"):
        for chunk in sorted((folder / "chunks").glob(f"boxes-{split}-*.json")):
            for stem, boxes in json.loads(chunk.read_text()).items():
                rows = [(c, (x0 + x1) / 2 / CANVAS, (y0 + y1) / 2 / CANVAS,
                         (x1 - x0) / CANVAS, (y1 - y0) / CANVAS) for c, x0, y0, x1, y1 in boxes]
                lay.add(split, folder / "pictures" / split / f"{stem}.png", rows, stem=stem)
    return lay.finish(names)


def preview(folder: Path, count: int) -> Path:
    """``count`` val canvases with their boxes and names, in ``folder/preview``."""
    import cv2
    import yaml

    names = yaml.safe_load((folder / "data.yaml").read_text())["names"]
    out = folder / "preview"
    out.mkdir(exist_ok=True)
    for label in sorted((folder / "labels" / "val").glob("*.txt"))[:count]:
        img = cv2.imread(str(folder / "images" / "val" / f"{label.stem}.png"))   # grey as BGR
        H, W = img.shape[:2]
        for line in label.read_text().splitlines():
            c, cx, cy, w, h = line.split()
            c, cx, cy, w, h = int(c), float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
            p0, p1 = (int(cx - w / 2), int(cy - h / 2)), (int(cx + w / 2), int(cy + h / 2))
            cv2.rectangle(img, p0, p1, (40, 110, 230), 2)
            cv2.putText(img, names[c], (p0[0] + 3, max(16, p0[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (40, 110, 230), 2, cv2.LINE_AA)
        cv2.imwrite(str(out / f"{label.stem}.jpg"), img)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", default="quickdraw-det", choices=list(SETS),
                        help="quickdraw-det: all 345; quickdraw-det-100: the classroom's 100")
    parser.add_argument("--out", help="default: ~/datasets/hub/<set>")
    parser.add_argument("--train", type=int, help="train canvases (default: the set's)")
    parser.add_argument("--val", type=int, help="val canvases (default: the set's)")
    parser.add_argument("--classes", nargs="*", help="these of the set only (a quick try)")
    parser.add_argument("--workers", type=int, help="processes (default: the CPUs, at most 16)")
    parser.add_argument("--preview", type=int, default=0, help="val canvases drawn with boxes")
    args = parser.parse_args()
    data = make(args.out or f"~/datasets/hub/{args.set}", args.set, args.train, args.val,
                args.classes, args.workers)
    print(data)
    if args.preview:
        print(preview(data.parent, args.preview))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
