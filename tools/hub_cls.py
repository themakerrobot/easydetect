# Apache-2.0
"""Classification data for easydetect hub: the objects of a detection dataset
cut out of their pictures, one folder a class, or a classification set (MNIST).

    python tools/hub_cls.py crops ~/datasets/hub/plantdoc/data.yaml ~/datasets/hub/plantdoc/cls
    python tools/hub_cls.py mnist ~/datasets/hub/mnist

A crop is the box with a tenth of its size around it, its longer side at most
256 px. Boxes come from the detection set's own splits, so no object scores
that trained. Each class keeps at most ``per_class`` boxes (picked at random,
the same every time); a box under ``min_side`` of the picture's shorter side
is passed over, and a class with too few boxes left is dropped.
"""

from __future__ import annotations

import argparse
import gzip
import random
import re
import shutil
import struct
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

#: the classification models of the first round: datasets whose boxes, cut
#: out, still say what they are, with several classes and enough of each
FIRST = ["mnist", "coco", "oxford-pets", "ap10k", "rf100-animals-ij5d2", "caucafall",
         "rf100-mask-wearing-608pr", "rf100-sign-language-sokdr", "rf100-digits-t2eg6",
         "rf100-soda-bottles", "rf100vl-recode-waste", "plantdoc", "rf100-uno-deck",
         "rf100-chess-pieces-mjzgj", "rf100-road-signs-6ih4y"]
#: where a mirror image is another thing (a letter, a digit, an arrow, a label)
NO_FLIP = {"mnist", "rf100-sign-language-sokdr", "rf100-digits-t2eg6", "rf100-soda-bottles",
           "rf100-uno-deck", "rf100-road-signs-6ih4y"}
#: boxes a class keeps (train, val)
PER_CLASS = (3000, 300)
MIN_SIDE = 0.04          # of the picture's shorter side
MIN_TRAIN, MIN_VAL = 15, 2
PAD = 0.1
LONGEST = 256

MNIST = "https://storage.googleapis.com/cvdf-datasets/mnist/"
MNIST_FILES = {"train": ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
               "val": ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")}


def folder_name(name: str) -> str:
    """A class name as a folder name (no slashes or other separators)."""
    return re.sub(r'[\\/:*?"<>|]+', "_", str(name)).strip() or "_"


def _boxes(data_yaml: str, split: str) -> list[tuple[Path, list[tuple[int, float, float,
                                                                        float, float]]]]:
    from easydetect.data.dataset import list_images, load_data_yaml
    from easydetect.data.labels import label_path

    cfg = load_data_yaml(data_yaml)
    if not cfg.get(split):
        return []
    out = []
    for img in list_images(cfg["root"], cfg[split], cfg["yaml_dir"]):
        lab = Path(label_path(img))
        if not lab.exists():
            continue
        rows = []
        for line in lab.read_text(errors="ignore").splitlines():
            parts = line.split()
            if len(parts) == 5:              # boxes only (not polygons or keypoints)
                try:
                    c, *xywh = int(float(parts[0])), *map(float, parts[1:])
                except ValueError:
                    continue
                rows.append((c, *xywh))
        if rows:
            out.append((img, rows))
    return out


def _cut(job: tuple[str, list[tuple[int, float, float, float, float, str]]]) -> list[str]:
    """Cut one picture's chosen boxes; returns the files written."""
    import cv2

    from easydetect.utils.imageio import imread, imwrite

    path, boxes = job
    img = imread(path)
    if img is None:
        return []
    h, w = img.shape[:2]
    written = []
    for _c, cx, cy, bw, bh, out in boxes:
        if min(bw * w, bh * h) < MIN_SIDE * min(w, h):
            continue
        pw, ph = bw * w * (1 + 2 * PAD), bh * h * (1 + 2 * PAD)
        x0, y0 = int(max(cx * w - pw / 2, 0)), int(max(cy * h - ph / 2, 0))
        x1, y1 = int(min(cx * w + pw / 2, w)), int(min(cy * h + ph / 2, h))
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        crop = img[y0:y1, x0:x1]
        scale = LONGEST / max(crop.shape[:2])
        if scale < 1:
            crop = cv2.resize(crop, (max(1, round(crop.shape[1] * scale)),
                                     max(1, round(crop.shape[0] * scale))),
                              interpolation=cv2.INTER_AREA)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        if imwrite(out, crop, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            written.append(out)
    return written


def crops(data_yaml: str | Path, out: str | Path, per_class: tuple[int, int] = PER_CLASS,
          workers: int = 8) -> Path:
    """``out/train/<class>/`` and ``out/val/<class>/`` from ``data_yaml``'s
    boxes; returns ``out``. Done once: a finished ``out`` (``.ready``) is kept."""
    from easydetect.data.dataset import load_data_yaml

    out = Path(out).expanduser()
    if (out / ".ready").exists():
        return out
    shutil.rmtree(out, ignore_errors=True)
    names = load_data_yaml(data_yaml)["names"]
    kept: dict[str, dict[int, int]] = {}
    for split, cap in zip(("train", "val"), per_class, strict=True):
        items = _boxes(str(data_yaml), split)
        by_class = defaultdict(list)
        for img, rows in items:
            for k, (c, cx, cy, bw, bh) in enumerate(rows):
                if c in names and bw > 0 and bh > 0:
                    by_class[c].append((str(img), k, c, cx, cy, bw, bh))
        jobs = defaultdict(list)
        for c, boxes in by_class.items():
            random.Random(f"{split}{c}").shuffle(boxes)
            # a few more than the cap: some fall under the size floor
            for img, k, c_, cx, cy, bw, bh in boxes[: int(cap * 1.3) + 5]:
                stem = Path(img).stem
                target = out / split / folder_name(names[c]) / f"{stem}_{k}.jpg"
                jobs[img].append((c_, cx, cy, bw, bh, str(target)))
        with ProcessPoolExecutor(max(1, workers)) as pool:
            for _ in pool.map(_cut, jobs.items(), chunksize=32):
                pass
        counts = {}
        for c, name in names.items():
            folder = out / split / folder_name(name)
            files = sorted(folder.glob("*.jpg")) if folder.exists() else []
            for extra in files[cap:]:                    # back to the cap
                extra.unlink()
            counts[c] = min(len(files), cap)
        kept[split] = counts
    dropped = [names[c] for c in names
               if kept["train"].get(c, 0) < MIN_TRAIN or kept["val"].get(c, 0) < MIN_VAL]
    for name in dropped:
        for split in ("train", "val"):
            shutil.rmtree(out / split / folder_name(name), ignore_errors=True)
    left = [n for c, n in names.items() if n not in dropped]
    print(f"{out}: {len(left)} classes, {sum(kept['train'].values())} train / "
          f"{sum(kept['val'].values())} val crops"
          + (f"; dropped (too few boxes): {', '.join(dropped)}" if dropped else ""), flush=True)
    if len(left) < 2:
        raise SystemExit(f"{out}: fewer than two classes with enough boxes")
    (out / ".ready").touch()
    return out


def mnist(folder: str | Path) -> Path:
    """MNIST's handwritten digits (Y. LeCun, C. Cortes, C. J. C. Burges; CC
    BY-SA 3.0) as ``folder/cls/{train,val}/<digit>/*.png``: its 60,000
    training and 10,000 test pictures, from Google's mirror of the files."""
    import urllib.request

    import cv2
    import numpy as np

    folder = Path(folder).expanduser()
    out = folder / "cls"
    if (out / ".ready").exists():
        return out
    shutil.rmtree(out, ignore_errors=True)
    for split, (images_gz, labels_gz) in MNIST_FILES.items():
        raw = {}
        for name in (images_gz, labels_gz):
            local = folder / name
            if not local.exists():
                folder.mkdir(parents=True, exist_ok=True)
                with urllib.request.urlopen(MNIST + name, timeout=120) as r:
                    local.write_bytes(r.read())
            raw[name] = gzip.decompress(local.read_bytes())
        data, labels = raw[images_gz], raw[labels_gz]
        _, n, rows, cols = struct.unpack(">IIII", data[:16])
        pictures = np.frombuffer(data, np.uint8, offset=16).reshape(n, rows, cols)
        digits = np.frombuffer(labels, np.uint8, offset=8)
        for d in range(10):
            (out / split / str(d)).mkdir(parents=True, exist_ok=True)
        for i, (pic, d) in enumerate(zip(pictures, digits, strict=True)):
            cv2.imwrite(str(out / split / str(int(d)) / f"{i:05d}.png"), pic)
    (out / ".ready").touch()
    print(f"{out}: MNIST, 60000 train / 10000 val", flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crops")
    c.add_argument("data")
    c.add_argument("out")
    c.add_argument("--workers", type=int, default=8)
    m = sub.add_parser("mnist")
    m.add_argument("folder")
    args = parser.parse_args()
    if args.cmd == "crops":
        crops(args.data, args.out, workers=args.workers)
    else:
        mnist(args.folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
