# Apache-2.0
"""Classification data for easydetect hub: the objects of a detection dataset
cut out of their pictures, one folder a class, or a classification set (MNIST).

    python tools/hub_cls.py crops ~/datasets/hub/plantdoc/data.yaml ~/datasets/hub/plantdoc/cls
    python tools/hub_cls.py mnist ~/datasets/hub/mnist
    python tools/hub_cls.py native eurosat ~/datasets/hub/eurosat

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
#: the second round
SECOND = ["rf100-fish-market-ggjso", "fathomnet", "ena24", "caltech-camera-traps",
          "island-conservation", "rf100vl-pig-detection", "d-fire", "taco", "fashionpedia",
          "rf100-currency-v4f8j", "rf100vl-screwdetectclassification", "rf100vl-orionproducts",
          "rf100-vehicles-q0x2v", "rf100-poker-cards-cxcvz", "rf100vl-mahjong",
          "rf100-hand-gestures-jps7z"]
#: the third round
THIRD = ["rf100-aquarium-qlnqy", "rf100-underwater-objects-5v7p8", "channel-islands", "everwatch",
         "izembek", "rf100vl-roboflow-trained-dataset", "rf100vl-into-the-vale",
         "rf100-trail-camera", "rf100-insects-mytwu", "rf100-pests-2xlvx", "bccd",
         "rf100-parasites-1s07h", "rf100vl-urine-analysis1", "rf100-apples-fvpl5",
         "rf100vl-tomatoes-2", "rf100-peanuts-sd4kf", "rf100vl-weeds4", "rf100-cotton-20xz5",
         "rf100-coins-1apki", "rf100vl-floating-waste", "rf100-washroom-rf1fa",
         "rf100-furniture-ngpea", "artf-clothes", "rf100-pills-sxdht", "rf100vl-tube",
         "rf100vl-smd-components", "rf100-printed-circuit-board", "rf100vl-deeppcb",
         "rf100vl-new-defects-in-wood", "rf100vl-asphaltdistressdetection",
         "rf100vl-uavdet-small",
         "rf100vl-apoce-aerial-photographs-for-object-detection-of-construction-equipment",
         "rf100-excavators-czvg9", "pped", "loco", "rf100vl-buoy-onboarding", "rf100-number-ops",
         "rf100vl-water-meter", "rf100vl-ball"]
#: classification sets, downloaded as they are (see native())
NATIVE = ["fashion-mnist", "kmnist", "eurosat", "caltech-101", "rock-paper-scissors",
          "quickdraw", "quickdraw-100"]
#: Quick, Draw! for a classroom: 100 things children know, few that look alike
QUICKDRAW_100 = [
    "cat", "dog", "fish", "bird", "rabbit", "snake", "butterfly", "spider", "elephant", "giraffe",
    "octopus", "snail", "apple", "banana", "ice cream", "pizza", "carrot", "grapes", "donut",
    "sun", "moon", "star", "cloud", "tree", "flower", "rainbow", "lightning", "house", "car",
    "bicycle", "airplane", "umbrella", "clock", "key", "scissors", "eyeglasses", "t-shirt", "book",
    "light bulb", "guitar", "ladder", "cup", "crown", "sailboat", "smiley face", "eye", "hand",
    "snowman", "triangle", "square",
    "cow", "duck", "frog", "horse", "monkey", "owl", "penguin", "pig", "sheep", "shark", "whale",
    "bee", "crab", "strawberry", "watermelon", "pineapple", "hamburger", "hot dog",
    "birthday cake", "lollipop", "mushroom", "chair", "bed", "door", "hammer", "fork",
    "toothbrush", "backpack", "candle", "camera", "headphones", "pencil", "telephone",
    "television", "bus", "train", "helicopter", "mountain", "snowflake", "cactus", "leaf", "ear",
    "nose", "foot", "hat", "shoe", "drums", "piano", "castle", "The Eiffel Tower"]
ALL = FIRST + SECOND + THIRD + NATIVE
#: where a mirror image is another thing (a letter, a digit, an arrow, a label)
NO_FLIP = {"mnist", "rf100-sign-language-sokdr", "rf100-digits-t2eg6", "rf100-soda-bottles",
           "rf100-uno-deck", "rf100-road-signs-6ih4y", "rf100-currency-v4f8j",
           "rf100vl-orionproducts", "rf100-poker-cards-cxcvz", "rf100vl-mahjong",
           "rf100-pills-sxdht", "rf100-number-ops", "rf100vl-water-meter", "rf100vl-ball",
           "kmnist"}
#: boxes a class keeps (train, val)
PER_CLASS = (3000, 300)
MIN_SIDE = 0.04          # of the picture's shorter side
MIN_TRAIN, MIN_VAL = 15, 2
PAD = 0.1
LONGEST = 256

#: sets of 28 x 28 pictures in MNIST's files: (where, class names)
IDX_SETS = {
    "mnist": ("https://storage.googleapis.com/cvdf-datasets/mnist/", [str(d) for d in range(10)]),
    "fashion-mnist": ("http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
                      ["T-shirt_top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt",
                       "Sneaker", "Bag", "Ankle boot"]),
    "kmnist": ("http://codh.rois.ac.jp/kmnist/dataset/kmnist/",
               ["お", "き", "す", "つ", "な", "は", "ま", "や", "れ", "を"]),
}
IDX_FILES = {"train": ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz"),
             "val": ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")}
EUROSAT = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip"
CALTECH101 = "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1"
RPS = ("https://storage.googleapis.com/download.tensorflow.org/data/rps.zip",
       "https://storage.googleapis.com/download.tensorflow.org/data/rps-test-set.zip")
QUICKDRAW = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/"
QUICKDRAW_NAMES = ("https://raw.githubusercontent.com/googlecreativelab/quickdraw-dataset/"
                   "master/categories.txt")
#: drawings a Quick, Draw! class keeps (train, val): the first ones in its file,
#: the val ones right after the first 2,000 (the same val as the first round,
#: which trained on 2,000), the train ones around them
QUICKDRAW_PER_CLASS = (30000, 200)
QUICKDRAW_VAL_AT = 2000
#: of a set with no split of its own, the share held out to score (by file name)
VAL_SHARE = 0.2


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


def _whole(path: Path, name: str | None = None) -> bool:
    """An archive that opens (a cut-off download does not); ``name`` decides
    the kind when ``path`` is a partial file."""
    import tarfile
    import zipfile

    name = name or path.name
    if name.endswith(".zip"):
        return zipfile.is_zipfile(path)
    if name.endswith((".tar.gz", ".tgz")):
        try:
            with tarfile.open(path) as tar:
                for _ in tar:
                    pass
            return True
        except (tarfile.TarError, OSError, EOFError):
            return False
    return True


def _get(url: str, dest: Path, tries: int = 5) -> Path:
    """``url`` saved as ``dest`` (kept if already there and whole). A transfer
    shorter than the server said, or an archive that does not open, is fetched
    again."""
    import time
    import urllib.request

    if dest.exists() and _whole(dest):
        return dest
    dest.unlink(missing_ok=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "easydetect-hub"})
            with urllib.request.urlopen(req, timeout=300) as r, open(part, "wb") as f:
                size = int(r.headers.get("Content-Length") or 0)
                shutil.copyfileobj(r, f, 1 << 20)
            got = part.stat().st_size
            if size and got != size:
                raise OSError(f"got {got:,} of {size:,} bytes")
            if not _whole(part, dest.name):
                raise OSError("the archive does not open")
            part.rename(dest)
            return dest
        except OSError as e:
            part.unlink(missing_ok=True)
            if attempt == tries - 1:
                raise
            print(f"{url}: {e}; again", flush=True)
            time.sleep(10 * (attempt + 1))
    return dest


def _unzip(archive: Path, into: Path) -> None:
    """``archive`` (a .zip or .tar.gz) unpacked into ``into``, nothing outside it."""
    import tarfile
    import zipfile

    into.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            root = into.resolve()
            for m in z.infolist():
                if not (into / m.filename).resolve().is_relative_to(root):
                    raise SystemExit(f"{archive}: {m.filename} leaves the folder")
            z.extractall(into)
    else:
        with tarfile.open(archive) as tar:
            tar.extractall(into, filter="data")


def _split_folders(classes: Path, out: Path, skip: tuple[str, ...] = ()) -> dict[str, int]:
    """``classes/<class>/*`` copied to ``out/{train,val}/<class>/``, VAL_SHARE of
    each class held out by a hash of its class and file name; pictures per split."""
    import zlib

    from easydetect.classify import IMG_EXT

    count = {"train": 0, "val": 0}
    for folder in sorted(p for p in classes.iterdir() if p.is_dir() and p.name not in skip):
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() not in IMG_EXT:
                continue
            key = f"{folder.name}/{f.name}".encode()      # names repeat across classes
            split = "val" if zlib.crc32(key) % 1000 < VAL_SHARE * 1000 else "train"
            dest = out / split / folder_name(folder.name) / f.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)
            count[split] += 1
    return count


def _copy_split(classes: Path, out: Path) -> int:
    n = 0
    for folder in sorted(p for p in classes.iterdir() if p.is_dir()):
        for f in sorted(folder.iterdir()):
            if f.is_file():
                dest = out / folder_name(folder.name) / f.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, dest)
                n += 1
    return n


def idx_set(key: str, folder: str | Path) -> Path:
    """MNIST, Fashion-MNIST or Kuzushiji-MNIST as ``folder/cls/{train,val}/<class>/*.png``:
    their 60,000 training and 10,000 test pictures."""
    import cv2
    import numpy as np

    url, names = IDX_SETS[key]
    folder = Path(folder).expanduser()
    out = folder / "cls"
    if (out / ".ready").exists():
        return out
    shutil.rmtree(out, ignore_errors=True)
    for split, (images_gz, labels_gz) in IDX_FILES.items():
        images = gzip.decompress(_get(url + images_gz, folder / images_gz).read_bytes())
        labels = gzip.decompress(_get(url + labels_gz, folder / labels_gz).read_bytes())
        _, n, rows, cols = struct.unpack(">IIII", images[:16])
        pictures = np.frombuffer(images, np.uint8, offset=16).reshape(n, rows, cols)
        classes = np.frombuffer(labels, np.uint8, offset=8)
        for name in names:
            (out / split / folder_name(name)).mkdir(parents=True, exist_ok=True)
        for i, (pic, c) in enumerate(zip(pictures, classes, strict=True)):
            ok, buf = cv2.imencode(".png", pic)
            (out / split / folder_name(names[int(c)]) / f"{i:05d}.png").write_bytes(buf.tobytes())
    (out / ".ready").touch()
    print(f"{out}: {key}, 60000 train / 10000 val", flush=True)
    return out


def mnist(folder: str | Path) -> Path:
    """MNIST's handwritten digits (Y. LeCun, C. Cortes, C. J. C. Burges; CC BY-SA 3.0)."""
    return idx_set("mnist", folder)


def eurosat(folder: str | Path) -> Path:
    """EuroSAT's RGB Sentinel-2 tiles (P. Helber et al.; MIT), ten kinds of land,
    with VAL_SHARE of each held out."""
    folder = Path(folder).expanduser()
    out = folder / "cls"
    if (out / ".ready").exists():
        return out
    shutil.rmtree(out, ignore_errors=True)
    raw = folder / "raw"
    if not raw.exists():
        _unzip(_get(EUROSAT, folder / "EuroSAT_RGB.zip"), raw)
    top = next(p for p in raw.rglob("*") if p.is_dir() and (p / "Forest").is_dir())
    n = _split_folders(top, out)
    (out / ".ready").touch()
    print(f"{out}: EuroSAT, {n['train']} train / {n['val']} val", flush=True)
    return out


def caltech101(folder: str | Path) -> Path:
    """Caltech 101 (F.-F. Li, M. Andreeto, M. Ranzato, P. Perona; CC BY 4.0), its
    background class and Faces_easy (the Faces pictures cut closer) left out,
    with VAL_SHARE of each class held out."""
    folder = Path(folder).expanduser()
    out = folder / "cls"
    if (out / ".ready").exists():
        return out
    shutil.rmtree(out, ignore_errors=True)
    raw = folder / "raw"
    if not raw.exists():
        _unzip(_get(CALTECH101, folder / "caltech-101.zip"), folder / "zip")
        inner = next((folder / "zip").rglob("101_ObjectCategories.tar.gz"))
        _unzip(inner, raw)
    top = next(p for p in raw.rglob("101_ObjectCategories") if p.is_dir())
    n = _split_folders(top, out, skip=("BACKGROUND_Google", "Faces_easy"))
    (out / ".ready").touch()
    print(f"{out}: Caltech 101, {n['train']} train / {n['val']} val", flush=True)
    return out


def rock_paper_scissors(folder: str | Path) -> Path:
    """Rock Paper Scissors (L. Moroney; CC BY 2.0): computer-drawn hands, its own
    training and test sets."""
    folder = Path(folder).expanduser()
    out = folder / "cls"
    if (out / ".ready").exists():
        return out
    shutil.rmtree(out, ignore_errors=True)
    counts = {}
    for split, url in zip(("train", "val"), RPS, strict=True):
        raw = folder / f"raw-{split}"
        if not raw.exists():
            _unzip(_get(url, folder / url.rsplit("/", 1)[1]), raw)
        top = next(p for p in raw.rglob("*") if p.is_dir() and (p / "rock").is_dir())
        counts[split] = _copy_split(top, out / split)
    (out / ".ready").touch()
    print(f"{out}: Rock Paper Scissors, {counts['train']} train / {counts['val']} val", flush=True)
    return out


def _quickdraw_class(job: tuple[str, Path]) -> int:
    """One Quick, Draw! class: its first drawings, read with a range request."""
    import ast
    import time
    import urllib.parse
    import urllib.request

    import cv2
    import numpy as np

    name, out = job
    train, val = QUICKDRAW_PER_CLASS
    url = QUICKDRAW + urllib.parse.quote(name) + ".npy"

    def fetch(start: int, end: int) -> bytes:
        for attempt in range(5):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}",
                                                           "User-Agent": "easydetect-hub"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    return r.read()
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        return b""

    head = fetch(0, 255)
    assert head[:6] == b"\x93NUMPY", f"{name}: not a .npy"
    hlen = struct.unpack("<H", head[8:10])[0]
    shape = ast.literal_eval(head[10:10 + hlen].decode("latin1"))["shape"]
    rows = min(shape[0], train + val)
    lo, hi = QUICKDRAW_VAL_AT, QUICKDRAW_VAL_AT + val
    data = fetch(10 + hlen, 10 + hlen + rows * 784 - 1)
    pics = 255 - np.frombuffer(data, np.uint8)[: rows * 784].reshape(rows, 28, 28)
    for i, pic in enumerate(pics):            # black lines on white, as drawn on paper
        split = "val" if lo <= i < hi else "train"
        dest = out / split / folder_name(name) / f"{i:05d}.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(cv2.imencode(".png", pic)[1].tobytes())
    return rows


def quickdraw(folder: str | Path, workers: int = 16) -> Path:
    """Quick, Draw! (Google; CC BY 4.0): 345 things drawn in 20 seconds, the first
    QUICKDRAW_PER_CLASS drawings of each as 28 x 28 pictures."""
    from concurrent.futures import ThreadPoolExecutor

    folder = Path(folder).expanduser()
    out = folder / "cls"
    if (out / ".ready").exists():
        return out
    shutil.rmtree(out, ignore_errors=True)
    names = [n.strip() for n in _get(QUICKDRAW_NAMES, folder / "categories.txt")
             .read_text().splitlines() if n.strip()]
    with ThreadPoolExecutor(workers) as pool:
        total = sum(pool.map(_quickdraw_class, [(n, out) for n in names]))
    (out / ".ready").touch()
    print(f"{out}: Quick, Draw!, {len(names)} classes, {total} drawings", flush=True)
    return out


def quickdraw_subset(folder: str | Path, classes: list[str] = QUICKDRAW_100) -> Path:
    """``classes`` of Quick, Draw! as their own set: ``folder/cls`` linking to the
    full set's folders (``quickdraw`` beside ``folder``, laid out first if needed)."""
    folder = Path(folder).expanduser()
    out = folder / "cls"
    if (out / ".ready").exists():
        return out
    full = native("quickdraw", folder.parent / "quickdraw")
    shutil.rmtree(out, ignore_errors=True)
    for split in ("train", "val"):
        (out / split).mkdir(parents=True, exist_ok=True)
        for name in classes:
            src = full / split / folder_name(name)
            if not src.is_dir():
                raise SystemExit(f"{src}: not in Quick, Draw!")
            (out / split / folder_name(name)).symlink_to(src.resolve(), target_is_directory=True)
    (out / ".ready").touch()
    print(f"{out}: Quick, Draw! {len(classes)} classes", flush=True)
    return out


def native(key: str, folder: str | Path) -> Path:
    """The classification set ``key`` (one of NATIVE, or mnist) under ``folder``;
    one process at a time lays it out (another waits, then finds it ready)."""
    import fcntl

    folder = Path(folder).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / ".lock", "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if key in IDX_SETS:
            return idx_set(key, folder)
        return {"eurosat": eurosat, "caltech-101": caltech101,
                "rock-paper-scissors": rock_paper_scissors, "quickdraw": quickdraw,
                "quickdraw-100": quickdraw_subset}[key](folder)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("crops")
    c.add_argument("data")
    c.add_argument("out")
    c.add_argument("--workers", type=int, default=8)
    m = sub.add_parser("mnist")
    m.add_argument("folder")
    n = sub.add_parser("native", help="download a classification set: " + ", ".join(NATIVE))
    n.add_argument("key", choices=["mnist", *NATIVE])
    n.add_argument("folder")
    args = parser.parse_args()
    if args.cmd == "crops":
        crops(args.data, args.out, workers=args.workers)
    elif args.cmd == "native":
        native(args.key, args.folder)
    else:
        mnist(args.folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
