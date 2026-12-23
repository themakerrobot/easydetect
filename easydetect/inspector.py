# Apache-2.0
"""Defect inspection that learns from good products only.

    from easydetect import Inspector

    check = Inspector()
    check.train("good/")                    # pictures of good products, no labels
    result = check("new.jpg")[0]
    result.ok, result.score                 # False, 1.38   (over 1 is a defect)
    result.regions                          # where: boxes in pixels
    result.save()                           # the picture with the odd parts marked

``train`` takes no epochs: two networks that say what each small patch of a
picture looks like (DINOv2 what it is, a ResNet-18 its texture) read the good
pictures once and their answers are kept. A new picture's patches are then
compared with them, and a patch that looks like none of them is a defect. That is
PatchCore (Roth et al., CVPR 2022) on two kinds of features. The limit between
good and defect comes from the good pictures too: each is compared with the
others, and the limit is set above what they differ by. No PyTorch, no GPU.

It wants what a production line has: one product, a fixed camera, steady light.
Take the good pictures the way the new ones will be taken, 30 or more.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .errors import EasyDetectError, ModelNotFoundError
from .pictures import PictureModel, PictureResult, _images, _read_sources

IMGSZ = 448
#: a patch's side in pixels: DINOv2's own
PATCH = 14
#: patches of good products kept (of ~100,000 in 100 pictures at 448 px)
BANK = 15_000
#: the share of a picture's patches, the oddest ones, its score is the mean of
ODDEST = 0.003
#: the limit is what this share of good pictures stay under, each seen against the others
UNDER = 0.95
#: with few pictures (so with moved copies): the share of the pictures themselves, and
#: at least that share of all views, which keeps room for a product moved a little
UNDER_FEW, ROOM = 0.9, 0.85
#: good pictures are few or all alike (a webcam's): each is also seen moved a
#: little, until there are about this many to learn from
VIEWS = 48
#: how far a moved copy goes: a share of the side, degrees, a share of size and light
SHIFT, TURN, ZOOM, LIGHT = 0.08, 10.0, 0.05, 0.12
#: folder names that hold the good pictures, and those that hold defects
GOOD = ("good", "ok", "normal", "정상", "양품")
BAD = ("bad", "ng", "defect", "defects", "anomaly", "불량", "결함")
#: the parts the good pictures are cut in to set the limit
FOLDS = 5
#: live pictures: how many looks at one still scene are averaged, over how many
#: seconds, and how far two looks (24 x 24 pixels) are apart when it moved
LOOKS, WITHIN, STIR = 5, 1.0, 0.02
#: a single patch is boxed from here (beside a defect a few are just over 1)
ALONE = 1.5
#: seconds a scene may go on moving before it is judged all the same
PATIENCE = 1.5


def split_folder(root: str | Path) -> tuple[list[Path], list[Path]]:
    """``(good pictures, defect pictures)`` of a folder: its ``good/`` (or ok,
    normal, 정상, 양품) and ``bad/`` (or ng, defect, 불량) when it has a good one,
    otherwise all of it is good."""
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"{root}: no such folder (pictures of good products)")
    folders = {d.name.lower(): d for d in sorted(root.iterdir()) if d.is_dir()}
    good = [p for name in GOOD if name in folders for p in _images(folders[name])]
    bad = [p for name in BAD if name in folders for p in _images(folders[name])]
    if not good and not bad:
        return _images(root), []
    return good, bad


class InspectResult(PictureResult):
    """One picture's inspection."""

    def __init__(self, heat: np.ndarray, area: tuple[int, int, int, int],
                 path: str | None = None, orig_img: np.ndarray | None = None) -> None:
        self.heat = np.asarray(heat, np.float32)    #: one number a patch; over 1 is odd
        self.area = area                            #: the part looked at: x1 y1 x2 y2, pixels
        self.path = path
        self.orig_img = orig_img
        self.moving = False     #: live only: something is moving, so not to be judged yet

    @property
    def score(self) -> float:
        """How odd its oddest patches are: 1 is the limit."""
        return _score(self.heat)

    @property
    def ok(self) -> bool:
        return self.score <= 1.0

    @property
    def heatmap(self) -> np.ndarray:
        """:attr:`heat` over the part looked at, one number a pixel."""
        import cv2

        x1, y1, x2, y2 = self.area
        return cv2.resize(self.heat, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)

    @property
    def regions(self) -> list[dict]:
        """Where a defect is, the oddest part first: ``{"box": [x1, y1, x2, y2],
        "score"}``. Empty for a good one."""
        import cv2

        if self.ok:
            return []
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (self.heat > 1.0).astype(np.uint8), connectivity=8)
        x1, y1, x2, y2 = self.area
        rows, cols = self.heat.shape
        sx, sy = (x2 - x1) / cols, (y2 - y1) / rows
        out, sizes = [], []
        for i in range(1, count):
            x, y, w, h = stats[i, :4]
            box = [x1 + x * sx, y1 + y * sy, x1 + (x + w) * sx, y1 + (y + h) * sy]
            out.append({"box": [round(float(v), 1) for v in box],
                        "score": round(float(self.heat[labels == i].max()), 3)})
            sizes.append(int(stats[i, 4]))
        first = max((r["score"] for r in out), default=0)
        out = [r for r, n in zip(out, sizes, strict=True)
               if n > 1 or r["score"] >= min(ALONE, first)]
        return sorted(out, key=lambda r: -r["score"])

    def summary(self) -> dict:
        """The answer as plain values, for JSON."""
        return {"ok": self.ok, "score": round(self.score, 3), "regions": self.regions,
                "moving": self.moving}

    def plot(self, heat: bool = True, label: bool = True, **_) -> np.ndarray:
        """The picture with the odd parts tinted and boxed, and OK or NG on it (BGR)."""
        import cv2

        from .plotting import draw_text

        if self.orig_img is None:
            raise EasyDetectError("no picture kept with this result")
        img = self.orig_img.copy()
        x1, y1, x2, y2 = self.area
        scale = max(max(img.shape[:2]) / 960, 0.5)
        thick = max(2, round(3 * scale))
        if heat:
            # nothing up to 0.7 of the limit, full strength at 1.3
            strength = np.clip((self.heatmap - 0.7) / 0.6, 0, 1)[..., None] * 0.55
            part = img[y1:y2, x1:x2]
            part[:] = (part * (1 - strength) + np.array([40, 40, 235]) * strength).astype(np.uint8)
        if (x1, y1, x2, y2) != (0, 0, img.shape[1], img.shape[0]):
            cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), (160, 160, 160), max(1, thick // 2))
        for region in self.regions:
            a, b, c, d = (round(v) for v in region["box"])
            cv2.rectangle(img, (a, b), (c, d), (40, 40, 235), thick)
        if label:
            draw_text(img, self.verbose(), 0, 0, 1.0 * scale)
        return img

    def verbose(self) -> str:
        return "moving" if self.moving else f"{'OK' if self.ok else 'NG'} {self.score:.2f}"

    def __repr__(self) -> str:
        where = f" {Path(self.path).name}" if self.path else ""
        return f"InspectResult({self.verbose()}{where})"


class Steady:
    """Evens out the answers for a live picture::

        steady = Steady()
        result = steady(inspector(frame)[0])

    While the scene stays as it is, a result is the average of the last few looks
    (one second at most), so that a noisy frame does not turn a good product into
    a defect. When the scene changes the looks before it are dropped, and
    ``result.moving`` is true until it is still again (or it has moved for a
    second and a half: a camera held by hand). ``Inspector(0, stream=True)``
    does this by itself."""

    def __init__(self) -> None:
        self._last: np.ndarray | None = None
        self._since: float | None = None        # when it began to move
        self._looks: list[tuple[float, np.ndarray]] = []

    def __call__(self, result: InspectResult) -> InspectResult:
        now = time.monotonic()
        x1, y1, x2, y2 = result.area
        seen = _glimpse(result.orig_img[y1:y2, x1:x2])
        moved = self._last is not None and float(np.abs(seen - self._last).mean()) > STIR
        self._last = seen
        if moved:
            self._looks = []
            self._since = now if self._since is None else self._since
            result.moving = now - self._since < PATIENCE
        else:
            self._since = None
        fresh = [x for x in self._looks if now - x[0] < WITHIN]
        self._looks = [*fresh[1 - LOOKS:], (now, result.heat)]
        result.heat = np.mean([heat for _, heat in self._looks], 0)
        return result


def _glimpse(img: np.ndarray) -> np.ndarray:
    """24 x 24 pixels with the light evened out: enough to see that something moved."""
    import cv2

    small = cv2.resize(img, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32)
    return small / max(float(small.mean()), 1.0)


class Inspector(PictureModel):
    """Tells good products from defects, having seen good ones only.

    * ``model``: a file :meth:`train` wrote (``.npz``); nothing to train one.
    * ``device``, ``backend``: as in :class:`easydetect.Detector`."""

    kind = "inspect"

    def __init__(self, model: str | Path | None = None, device: str = "AUTO",
                 backend: str | None = None, verbose: bool = True) -> None:
        self.device = str(device) if device is not None else "AUTO"
        self.backend = backend
        self.verbose = verbose
        self.imgsz = IMGSZ
        self.area: tuple[float, float, float, float] | None = None
        self.shape: tuple[int, int] = (IMGSZ, IMGSZ)    #: height and width it is seen at
        self.limit = 0.0                    #: the oddness good products stay under
        self.info: dict = {}
        self.model_path: Path | None = None
        self._banks: list[np.ndarray] | None = None      # one a network
        self._norms: list[list[float]] = []             # mean and std of good distances
        self._net = None
        if model is not None:
            self._load(Path(model).expanduser())

    def _load(self, path: Path) -> None:
        if not path.is_file():
            raise ModelNotFoundError(f"{path}: no such file. An inspector is made with "
                                     "Inspector().train('good/')")
        try:
            with np.load(path, allow_pickle=False) as data:
                info = json.loads(str(data["info"]))
                banks = [data[k].astype(np.float32) for k in ("what", "texture")]
        except (ValueError, KeyError, OSError) as exc:
            raise ModelNotFoundError(f"{path} is not an inspector (a .npz written by "
                                     "Inspector.train)") from exc
        self._banks, self.info, self.model_path = banks, info, path
        self.imgsz, self.limit = int(info["imgsz"]), float(info["limit"])
        self.shape, self._norms = tuple(info["shape"]), info["norms"]
        self.area = tuple(info["area"]) if info.get("area") else None

    # ---- what a picture looks like

    def _network(self):
        """``f(1x3xHxW) -> [(rows, cols, 384), (rows, cols, 384)]``, for this ``shape``."""
        if self._net is not None and self._net[0] == self.shape:
            return self._net[1]
        from . import downloads
        from .predictor import installed, ort_providers, ov_core

        path = downloads.patch_network()
        cuda = self.device.upper().startswith("CUDA")
        backend = self.backend or ("openvino" if installed("openvino") and not cuda
                                   else "onnxruntime")
        if backend == "openvino":
            core = ov_core()
            model = core.read_model(str(path))
            model.reshape([1, 3, *self.shape])
            compiled = core.compile_model(model, self.device or "CPU")

            def run(x):
                out = compiled.create_infer_request().infer({0: x})
                return [np.array(out[i][0]) for i in range(2)]
        else:
            import onnxruntime as ort

            session = ort.InferenceSession(
                str(path), providers=ort_providers(self.device, ort.get_available_providers()))

            def run(x):
                return [v[0] for v in session.run(None, {session.get_inputs()[0].name: x})]
        self._net = (self.shape, run)
        return run

    def _pixels(self, img: np.ndarray) -> tuple[int, int, int, int]:
        """The part of ``img`` to look at, in pixels."""
        h, w = img.shape[:2]
        if self.area is None:
            return 0, 0, w, h
        x1, y1, x2, y2 = self.area
        return round(x1 * w), round(y1 * h), max(round(x2 * w), 1), max(round(y2 * h), 1)

    def _patches(self, img: np.ndarray) -> list[np.ndarray]:
        """What each patch looks like, ``(patches, 384)`` from each network."""
        import cv2

        x1, y1, x2, y2 = self._pixels(img)
        part = img[y1:y2, x1:x2]
        shrinks = part.shape[0] > self.shape[0]     # averaged, so a thin scratch stays
        part = cv2.resize(part, self.shape[::-1],
                          interpolation=cv2.INTER_AREA if shrinks else cv2.INTER_LINEAR)
        x = np.ascontiguousarray(part[None, :, :, ::-1].transpose(0, 3, 1, 2), np.float32) / 255
        return [v.reshape(-1, v.shape[-1]) for v in self._network()(x)]

    # ---- learning good products

    def train(self, data: str | Path | list, imgsz: int = IMGSZ, area=None, bank: int = BANK,
              vary: int | None = None,
              project: str | Path = "runs/inspect", name: str = "train", seed: int = 0,
              on_progress=None, **_) -> Path:
        """Learn what good looks like from ``data``: a folder of pictures (or one
        with ``good/`` in it, see :func:`split_folder`), a glob or a list.

        ``imgsz`` is a multiple of 14: larger finds smaller defects and takes
        longer (a picture keeps its shape, with as many pixels as that square).
        ``area=(x1, y1, x2, y2)``, each 0 to 1, looks at that part only.
        ``vary`` is how many slightly moved, turned and relit copies of each
        picture it also learns from, so that a product a little out of place is
        still good: by default as many as bring the pictures to about 48
        (``0`` for none). Writes ``<project>/<name>/best.npz`` and returns its path."""
        if isinstance(data, (str, Path)) and Path(data).expanduser().is_dir():
            pictures = _readable(split_folder(data)[0])
        else:
            pictures = [img for img, _ in _read_sources(data)]
        if len(pictures) < FOLDS:
            raise EasyDetectError(f"{len(pictures)} good pictures: at least {FOLDS} are needed, "
                                  "30 or more is better")
        if imgsz % PATCH or imgsz < 10 * PATCH:
            raise EasyDetectError(f"imgsz is a multiple of {PATCH}, from {10 * PATCH} up "
                                  f"(224, 336, 448, 672), not {imgsz}")
        if area is not None:
            area = tuple(float(v) for v in area)
            if len(area) != 4 or not (0 <= area[0] < area[2] <= 1 and 0 <= area[1] < area[3] <= 1):
                raise EasyDetectError("area is (x1, y1, x2, y2), each from 0 to 1, not "
                                      f"{area}")
        self.imgsz, self.area = int(imgsz), area
        first = self._read(pictures[0])
        x1, y1, x2, y2 = self._pixels(first)
        stretch = min(max((x2 - x1) / max(y2 - y1, 1), 1 / 3), 3) ** 0.5
        self.shape = tuple(max(round(imgsz * s / PATCH), 5) * PATCH for s in (1 / stretch, stretch))
        rng = np.random.default_rng(seed)
        given = len(pictures)
        copies = max(round(VIEWS / given) - 1, 0) if vary is None else max(int(vary), 0)
        views = [(item, moved) for moved in [False] + [True] * copies for item in pictures]
        keep = max(int(bank) // len(views), 1)          # as many patches from every picture
        kept, whole, total = [[], []], [], len(views)
        # the limit is set on up to 100 pictures: enough, and quick
        # (with copies the pictures themselves come first: the limit rests on them)
        judged = set(range(min(total, 100)) if copies else rng.permutation(total)[:100].tolist())
        for i, (item, moved) in enumerate(views):
            img = self._read(item)
            seen = self._patches(_moved(img, self._pixels(img), rng) if moved else img)
            pick = rng.permutation(len(seen[0]))[:keep]
            for part, patches in zip(kept, seen, strict=True):
                part.append(patches[pick])
            whole.append([v.astype(np.float16) for v in seen] if i in judged else None)
            if on_progress is not None:
                on_progress(i + 1, total)
        self._banks = [np.concatenate(part).astype(np.float32) for part in kept]
        # each good picture against the others: what good ones differ by
        apart = [_cross(part, [w and w[k] for w in whole], given, cosine=k == 0)
                 for k, part in enumerate(kept)]
        self._norms = [[float(d.mean()), float(max(d.std(), 1e-6))] for d in apart]
        scores = np.array([_score(h) for h in sum(
            (d - mean) / std for d, (mean, std) in zip(apart, self._norms, strict=True))])
        if copies:
            limit = max(np.quantile(scores[:given], UNDER_FEW), np.quantile(scores, ROOM))
        else:
            limit = np.quantile(scores, UNDER)
        self.limit = float(max(limit, 1e-6))
        self.info = {"kind": self.kind, "imgsz": self.imgsz, "shape": list(self.shape),
                     "limit": self.limit, "norms": self._norms,
                     "good": [round(float(s), 3) for s in sorted(scores)],
                     "area": list(area) if area else None, "pictures": given, "copies": copies,
                     "network": "inspector/patches"}
        path = self.save(Path(project).expanduser() / name / "best.npz")
        if self.verbose:
            print(f"learnt {given} good pictures at {self.imgsz} px: {path}")
        return path

    def save(self, path: str | Path) -> Path:
        """Write what it learnt, with the ``limit`` as it is now, to a ``.npz``."""
        if self._banks is None:
            raise EasyDetectError("nothing learnt yet to save: Inspector().train('good/') first")
        path = Path(path).expanduser().with_suffix(".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.info["limit"] = float(self.limit)
        np.savez(path, info=json.dumps(self.info),
                 **{k: v.astype(np.float16) for k, v in zip(("what", "texture"), self._banks,
                                                            strict=True)})
        self.model_path = path
        return path

    @staticmethod
    def _read(item) -> np.ndarray:
        from .utils.imageio import imread

        if isinstance(item, np.ndarray):
            return item
        img = imread(item)
        if img is None:
            raise EasyDetectError(f"{item}: not a picture that can be read")
        return img

    # ---- looking at new ones

    def _answers(self, pictures) -> list[InspectResult]:
        if self._banks is None:
            raise EasyDetectError("this inspector has seen no good products yet: "
                                  "Inspector().train('good/'), or Inspector('best.npz')")
        out = []
        for img, path in pictures:
            odd = sum((_distance(patches, bank, cosine=k == 0) - mean) / std for k, (
                patches, bank, (mean, std)) in enumerate(
                    zip(self._patches(img), self._banks, self._norms, strict=True)))
            heat = np.maximum(odd / self.limit, 0).reshape([s // PATCH for s in self.shape])
            out.append(InspectResult(heat, self._pixels(img), path, img))
        return out

    def _evener(self) -> Steady:
        return Steady()

    def val(self, data: str | Path, **_) -> dict:
        """Score on a folder with ``good/`` and ``bad/`` in it (pictures it has
        not learnt): ``auroc`` (how well the scores part the two, 0-1),
        ``caught`` (the share of defects called NG) and ``false_alarms`` (the
        share of good ones called NG)."""
        good, bad = (_readable(part) for part in split_folder(data))
        if not good or not bad:
            raise EasyDetectError(f"{data}: needs a good/ and a bad/ folder to score on")
        scores = [np.array([self._answers([(self._read(p), str(p))])[0].score for p in part])
                  for part in (good, bad)]
        out = {"auroc": auroc(*scores), "caught": float((scores[1] > 1).mean()),
               "false_alarms": float((scores[0] > 1).mean()), "good": len(good), "bad": len(bad)}
        if self.verbose:
            print(f"AUROC {out['auroc']:.3f}  caught {out['caught']:.0%} of {len(bad)} defects  "
                  f"false alarms {out['false_alarms']:.0%} of {len(good)} good")
        return out

    def __repr__(self) -> str:
        what = self.model_path or "nothing learnt yet"
        return f"Inspector({what}, {self.imgsz} px)"


def _readable(files: list[Path]) -> list[Path]:
    """``files`` without those that cannot be read: said now, not half-way."""
    import sys

    from .utils.imageio import imread

    out = []
    for path in files:
        if imread(path) is None:
            print(f"{path}: could not be read, left out", file=sys.stderr)
        else:
            out.append(path)
    return out


def _moved(img: np.ndarray, area: tuple[int, int, int, int],
           rng: np.random.Generator) -> np.ndarray:
    """``img`` as if the product in ``area`` lay a little elsewhere under slightly
    other light: moved by a share of the area, not of the whole picture."""
    import cv2

    h, w = img.shape[:2]
    x1, y1, x2, y2 = area
    turn, zoom, right, down, light = rng.uniform(-1, 1, 5)
    where = cv2.getRotationMatrix2D(((x1 + x2) / 2, (y1 + y2) / 2), turn * TURN, 1 + zoom * ZOOM)
    where[:, 2] += right * SHIFT * (x2 - x1), down * SHIFT * (y2 - y1)
    out = cv2.warpAffine(img, where, (w, h), borderMode=cv2.BORDER_REFLECT)
    return cv2.convertScaleAbs(out, alpha=1 + light * LIGHT)


def _distance(patches: np.ndarray, bank: np.ndarray, cosine: bool,
              chunk: int = 1024) -> np.ndarray:
    """How far each patch is from the closest one in ``bank``: 1 - cosine
    similarity (of unit vectors), or in a straight line."""
    turned, out = bank.T, []
    square = None if cosine else (bank ** 2).sum(1)
    for i in range(0, len(patches), chunk):
        part = patches[i:i + chunk]
        alike = part @ turned
        if cosine:
            out.append(1 - alike.max(1))
        else:
            apart = (square - 2 * alike).min(1) + (part ** 2).sum(1)
            out.append(np.sqrt(np.maximum(apart, 0)))
    return np.concatenate(out)


def _cross(kept: list[np.ndarray], whole: list, given: int, cosine: bool) -> np.ndarray:
    """``(views, patches)``: each good view's distances from those of *other*
    good pictures (the views of ``whole`` that are not None). View ``i`` is of
    picture ``i % given``: a picture is never measured against its own copies."""
    out, folds = {}, min(FOLDS, given)
    for fold in range(folds):
        others = np.concatenate([k for i, k in enumerate(kept) if i % given % folds != fold])
        for i in range(len(kept)):
            if i % given % folds == fold and whole[i] is not None:
                out[i] = _distance(whole[i].astype(np.float32), others.astype(np.float32), cosine)
    return np.stack([out[i] for i in sorted(out)])


def _score(heat: np.ndarray) -> float:
    """The mean of the oddest patches."""
    k = max(1, round(heat.size * ODDEST))
    return float(np.sort(heat, axis=None)[-k:].mean())


def auroc(good: np.ndarray, bad: np.ndarray) -> float:
    """The chance that a defect scores above a good product (a tie counts half)."""
    good, bad = np.asarray(good), np.asarray(bad)
    return float(((bad[:, None] > good).mean() + (bad[:, None] >= good).mean()) / 2)
