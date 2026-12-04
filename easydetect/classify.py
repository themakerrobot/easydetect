# Apache-2.0
"""Image classification: which of a few classes a picture shows.

    from easydetect import Classifier

    model = Classifier("ed-s")                  # starts from the detector's backbone
    model.train(data="photos/", epochs=30)      # photos/<class>/*.jpg (or train/ and val/)
    result = model("cat.jpg")[0]
    result.name, result.top1conf                # "cat", 0.97
    model.export(int8=True, data="photos/")     # one .onnx for a Pi or a robot

A classifier is the detector's HGNetv2 backbone with a small head
(easydetect/nn/clsnet.py), trained on folders of pictures, one folder a class.
Predicting with an ``.onnx`` or OpenVINO ``.xml`` needs only NumPy, OpenCV and
a runtime; training, validating with a ``.pt`` and exporting need PyTorch
(``pip install "easydetect[train]"``).
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np

from .errors import EasyDetectError, ModelNotFoundError, TorchRequiredError

#: the side a classifier reads pictures at, unless trained otherwise
IMGSZ = 224
#: classifier sizes, on the backbones of ed-s, ed-m and ed-l
SIZES = ("s", "m", "l")
#: the ONNX metadata a classifier carries besides its class names
ONNX_TASK_KEY, ONNX_IMGSZ_KEY = "easydetect.task", "easydetect.imgsz"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
#: the share of each class held out to score on when a folder has no val split
VAL_SHARE = 0.1


# ---------------------------------------------------------------- data


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT and p.is_file())


def _class_dirs(folder: Path) -> list[Path]:
    return sorted(d for d in folder.iterdir() if d.is_dir() and not d.name.startswith((".", "_")))


def scan_folder(root: str | Path) -> tuple[list[str], dict[str, list[tuple[Path, int]]]]:
    """``(class names, {"train": [(picture, class)], "val": [...]})`` of a
    folder of pictures, one subfolder a class. With ``train/`` and ``val/``
    (or ``valid/``, ``test/``) inside, those are the splits; without, a tenth
    of each class's pictures (the same ones every time) is held out to score."""
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f"{root}: no such folder (pictures in <folder>/<class>/)")
    held = next((root / n for n in ("val", "valid", "test") if (root / n).is_dir()), None)
    if (root / "train").is_dir():
        names = [d.name for d in _class_dirs(root / "train")]
        index = {n: i for i, n in enumerate(names)}
        splits = {"train": [], "val": []}
        for split, folder in (("train", root / "train"), ("val", held)):
            if folder is None:
                continue
            for d in _class_dirs(folder):
                if d.name in index:
                    splits[split] += [(p, index[d.name]) for p in _images(d)]
        if not splits["val"]:                       # no val folder: a tenth of train
            splits = _hold_out(splits["train"])
    else:
        names = [d.name for d in _class_dirs(root)]
        pictures = [(p, i) for i, d in enumerate(_class_dirs(root)) for p in _images(d)]
        splits = _hold_out(pictures)
    if len(names) < 2:
        raise EasyDetectError(f"{root}: a classifier needs at least two class folders, "
                              f"found {len(names)}")
    return names, splits


def _hold_out(pictures: list[tuple[Path, int]]) -> dict[str, list[tuple[Path, int]]]:
    """A tenth of each class to val, picked by a hash of the file name (the
    same split every run, and a picture added later does not move the others)."""
    out = {"train": [], "val": []}
    by_class: dict[int, list[tuple[Path, int]]] = {}
    for item in pictures:
        by_class.setdefault(item[1], []).append(item)
    for items in by_class.values():
        ranked = sorted(items, key=lambda t: zlib.crc32(t[0].name.encode()))
        k = round(len(ranked) * VAL_SHARE) if len(ranked) >= 5 else 0
        out["val"] += ranked[:k]
        out["train"] += ranked[k:]
    return out


def preprocess(img: np.ndarray, imgsz: int) -> np.ndarray:
    """A BGR picture → ``(3, imgsz, imgsz)`` RGB 0-1, plain-resized (no crop:
    an object near an edge stays in)."""
    from .predictor import preprocess_image

    return preprocess_image(img, imgsz)[0]


# ---------------------------------------------------------------- results


def urlparse_path(path: str) -> str:
    """A picture's file path, or the path part of its web address."""
    from urllib.parse import urlparse

    return urlparse(path).path if "://" in str(path) else str(path)


class ClsResult:
    """One picture's classification: ``probs`` over ``names``."""

    def __init__(self, probs: np.ndarray, names: dict[int, str], path: str | None = None,
                 orig_img: np.ndarray | None = None) -> None:
        self.probs = np.asarray(probs, np.float32)
        self.names = names
        self.path = path
        self.orig_img = orig_img

    @property
    def top1(self) -> int:
        return int(self.probs.argmax())

    @property
    def top1conf(self) -> float:
        return float(self.probs[self.top1])

    @property
    def top5(self) -> list[int]:
        return [int(i) for i in np.argsort(-self.probs)[:5]]

    @property
    def top5conf(self) -> list[float]:
        return [float(self.probs[i]) for i in self.top5]

    @property
    def name(self) -> str:
        return self.names.get(self.top1, str(self.top1))

    def summary(self, k: int = 5) -> list[dict]:
        """The ``k`` likeliest classes: ``[{"class", "name", "confidence"}]``."""
        return [{"class": i, "name": self.names.get(i, str(i)),
                 "confidence": round(float(self.probs[i]), 5)}
                for i in [int(j) for j in np.argsort(-self.probs)[:k]]]

    def plot(self, **_) -> np.ndarray:
        """The picture with its likeliest classes written on it (BGR)."""
        import cv2

        if self.orig_img is None:
            raise EasyDetectError("no picture kept with this result")
        img = self.orig_img.copy()
        scale = max(max(img.shape[:2]) / 640, 0.5)     # small pictures: still readable
        for row, item in enumerate(self.summary(3)):
            text = f"{item['name']} {item['confidence']:.2f}"
            y = int((28 + 30 * row) * scale)
            cv2.putText(img, text, (int(10 * scale), y), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale,
                        (0, 0, 0), max(1, int(4 * scale)), cv2.LINE_AA)
            cv2.putText(img, text, (int(10 * scale), y), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * scale,
                        (255, 255, 255), max(1, int(2 * scale)), cv2.LINE_AA)
        return img

    def save(self, filename: str | Path | None = None) -> Path:
        """Write the picture with its answer on it; returns the path written
        (``<picture's name>.jpg`` by default), as a detector's result does."""
        from .utils.imageio import imwrite

        if filename is None:
            stem = Path(urlparse_path(self.path)).stem if self.path else ""
            filename = Path(f"{stem or 'image'}.jpg")
        filename = Path(filename)
        filename.parent.mkdir(parents=True, exist_ok=True)
        imwrite(str(filename), self.plot())
        return filename

    def show(self, title: str | None = None) -> None:
        """Open a window with the picture and its answer (until a key press)."""
        import cv2

        cv2.imshow(title or (Path(urlparse_path(self.path)).name if self.path else "easydetect"),
                   self.plot())
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def __repr__(self) -> str:
        where = f" {Path(self.path).name}" if self.path else ""
        return f"ClsResult({self.name} {self.top1conf:.3f}{where})"


# ---------------------------------------------------------------- the model


def _read_sources(source) -> list[tuple[np.ndarray, str | None]]:
    """Pictures from a path, a folder, a glob, a picture's web address, an array
    (BGR) or a list of these."""
    from .sources import _read_url_image, is_url
    from .utils.imageio import imread

    items = source if isinstance(source, (list, tuple)) else [source]
    out = []
    for item in items:
        if isinstance(item, np.ndarray):
            out.append((item, None))
            continue
        text = str(item)
        if is_url(text):
            out.append((_read_url_image(text), text))
            continue
        path = Path(text).expanduser()
        if path.is_dir():
            paths = _images(path)
        elif any(c in text for c in "*?["):
            import glob

            paths = sorted(Path(p) for p in glob.glob(str(path), recursive=True)
                           if Path(p).suffix.lower() in IMG_EXT)
        else:
            paths = [path]
        for p in paths:
            img = imread(p)
            if img is None:
                raise FileNotFoundError(f"{p}: not a picture that can be read")
            out.append((img, str(p)))
    return out


class Classifier:
    """A picture classifier. ``model`` is one of:

    * ``"ed-s"`` / ``"ed-m"`` / ``"ed-l"``: a starting point for :meth:`train`
      (the detector's backbone, downloaded);
    * a trained ``.pt`` (PyTorch), ``.onnx`` or OpenVINO ``.xml``;
    * ``"hub:<dataset>/ed-s-224-cls"``: one from easydetect hub.
    """

    def __init__(self, model: str | Path = "ed-s", device: str = "AUTO",
                 backend: str | None = None, verbose: bool = True) -> None:
        from . import downloads

        self.device = str(device) if device is not None else "AUTO"
        self.backend = backend
        self.verbose = verbose
        self.names: dict[int, str] = {}
        self.imgsz = IMGSZ
        self.size = "s"
        self.base: str | None = None           # "ed-s": a starting point, not a classifier
        self.ckpt_path: Path | None = None
        self.model_path: Path | None = None
        self._session = None
        self._net = None
        name = str(model).strip()
        if downloads.is_hf_name(name):                 # hf:<owner>/<repo>
            name = downloads.resolve_hf(name)
        if downloads.is_hub_name(name):
            model = downloads.download_hub(name)
            name = str(model)
        elif downloads.is_model_url(name):
            name = str(downloads.model_url_to_path(name))
        low = name.lower()
        if low in {f"ed-{s}" for s in SIZES} or low in SIZES:
            self.base = f"ed-{low[-1]}"
            self.size = low[-1]
            return
        path = Path(name).expanduser()
        if not path.is_file():
            raise ModelNotFoundError(
                f"{name!r}: not a classifier file. Use ed-s / ed-m / ed-l to train one, "
                "a .pt / .onnx / .xml, or hub:<dataset>/ed-s-224-cls")
        if path.suffix.lower() == ".pt":
            self._load_checkpoint(path)
        elif path.suffix.lower() in (".onnx", ".xml"):
            self._load_runtime(path)
        else:
            raise ModelNotFoundError(f"{path}: a classifier is a .pt, .onnx or .xml file")

    # ---- loading

    def _load_checkpoint(self, path: Path) -> None:
        try:
            from .utils.checkpoint import load_checkpoint
        except ImportError as exc:  # pragma: no cover
            raise TorchRequiredError("a .pt needs PyTorch: pip install \"easydetect[train]\"") \
                from exc
        state = load_checkpoint(path)
        if state.get("kind") != "cls":
            raise EasyDetectError(f"{path} is not a classifier checkpoint (a detector? use "
                                  "Detector, or Classifier('ed-s').train(...) to make one)")
        self.ckpt_path, self.model_path = path, None
        self.names = {int(k): str(v) for k, v in state["names"].items()}
        self.imgsz = int(state.get("imgsz", IMGSZ))
        self.size = state.get("size", "s")
        self._state = state
        self._net = self._session = None

    def _load_runtime(self, path: Path) -> None:
        from .predictor import ONNX_NAMES_KEY, installed, onnx_metadata, read_names

        self.model_path, self.ckpt_path = path, None
        self.names = read_names(path)
        if path.suffix.lower() == ".onnx":
            meta = onnx_metadata(path)
            if meta.get(ONNX_TASK_KEY, "classify") != "classify":
                raise EasyDetectError(f"{path} is a {meta[ONNX_TASK_KEY]} model, not a classifier")
            self.imgsz = int(meta.get(ONNX_IMGSZ_KEY, IMGSZ))
            if not self.names and meta.get(ONNX_NAMES_KEY):
                self.names = {int(k): v for k, v in json.loads(meta[ONNX_NAMES_KEY]).items()}
        else:
            side = path.with_suffix(".imgsz")
            self.imgsz = int(side.read_text()) if side.exists() else IMGSZ
        cuda = self.device.upper().startswith("CUDA")
        backend = self.backend or ("openvino" if installed("openvino") and not cuda
                                   else "onnxruntime")
        if path.suffix.lower() == ".xml":
            backend = "openvino"
        self.backend = backend
        if backend == "openvino":
            from .predictor import ov_core

            core = ov_core()
            device = "CPU" if self.device.upper() in ("CPU", "") else self.device
            self._session = core.compile_model(str(path), device)
        else:
            import onnxruntime as ort

            from .predictor import ort_providers

            self._session = ort.InferenceSession(
                str(path), providers=ort_providers(self.device, ort.get_available_providers()))
        self._net = None

    def _torch_net(self):
        if self._net is None:
            import torch

            from .devices import default_device
            from .nn.clsnet import ClsNet

            state = self._state
            net = ClsNet(state.get("size", "s"), num_classes=len(self.names))
            net.load_state_dict(state["model"])
            want = self.device.lower()
            dev = default_device() if want in ("auto", "") else ("cuda" if want == "cuda"
                                                                 or want.isdigit() else want)
            self._torch_device = torch.device(dev)
            self._net = net.to(self._torch_device).eval()
        return self._net

    # ---- predicting

    def _probs(self, batch: np.ndarray) -> np.ndarray:
        """``(B, 3, S, S)`` RGB 0-1 → ``(B, classes)`` probabilities."""
        if self.base is not None:
            raise EasyDetectError(f"{self.base} is a starting point, not a classifier: train it "
                                  f"first (Classifier('{self.base}').train(data='photos/')) "
                                  "or load a trained .pt / .onnx / hub:<dataset>/ed-s-224-cls")
        if self.ckpt_path is not None:
            import torch

            net = self._torch_net()
            with torch.no_grad():
                logits = net(torch.from_numpy(batch).to(self._torch_device))
            return logits.float().softmax(-1).cpu().numpy()
        batch = np.ascontiguousarray(batch, np.float32)
        if self.backend == "onnxruntime":
            return self._session.run(None, {self._session.get_inputs()[0].name: batch})[0]
        out = self._session.create_infer_request().infer({0: batch})
        return np.asarray(out[self._session.outputs[0]])

    def predict(self, source, batch: int = 16, stream: bool = False, show: bool = False,
                save: bool = False, project: str = "runs", name: str = "classify",
                vid_stride: int = 1, verbose: bool | None = None, **_):
        """Classify a picture, a folder, a glob, a picture's address, a BGR array
        or a list of these; or a video, a webcam (``0``) or a stream frame by
        frame. A list of ClsResult, or a generator with ``stream=True`` (for a
        long video or a live camera). ``show=True`` opens a window (q or Esc
        stops); ``save=True`` writes the pictures and videos with their
        answers under ``runs/classify/<name>``, as Detector.predict does."""
        from .sources import _expand

        moving = not isinstance(source, np.ndarray) and any(
            kind == "stream" or kind == "video" for kind, _ in _expand(source))
        if moving or show or save:
            frames = self._frames(source, show, save, project, name, vid_stride,
                                  self.verbose if verbose is None else verbose)
            return frames if stream else list(frames)
        results = self._pictures(source, batch)
        return iter(results) if stream else results

    def _pictures(self, source, batch: int) -> list[ClsResult]:
        pictures = _read_sources(source)
        results: list[ClsResult] = []
        for i in range(0, len(pictures), batch):
            part = pictures[i:i + batch]
            x = np.stack([preprocess(img, self.imgsz) for img, _ in part])
            for (img, path), p in zip(part, self._probs(x), strict=True):
                results.append(ClsResult(p, self.names, path, img))
        return results

    def _frames(self, source, show: bool, save: bool, project: str, name: str,
                vid_stride: int, verbose: bool):
        """One result a frame, as it comes (the webcam's newest frame first)."""
        import time

        from .model import _close_windows, _display, _OutputWriter, increment_path
        from .sources import SourceLoader

        loader = SourceLoader(source, vid_stride=vid_stride)
        save_dir = increment_path(Path(project) / "classify" / name) if save else None
        writer = _OutputWriter(save_dir) if save_dir else None
        if save_dir and verbose:
            print(f"results will be saved to {save_dir}")
        try:
            for frame in loader:
                started = time.perf_counter()
                probs = self._probs(preprocess(frame.img, self.imgsz)[None])[0]
                result = ClsResult(probs, self.names, str(frame.path), frame.img)
                if verbose:
                    print(f"{frame.prefix()}{self.imgsz}x{self.imgsz} {result.name} "
                          f"{result.top1conf:.2f}, {(time.perf_counter() - started) * 1e3:.1f}ms")
                if writer is not None:
                    writer.write(result, frame)
                if show and not _display(result, frame):
                    break                        # the viewer asked to stop
                yield result
        finally:
            if writer is not None:
                writer.close()
            if show:
                _close_windows()

    __call__ = predict

    # ---- training, scoring, exporting (PyTorch)

    def train(self, data: str | Path, epochs: int = 30, imgsz: int = IMGSZ, batch: int = 64,
              lr: float = 1e-3, device: str | None = None, project: str | Path = "runs/classify",
              name: str = "train", workers: int = 4, freeze: int = 0, patience: int = 10,
              fliplr: float = 0.5, resume: bool = False, seed: int = 0, on_progress=None,
              on_epoch_end=None, **_) -> Path:
        """Train on ``data`` (a folder of class folders, see :func:`scan_folder`)
        from this model's weights: the detector's backbone for ed-s/m/l, or a
        classifier ``.pt`` to fine-tune (its head is kept when the classes are
        the same). ``fliplr=0`` for pictures a mirror changes the meaning of
        (letters, digits, arrows). Writes ``<project>/<name>/`` with ``best.pt`` and
        ``best.onnx``, then loads ``best.pt``; returns its path."""
        try:
            from .cls_trainer import train_classifier
        except ImportError as exc:
            raise TorchRequiredError("training needs PyTorch: pip install \"easydetect[train]\"") \
                from exc
        init = self.base or str(self.ckpt_path or "")
        if not init:
            raise EasyDetectError("train from ed-s / ed-m / ed-l or a classifier .pt, "
                                  "not from an .onnx")
        out = Path(project) / name
        best = train_classifier(data, out, size=self.size, init=init, epochs=epochs,
                                imgsz=imgsz, batch=batch, lr=lr, device=device,
                                workers=workers, freeze=freeze, patience=patience,
                                fliplr=fliplr, resume=resume, seed=seed,
                                on_epoch_end=on_epoch_end,
                                log=print if self.verbose else (lambda *a, **k: None),
                                on_progress=on_progress)
        self.base = None
        self._load_checkpoint(best)
        return best

    def val(self, data: str | Path, split: str = "val", batch: int = 32, **_) -> dict:
        """Top-1 and top-5 accuracy (0-1) on ``data``'s ``split``:
        ``{"top1", "top5", "pictures"}``."""
        from .utils.imageio import imread

        names, splits = scan_folder(data)
        mine = {v: k for k, v in self.names.items()}
        items = [(p, mine.get(names[c])) for p, c in splits[split]]
        items = [(p, c) for p, c in items if c is not None]
        if not items:
            raise EasyDetectError(f"{data}: no {split} pictures of this model's classes "
                                  f"({', '.join(self.names.values())})")
        right1 = right5 = 0
        for i in range(0, len(items), batch):
            part = items[i:i + batch]
            imgs = [imread(p) for p, _ in part]
            keep = [(img, c) for img, (_, c) in zip(imgs, part, strict=True) if img is not None]
            if not keep:
                continue
            probs = self._probs(np.stack([preprocess(img, self.imgsz) for img, _ in keep]))
            order = np.argsort(-probs, axis=1)
            for row, (_, c) in zip(order, keep, strict=True):
                right1 += int(row[0] == c)
                right5 += int(c in row[:5])
        n = len(items)
        out = {"top1": right1 / n, "top5": right5 / n, "pictures": n}
        if self.verbose:
            print(f"top-1 {out['top1']:.4f}  top-5 {out['top5']:.4f}  ({n} pictures)")
        return out

    def export(self, format: str = "onnx", out_dir: str | Path | None = None,
               int8: bool = False, data: str | Path | None = None, half: bool = False,
               **_) -> Path:
        """Write the classifier as ONNX (``format="onnx"``) or an OpenVINO IR
        (``"openvino"``) beside its checkpoint. ``int8=True`` makes an 8-bit
        ONNX too, calibrated on ``data``'s pictures (ONNX Runtime's quantizer);
        returns the file asked for."""
        if self.ckpt_path is None:
            raise EasyDetectError("export from a trained .pt (this model is "
                                  f"{self.model_path or self.base})")
        from .cls_trainer import export_int8, export_onnx

        out_dir = Path(out_dir) if out_dir else self.ckpt_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = export_onnx(self.ckpt_path, out_dir / f"{self.ckpt_path.stem}.onnx",
                                log=print if self.verbose else (lambda *a, **k: None))
        if int8:
            if data is None:
                raise EasyDetectError("int8=True needs data= (pictures to calibrate on)")
            onnx_path = export_int8(onnx_path, data, self.imgsz,
                                    log=print if self.verbose else (lambda *a, **k: None))
        if format == "onnx":
            return onnx_path
        if format != "openvino":
            raise EasyDetectError(f"format must be onnx or openvino, not {format!r}")
        import openvino as ov

        xml = onnx_path.with_suffix(".xml")
        ov.save_model(ov.convert_model(str(onnx_path)), str(xml), compress_to_fp16=half)
        xml.with_suffix(".names.json").write_text(
            json.dumps({str(k): v for k, v in self.names.items()}, ensure_ascii=False),
            encoding="utf-8")
        xml.with_suffix(".imgsz").write_text(str(self.imgsz))
        return xml

    def __repr__(self) -> str:
        what = self.base or self.ckpt_path or self.model_path
        return f"Classifier({what}, {len(self.names)} classes, {self.imgsz} px)"
