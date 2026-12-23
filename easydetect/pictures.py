# Apache-2.0
"""What the models that look at a whole picture share (Classifier, Inspector):
reading pictures, videos and cameras, and saving or showing the answers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT and p.is_file())


def urlparse_path(path: str) -> str:
    """A picture's file path, or the path part of its web address."""
    from urllib.parse import urlparse

    return urlparse(path).path if "://" in str(path) else str(path)


class PictureResult:
    """One picture's answer: ``path``, ``orig_img`` and a ``plot()``."""

    path: str | None
    orig_img: np.ndarray | None

    def plot(self, **_) -> np.ndarray:
        raise NotImplementedError

    def verbose(self) -> str:
        raise NotImplementedError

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


def _read_sources(source) -> list[tuple[np.ndarray, str | None]]:
    """Pictures from a path, a folder, a glob, a picture's web address, an array
    (BGR), a PIL image or a list of these. A file in a folder or a glob that cannot
    be read is left out, with a line about it."""
    import sys

    from .sources import _pil_to_bgr, _read_url_image, is_url
    from .utils.imageio import imread

    items = source if isinstance(source, (list, tuple)) else [source]
    out = []
    for item in items:
        if isinstance(item, np.ndarray):
            out.append((item, None))
            continue
        if hasattr(item, "convert") and hasattr(item, "size"):          # PIL.Image
            out.append((_pil_to_bgr(item), None))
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
            if not path.is_file():
                raise FileNotFoundError(f"{path}: no such file or folder")
        for p in paths:
            img = imread(p)
            if img is None and p is not path:
                print(f"{p}: could not be read, left out", file=sys.stderr)
                continue
            if img is None:
                raise FileNotFoundError(f"{p}: not a picture that can be read")
            out.append((img, str(p)))
    return out


class PictureModel:
    """A model that answers for a whole picture. It says what it is (``kind``,
    the folder results are saved under) and answers in ``_answers``."""

    kind = "predict"
    imgsz: int
    verbose: bool

    def _answers(self, pictures: list[tuple[np.ndarray, str | None]]) -> list:
        raise NotImplementedError

    def _evener(self):
        """What a video's or camera's results go through, one after another."""
        return lambda result: result

    def predict(self, source, batch: int = 16, stream: bool = False, show: bool = False,
                save: bool = False, project: str = "runs", name: str | None = None,
                vid_stride: int = 1, verbose: bool | None = None, **_):
        """Look at a picture, a folder, a glob, a picture's address, a BGR array
        or a list of these; or a video, a webcam (``0``) or a stream frame by
        frame. A list of results, or a generator with ``stream=True`` (for a
        long video or a live camera). ``show=True`` opens a window (q or Esc
        stops); ``save=True`` writes the pictures and videos with their
        answers under ``runs/<kind>/<name>``, as Detector.predict does."""
        from .sources import _expand

        moving = not isinstance(source, np.ndarray) and any(
            kind == "stream" or kind == "video" for kind, _ in _expand(source))
        if moving or show or save:
            frames = self._frames(source, show, save, project, name, vid_stride,
                                  self.verbose if verbose is None else verbose)
            return frames if stream else list(frames)
        results = self._pictures(source, batch)
        return iter(results) if stream else results

    def _pictures(self, source, batch: int) -> list:
        pictures = _read_sources(source)
        results: list = []
        for i in range(0, len(pictures), batch):
            results += self._answers(pictures[i:i + batch])
        return results

    def _frames(self, source, show: bool, save: bool, project: str, name: str | None,
                vid_stride: int, verbose: bool):
        """One result a frame, as it comes (the webcam's newest frame first)."""
        import time

        from .model import _close_windows, _display, _OutputWriter, increment_path
        from .sources import SourceLoader

        loader = SourceLoader(source, vid_stride=vid_stride)
        save_dir = increment_path(Path(project) / self.kind / (name or self.kind)) if save else None
        writer = _OutputWriter(save_dir) if save_dir else None
        even = self._evener()
        if save_dir and verbose:
            print(f"results will be saved to {save_dir}")
        try:
            for frame in loader:
                started = time.perf_counter()
                result = self._answers([(frame.img, str(frame.path))])[0]
                if frame.kind != "image":
                    result = even(result)
                if verbose:
                    print(f"{frame.prefix()}{self.imgsz}x{self.imgsz} {result.verbose()}, "
                          f"{(time.perf_counter() - started) * 1e3:.1f}ms")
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
