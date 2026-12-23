# Apache-2.0
"""``easydetect <mode> key=value ...`` — the command line for this package.

    easydetect predict model=ed-s source=bus.jpg conf=0.5
    easydetect train   model=ed-s data=data.yaml epochs=100 imgsz=640
    easydetect val     model=best.pt data=data.yaml
    easydetect export  model=best.pt format=openvino half=true
    easydetect serve   model=best.onnx host=0.0.0.0 port=8000
    easydetect follow  model=ed-s source=0 target=person
    easydetect track   model=best.pt source=video.mp4
"""

from __future__ import annotations

import sys
from typing import Any

MODES = ("predict", "track", "follow", "train", "val", "export", "serve", "ros", "benchmark",
         "hub")

HELP = """easydetect — real-time object detection (ed), Apache-2.0

Usage:  easydetect <mode> key=value ...

Modes:
  predict   run detection on an image / folder / video / url / camera
  track     predict and keep an id on each box across frames
  follow    say how a robot goes to an object: turn and forward, one JSON line a frame
  train     train on a data.yaml dataset (images/ + labels/*.txt)
  val       COCO-style mAP50 / mAP50-95 on the val split
  export    write an OpenVINO IR (or ONNX) next to the checkpoint
  serve     answer POST /predict with detections as JSON (an HTTP server)
  ros       a ROS 2 node: camera topic in, detections (and cmd_vel) out
  benchmark time models on this machine (OpenVINO and ONNX Runtime; no PyTorch needed)
  hub       list the models trained on public datasets (model=hub:<dataset>/<model>)

Common keys:
  model=ed-n|s|m|l|x|best.pt|model.xml|hub:taco/ed-s-640   source=bus.jpg|dir|video.mp4|0|url
  data=data.yaml  epochs=100  imgsz=640  batch=8  conf=0.5  iou=0.7|none  device=0|cpu|AUTO
  contain=0.8  task=segment|pose|classify|inspect  project=runs  name=predict  save=true  show=false
  pose_model=s|m|l|my.onnx  pose_flip=false
  format=openvino  half=true  int8=true  layers=1  queries=100

Examples:
  easydetect predict model=ed-s source=bus.jpg conf=0.5
  easydetect train   model=ed-s data=data.yaml epochs=100
  easydetect val     model=best.pt data=data.yaml
  easydetect export  model=best.pt format=openvino half=true
  easydetect serve   model=best.onnx host=0.0.0.0 port=8000
  easydetect benchmark model=pi-kit/ runs=50 threads=4
  easydetect hub     search=plant
  easydetect predict model=hub:taco/ed-s-640 source=0

Defects, from good products only (task=inspect; data= is a folder of good pictures):
  easydetect train   task=inspect data=good/
  easydetect predict task=inspect model=runs/inspect/train/best.npz source=0 show=true
  easydetect val     task=inspect model=runs/inspect/train/best.npz data=check/   (good/, bad/)

Robots:
  easydetect follow  model=ed-s source=0 target=person show=true
  easydetect follow  model=best.onnx source=0 target=box height=0.3 stop=0.5 fov=62
  easydetect ros     model=ed-s image=/camera/image_raw
  easydetect ros     model=ed-s image=/camera/image_raw follow=person speed=0.2

Classification (task=classify; data= is a folder of class folders):
  easydetect train   task=classify model=ed-s data=photos/ epochs=30
  easydetect predict task=classify model=runs/classify/train/best.onnx source=cat.jpg
  easydetect val     task=classify model=best.pt data=photos/
  easydetect export  task=classify model=best.pt int8=true data=photos/
"""


def parse_value(text: str) -> Any:
    """``true`` -> True, ``3`` -> 3, ``0.5`` -> 0.5, ``0,1`` -> [0, 1], else str."""
    low = text.lower()
    if low in ("true", "yes"):
        return True
    if low in ("false", "no"):
        return False
    if low in ("none", "null"):
        return None
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    stripped = text.strip("[]")
    if "," in stripped:
        return [parse_value(part.strip()) for part in stripped.split(",") if part.strip()]
    return text


def parse_args(argv: list[str]) -> tuple[str, dict[str, Any]]:
    """-> ``(mode, overrides)``. The mode may be positional or ``mode=predict``."""
    mode = ""
    overrides: dict[str, Any] = {}
    for arg in argv:
        if "=" in arg:
            key, _, value = arg.partition("=")
            key = key.strip().lstrip("-")
            if key == "mode":
                mode = str(value)
            else:
                overrides[key] = parse_value(value)
        elif not mode:
            mode = arg
        else:
            raise SystemExit(f"unexpected argument {arg!r} — arguments are key=value pairs")
    return mode, overrides


def _take(overrides: dict[str, Any], key: str, default: Any = None) -> Any:
    return overrides.pop(key, default)


def list_hub(search: Any = None) -> int:
    """What easydetect-hub holds, one line a model; ``search`` keeps the lines
    whose dataset, title or category holds it."""
    from . import downloads

    try:
        index = downloads.hub_index()
    except Exception as exc:  # noqa: BLE001  (no network and nothing cached)
        print(f"could not read easydetect-hub: {exc}", file=sys.stderr)
        return 1
    word = str(search).lower() if search else ""
    rows = [(key, m) for key, m in sorted(index.items())
            if word in f"{key} {m.get('title', '')} {m.get('category', '')} "
                       f"{m.get('task', 'detect')}".lower()]
    if not rows:
        print(f"nothing on easydetect-hub matches {search!r}")
        return 1
    width = max(len(key) for key, _ in rows) + len("hub:")
    for key, m in rows:
        score, int8 = m.get("score", m.get("map50_95")), m.get("score_int8", m.get("map50_95_int8"))
        metric = m.get("metric", "mAP50-95")
        int8 = f"  8-bit {int8:.3f}" if int8 else ""
        print(f"{'hub:' + key:<{width}}  {m.get('task', 'detect'):<7}  {metric} {score:.3f}"
              f"{int8:<14}  {len(m.get('classes', {}))} classes  {m.get('title', '')}")
    print(f"\n{len(rows)} models. Use one: easydetect predict model=hub:{rows[0][0]} "
          "source=photo.jpg  (add -int8 for the 8-bit file, .xml for OpenVINO)")
    return 0


def main(argv: list[str] | None = None) -> int:
    """A mistake in what was asked for (no such file, a wrong value) is one line;
    ``EASYDETECT_DEBUG=1`` shows where it came from."""
    import os

    from .errors import EasyDetectError

    argv = list(sys.argv[1:] if argv is None else argv)
    # while training a ValueError can be a bug, whose place has to be seen
    trains = "train" in argv or "mode=train" in argv
    asked = (EasyDetectError, FileNotFoundError) + (() if trains else (ValueError,))
    try:
        return _main(argv)
    except asked as exc:
        if os.environ.get("EASYDETECT_DEBUG"):
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


def _main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(HELP)
        return 0
    if argv[0] in ("-v", "--version", "version"):
        from . import __version__

        print(__version__)
        return 0

    mode, overrides = parse_args(argv)
    if mode not in MODES:
        print(f"unknown mode {mode!r}. Modes: {', '.join(MODES)}\n", file=sys.stderr)
        print(HELP, file=sys.stderr)
        return 2

    if mode == "benchmark":
        from .benchmark import benchmark

        keys = ("model", "source", "runs", "warmup", "backend", "device", "threads")
        unknown = set(overrides) - set(keys)
        if unknown or "model" not in overrides:
            print(f"benchmark takes model= (files or folders) and {', '.join(keys[1:])}",
                  file=sys.stderr)
            return 2
        benchmark(overrides["model"], source=overrides.get("source"),
                  runs=int(overrides.get("runs", 50)), warmup=int(overrides.get("warmup", 5)),
                  backend=overrides.get("backend"), device=str(overrides.get("device", "CPU")),
                  threads=overrides.get("threads"))
        return 0

    if mode == "hub":
        return list_hub(overrides.get("search"))

    if mode == "serve":
        from .serve import serve

        keys = ("model", "host", "port", "device", "task", "backend", "pose_model", "pose_flip")
        unknown = set(overrides) - set(keys)
        if unknown:
            print(f"serve takes {', '.join(keys)} — not {', '.join(sorted(unknown))}",
                  file=sys.stderr)
            return 2
        serve(model=str(overrides.get("model", "ed-s")),
              host=str(overrides.get("host", "127.0.0.1")), port=int(overrides.get("port", 8000)),
              device=str(overrides.get("device", "AUTO")), task=overrides.get("task", "detect"),
              backend=overrides.get("backend"),
              pose_model=None if overrides.get("pose_model") is None
              else str(overrides["pose_model"]),
              pose_flip=bool(overrides.get("pose_flip", True)))
        return 0

    if mode == "ros":
        return _ros(overrides)
    if mode == "follow":
        return _follow(overrides)

    if overrides.get("task") == "inspect" or (
            mode in ("predict", "track", "val", "export")
            and str(overrides.get("model", "")).endswith(".npz")):
        return _inspect(mode, overrides)
    if overrides.get("task") == "classify" or str(overrides.get("model", "")).endswith("-cls"):
        return _classify(mode, overrides)

    from .model import Detector

    model_name = _take(overrides, "model", "ed-s")
    device = _take(overrides, "device")
    verbose = _take(overrides, "verbose", True)

    if mode in ("predict", "track"):
        task = _take(overrides, "task", "detect")
        model = Detector(model_name, device=device or "AUTO", verbose=verbose, task=task)
        model.pose_model = _take(overrides, "pose_model", model.pose_model)
        model.pose_flip = bool(_take(overrides, "pose_flip", model.pose_flip))
        source = _take(overrides, "source")
        if source is None:
            print(
                "predict needs source=… (image, folder, video, url, camera index)",
                file=sys.stderr,
            )
            return 2
        overrides.setdefault("save", True)
        overrides["stream"] = False
        runner = model.predict if mode == "predict" else model.track
        results = runner(source, **overrides)
        print(f"{len(results)} result(s)")
        return 0

    model = Detector(model_name, verbose=verbose)
    if mode == "train":
        data = _take(overrides, "data")
        if data is None:
            print("train needs data=path/to/data.yaml", file=sys.stderr)
            return 2
        best = model.train(data=data, device=device, **overrides)
        print(best)
        return 0
    if mode == "val":
        data = _take(overrides, "data")
        if data is None:
            print("val needs data=path/to/data.yaml", file=sys.stderr)
            return 2
        metrics = model.val(data=data, device=device, **overrides)
        if not verbose:  # model.val() already printed the line when verbose
            print(f"mAP50 {metrics.box.map50:.4f}  mAP50-95 {metrics.box.map:.4f}")
        return 0

    path = model.export(**overrides)
    print(path)
    return 0


def _ros(overrides: dict[str, Any]) -> int:
    """The ROS 2 node (:mod:`easydetect.ros`)."""
    import inspect

    from .errors import EasyDetectError
    from .ros import make_node, run

    keys = tuple(inspect.signature(make_node).parameters)
    unknown = set(overrides) - set(keys)
    if unknown:
        print(f"ros takes {', '.join(keys)}, not {', '.join(sorted(unknown))}", file=sys.stderr)
        return 2
    if "device" in overrides:
        overrides["device"] = str(overrides["device"])
    try:
        run(**overrides)
    except EasyDetectError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


def _follow(overrides: dict[str, Any]) -> int:
    """Track, and print the move of each frame as a line of JSON."""
    import json

    from .model import Detector
    from .robot import Follower, draw_move

    source = _take(overrides, "source")
    if source is None:
        print("follow needs source=… (a camera index, a video, a stream)", file=sys.stderr)
        return 2
    keys = ("target", "fov", "height", "stop", "center", "speed", "steer", "patience")
    follow = Follower(**{k: overrides.pop(k) for k in keys if k in overrides})
    model = Detector(_take(overrides, "model", "ed-s"),
                     device=str(_take(overrides, "device") or "AUTO"), verbose=False)
    show = bool(_take(overrides, "show", False))
    try:
        for result in model.track(source, stream=True, **overrides):
            move = follow(result)
            print(json.dumps(move.summary(), ensure_ascii=False), flush=True)
            if show:
                import cv2

                cv2.imshow("easydetect", draw_move(result.orig_img, move))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):     # q or Esc
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if show:
            from .model import _close_windows

            _close_windows()
    return 0


def _pictures(model, source, overrides: dict[str, Any]):
    """``predict`` of a model for whole pictures, with the command line's settings."""
    name = _take(overrides, "name")
    return model.predict(source, stream=True, verbose=False,
                         show=bool(_take(overrides, "show", False)),
                         save=bool(_take(overrides, "save", False)),
                         project=str(_take(overrides, "project", "runs")),
                         name=None if name is None else str(name),
                         vid_stride=int(_take(overrides, "vid_stride", 1)))


def _inspect(mode: str, overrides: dict[str, Any]) -> int:
    """The modes for an inspector (``task=inspect``)."""
    from .inspector import Inspector

    overrides.pop("task", None)
    model = Inspector(_take(overrides, "model"), device=str(_take(overrides, "device") or "AUTO"),
                      verbose=bool(_take(overrides, "verbose", True)))
    if mode not in ("train", "predict", "val"):
        print("an inspector's .npz is used as it is: copy it where it is needed"
              if mode == "export" else
              f"task=inspect has train, predict and val, not {mode}", file=sys.stderr)
        return 2
    given = _take(overrides, "source" if mode == "predict" else "data")
    if given is None:
        print({"train": "train needs data=path/to/good (pictures of good products)",
               "val": "val needs data=path/to/folder with good/ and bad/ in it",
               "predict": "predict needs source=… (a picture, folder, glob, video, or 0 for the "
                          "webcam)"}[mode], file=sys.stderr)
        return 2
    if mode == "predict":
        for r in _pictures(model, given, overrides):
            print(f"{r.path or '-'}  {r.verbose()}")
    elif mode == "train":
        model.train(given, **overrides)
    else:
        model.val(given)
    return 0


def _classify(mode: str, overrides: dict[str, Any]) -> int:
    """The modes for a classifier (``task=classify``)."""
    from .classify import Classifier

    overrides.pop("task", None)
    model = Classifier(_take(overrides, "model", "ed-s"), device=str(_take(overrides, "device")
                                                                    or "AUTO"),
                       verbose=bool(_take(overrides, "verbose", True)))
    if mode == "predict":
        source = _take(overrides, "source")
        if source is None:
            print("predict needs source=… (a picture, folder, glob, video, or 0 for the "
                  "webcam)", file=sys.stderr)
            return 2
        for r in _pictures(model, source, overrides):
            print(f"{r.path or '-'}  " + "  ".join(f"{s['name']} {s['confidence']:.3f}"
                                                   for s in r.summary(3)))
        return 0
    if mode in ("train", "val"):
        data = _take(overrides, "data")
        if data is None:
            print(f"{mode} needs data=path/to/photos (one folder a class)", file=sys.stderr)
            return 2
        if mode == "train":
            print(model.train(data=data, **overrides))
        else:
            model.val(data=data, **overrides)
        return 0
    if mode == "export":
        print(model.export(**overrides))
        return 0
    print(f"task=classify has predict, train, val and export, not {mode}", file=sys.stderr)
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
