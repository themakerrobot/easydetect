#!/usr/bin/env python3
# Apache-2.0
"""One trained model into leeyunjai/easydetect-hub, ready to download and run.

    pip install -U "huggingface_hub[cli]" && hf auth login      # once, a write token
    python tools/hub_publish.py --weights runs/ppe-s640/weights/best.pt \\
        --data ~/datasets/bench/construction-ppe/bench.yaml --dataset construction-ppe

The dataset's name, licence, official page, credit and paper come from
``hub_datasets.py`` (``--title``/``--license``/``--source`` override them).

Writes ``<stage>/<dataset>/ed-<v>-<size>/`` and uploads it to the same path in
the repo:

Files are named ``<dataset>-ed-<v>-<size>.*`` (``taco-ed-s-640.onnx``), so
models of several datasets can share a folder:

* ``ed-<v>-<size>.pt``    the checkpoint without its optimizer, to fine-tune from
* ``ed-<v>-<size>.onnx``  ONNX Runtime, class names and the F1-best threshold inside
* ``ed-<v>-<size>.xml/.bin``  OpenVINO IR (Intel CPU, GPU, NPU)
* ``ed-<v>-<size>-int8.onnx`` at 320 px or less: 8 bits for a Raspberry Pi or Pibo
  (convolutions only, the stem in float, as Pibo's own model)
* ``model.json``          dataset, classes, size, task, COCO-style score on its val split

``--task segment`` / ``--task pose`` with ``--head`` (a mask_decoder.onnx or a
pose.onnx, see hub_tasks.py) publishes the same detector with that network
beside it, in a folder of its own: ``<dataset>/ed-<v>-<size>-seg/`` or
``-pose/``, scored the task's way (mask mAP50-95, OKS AP).

Then ``index.json`` (every model in the repo), ``<dataset>/README.md`` and the
front ``README.md`` are rebuilt from it and uploaded. ``--dry-run`` stops
before uploading.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

def _gpu() -> str:
    """"CUDA" when onnxruntime here has it (onnxruntime-gpu), else "CPU": float
    models and MobileSAM are scored there; 8-bit ones always on the CPU."""
    try:
        import onnxruntime as ort

        return "CUDA" if "CUDAExecutionProvider" in ort.get_available_providers() else "CPU"
    except ImportError:
        return "CPU"


GPU = _gpu()
REPO = "leeyunjai/easydetect-hub"
KEEP = ("model", "variant", "num_classes", "decoder_act", "qat", "queries", "denoising",
        "names", "imgsz", "epochs")


def slim(src: Path, dst: Path) -> dict:
    """``src`` without what only resuming needs (optimizer, raw weights)."""
    import torch

    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    torch.save({k: ckpt[k] for k in KEEP if k in ckpt}, dst)
    return ckpt


THUMB = (320, 240)

NOTICE = "https://github.com/themakerrobot/easydetect/blob/main/NOTICE"
#: the Apache-2.0 models a hub model starts from (their notices: NOTICE); the
#: model itself, trained on a dataset, follows that dataset's terms
BUILT_FROM = ["D-FINE (Apache-2.0)", "PP-HGNetV2 from PaddleDetection (Apache-2.0)"]
BUILT_FROM_TASK = {"segment": ["MobileSAM (Apache-2.0)"]}

#: a hub model's task: its folder's suffix, the file beside the detector, its score
TASKS = {"detect": ("", None, "mAP50-95"),
         "segment": ("-seg", "mask_decoder.onnx", "mask mAP50-95"),
         "pose": ("-pose", "pose.onnx", "OKS AP"),
         "classify": ("-cls", None, "top-1")}


def fit(image, center: tuple[float, float] | None = None):
    """``image`` cut to 4:3 around ``center`` (its middle by default) and
    scaled to THUMB, so every dataset's thumbnail has the same size."""
    import cv2

    h, w = image.shape[:2]
    cx, cy = center or (w / 2, h / 2)
    if w * 3 > h * 4:                                   # too wide: cut the sides
        cw = int(round(h * 4 / 3))
        x0 = int(min(max(cx - cw / 2, 0), w - cw))
        image = image[:, x0:x0 + cw]
    else:                                               # too tall: cut top and bottom
        ch = int(round(w * 3 / 4))
        y0 = int(min(max(cy - ch / 2, 0), h - ch))
        image = image[y0:y0 + ch]
    return cv2.resize(image, THUMB, interpolation=cv2.INTER_AREA)


def _sample_score(result, task: str) -> float | None:
    """How well a picture shows this model's work (higher is better), or None
    to pass it over. Boxes: 3-8 of them, as large as can be. Masks: 2-8
    objects and none over 40% of the picture (a table or a field behind the
    rest paints the whole sample one colour). Keypoints: 1-3 people with
    their keypoints placed, as large as can be."""
    import numpy as np

    n = len(result.boxes)
    if not n:
        return None
    wh = result.boxes.xywhn[:, 2:]
    areas = wh[:, 0] * wh[:, 1]
    if task == "pose":
        names = result.names or {}
        cls = np.asarray(result.boxes.cls).astype(int)
        people = [i for i, c in enumerate(cls) if str(names.get(int(c), "")).lower() == "person"]
        if not any(str(v).lower() == "person" for v in names.values()):
            people = list(range(n))             # a keypoint set of its own (animals)
        if not 1 <= len(people) <= 3 or result.keypoints is None:
            return None
        placed = result.keypoints.data[people][..., 2] > 0.3
        if placed.mean() < 0.5:
            return None
        return float(areas[people].sum())
    if task == "segment":
        if not 2 <= n <= 8 or areas.max() > 0.4:
            return None
        return float(areas.mean())
    return float(areas.mean()) if 3 <= n <= 8 else None


def thumbnail(onnx: Path, data: str, out: Path, look: int = 200, task: str = "detect") -> Path:
    """One val picture with the model's work on it, 4:3 around the boxes.
    Of the first ``look``, the one that shows it best (``_sample_score``);
    failing that, the one with the most boxes up to 20, or else the fewest.
    Black bands baked into the picture are cut off."""
    import cv2
    import numpy as np

    from easydetect import Detector
    from easydetect.data.dataset import DetDataset

    model = Detector(str(onnx), task=task, verbose=False)
    clear, clearest, busy, most, calm, fewest = None, -1.0, None, -1, None, None
    for f in DetDataset(data, "val", 64, augment=False).files[:look]:
        try:
            result = model(str(f), verbose=False)[0]
        except Exception:  # noqa: BLE001  (a damaged picture is not a sample)
            continue
        found = len(result.boxes)
        score = _sample_score(result, task)
        if score is not None and score > clearest:
            clear, clearest = result, score
        if most < found <= 20:
            busy, most = result, found
        if fewest is None or found < fewest:         # every picture crowded: the least
            calm, fewest = result, found
    best = clear or busy or calm
    image = best.plot(conf=False, line_width=2)
    lit = best.orig_img.max(axis=2) > 12
    rows, cols = np.flatnonzero(lit.any(axis=1)), np.flatnonzero(lit.any(axis=0))
    top, left = 0, 0
    if len(rows) and len(cols):
        image = image[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
        top, left = int(rows[0]), int(cols[0])
    center = None
    if len(best.boxes):
        xyxy = best.boxes.xyxy
        center = ((xyxy[:, 0].min() + xyxy[:, 2].max()) / 2 - left,
                  (xyxy[:, 1].min() + xyxy[:, 3].max()) / 2 - top)
    image = fit(image, center)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), image, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out


def build(weights: Path, data: str, folder: Path, size: int, limit: int | None,
          score_data: str | None = None, int8_from: Path | None = None,
          task: str = "detect", head: Path | None = None, truth: str | None = None,
          coco: Path | None = None, pose_data: str | None = None) -> dict:
    """The files of one model in ``folder``; ``int8_from``: an 8-bit .onnx made
    already (a quantization-aware one) instead of quantizing this one. For
    ``task`` "segment" or "pose", ``head`` goes beside the detector and the
    task's score is taken: on ``truth`` (hub_tasks.py's val.json) for masks,
    on COCO's val2017 in ``coco`` for keypoints."""
    sys.path.insert(0, str(HERE))
    from pi_kit import ort_int8, score
    from pibo_conf import pick

    from easydetect import Detector
    from easydetect.data.dataset import DetDataset
    from easydetect.exporter import embed_metadata

    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    # files named after the dataset too, so several datasets' sit in one folder
    name = f"{folder.parent.name}-{folder.name}"
    ckpt = slim(weights, folder / f"{name}.pt")
    model = Detector(str(folder / f"{name}.pt"), verbose=False)

    work = folder.parent / f".{name}-work"
    shutil.rmtree(work, ignore_errors=True)
    onnx = Path(model.export(format="onnx", imgsz=size, out_dir=work, verbose=False))
    shutil.move(str(onnx), folder / f"{name}.onnx")
    onnx = folder / f"{name}.onnx"
    xml = Path(model.export(format="openvino", imgsz=size, out_dir=work, verbose=False))
    for part in (xml, xml.with_suffix(".bin")):
        shutil.move(str(part), folder / f"{name}{part.suffix}")
    # an IR holds no class names: OpenVINO reads them beside it
    shutil.move(str(xml.with_suffix(".names.json")), folder / f"{name}.names.json")

    conf, table = pick(onnx, data, limit, device=GPU)
    embed_metadata(onnx, {"easydetect.conf": f"{conf:.2f}"})
    stats = {"at_conf": at_conf(table, conf)}
    score_data = score_data or data
    scores = {"onnx": score(onnx, score_data, limit, backend="onnxruntime", device=GPU)}
    files = [f"{name}.pt", f"{name}.onnx", f"{name}.xml", f"{name}.bin", f"{name}.names.json"]
    if size <= 320:
        if int8_from:
            int8 = Path(shutil.copyfile(int8_from, folder / f"{name}-int8.onnx"))
        else:
            calib = DetDataset(data, "train", size, augment=False).files
            calib = calib[:: max(1, len(calib) // 100)][:100]
            int8 = ort_int8(onnx, work / f"{name}-int8.onnx", calib, size, parts=("",),
                            percentile=0.9999, skip=("stem",))
            int8 = Path(shutil.move(str(int8), folder / f"{name}-int8.onnx"))
        conf8, table8 = pick(int8, data, limit)
        embed_metadata(int8, {"easydetect.conf": f"{conf8:.2f}"})
        stats.update(conf_int8=round(conf8, 2), at_conf_int8=at_conf(table8, conf8))
        scores["int8"] = score(int8, score_data, limit, backend="onnxruntime")
        files.append(int8.name)
    shutil.rmtree(work, ignore_errors=True)
    task_scores = {}
    if task != "detect":
        from hub_tasks import score_pose, score_pose_data, score_seg

        beside = folder / f"{name}.{TASKS[task][1]}"   # what easydetect looks for beside it
        shutil.copyfile(head, beside)
        files.append(beside.name)
        runs = [("onnx", onnx)] + ([("int8", folder / f"{name}-int8.onnx")] if size <= 320 else [])
        for kind, path in runs:
            if task == "segment":
                # an 8-bit detector is scored on the CPU, as a Raspberry Pi runs
                # it; MobileSAM's encoder and float models go on the GPU
                r = score_seg(str(path), str(beside), truth, limit, backend="onnxruntime",
                              device="CPU" if kind == "int8" else GPU, seg_device=GPU)
                task_scores[kind] = r["mask_map50_95"]
            elif pose_data:
                r = score_pose_data(str(path), str(beside), pose_data, limit,
                                    device="CPU" if kind == "int8" else GPU, pose_device=GPU)
                task_scores[kind] = r["oks_ap"]
            else:
                r = score_pose(str(path), str(beside), coco, limit,
                               device="CPU" if kind == "int8" else GPU)
                task_scores[kind] = r["oks_ap"]
    thumbnail(onnx, score_data, folder / "sample.jpg", task=task)
    files.append("sample.jpg")

    names = ckpt["names"]
    names = names if isinstance(names, dict) else dict(enumerate(names))
    box, box8 = scores["onnx"]["map_official"], scores.get("int8", {}).get("map_official")
    return {
        "model": f"ed-{ckpt.get('variant', 's')}", "imgsz": size, "files": files,
        "classes": {int(k): v for k, v in names.items()}, "conf": round(conf, 2),
        "task": task, "metric": TASKS[task][2],
        # the package's own ed-s (or ed-l), where it started, is Apache-2.0; trained on
        # the dataset, the model follows the dataset's terms ("license" above)
        "base": f"ed-{ckpt.get('variant', 's')}", "base_license": "Apache-2.0",
        "built_from": BUILT_FROM + BUILT_FROM_TASK.get(task, []),
        "score": task_scores.get("onnx", box), "score_int8": task_scores.get("int8", box8),
        # the detector's own boxes, whatever the task
        "map50_95": box, "map50_95_int8": box8,
        "queries": ckpt.get("queries"), "epochs": ckpt.get("epochs"),
        "pictures": pictures(data, score_data), **stats,
    }


def name_tile(tile, text: str) -> None:
    """``text`` on a plate in the tile's corner, smaller where it would not fit."""
    from easydetect.plotting import draw_text, text_size

    width = text_size(text, 0.55, 1)[0] + 12
    draw_text(tile, text, 0, 0, 0.55 * min(1, tile.shape[1] / width))


def read_tile(tile, names: list) -> tuple[str, float, tuple[int, int]]:
    """What is written on a tile in white over a black outline, as the samples were
    drawn up to 0.8.9: every name and score is drawn the same way and compared.
    The text, how far it is from the picture (0-1), and the corner it reaches."""
    import cv2
    import numpy as np

    h = 34
    seen = tile[:h].min(axis=2).astype(np.float32) / 255

    def off(text):
        fill, line = (np.zeros((h, tile.shape[1]), np.uint8) for _ in range(2))
        cv2.putText(line, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 4, cv2.LINE_AA)
        cv2.putText(fill, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1, cv2.LINE_AA)
        known = (line > 230) | (fill > 230)
        ys, xs = np.nonzero((line > 0) | (fill > 0))
        return float(np.abs(seen - fill / 255.0)[known].mean()), (int(xs.max()), int(ys.max()))

    near = sorted(names, key=lambda n: min(off(f"{n} {d}.")[0] for d in "01"))[:6]
    tried = sorted((*off(f"{n} {v / 100:.2f}"), f"{n} {v / 100:.2f}")
                   for n in near for v in range(101))
    best, corner, text = tried[0]
    if tried[1][0] == best:                    # the score runs off the tile: not to be guessed
        text = text.rsplit(" ", 1)[0]
    return text, best, corner


def rename_sample(sheet, names: list, limit: float = 0.12) -> list[str] | None:
    """The four names of a sample already drawn, written again on plates onto
    ``sheet`` itself; None, and the sheet as it was, when one cannot be read."""
    gap = 4
    cw, ch = (THUMB[0] - gap) // 2, (THUMB[1] - gap) // 2
    tiles = [sheet[y:y + ch, x:x + cw] for y in (0, ch + gap) for x in (0, cw + gap)]
    read = [read_tile(t, names) for t in tiles]
    if max(r[1] for r in read) > limit:
        return None
    for tile, (text, _, (right, bottom)) in zip(tiles, read, strict=True):
        tile[:bottom + 2, :right + 2] = 32
        fresh = tile.copy()
        name_tile(fresh, text)
        tile[:] = fresh
    return [r[0] for r in read]


def cls_sample(model, names: list, val: list, out: Path, tries: int = 300) -> None:
    """Four val pictures in a 2 x 2 grid, each with what ``model`` says of it:
    different classes it gets right first, then more it gets right, then any;
    each picture fills its cell (cut to its shape), a thin gap between them."""
    import random

    import cv2
    import numpy as np

    gap, bg = 4, (40, 40, 40)
    cw, ch = (THUMB[0] - gap) // 2, (THUMB[1] - gap) // 2
    picks: list = []
    order = random.Random(0).sample(val, len(val))[:tries]
    said = {}

    def answer(path):
        if path not in said:
            said[path] = model(path)[0]
        return said[path]

    rules = (lambda r, c, seen: r.name == names[c] and c not in seen,
             lambda r, c, seen: r.name == names[c],
             lambda r, c, seen: True)
    for rule in rules:
        seen = {c for _, c, _ in picks}
        for path, c in order:
            if len(picks) == 4:
                break
            if any(path == p for p, _, _ in picks):
                continue
            r = answer(path)
            if rule(r, c, seen):
                picks.append((path, c, r))
                seen.add(c)
        if len(picks) == 4:
            break
    sheet = np.full((THUMB[1], THUMB[0], 3), bg, np.uint8)
    for i, (_, _, r) in enumerate(picks):
        img = r.orig_img
        h, w = img.shape[:2]
        k = max(cw / w, ch / h)                      # cover the cell, cut the rest
        img = cv2.resize(img, (max(cw, round(w * k)), max(ch, round(h * k))),
                         interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        y0, x0 = (img.shape[0] - ch) // 2, (img.shape[1] - cw) // 2
        tile = np.ascontiguousarray(img[y0:y0 + ch, x0:x0 + cw])
        name_tile(tile, f"{r.name} {r.top1conf:.2f}")
        y, x = (i // 2) * (ch + gap), (i % 2) * (cw + gap)
        sheet[y:y + ch, x:x + cw] = tile
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def refresh_cls_int8(repo: str, stage: Path, hub_root: str, dry_run: bool,
                     only: str | None = None) -> int:
    """Every classifier's 8-bit file made again by export_int8() (percentile
    calibration) from its float ONNX on the hub, scored on its val pictures:
    the files, the list, the pages; one commit."""
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    from easydetect import Classifier, downloads
    from easydetect.cls_trainer import export_int8

    index = json.loads(Path(hf_hub_download(repo, "index.json", force_download=True)).read_text())
    root = Path(hub_root).expanduser()
    ops, changed = [], set()
    for key, m in sorted(index.items()):
        dataset = key.split("/", 1)[0]
        if m.get("task") != "classify" or (only and dataset != only):
            continue
        data = next((d for d in (root / f"{dataset}-cls", root / dataset / "cls")
                     if (d / ".ready").exists()), None)
        if data is None:
            print(f"{key}: no pictures under {root}; kept as it is", flush=True)
            continue
        name = f"{dataset}-{key.split('/', 1)[1]}"
        work = stage / key
        work.mkdir(parents=True, exist_ok=True)
        onnx = work / f"{name}.onnx"
        shutil.copyfile(downloads.download_hub(f"hub:{key}"), onnx)
        int8 = export_int8(onnx, data, int(m.get("imgsz", 224)), log=lambda *a, **k: None)
        score8 = Classifier(int8, backend="onnxruntime", device="CPU", verbose=False).val(data)
        before = m.get("score_int8")
        if before is not None and round(score8["top1"], 4) < before:
            print(f"{key}: 8-bit {before} kept (this calibration: {score8['top1']:.4f})",
                  flush=True)
            continue
        m["score_int8"] = round(score8["top1"], 4)
        print(f"{key}: 8-bit {before} -> {m['score_int8']} (float {m.get('score')})", flush=True)
        ops.append(CommitOperationAdd(f"{key}/{int8.name}", str(int8)))
        ops.append(CommitOperationAdd(f"{key}/model.json", json.dumps(
            {**json.loads(Path(hf_hub_download(repo, f"{key}/model.json",
                                               force_download=True)).read_text()),
             "score_int8": m["score_int8"]}, ensure_ascii=False, indent=2).encode()))
        changed.add(dataset)
    if not ops:
        print("nothing made again")
        return 0
    with _publishing(stage):
        fresh = json.loads(Path(hf_hub_download(repo, "index.json",
                                                force_download=True)).read_text())
        for key, m in index.items():                 # only the 8-bit scores, onto the newest list
            if key in fresh and m.get("task") == "classify" and key.split("/", 1)[0] in changed:
                fresh[key]["score_int8"] = m["score_int8"]
        _fill_categories(fresh)
        ops += [CommitOperationAdd("index.json", json.dumps(fresh, ensure_ascii=False,
                                                            indent=2).encode()),
                CommitOperationAdd("README.md", front_readme(fresh, repo).encode())]
        for dataset in sorted(changed):
            ops.append(CommitOperationAdd(f"{dataset}/README.md",
                                          dataset_readme(dataset, fresh).encode()))
        if not dry_run:
            HfApi().create_commit(repo, ops, commit_message=f"{len(changed)} classifiers: 8-bit "
                                  "files calibrated by percentile")
    print(f"{len(changed)} classifiers" + (" (dry run)" if dry_run else ""))
    return 0


def rename_dataset(repo: str, stage: Path, old: str, new: str, dry_run: bool) -> int:
    """A dataset's folder on the hub given a new name, its models unchanged: each
    file named after the dataset renamed with it (``<old>-ed-s-640.onnx`` ->
    ``<new>-ed-s-640.onnx``), model.json, the list and the pages; the old folder
    removed; one commit."""
    from hub_datasets import DATASETS
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download

    if new not in DATASETS:
        raise SystemExit(f"{new}: not in hub_datasets.py; add it there first")
    index = json.loads(Path(hf_hub_download(repo, "index.json", force_download=True)).read_text())
    keys = sorted(k for k in index if k.split("/", 1)[0] == old)
    if not keys:
        raise SystemExit(f"{old}: no models on {repo}")
    if any(k.split("/", 1)[0] == new for k in index):
        raise SystemExit(f"{new}: on {repo} already")

    def renamed(f: str) -> str:
        return new + f[len(old):] if f.startswith(f"{old}-") else f

    ops = []
    for key in keys:
        variant = key.split("/", 1)[1]
        m = index.pop(key)
        for f in m["files"]:
            ops.append(CommitOperationAdd(f"{new}/{variant}/{renamed(f)}",
                                          hf_hub_download(repo, f"{key}/{f}")))
        m["files"] = [renamed(f) for f in m["files"]]
        ops.append(CommitOperationAdd(f"{new}/{variant}/model.json",
                                      json.dumps(m, ensure_ascii=False, indent=2).encode()))
        index[f"{new}/{variant}"] = m
        print(f"{key} -> {new}/{variant}", flush=True)
    ops.append(CommitOperationAdd(f"{new}/thumb.jpg", hf_hub_download(repo, f"{old}/thumb.jpg")))
    with _publishing(stage):
        fresh = json.loads(Path(hf_hub_download(repo, "index.json",
                                                force_download=True)).read_text())
        for key in keys:
            fresh.pop(key, None)
        fresh.update({k: v for k, v in index.items() if k.split("/", 1)[0] == new})
        _fill_categories(fresh)
        ops += [CommitOperationAdd("index.json", json.dumps(fresh, ensure_ascii=False,
                                                            indent=2).encode()),
                CommitOperationAdd("README.md", front_readme(fresh, repo).encode()),
                CommitOperationAdd(f"{new}/README.md", dataset_readme(new, fresh).encode()),
                CommitOperationDelete(f"{old}/", is_folder=True)]
        if not dry_run:
            HfApi().create_commit(repo, ops, commit_message=f"{old} is now {new}")
    print(f"{len(keys)} models: {old} -> {new}" + (" (dry run)" if dry_run else ""))
    return 0


def revert_cls_int8(repo: str, stage: Path, datasets: list[str], dry_run: bool) -> int:
    """These datasets' classifier 8-bit files and scores as they were before the
    last percentile remake (the commit before it, from the repo's history)."""
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    api = HfApi()
    commits = api.list_repo_commits(repo)
    at = next((i for i, c in enumerate(commits) if "calibrated by percentile" in c.title), None)
    if at is None or at + 1 >= len(commits):
        raise SystemExit("no percentile remake in the history")
    before = commits[at + 1].commit_id
    print(f"files as of {before[:8]} (before {commits[at].commit_id[:8]})", flush=True)
    old = json.loads(Path(hf_hub_download(repo, "index.json", revision=before)).read_text())
    ops = []
    with _publishing(stage):
        index = json.loads(Path(hf_hub_download(repo, "index.json",
                                                force_download=True)).read_text())
        for dataset in datasets:
            key = f"{dataset}/ed-s-224-cls"
            if key not in old or key not in index:
                print(f"{key}: not on the hub then and now; skipped", flush=True)
                continue
            name = f"{dataset}-ed-s-224-cls-int8.onnx"
            path = hf_hub_download(repo, f"{key}/{name}", revision=before)
            ops.append(CommitOperationAdd(f"{key}/{name}", path))
            info = json.loads(Path(hf_hub_download(repo, f"{key}/model.json",
                                                   force_download=True)).read_text())
            info["score_int8"] = index[key]["score_int8"] = old[key]["score_int8"]
            ops.append(CommitOperationAdd(f"{key}/model.json", json.dumps(
                info, ensure_ascii=False, indent=2).encode()))
            ops.append(CommitOperationAdd(f"{dataset}/README.md",
                                          dataset_readme(dataset, index).encode()))
            print(f"{key}: 8-bit back to {old[key]['score_int8']}", flush=True)
        if not ops:
            return 0
        _fill_categories(index)
        ops += [CommitOperationAdd("index.json", json.dumps(index, ensure_ascii=False,
                                                            indent=2).encode()),
                CommitOperationAdd("README.md", front_readme(index, repo).encode())]
        if not dry_run:
            api.create_commit(repo, ops, commit_message="8-bit files back where the old "
                              "calibration scored higher")
    return 0


def refresh_cls_samples(repo: str, stage: Path, hub_root: str, dry_run: bool) -> int:
    """Every classifier's sample.jpg drawn again by cls_sample() from its val
    pictures (``<hub_root>/<dataset>-cls``, or ``<hub_root>/<dataset>/cls`` for a
    classification set), with the model on the hub, and the dataset's thumb.jpg
    with it where the classifier is all the dataset has; one commit. Where the
    pictures are gone, the sample on the hub gets its names written again."""
    import cv2
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    from easydetect import Classifier, downloads
    from easydetect.classify import scan_folder

    index = json.loads(Path(hf_hub_download(repo, "index.json", force_download=True)).read_text())
    root = Path(hub_root).expanduser()
    ops, unread = [], []
    for key, m in sorted(index.items()):
        if m.get("task") != "classify":
            continue
        dataset = key.split("/", 1)[0]
        out = stage / key / "sample.jpg"
        data = next((d for d in (root / f"{dataset}-cls", root / dataset / "cls")
                     if (d / ".ready").exists()), None)
        if data is None:
            sheet = cv2.imread(hf_hub_download(repo, f"{key}/sample.jpg", force_download=True))
            if rename_sample(sheet, [str(n) for n in m["classes"].values()]) is None:
                unread.append(key)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
        else:
            # on the CPU: a few dozen pictures, and no PyTorch here to bring cuDNN along
            model = Classifier(downloads.download_hub(f"hub:{key}"), backend="onnxruntime",
                               device="CPU", verbose=False)
            names, splits = scan_folder(data)
            cls_sample(model, names, splits["val"], out)
        ops.append(CommitOperationAdd(f"{key}/sample.jpg", str(out)))
        # a classifier alone: its picture is the card's (ed-s's, where there are two)
        if "detect" not in task_of(index, dataset) and m.get("model", "ed-s") == "ed-s":
            ops.append(CommitOperationAdd(f"{dataset}/thumb.jpg", str(out)))
        print(f"{key}: sample drawn again", flush=True)
    if ops and not dry_run:
        HfApi().create_commit(repo, ops, commit_message=f"{len(ops)} classifier samples, 2 x 2")
    print(f"{len(ops)} pictures" + (" (dry run)" if dry_run else ""))
    if unread:
        print(f"{len(unread)} left as they are: on plates already, or drawn by another OpenCV "
              f"than {cv2.__version__}: {', '.join(unread)}")
    return 0


def build_cls(weights: Path, data: str, folder: Path) -> dict:
    """A classifier's files in ``folder``: its checkpoint, ONNX, 8-bit ONNX
    (calibrated on ``data``) and OpenVINO IR, scored top-1 on ``data``'s val
    folders, and a sample of four val pictures with what it says of each."""
    import torch

    from easydetect import Classifier
    from easydetect.classify import scan_folder

    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    name = f"{folder.parent.name}-{folder.name}"
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    keep = ("kind", "size", "imgsz", "names", "model", "epoch", "top1", "top5")
    torch.save({k: ckpt[k] for k in keep if k in ckpt}, folder / f"{name}.pt")
    model = Classifier(folder / f"{name}.pt", device="cpu", verbose=False)
    work = folder.parent / f".{name}-work"
    shutil.rmtree(work, ignore_errors=True)
    model.export(out_dir=work)
    model.export(int8=True, data=data, out_dir=work)
    model.export(format="openvino", out_dir=work)
    files = [f"{name}.pt"]
    for part in (f"{name}.onnx", f"{name}-int8.onnx", f"{name}.xml", f"{name}.bin",
                 f"{name}.names.json"):
        shutil.move(str(work / part), folder / part)
        files.append(part)
    shutil.rmtree(work, ignore_errors=True)
    onnx = Classifier(folder / f"{name}.onnx", backend="onnxruntime", device=GPU, verbose=False)
    int8 = Classifier(folder / f"{name}-int8.onnx", backend="onnxruntime", device="CPU",
                      verbose=False)
    scores, scores8 = onnx.val(data), int8.val(data)
    names, splits = scan_folder(data)
    cls_sample(onnx, names, splits["val"], folder / "sample.jpg")
    files.append("sample.jpg")
    return {
        "model": f"ed-{ckpt.get('size', 's')}", "imgsz": int(ckpt.get("imgsz", 224)),
        "files": files, "classes": {i: n for i, n in enumerate(names)},
        "task": "classify", "metric": TASKS["classify"][2],
        "base": f"ed-{ckpt.get('size', 's')}", "base_license": "Apache-2.0",
        "built_from": BUILT_FROM,
        "score": round(scores["top1"], 4), "score_int8": round(scores8["top1"], 4),
        "top5": round(scores["top5"], 4), "epochs": ckpt.get("epoch"),
        "pictures": {"train": len(splits["train"]), "val": len(splits["val"])},
    }


def at_conf(table: dict, conf: float) -> dict:
    """Precision, recall and F1 at the threshold a model ships with, from
    ``pibo_conf.pick``'s table (IoU 0.5, a box each picture's own)."""
    c = min(table, key=lambda k: abs(k - conf))
    p, r, f = table[c]
    return {"precision": round(float(p), 4), "recall": round(float(r), 4),
            "f1": round(float(f), 4)}


def pictures(data: str, score_data: str | None = None) -> dict:
    """How many pictures train it and how many score it."""
    from easydetect.data.dataset import DetDataset

    return {"train": len(DetDataset(data, "train", 64, augment=False).files),
            "val": len(DetDataset(score_data or data, "val", 64, augment=False).files)}


def _by_dataset(index: dict) -> dict:
    grouped = {}
    for key, m in sorted(index.items()):
        grouped.setdefault(key.split("/", 1)[0], {})[key] = m
    return grouped


HEADER = ("| | dataset | classes | ed-s 320&nbsp;px (8&#8209;bit) | ed-s 640&nbsp;px | "
          "ed-l 640&nbsp;px | licence |")
#: the front page's gallery, in this order (those on the hub)
SHOWCASE = ("coco", "ap10k", "oxford-pets", "quickdraw-100", "rf100-aquarium-qlnqy",
            "rf100-chess-pieces-mjzgj", "gwhd", "rf100-poker-cards-cxcvz", "d-fire", "swinepose",
            "rf100vl-recode-waste", "rf100-uno-deck")
SITE = "https://themakerrobot.github.io/easydetect/"
SPACE = "https://huggingface.co/spaces/leeyunjai/easydetect"


def short_title(title: str) -> str:
    """What fits a table cell: 'TACO (Trash Annotations in Context)' -> 'TACO'."""
    if title.startswith("Roboflow 100: "):
        return title[len("Roboflow 100: "):] + " (RF100)"
    return title.split(" (")[0].replace(" Dataset", "")


def short_license(text: str) -> str:
    """'CC BY 4.0 (annotations); pictures ...' -> 'CC BY 4.0 *' (the rest on its page)."""
    head = re.split(r" \(|;", text)[0].strip()
    return head if head == text.strip() else head + " *"


def _overview(index: dict) -> list[str]:
    """The front page's count of what there is: a row a task, a column a model size."""
    does = {"detect": "**Find** things (boxes)", "segment": "**Outline** them (masks)",
            "pose": "**Keypoints**", "classify": "**Name** what a picture shows"}
    rows = []
    for task, what in does.items():
        mine = {k: m for k, m in index.items() if m.get("task", "detect") == task}
        if not mine:
            continue
        cells = []
        for model in ("ed-s", "ed-l"):
            sizes = {}
            for m in mine.values():
                if m.get("model", "ed-s") == model:
                    sizes[m["imgsz"]] = sizes.get(m["imgsz"], 0) + 1
            cells.append(", ".join(f"{n} at {px}&nbsp;px" for px, n in sorted(sizes.items()))
                         or "—")
        rows.append(f"| {what} | {len(_by_dataset(mine))} | {' | '.join(cells)} | {len(mine)} |")
    return ["| what it does | datasets | ed-s: any computer | ed-l: larger, for a GPU | models |",
            "| --- | --- | --- | --- | --- |", *rows,
            f"| all | {len(_by_dataset(index))} | | | {len(index)} |", "",
            "One dataset can have several of these."]


def front_readme(index: dict, repo: str = REPO) -> str:
    sys.path.insert(0, str(HERE))
    from hub_datasets import CATEGORIES, category

    sections = {}
    for dataset, models in _by_dataset(index).items():
        first = next(iter(models.values()))
        thumb = f"https://huggingface.co/{repo}/resolve/main/{dataset}/thumb.jpg"
        cells = []
        for variant, size in (("ed-s", 320), ("ed-s", 640), ("ed-l", 640)):
            m = next((m for m in models.values()
                      if m["imgsz"] == size and m.get("task", "detect") == "detect"
                      and m.get("model", "ed-s") == variant), None)
            cells.append("—" if m is None else f"{m['map50_95']:.3f}" + (
                f" ({m['map50_95_int8']:.3f})" if m.get("map50_95_int8") else ""))
        group = category(dataset)
        tasks = " · ".join(task_of(index, dataset))
        sections.setdefault(group, []).append(
            f"| <img src=\"{thumb}\" width=\"120\" height=\"90\"> | "
            f"[{short_title(first['title'])}]({dataset}/)<br><sub>{group} · {tasks}</sub> | "
            f"{len(first['classes'])} | {cells[0]} | {cells[1]} | {cells[2]} | "
            f"{short_license(first['license']).replace(' ', '&nbsp;')} |")
    order = [c for c in [*CATEGORIES, "Other"] if c in sections]
    contents = " · ".join(f"{c} ({len(sections[c])})" for c in order)
    # one table (every row the same widths), grouped by category, each row
    # naming its own under the dataset
    tables = [HEADER, "| --- | --- | --- | --- | --- | --- | --- |",
              *(row for c in order for row in sections[c]), ""]
    others = []
    for dataset, models in _by_dataset(index).items():
        for task in ("segment", "pose", "classify"):
            cells = []
            for size in ((224,) if task == "classify" else (320, 640)):
                m = next((m for m in models.values()
                          if m["imgsz"] == size and m.get("task") == task
                          and m.get("model", "ed-s") == "ed-s"), None)
                cells.append("—" if m is None else f"{m['score']:.3f}" + (
                    f" ({m['score_int8']:.3f})" if m.get("score_int8") else ""))
            if any(c != "—" for c in cells):
                first = next(iter(models.values()))
                if task == "classify":                   # one size: 224 px
                    cells = ["—", f"{cells[0]} at 224&nbsp;px"]
                others.append(f"| [{short_title(first['title'])}]({dataset}/) | {task} | "
                              f"{TASKS[task][2]} | {cells[0]} | {cells[1]} |")
    if others:
        others = ["## Segmentation, keypoints and classification", "",
                  "The same detectors with a second network beside them, trained on the",
                  "dataset's masks or keypoints, each in a folder of its own",
                  "(`ed-s-<size>-seg`, `ed-s-<size>-pose`). Download the folder and use the",
                  "file, its network beside it, with `task=`:", "",
                  "```python",
                  'Detector("coco-ed-s-640-seg.onnx", task="segment")  # .mask_decoder.onnx',
                  'Detector("coco-ed-s-640-pose.onnx", task="pose")    # .pose.onnx beside',
                  "# online, a hub name works too (easydetect 0.7.17 or later fetches both)",
                  '# Detector("hub:coco/ed-s-640-seg")',
                  "```", "",
                  "Classifiers (`ed-s-224-cls`, easydetect 0.8.0 or later) say what one",
                  "picture shows: trained on the dataset's objects cut out of their boxes",
                  "(or on a classification set), one file each:", "",
                  "```python",
                  'Classifier("mnist-ed-s-224-cls.onnx")("digit.png")[0].name',
                  '# Classifier("hub:mnist/ed-s-224-cls")',
                  "```", "",
                  "| dataset | task | score | 320&nbsp;px (8&#8209;bit) | 640&nbsp;px |",
                  "| --- | --- | --- | --- | --- |", *others, ""]
    big = [k for k in sorted(index) if k.endswith("-640")]
    example = next((k for k in big if k.startswith("taco/")), (big or sorted(index))[0])
    small = next((k for k in sorted(index) if k.endswith("-320")), example)
    # every model file set counts, as the web page counts them
    datasets = len(_by_dataset(index))
    models = len(index)
    overview = _overview(index)
    by_task = {}
    for k, m in index.items():
        by_task.setdefault(m.get("task", "detect"), set()).add(k.split("/", 1)[0])
    words = {"detect": "detectors (boxes)", "segment": "with masks", "pose": "with keypoints",
             "classify": "classifiers"}
    per_task = ", ".join(f"{len(by_task[t])} {words[t]}" for t in TASKS if t in by_task)
    shown = [d for d in SHOWCASE if any(k.startswith(f"{d}/") for k in index)]
    gallery = []
    if shown:
        titles = {d: short_title(next(iter(_by_dataset(index)[d].values()))["title"])
                  for d in shown}
        gallery = ["<table>"]
        for i in range(0, len(shown), 4):
            gallery.append("<tr>" + "".join(
                f"<td align=\"center\"><a href=\"{d}/\"><img src=\"https://huggingface.co/"
                f"{repo}/resolve/main/{d}/thumb.jpg\" width=\"200\"></a><br>"
                f"<sub>{titles[d]} · {' · '.join(task_of(index, d))}</sub></td>"
                for d in shown[i:i + 4]) + "</tr>")
        gallery.append("</table>")
    return "\n".join([
        # each model follows its dataset's terms: not one licence for the repository
        "---", "license: other", "license_name: dataset-terms",
        f"license_link: https://huggingface.co/{repo}#licence", "library_name: easydetect",
        "inference: false",
        "pipeline_tag: object-detection", "tags:", "  - object-detection", "  - detr",
        "  - image-classification", "  - image-segmentation", "  - keypoint-detection",
        "  - onnx", "  - openvino", "  - int8", "  - raspberry-pi", "  - edge",
        "widget:",
        "  - src: https://huggingface.co/datasets/mishig/sample_images/resolve/main/savanna.jpg",
        "    example_title: Savanna",
        "easydetect:", "  model: hub:coco/ed-s-640", "---", "",
        "<div align=\"center\">", "",
        "# easydetect hub", "",
        f"### {models} ready-to-run vision models for {datasets} public datasets", "",
        *overview, "",
        "**Find objects, outline them, place keypoints, name what a picture shows: "
        "on a laptop CPU,**  ",
        "**an Intel NPU or a Raspberry Pi. No PyTorch, no GPU, one file.**", "",
        f"[**Browse and try them in your browser**]({SITE}) · "
        f"[Space]({SPACE}) · "
        "[PyPI](https://pypi.org/project/easydetect/) · "
        "[GitHub](https://github.com/themakerrobot/easydetect) · "
        "[Train your own: easydetect lab](https://themakerrobot.github.io/easydetect-lab/)", "",
        *gallery, "",
        "</div>", "",
        "## Why easydetect hub", "",
        "- **One file, nothing to set up.** Every model is a single `.onnx` with its class names",
        "  and threshold inside: `Detector(\"taco-ed-l-640.onnx\")(\"photo.jpg\")`. "
        "`pip install easydetect`",
        "  brings ONNX Runtime and OpenVINO; only fine-tuning needs PyTorch.",
        "- **Fast on the computer you already have.** ed-s, a 10M-parameter real-time DETR",
        "  with no NMS to tune: 26 ms a picture at 640 px on an Intel CPU, 38 ms on",
        "  its NPU (OpenVINO), 318 ms on a Raspberry Pi 4B at 320 px in 8 bits.",
        f"- **Four tasks.** {per_task}.",
        *([f"- **Draw and it guesses.** [Quick, Draw! 100]({SITE}try.html#quickdraw-100/"
           "ed-s-224-cls): 100 things children know, picked for a classroom; draw one in your",
           "  browser and it names it as you draw (or all 345 with `quickdraw`)."]
          if any(k.startswith("quickdraw-100/") for k in index) else []),
        *([f"- **Draw several, it finds each.** [Quick, Draw! on a canvas]({SITE}try.html#"
           "quickdraw-det-100/ed-s-640): the same 100 things as a detector; draw a few on one",
           "  page and it boxes and names every one"
           + (" (or all 345 with `quickdraw-det`)." if any(k.startswith("quickdraw-det/")
                                                        for k in index) else ".")]
          if any(k.startswith("quickdraw-det-100/") for k in index) else []),
        "- **The size you need.** 320 px with an 8-bit file for small devices, 640 px for",
        "  accuracy, and the larger ed-l 640 for a GPU.",
        f"- **{datasets} datasets, {len(order)} kinds of work:** "
        f"{', '.join(c.lower() for c in order)}.",
        "- **Scores you can trust.** Each model is scored on its dataset's own validation "
        "pictures,",
        "  COCO's way, the 8-bit file too; the numbers are in the tables below and on its page.",
        "- **Your own data next.** Every folder has the checkpoint to fine-tune from, and",
        "  [easydetect lab](https://github.com/themakerrobot/easydetect-lab) trains on your own "
        "pictures",
        "  in the browser, offline too.",
        "- **Clear terms.** The base, ed-s, is Apache-2.0; each model follows its dataset's terms,",
        "  shown in the table and on its page: keep the credit, and check them before commercial "
        "use.", "",
        "## Quick start (no PyTorch)", "",
        "```bash", "pip install -U easydetect        # 0.8.3 or later", "```", "",
        f"Download a model's folder (its page, or `hf download {repo} --include "
        f"'{example}/*' --local-dir hub`), then:", "",
        "```python", "from easydetect import Detector", "",
        "# the file you downloaded: names and threshold inside",
        f"model = Detector(\"{example.replace('/', '-')}.onnx\")",
        "# online, a hub name works too (downloads once)",
        f"# model = Detector(\"hub:{example}\")",
        "result = model(\"photo.jpg\")[0]",
        "result.show()                # or result.save(\"out.jpg\")",
        "print(result.summary())      # [{'name': ..., 'confidence': ..., 'box': {...}}, ...]",
        "```", "",
        "Or from the command line, on a picture, a folder, a video or a webcam (`source=0`):", "",
        "```bash",
        f"easydetect predict model={example.replace('/', '-')}.onnx source=photo.jpg",
        f"# easydetect predict model=hub:{example} source=photo.jpg     # online",
        "easydetect hub search=plant      # what is here, with scores", "```", "",
        "`pip install easydetect` brings numpy, OpenCV, ONNX Runtime and OpenVINO, nothing",
        "more. Only fine-tuning needs PyTorch.", "",
        "## On an Intel NPU or a Raspberry Pi", "",
        "```python",
        f"Detector(\"{example.replace('/', '-')}.xml\", device=\"NPU\")  # OpenVINO, .bin beside",
        f"Detector(\"{small.replace('/', '-')}-int8.onnx\", backend=\"onnxruntime\")  # 8 bits",
        f"# online: Detector(\"hub:{example}.xml\", device=\"NPU\"), "
        f"Detector(\"hub:{small}-int8\", ...)",
        "```", "",
        "## Fine-tune on your own pictures", "",
        "```bash", "pip install -U \"easydetect[train]\"      # adds PyTorch", "```", "",
        "```python",
        f"model = Detector(\"{example.replace('/', '-')}.pt\")",
        f"# model = Detector(\"hub:{example}.pt\")     # online",
        "model.train(data=\"my_data.yaml\", epochs=50, imgsz=640)   # YOLO-format folders",
        "```", "",
        "## Your own dataset: easydetect lab", "",
        "No model here for what you need? Make it from your own pictures in",
        "[easydetect lab](https://github.com/themakerrobot/easydetect-lab), in the browser:",
        "upload pictures, a video or a zip; draw boxes (or let it label them); train (about",
        "15 minutes on a laptop CPU for a class); export to ONNX or OpenVINO. It works",
        "without the internet ([offline bundle for Windows](https://huggingface.co/leeyunjai/"
        "easydetect/tree/main/release)). A model trained on your",
        "own pictures is yours to use, products included; a model from here can be its",
        "starting point (upload its `.pt`).",
        "",
        "## Without easydetect", "",
        "Each `.onnx` runs in plain ONNX Runtime (input: RGB, 0-1, stretched to its size;",
        "outputs: `boxes` as centre and size, 0-1, and `scores` per class).", "",
        "```bash",
        f"hf download {repo} --include '{example}/*' --local-dir hub", "```", "",
        "## What is in each folder", "",
        "| file | for |", "| --- | --- |",
        "| `<dataset>-ed-s-<size>.onnx` | ONNX Runtime, any CPU; names and threshold inside |",
        "| `<dataset>-ed-s-<size>.xml` + `.bin` | OpenVINO: Intel CPU, GPU, NPU |",
        "| `<dataset>-ed-s-320-int8.onnx` | 8 bits for a Raspberry Pi (320 px only) |",
        "| `<dataset>-ed-s-<size>.pt` | the checkpoint to fine-tune from (needs PyTorch) |",
        "| `<model>.mask_decoder.onnx`, `<model>.pose.onnx` | -seg / -pose: the network beside "
        "the detector |",
        "| `model.json` | classes, size, score, dataset licence |", "",
        "## Models", "",
        "mAP50-95 on each dataset's own val split, COCO's way; in brackets the 8-bit",
        "file. ed-l 640 is larger, for a GPU: compare the scores on the dataset's page.", "",
        f"{datasets} datasets: {contents}", "", *tables,
        "\\* more terms on the dataset's page (the pictures' own licences).", "", *others,
        "## Licence", "",
        "The models start from ed-s or ed-l, both Apache-2.0: easydetect's code and starting",
        "weights, from D-FINE, PP-HGNetV2 (PaddleDetection) and, for masks, MobileSAM",
        f"([NOTICE]({NOTICE})).", "",
        "Each model here is one of them trained on a public dataset, and follows that dataset's",
        "terms. Its licence, the credit it asks for and the paper to cite are on its page",
        "(click its name): keep the credit with the model, and check the dataset's and its",
        "pictures' terms before commercial use.",
        "", "Made with [easydetect](https://github.com/themakerrobot/easydetect).", ""])


def dataset_readme(dataset: str, index: dict) -> str:
    models = {k: m for k, m in index.items() if k.startswith(dataset + "/")}
    first = next(iter(models.values()))
    names = ", ".join(first["classes"].values())

    def row(k, m):
        score = m["score"] if m.get("score") is not None else m["map50_95"]
        int8 = m.get("score_int8", m.get("map50_95_int8"))
        task = m.get("task", "detect")
        return (f"| `{k.split('/', 1)[1]}` | {task} | {m['imgsz']} | "
                f"{m.get('metric', TASKS[task][2])} | {score:.3f} | "
                f"{f'{int8:.3f}' if int8 else '—'} |")

    order = {t: i for i, t in enumerate(TASKS)}
    rows = [row(k, m) for k, m in sorted(models.items(), key=lambda km: (
        order.get(km[1].get("task", "detect"), 9), km[1]["imgsz"]))]
    sys.path.insert(0, str(HERE))
    from hub_datasets import category

    bases = sorted({m.get("model", "ed-s") for m in models.values()}, reverse=True)
    lines = [f"# {first['title']}", "", f"Category: {category(dataset)}", "",
             "![sample](thumb.jpg)", "",
             f"Source: {first['source']}  ",
             f"Licence of the data: {first['license']}  ",
             f"The models: {' and '.join(bases)} (Apache-2.0: D-FINE, PP-HGNetV2 and, for "
             f"masks, MobileSAM; [NOTICE]({NOTICE})) trained on this data, so they "
             "follow its terms above: keep its credit, and check them before commercial use.", ""]
    if first.get("attribution"):
        lines += [f"Credit (keep it with the model): {first['attribution']}", ""]
    if first.get("citation"):
        lines += [f"Cite: {first['citation']}", ""]
    if first.get("note"):
        lines += [first["note"], ""]
    return "\n".join([*lines, f"{len(first['classes'])} classes: {names}", "",
                      "| model | task | size | score | value | 8-bit |",
                      "| --- | --- | --- | --- | --- | --- |", *rows,
                      "", *usage(dataset, models)])


def usage(dataset: str, models: dict) -> list[str]:
    """A dataset page's "Use it": the code for each kind of model it has, its
    best detector first, with a link to try it in the browser."""
    names = {k.split("/", 1)[1]: m for k, m in models.items()}
    have = lambda n: n in names  # noqa: E731
    # ed-s where the larger ed-l does not score higher
    big = max((n for n in ("ed-s-640", "ed-l-640") if have(n)),
              key=lambda n: names[n].get("score") or 0, default=None)
    code = ["```bash", "pip install -U easydetect        # no PyTorch needed", "```", "",
            "```python"]
    if big or have("ed-s-320"):
        name = big or "ed-s-320"
        code += ["from easydetect import Detector", "",
                 f'model = Detector("hub:{dataset}/{name}")      # downloaded once',
                 'result = model("photo.jpg")[0]',
                 'result.save("result.jpg")',
                 "print(result.summary())   # [{'name': ..., 'confidence': ..., 'box': {...}}]"]
        if have("ed-s-320"):
            code += ["", f'Detector("hub:{dataset}/ed-s-320-int8")    # 8 bits, for a Raspberry Pi']
        for task, folder in (("masks", "ed-s-640-seg"), ("keypoints", "ed-s-640-pose")):
            if have(folder):
                code += [f'Detector("hub:{dataset}/{folder}")      # with its {task}']
    if have("ed-s-224-cls"):
        if code[-1] != "```python":
            code += [""]
        code += ["from easydetect import Classifier", "",
                 f'model = Classifier("hub:{dataset}/ed-s-224-cls")   # what a picture shows',
                 'result = model("photo.jpg")[0]',
                 "print(result.name, result.top1conf)   # its answer and how sure",
                 "print(result.summary())               # the five likeliest"]
    first = big or ("ed-s-224-cls" if have("ed-s-224-cls") else next(iter(names)))
    return ["## Use it", "", *code, "```", "",
            f"Offline: download a model's folder and give its file instead, e.g. "
            f"`{dataset}-{first}.onnx` (OpenVINO: the `.xml`). "
            f"[Try it in your browser](https://themakerrobot.github.io/easydetect/try.html#{dataset}/{first}).",
            ""]


def _fill_categories(index: dict) -> None:
    """Every entry with its category (the web page groups by it) and its task
    and score, including entries published before those were recorded."""
    sys.path.insert(0, str(HERE))
    from hub_datasets import category

    for key, entry in index.items():
        entry["category"] = category(key.split("/", 1)[0])
        entry.setdefault("task", "detect")
        entry.setdefault("metric", TASKS[entry["task"]][2])
        entry.setdefault("score", entry.get("map50_95"))
        entry.setdefault("score_int8", entry.get("map50_95_int8"))
        # the package's model of the same size, where it starts, is Apache-2.0; the
        # model follows its dataset's terms ("license"), so none of its own is claimed
        entry.pop("weights_license", None)
        entry["base"], entry["base_license"] = entry.get("model", "ed-s"), "Apache-2.0"
        entry["built_from"] = BUILT_FROM + BUILT_FROM_TASK.get(entry["task"], [])


def task_of(index: dict, dataset: str) -> list[str]:
    """The tasks a dataset has models for, in TASKS' order."""
    have = {m.get("task", "detect") for k, m in index.items() if k.split("/", 1)[0] == dataset}
    return [t for t in TASKS if t in have]


@contextlib.contextmanager
def _publishing(stage: Path):
    """One process at a time on the hub's list and front page."""
    import fcntl

    stage.mkdir(parents=True, exist_ok=True)
    # one lock for the machine, so two runs with stages of their own wait too
    lock = Path.home() / ".cache" / "easydetect" / "hub-publish.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def fill_stats(repo: str, stage: Path, roots: dict, limit: int | None, dry_run: bool,
               every: int = 20, shard: tuple[int, int] = (0, 1)) -> int:
    """Precision, recall and F1 at the shipped threshold and the picture
    counts, for the models published before build() recorded them: each
    dataset's detector at each size scored again (float on the GPU, 8-bit on
    the CPU), its mask and keypoint models given the same numbers (the same
    detector); model.json files and the list committed ``every`` datasets.
    Models that have them already are skipped, so it picks up where it
    stopped. ``shard`` (k, n): every n-th of them from the k-th, so n
    processes can share the work (commits wait for each other)."""
    import argparse

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    sys.path.insert(0, str(HERE))
    from long_run import _hub_data
    from pibo_conf import pick

    ns = argparse.Namespace(**roots)
    api = HfApi()

    def load_index() -> dict:
        return json.loads(Path(hf_hub_download(repo, "index.json",
                                               force_download=True)).read_text())

    todo = sorted({(k.split("/")[0], m["imgsz"]) for k, m in load_index().items()
                   if "at_conf" not in m and m.get("task") != "classify"})[shard[0]::shard[1]]
    print(f"{len(todo)} detectors to score", flush=True)
    done: dict = {}

    def commit() -> None:
        if not done or dry_run:
            done.clear()
            return
        with _publishing(stage):
            index, ops = load_index(), []
            for key, extra in done.items():
                index[key].update(extra)
                try:
                    info = json.loads(Path(hf_hub_download(repo, f"{key}/model.json",
                                                           force_download=True)).read_text())
                except Exception:  # noqa: BLE001  (no model.json: the list alone)
                    info = None
                if info is not None:
                    info.update(extra)
                    ops.append(CommitOperationAdd(f"{key}/model.json", json.dumps(
                        info, ensure_ascii=False, indent=2).encode()))
            ops.append(CommitOperationAdd("index.json", json.dumps(
                index, ensure_ascii=False, indent=2).encode()))
            api.create_commit(repo, ops, commit_message="precision, recall, F1 and picture counts")
        print(f"committed {len(done)} models", flush=True)
        done.clear()

    for n, (dataset, size) in enumerate(todo, 1):
        index = load_index()
        keys = [k for k, m in index.items()
                if k.split("/")[0] == dataset and m.get("imgsz") == size]
        main = next((k for k in keys if index[k].get("task", "detect") == "detect"), keys[0])
        m = index[main]
        try:
            if dataset == "coco":
                data, scored = Path(roots["coco"]).expanduser() / "data.yaml", None
            else:
                data, scored = _hub_data(ns, dataset)
            data, scored = str(data), str(scored) if scored else None
            onnx = next(f for f in m["files"] if f.endswith(".onnx") and "-int8" not in f
                        and ".pose." not in f and ".mask_decoder." not in f)
            path = hf_hub_download(repo, f"{main}/{onnx}")
            _, table = pick(Path(path), data, limit, device=GPU)
            extra = {"at_conf": at_conf(table, m["conf"]), "pictures": pictures(data, scored)}
            int8 = next((f for f in m["files"] if f.endswith("-int8.onnx")), None)
            if int8:
                conf8, table8 = pick(Path(hf_hub_download(repo, f"{main}/{int8}")), data, limit)
                extra.update(conf_int8=round(conf8, 2), at_conf_int8=at_conf(table8, conf8))
        except Exception as exc:  # noqa: BLE001  (left for another run)
            print(f"{dataset} {size}: not scored ({exc})", flush=True)
            continue
        for k in keys:
            done[k] = extra
        print(f"{n}/{len(todo)} {dataset} {size}: {extra}", flush=True)
        if n % every == 0:
            commit()
    commit()
    return 0


def refresh_thumbs(repo: str, stage: Path, dry_run: bool) -> int:
    """Every dataset's thumb.jpg on the hub cut to THUMB, and the front page
    rebuilt, in one commit."""
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    with _publishing(stage):
        return _refresh_thumbs(repo, stage, dry_run, CommitOperationAdd, HfApi, hf_hub_download)


def _refresh_thumbs(repo, stage, dry_run, CommitOperationAdd, HfApi, hf_hub_download) -> int:
    import cv2

    index = json.loads(Path(hf_hub_download(repo, "index.json", force_download=True)).read_text())
    ops = []
    for dataset in _by_dataset(index):
        thumb = Path(hf_hub_download(repo, f"{dataset}/thumb.jpg", force_download=True))
        out = stage / dataset / "thumb.jpg"
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), fit(cv2.imread(str(thumb))), [cv2.IMWRITE_JPEG_QUALITY, 85])
        ops.append(CommitOperationAdd(f"{dataset}/thumb.jpg", str(out)))
        print(f"{dataset}: {THUMB[0]}x{THUMB[1]}", flush=True)
    _fill_categories(index)
    (stage / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2))
    ops.append(CommitOperationAdd("index.json", str(stage / "index.json")))
    (stage / "README.md").write_text(front_readme(index, repo))
    ops.append(CommitOperationAdd("README.md", str(stage / "README.md")))
    if not dry_run:
        HfApi().create_commit(repo, ops, commit_message="thumbnails: one size")
    return 0


def refresh_samples(repo: str, stage: Path, dataset: str, data: str, dry_run: bool) -> int:
    """The sample.jpg of each mask and keypoint model of ``dataset`` drawn again
    from its val pictures (``data``), the way thumbnail() picks one now."""
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    from easydetect import downloads

    index = json.loads(Path(hf_hub_download(repo, "index.json", force_download=True)).read_text())
    ops = []
    for key, m in sorted(index.items()):
        if not key.startswith(dataset + "/") or m.get("task", "detect") in ("detect",
                                                                               "classify"):
            continue
        onnx = downloads.download_hub(f"hub:{key}")       # its network comes beside it
        out = stage / key / "sample.jpg"
        thumbnail(onnx, data, out, task=m["task"])
        ops.append(CommitOperationAdd(f"{key}/sample.jpg", str(out)))
        print(f"{key}: sample drawn again", flush=True)
    if ops and not dry_run:
        HfApi().create_commit(repo, ops, commit_message=f"{dataset}: mask and keypoint samples")
    return 0


def _score(m: dict | None):
    """A model's score; entries published before ``score`` was recorded have
    only their mAP50-95."""
    m = m or {}
    return m.get("score", m.get("map50_95"))


def remove_unbeaten(repo: str, stage: Path, dry_run: bool) -> int:
    """Take down the larger models (ed-l) that do not score above the ed-s of
    the same dataset, task and size, as ``--beat`` would have kept them off:
    their folders, their rows in the list, and the pages that name them."""
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download

    with _publishing(stage):
        index = json.loads(Path(hf_hub_download(repo, "index.json",
                                                force_download=True)).read_text())
        gone = []
        for key, m in index.items():
            if m.get("model", "ed-s") == "ed-s":
                continue
            dataset, name = key.split("/", 1)
            rival = index.get(f"{dataset}/" + name.replace(m["model"], "ed-s", 1))
            ours, theirs = _score(m), _score(rival)
            if rival is not None and theirs is not None and not (ours is not None
                                                                 and ours > theirs):
                print(f"{key}: {ours} is not above ed-s's {theirs}", flush=True)
                gone.append(key)
        if not gone:
            print("nothing to take down")
            return 0
        for key in gone:
            del index[key]
        _fill_categories(index)
        ops = [CommitOperationDelete(f"{key}/", is_folder=True) for key in gone]
        ops += [CommitOperationAdd("index.json", json.dumps(index, ensure_ascii=False,
                                                            indent=2).encode()),
                CommitOperationAdd("README.md", front_readme(index, repo).encode())]
        for dataset in sorted({key.split("/", 1)[0] for key in gone}):
            ops.append(CommitOperationAdd(f"{dataset}/README.md",
                                          dataset_readme(dataset, index).encode()))
        if not dry_run:
            HfApi().create_commit(repo, ops, commit_message=f"take down {len(gone)} models "
                                  "that do not score above ed-s")
        print(f"{len(gone)} taken down" + (" (dry run)" if dry_run else ""))
    return 0


def refresh_pages(repo: str, stage: Path, dry_run: bool) -> int:
    """The list, the front page, every dataset's page and the model.json of
    models published with older wording, rewritten from what hub_publish.py
    writes now, in one commit (the models themselves are untouched)."""
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

    with _publishing(stage):
        index = json.loads(Path(hf_hub_download(repo, "index.json",
                                                force_download=True)).read_text())
        # ed-l's own said they started from ed-s
        stale = [k for k, m in index.items() if "weights_license" in m or "base" not in m
                 or m.get("model", "ed-s") != "ed-s"]
        rewritten = 0
        _fill_categories(index)
        ops = [CommitOperationAdd("index.json", json.dumps(index, ensure_ascii=False,
                                                           indent=2).encode()),
               CommitOperationAdd("README.md", front_readme(index, repo).encode()),
               CommitOperationAdd("config.json", str(HERE / "hub_config.json"))]
        for dataset in _by_dataset(index):
            ops.append(CommitOperationAdd(f"{dataset}/README.md",
                                          dataset_readme(dataset, index).encode()))
        for key in stale:
            try:
                info = json.loads(Path(hf_hub_download(repo, f"{key}/model.json",
                                                       force_download=True)).read_text())
            except Exception:  # noqa: BLE001  (a folder without one keeps none)
                continue
            was = dict(info)
            info.pop("weights_license", None)
            info.update({k: index[key][k] for k in ("base", "base_license", "built_from")})
            if info == was:
                continue
            rewritten += 1
            ops.append(CommitOperationAdd(f"{key}/model.json", json.dumps(
                info, ensure_ascii=False, indent=2).encode()))
        print(f"{len(_by_dataset(index))} dataset pages, {rewritten} model.json, the list "
              "and the front page", flush=True)
        if not dry_run:
            HfApi().create_commit(repo, ops, commit_message="pages and model.json: "
                                  "each model's own starting point")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", help="best.pt of the training")
    parser.add_argument("--data", help="its data.yaml (val split scored)")
    parser.add_argument("--dataset", help="folder name in the repo, e.g. voc")
    parser.add_argument("--refresh-samples", action="store_true",
                        help="only draw again the sample.jpg of --dataset's mask and keypoint "
                             "models, from --data's val pictures")
    parser.add_argument("--refresh-pages", action="store_true",
                        help="only rewrite the list, the front page, every dataset's page and "
                             "older model.json files the way this version writes them")
    parser.add_argument("--refresh-thumbs", action="store_true",
                        help="only cut every published thumbnail to the same size and "
                             "rebuild the front page")
    parser.add_argument("--fill-stats", action="store_true",
                        help="only add precision, recall, F1 and picture counts to the "
                             "models published without them")
    parser.add_argument("--shard", default="0/1",
                        help="--fill-stats: k/n, this process's share of n (k from 0)")
    parser.add_argument("--hub-root", default="~/datasets/hub")
    parser.add_argument("--openimages", default="~/datasets/openimages")
    parser.add_argument("--bench-root", default="~/datasets/bench")
    parser.add_argument("--score-data", help="data.yaml whose val split scores it "
                        "(default --data; RF100: its score.yaml, the test split)")
    parser.add_argument("--title", help="instead of hub_datasets.py's")
    parser.add_argument("--license", help="instead of hub_datasets.py's")
    parser.add_argument("--source", help="instead of hub_datasets.py's")
    parser.add_argument("--size", type=int, help="input size (default: the checkpoint's)")
    parser.add_argument("--int8", help="an 8-bit .onnx made already (e.g. quantization-aware) "
                        "instead of quantizing the float one; 320 px or less")
    parser.add_argument("--task", default="detect", choices=list(TASKS),
                        help="segment / pose: the detector with --head beside it")
    parser.add_argument("--head", help="--task segment: mask_decoder.onnx; pose: pose.onnx")
    parser.add_argument("--truth", help="--task segment: hub_tasks.py's val.json to score on")
    parser.add_argument("--coco", default="~/datasets/coco",
                        help="--task pose: COCO 2017 (val2017 person keypoints) to score on")
    parser.add_argument("--pose-data", help="--task pose: a keypoint data.yaml whose val split "
                        "scores it (a keypoint set of its own; default: COCO's people)")
    parser.add_argument("--repo", default=REPO)
    parser.add_argument("--stage", default="~/hub-stage", help="where the files are built")
    parser.add_argument("--limit", type=int, help="val pictures to score (a quick try)")
    parser.add_argument("--dry-run", action="store_true", help="build, do not upload")
    parser.add_argument("--beat", help="publish only if it scores above this model of the same "
                        "dataset in the repo (e.g. ed-s-640 for an ed-l)")
    parser.add_argument("--refresh-cls-int8", action="store_true",
                        help="make every classifier's 8-bit file again (percentile calibration)")
    parser.add_argument("--rename-dataset", nargs=2, metavar=("OLD", "NEW"),
                        help="a dataset's folder on the hub given a new name, its models "
                             "unchanged")
    parser.add_argument("--revert-cls-int8", nargs="+", metavar="DATASET",
                        help="put these classifiers' 8-bit files back as before the remake")
    parser.add_argument("--refresh-cls-samples", action="store_true",
                        help="draw every classifier's sample.jpg again (needs its val pictures)")
    parser.add_argument("--remove-unbeaten", action="store_true",
                        help="take down the ed-l models that do not score above ed-s")
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    if args.refresh_cls_int8:
        return refresh_cls_int8(args.repo, Path(args.stage).expanduser(), args.hub_root,
                                args.dry_run, only=args.dataset)
    if args.rename_dataset:
        return rename_dataset(args.repo, Path(args.stage).expanduser(), *args.rename_dataset,
                              args.dry_run)
    if args.revert_cls_int8:
        return revert_cls_int8(args.repo, Path(args.stage).expanduser(), args.revert_cls_int8,
                               args.dry_run)
    if args.refresh_cls_samples:
        return refresh_cls_samples(args.repo, Path(args.stage).expanduser(), args.hub_root,
                                   args.dry_run)
    if args.remove_unbeaten:
        return remove_unbeaten(args.repo, Path(args.stage).expanduser(), args.dry_run)
    if args.refresh_samples:
        if not (args.dataset and args.data):
            parser.error("--refresh-samples needs --dataset and --data")
        return refresh_samples(args.repo, Path(args.stage).expanduser(), args.dataset,
                               str(Path(args.data).expanduser()), args.dry_run)
    if args.refresh_pages:
        return refresh_pages(args.repo, Path(args.stage).expanduser(), args.dry_run)
    if args.refresh_thumbs:
        return refresh_thumbs(args.repo, Path(args.stage).expanduser(), args.dry_run)
    if args.fill_stats:
        roots = {"hub_root": args.hub_root, "coco": args.coco, "openimages": args.openimages,
                 "bench_root": args.bench_root}
        k, n = (int(x) for x in args.shard.split("/"))
        return fill_stats(args.repo, Path(args.stage).expanduser(), roots, args.limit,
                          args.dry_run, shard=(k, n))
    if not (args.weights and args.data and args.dataset):
        parser.error("--weights, --data and --dataset are needed")
    if args.task not in ("detect", "classify") and not args.head:
        parser.error(f"--task {args.task} needs --head")
    if args.task == "segment" and not args.truth:
        parser.error("--task segment needs --truth (hub_tasks.py seg-data writes it)")

    import torch

    sys.path.insert(0, str(HERE))
    from hub_datasets import category, lookup

    facts = lookup(args.dataset)
    for field in ("title", "license", "source"):
        if getattr(args, field):
            facts[field] = getattr(args, field)
    weights = Path(args.weights).expanduser()
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    size = args.size or int(ckpt.get("imgsz") or 640)
    variant = ckpt.get("variant") or ckpt.get("size", "s")
    key = f"{args.dataset}/ed-{variant}-{size}{TASKS[args.task][0]}"
    stage = Path(args.stage).expanduser()
    folder = stage / key
    score_data = str(Path(args.score_data).expanduser()) if args.score_data else None
    int8_from = Path(args.int8).expanduser() if args.int8 else None
    if args.task == "classify":          # --data: the folder of class folders
        info = build_cls(weights, str(Path(args.data).expanduser()), folder)
    else:
        info = build(weights, str(Path(args.data).expanduser()), folder, size, args.limit,
                     score_data, int8_from, task=args.task,
                     head=Path(args.head).expanduser() if args.head else None,
                     truth=str(Path(args.truth).expanduser()) if args.truth else None,
                     coco=Path(args.coco).expanduser(),
                     pose_data=str(Path(args.pose_data).expanduser()) if args.pose_data
                     else None)
    info.update(facts, category=category(args.dataset))
    (folder / "model.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in info.items() if k != "classes"}, ensure_ascii=False))

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, HfHubHTTPError

    api = HfApi()
    if args.beat:
        try:
            listed = json.loads(Path(hf_hub_download(args.repo, "index.json",
                                                     force_download=True)).read_text())
        except EntryNotFoundError:
            listed = {}
        rival = listed.get(f"{args.dataset}/{args.beat}{TASKS[args.task][0]}")
        theirs, ours = _score(rival), _score(info)
        number = (int, float)
        if isinstance(theirs, number) and not (isinstance(ours, number) and ours > theirs):
            print(f"{key}: {ours} is not above {args.beat}'s {theirs}; not published")
            return 0
    if not args.dry_run:
        api.upload_folder(folder_path=str(folder), path_in_repo=key, repo_id=args.repo,
                          commit_message=f"{key}")
    # the list and the front page: one publisher at a time, or two at once
    # would each write the list without the other's model
    # (on this machine; another machine's commit in between is noticed by the
    # hub, which refuses ours, and the list is read again)
    def list_it() -> bool:
        head = None if args.dry_run else api.repo_info(args.repo).sha
        try:
            index = json.loads(Path(hf_hub_download(args.repo, "index.json", revision=head,
                                                    force_download=True)).read_text())
        except EntryNotFoundError:
            index = {}
        index[key] = info
        _fill_categories(index)
        (stage / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2))
        (stage / "README.md").write_text(front_readme(index, args.repo))
        # the dataset's picture is its detector's (a mask or keypoint model
        # draws it only for a dataset that has no detector of its own)
        own_thumb = args.task == "detect" or "detect" not in task_of(index, args.dataset)
        if own_thumb:
            shutil.copyfile(folder / "sample.jpg", stage / args.dataset / "thumb.jpg")
        (stage / args.dataset / "README.md").write_text(dataset_readme(args.dataset, index))
        if args.dry_run:
            print(f"built {folder} (not uploaded)")
            return True
        shutil.copyfile(HERE / "hub_config.json", stage / "config.json")
        ops = [CommitOperationAdd(name, str(stage / name)) for name in
               ("index.json", "README.md", "config.json", f"{args.dataset}/README.md",
                *([f"{args.dataset}/thumb.jpg"] if own_thumb else []))]
        try:
            api.create_commit(args.repo, ops, commit_message=f"{key}: list and pages",
                              parent_commit=head)
        except HfHubHTTPError as exc:
            if getattr(exc.response, "status_code", None) not in (409, 412):
                raise
            print("the hub's list changed meanwhile; reading it again", flush=True)
            return False
        return True

    with _publishing(stage):
        for _ in range(20):
            if list_it():
                break
            time.sleep(random.uniform(2, 15))
        else:
            raise SystemExit(f"{key}: uploaded, but the list kept changing; run it again")
    if args.dry_run:
        return 0
    print(f"https://huggingface.co/{args.repo}/tree/main/{key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
