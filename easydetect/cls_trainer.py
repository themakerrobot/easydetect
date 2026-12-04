# Apache-2.0
"""Training an image classifier (``Classifier.train``): folders of pictures in,
``best.pt`` and ``best.onnx`` out.

Pictures are read whole and plain-resized; training adds a random crop of
35-100% of the picture, a mirror flip and a little colour change. AdamW with a
cosine schedule (the backbone at a fifth of the head's rate, as it starts from
the detector), label smoothing, an EMA of the weights; every epoch top-1 on
the val split, the EMA's and the network's, the better kept as ``best.pt``;
training stops when it has not improved for ``patience`` epochs.
"""

from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .classify import IMGSZ, ONNX_IMGSZ_KEY, ONNX_TASK_KEY, preprocess, scan_folder
from .utils.checkpoint import load_checkpoint
from .utils.imageio import imread

#: the backbone's learning rate, as a share of the head's
BACKBONE_LR = 0.2


def augment(img: np.ndarray, rng: random.Random, fliplr: float = 0.5) -> np.ndarray:
    """A random crop of 35-100% of the picture's area (aspect 3:4 to 4:3), a
    mirror flip with chance ``fliplr``, and brightness, contrast and
    saturation moved by up to a quarter."""

    h, w = img.shape[:2]
    for _ in range(10):
        area = rng.uniform(0.35, 1.0) * h * w
        ratio = math.exp(rng.uniform(math.log(3 / 4), math.log(4 / 3)))
        cw, ch = int(round(math.sqrt(area * ratio))), int(round(math.sqrt(area / ratio)))
        if 0 < cw <= w and 0 < ch <= h:
            x0, y0 = rng.randint(0, w - cw), rng.randint(0, h - ch)
            img = img[y0:y0 + ch, x0:x0 + cw]
            break
    if rng.random() < fliplr:
        img = img[:, ::-1]
    img = img.astype(np.float32)
    img = (img - img.mean()) * rng.uniform(0.75, 1.25) + img.mean() * rng.uniform(0.75, 1.25)
    gray = img.mean(axis=2, keepdims=True)
    img = gray + (img - gray) * rng.uniform(0.75, 1.25)
    return np.clip(img, 0, 255).astype(np.uint8)


class ClsDataset(Dataset):
    """``(picture (3, S, S) RGB 0-1, class)`` for each of ``items``."""

    def __init__(self, items: list[tuple[Path, int]], imgsz: int = IMGSZ, train: bool = False,
                 fliplr: float = 0.5, seed: int = 0) -> None:
        self.items, self.imgsz, self.train, self.fliplr = items, imgsz, train, fliplr
        self.seed = seed

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, cls = self.items[i]
        img = imread(path)
        if img is None:                              # unreadable: a grey square
            img = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        if self.train:
            img = augment(img, random.Random(), self.fliplr)
        return torch.from_numpy(preprocess(img, self.imgsz)), cls


def build(size: str, init: str, num_classes: int, names: list[str], log=print):
    """A ClsNet of ``size`` started from ``init``: "ed-s"/"ed-m"/"ed-l" (the
    detector's backbone, downloaded), a classifier ``.pt`` (every weight that
    fits; the head too when its classes are these), a detector ``.pt`` (its
    backbone) or "none"."""
    from . import downloads
    from .nn.clsnet import ClsNet

    net = ClsNet(size, num_classes=num_classes)
    if init == "none":
        return net
    path = Path(init) if str(init).endswith(".pt") else downloads.download_checkpoint(init)
    state = load_checkpoint(path)
    if state.get("kind") == "cls":
        same = [state["names"].get(str(i), state["names"].get(i)) for i in range(num_classes)] \
            == list(names)
        mine = net.state_dict()
        fits = {k: v for k, v in state["model"].items() if k in mine and mine[k].shape == v.shape
                and (same or not k.startswith("fc."))}
        mine.update(fits)
        net.load_state_dict(mine)
        log(f"{len(fits)} of {len(mine)} weights from {path}"
            f"{'' if same else ' (a new head for these classes)'}")
    else:
        taken = net.load_detector_backbone(state["model"])
        log(f"backbone from {path.name}: {taken} tensors")
    return net


def param_groups(net, lr: float, weight_decay: float) -> list[dict]:
    groups: dict[tuple[bool, bool], list] = {}
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        groups.setdefault((name.startswith("backbone."), p.ndim <= 1), []).append(p)
    return [{"params": ps, "lr": lr * (BACKBONE_LR if back else 1.0),
             "base_lr": lr * (BACKBONE_LR if back else 1.0),
             "weight_decay": 0.0 if flat else weight_decay}
            for (back, flat), ps in groups.items()]


def lr_scale(step: int, total: int, warmup: int, final: float = 0.02) -> float:
    if step < warmup:
        return (step + 1) / warmup
    t = (step - warmup) / max(total - warmup, 1)
    return final + (1 - final) * 0.5 * (1 + math.cos(math.pi * t))


def evaluate(net, loader, device) -> dict:
    """Top-1 and top-5 accuracy (0-1) of ``net`` over ``loader``."""
    net.eval()
    right1 = right5 = n = 0
    with torch.no_grad():
        for x, y in loader:
            logits = net(x.to(device)).float()
            k = min(5, logits.shape[1])
            top = logits.topk(k, dim=1).indices.cpu()
            right1 += int((top[:, 0] == y).sum())
            right5 += int((top == y[:, None]).any(1).sum())
            n += len(y)
    return {"top1": right1 / max(n, 1), "top5": right5 / max(n, 1)}


CSV_FIELDS = ["epoch", "loss", "lr", "seconds", "top1", "top5", "top1_ema", "top1_net", "weights"]


def train_classifier(data: str | Path, out: str | Path, *, size: str = "s", init: str = "ed-s",
                     epochs: int = 30, imgsz: int = IMGSZ, batch: int = 64, lr: float = 1e-3,
                     weight_decay: float = 0.05, label_smoothing: float = 0.1,
                     fliplr: float = 0.5, workers: int = 4, freeze: int = 0, patience: int = 10,
                     device=None, amp: bool = True, seed: int = 0, resume: bool = False,
                     log=print, on_progress=None, on_epoch_end=None) -> Path:
    """Train on ``data`` (see ``scan_folder``), write the run to ``out``
    (results.csv, run.json, last.pt, best.pt, best.onnx) and return ``best.pt``.
    ``on_progress`` hears about once a second ``{"phase": "classify", "epoch",
    "epochs", "step", "steps", "seconds"}``, and after each epoch the same with
    ``"top1"``. ``on_epoch_end`` gets each epoch's row of results.csv (epoch,
    loss, lr, seconds, top1, top5, ...) once it is written."""
    from .data.dataset import worker_context
    from .devices import bf16_supported, default_device
    from .trainer import ModelEMA, _one_thread_per_worker, seed_everything

    seed_everything(seed)
    names, splits = scan_folder(data)
    if not splits["train"]:
        raise ValueError(f"{data}: no training pictures")
    scored_on = splits["val"] or splits["train"]
    if not splits["val"]:
        log("no val pictures (fewer than five a class): scoring on the training pictures")
    device = torch.device(device if device not in (None, "", "AUTO", "auto") else default_device())
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    batch = max(1, min(batch, len(splits["train"])))
    ctx = worker_context() if workers else None
    loader = DataLoader(ClsDataset(splits["train"], imgsz, True, fliplr, seed), batch_size=batch,
                        shuffle=True, drop_last=len(splits["train"]) > batch,
                        num_workers=workers, pin_memory=device.type == "cuda",
                        persistent_workers=workers > 0,
                        worker_init_fn=_one_thread_per_worker if workers else None,
                        multiprocessing_context=ctx)
    val_loader = DataLoader(ClsDataset(scored_on, imgsz), batch_size=max(batch, 32),
                            num_workers=min(workers, 4), multiprocessing_context=ctx
                            if workers else None)
    steps = len(loader)
    total = steps * epochs
    warmup = min(300, max(total // 10, 1))

    last = out / "last.pt"
    resuming = resume and last.exists()
    net = build(size, "none" if resuming else init, len(names), names, log=log)
    if freeze:
        net.freeze(freeze)
    net = net.to(device)
    opt = torch.optim.AdamW(param_groups(net, lr, weight_decay), lr=lr)
    ema = ModelEMA(net, decay=0.999, warmups=min(1000, max(total // 5, 1)))
    ema.module.to(device)
    start, best, stale = 0, -1.0, 0
    if resuming:
        state = load_checkpoint(last)
        net.load_state_dict(state["net"])
        ema.module.load_state_dict(state["model"])
        ema.updates = state["ema_updates"]
        opt.load_state_dict(state["optimizer"])
        start, best, stale = state["epoch"] + 1, state["best"], state.get("stale", 0)
        log(f"resuming {out} at epoch {start + 1}, best top-1 so far {best:.4f}")
    else:
        (out / "run.json").write_text(json.dumps({
            "task": "classify", "size": size, "init": str(init), "epochs": epochs,
            "imgsz": imgsz, "batch": batch, "lr": lr, "weight_decay": weight_decay,
            "label_smoothing": label_smoothing, "fliplr": fliplr, "freeze": freeze,
            "names": names, "train_pictures": len(splits["train"]),
            "val_pictures": len(splits["val"]), "device": str(device)}, indent=2,
            ensure_ascii=False), encoding="utf-8")
    amp = amp and device.type in ("cuda", "xpu") and bf16_supported(device)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    log(f"{len(names)} classes, {len(splits['train'])} pictures to train on, "
        f"{len(splits['val'])} to score; {steps} steps an epoch on {device}"
        f"{' (bf16)' if amp else ''}")
    table = {str(i): n for i, n in enumerate(names)}

    def save_best(model, epoch, metrics):
        torch.save({"kind": "cls", "size": size, "imgsz": imgsz, "names": table,
                    "model": model.state_dict(), "epoch": epoch, **metrics}, out / "best.pt")

    csv_path = out / "results.csv"
    for epoch in range(start, epochs):
        net.train()
        started, seen, running, reported = time.time(), 0, 0.0, 0.0
        for k, (x, y) in enumerate(loader):
            step = epoch * steps + k
            scale = lr_scale(step, total, warmup)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * scale
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits = net(x)
            loss = loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            ema.update(net)
            running += loss.item() * len(y)
            seen += len(y)
            if on_progress is not None and (time.time() - reported >= 1.0 or k + 1 == steps):
                reported = time.time()
                on_progress({"phase": "classify", "epoch": epoch + 1, "epochs": epochs,
                             "step": k + 1, "steps": steps, "seconds": reported - started})
        scored = {"ema": evaluate(ema.module, val_loader, device),
                  "net": evaluate(net, val_loader, device)}
        which = max(scored, key=lambda w: scored[w]["top1"])
        metrics = scored[which]
        row = {"epoch": epoch + 1, "loss": round(running / max(seen, 1), 5),
               "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - started, 1),
               "top1": round(metrics["top1"], 4), "top5": round(metrics["top5"], 4),
               "top1_ema": round(scored["ema"]["top1"], 4),
               "top1_net": round(scored["net"]["top1"], 4), "weights": which}
        if metrics["top1"] > best:
            best, stale = metrics["top1"], 0
            save_best(ema.module if which == "ema" else net, epoch + 1,
                      {"top1": metrics["top1"], "top5": metrics["top5"]})
        else:
            stale += 1
        if on_progress is not None:
            on_progress({"phase": "classify", "epoch": epoch + 1, "epochs": epochs,
                         "step": steps, "steps": steps, "seconds": time.time() - started,
                         "top1": round(metrics["top1"], 4)})
        log(f"epoch {epoch + 1}/{epochs}  loss {row['loss']:.4f}  top-1 {row['top1']:.4f}  "
            f"top-5 {row['top5']:.4f}  ({which}, {row['seconds']}s)")
        new = not csv_path.exists()
        with csv_path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        if on_epoch_end is not None:
            on_epoch_end(dict(row))
        torch.save({"net": net.state_dict(), "model": ema.module.state_dict(),
                    "ema_updates": ema.updates, "optimizer": opt.state_dict(), "epoch": epoch,
                    "best": best, "stale": stale}, last)
        if patience and stale >= patience:
            log(f"no better for {patience} epochs: stopping")
            break
    log(f"best top-1 {best:.4f}")
    export_onnx(out / "best.pt", out / "best.onnx", log=log)
    return out / "best.pt"


def export_onnx(ckpt_path: str | Path, out: str | Path | None = None, log=print) -> Path:
    """``best.pt`` → an ``.onnx`` (input ``image`` (B, 3, S, S) RGB 0-1,
    output ``probs`` (B, classes)) with its class names, task and size inside,
    checked against PyTorch on ONNX Runtime."""
    import warnings

    from .exporter import embed_metadata
    from .nn.clsnet import ClsNet, SoftmaxHead
    from .predictor import ONNX_NAMES_KEY

    ckpt_path = Path(ckpt_path)
    state = load_checkpoint(ckpt_path)
    names = {str(k): v for k, v in state["names"].items()}
    imgsz = int(state.get("imgsz", IMGSZ))
    net = ClsNet(state.get("size", "s"), num_classes=len(names))
    net.load_state_dict(state["model"])
    head = SoftmaxHead(net).eval()
    out = Path(out or ckpt_path.with_suffix(".onnx"))
    dummy = torch.rand(2, 3, imgsz, imgsz)
    with torch.no_grad(), warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        torch.onnx.export(head, dummy, str(out), input_names=["image"], output_names=["probs"],
                          opset_version=17, dynamo=False,
                          dynamic_axes={"image": {0: "batch"}, "probs": {0: "batch"}})
        ref = head(dummy).numpy()
    embed_metadata(out, {ONNX_NAMES_KEY: json.dumps(names, ensure_ascii=False),
                         ONNX_TASK_KEY: "classify", ONNX_IMGSZ_KEY: str(imgsz)})
    import onnxruntime as ort

    got = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).run(
        None, {"image": dummy.numpy()})[0]
    off = float(np.abs(ref - got).max())
    log(f"{out}: {out.stat().st_size / 1e6:.1f} MB, probabilities within {off:.1e} of PyTorch")
    if off > 1e-3:
        raise RuntimeError("the ONNX file does not match PyTorch")
    return out


def export_int8(onnx_path: str | Path, data: str | Path, imgsz: int, pictures: int = 200,
                log=print) -> Path:
    """An 8-bit copy of a classifier ``.onnx`` (``<stem>-int8.onnx``),
    calibrated on up to ``pictures`` of ``data``'s training pictures. Each
    tensor's range is its 99.99th percentile, not its extremes: a few outlying
    values (line drawings on white are full of them) would otherwise stretch
    the range and leave too few steps for the rest (Quick, Draw! 100: 0.50
    against 0.92 in float; percentile: 0.92)."""
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    from .exporter import embed_metadata
    from .predictor import onnx_metadata

    onnx_path = Path(onnx_path)
    _, splits = scan_folder(data)
    items = splits["train"] + splits["val"]
    random.Random(0).shuffle(items)
    chosen = [p for p, _ in items[:pictures]]

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.left = iter(chosen)

        def get_next(self):
            for path in self.left:
                img = imread(path)
                if img is not None:
                    return {"image": preprocess(img, imgsz)[None]}
            return None

    out = onnx_path.with_name(f"{onnx_path.stem}-int8.onnx")
    quantize_static(str(onnx_path), str(out), Reader(), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8,
                    weight_type=QuantType.QInt8, calibrate_method=CalibrationMethod.Percentile,
                    extra_options={"CalibPercentile": 99.99})
    embed_metadata(out, onnx_metadata(onnx_path))
    log(f"{out}: {out.stat().st_size / 1e6:.1f} MB, 8-bit, calibrated on {len(chosen)} pictures")
    return out
