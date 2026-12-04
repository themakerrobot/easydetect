# Apache-2.0
"""Classification: folders in, a classifier out, run by PyTorch, ONNX Runtime
and OpenVINO alike, and without PyTorch from its .onnx."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import cv2
import numpy as np
import pytest

from easydetect import Classifier, ClsResult
from easydetect.classify import scan_folder
from easydetect.downloads import hub_task
from easydetect.errors import EasyDetectError

from .conftest import needs_ov, needs_torch

COLOURS = {"blue": (255, 0, 0), "green": (0, 255, 0), "red": (0, 0, 255)}


def make_folder(root: Path, per_class: int = 12, split: bool = False) -> Path:
    rng = np.random.default_rng(0)
    for name, colour in COLOURS.items():
        for i in range(per_class):
            part = ("val" if i % 4 == 0 else "train") if split else ""
            folder = root / part / name
            folder.mkdir(parents=True, exist_ok=True)
            img = rng.integers(0, 60, (60, 80, 3), dtype=np.uint8)
            x, y = int(rng.integers(0, 30)), int(rng.integers(0, 20))
            cv2.rectangle(img, (x, y), (x + 40, y + 30), colour, -1)
            cv2.imwrite(str(folder / f"{name}{i}.jpg"), img)
    return root


def test_scan_folder_holds_out_a_tenth_of_each_class(tmp_path):
    names, splits = scan_folder(make_folder(tmp_path, per_class=20))
    assert names == ["blue", "green", "red"]
    assert len(splits["val"]) == 6 and len(splits["train"]) == 54
    again = scan_folder(tmp_path)[1]
    assert sorted(map(str, again["val"])) == sorted(map(str, splits["val"]))


def test_scan_folder_takes_train_and_val_folders(tmp_path):
    names, splits = scan_folder(make_folder(tmp_path, split=True))
    assert names == ["blue", "green", "red"]
    assert len(splits["val"]) == 9 and len(splits["train"]) == 27
    assert all("val" in p.parts for p, _ in splits["val"])


def test_scan_folder_needs_two_classes(tmp_path):
    (tmp_path / "only").mkdir()
    cv2.imwrite(str(tmp_path / "only" / "a.jpg"), np.zeros((8, 8, 3), np.uint8))
    with pytest.raises(EasyDetectError):
        scan_folder(tmp_path)


def test_result_reads_its_probabilities():
    r = ClsResult(np.array([0.1, 0.7, 0.2]), {0: "a", 1: "b", 2: "c"})
    assert (r.top1, r.name, r.top5) == (1, "b", [1, 2, 0])
    assert r.summary(2) == [{"class": 1, "name": "b", "confidence": 0.7},
                            {"class": 2, "name": "c", "confidence": 0.2}]


def test_hub_names_a_classifier_folder():
    assert hub_task("ed-s-224-cls") == ("classify", None)
    assert hub_task("ed-s-640")[0] == "detect"


def test_a_starting_point_does_not_predict(tmp_path):
    with pytest.raises(EasyDetectError, match="train it first"):
        Classifier("ed-s")(np.zeros((32, 32, 3), np.uint8))


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    pytest.importorskip("torch")
    from easydetect.cls_trainer import train_classifier

    root = tmp_path_factory.mktemp("cls")
    data = make_folder(root / "data")
    rows = []
    best = train_classifier(data, root / "run", init="none", epochs=2, imgsz=64, batch=8,
                            workers=0, device="cpu", log=lambda *a, **k: None,
                            on_epoch_end=rows.append)
    assert [r["epoch"] for r in rows] == [1, 2] and all("top1" in r and "loss" in r for r in rows)
    return data, best


@needs_torch
def test_training_writes_a_checkpoint_and_an_onnx_that_agree(trained):
    data, best = trained
    assert best.exists() and best.with_suffix(".onnx").exists()
    run = best.parent
    assert (run / "results.csv").exists() and json.loads((run / "run.json").read_text())[
        "names"] == ["blue", "green", "red"]
    pt = Classifier(best, device="cpu", verbose=False)
    onnx = Classifier(best.with_suffix(".onnx"), backend="onnxruntime", verbose=False)
    assert pt.names == onnx.names == {0: "blue", 1: "green", 2: "red"}
    assert pt.imgsz == onnx.imgsz == 64
    picture = next((data / "red").glob("*.jpg"))
    a, b = pt(picture)[0].probs, onnx(picture)[0].probs
    assert np.allclose(a, b, atol=1e-4) and abs(a.sum() - 1) < 1e-4
    scores = onnx.val(data)
    assert scores["pictures"] == 3 and 0 <= scores["top1"] <= 1


@needs_torch
def test_folder_and_list_sources(trained):
    data, best = trained
    model = Classifier(best.with_suffix(".onnx"), backend="onnxruntime", verbose=False)
    assert len(model(data / "red")) == 12
    two = model([next((data / "blue").glob("*.jpg")), np.zeros((40, 40, 3), np.uint8)])
    assert len(two) == 2 and two[1].path is None


@needs_torch
def test_int8_export_runs(trained):
    pytest.importorskip("onnxruntime.quantization")
    data, best = trained
    path = Classifier(best, device="cpu", verbose=False).export(int8=True, data=data)
    assert path.name == "best-int8.onnx"
    model = Classifier(path, backend="onnxruntime", verbose=False)
    assert model.names[2] == "red" and model.imgsz == 64
    assert model(next((data / "green").glob("*.jpg")))[0].probs.shape == (3,)


@needs_torch
@needs_ov
def test_openvino_export_and_run(trained):
    data, best = trained
    xml = Classifier(best, device="cpu", verbose=False).export(format="openvino")
    model = Classifier(xml, verbose=False)
    assert model.names[0] == "blue" and model.imgsz == 64
    ref = Classifier(best.with_suffix(".onnx"), backend="onnxruntime", verbose=False)
    picture = next((data / "blue").glob("*.jpg"))
    assert np.allclose(model(picture)[0].probs, ref(picture)[0].probs, atol=1e-3)


@needs_torch
def test_fine_tuning_keeps_the_head_for_the_same_classes(trained, tmp_path):
    from easydetect.cls_trainer import build

    data, best = trained
    said = []
    build("s", str(best), 3, ["blue", "green", "red"], log=said.append)
    assert "new head" not in said[0]
    build("s", str(best), 2, ["cat", "dog"], log=said.append)
    assert "new head" in said[1]


@needs_torch
def test_command_line_predicts(trained, capsys):
    from easydetect.cli import main

    data, best = trained
    picture = next((data / "red").glob("*.jpg"))
    assert main(["predict", "task=classify", f"model={best.with_suffix('.onnx')}",
                 f"source={picture}", "verbose=false"]) == 0
    assert picture.name in capsys.readouterr().out


@needs_torch
def test_onnx_classifier_runs_without_torch(trained):
    _, best = trained
    from .test_without_torch import BLOCK_TORCH, PRELUDE

    code = PRELUDE + BLOCK_TORCH + textwrap.dedent(f"""
        import numpy as np
        from easydetect import Classifier
        for backend in ("onnxruntime", "openvino"):
            model = Classifier({str(best.with_suffix(".onnx"))!r}, backend=backend,
                               verbose=False)
            r = model(np.zeros((50, 70, 3), np.uint8))[0]
            assert r.probs.shape == (3,) and r.name in ("blue", "green", "red")
        no_torch("Classifier on an .onnx")
    """)
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=300, env=dict(os.environ))
    assert done.returncode == 0, done.stdout + done.stderr


def test_a_picture_by_its_web_address(monkeypatch):
    """A picture's address reads like a file, as Detector takes it."""
    import cv2

    from easydetect import classify, downloads

    ok, buf = cv2.imencode(".png", np.full((32, 32, 3), 200, np.uint8))
    monkeypatch.setattr(downloads, "read_url_bytes", lambda url, timeout=None: buf.tobytes())
    [(img, name)] = classify._read_sources("https://example.com/cat.png")
    assert img.shape == (32, 32, 3) and name == "https://example.com/cat.png"


def test_a_result_saves_like_a_detectors(tmp_path, monkeypatch):
    """ClsResult.save() writes the picture with its answer, named after it."""
    from easydetect.classify import ClsResult

    r = ClsResult(np.array([0.1, 0.9]), {0: "cat", 1: "dog"}, path="https://example.com/a/pet.png",
                  orig_img=np.zeros((40, 60, 3), np.uint8))
    out = r.save(tmp_path / "x" / "dog.jpg")
    assert out.exists() and cv2.imread(str(out)).shape == (40, 60, 3)
    monkeypatch.chdir(tmp_path)
    assert r.save().name == "pet.jpg"


@needs_torch
def test_a_video_frame_by_frame_and_saved(trained, tmp_path):
    """A video goes through frame by frame, as a list or a stream, and save=True
    writes it again with the answers on it."""
    data, best = trained
    model = Classifier(best.with_suffix(".onnx"), backend="onnxruntime", verbose=False)
    clip = tmp_path / "clip.mp4"
    out = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 60))
    red = cv2.imread(str(next((data / "red").glob("*.jpg"))))
    for _ in range(6):
        out.write(red)
    out.release()
    results = model.predict(clip)
    assert len(results) == 6 and all(r.name == results[0].name for r in results)
    gen = model.predict(clip, stream=True)
    assert not isinstance(gen, list) and len(list(gen)) == 6
    saved = model.predict(clip, save=True, project=tmp_path / "runs", name="v")
    assert len(saved) == 6
    written = list((tmp_path / "runs" / "classify").rglob("*.mp4"))
    assert len(written) == 1
    assert cv2.VideoCapture(str(written[0])).get(cv2.CAP_PROP_FRAME_COUNT) == 6
    # pictures still go in batches, and stream=True gives them one at a time
    pics = sorted((data / "red").glob("*.jpg"))[:3]
    assert len(model.predict(pics)) == 3 and len(list(model.predict(pics, stream=True))) == 3
