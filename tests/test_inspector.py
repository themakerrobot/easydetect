# Apache-2.0
"""Inspector: good products in, defects told apart. A stand-in network (each
patch's mean colour) takes DINOv2's place, so nothing is downloaded."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from easydetect import Inspector, InspectResult, Steady
from easydetect.errors import EasyDetectError, ModelNotFoundError
from easydetect.inspector import auroc, split_folder
from easydetect.utils.imageio import imwrite

SIZE = 140          # 10 x 10 patches


@pytest.fixture(autouse=True)
def stand_in(monkeypatch):
    def network(self):
        def run(x):
            rows, cols = x.shape[2] // 14, x.shape[3] // 14
            means = x[0].reshape(3, rows, 14, cols, 14).mean((2, 4)).transpose(1, 2, 0) - 0.3
            out = np.zeros((rows, cols, 384), np.float32)
            out[..., :3] = means
            return [out / np.linalg.norm(out, axis=-1, keepdims=True), out]
        return run
    monkeypatch.setattr(Inspector, "_network", network)


def product(seed: int, defect: tuple[int, int] | None = None) -> np.ndarray:
    """A green board with a little noise; ``defect`` puts a red spot at (x, y)."""
    rng = np.random.default_rng(seed)
    img = np.full((280, 420, 3), (60, 170, 60), np.uint8)
    img = np.clip(img + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    if defect:
        x, y = defect
        img[y:y + 40, x:x + 60] = (30, 30, 220)
    return img


@pytest.fixture
def folder(tmp_path):
    for i in range(12):
        (tmp_path / "양품").mkdir(exist_ok=True)
        imwrite(tmp_path / "양품" / f"{i}.png", product(i))
    (tmp_path / "불량").mkdir()
    imwrite(tmp_path / "불량" / "a.png", product(99, (200, 100)))
    return tmp_path


@pytest.fixture
def trained(folder, tmp_path):
    check = Inspector(verbose=False)
    check.train(folder, imgsz=SIZE, project=tmp_path / "runs")
    return check


def test_tells_a_defect_from_a_good_one_and_where(trained):
    good, bad = trained(product(50))[0], trained(product(51, (200, 100)))[0]
    assert good.ok and good.score <= 1 and good.regions == []
    assert not bad.ok and bad.score > 1
    x1, y1, x2, y2 = bad.regions[0]["box"]
    assert x1 <= 210 and y1 <= 110 and x2 >= 250 and y2 >= 130         # over the spot
    assert (x2 - x1) * (y2 - y1) < 0.25 * 280 * 420
    assert json.loads(json.dumps(bad.summary()))["ok"] is False
    assert bad.heatmap.shape == (280, 420)


def test_a_saved_inspector_answers_the_same(trained):
    again = Inspector(trained.model_path, verbose=False)
    img = product(51, (200, 100))
    assert again(img)[0].score == pytest.approx(trained(img)[0].score, rel=0.05)
    assert again.imgsz == SIZE and again.info["pictures"] == 12


def test_a_moved_limit_is_saved_with_it(trained, tmp_path):
    img = product(51, (200, 100))
    before = trained(img)[0].score
    trained.limit *= 2
    again = Inspector(trained.save(tmp_path / "line.npz"), verbose=False)
    assert again(img)[0].score == pytest.approx(before / 2, rel=0.05)
    with pytest.raises(EasyDetectError):
        Inspector().save(tmp_path / "none.npz")


def test_a_few_pictures_that_are_all_alike_still_allow_a_little_movement(tmp_path):
    """A webcam's: twelve of one thing held still, which then moves or is lit otherwise."""
    from easydetect.inspector import _moved

    board = np.full((280, 420, 3), (40, 40, 40), np.uint8)
    board[60:220, 90:330] = (60, 170, 60)
    noise = np.random.default_rng(0)

    def frame(img):
        return np.clip(img + noise.normal(0, 3, img.shape), 0, 255).astype(np.uint8)

    check = Inspector(verbose=False)
    check.train([frame(board) for _ in range(12)], imgsz=SIZE, project=tmp_path)
    assert check.info["pictures"] == 12 and check.info["copies"] == 3
    assert check(frame(board))[0].ok and check(frame(board * 0.95))[0].ok
    near = _moved(board, (0, 0, 420, 280), np.random.default_rng(5))
    marked = board.copy()
    marked[120:160, 180:240] = (30, 30, 220)
    assert check(frame(marked))[0].score > 1.5 * check(frame(near))[0].score


def test_only_the_area_is_looked_at(folder, tmp_path):
    check = Inspector(verbose=False)
    check.train(folder, imgsz=SIZE, area=(0, 0, 0.4, 1), project=tmp_path / "runs")
    outside, inside = check(product(51, (300, 100)))[0], check(product(51, (60, 100)))[0]
    assert outside.ok and not inside.ok
    assert inside.regions[0]["box"][2] <= 0.4 * 420 + 1
    assert Inspector(check.model_path)(product(51, (300, 100)))[0].ok
    assert inside.plot().shape == (280, 420, 3)


def test_pictures_are_drawn_on_a_copy_and_saved(trained, tmp_path):
    img = product(51, (200, 100))
    before = img.copy()
    result = trained(img)[0]
    assert (result.plot() != before).any() and (img == before).all()
    assert result.save(tmp_path / "out" / "a.jpg").is_file()


def test_val_counts_caught_and_false_alarms(trained, folder):
    out = trained.val(folder)
    assert out["auroc"] == 1 and out["caught"] == 1 and out["false_alarms"] == 0
    with pytest.raises(EasyDetectError, match="bad/"):
        trained.val(folder / "양품")


def test_folders(folder):
    good, bad = split_folder(folder)
    assert len(good) == 12 and len(bad) == 1
    assert len(split_folder(folder / "양품")[0]) == 12
    with pytest.raises(FileNotFoundError):
        split_folder(folder / "none")


def test_what_cannot_work_is_said(folder, tmp_path):
    check = Inspector(verbose=False)
    with pytest.raises(EasyDetectError, match="no good products yet"):
        check(product(0))
    with pytest.raises(EasyDetectError, match="at least 5"):
        check.train([product(0)] * 3)
    with pytest.raises(EasyDetectError, match="multiple of 14"):
        check.train(folder, imgsz=640)
    with pytest.raises(EasyDetectError, match="area"):
        check.train(folder, imgsz=SIZE, area=(0.5, 0, 0.2, 1))
    (tmp_path / "x.npz").write_bytes(b"nothing")
    with pytest.raises(ModelNotFoundError, match="not an inspector"):
        Inspector(tmp_path / "x.npz")


def test_auroc():
    assert auroc([0.1, 0.2], [0.3, 0.4]) == 1
    assert auroc([0.1, 0.4], [0.1, 0.4]) == 0.5


def test_command_line(folder, tmp_path, monkeypatch, capsys):
    from easydetect.cli import main

    monkeypatch.chdir(tmp_path)
    assert main(["train", "task=inspect", f"data={folder}", f"imgsz={SIZE}"]) == 0
    assert main(["predict", "model=runs/inspect/train/best.npz", f"source={folder / '불량'}"]) == 0
    assert "NG" in capsys.readouterr().out
    assert main(["val", "model=runs/inspect/train/best.npz", f"data={folder}"]) == 0
    assert main(["export", "task=inspect"]) == 2


class Clock:
    """time.monotonic, turned by hand."""

    now = 100.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr("easydetect.inspector.time", clock)
    return clock


def looks(steady, clock, frames, every=0.1):
    """What ``steady`` makes of (picture, score) pairs, one ``every`` seconds."""
    out = []
    for img, score in frames:
        clock.now += every
        out.append(steady(InspectResult(np.full((10, 10), score), (0, 0, 420, 280), None, img)))
    return out


def test_one_noisy_frame_does_not_flip_a_still_scene(clock):
    scores = [0.8, 0.8, 0.8, 1.3, 0.8, 0.8]
    results = looks(Steady(), clock, [(product(i), s) for i, s in enumerate(scores)])
    assert all(r.ok and not r.moving for r in results)
    assert results[3].score == pytest.approx(0.925)


def test_a_new_product_is_judged_by_itself_once_still(clock):
    steady = Steady()
    looks(steady, clock, [(product(i), 0.5) for i in range(5)])
    first, second = looks(steady, clock, [(product(i, (200, 100)), 1.4) for i in range(2)])
    assert first.moving and first.verbose() == "moving"
    assert not second.moving and not second.ok and second.score == pytest.approx(1.4)


def test_a_scene_that_never_rests_is_judged_all_the_same(clock):
    frames = [(product(0, (20 + 150 * (i % 2), 100)), 1.4) for i in range(20)]
    moving = [r.moving for r in looks(Steady(), clock, frames)]
    assert moving[1] and not moving[-1]


def test_looks_older_than_a_second_are_forgotten(clock):
    steady = Steady()
    looks(steady, clock, [(product(0), 0.4)] * 3)
    clock.now += 5
    assert looks(steady, clock, [(product(0), 1.4)])[0].score == pytest.approx(1.4)


def test_a_lone_patch_just_over_the_limit_is_not_boxed_beside_a_defect():
    heat = np.full((10, 10), 0.5)
    heat[2:4, 2:4], heat[8, 8], heat[8, 1] = 4.0, 1.1, 2.0
    found = InspectResult(heat, (0, 0, 100, 100), None).regions
    assert [r["score"] for r in found] == [4.0, 2.0]
    heat[:] = 0.5
    heat[8, 8] = 1.1                        # the only one: it is what the score says
    assert len(InspectResult(heat, (0, 0, 100, 100), None).regions) == 1


def test_a_broken_picture_in_the_folder_is_left_out(folder, tmp_path, capsys):
    (folder / "양품" / "broken.jpg").write_bytes(b"not a picture")
    check = Inspector(verbose=False)
    check.train(folder, imgsz=SIZE, project=tmp_path / "runs")
    assert check.info["pictures"] == 12
    assert "broken.jpg: could not be read" in capsys.readouterr().err
    assert len(check(folder / "양품")) == len(check(str(folder / "양품" / "*"))) == 12
    assert len(check(folder / "양품", save=True, project=str(tmp_path / "out"))) == 12
    with pytest.raises(FileNotFoundError, match="not a picture"):
        check(folder / "양품" / "broken.jpg")


def test_a_pil_picture_is_looked_at(trained):
    from PIL import Image

    img = product(99, (200, 100))
    assert trained(Image.fromarray(img[:, :, ::-1]))[0].score == trained(img)[0].score


def test_the_command_line_saves_where_it_is_told_and_explains_mistakes(trained, tmp_path, capsys,
                                                                       monkeypatch):
    from easydetect.cli import main

    monkeypatch.chdir(tmp_path)
    imwrite(tmp_path / "a.png", product(1))
    model = f"model={trained.model_path}"
    assert main(["predict", model, "source=a.png", "save=true", "project=out", "name=x"]) == 0
    assert list((tmp_path / "out" / "inspect").rglob("a.*"))
    capsys.readouterr()
    for args in (["predict", model, "source=no.jpg"], ["predict", "model=no.npz", "source=a.png"],
                 ["train", "task=inspect", "data=nowhere"], ["val", model, "data=양품"],
                 ["train", "task=inspect", "data=.", "imgsz=300"]):
        assert main(args) == 1
        assert capsys.readouterr().err.startswith("error: ")
    assert main(["export", model]) == 2


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_the_web_page_reads_and_writes_the_same_file(trained, tmp_path):
    source = Path(__file__).resolve().parents[1] / "site" / "js" / "npz.js"
    module = "data:text/javascript;base64," + base64.b64encode(source.read_bytes()).decode()
    script = f"""
        import fs from "node:fs";
        const {{ read, write }} = await import("{module}");
        const got = await read(new Blob([fs.readFileSync(process.argv[1])]));
        fs.writeFileSync(process.argv[2], Buffer.from(await write(got).arrayBuffer()));"""
    out = tmp_path / "web.npz"
    subprocess.run(["node", "--input-type=module", "-e", script, str(trained.model_path), str(out)],
                   check=True, timeout=60)
    again = Inspector(out, verbose=False)
    assert again.limit == trained.limit and again.shape == trained.shape
    for mine, theirs in zip(again._banks, trained._banks, strict=True):
        assert np.array_equal(mine, theirs.astype(np.float16))
    bad = product(99, (200, 100))
    assert again(bad)[0].score == pytest.approx(trained(bad)[0].score, rel=1e-3)
