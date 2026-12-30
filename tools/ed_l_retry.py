#!/usr/bin/env python3
"""ed-l (640 px) again on the datasets where it scores well below ed-s: three
recipes each, the best on the validation pictures kept, and published only
where it scores above the ed-l on the hub now.

    python tools/ed_l_retry.py                  # the seven below
    python tools/ed_l_retry.py bccd taco        # others
    python tools/ed_l_retry.py --report         # what came out so far

The same command again carries on where it stopped. Runs are in
<root>/retry, the table in <root>/retry/report.md.
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import json
import shutil
import subprocess
import time
from pathlib import Path

import long_run

SETS = ["rf100-cotton-20xz5", "rf100vl-sssod", "rf100vl-urine-analysis1", "rf100-tweeter-posts",
        "rf100-axial-mri", "rf100-gauge-u2lwv", "rf100-gynecology-mri"]
RECIPES = {"again": {"seed": 1}, "backbone kept": {"freeze": "backbone"}, "mixup": {"mixup": 0.3}}
SIZE = 640


def _summary(run: Path) -> dict:
    try:
        return json.loads((run / "summary.json").read_text())
    except (OSError, ValueError):
        return {}


def _run_of(root: Path, key: str, recipe: str) -> Path:
    return root / "retry" / f"{key}-{recipe.replace(' ', '-')}"


def train(root: Path, args, key: str, recipe: str, data: Path) -> None:
    from easydetect import Detector

    run = _run_of(root, key, recipe)
    if (run / "finished").exists():
        return
    resume = (run / "weights" / "last.pt").exists()
    if run.exists() and not resume:
        shutil.rmtree(run)
    epochs, patience = long_run._hub_schedule(key, data)
    Detector("ed-l").train(
        data=str(data), epochs=epochs, imgsz=SIZE, batch=long_run._batch(run, "l"),
        workers=args.workers, project=str(run.parent), name=run.name, resume=resume,
        patience=patience, **RECIPES[recipe])
    (run / "finished").touch()
    (run / "weights" / "last.pt").unlink(missing_ok=True)
    gc.collect()                                    # the next recipe finds the GPU empty


def best_recipe(root: Path, key: str) -> str | None:
    """The one that scored highest on the pictures the epochs were picked on."""
    done = {r: _summary(_run_of(root, key, r)).get("best_map50_95") for r in RECIPES
            if (_run_of(root, key, r) / "finished").exists()}
    done = {r: v for r, v in done.items() if v is not None}
    return max(done, key=done.get) if done else None


def publish(root: Path, key: str, recipe: str, data: Path, scored: Path | None) -> None:
    done = root / "retry" / f"{key}.json"
    if done.exists():
        return
    before = long_run._on_hub()
    stage = root / "retry" / "stage"
    model = f"ed-l-{SIZE}"
    subprocess.run([long_run.PY, "-u", str(long_run.HERE / "hub_publish.py"),
                    "--weights", str(_run_of(root, key, recipe) / "weights" / "best.pt"),
                    "--data", str(data), "--dataset", key, "--size", str(SIZE),
                    "--stage", str(stage), "--beat", model,
                    *(["--score-data", str(scored)] if scored else [])], check=True)
    now = json.loads((stage / key / model / "model.json").read_text())
    score = lambda m: (before.get(f"{key}/{m}") or {}).get("score")  # noqa: E731
    was = score(model)
    done.write_text(json.dumps({
        "recipe": recipe, "ed-s": score(f"ed-s-{SIZE}"), "was": was, "now": now["score"],
        "published": was is None or now["score"] > was}))
    shutil.rmtree(stage / key, ignore_errors=True)


def report(root: Path, keys: list[str]) -> str:
    num = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    lines = ["| dataset | " + " | ".join(f"{r} (val)" for r in RECIPES)
             + " | ed-s | ed-l before | ed-l now | |", "| --- |" + " --- |" * (len(RECIPES) + 4)]
    for key in keys:
        vals = [num(_summary(_run_of(root, key, r)).get("best_map50_95")) for r in RECIPES]
        file = root / "retry" / f"{key}.json"
        got = json.loads(file.read_text()) if file.exists() else {}
        what = "" if not got else "published" if got["published"] else "kept the old one"
        lines.append(f"| {key} | {' | '.join(vals)} | {num(got.get('ed-s'))} | "
                     f"{num(got.get('was'))} | {num(got.get('now'))} | {what} |")
    text = "\n".join(lines) + "\n"
    (root / "retry").mkdir(parents=True, exist_ok=True)
    (root / "retry" / "report.md").write_text(text)
    return text


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("datasets", nargs="*", default=SETS)
    p.add_argument("--root", default="~/longrun")
    p.add_argument("--hub-root", default="~/datasets/hub")
    p.add_argument("--coco", default="~/datasets/coco")
    p.add_argument("--bench-root", default="~/datasets/bench")
    p.add_argument("--openimages", default="~/datasets/openimages")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    root = Path(args.root).expanduser().resolve()
    keys = args.datasets or SETS
    if args.report:
        print(report(root, keys))
        return 0

    (root / "retry").mkdir(parents=True, exist_ok=True)
    say = lambda text: print(f"{time.strftime('%m-%d %H:%M')} {text}", flush=True)  # noqa: E731
    lock = open(root / ".lock", "w")                # alone on the GPU
    fcntl.flock(lock, fcntl.LOCK_EX)
    failed = []
    for key in keys:
        if (root / "retry" / f"{key}.json").exists():
            continue
        try:
            data, scored = long_run._hub_data(args, key)
            for recipe in RECIPES:
                say(f"{key}: {recipe}")
                train(root, args, key, recipe, data)
            recipe = best_recipe(root, key)
            say(f"{key}: scoring '{recipe}'")
            publish(root, key, recipe, data, scored)
        except Exception as exc:  # noqa: BLE001  (one that fails does not stop the rest)
            failed.append(key)
            say(f"{key}: failed: {type(exc).__name__}: {exc}")
        report(root, keys)
    print(report(root, keys))
    say("done" + (f"; failed, the same command tries again: {' '.join(failed)}" if failed else ""))
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
