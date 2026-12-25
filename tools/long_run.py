#!/usr/bin/env python3
# Apache-2.0
"""A week of unattended runs on one GPU machine, one step after another.

    python tools/long_run.py                 # everything; again after a crash or reboot
    python tools/long_run.py --status        # what is done, what failed
    python tools/long_run.py --only coco-n320 bench-n320

Steps (each in a process of its own, its output in ``<root>/logs/<step>.log``):

* ``coco-data``     COCO 2017 downloaded (resuming), unzipped, converted
* ``bench-*``       the fine-tuning benchmarks against YOLO26 (tools/bench_finetune.py)
* ``coco-<v><s>``   the COCO checkpoints fine-tuned at 320 and 640 px
                    (ed-n and ed-s), so a small input does not lose most
                    of what the 640 px weights know
* ``rf100-seed<n>`` (on demand: --only) the 수업용 training on 26 RF100 sets against
                    YOLO26n (tools/rf100.py)
* ``coco-score``    every COCO model, the original and the fine-tuned, as
                    OpenVINO IR at its size (and with 100 queries) scored on all
                    5000 val pictures; YOLO11/YOLO26 ONNX beside them; the IR
                    files gathered in ``<root>/pi-kit-coco`` for the Pi

A finished step leaves ``<root>/state/<step>.done`` and is skipped next time;
a training that stopped half way resumes from its ``last.pt``. A step whose
log stays silent for ``--stall`` seconds is stopped and tried again (three
tries); a failed step does not stop the ones after it, and the failed ones get
another pass at the end. ``<root>/REPORT.md`` is rewritten after every step.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable

COCO_URLS = {
    "train2017.zip": "http://images.cocodataset.org/zips/train2017.zip",
    "val2017.zip": "http://images.cocodataset.org/zips/val2017.zip",
    "annotations_trainval2017.zip":
        "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
}
COCO_TRAIN_PICTURES = 118287
SIZES = (320, 640)
VARIANTS = {"n": 32, "s": 16, "m": 12, "l": 8}   # batch on a 32 GB GPU
COCO_EPOCHS, COCO_PATIENCE = 60, 12


def bench(name: str, *flags: str) -> tuple[str, list[str]]:
    return name, ["bench", name, *flags]


BENCHES = [
    bench("bench-n320", "--ed", "ed-n", "--yolo", "yolo26n.pt", "--imgsz", "320",
          "--epochs", "30", "--batch", "8"),
    bench("bench-n320-class", "--ed", "ed-n", "--yolo", "yolo26n.pt", "--imgsz", "320",
          "--epochs", "30", "--batch", "8", "--queries", "100", "--denoising", "30",
          "--freeze", "backbone"),
    # the lab's classroom preset as it is: 35 epochs, no zoom/crop/colour
    bench("bench-n320-classroom", "--ed", "ed-n", "--yolo", "yolo26n.pt", "--imgsz",
          "320", "--epochs", "35", "--batch", "8", "--queries", "100", "--denoising", "30",
          "--freeze", "backbone", "--no-augment"),
    # the small datasets only, twice the epochs: does a little data want longer?
    bench("bench-n320-class-70ep", "--ed", "ed-n", "--yolo", "yolo26n.pt", "--imgsz",
          "320", "--epochs", "70", "--batch", "8", "--queries", "100", "--denoising", "30",
          "--freeze", "backbone", "--datasets", "signature", "medical-pills"),
    bench("bench-n640", "--ed", "ed-n", "--yolo", "yolo26n.pt", "--imgsz", "640",
          "--epochs", "100", "--batch", "16"),
    bench("bench-s640", "--ed", "ed-s", "--yolo", "yolo26s.pt", "--imgsz", "640",
          "--epochs", "100", "--batch", "16"),
    bench("bench-m640", "--ed", "ed-m", "--yolo", "yolo26m.pt", "--imgsz", "640",
          "--epochs", "100", "--batch", "16"),
]
N320 = ("--ed", "ed-n", "--yolo", "yolo26n.pt", "--imgsz", "320", "--batch", "8")
CLASS = ("--queries", "100", "--denoising", "30", "--freeze", "backbone")
SMALL = ("--datasets", "signature", "medical-pills")   # and 100 african-wildlife pictures
#: the same runs with other seeds: a dataset of 23 val pictures moves a lot
#: from one run to the next, and one run cannot tell a change from luck.
#: "-seedN" runs are summed up with the run of the same name without it.
REPEATS = []
for _seed in (1, 2):
    REPEATS += [
        bench(f"bench-n320-seed{_seed}", *N320, "--epochs", "30", "--seed", str(_seed)),
        bench(f"bench-n320-class-seed{_seed}", *N320, *CLASS, "--epochs", "30",
              "--seed", str(_seed)),
        bench(f"bench-n320-class-70ep-seed{_seed}", *N320, *CLASS, "--epochs", "70", *SMALL,
              "--seed", str(_seed)),
    ]
for _seed in (0, 1, 2):
    REPEATS += [
        # the batch-norm change of 0.7.5 against the way before it
        bench(f"bench-n320-adaptbn-seed{_seed}", *N320, "--epochs", "30", *SMALL,
              "--clean-bn", "adapt", "--seed", str(_seed)),
        bench(f"bench-n320-class-adaptbn-seed{_seed}", *N320, *CLASS, "--epochs", "30", *SMALL,
              "--clean-bn", "adapt", "--seed", str(_seed)),
        # how long a classroom run should be
        bench(f"bench-n320-class-100ep-seed{_seed}", *N320, *CLASS, "--epochs", "100", *SMALL,
              "--seed", str(_seed)),
        bench(f"bench-n320-classroom-70ep-seed{_seed}", *N320, *CLASS, "--epochs", "70", *SMALL,
              "--no-augment", "--seed", str(_seed)),
    ]

#: the classroom runs again, started from the COCO weights fine-tuned at 320
#: with 100 queries instead of the 640 px ones: whether that start is the
#: better default for 수업용 (against bench-n320-classroom-70ep-seed*)
FROM320 = [bench(f"bench-n320-classroom-70ep-from320-seed{_seed}", "--ed",
                 "@coco/ed-nq-320/weights/best.pt", "--label", "ed-n-from320",
                 *N320[2:], *CLASS, "--epochs", "70", *SMALL, "--no-augment",
                 "--seed", str(_seed))
           for _seed in (0, 1, 2)]

#: the 320 start (the steadiest, see ROADMAP.md) with
#: twice the learning rate: whether it closes medical-pills (0.755, YOLO26n 0.770)
FROM320_LR2X = [(name.replace("-from320-", "-from320-lr2x-"),
                 [a.replace("-from320-", "-from320-lr2x-") for a in args]
                 + ["--lr0", "0.00028"]) for name, args in FROM320]

#: the classroom runs with twice the learning rate: with the backbone frozen,
#: the batch rule's 1.4e-4 left some seeds slow to start on medical-pills
#: (0.665 against 0.755; twice the rate: 0.755 on that seed, CPU, 70 epochs)
LR2X = [bench(f"bench-n320-classroom-70ep-lr2x-seed{_seed}", *N320, *CLASS, "--epochs", "70",
              *SMALL, "--no-augment", "--lr0", "0.00028", "--seed", str(_seed))
        for _seed in (0, 1, 2)]

#: classes COCO does not know started from the mean of its class rows instead
#: of from nothing: medical-pills, 3 seeds, CPU: 0.757 / 0.755 / 0.756 against
#: 0.755 / 0.665 / 0.747. Alone, and with twice the learning rate.
MEANROWS = [bench(f"bench-n320-classroom-70ep-meanrows{lr}-seed{_seed}", *N320, *CLASS,
                  "--epochs", "70", *SMALL, "--no-augment", "--new-rows", "mean",
                  *(("--lr0", "0.00028") if lr else ()), "--seed", str(_seed))
            for lr in ("", "-lr2x") for _seed in (0, 1, 2)]

#: DEIM's COCO weights (the same network trained a better way, +0.2 to +0.7 mAP
#: at 640) fine-tuned at Pibo's sizes: ed-s at 320 (the robot's model, 0.381
#: from the original weights), at 288 and 256 (fast enough for Pibo: does one
#: stay above yolo11s' 0.365?), and ed-n at 320 (the lab's 수업용 start);
#: each scored on COCO val with ONNX Runtime, whole and with 2 layers and 50
#: queries, as soon as it is trained (pi-kit-deim/, for timing on the Pi)
DEIM = [("deim-weights", ["deim-weights"], [])]
for _v, _size in (("s", 320), ("s", 288), ("s", 256), ("n", 320)):
    _run = f"ed-{_v}q-{_size}-deim"
    DEIM += [(f"coco-{_v}{_size}-deim", ["coco-train", _v, str(_size), "100",
                                         f"deim/ed-{_v}-deim.pt", "-deim"],
              ["coco-data", "deim-weights"]),
             (f"score-{_v}{_size}-deim", ["score-forms", _run, str(_size)],
              [f"coco-{_v}{_size}-deim"])]
#: ed-s at 320 with all 300 queries
DEIM += [("coco-s320q300-deim", ["coco-train", "s", "320", "", "deim/ed-s-deim.pt", "-deim"],
          ["coco-data", "deim-weights"]),
         ("score-s320q300-deim", ["score-forms", "ed-s-320-deim", "320"],
          ["coco-s320q300-deim"])]

#: the 수업용 training (0.7.11: freeze and new class rows decided by what COCO
#: knows, 800 or 1,000 steps) on 26 Roboflow 100 datasets across seven
#: domains, against YOLO26n: whether the defaults set on three small sets hold
RF100 = [(f"rf100-seed{_seed}", ["rf100", str(_seed)], []) for _seed in (0, 1, 2)]
#: the same against YOLO26s, and both sizes at 640 px with each trainer's defaults
RF100 += [(f"rf100-s-seed{_seed}", ["rf100", str(_seed), "ed-s", "yolo26s.pt", "classroom"], [])
          for _seed in (0, 1, 2)]
RF100 += [(f"rf100-{_v}640-seed{_seed}", ["rf100", str(_seed), f"ed-{_v}", f"yolo26{_v}.pt",
                                           "default"], [])
          for _v in ("n", "s") for _seed in (0, 1, 2)]

#: ed-n at 320 taught by ed-s at 320 (both COCO fine-tunes, 100 queries),
#: and the same epochs without the teacher: what the teaching adds, apart from
#: training longer. Then every candidate for the Pi, scored the way it runs there.
DISTILL_EPOCHS = 24
DISTILL = [("coco-n320-kd", ["coco-distill", "kd"], ["coco-n320-q100", "coco-s320-q100"]),
           ("coco-n320-more", ["coco-distill", "more"], ["coco-n320-q100"]),
           ("speed-n320", ["speed"], ["coco-n320-kd", "coco-n320-more"]),
           ("speed-s320", ["speed-s"], ["coco-s320-q100"])]

#: also trained with 100 decoder queries from the start (what the Pi runs fastest)
QUERY_RUNS = [("n", 320), ("s", 320)]


def plan() -> list[tuple[str, list[str], list[str]]]:
    """(step, what it runs, steps it needs) in the order they run."""
    steps = [("coco-data", ["coco-data"], [])]
    steps += [(name, args, []) for name, args in BENCHES[:4]]
    for v in VARIANTS:
        for size in SIZES:
            steps.append((f"coco-{v}{size}", ["coco-train", v, str(size)], ["coco-data"]))
    for v, size in QUERY_RUNS:
        steps.append((f"coco-{v}{size}-q100", ["coco-train", v, str(size), "100"],
                      ["coco-data"]))
    steps.append(("coco-score", ["coco-score"], ["coco-data"]))
    steps += [(name, args, []) for name, args in REPEATS]
    steps += [(name, args, ["coco-n320-q100"]) for name, args in FROM320]
    steps += DISTILL
    steps += [(name, args, []) for name, args in LR2X]
    steps += [(name, args, []) for name, args in MEANROWS]
    steps += [(name, args, ["coco-n320-q100"]) for name, args in FROM320_LR2X]
    steps += [(name, args, []) for name, args in BENCHES[4:]]
    return steps


#: Open Images (600 classes, 1.74M pictures, CC BY) between COCO and the
#: small models' uses: ed-n and ed-s pretrained on it at 320 px with 100
#: queries, from the COCO 320 checkpoints; then the 수업용 training started
#: from ed-n's (against the COCO start, tools/bench_tricks.py), and ed-s back
#: on COCO at 320 for Pibo, scored as Pibo runs it (against 0.381)
OI_EPOCHS, OI_PATIENCE = 10, 3
OPENIMAGES = [("oi-data", ["oi-data"], [])]
OPENIMAGES += [(f"oi-{_v}320", ["oi-train", _v], ["oi-data"]) for _v in ("n", "s")]
OPENIMAGES += [("bench-oi-n", ["bench-oi", "n"], ["oi-n320"]),
               ("coco-s320-oi", ["coco-train", "s", "320", "100", "oi/ed-sq-320-oi/weights/best.pt",
                                 "-oi"], ["coco-data", "oi-s320"]),
               ("score-s320-oi", ["score-forms", "ed-sq-320-oi", "320", "pi-kit-oi"],
                ["coco-s320-oi"])]

#: Pibo's ed-s taught by ed-l at 640 px (COCO 54.0) while it sees the same
#: pictures shrunk to 320 / 288 / 256 px, from the 320 fine-tune, KD_EPOCHS
#: more; the same epochs at 320 without the teacher as the control; each
#: scored at its size as Pibo runs it (pi-kit-kd), against 0.381 at 320
KD_EPOCHS = 24
PIBO_KD = []
for _size in (320, 288, 256):
    PIBO_KD += [(f"kd-s{_size}", ["coco-kd", str(_size)], ["coco-data", "coco-s320-q100"]),
                (f"score-kd-s{_size}", ["score-forms", f"ed-sq-{_size}-kdl", str(_size),
                                        "pi-kit-kd"], [f"kd-s{_size}"])]
    if _size == 288:
        PIBO_KD += [("more-s320", ["coco-kd", "320", "none"], ["coco-data", "coco-s320-q100"]),
                    ("score-more-s320", ["score-forms", "ed-sq-320-more", "320", "pi-kit-kd"],
                     ["more-s320"])]
#: the same teaching from the DEIM 320 fine-tune (0.390) instead: whether the two add up
PIBO_KD += [("kd-s320-deim", ["coco-kd", "320", "ed-l", "ed-sq-320-deim"],
             ["coco-data", "coco-s320-deim"]),
            ("score-kd-s320-deim", ["score-forms", "ed-sq-320-deim-kdl", "320", "pi-kit-kd"],
             ["kd-s320-deim"])]

#: quantization-aware training (easydetect/qat.py) for Pibo's two models, ed-s
#: at 320 (the default) and the original ed-s at 640 (the accurate choice):
#: every convolution but the stem in 8 bits, ranges at the 99.99th percentile
#: fixed while training, QAT_EPOCHS on COCO at QAT_LR; then the same weights in
#: ONNX Runtime's 8-bit form (pi-kit-kd/<run>-qatp-ortc), the threshold inside
QAT_EPOCHS, QAT_LR = 2, 2e-5
PIBO_KD += [("qatp-coco-s320-q100", ["qat", "ed-sq-320", "320", "0.9999"],
             ["coco-data", "coco-s320-q100"]),
            ("qatp-ort-coco-s320-q100", ["qat-ort", "ed-sq-320", "320"], ["qatp-coco-s320-q100"]),
            ("qatp-ed-s640", ["qat", "ed-s", "640", "0.9999"], ["coco-data"]),
            ("qatp-ort-ed-s640", ["qat-ort", "ed-s", "640"], ["qatp-ed-s640"])]

#: ed-n 320 as easydetect lab sends a classroom model to Pibo (pi-kit-lab):
#: float and ONNX Runtime's 8-bit form, for timing on the Pi
LAB_FORM = [("lab-form-n320", ["lab-form"], ["coco-data"])]

#: easydetect-hub: ed-s at 320 (100 queries, from the COCO 320 start) and 640 on
#: each dataset, then published with its licence (tools/hub_publish.py). Open
#: Images at 320 is the oi-s320 run already made.
#: Smallest first, so most of the hub is up early; a dataset whose download
#: or training fails is tried again at the end and the rest go on. Every step
#: resumes (downloads, unpacking, training from last.pt), so after a power cut
#: the same command carries on: python tools/long_run.py --only 'hub-*'
sys.path.insert(0, str(HERE))
from hub_data import MORE as HUB_MORE  # noqa: E402
from hub_data import RF100_SETS, RF100VL_SETS  # noqa: E402

HUB_ORDER = ["coco", "bccd", "construction-ppe", "taco", "plantdoc", "gwhd",
             *(f"rf100-{_n}" for _n in RF100_SETS),
             "doclaynet", "caltech-camera-traps", "lvis", "openimages",
             # added after the first run (hub_data.py --new fetches them beside it)
             "ap10k", "fashionpedia", "izembek", "fathomnet", *HUB_MORE, *RF100VL_SETS,
             # made, not downloaded: Quick, Draw! drawings several to a canvas
             # (all 345 things, and the classroom's 100)
             "quickdraw-det", "quickdraw-det-100"]
#: a training still improving at its last epochs goes on this much longer, once
HUB_EXTEND = 1.5
#: epochs and patience where the picture count does not decide them
HUB_FIXED = {"openimages": (10, 3), "lvis": (24, 6)}
HUB = [(f"hub-{_k}-{_size}", ["hub", _k, str(_size)],
        {"openimages": ["oi-data"] + (["oi-s320"] if _size == 320 else []),
         "lvis": ["coco-data"], "coco": ["coco-data"],
         "quickdraw-det": ["hub-quickdraw-det-data"],
         "quickdraw-det-100": ["hub-quickdraw-det-100-data"]}.get(_k, []))
       for _k in HUB_ORDER for _size in (320, 640)]
#: a hub dataset made here rather than downloaded, as a step of its own
#: (tools/quickdraw_det.py: its strokes fetched, then its canvases drawn)
HUB_MADE = [("hub-quickdraw-det-data", ["hub-data", "quickdraw-det"], []),
            ("hub-quickdraw-det-100-data", ["hub-data", "quickdraw-det-100"], [])]

#: the hub's mask and keypoint models (tools/hub_tasks.py): the dataset's
#: detector with MobileSAM's decoder fine-tuned on its masks, or with the COCO
#: keypoint network, each published in a folder of its own (-seg, -pose).
#: Only datasets that outline objects or place keypoints have them.
from hub_tasks import POSE as HUB_POSE  # noqa: E402
from hub_tasks import SEG as HUB_SEG  # noqa: E402

HUB_TASKS = [
    *((f"hub-seg-data-{_k}", ["hub-seg-data", _k], [f"hub-{_k}-640"]) for _k in HUB_SEG),
    *((f"hub-seg-train-{_k}", ["hub-seg-train", _k], [f"hub-seg-data-{_k}"]) for _k in HUB_SEG),
    *((f"hub-seg-{_k}-{_size}", ["hub-seg", _k, str(_size)],
       [f"hub-seg-train-{_k}", f"hub-{_k}-{_size}"]) for _k in HUB_SEG for _size in (320, 640)),
    *((f"hub-pose-train-{_k}", ["hub-pose-train", _k], [f"hub-{_k}-640"])
      for _k in HUB_POSE if _k != "coco"),
    *((f"hub-pose-{_k}-{_size}", ["hub-pose", _k, str(_size)],
       [f"hub-{_k}-{_size}"] + ([f"hub-pose-train-{_k}"] if _k != "coco" else []))
      for _k in HUB_POSE for _size in (320, 640)),
]



#: the hub's classifiers (tools/hub_cls.py): a dataset's boxes cut out, or a
#: classification set, published as <key>/ed-s-224-cls; each needs only its
#: data (laid out again if it is not there), not a step of the same run
from hub_cls import ALL as HUB_CLS  # noqa: E402

HUB_CLASSIFY = [(f"hub-cls-{_k}", ["hub-cls", _k], []) for _k in HUB_CLS]
#: ed-l classifiers beside ed-s's, published only where they score higher:
#: Quick, Draw!'s 345 things (ed-s top-1 0.79). Named hubl-cls-*.
HUB_CLS_L = ["quickdraw"]
HUB_CLASSIFY_L = [(f"hubl-cls-{_k}", ["hub-cls", _k, "l"], []) for _k in HUB_CLS_L]

#: ed-l at 640 for GPUs, beside each dataset's ed-s: the datasets with the most
#: pictures (where a larger model gains most), smallest first so they come up
#: early; COCO's is the package's own ed-l. Named hubl-*, apart from hub-*.
HUB_L = ["coco", "construction-ppe", "taco", "pped", "gwhd", "loco", "boxes-on-bees",
         "rf100vl-pig-detection", "rf100-cables-nl42k", "rf100-number-ops",
         "rf100-underwater-objects-5v7p8", "rf100-underwater-pipes-4ng4t", "rf100-bees-jt5in",
         "rf100-coins-1apki", "rf100-uno-deck", "rf100-brain-tumor-m2pbp", "ap10k", "ena24",
         "rf100-paper-parts", "fashionpedia", "rf100-fish-market-ggjso", "everwatch",
         "noaa-psnf", "armbench", "publaynet", "island-conservation", "caltech-camera-traps",
         "fathomnet", "doclaynet",
         # Quick, Draw!'s 345 things, many alike: where ed-s stops at 0.81
         "quickdraw-det",
         # fire, smoke, falls; text in a picture; and the two with the most pictures
         "d-fire", "pyro-sdis", "caucafall", "coco-text", "textocr", "openimages", "izembek"]
#: the data steps an ed-l needs before it
HUB_L_NEEDS = {"openimages": ["oi-data"], "coco": ["coco-data"], "coco-text": ["coco-data"],
               "lvis": ["coco-data"], "quickdraw-det": ["hub-quickdraw-det-data"],
               "quickdraw-det-100": ["hub-quickdraw-det-100-data"]}
#: those, then every other dataset of the hub (tools/ed_l_all.sh fills them in)
HUB_LARGE = [(f"hubl-{_k}-640", ["hub", _k, "640", "l"], HUB_L_NEEDS.get(_k, []))
             for _k in [*HUB_L, *(k for k in HUB_ORDER if k not in HUB_L)]]


def _after_needs(steps: list, extra: list) -> list:
    """``steps`` with each of ``extra`` placed right after the last step it
    needs: a dataset's mask and keypoint models follow its detector, not the
    whole hub (COCO's and TACO's come early; LVIS's after its detector)."""
    out = list(steps)
    for step in extra:
        at = max((i for i, (name, _, _) in enumerate(out) if name in step[2]), default=len(out) - 1)
        out.insert(at + 1, step)
    return out


#: run only when named (--only): set aside for later, not part of a plain run
ON_DEMAND = (RF100 + DEIM + OPENIMAGES + PIBO_KD + LAB_FORM + HUB_MADE
             + _after_needs(HUB, HUB_TASKS)
             + HUB_LARGE + HUB_CLASSIFY + HUB_CLASSIFY_L)


def known_steps() -> list[tuple[str, list[str], list[str]]]:
    return plan() + ON_DEMAND


# ---------------------------------------------------------------- the steps


def step_coco_data(root: Path, args) -> None:
    coco = Path(args.coco).expanduser()
    (coco / "images").mkdir(parents=True, exist_ok=True)
    zips = coco / "zips"
    zips.mkdir(exist_ok=True)
    wants = {"train2017.zip": coco / "images" / "train2017",
             "val2017.zip": coco / "images" / "val2017",
             "annotations_trainval2017.zip": coco / "annotations" / "instances_train2017.json"}
    for name, there in wants.items():
        if there.exists() and (there.is_file() or _count(there) > 1000):
            print(f"{there}: there already", flush=True)
            continue
        free = shutil.disk_usage(coco).free / 2**30
        if free < 45:
            raise SystemExit(f"only {free:.0f} GB free under {coco}; COCO wants about 45 GB "
                             "while it unzips (19 GB after)")
        z = zips / name
        print(f"downloading {name} (resumes where it stopped)", flush=True)
        _run(["wget", "-c", "--progress=dot:giga", "--tries=20", "--waitretry=30",
              "-O", str(z), COCO_URLS[name]])
        dest = coco if name.startswith("annotations") else coco / "images"
        print(f"unzipping {name}", flush=True)
        try:
            _run(["unzip", "-q", "-o", str(z), "-d", str(dest)])
        except subprocess.CalledProcessError:
            z.unlink(missing_ok=True)       # broken: the next try downloads it again
            raise
        z.unlink()                          # 18 GB back
    n = _count(coco / "images" / "train2017")
    if n < COCO_TRAIN_PICTURES:
        raise SystemExit(f"train2017 has {n} pictures, not {COCO_TRAIN_PICTURES}")
    # both splits, every time: an earlier data.yaml may point train at val2017
    _run([PY, str(HERE / "coco2yolo.py"), str(coco), "--splits", "train2017", "val2017"])
    labels = _count(coco / "labels" / "train2017")
    print(f"labels: {labels} train files", flush=True)
    if labels < COCO_TRAIN_PICTURES:
        raise SystemExit("coco2yolo wrote too few train labels")


def step_bench(root: Path, args, name: str, *flags: str) -> None:
    out = root / "bench" / name.removeprefix("bench-")
    # "@coco/..." is a file this run made: under the root, wherever that is
    flags = tuple(str(root / f[1:]) if f.startswith("@") else f for f in flags)
    _run([PY, "-u", str(HERE / "bench_finetune.py"), "--root", str(Path(args.bench_root)
         .expanduser()), "--out", str(out), "--workers", str(args.workers), *flags],
         cwd=root / "bench")


def step_rf100(root: Path, args, seed: str, ed: str = "ed-n", yolo: str = "yolo26n.pt",
               recipe: str = "classroom") -> None:
    data = Path(args.bench_root).expanduser().parent / "rf100"
    size = ed.split("-")[1]
    name = ("rf100" if size == "n" else f"rf100-{size}") if recipe == "classroom" \
        else f"rf100-{size}640"
    _run([PY, "-u", str(HERE / "rf100.py"), "--root", str(data), "--out",
          str(root / "bench" / f"{name}-seed{seed}"), "--seed", seed, "--ed", ed,
          "--yolo", yolo, "--recipe", recipe, "--workers", str(args.workers)],
         cwd=root / "bench")


def step_coco_train(root: Path, args, v: str, size: str, queries: str | None = None,
                    start: str | None = None, tag: str = "") -> None:
    from easydetect import Detector

    coco_yaml = Path(args.coco).expanduser() / "data.yaml"
    # "ed-nq-320", not "ed-n-320-q100": resuming looks for "<name>*" folders
    project = root / "coco"
    name = (f"ed-{v}q-{size}" if queries else f"ed-{v}-{size}") + tag
    run = project / name
    resume = (run / "weights" / "last.pt").exists()
    if run.exists() and not resume:
        shutil.rmtree(run)                  # died before its first epoch: start clean
    # start: a checkpoint under the root (deim/ed-s-deim.pt) instead of the mirror's
    best = Detector(str(root / start) if start else f"ed-{v}").train(
        data=str(coco_yaml), epochs=args.coco_epochs, imgsz=int(size), batch=VARIANTS[v],
        workers=args.workers, project=str(project), name=name, resume=resume,
        patience=COCO_PATIENCE, queries=int(queries) if queries else None)
    print(f"BEST {best}", flush=True)


def step_coco_distill(root: Path, args, kind: str) -> None:
    """ed-nq-320 trained DISTILL_EPOCHS more on COCO, taught by ed-sq-320
    (``kd``) or alone (``more``); everything else the same."""
    from easydetect import Detector
    from easydetect.distill import Distiller

    coco_yaml = Path(args.coco).expanduser() / "data.yaml"
    project = root / "coco"
    name = f"ed-nq-320-{kind}"
    run = project / name
    resume = (run / "weights" / "last.pt").exists()
    if run.exists() and not resume:
        shutil.rmtree(run)
    student = Detector(str(project / "ed-nq-320" / "weights" / "best.pt"))
    extra = {}
    if kind == "kd":
        teacher = Detector(str(project / "ed-sq-320" / "weights" / "best.pt"))
        extra["extra_loss"] = Distiller(teacher, student)
    best = student.train(
        data=str(coco_yaml), epochs=DISTILL_EPOCHS, imgsz=320, batch=VARIANTS["n"],
        workers=args.workers, project=str(project), name=name, resume=resume, patience=0,
        **extra)
    print(f"BEST {best}", flush=True)


def step_coco_kd(root: Path, args, size: str, teacher: str = "ed-l",
                 start: str = "ed-sq-320") -> None:
    """``start`` (a COCO fine-tune under <root>/coco) trained KD_EPOCHS more at
    ``size`` px, taught by ``teacher`` at 640 px on the same pictures
    (``none``: no teacher, at ``size``)."""
    from easydetect import Detector
    from easydetect.distill import Distiller

    coco_yaml = Path(args.coco).expanduser() / "data.yaml"
    project = root / "coco"
    size = int(size)
    base = f"ed-sq-{size}" if start == "ed-sq-320" else start     # ed-sq-320-deim
    name = f"{base}-kdl" if teacher != "none" else f"{base}-more"
    run = project / name
    resume = (run / "weights" / "last.pt").exists()
    if run.exists() and not resume:
        shutil.rmtree(run)
    student = Detector(str(project / start / "weights" / "best.pt"))
    extra, imgsz = {}, size
    if teacher != "none":
        imgsz = 640                                 # what the teacher sees
        extra["extra_loss"] = Distiller(Detector(teacher), student, student_scale=size / 640)
    best = student.train(
        data=str(coco_yaml), epochs=KD_EPOCHS, imgsz=imgsz, batch=VARIANTS["s"],
        workers=args.workers, project=str(project), name=name, resume=resume, patience=0,
        **extra)
    print(f"BEST {best}", flush=True)


#: what each Pi candidate is tried as: (tag, input size, export options, 8-bit too)
N_FORMS = [("", 320, {}, True), ("-l2", 320, {"layers": 2}, False),
           ("-q50", 320, {"queries": 50}, False)]
#: ed-s is already more accurate than Pibo's yolo11s; these trade some of
#: that for speed: smaller inputs, a lighter decoder, 8 bits, and all of them
S_FORMS = [(f"-{size}{tag}", size, extra, True)
           for size in (320, 288, 256)
           for tag, extra in (("", {}), ("-l2q50", {"layers": 2, "queries": 50}))]


def _score_forms(root: Path, args, runs, forms, kit_name: str) -> None:
    """Each run in each form as an .onnx (and 8-bit for ONNX Runtime), scored
    on all of COCO val with ONNX Runtime as Pibo runs it; the folder goes to
    the Pi for timing (``easydetect benchmark model=<folder>/``)."""
    sys.path.insert(0, str(HERE))
    from pi_kit import LOSSLESS_PARTS, ort_int8, score

    from easydetect import Detector
    from easydetect.data.dataset import DetDataset

    coco_yaml = str(Path(args.coco).expanduser() / "data.yaml")
    kit = root / kit_name
    record = kit / "scores.json"
    kit.mkdir(parents=True, exist_ok=True)
    scores = json.loads(record.read_text()) if record.exists() else {}
    calib = DetDataset(coco_yaml, "train", 320, augment=False).files[::400][:300]

    def keep(key, path):
        scores[key] = {"file": f"{key}/{path.name}",
                       **score(path, coco_yaml, None, backend="onnxruntime")}
        record.write_text(json.dumps(scores, indent=2))
        print(f"{key}: {scores[key]}", flush=True)

    for run in runs:
        best = root / "coco" / run / "weights" / "best.pt"
        if not best.exists():
            print(f"{run}: no weights, skipped", flush=True)
            continue
        for tag, size, extra, int8 in forms:
            key = f"{run}{tag}"
            if key not in scores:
                keep(key, Path(Detector(str(best), verbose=False).export(
                    format="onnx", imgsz=size, out_dir=kit / key, verbose=False, **extra)))
            # int8 "fp": the FPN and PAN blocks only (what costs no accuracy)
            tag8 = "-int8fp" if int8 == "fp" else "-int8"
            if int8 and f"{key}{tag8}" not in scores:
                onnx = kit / scores[key]["file"]
                keep(f"{key}{tag8}",
                     ort_int8(onnx, kit / f"{key}{tag8}" / f"{onnx.stem}{tag8}.onnx", calib, size,
                              parts=LOSSLESS_PARTS if int8 == "fp" else None))
    _accuracy_table(kit, scores)
    print((kit / "accuracy.md").read_text(), flush=True)


def step_speed(root: Path, args) -> None:
    """The ed-n candidates: the fine-tune, the taught one, the one trained longer."""
    _score_forms(root, args, ("ed-nq-320", "ed-nq-320-kd", "ed-nq-320-more"),
                 N_FORMS, "pi-kit-speed")


def step_deim_weights(root: Path, args) -> None:
    """DEIM's COCO checkpoints for n and s, converted (needs pip install gdown)."""
    for v in ("n", "s"):
        out = root / "deim" / f"ed-{v}-deim.pt"
        if not out.exists():
            _run([PY, "-u", str(HERE / "convert_upstream.py"), "--size", v, "--source", "deim",
                  "--out", str(out)], cwd=root)


def step_score_forms(root: Path, args, run: str, size: str, kit: str = "pi-kit-deim") -> None:
    """One COCO fine-tune at its own size, whole (and its FPN and PAN in 8 bits)
    and with 2 layers and 50 queries."""
    size = int(size)
    _score_forms(root, args, (run,), [("", size, {}, "fp"),
                                      ("-l2q50", size, {"layers": 2, "queries": 50}, False)],
                 kit)


def _keep_score(kit: Path, key: str, onnx: Path, coco_yaml: str) -> None:
    """``onnx`` scored as Pibo runs it, recorded in <kit>/scores.json."""
    sys.path.insert(0, str(HERE))
    from pi_kit import score

    record = kit / "scores.json"
    scores = json.loads(record.read_text()) if record.exists() else {}
    scores[key] = {"file": str(onnx.relative_to(kit)),
                   **score(onnx, coco_yaml, None, backend="onnxruntime")}
    record.write_text(json.dumps(scores, indent=2))
    print(f"{key}: {scores[key]}", flush=True)
    _accuracy_table(kit, scores)


def _accuracy_table(kit: Path, scores: dict) -> None:
    """<kit>/accuracy.md from scores.json: COCO mAP50-95 as the original
    authors score it (the 300 best query x class pairs)."""
    lines = ["| model | COCO mAP50-95 | file |", "| --- | --- | --- |"]
    lines += [f"| {k} | {v['map_official']:.3f} | {v['file']} |"
              for k, v in scores.items() if "map_official" in v]
    (kit / "accuracy.md").write_text("\n".join(lines) + "\n")


def step_qat(root: Path, args, run: str, size: str, percentile: str = "") -> None:
    """<root>/coco/<run> in 8 bits: ranges from COCO pictures (the full range,
    or ``percentile`` of it, then fixed), QAT_EPOCHS of quantization-aware
    training, the QDQ .onnx scored before and after."""
    import random

    import cv2
    import torch

    from easydetect import Detector
    from easydetect.data.dataset import DetDataset
    from easydetect.qat import calibrate, export_qat_onnx, prepare_qat, quant_convs

    size = int(size)
    pct = float(percentile) if percentile else None
    tag = "-qatp" if pct else "-qat"
    coco_yaml = str(Path(args.coco).expanduser() / "data.yaml")
    mirror = not (root / "coco" / run).exists()       # "ed-s": the original weights
    base = f"{run}q-{size}" if mirror else run          # ed-sq-640
    project, name, kit = root / "coco", f"{base}{tag}", root / "pi-kit-kd"
    resume = (project / name / "weights" / "last.pt").exists()
    model = Detector(run if mirror else str(project / run / "weights" / "best.pt"))
    if mirror:
        model._ensure_net().trim(queries=100)
    prepare_qat(model._ensure_net())
    if pct:
        for c in quant_convs(model.net):           # the ranges stay where calibration put them
            c.observing = False
    if not resume:
        if (project / name).exists():
            shutil.rmtree(project / name)
        files = DetDataset(coco_yaml, "train", size, augment=False).files
        random.Random(0).shuffle(files)

        def batches(n=32, b=16):
            for i in range(n):
                chunk = files[i * b:(i + 1) * b]
                if not chunk:
                    return
                yield torch.stack([torch.from_numpy(
                    cv2.resize(cv2.imread(str(f)), (size, size))[:, :, ::-1].copy())
                    .permute(2, 0, 1).float().div(255) for f in chunk])

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.net.to(device)
        calibrate(model.net, batches(), device=device, percentile=pct)
        model.net.cpu()
        cal = f"{base}-q8cal" + ("p" if pct else "")
        onnx = export_qat_onnx(model.net, model.names, size, kit / cal / f"{cal}.onnx")
        _keep_score(kit, cal, onnx, coco_yaml)
    best = model.train(data=coco_yaml, epochs=QAT_EPOCHS, imgsz=size, batch=VARIANTS["s"],
                       lr0=QAT_LR, workers=args.workers, project=str(project), name=name,
                       resume=resume, patience=0, queries=100 if mirror else None)
    trained = Detector(str(best))
    trained._ensure_net()
    for c in quant_convs(trained.net):
        c.observing = not pct
    onnx = export_qat_onnx(trained.net, trained.names, size, kit / name / f"{name}.onnx")
    _keep_score(kit, name, onnx, coco_yaml)
    # the same weights through ONNX Runtime's own quantizer: the form a Pi 4
    # runs fast (the QDQ file above is as accurate but slower there)
    plain = export_qat_onnx(trained.net, trained.names, size,
                            kit / f"{name}-float" / f"{name}-float.onnx", quantized=False)
    _ort_form(kit, name, plain, coco_yaml, size)


def _ort_form(kit: Path, name: str, plain: Path, coco_yaml: str, size: int) -> None:
    """``plain`` through ONNX Runtime's quantizer: the convolutions only (the
    decoder's matrix products in 8 bits lose most of the accuracy), the stem in
    float, ranges at the 99.99th percentile; scored as <name>-ortc."""
    sys.path.insert(0, str(HERE))
    from pi_kit import ort_int8

    from easydetect.data.dataset import DetDataset

    calib = DetDataset(coco_yaml, "train", size, augment=False).files[::900][:128]
    ort = ort_int8(plain, kit / f"{name}-ortc" / f"{name}-ortc.onnx", calib, size,
                   parts=("",), percentile=0.9999, skip=("stem",))
    _keep_score(kit, f"{name}-ortc", ort, coco_yaml)
    # the threshold Pibo should use with it, inside the file (easydetect.conf)
    from pibo_conf import pick

    from easydetect.exporter import embed_metadata

    conf, _ = pick(ort, coco_yaml)
    embed_metadata(ort, {"easydetect.conf": f"{conf:.2f}"})
    print(f"{name}-ortc: easydetect.conf = {conf:.2f}", flush=True)


def step_qat_ort(root: Path, args, run: str, size: str) -> None:
    """The ONNX Runtime form of <run>-qatp's trained weights (no training)."""
    from easydetect import Detector
    from easydetect.qat import export_qat_onnx

    size = int(size)
    coco_yaml = str(Path(args.coco).expanduser() / "data.yaml")
    base = run if (root / "coco" / run).exists() else f"{run}q-{size}"
    kit, name = root / "pi-kit-kd", f"{base}-qatp"
    trained = Detector(str(root / "coco" / name / "weights" / "best.pt"))
    trained._ensure_net()
    plain = export_qat_onnx(trained.net, trained.names, size,
                            kit / f"{name}-float" / f"{name}-float.onnx", quantized=False)
    _ort_form(kit, name, plain, coco_yaml, size)


def step_hub_qat(root: Path, args, key: str, size: str = "320") -> None:
    """The hub's 8-bit model of ``key`` made again the way Pibo's is: the
    float weights trained a little more with every convolution but the stem
    rounded to 8 bits (ranges at the 99.99th percentile, fixed), about 1,000
    steps at QAT_LR, then ONNX Runtime's 8-bit form of them. Published (the
    float model unchanged) only when it scores above the 8-bit model there now."""
    import math
    import random

    import cv2
    import torch

    from easydetect import Detector
    from easydetect.data.dataset import DetDataset
    from easydetect.qat import calibrate, export_qat_onnx, prepare_qat, quant_convs

    sys.path.insert(0, str(HERE))
    from pi_kit import ort_int8, score

    size = int(size)
    train, scored = _hub_data(args, key)
    float_best = root / "hub" / f"{key}-s{size}" / "weights" / "best.pt"
    project, name = root / "hub", f"{key}-s{size}-qatp"
    out = project / name
    resume = (out / "weights" / "last.pt").exists()
    model = Detector(str(float_best))
    prepare_qat(model._ensure_net())
    for c in quant_convs(model.net):               # ranges stay where calibration puts them
        c.observing = False
    files = DetDataset(str(train), "train", size, augment=False).files
    if not resume:
        if out.exists():
            shutil.rmtree(out)
        picked = files[:]
        random.Random(0).shuffle(picked)

        def batches(n=32, b=16):
            for i in range(n):
                chunk = [f for f in picked[i * b:(i + 1) * b] if cv2.imread(str(f)) is not None]
                if not chunk:
                    return
                yield torch.stack([torch.from_numpy(
                    cv2.resize(cv2.imread(str(f)), (size, size))[:, :, ::-1].copy())
                    .permute(2, 0, 1).float().div(255) for f in chunk])

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.net.to(device)
        calibrate(model.net, batches(), device=device, percentile=0.9999)
        model.net.cpu()
    batch = VARIANTS["s"]
    epochs = min(30, max(QAT_EPOCHS, math.ceil(1000 * batch / max(len(files), 1))))
    best = model.train(data=str(train), epochs=epochs, imgsz=size, batch=batch, lr0=QAT_LR,
                       workers=args.workers, project=str(project), name=name, resume=resume,
                       patience=0)
    trained = Detector(str(best))
    trained._ensure_net()
    for c in quant_convs(trained.net):
        c.observing = False
    plain = export_qat_onnx(trained.net, trained.names, size, out / f"{name}-float.onnx",
                            quantized=False)
    calib = files[:: max(1, len(files) // 100)][:100]
    int8 = ort_int8(plain, out / f"{name}-int8.onnx", calib, size, parts=("",),
                    percentile=0.9999, skip=("stem",))
    new = score(int8, str(scored or train), None, backend="onnxruntime")["map_official"]
    from huggingface_hub import hf_hub_download

    index = json.loads(Path(hf_hub_download("leeyunjai/easydetect-hub", "index.json",
                                            force_download=True)).read_text())
    now = index.get(f"{key}/ed-s-{size}", {}).get("score_int8")
    print(f"{key}: 8-bit {now} now, {new:.4f} after QAT", flush=True)
    if now is not None and new <= now:
        print(f"{key}: no better; left as it is", flush=True)
        return
    _run([PY, "-u", str(HERE / "hub_publish.py"), "--weights", str(float_best), "--data",
          str(train), "--dataset", key, "--size", str(size), "--stage", str(root / "hub-stage"),
          "--int8", str(int8), *(["--score-data", str(scored)] if scored else [])])


def step_lab_form(root: Path, args) -> None:
    """ed-n 320 with 100 queries, the classroom start, as a float .onnx and in
    the 8-bit form easydetect lab sends to Pibo (convolutions only, stem float)."""
    from easydetect import Detector

    coco_yaml = str(Path(args.coco).expanduser() / "data.yaml")
    kit = root / "pi-kit-lab"
    best = root / "coco" / "ed-nq-320" / "weights" / "best.pt"
    weights = str(best) if best.exists() else "ed-n-320"
    plain = Path(Detector(weights, verbose=False).export(
        format="onnx", imgsz=320, out_dir=kit / "ed-n-320", verbose=False))
    _keep_score(kit, "ed-n-320", plain, coco_yaml)
    _ort_form(kit, "ed-n-320", plain, coco_yaml, 320)


#: hub datasets too big to share the GPU with another training
HUB_HEAVY = ("doclaynet", "caltech-camera-traps", "lvis", "openimages", "izembek", "fathomnet",
             "armbench", "noaa-psnf",
             "channel-islands", "island-conservation", "publaynet")

#: classifiers that train alone: the most pictures
HUB_CLS_HEAVY = ("coco", "quickdraw", "quickdraw-100", "openimages")
#: classifiers trained longer than the rule by picture count
HUB_CLS_EPOCHS = {"quickdraw": 15, "quickdraw-100": 15}


#: boxes a picture above which a dataset trains alone (it needs far more memory)
HUB_DENSE = 40
_density: dict = {}


def _dense(key: str, args) -> bool:
    if key in ("construction-ppe", "openimages", "coco"):
        return False
    if key not in _density:
        from hub_data import boxes_per_picture

        _density[key] = boxes_per_picture(key, Path(args.hub_root).expanduser())
    return _density[key] > HUB_DENSE


def _light(what: list[str], args=None) -> bool:
    """A step that may train beside another: a hub dataset neither big nor
    crowded with boxes, or a hub classifier (crops at most PER_CLASS a class)
    but the ones with the most pictures."""
    if what[0] == "hub-cls":
        return what[1] not in HUB_CLS_HEAVY
    return (what[0] == "hub" and what[1] not in HUB_HEAVY
            and not (args is not None and _dense(what[1], args)))


def _data_on_its_way(what: list[str], args) -> bool:
    """A hub step whose dataset is not laid out yet while a prefetch runs (it
    will get to it), or that another process is laying out right now."""
    if what[0] != "hub" or what[1] in ("construction-ppe", "openimages", "coco"):
        return False
    from hub_data import is_busy, is_ready, prefetch_running

    root = Path(args.hub_root).expanduser()
    return not is_ready(what[1], root) and (prefetch_running(root) or is_busy(what[1], root))


def _hub_data(args, key: str) -> tuple[Path, Path | None]:
    """(data.yaml to train on, data.yaml to score on when not the same)"""
    if key == "openimages":
        return Path(args.openimages).expanduser() / "data.yaml", None
    if key == "construction-ppe":
        from bench_finetune import fetch

        return fetch(key, Path(args.bench_root).expanduser()), None
    from hub_data import prepare

    return prepare(key, Path(args.hub_root).expanduser(), Path(args.coco).expanduser())


def _hub_schedule(key: str, train: Path) -> tuple[int, int]:
    """(epochs, patience): long for a small dataset, shorter as it grows."""
    if key in HUB_FIXED:
        return HUB_FIXED[key]
    from easydetect.data.dataset import DetDataset

    n = len(DetDataset(str(train), "train", 64, augment=False))
    return (100, 20) if n < 5000 else (50, 10) if n < 20000 else (30, 6)


def _on_hub() -> dict:
    """What easydetect-hub lists now: ``{"<dataset>/<model>": facts}``."""
    import urllib.request

    from hub_publish import REPO

    url = f"https://huggingface.co/{REPO}/resolve/main/index.json"
    for wait in (5, 20, 60, 180, 0):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.loads(r.read())
        except OSError:
            if not wait:
                raise
            time.sleep(wait)
    return {}


def ed_l_steps(root: Path, order: str, look: bool = False) -> list[str]:
    """The ed-l steps of the datasets with no ed-l on the hub, by picture count:
    ``small`` first or ``big`` first, so that two machines meet in the middle.
    ``small`` leaves out the two biggest, which would take it days. One trained
    here before but kept off the hub for its score is published as it is.
    ``look``: only what they are, nothing marked."""
    listed, state = _on_hub(), root / "state"
    state.mkdir(parents=True, exist_ok=True)
    left = []
    for key in HUB_ORDER:
        done = state / f"hubl-{key}-640.done"
        if f"{key}/ed-l-640" in listed:
            if not look:
                done.touch()
            continue
        run = root / "hub" / f"{key}-l640"
        if done.exists() and not look:
            if (run / "weights" / "best.pt").exists():
                (run / "finished").touch()
            done.unlink()
        if order == "small" and key in ("openimages", "izembek"):
            continue
        facts = listed.get(f"{key}/ed-s-640", {})
        left.append(((facts.get("pictures") or {}).get("train") or 0, key))
    left.sort(reverse=order == "big")
    out = []
    for _, key in left:
        out += [n for n in HUB_L_NEEDS.get(key, []) if n not in out] + [f"hubl-{key}-640"]
    return out


def _batch(run: Path, variant: str) -> int:
    """Pictures a step: what fits a 32 GB GPU, three quarters of it on 24 GB, and
    half of what it was when this run has been out of memory (step_hub)."""
    if (run.parent / f"{run.name}.batch").exists():
        return int((run.parent / f"{run.name}.batch").read_text())
    import torch

    most = VARIANTS.get(variant, 8)
    if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 28e9:
        return max(most * 3 // 4, 1)
    return most


def step_hub(root: Path, args, key: str, size: str, variant: str = "s") -> None:
    """ed-s (or ``variant``: "l" for ed-l) on one dataset at one size, then into
    easydetect-hub with its licence."""
    import torch

    from easydetect import Detector, downloads

    size = int(size)
    if variant != "s" and f"{key}/ed-{variant}-{size}" in _on_hub():
        print(f"{key}/ed-{variant}-{size}: on the hub already (another machine's)", flush=True)
        return
    if key == "coco":                     # trained already: the package's and Pibo's
        coco_yaml = Path(args.coco).expanduser() / "data.yaml"
        if variant != "s":
            weights, int8 = downloads.download_checkpoint(f"ed-{variant}"), None
        elif size == 640:
            weights, int8 = downloads.download_checkpoint("ed-s"), None
        else:
            weights = root / "coco" / "ed-sq-320" / "weights" / "best.pt"
            int8 = root / "pi-kit-kd" / "ed-sq-320-qatp-ortc" / "ed-sq-320-qatp-ortc.onnx"
        _run([PY, "-u", str(HERE / "hub_publish.py"), "--weights", str(weights),
              "--data", str(coco_yaml), "--dataset", "coco", "--size", str(size),
              "--stage", str(root / "hub-stage"),
              *(["--int8", str(int8)] if int8 and int8.exists() else [])])
        return
    train, scored = _hub_data(args, key)
    best = root / "oi" / "ed-sq-320-oi" / "weights" / "best.pt"
    if (key, size) != ("openimages", 320) or not best.exists():
        project, name = root / "hub", f"{key}-{variant}{size}"
        run = project / name
        best = run / "weights" / "best.pt"
    if (key, size) != ("openimages", 320) and (run / "finished").exists() and best.exists():
        print(f"{name}: trained already; only its publishing is left", flush=True)
    elif (key, size) != ("openimages", 320) or not best.exists():
        epochs, patience = _hub_schedule(key, train)
        resume = (run / "weights" / "last.pt").exists()
        if run.exists() and not resume:
            shutil.rmtree(run)
        queries = 100 if size <= 320 else None
        start = (downloads.download_sized_checkpoint(f"ed-{variant}", size, queries)
                 or f"ed-{variant}")
        batch = _batch(run, variant)
        try:
            best = Path(Detector(str(start)).train(
                data=str(train), epochs=epochs, imgsz=size, batch=batch,
                workers=args.workers, project=str(project), name=name, resume=resume,
                patience=patience, queries=queries))
        except torch.cuda.OutOfMemoryError:
            if batch > 1:                       # from the start, so its learning rate fits
                (project / f"{name}.batch").write_text(str(batch // 2))
                shutil.rmtree(run, ignore_errors=True)
                print(f"{name}: out of memory at batch {batch}; next try {batch // 2}", flush=True)
            raise
        # still improving when the schedule ran out (the best in its last tenth,
        # no early stop): once more, half as long again; best.pt only improves
        done = json.loads((run / "summary.json").read_text()) \
            if (run / "summary.json").exists() else {}
        last_best = done.get("best_epoch") or 0
        if (not done.get("stopped_early") and last_best >= 0.9 * epochs
                and (done.get("epochs_run") or 0) <= epochs):
            more = round(epochs * HUB_EXTEND)
            print(f"{name}: best at epoch {last_best} of {epochs}, still improving; "
                  f"on to {more}", flush=True)
            best = Path(Detector(str(start)).train(
                data=str(train), epochs=more, imgsz=size, batch=batch,
                workers=args.workers, project=str(project), name=name, resume=True,
                patience=patience, queries=queries))
        (run / "finished").touch()          # a publishing that fails is tried again by itself
    _run([PY, "-u", str(HERE / "hub_publish.py"), "--weights", str(best), "--data", str(train),
          "--dataset", key, "--size", str(size), "--stage", str(root / "hub-stage"),
          *(["--score-data", str(scored)] if scored else [])])
    if variant != "s":          # best.pt stays; what only a resume or the upload needed goes (1 GB)
        (run / "weights" / "last.pt").unlink(missing_ok=True)
        shutil.rmtree(root / "hub-stage" / key / f"ed-{variant}-{size}", ignore_errors=True)


def _hub_weights(root: Path, args, key: str, size: int) -> tuple[Path, Path, Path | None]:
    """(best.pt, data.yaml, 8-bit .onnx made already) the hub's detector of
    ``key`` at ``size`` was published from."""
    from easydetect import downloads

    if key == "coco":
        coco_yaml = Path(args.coco).expanduser() / "data.yaml"
        if size == 640:
            return downloads.download_checkpoint("ed-s"), coco_yaml, None
        int8 = root / "pi-kit-kd" / "ed-sq-320-qatp-ortc" / "ed-sq-320-qatp-ortc.onnx"
        return (root / "coco" / "ed-sq-320" / "weights" / "best.pt", coco_yaml,
                int8 if int8.exists() else None)
    train, _ = _hub_data(args, key)
    return root / "hub" / f"{key}-s{size}" / "weights" / "best.pt", train, None


def step_hub_data(root: Path, args, key: str) -> None:
    """A hub dataset laid out (made, for one made here), nothing trained."""
    print(_hub_data(args, key)[0], flush=True)


def step_hub_seg_data(root: Path, args, key: str) -> None:
    _run([PY, "-u", str(HERE / "hub_tasks.py"), "seg-data", key,
          "--root", args.hub_root, "--coco", args.coco])


def step_hub_seg_train(root: Path, args, key: str) -> None:
    _run([PY, "-u", str(HERE / "hub_tasks.py"), "seg-train", key,
          "--root", args.hub_root, "--coco", args.coco])


def step_hub_cls(root: Path, args, key: str, variant: str = "s") -> None:
    """A classifier of ``key``'s objects (its boxes cut out; MNIST as it is),
    ed-s at 224 px, published as <key>/ed-s-224-cls; ``variant`` "l": ed-l's
    backbone, as <key>/ed-l-224-cls, only if it scores above ed-s's."""
    from hub_cls import IDX_SETS, NATIVE, NO_FLIP, crops, native

    from easydetect import Classifier
    from easydetect.classify import scan_folder

    hub_root = Path(args.hub_root).expanduser()
    if key in IDX_SETS or key in NATIVE:
        data = native(key, hub_root / key)
    else:
        detect = (Path(args.coco).expanduser() / "data.yaml" if key == "coco"
                  else _hub_data(args, key)[0])
        data = crops(detect, hub_root / f"{key}-cls", workers=args.workers)
    run = root / "hub" / (f"{key}-cls" if variant == "s" else f"{key}-cls-{variant}")
    if not (run / "finished").exists():
        pictures = len(scan_folder(data)[1]["train"])
        epochs = HUB_CLS_EPOCHS.get(key) or (5 if pictures > 5_000_000
                                             else 10 if pictures > 20000 else 40)
        Classifier(f"ed-{variant}").train(data, epochs=epochs, imgsz=224, batch=128, patience=8,
                                 project=run.parent, name=run.name, workers=args.workers,
                                 fliplr=0.0 if key in NO_FLIP else 0.5,
                                 resume=(run / "last.pt").exists())
        (run / "finished").touch()
    _run([PY, "-u", str(HERE / "hub_publish.py"), "--weights", str(run / "best.pt"),
          "--data", str(data), "--dataset", key, "--size", "224", "--task", "classify",
          "--stage", str(root / "hub-stage"),
          *(["--beat", "ed-s-224"] if variant != "s" else [])])


def step_hub_task(root: Path, args, task: str, key: str, size: str) -> None:
    """The hub's detector of ``key`` at ``size`` with its mask decoder or
    keypoint network beside it, published as <key>/ed-s-<size>-seg / -pose."""
    from easydetect import downloads

    size = int(size)
    weights, data, int8 = _hub_weights(root, args, key, size)
    if task == "segment":
        seg = Path(args.hub_root).expanduser() / f"{key}-seg"
        extra = ["--head", str(seg / "run" / "decoder.onnx"), "--truth", str(seg / "val.json")]
    elif key == "coco":                    # COCO's keypoint network, trained already
        extra = ["--head", str(downloads.download_pose("s")), "--coco", args.coco]
    else:                                  # the one hub-pose-train made, scored on its data
        from hub_data import pose_yaml

        data_yaml = pose_yaml(key, Path(args.hub_root).expanduser())
        extra = ["--head", str(root / "hub" / f"{key}-pose" / "pose.onnx"),
                 "--pose-data", str(data_yaml)]
    _run([PY, "-u", str(HERE / "hub_publish.py"), "--weights", str(weights), "--data", str(data),
          "--dataset", key, "--size", str(size), "--stage", str(root / "hub-stage"),
          "--task", task, *extra, *(["--int8", str(int8)] if int8 else [])])


#: the keypoint networks trained for the hub: (epochs, batch)
HUB_POSE_TRAIN = (120, 128)


def step_hub_pose_train(root: Path, args, key: str) -> None:
    """A keypoint network on ``key``'s own keypoints (AP-10K's animals, pigs), from
    ed-s's backbone, with the dataset's keypoint names, flip pairs, skeleton
    and OKS sigmas inside: ``<root>/hub/<key>-pose/pose.onnx``."""
    import math

    import yaml
    from hub_data import pose_yaml

    from easydetect.data.keypoints import KeypointDataset
    from easydetect.pose import KeypointSpec
    from easydetect.pose_trainer import train_keypoints

    data = pose_yaml(key, Path(args.hub_root).expanduser())
    cfg = yaml.safe_load(data.read_text())
    names = cfg["names"]
    spec = KeypointSpec(cfg["kpt_names"] or [f"kp{i}" for i in range(cfg["kpt_shape"][0])],
                        cfg["flip_idx"], cfg["skeleton"], cfg.get("oks_sigmas"),
                        sorted(int(k) for k in (names if isinstance(names, dict)
                                                else range(len(names)))))
    train_ds = KeypointDataset.from_yolo(data, "train", augment=True, spec=spec)
    val_ds = KeypointDataset.from_yolo(data, "val", augment=False, spec=spec)
    out = root / "hub" / f"{key}-pose"
    epochs, batch = HUB_POSE_TRAIN
    onnx = train_keypoints(train_ds, val_ds, out, size="s", init="ed-s", epochs=epochs,
                           batch=batch, lr=1e-3 * math.sqrt(batch / 64), warmup=200,
                           workers=args.workers, val_every=10,
                           resume=(out / "last.pt").exists(), log=lambda m: print(m, flush=True))
    if onnx is None:
        raise RuntimeError(f"{key}: the keypoint network did not finish")
    shutil.copyfile(onnx, out / "pose.onnx")


def step_oi_data(root: Path, args) -> None:
    """Open Images' boxes and pictures, as tools/openimages2yolo.py makes them;
    one at a time, so the step waits for a download started beside the training."""
    out = Path(args.openimages).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    with open(out / ".lock", "w") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                print(f"{time.strftime('%m-%d %H:%M')} still downloading", flush=True)
                time.sleep(600)
        _run([PY, "-u", str(HERE / "openimages2yolo.py"), "--out", args.openimages])


def step_oi_train(root: Path, args, v: str) -> None:
    """ed-<v> on Open Images at 320 px, 100 queries, from the COCO 320 checkpoint."""
    from easydetect import Detector, downloads

    project, name = root / "oi", f"ed-{v}q-320-oi"
    run = project / name
    resume = (run / "weights" / "last.pt").exists()
    if run.exists() and not resume:
        shutil.rmtree(run)                  # died before its first epoch: start clean
    start = downloads.download_sized_checkpoint(f"ed-{v}", 320, 100)
    best = Detector(str(start)).train(
        data=str(Path(args.openimages).expanduser() / "data.yaml"), epochs=OI_EPOCHS,
        imgsz=320, batch=VARIANTS[v], workers=args.workers, project=str(project), name=name,
        resume=resume, patience=OI_PATIENCE, queries=100)
    print(f"BEST {best}", flush=True)


def step_bench_oi(root: Path, args, v: str) -> None:
    """The 수업용 training from the Open Images checkpoint, beside the COCO one."""
    _run([PY, "-u", str(HERE / "bench_tricks.py"), "--root", args.bench_root,
          "--out", str(root / "bench" / "tricks-oi"), "--variants", "vfl",
          "--start", str(root / "oi" / f"ed-{v}q-320-oi" / "weights" / "best.pt"),
          "--workers", str(args.workers)])


def step_speed_s(root: Path, args) -> None:
    """ed-s made fast: 320 / 288 / 256 px, whole or with 2 layers and 50 queries,
    float and 8-bit — 12 files, each with its COCO score."""
    _score_forms(root, args, ("ed-sq-320",), S_FORMS, "pi-kit-s")


def step_coco_score(root: Path, args) -> None:
    sys.path.insert(0, str(HERE))
    from pi_kit import score

    from easydetect import Detector

    coco_yaml = str(Path(args.coco).expanduser() / "data.yaml")
    kit, record = root / "pi-kit-coco", root / "coco" / "scores.json"
    kit.mkdir(parents=True, exist_ok=True)
    scores = json.loads(record.read_text()) if record.exists() else {}

    models = []                                     # (label, weights, size)
    for v in VARIANTS:
        for size in SIZES:
            models.append((f"ed-{v} (640 px weights) at {size}", f"ed-{v}", size))
            best = root / "coco" / f"ed-{v}-{size}" / "weights" / "best.pt"
            if best.exists():
                models.append((f"ed-{v} fine-tuned at {size}", str(best), size))
            best = root / "coco" / f"ed-{v}q-{size}" / "weights" / "best.pt"
            if best.exists():   # trained with 100 queries: it runs with 100 already
                models.append((f"ed-{v} fine-tuned at {size} with 100 queries", str(best),
                               size))
    for label, weights, size in models:
        for queries in ((None,) if "with 100 queries" in label else (None, 100)):
            key = label + (", 100 queries" if queries else "")
            if key in scores:
                continue
            tag = (f"ed-{weights[-1]}-coco{size}" if weights.startswith("ed-")
                   else f"{Path(weights).parents[1].name}-ft") + (f"-q{queries}" if queries else "")
            xml = Path(Detector(weights, verbose=False).export(
                format="openvino", imgsz=size, queries=queries, out_dir=kit / tag,
                verbose=False))
            xml.with_suffix(".onnx").unlink(missing_ok=True)
            scores[key] = {"file": f"{tag}/{xml.name}", **score(xml, coco_yaml, None)}
            record.write_text(json.dumps(scores, indent=2))
            print(f"{key}: {scores[key]}", flush=True)

    # YOLO beside them, exported by Ultralytics at each size, scored the same way
    if shutil.which("yolo"):
        from compare_yolo import Yolo, evaluate

        ds, truth = _truth(coco_yaml)
        work = root / "yolo"
        work.mkdir(exist_ok=True)
        for net in ("yolo11n", "yolo11s", "yolo26n", "yolo26s"):
            for size in SIZES:
                key = f"{net} at {size}"
                if key in scores:
                    continue
                onnx = work / f"{net}-{size}.onnx"
                if not onnx.exists():
                    _run(["yolo", "export", f"model={net}.pt", "format=onnx", f"imgsz={size}"],
                         cwd=work, timeout=900)
                    (work / f"{net}.onnx").rename(onnx)
                m50, m, ms = evaluate(key, Yolo(str(onnx), "CPU", size), ds.files, truth, ds.nc)
                scores[key] = {"map50": round(m50, 4), "map": round(m, 4), "ms_here": round(ms, 1)}
                record.write_text(json.dumps(scores, indent=2))
                print(f"{key}: {scores[key]}", flush=True)
    pibo = root / "yolo11s.onnx"                     # the Pibo's own, if copied here
    if pibo.exists() and "Pibo's yolo11s.onnx" not in scores:
        from compare_yolo import Yolo, evaluate

        ds, truth = _truth(coco_yaml)
        runner = Yolo(str(pibo), "CPU", 320)
        m50, m, ms = evaluate("pibo", runner, ds.files, truth, ds.nc)
        scores["Pibo's yolo11s.onnx"] = {"map50": round(m50, 4), "map": round(m, 4),
                                         "ms_here": round(ms, 1), "size": runner.size}
        record.write_text(json.dumps(scores, indent=2))


def _truth(data_yaml):
    import numpy as np

    from easydetect.data.dataset import DetDataset

    ds = DetDataset(data_yaml, "val", 64, augment=False)
    truth = []
    for f in ds.files:
        lab = ds._load_labels(f)
        cx, cy, bw, bh = lab[:, 1], lab[:, 2], lab[:, 3], lab[:, 4]
        truth.append((np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1),
                      lab[:, 0].astype(int)))
    return ds, truth


# ---------------------------------------------------------------- running them


def _count(folder: Path) -> int:
    return sum(1 for _ in folder.iterdir()) if folder.is_dir() else 0


def _run(cmd, cwd=None, timeout=None) -> None:
    print("$ " + " ".join(map(str, cmd)), flush=True)
    subprocess.run(list(map(str, cmd)), check=True, cwd=cwd, timeout=timeout)


def run_step(root: Path, name: str, what: list[str], args) -> bool:
    """One try of a step in a process of its own, stopped if it goes silent."""
    log = root / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [PY, "-u", str(Path(__file__).resolve()), "--root", str(root), "--coco", args.coco,
           "--bench-root", args.bench_root, "--openimages", args.openimages,
           "--hub-root", args.hub_root, "--workers", str(args.workers),
           "--coco-epochs", str(args.coco_epochs), "--internal", *what]
    with log.open("a") as out:
        out.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} try\n")
        out.flush()
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONUNBUFFERED="1",
                                         PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"),
                                start_new_session=True)  # its own group: stopped as one
        while proc.poll() is None:
            time.sleep(30)
            if time.time() - log.stat().st_mtime > args.stall:
                out.write(f"\n===== silent for {args.stall} s: stopping it\n")
                out.flush()
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                return False
        out.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} exit {proc.returncode}\n")
    return proc.returncode == 0


def report(root: Path) -> None:
    lines = [f"# long_run report ({time.strftime('%Y-%m-%d %H:%M')})", ""]
    state = root / "state"
    on_demand = {n for n, _, _ in ON_DEMAND}
    for name, _, _ in known_steps():
        mark = ("done" if (state / f"{name}.done").exists() else
                "FAILED" if (state / f"{name}.failed").exists() else
                "started" if (root / "logs" / f"{name}.log").exists() else
                "on demand (--only)" if name in on_demand else "waiting")
        lines.append(f"- {name}: {mark}")
    lines += _repeats(root)
    for md in sorted((root / "bench").glob("*/results.md")):
        lines += ["", f"## {md.parent.name}", "", md.read_text()]
    scores = root / "coco" / "scores.json"
    if scores.exists():
        lines += ["", "## COCO val2017 (5000 pictures), OpenVINO CPU in float32", "",
                  "| model | mAP50-95 | mAP50 | ms on this PC |", "| --- | --- | --- | --- |"]
        for k, v in json.loads(scores.read_text()).items():
            lines.append(f"| {k} | {v['map']:.3f} | {v['map50']:.3f} | {v['ms_here']} |")
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")


def _repeats(root: Path) -> list[str]:
    """Each benchmark's runs over seeds: mean ± spread a dataset."""
    import re
    import statistics

    groups: dict[str, list[dict]] = {}
    for rec in sorted((root / "bench").glob("*/results.json")):
        key = re.sub(r"-seed\d+$", "", rec.parent.name)
        groups.setdefault(key, []).append(json.loads(rec.read_text()))
    lines = []
    for key, runs in groups.items():
        if len(runs) < 2:
            continue
        lines += ["", f"## {key}: {len(runs)} runs (seeds), mAP50-95 mean ± spread", "",
                  "| dataset | runs | YOLO | ed | ed − YOLO |",
                  "| --- | --- | --- | --- | --- |"]
        for ds in runs[0]:
            y = [r[ds]["yolo"]["map"] for r in runs if ds in r]
            d = [r[ds]["ed"]["map"] for r in runs if ds in r]

            def fmt(v):
                return f"{statistics.mean(v):.3f} ± {statistics.pstdev(v):.3f}"

            diff = statistics.mean(d) - statistics.mean(y)
            lines.append(f"| {ds} | {len(d)} | {fmt(y)} | {fmt(d)} | {diff:+.3f} |")
        diffs = [statistics.mean([r[ds]["ed"]["map"] for r in runs if ds in r])
                 - statistics.mean([r[ds]["yolo"]["map"] for r in runs if ds in r])
                 for ds in runs[0]]
        lines += ["", f"ed ahead on {sum(x > 0 for x in diffs)} of {len(diffs)} datasets; "
                      f"mean {statistics.mean(diffs):+.3f}, median "
                      f"{statistics.median(diffs):+.3f}"]
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="~/longrun", help="where runs, logs and REPORT.md go")
    parser.add_argument("--coco", default="~/datasets/coco")
    parser.add_argument("--bench-root", default="~/datasets/bench")
    parser.add_argument("--openimages", default="~/datasets/openimages")
    parser.add_argument("--hub-root", default="~/datasets/hub",
                        help="where tools/hub_data.py lays out easydetect-hub's datasets")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--coco-epochs", type=int, default=COCO_EPOCHS)
    parser.add_argument("--stall", type=int, default=3 * 3600,
                        help="seconds of a silent log before a step counts as stuck")
    parser.add_argument("--tries", type=int, default=3)
    parser.add_argument("--pause", type=int, default=120, help="seconds between tries")
    parser.add_argument("--only", nargs="*", help="these steps only")
    parser.add_argument("--parallel", type=int, default=1,
                        help="hub datasets trained at once on the GPU (default one; 2 lets small "
                             "ones share it)")
    parser.add_argument("--all-ed-l", choices=("small", "big"),
                        help="instead of --only: the ed-l of every hub dataset without one, "
                             "those with the fewest (or the most) pictures first")
    parser.add_argument("--worker", help="one of several long_runs sharing the steps of one "
                        "--root, a GPU each (CUDA_VISIBLE_DEVICES): each takes the next step "
                        "nobody has")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--wait-lock", action="store_true",
                        help="queue behind whatever holds <root>/.lock (another long_run, or "
                             "a job run under `flock ~/longrun/.lock`) instead of giving up")
    parser.add_argument("--left", action="store_true",
                        help="print how many of the steps (--only) are not done yet, and stop")
    parser.add_argument("--internal", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()
    if args.left:
        only = (ed_l_steps(root, args.all_ed_l, look=True) if args.all_ed_l else args.only) or []
        if args.all_ed_l:
            print(sum(n.startswith("hubl-") for n in only))
            return
        names = [n for n, _, _ in known_steps() if not only or any(
            n == o or (o.endswith("*") and n.startswith(o[:-1])) for o in only)]
        print(sum(not (root / "state" / f"{n}.done").exists() for n in names))
        return
    (root / "bench").mkdir(parents=True, exist_ok=True)

    if args.internal:                               # inside one step's process
        kind, *rest = args.internal
        if kind == "coco-data":
            step_coco_data(root, args)
        elif kind == "bench":
            step_bench(root, args, *rest)
        elif kind == "coco-train":
            step_coco_train(root, args, *rest)
        elif kind == "coco-score":
            step_coco_score(root, args)
        elif kind == "coco-distill":
            step_coco_distill(root, args, *rest)
        elif kind == "coco-kd":
            step_coco_kd(root, args, *rest)
        elif kind == "qat":
            step_qat(root, args, *rest)
        elif kind == "qat-ort":
            step_qat_ort(root, args, *rest)
        elif kind == "lab-form":
            step_lab_form(root, args)
        elif kind == "hub":
            step_hub(root, args, *rest)
        elif kind == "hub-data":
            step_hub_data(root, args, *rest)
        elif kind == "hub-seg-data":
            step_hub_seg_data(root, args, *rest)
        elif kind == "hub-seg-train":
            step_hub_seg_train(root, args, *rest)
        elif kind == "hub-seg":
            step_hub_task(root, args, "segment", *rest)
        elif kind == "hub-pose":
            step_hub_task(root, args, "pose", *rest)
        elif kind == "hub-pose-train":
            step_hub_pose_train(root, args, *rest)
        elif kind == "hub-cls":
            step_hub_cls(root, args, *rest)
        elif kind == "hub-qat":
            step_hub_qat(root, args, *rest)
        elif kind == "speed":
            step_speed(root, args)
        elif kind == "speed-s":
            step_speed_s(root, args)
        elif kind == "rf100":
            step_rf100(root, args, *rest)
        elif kind == "deim-weights":
            step_deim_weights(root, args)
        elif kind == "score-forms":
            step_score_forms(root, args, *rest)
        elif kind == "oi-data":
            step_oi_data(root, args)
        elif kind == "oi-train":
            step_oi_train(root, args, *rest)
        elif kind == "bench-oi":
            step_bench_oi(root, args, *rest)
        return

    if args.status:
        report(root)
        print((root / "REPORT.md").read_text())
        return

    lock = open(root / (f".lock-{args.worker}" if args.worker else ".lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        if not args.wait_lock:
            raise SystemExit(f"already running (another long_run holds {root / '.lock'})") \
                from None
        print(f"{time.strftime('%m-%d %H:%M')} waiting for {root / '.lock'}", flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)            # in line, however long it takes
        print(f"{time.strftime('%m-%d %H:%M')} got it", flush=True)

    state = root / "state"
    state.mkdir(exist_ok=True)
    if args.all_ed_l:                               # as the hub is now, after any wait
        args.only = ed_l_steps(root, args.all_ed_l)
        if not args.only:
            print("every dataset on the hub has its ed-l")
            return

    def wanted(name: str, only) -> bool:      # 'hub-*' names every hub step
        return any(name == o or (o.endswith("*") and name.startswith(o[:-1])) for o in only)

    steps = ([s for s in known_steps() if wanted(s[0], args.only)] if args.only else plan())
    if args.only:                                # in the order they are named
        steps.sort(key=lambda s: next(i for i, o in enumerate(args.only) if wanted(s[0], [o])))
    unknown = sorted(o for o in args.only or ()
                     if not any(wanted(s[0], [o]) for s in known_steps()))
    if unknown:
        raise SystemExit(f"no such step: {', '.join(unknown)}")
    # the datasets the steps still to run need, downloaded while the GPU trains
    # on another; only those (a dataset taken off the disk on purpose stays off)
    from hub_data import ORDER as HUB_DATA
    wanted_data = {what[1] for name, what, _ in steps
                   if what[0] in ("hub", "hub-cls") and len(what) > 1
                   and not (state / f"{name}.done").exists()}
    ahead = [k for k in HUB_DATA if k in wanted_data]
    if ahead:
        prefetch_log = root / "logs" / "hub-prefetch.log"
        prefetch_log.parent.mkdir(parents=True, exist_ok=True)
        subprocess.Popen([PY, "-u", str(HERE / "hub_data.py"), *ahead, "--prefetch",
                          "--root", args.hub_root, "--coco", args.coco],
                         stdout=prefetch_log.open("a"), stderr=subprocess.STDOUT,
                         start_new_session=True)
        print(f"downloading the datasets ahead: {prefetch_log}", flush=True)
        time.sleep(15)                  # it holds its lock before a step looks
    import concurrent.futures
    import threading

    noted = threading.Lock()                      # REPORT.md, one writer at a time

    def attempt(name: str, what: list[str]) -> None:
        with open(state / f"{name}.lock", "w") as mine:
            try:
                fcntl.flock(mine, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:                 # another worker has it
                return
            if not (state / f"{name}.done").exists():
                tries(name, what)

    def tries(name: str, what: list[str]) -> None:
        done, failed = state / f"{name}.done", state / f"{name}.failed"
        for try_no in range(1, args.tries + 1):
            print(f"{time.strftime('%m-%d %H:%M')} {name} (try {try_no}), "
                  f"log {root / 'logs' / (name + '.log')}", flush=True)
            if run_step(root, name, what, args):
                done.touch()
                failed.unlink(missing_ok=True)
                break
            time.sleep(args.pause)
        else:
            failed.touch()
            print(f"{name}: failed {args.tries} times; going on", flush=True)
        with noted:
            report(root)

    def one_pass() -> bool:
        """Every step not done yet, once; True when one was put off because
        its data is still downloading (it is then tried again). Small hub
        datasets train ``--parallel`` at a time on the one GPU; anything else
        runs alone."""
        deferred = False
        with concurrent.futures.ThreadPoolExecutor(max(1, args.parallel)) as pool:
            active: set = set()
            for name, what, needs in steps:
                if (state / f"{name}.done").exists():
                    continue
                if any(not (state / f"{n}.done").exists() for n in needs):
                    if active:                       # a need may be running now
                        concurrent.futures.wait(active)
                        active.clear()
                    if any(not (state / f"{n}.done").exists() for n in needs):
                        print(f"{name}: waits for {', '.join(needs)}", flush=True)
                        continue
                if _data_on_its_way(what, args):     # train what is here meanwhile
                    deferred = True
                    continue
                if not _light(what, args):           # alone on the GPU
                    concurrent.futures.wait(active)
                    active.clear()
                    attempt(name, what)
                    continue
                while len(active) >= max(1, args.parallel):
                    finished, _ = concurrent.futures.wait(
                        active, return_when=concurrent.futures.FIRST_COMPLETED)
                    active -= finished
                active.add(pool.submit(attempt, name, what))
                time.sleep(20)                       # not both loading at once
            concurrent.futures.wait(active)
        return deferred

    for rnd in range(2):                            # a second pass for what failed
        while one_pass():
            print(f"{time.strftime('%m-%d %H:%M')} the rest is still downloading; "
                  "looking again in 5 minutes", flush=True)
            time.sleep(300)
        if all((state / f"{n}.done").exists() for n, _, _ in steps):
            break
        if rnd == 0:
            print(f"some steps failed: one more pass in {args.pause * 15 // 60} minutes",
                  flush=True)
            time.sleep(args.pause * 15)
    report(root)
    print((root / "REPORT.md").read_text())


if __name__ == "__main__":
    main()
