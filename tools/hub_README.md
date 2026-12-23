---
license: apache-2.0
library_name: easydetect
inference: false
pipeline_tag: object-detection
tags:
  - object-detection
  - detr
  - image-classification
  - image-segmentation
  - keypoint-detection
  - onnx
  - openvino
  - npu
  - raspberry-pi
  - coco
  - anomaly-detection
  - robotics
widget:
  - src: https://huggingface.co/datasets/mishig/sample_images/resolve/main/savanna.jpg
    example_title: Savanna
easydetect:
  model: ed-s
---

<div align="center">

# easydetect

### Real-time object detection you can ship: Apache-2.0, fast on a plain CPU

**`pip install easydetect`, three lines to detect, train and export.**  
**OpenVINO or ONNX Runtime on an Intel CPU, GPU or NPU, or a Raspberry Pi. No PyTorch to run it.**

[**Website**](https://themakerrobot.github.io/easydetect/) ·
[GitHub](https://github.com/themakerrobot/easydetect) ·
[PyPI](https://pypi.org/project/easydetect/) ·
[easydetect hub: ready models for 200+ datasets](https://huggingface.co/leeyunjai/easydetect-hub) ·
[**Try it in a Space**](https://huggingface.co/spaces/leeyunjai/easydetect) ·
[easydetect lab: train your own](https://themakerrobot.github.io/easydetect-lab/)

![detections on a street scene](https://raw.githubusercontent.com/themakerrobot/easydetect/main/docs/assets/demo.jpg)

</div>

## Why easydetect

- **Free for products.** Apache-2.0 code and COCO weights: nothing to open-source, no
  licence to buy.
- **Accurate for its size.** ed-s scores 0.485 COCO mAP50-95 with 10M parameters, and
  predicts its boxes end to end: no NMS to tune.
- **Fast without a GPU.** ed-s at 640 px, whole pipeline: 26 ms on an Intel CPU, 38 ms
  on its NPU with the CPU left free. ed-s at 320 px in 8 bits: 318 ms on a Raspberry Pi 4B.
- **Light to install.** `pip install easydetect` brings numpy, OpenCV, OpenVINO and ONNX
  Runtime. PyTorch only when you train.
- **Defects from good pictures only** (from 0.8.11). `Inspector` learns from about 30 pictures of good
  products on a CPU, no labels, and marks what looks unlike them.
- **For robots** (from 0.8.11). Turn, forward and distance to an object, and a ROS 2 node.
- **More than boxes.** Masks (MobileSAM), 17 body keypoints, and image classification on
  the same backbone.
- **Ready models.** [easydetect hub](https://huggingface.co/leeyunjai/easydetect-hub) has
  detectors, mask, keypoint and classification models for 200+ public datasets: fish,
  cards, wheat, waste, blood cells, circuit boards and more, one file each.
- **Train without code.** [easydetect lab](https://github.com/themakerrobot/easydetect-lab)
  labels, trains and tests in the browser, offline too: made for classrooms.

These are the files the package downloads on first use: you never have to fetch them
by hand.

## Quick start

```bash
pip install easydetect   # no PyTorch
```

Find objects:

```python
from easydetect import Detector

model = Detector("ed-s")   # from this repo, once
results = model("photo.jpg", conf=0.5)
results[0].save("result.jpg")

# the webcam; q or Esc quits
for r in model.predict(0, stream=True, show=True):
    pass
```

```python
Detector("ed-s", device="NPU")    # Intel NPU
Detector("ed-s", task="segment")  # outlines
Detector("ed-s", task="pose")     # 17 keypoints
```

Say what a picture shows, with a classifier from
[easydetect hub](https://huggingface.co/leeyunjai/easydetect-hub):

```python
from easydetect import Classifier

model = Classifier("hub:fashion-mnist/ed-s-224-cls")
r = model("photo.jpg")[0]
print(r.name, r.top1conf)   # "Sneaker" 0.97
print(r.summary())          # the five likeliest
```

The package handles resize, decode and drawing, and drops the rare second box on one
object (IoU > 0.7).

## COCO models: 80 classes

| folder | backbone | decoder | params | COCO mAP50-95 |
| --- | --- | --- | --- | --- |
| [`ed-n`](./ed-n) | HGNetv2-B0 | 3 layers | 4M | 0.428 |
| [`ed-s`](./ed-s) | HGNetv2-B0 | 3 layers | 10M | 0.485 |
| [`ed-m`](./ed-m) | HGNetv2-B2 | 4 layers | 19M | 0.523 |
| [`ed-l`](./ed-l) | HGNetv2-B4 | 6 layers | 31M | 0.540 |
| [`ed-x`](./ed-x) | HGNetv2-B5 | 6 layers | 62M | 0.558 |

COCO val2017 at 640 px, as the D-FINE authors report it.

Every folder holds the same files:

| file | what it is |
| --- | --- |
| `<name>.xml` + `<name>.bin` | OpenVINO IR: what `Detector("<name>")` runs on OpenVINO |
| `<name>.onnx` | the same network for ONNX Runtime: the light install, e.g. a Raspberry Pi |
| `<name>.pt` | PyTorch checkpoint: the starting point for `model.train(...)` |
| `labels.txt` | class names, one per line |

## Speed

At 640 px, whole pipeline, Core Ultra 5 250K Plus, OpenVINO 2026.4:

| `device=` | ed-s | ed-l |
| --- | --- | --- |
| `"CPU"` | 26 ms | 76 ms |
| `"NPU"` | 38 ms, and the CPU stays free | 74 ms |
| `"GPU"` (an RTX 5090 through OpenCL) | 14 ms | 40 ms |

More in [performance](https://github.com/themakerrobot/easydetect/blob/main/docs/performance.md).

## Ready models: easydetect hub

<table>
<tr>
<td align="center"><a href="https://huggingface.co/leeyunjai/easydetect-hub/tree/main/ap10k"><img src="https://huggingface.co/leeyunjai/easydetect-hub/resolve/main/ap10k/thumb.jpg" width="200"></a><br><sub>animals, with keypoints</sub></td>
<td align="center"><a href="https://huggingface.co/leeyunjai/easydetect-hub/tree/main/rf100-aquarium-qlnqy"><img src="https://huggingface.co/leeyunjai/easydetect-hub/resolve/main/rf100-aquarium-qlnqy/thumb.jpg" width="200"></a><br><sub>aquarium</sub></td>
<td align="center"><a href="https://huggingface.co/leeyunjai/easydetect-hub/tree/main/rf100-chess-pieces-mjzgj"><img src="https://huggingface.co/leeyunjai/easydetect-hub/resolve/main/rf100-chess-pieces-mjzgj/thumb.jpg" width="200"></a><br><sub>chess pieces</sub></td>
<td align="center"><a href="https://huggingface.co/leeyunjai/easydetect-hub/tree/main/gwhd"><img src="https://huggingface.co/leeyunjai/easydetect-hub/resolve/main/gwhd/thumb.jpg" width="200"></a><br><sub>wheat heads</sub></td>
</tr>
</table>

[easydetect hub](https://huggingface.co/leeyunjai/easydetect-hub) has models trained on
200+ public datasets, each a single file with its class names inside, scored on its
dataset's own validation pictures.
[Browse and try them in your browser](https://themakerrobot.github.io/easydetect/).

```python
model = Detector("hub:taco/ed-l-640")      # waste, downloaded once
```

## Train your own

```bash
pip install "easydetect[train]"
```

```python
from easydetect import Classifier, Detector

model = Detector("ed-s")                        # starts from the COCO weights above
model.train(data="data.yaml", epochs=50, imgsz=640)
model.export(format="openvino")                 # best.xml + best.bin + labels.txt

clf = Classifier("ed-s")                        # ed-s's backbone; one folder a class
clf.train(data="photos/")
```

`data.yaml` is the common images/ + labels/ layout: a Roboflow export works as it is.

Or do it all in a browser with [easydetect lab](https://github.com/themakerrobot/easydetect-lab):
collect pictures (a webcam too), draw boxes or let it label them, train, see the scores
and export, without writing code.

![easydetect lab](https://raw.githubusercontent.com/themakerrobot/easydetect-lab/main/docs/lab-en.jpg)

## easydetect lab for Windows, offline: [`release/`](./release)

The lab as one zip for a classroom laptop with no internet: unzip it and
double-click `start-lab-offline.bat`. Python, PyTorch and the weights are inside.

| file | for |
| --- | --- |
| `easydetect-lab-<version>-offline-win64.zip` | any laptop: trains on the CPU |
| `easydetect-lab-<version>-offline-win64-intel-gpu.zip` | Core Ultra and Arc: trains on the Intel GPU |

Each comes with its `.sha256`; [`release/latest.json`](./release/latest.json)
names the newest version.

## Layout

```
ed-n/   ed-n.xml  ed-n.bin  ed-n.onnx  ed-n.pt  ed-n-320.pt  labels.txt
ed-s/   …         ed-s-320.pt
ed-m/   …
ed-l/   …
ed-x/   …
mobile_sam/  encoder.onnx  decoder.onnx  LICENSE    the segmenter (task="segment")
pose/        pose-s.onnx  pose-m.onnx  pose-l.onnx the keypoint models (task="pose")
release/     easydetect-lab-<version>-offline-win64*.zip (+ .sha256)  latest.json
```

`ed-n-320.pt` and `ed-s-320.pt` are the COCO checkpoints fine-tuned at 320 px
with 100 queries (Apache-2.0): a training run at 320 px with at most 100
queries starts from them. COCO val2017 mAP50-95 at 320: ed-n 0.322, ed-s 0.381
(the 640 px weights at 320: 0.100, 0.239).

`mobile_sam/` is MobileSAM (Apache-2.0,
[ChaoningZhang/MobileSAM](https://github.com/ChaoningZhang/MobileSAM)) exported
to ONNX by `tools/convert_sam.py`: given the boxes a detector found, it outlines
what is inside each.

`pose/` is easydetect's own keypoint network (Apache-2.0, 3.7 M parameters),
trained by `tools/train_pose.py` on COCO 2017 person keypoints (CC BY 4.0) from
the ed-s backbone: given a person box, it places COCO's 17 body keypoints.
OKS AP on COCO val2017, reading each person mirrored too (the package's
default): 0.637 with the labelled boxes, 0.588 behind ed-s.

Keep these names: the package builds its download URLs from them
(`<repo>/resolve/main/<name>/<name>.xml`). To host a copy elsewhere, mirror the
same layout and point `$EASYDETECT_ASSETS_URL` at it.

## License and credit

* The COCO weights are the official D-FINE checkpoints by Yansong Peng et al.,
  released under Apache-2.0 at [Peterande/D-FINE](https://github.com/Peterande/D-FINE),
  converted unchanged. Only the COCO-trained checkpoints are used. COCO
  annotations are CC BY 4.0.
* The package is Apache-2.0. The models on easydetect hub follow their datasets'
  terms, shown on each one's page.

```bibtex
@misc{peng2024dfine,
  title         = {D-FINE: Redefine Regression Task in DETRs as Fine-grained Distribution Refinement},
  author        = {Yansong Peng and Hebei Li and Peixi Wu and Yueyi Zhang and Xiaoyan Sun and Feng Wu},
  year          = {2024},
  eprint        = {2410.13842},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```
