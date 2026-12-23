<div align="center">

# easydetect

**Easy real-time object detection you can actually ship.**
Train in PyTorch, run on OpenVINO or ONNX Runtime — a CPU, an Intel GPU or NPU,
a Raspberry Pi. Apache-2.0 code and COCO weights.

[![PyPI](https://img.shields.io/pypi/v/easydetect?color=2b7489)](https://pypi.org/project/easydetect/)
[![Python](https://img.shields.io/pypi/pyversions/easydetect)](https://pypi.org/project/easydetect/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/themakerrobot/easydetect/blob/main/LICENSE)
[![CI](https://github.com/themakerrobot/easydetect/actions/workflows/ci.yml/badge.svg)](https://github.com/themakerrobot/easydetect/actions/workflows/ci.yml)

[**Website**](https://themakerrobot.github.io/easydetect/) ·
[easydetect hub](https://huggingface.co/leeyunjai/easydetect-hub) ·
[easydetect lab](https://github.com/themakerrobot/easydetect-lab) ·
[Docs](https://github.com/themakerrobot/easydetect/blob/main/docs/usage.md)

![detections on a street scene](https://raw.githubusercontent.com/themakerrobot/easydetect/main/docs/assets/demo.jpg)

</div>

## Why

* **Three lines** to detect, train and export.
* **Free for products**: Apache-2.0 code and COCO weights, no source to publish.
* **Accurate for its size**: ed-s, 0.485 COCO mAP50-95, 10M parameters, no NMS to tune.
* **Fast without a GPU**: ed-s at 640 px in 26 ms on an Intel CPU, 38 ms on its NPU;
  318 ms on a Raspberry Pi 4B at 320 px in 8 bits.
* **Defects from good pictures only**: about 30 of them, no labels, no GPU.
* **For robots**: turn, forward and distance to an object, and a ROS 2 node.
* **Boxes, masks, keypoints and classes** on one backbone.
* **Ready models** for 200+ public datasets on [easydetect hub](https://huggingface.co/leeyunjai/easydetect-hub).

## Install

```bash
pip install easydetect              # inference: OpenVINO and ONNX Runtime
pip install "easydetect[train]"     # + training (PyTorch)
```

## Detect and train

```python
from easydetect import Detector

model = Detector("ed-s")           # COCO weights, downloaded on first use
r = model("photo.jpg", conf=0.5)[0]
r.boxes.xyxy, r.boxes.conf, r.boxes.cls   # plain numpy
r.save()

for r in model.predict(0, stream=True, show=True):   # webcam; also a folder,
    print(r.boxes.xyxyn)                             # a video, an RTSP stream
model.track("clip.mp4")                              # adds r.boxes.id

model.train(data="data.yaml", epochs=50, imgsz=640, device=0)
model.val(data="data.yaml").box.map                  # mAP50-95
model.export(format="openvino")                      # best.xml + .bin + labels.txt
```

`data.yaml` is YOLO's layout (one `cls cx cy w h` file a picture); a Roboflow zip
trains as it comes. `task="segment"` adds masks (MobileSAM, no mask labels needed),
`task="pose"` keypoints.

## Classify

```python
from easydetect import Classifier

model = Classifier("ed-s")                  # starts from the detector's backbone
model.train(data="photos/", epochs=30)      # photos/<class>/*.jpg
model("cat.jpg")[0].name                    # "cat"
model.export(int8=True, data="photos/")     # best-int8.onnx for a Pi or a robot
```

## Inspect

Inspecting and the robot commands below come with 0.8.11. Until it is on PyPI:
`pip install "git+https://github.com/themakerrobot/easydetect"`.

```python
from easydetect import Inspector

check = Inspector()
check.train("good/")                        # pictures of good products, no labels
r = check("new.jpg")[0]
r.ok, r.score, r.regions                    # False, 1.38, where it looks odd
```

![a good sensor, and one with bent pins marked](https://raw.githubusercontent.com/themakerrobot/easydetect/main/docs/assets/inspect.jpg)

It learns what good looks like in about a minute on a CPU and marks what is unlike it.
[Try it in your browser](https://themakerrobot.github.io/easydetect/inspect.html), or read
[how to take the pictures](https://github.com/themakerrobot/easydetect/blob/main/docs/inspect.md).

## Robots

```python
from easydetect import Detector, Follower

model, follow = Detector("ed-s"), Follower("person")
for r in model.track(source=0, stream=True):
    move = follow(r)
    robot.drive(move.forward, move.turn)    # your robot's own call
```

```bash
easydetect ros model=ed-s image=/camera/image_raw                 # vision_msgs on /detections
easydetect ros model=ed-s image=/camera/image_raw follow=person   # and /cmd_vel
```

[More on robots](https://github.com/themakerrobot/easydetect/blob/main/docs/robots.md).

## Models

| name | backbone | params | COCO mAP50-95 |
| --- | --- | --- | --- |
| `ed-n` | HGNetv2-B0 | 4M | 0.428 |
| `ed-s` | HGNetv2-B0 | 10M | 0.485 — the default |
| `ed-m` | HGNetv2-B2 | 19M | 0.523 |
| `ed-l` | HGNetv2-B4 | 31M | 0.540 |
| `ed-x` | HGNetv2-B5 | 62M | 0.558 |

The original authors' numbers (640 px, COCO val2017).

## easydetect hub

<table>
<tr>
<td align="center"><a href="https://huggingface.co/leeyunjai/easydetect-hub/tree/main/ap10k"><img src="https://huggingface.co/leeyunjai/easydetect-hub/resolve/main/ap10k/thumb.jpg" width="190"></a><br><sub>animals, keypoints</sub></td>
<td align="center"><a href="https://huggingface.co/leeyunjai/easydetect-hub/tree/main/rf100-aquarium-qlnqy"><img src="https://huggingface.co/leeyunjai/easydetect-hub/resolve/main/rf100-aquarium-qlnqy/thumb.jpg" width="190"></a><br><sub>aquarium</sub></td>
<td align="center"><a href="https://huggingface.co/leeyunjai/easydetect-hub/tree/main/rf100-chess-pieces-mjzgj"><img src="https://huggingface.co/leeyunjai/easydetect-hub/resolve/main/rf100-chess-pieces-mjzgj/thumb.jpg" width="190"></a><br><sub>chess pieces</sub></td>
<td align="center"><a href="https://huggingface.co/leeyunjai/easydetect-hub/tree/main/gwhd"><img src="https://huggingface.co/leeyunjai/easydetect-hub/resolve/main/gwhd/thumb.jpg" width="190"></a><br><sub>wheat heads</sub></td>
</tr>
</table>

Detectors, mask, keypoint and classification models for 200+ public datasets, one
file each. Each follows its dataset's terms: check before commercial use.
[Browse and try them in your browser](https://themakerrobot.github.io/easydetect/).

```python
model = Detector("hub:taco/ed-s-640")          # ONNX, downloaded once
model = Detector("hub:bccd/ed-s-320-int8")     # 8 bits, for a Raspberry Pi
model = Detector("hub:taco/ed-s-640.pt")       # the checkpoint, to fine-tune
```

## easydetect lab

[easydetect lab](https://github.com/themakerrobot/easydetect-lab): label, train
and test your own pictures in one app, no code, offline too.

![easydetect lab](https://raw.githubusercontent.com/themakerrobot/easydetect-lab/main/docs/lab-en.jpg)

## Speed

At 640, whole pipeline, Core Ultra 5 250K Plus + RTX 5090, OpenVINO 2026.4 (`tools/bench.py`):

| `device=` | ed-s | ed-l |
| --- | --- | --- |
| `"CPU"` | 26 ms | 76 ms |
| `"NPU"` | 38 ms, and the CPU stays free | 74 ms |
| `"GPU"` (the RTX 5090 through OpenCL) | 14 ms | 40 ms |

## Compared with YOLO

COCO val2017, 640 px, mAP50-95 as each project publishes it:

| | n | s | m | l | x |
| --- | --- | --- | --- | --- | --- |
| ed | **0.428** | **0.485** | 0.523 | 0.540 | 0.558 |
| YOLO26 (no NMS / NMS) | 0.401 / 0.409 | 0.478 / 0.486 | 0.525 / 0.531 | 0.544 / 0.550 | 0.569 / 0.575 |

ed leads on large objects and few pictures; YOLO on small objects and in speed.
Ultralytics YOLO is AGPL-3.0; this is Apache-2.0. Keypoints, fine-tuning,
Roboflow 100 and the Raspberry Pi:
[benchmarks](https://github.com/themakerrobot/easydetect/blob/main/docs/benchmarks.md).

## Command line

```bash
easydetect predict model=ed-s source=photo.jpg conf=0.5
easydetect train   model=ed-s data=data.yaml epochs=50
easydetect export  model=best.pt format=openvino half=true
easydetect hub     search=plant
```

## Docs

[Using the model](https://github.com/themakerrobot/easydetect/blob/main/docs/usage.md) ·
[Training](https://github.com/themakerrobot/easydetect/blob/main/docs/training.md) ·
[Keypoints](https://github.com/themakerrobot/easydetect/blob/main/docs/pose.md) ·
[Classification](https://github.com/themakerrobot/easydetect/blob/main/docs/classify.md) ·
[Defects from good products](https://github.com/themakerrobot/easydetect/blob/main/docs/inspect.md) ·
[Robots](https://github.com/themakerrobot/easydetect/blob/main/docs/robots.md) ·
[Weights and offline use](https://github.com/themakerrobot/easydetect/blob/main/docs/weights.md) ·
[Performance](https://github.com/themakerrobot/easydetect/blob/main/docs/performance.md) ·
[Benchmarks](https://github.com/themakerrobot/easydetect/blob/main/docs/benchmarks.md) ·
[Deploying](https://github.com/themakerrobot/easydetect/blob/main/docs/deploy.md) ·
[Design](https://github.com/themakerrobot/easydetect/blob/main/docs/design.md) ·
[Development](https://github.com/themakerrobot/easydetect/blob/main/docs/contributing.md)

## 한국어

- 설치: `pip install easydetect`(추론) · `pip install "easydetect[train]"`(학습)
- 사용: `Detector("ed-s")("photo.jpg")`, 학습은 `model.train(data="data.yaml")`
- 분류: `Classifier("ed-s").train(data="photos/")`, 클래스마다 폴더 하나
- 불량 검사: `Inspector().train("good/")`, 정상 사진만 30장쯤, 라벨 없이 CPU로 1분쯤
- 로봇: `Follower("person")`이 회전·전진·거리를 알려 주고, `easydetect ros`는 ROS 2 노드
- 라이선스: 코드·COCO 가중치 Apache-2.0(상용 가능). hub 모델은 데이터셋 조건을 따름
- **파이보 기본 모델: ed-s 320 QAT 8비트, 파이보 4B 318 ms, COCO 0.376** (YOLO11s 300 ms, 0.365)
- 내 사진으로 만들기: [easydetect lab](https://github.com/themakerrobot/easydetect-lab)

## Credits and license

The detector and its COCO weights come from
[D-FINE](https://github.com/Peterande/D-FINE) (Apache-2.0,
[arXiv:2410.13842](https://arxiv.org/abs/2410.13842)), which builds on
[RT-DETR](https://github.com/lyuwenyu/RT-DETR). This package adapts that network
and loss, and adds its own training loop, inference stack and tooling.

Apache-2.0 — see [LICENSE](https://github.com/themakerrobot/easydetect/blob/main/LICENSE) and
[NOTICE](https://github.com/themakerrobot/easydetect/blob/main/NOTICE). The COCO
weights are Apache-2.0 too, for any use, commercial included (credit COCO, whose
annotations are CC BY 4.0), and so is a model you train from them on your own data.
easydetect hub's models follow their datasets' terms, shown on each one's page.
