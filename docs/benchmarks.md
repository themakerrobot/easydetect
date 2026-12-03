# Compared with YOLO

mAP50-95 and OKS AP, 0 to 1.

**COCO val2017, 640 px**, as each project publishes it:

| | n | s | m | l | x |
| --- | --- | --- | --- | --- | --- |
| ed | **0.428** | **0.485** | 0.523 | 0.540 | 0.558 |
| YOLO26 (no NMS / NMS) | 0.401 / 0.409 | 0.478 / 0.486 | 0.525 / 0.531 | 0.544 / 0.550 | 0.569 / 0.575 |
| ed params | 4M | 10M | 19M | 31M | 62M |
| YOLO26 params | 2.4M | 9.5M | 20.4M | 24.8M | 55.7M |

**Keypoints**, COCO val2017 (detector + keypoint model):

| | s | m | l |
| --- | --- | --- | --- |
| easydetect (ed-s, then the keypoint model of that size) | **0.663** | **0.716** | **0.734** |
| YOLO26-pose | 0.630 | 0.688 | 0.704 |

**Fine-tuned**, each trainer's defaults (100 epochs, 640 px), one evaluator, YOLO26 → ed:

| dataset | train pictures | n | s | m |
| --- | --- | --- | --- | --- |
| african-wildlife | 1,052 | 0.817 → **0.848** | 0.830 → **0.869** | 0.814 → **0.890** |
| construction-ppe | 1,132 | **0.300** → 0.293 | 0.289 → **0.297** | 0.298 → **0.307** |
| brain-tumor | 893 | 0.417 → **0.449** | 0.357 → **0.470** | 0.360 → **0.466** |
| signature | 143 | 0.975 → **0.985** | 0.984 → **0.985** | 0.967 → **0.997** |
| medical-pills | 92 | **0.797** → 0.794 | **0.801** → 0.800 | 0.797 → **0.812** |
| african-wildlife, 100 at random | 100 | 0.711 → **0.802** | 0.674 → **0.837** | 0.613 → **0.858** |

**Roboflow 100**, 26 datasets, ≤300 pictures each, 3 seeds:

| ed against YOLO26, same size | ed ahead on | mean | median |
| --- | --- | --- | --- |
| **s, 640 px, 100 epochs** | **19 of 26** | **+0.019** | **+0.016** |
| n, 640 px, 100 epochs | 8 of 26 | −0.034 | −0.018 |
| s, 320 px, the lab's classroom preset | 6 of 26 | −0.054 | −0.049 |
| n, 320 px, the lab's classroom preset | 4 of 26 | −0.103 | −0.076 |

ed leads on large objects and few pictures; YOLO on small objects and in speed
(15–25% at n, s). Ultralytics YOLO is AGPL-3.0; this is Apache-2.0.

## Small inputs and small computers

COCO val2017, one class a box (reads below the authors' tool: ed-n 640 0.416 vs 0.428):

| input | ed-n, 640 px weights | ed-n, fine-tuned | ed-s, 640 px weights | ed-s, fine-tuned | YOLO11n | YOLO26n | YOLO11s | YOLO26s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 320 | 0.100 | **0.322** | 0.239 | **0.381** | 0.283 | 0.297 | 0.365 | **0.381** |
| 640 | **0.416** | 0.410 | **0.472** | 0.465 | 0.381 | 0.397 | 0.453 | 0.471 |

Raspberry Pi 4B, 4 threads, the model alone, same scoring:

| model | runtime | Pi 4B | COCO mAP50-95 |
| --- | --- | --- | --- |
| ed-n 320, 100 queries | OpenVINO | 122 ms | 0.322 |
| ed-s 320, 100 queries | OpenVINO | 347 ms | 0.381 |
| ed-s 320, float | ONNX Runtime | 396 ms | 0.381 |
| **ed-s 320, QAT 8-bit (Pibo's default)** | **ONNX Runtime** | **318 ms** | **0.376** |
| ed-s 640, QAT 8-bit (Pibo, accuracy first) | ONNX Runtime | 1,058 ms | 0.454 |
| YOLO11s 320 | ONNX Runtime | 300 ms | 0.365 |

`tools/compare_yolo.py` repeats the COCO comparison for your own YOLO export and
checkpoints.
