---
title: easydetect hub
emoji: 🔍
colorFrom: blue
colorTo: indigo
sdk: static
app_file: try.html
pinned: true
license: apache-2.0
short_description: Detect, classify and draw, all in your browser
models:
  - leeyunjai/easydetect
  - leeyunjai/easydetect-hub
tags:
  - object-detection
  - image-classification
  - onnx
  - webgpu
---

# easydetect hub in your browser

Pick a model from [easydetect hub](https://huggingface.co/leeyunjai/easydetect-hub),
then give it a picture, your camera or a drawing. It runs on your own device with
ONNX Runtime Web: nothing is uploaded.

- Python: `pip install easydetect`, then `Detector("hf:leeyunjai/easydetect-hub")`
- Code: [github.com/themakerrobot/easydetect](https://github.com/themakerrobot/easydetect) (Apache-2.0)
- Each hub model follows its dataset's terms, shown on its page.
