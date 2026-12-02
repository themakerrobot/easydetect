# Classification

A classifier says which of a few classes a picture shows: cat or dog, ripe or
not, which card. It is the detector's HGNetv2 backbone with a small head, so
it starts from what ed-s learned on COCO and needs few pictures.

## Data

One folder a class:

```
photos/
  cat/  001.jpg 002.jpg ...
  dog/  ...
```

or `photos/train/<class>/` and `photos/val/<class>/`. Without a val folder a
tenth of each class (five pictures or more) is held out to score on, the same
pictures every time. Twenty to fifty pictures a class is a start.

## Train

```python
from easydetect import Classifier

model = Classifier("ed-s")              # or "ed-m", "ed-l", or a classifier .pt
model.train(data="photos/", epochs=30, imgsz=224, batch=64)
```

The run goes to `runs/classify/train/`: `best.pt`, `best.onnx`, `last.pt`,
`results.csv` and `run.json`. Training crops 35-100% of each picture at
random, flips it and moves its colours a little; `fliplr=0` turns the flip off
for pictures a mirror changes (letters, digits, arrows). It stops when top-1
has not improved for `patience` epochs (10). `freeze=2` keeps the stem and
first two stages as the detector learned them, which helps with very few
pictures. Starting from a classifier `.pt` keeps its head when the classes are
the same, and fine-tunes.

## Predict

```python
model = Classifier("runs/classify/train/best.onnx")    # no PyTorch needed
for r in model("photos/val/"):                          # a picture, folder, glob or array
    print(r.path, r.name, r.top1conf, r.summary(3))
```

`r.probs` holds every class's probability; `r.plot()` writes the top three on
the picture.

## Score and export

```python
Classifier("best.pt").val(data="photos/")              # {"top1", "top5", "pictures"}
Classifier("best.pt").export(int8=True, data="photos/")  # best-int8.onnx
Classifier("best.pt").export(format="openvino")          # best.xml + .bin
```

The `.onnx` takes `image` (batch, 3, size, size) RGB 0-1 and gives `probs`;
its class names, task and size are inside it. The 8-bit file is calibrated on
up to 200 of the pictures.

## Command line

```
easydetect train   task=classify model=ed-s data=photos/ epochs=30
easydetect predict task=classify model=best.onnx source=cat.jpg
easydetect val     task=classify model=best.pt data=photos/
easydetect export  task=classify model=best.pt int8=true data=photos/
```

## easydetect hub

`Classifier("hub:<dataset>/ed-s-224-cls")` downloads a classifier trained on a
public dataset: on the objects of its detection boxes, cut out, or on a
classification set. Its licence is the dataset's.
