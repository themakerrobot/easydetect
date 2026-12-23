# Defects from good products only

Defects are rare, and pictures of them rarer. `Inspector` learns from pictures of
good products alone, with no labels, no PyTorch and no GPU, and marks what looks
unlike them.

From easydetect 0.8.11. Until it is on PyPI: `pip install "git+https://github.com/themakerrobot/easydetect"`.

```python
from easydetect import Inspector

check = Inspector()
check.train("good/")                    # a folder of pictures of good products

result = check("new.jpg")[0]
result.ok, result.score                 # False, 1.38   (over 1 is a defect)
result.regions                          # [{"box": [x1, y1, x2, y2], "score": 1.52}]
result.save()                           # the picture with the odd parts marked

Inspector("runs/inspect/train/best.npz")(0, show=True)     # later, on a webcam
```

```bash
easydetect train   task=inspect data=good/
easydetect predict task=inspect model=runs/inspect/train/best.npz source=0 show=true
easydetect val     task=inspect model=runs/inspect/train/best.npz data=check/
```

No code: [easydetect lab](https://github.com/themakerrobot/easydetect-lab) has a
page for it, and so has the [hub](https://themakerrobot.github.io/easydetect/inspect.html),
in the browser. What is learnt in either is saved as the same `.npz`, for `Inspector`
or the ROS 2 node to run.

## Which one do I need?

| | `Inspector` | `Detector` |
| --- | --- | --- |
| you have | good pictures only | pictures of each defect, boxed |
| it says | good or defect, and where | which defect, where, how many |
| fits | one product, a fixed camera, steady light | anything a box fits, any scene |
| to begin | about 30 pictures, a minute | a few hundred boxes, some training |

A common way: start with `Inspector`, keep what it stops, and train a `Detector`
on those once there are enough.

## Pictures

* The same camera, distance and light as in use. What changes between pictures
  of good products (a turn, a shade) must be in the good pictures too, or it is
  taken for a defect.
* 30 or more. Five is the least it takes. With fewer than about 48 it also learns
  from slightly moved, turned and relit copies of them (`vary=`), so a product a
  little out of place, or a camera that changes its exposure, is still good.
* Move or turn the product a little between pictures rather than take the same one
  many times.
* **Let the product fill about 80% of what is looked at.** The same sensor, the same
  defects, at 448 px: 80% caught when it filled 80% of the picture's width, 35% at
  half, 20% at a third. When it is smaller, or the background moves, look at a part: `check.train("good/", area=(0.2, 0.1, 0.8, 0.9))` (left, top,
  right, bottom, as shares).
* `imgsz=448` by default. 672 finds smaller defects and takes about three times
  as long; 224 is for a Raspberry Pi or a fast line.

## Live

On a camera or a video a result is the average of the last few looks, one second at
most, as long as the scene lies still, so a noisy frame does not stop a good product.
While something moves (a hand putting the next one down) `result.moving` is true and
the answer is not to be used yet.

```python
for r in check(0, stream=True):
    if not r.moving:
        print(r.ok, r.score)
```

For frames you bring yourself: `steady = Steady()`, then `steady(check(frame)[0])`.
In ROS 2 the answer is a topic: [robots.md](robots.md).

## Stricter, looser

The limit is set from the good pictures: each is scored against the others, and the
limit is what 95 in 100 of them stay under (9 in 10 when there are few). A few good ones are stopped, then. To move it, score a folder with a few of both kinds and look:

```python
check.val("check/")        # check/good/ and check/bad/
# AUROC 0.951  caught 76% of 50 defects  false alarms 4% of 50 good
check.limit *= 0.9         # stricter: more caught, more false alarms
check.save("line-a.npz")
```

## How well it does

On VisA's twelve products (Zou et al., ECCV 2022; one-class split), learnt from 100
good pictures each at 448 px, with the limit it sets itself:

| product | AUROC | defects caught | good ones stopped |
| --- | --- | --- | --- |
| candles | 0.957 | 68% | 3% |
| capsules | 0.970 | 87% | 3% |
| cashew nuts | 0.983 | 74% | 0% |
| chewing gum | 0.993 | 95% | 0% |
| fryum (a snack) | 0.968 | 93% | 10% |
| macaroni, in rows | 0.943 | 64% | 4% |
| macaroni, scattered | 0.881 | 47% | 4% |
| circuit board 1 | 0.930 | 73% | 7% |
| circuit board 2 | 0.892 | 52% | 4% |
| circuit board 3 | 0.938 | 66% | 4% |
| circuit board 4 | 0.988 | 77% | 2% |
| pipe fryum | 0.997 | 98% | 4% |
| **mean** | **0.953** | **74%** | **4%** |

From 30 good pictures instead of 100 the mean is 0.945 (79% caught, 7% of the good
ones stopped): enough to begin with, and more helps where products vary.

AUROC is the chance that a defect scores above a good product: 0.5 is a guess, 1 is
always. The two networks and how they are combined were chosen on four of these
products (circuit board 1, both macaroni, capsules), so expect a little less elsewhere.
What it misses is mostly small: a faint scratch, a speck on one of many pieces.
Some of these products lie in two directions; keep yours in one where you can.

## How it works

PatchCore (Roth et al., CVPR 2022) on two sets of features. DINOv2 small says
what each 14x14 patch of a picture is, the middle layers of a ResNet-18 what its
texture is. The good pictures' patches are remembered (15,000 of them); a new
patch's distance from the closest one, in units of what good pictures differ by,
is its oddness, and the picture's score is that of its oddest 0.3%. The two
networks (50 MB, Apache-2.0) are downloaded once; without a network, copy
`~/.easydetect/inspector/patches.onnx` over.
