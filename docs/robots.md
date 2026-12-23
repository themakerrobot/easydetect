# Robots

What a camera sees, turned into what a robot does: the numbers to follow an
object, and a ROS 2 node.

From easydetect 0.8.11. Until it is on PyPI: `pip install "git+https://github.com/themakerrobot/easydetect"`.

## Follow an object

```python
from easydetect import Detector, Follower

model, follow = Detector("ed-s"), Follower("person")
for result in model.track(source=0, stream=True):
    move = follow(result)
    robot.drive(move.forward, move.turn)      # your robot's own call
```

| | |
| --- | --- |
| `move.turn` | -1 (left) to 1 (right), 0 when it is straight ahead |
| `move.forward` | 0 (stand) to 1; slows down as it arrives |
| `move.found`, `move.near` | in this frame; close enough |
| `move.pan`, `move.tilt` | degrees from the middle, for a camera on servos |
| `move.distance` | metres, when `height=` is given |

`Follower(target, fov=60, height=None, stop=None, …)`: `fov` is the camera's
horizontal field of view in degrees; `height` the object's real height in metres,
which gives the distance from how tall its box is. That holds while the whole
object is in the picture, so a person cut off at the knees reads as farther away.
`stop` is where to stand: metres with `height`, otherwise the share of the
picture's height the box fills (0.6).

It stays with the object it began with, by track id, and both numbers are 0 the
moment that object is not seen. It only answers with numbers: a robot needs its
own stop as well (bumpers, a speed limit, a switch within reach).

From a shell, one line of JSON a frame, for a program in any language:

```bash
easydetect follow model=ed-s source=0 target=person show=true
easydetect follow model=best.onnx source=0 target=box height=0.3 stop=0.5
```

```json
{"turn": 0.31, "forward": 0.52, "found": true, "near": false, "pan": 9.8, "tilt": 1.2, "distance": 1.84, "name": "person", "id": 1, "box": [388.0, 96.5, 540.2, 471.0]}
```

## ROS 2

```bash
sudo apt install ros-<distro>-vision-msgs python3-venv
source /opt/ros/<distro>/setup.bash
python3 -m venv --system-site-packages ~/easydetect-env
source ~/easydetect-env/bin/activate
pip install easydetect "numpy<2" "opencv-python<4.12"

easydetect ros model=ed-s image=/camera/image_raw
```

The environment sees ROS 2's Python packages and keeps easydetect's away from
Ubuntu's. The two limits hold NumPy at the version ROS 2 was built with.

| topic | type | |
| --- | --- | --- |
| `image=/camera/image_raw` | `sensor_msgs/Image`, or `CompressedImage` when it ends in `/compressed` | in |
| `detections=/detections` | `vision_msgs/Detection2DArray`: the class name, score, box in pixels and track id | out |
| `plot=/easydetect/image` | `sensor_msgs/Image` with the boxes drawn, off by default | out |
| `cmd_vel=/cmd_vel` | `geometry_msgs/Twist`, only with `follow=` (`stamped=true`: `TwistStamped`) | out |

With `follow=person` it also goes to that object, at most `speed=0.2` m/s and
`steer=0.8` rad/s, and stands still when the object is not seen or no picture
came for `timeout=0.5` seconds. Try it with the wheels off the ground first.

An inspector ([inspect.md](inspect.md)) is a node too: whether the product in
front of the camera is good comes on `/ok`, for an arm or a pusher to act on.

```bash
easydetect ros model=runs/inspect/train/best.npz image=/camera/image_raw
```

`ok=/ok` is a `std_msgs/Bool`, sent once the product lies still, and
`/detections` has a box of class `defect` at each odd place.

It takes any model `Detector` does (`model=best.onnx`, `model=hub:taco/ed-s-640`),
needs no cv_bridge, and always looks at the newest picture: a slow model skips
frames, it does not fall behind. Tested on ROS 2 Jazzy.
