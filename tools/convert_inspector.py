#!/usr/bin/env python3
# Apache-2.0
"""Build what easydetect.Inspector looks at pictures with, as one ONNX file.

    pip install torch timm onnx onnxruntime
    python tools/convert_inspector.py --out mirror

Two networks see each picture, and each says what every 14x14 patch looks like in
384 numbers: DINOv2 small (https://github.com/facebookresearch/dinov2) what it is,
and the middle of a ResNet-18 (timm's resnet18.a1_in1k) its texture. Both are
Apache-2.0. This writes

    inspector/patches.onnx   RGB 0-1, 1x3xHxW (H and W multiples of 14) ->
                             "what"    1x(H/14)x(W/14)x384, each patch of length 1
                             "texture" 1x(H/14)x(W/14)x384
    inspector/LICENSE        Apache-2.0, which the weights carry

with the weights kept in 16 bits and widened on load.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

WHAT, TEXTURE = "vit_small_patch14_dinov2.lvd142m", "resnet18.a1_in1k"


def network():
    import timm
    import torch
    import torch.nn.functional as F

    vit = timm.create_model(WHAT, pretrained=True, num_classes=0).eval()
    cnn = timm.create_model(TEXTURE, pretrained=True, features_only=True, out_indices=(2, 3)).eval()

    class Patches(torch.nn.Module):
        """Normalisation and the position grid's resizing inside the graph, so
        it takes plain RGB of any size."""

        def __init__(self):
            super().__init__()
            self.vit, self.cnn = vit, cnn
            pos = vit.pos_embed.detach()
            side = int((pos.shape[1] - 1) ** 0.5)
            self.register_buffer("pos_cls", pos[:, :1])
            self.register_buffer("pos_grid", pos[:, 1:].transpose(1, 2).reshape(1, -1, side, side))
            self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, x):
            x = (x - self.mean) / self.std
            return self.what(x), self.texture(x)

        def texture(self, x):
            """Strides 8 and 16, each averaged over 3x3, on the grid of patches.
            Seen at 5/7 of the size: 320 px for 448."""
            rows, cols = x.shape[2] // 14, x.shape[3] // 14
            x = F.interpolate(x, size=(rows * 10, cols * 10), mode="bilinear", align_corners=False)
            maps = [F.interpolate(F.avg_pool2d(m, 3, 1, 1), size=(rows, cols), mode="bilinear",
                                  align_corners=False) for m in self.cnn(x)]
            return torch.cat(maps, 1).permute(0, 2, 3, 1)

        def what(self, x):
            x = self.vit.patch_embed.proj(x)
            b, c, h, w = x.shape
            x = x + F.interpolate(self.pos_grid, size=(h, w), mode="bicubic", align_corners=False)
            x = x.flatten(2).transpose(1, 2)
            x = torch.cat([(self.vit.cls_token + self.pos_cls).expand(b, -1, -1), x], 1)
            for block in self.vit.blocks:
                x = block(x)
            x = F.normalize(self.vit.norm(x)[:, 1:], dim=-1)
            return x.reshape(b, h, w, c)

    return Patches().eval()


def half_weights(path: Path) -> None:
    """Keep the big weights in 16 bits, with a cast back to 32 in front of what
    uses them (a runtime folds it when it loads the file)."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(path))
    casts = []
    for tensor in model.graph.initializer:
        if tensor.data_type != TensorProto.FLOAT:
            continue
        values = numpy_helper.to_array(tensor)
        if values.size < 1024:
            continue
        name = tensor.name
        tensor.CopyFrom(numpy_helper.from_array(values.astype(np.float16), name + "_16"))
        casts.append(helper.make_node("Cast", [name + "_16"], [name], to=TensorProto.FLOAT))
    nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(casts + nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def check(net, path: Path) -> float:
    """The largest difference from PyTorch, as a share, on a square and an oblong picture."""
    import numpy as np
    import onnxruntime as ort
    import torch

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    worst = 0.0
    for h, w in ((448, 448), (308, 448)):
        x = torch.rand(1, 3, h, w)
        with torch.no_grad():
            want = [v.numpy() for v in net(x)]
        for a, b in zip(session.run(None, {"images": x.numpy()}), want, strict=True):
            assert a.shape == (1, h // 14, w // 14, 384), a.shape
            worst = max(worst, float(np.abs(a - b).max() / np.abs(b).max()))
    return worst


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="mirror", help="the mirror folder; writes inspector/")
    args = parser.parse_args(argv)
    import torch

    out = Path(args.out) / "inspector"
    out.mkdir(parents=True, exist_ok=True)
    path, net = out / "patches.onnx", network()
    with torch.no_grad(), warnings.catch_warnings():
        warnings.filterwarnings("ignore")
        torch.onnx.export(net, torch.rand(1, 3, 448, 448), str(path), input_names=["images"],
                          output_names=["what", "texture"], opset_version=17, dynamo=False,
                          dynamic_axes={"images": {0: "batch", 2: "height", 3: "width"}})
    half_weights(path)
    worst = check(net, path)
    if worst > 0.02:
        raise SystemExit(f"{path}: differs from PyTorch by {worst:.4f}")
    licence = Path(__file__).resolve().parents[1] / "LICENSE"
    (out / "LICENSE").write_bytes(licence.read_bytes())
    print(f"{path}: {path.stat().st_size / 1e6:.1f} MB, within {worst:.2%} of PyTorch")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
