"""Export the network to ONNX with free height and width. The decoding stays outside the graph (decode.py)."""
from __future__ import annotations

from pathlib import Path


def export(net, path, opset: int = 17) -> None:
    import torch
    net = net.eval().cpu()
    x = torch.zeros(1, 3, 96, 128)
    axes = {"image": {0: "n", 2: "h", 3: "w"}, "heat": {0: "n", 2: "h4", 3: "w4"}, "offsets": {0: "n", 2: "h4", 3: "w4"}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(net, (x,), str(path), input_names=["image"], output_names=["heat", "offsets"], dynamic_axes=axes,
                      opset_version=opset, dynamo=False)
