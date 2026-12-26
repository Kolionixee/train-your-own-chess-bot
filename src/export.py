#!/usr/bin/env python3
"""Converts net.pt into net.bin for the C++ engine.

python export.py              # net.pt -> net.bin
python export.py small.pt     # small.pt -> small.bin
"""
import struct
import sys
from pathlib import Path

import torch

source = sys.argv[1] if len(sys.argv) > 1 else "net.pt"
state = torch.load(source, map_location="cpu", weights_only=True)
w0 = state["input.weight"][:768]  # the last row is the "empty slot"
target = str(Path(source).with_suffix(".bin"))
with open(target, "wb") as out:
    out.write(b"NET1" + struct.pack("<ii", w0.shape[1], state["rest.1.weight"].shape[0]))
    for tensor in (w0, state["rest.1.weight"], state["rest.1.bias"],
                   state["rest.3.weight"], state["rest.3.bias"]):
        out.write(tensor.numpy().astype("<f4").tobytes())
print(f"{source} -> {target}")
