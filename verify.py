#!/usr/bin/env python3
"""Verify both exports byte for byte and compare the ARM model's outputs."""

import json
import math
import re
import struct
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

from extract_weights import read_checkpoint
from safetensors import deserialize


def probe(checkpoint):
    return subprocess.check_output(
        [
            sys.executable,
            str(Path(__file__).with_name("run_probe.py")),
            str(checkpoint),
        ],
        text=True,
        timeout=20,
    )


def verify(source, exported):
    data = source.read_bytes()
    original = read_checkpoint(data)
    exported_data = exported.read_bytes()
    restored = dict(deserialize(exported_data))
    size = struct.unpack_from("<Q", exported_data)[0]
    header = json.loads(exported_data[8 : 8 + size])
    assert header["__metadata__"]["source_sha256"] == sha256(data).hexdigest()
    assert original.keys() == restored.keys()
    for name, (shape, values) in original.items():
        tensor = restored[name]
        assert tensor["dtype"] == "F32", name
        assert tuple(tensor["shape"]) == shape, name
        assert tensor["data"] == values, name

    actual = probe(exported)
    assert actual == probe(source), source.name
    lines = actual.splitlines()
    assert len(lines) == 4 and "policy_hint_0_card_1=" in lines[-1]
    for line in lines[:3]:
        win = re.search(r"win=\(([^,]+),([^)]+)\)", line)
        assert win
        assert math.isclose(sum(map(float, win.groups())), 1.0, abs_tol=1e-6)
    assert math.isfinite(float(lines[-1].rsplit("=", 1)[1]))
    assert len({line.split(" win=")[1] for line in lines[:3]}) == 3
    print(f"{source.name}: {len(original)} tensors matched byte for byte")
    print(actual, end="")


if __name__ == "__main__":
    work = Path(__file__).resolve().parents[1]
    for name in ("dominion", "dominion_tiny"):
        verify(
            work / f"apk/assets/assets/xbin/res/net/{name}.net2.xbin",
            work / f"model-re/checkpoints/{name}.safetensors",
        )
