#!/usr/bin/env python3
"""Export a local TGG Dominion NET2 checkpoint as lossless F32 safetensors."""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path


def read_checkpoint(data):
    if data[:24] != struct.pack("<4s5I", b"KCPX", 7, 1, 36, 2, 0x5ABD63A3):
        raise ValueError("expected a single NET2 asset in a version-7 KCPX container")
    start, size = struct.unpack_from("<II", data, 24)
    if start < 36 or start + size != len(data):
        raise ValueError("invalid asset bounds")
    payload = memoryview(data)[start:]
    table, count = struct.unpack_from("<QQ", payload)
    record = struct.Struct("<5Q")
    table_end = table + count * record.size
    if not count or table < 16 or table_end > size:
        raise ValueError("invalid tensor table bounds")

    previous_end = table_end
    tensors = {}
    for index in range(count):
        name_at, shape_at, rank, values_at, elements = record.unpack_from(
            payload, table + index * record.size
        )
        values_end = values_at + elements * 4
        if not (
            rank <= 2
            and previous_end <= name_at < shape_at
            and shape_at + rank * 4 <= values_at
            and values_end <= size
        ):
            raise ValueError(f"invalid bounds for tensor {index}")
        raw_name = bytes(payload[name_at:shape_at])
        name, terminator, _ = raw_name.partition(b"\0")
        if not name or not terminator:
            raise ValueError(f"invalid name for tensor {index}")
        name = name.decode("ascii")
        if name in tensors or name == "__metadata__":
            raise ValueError(f"duplicate or reserved tensor name {name}")
        shape = struct.unpack_from(f"<{rank}I", payload, shape_at)
        if not elements or math.prod(shape) != elements:
            raise ValueError(f"invalid shape for {name}")
        tensors[name] = (shape, payload[values_at:values_end])
        previous_end = values_end
    if previous_end != size:
        raise ValueError("unexpected bytes after tensor data")
    return tensors


def export(source, destination):
    data = source.read_bytes()
    tensors = read_checkpoint(data)
    header = {
        "__metadata__": {
            "source": source.name,
            "source_sha256": hashlib.sha256(data).hexdigest(),
        }
    }
    offset = 0
    for name, (shape, values) in tensors.items():
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [offset, offset + len(values)],
        }
        offset += len(values)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with destination.open("xb") as output:
        output.write(struct.pack("<Q", len(encoded)))
        output.write(encoded)
        for _, values in tensors.values():
            output.write(values)
    print(f"{destination}: {len(tensors)} tensors, {offset // 4:,} float32 values")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.source, args.destination)
