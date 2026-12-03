#!/usr/bin/env python3
"""Run the ARM inference function against a local checkpoint in a networkless sandbox."""

import argparse
import json
import os
import struct
import subprocess
from hashlib import sha256
from pathlib import Path

from extract_weights import read_checkpoint


def checkpoint_payload(path):
    data = path.read_bytes()
    if path.suffix == ".xbin":
        read_checkpoint(data)
        start = struct.unpack_from("<I", data, 24)[0]
        return data[start:]

    from safetensors import deserialize

    tensors = deserialize(data)
    record = struct.Struct("<5Q")
    payload = bytearray(
        struct.pack("<QQ", 16, len(tensors)) + bytes(record.size * len(tensors))
    )
    for index, (name, tensor) in enumerate(tensors):
        shape, values = tensor["shape"], tensor["data"]
        if tensor["dtype"] != "F32" or len(shape) > 2:
            raise ValueError(f"unsupported tensor {name}")
        name_at = len(payload)
        payload.extend(name.encode("ascii") + b"\0")
        payload.extend(bytes(-len(payload) % 4))
        shape_at = len(payload)
        payload.extend(struct.pack(f"<{len(shape)}I", *shape))
        values_at = len(payload)
        payload.extend(values)
        record.pack_into(
            payload,
            16 + record.size * index,
            name_at,
            shape_at,
            len(shape),
            values_at,
            len(values) // 4,
        )
    return payload


def run(path, mode, iterations=None, rounds=None, seed=42, opening_coins=0, kingdom=()):
    work = Path(__file__).resolve().parents[1]
    qemu_store = (work / "sysimg/qemu-path").read_text().strip()
    qemu = qemu_store + "/bin/qemu-arm"
    library = work / "libTGGAndroid.so"
    if sha256(library.read_bytes()).hexdigest() != LIBRARY_SHA256:
        raise ValueError("the probe requires the libTGGAndroid.so from build 1.0.3315")

    fd = os.memfd_create("dominion-net2")
    with os.fdopen(fd, "wb", closefd=False) as checkpoint:
        checkpoint.write(checkpoint_payload(path))
    os.lseek(fd, 0, os.SEEK_SET)
    os.set_inheritable(fd, True)
    command = [
        "bwrap",
        "--unshare-all",
        "--die-with-parent",
        "--clearenv",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
        "--ro-bind",
        str(work / "sysimg/root/system"),
        "/system",
        "--ro-bind",
        str(work / "model-re/probe/oracle"),
        "/oracle",
        "--ro-bind",
        str(library),
        "/libTGGAndroid.so",
        "--ro-bind-data",
        str(fd),
        "/checkpoint",
    ]
    paths = subprocess.check_output(
        ["nix-store", "-qR", qemu_store], text=True
    ).splitlines()
    for item in paths:
        command += ["--ro-bind", item, item]
    command += ["--", qemu, "/oracle"]
    if mode:
        command.append(mode)
    if mode not in (None, "--cards", "--stream"):
        budget = (
            iterations
            if iterations is not None
            else (12 if mode == "--search-smoke" else 36)
        )
        command.extend(map(str, (budget, rounds or 0, seed, opening_coins, *kingdom)))
    os.execvp(command[0], command)


LIBRARY_SHA256 = "e9d6307a43afea655c788fe6ddd6512960e692cb2697f402d77a27d543ba7f83"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--stream", action="store_const", const="--stream", dest="mode")
    modes.add_argument("--cards", action="store_const", const="--cards", dest="mode")
    modes.add_argument(
        "--search-smoke", action="store_const", const="--search-smoke", dest="mode"
    )
    modes.add_argument(
        "--search-game", action="store_const", const="--search-game", dest="mode"
    )
    for comparison in (
        "--policy-vs-search",
        "--search-vs-policy",
        "--play-native",
        "--search-opening",
        "--encode-dump",
    ):
        modes.add_argument(
            comparison, action="store_const", const=comparison, dest="mode"
        )
    parser.add_argument("--iterations", type=int)
    parser.add_argument(
        "--rounds", type=int, help="score a comparison at an early cutoff"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kingdom-ids", nargs=10, type=int, default=())
    parser.add_argument("--landscape-ids", nargs="+", type=int, default=())
    parser.add_argument("--opening-coins", type=int, choices=range(2, 6))
    parser.add_argument("--players", type=int, choices=range(2, 7),
                        help="table size for --encode-dump")
    args = parser.parse_args()
    if args.iterations is not None and (
        args.mode in (None, "--cards", "--stream") or not 1 <= args.iterations <= 10000
    ):
        parser.error("--iterations requires a search mode and a value from 1 to 10000")
    if args.rounds is not None and (
        args.mode not in ("--search-vs-policy", "--policy-vs-search", "--encode-dump")
        or not 1 <= args.rounds <= 99
    ):
        parser.error("--rounds requires a comparison mode and a value from 1 to 99")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must fit in an unsigned 32-bit integer")
    if args.kingdom_ids:
        allowed = {
            card["id"]
            for card in json.loads(
                Path(__file__).with_name("tables").joinpath("cards.json").read_text()
            ).values()
        }
        if (
            args.mode in (None, "--cards", "--stream", "--play-native")
            or len(set(args.kingdom_ids)) != 10
            or not allowed.issuperset(args.kingdom_ids)
        ):
            parser.error(
                "--kingdom-ids requires a search mode and ten distinct TGG card IDs"
            )
    if args.players and args.mode != "--encode-dump":
        parser.error("--players requires --encode-dump")
    if bool(args.opening_coins) != (args.mode == "--search-opening"):
        parser.error("--opening-coins and --search-opening must be used together")
    run(
        args.checkpoint,
        args.mode,
        args.iterations,
        args.rounds,
        args.seed,
        args.opening_coins or args.players or 0,
        (*args.kingdom_ids, *args.landscape_ids[:4]),
    )
