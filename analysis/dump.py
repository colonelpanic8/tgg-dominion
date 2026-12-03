"""Parse --encode-dump output of the native probe."""
import struct
from dataclasses import dataclass, field


@dataclass
class Decision:
    round: int
    active: int
    player: int
    kind: int
    hint: int
    source_kind: int
    source: int
    minimum: int
    maximum: int
    size: int
    ability_card: int
    options: list  # (card id, enum)
    yield_bytes: bytes = b""
    cards: dict = field(default_factory=dict)  # id -> (enum, where, owner, flags)
    header: bytes = b""
    rows: dict = field(default_factory=dict)  # row -> bytes
    players: dict = field(default_factory=dict)
    answer: list = field(default_factory=list)


def parse(path):
    out = []
    cur = None
    with open(path, errors="replace") as f:
        for line in f:
            tag, _, rest = line.rstrip("\n").partition(" ")
            if tag == "Y":
                parts = rest.split()
                nums = list(map(int, parts[:11]))
                opts = [tuple(map(int, p.split(":"))) for p in parts[11:]]
                cur = Decision(*nums, opts)
                out.append(cur)
            elif cur is None:
                continue
            elif tag == "G":
                cur.yield_bytes = bytes.fromhex(rest)
            elif tag == "C":
                for i, item in enumerate(rest.split(), 1):
                    e, w, o, fl = item.split(":")
                    cur.cards[i] = (int(e), int(w), int(o), int(fl))
            elif tag == "S":
                cur.header = bytes.fromhex(rest)
            elif tag == "R":
                n, hx = rest.split()
                cur.rows[int(n)] = bytes.fromhex(hx)
            elif tag == "P":
                n, hx = rest.split()
                cur.players[int(n)] = bytes.fromhex(hx)
            elif tag == "A":
                cur.answer = list(map(int, rest.split()))
    return out


def row_fields(r):
    enum, ident, types, props, zone = struct.unpack_from("<5I", r, 0)
    owners = r[0x14:0x1a]
    rank = struct.unpack_from("<h", r, 0x1A)[0]
    return dict(enum=enum, ident=ident, types=types, props=props, zone=zone,
                owners=owners.hex(), rank=rank, extra=r[0x1c:].hex())
