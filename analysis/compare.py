"""Rebuild an agent-view from native dumps and diff arena_bot.Position against TGG's encoder."""
import gzip, struct, sys
from collections import Counter, defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arena_bot as bot
from dump import parse

NAME = {}
for n, c in sorted(bot.CARDS.items(), key=lambda kv: kv[0]):
    NAME.setdefault(c["id"], n)
WHERE = {0x3e9: "inPlay", 0x3ea: "hand", 0x3eb: "deck", 0x3ec: "discard", 0x3ee: "looking",
         0x3ef: "looking", 0x461: "tavern", 0x462: "exile"}


def view_of(d):
    rows = d.rows
    zone = lambda cid: struct.unpack_from("<I", rows[cid], 0x10)[0] if cid in rows and rows[cid][:4] != b"\0" * 4 else None
    piles = defaultdict(list)
    players = defaultdict(lambda: defaultdict(Counter))
    owned = defaultdict(Counter)
    trash = Counter()
    lands = []
    for cid, (e, w, o, fl) in d.cards.items():
        name = NAME.get(e)
        if name is None:
            return None
        if 7 <= w <= 0x21 or 0x27 <= w <= 0x47:
            piles[w].append(cid)
        elif 0x22 <= w <= 0x26:
            lands.append(name)
        elif w == 2:
            trash[name] += 1
        elif o >= 0:
            owned[o][name] += 1
            if zone(cid) != 28:
                players[o][WHERE.get(w, "setAside")][name] += 1
    supply, non = [], []
    for w, ids in sorted(piles.items()):
        top = next((c for c in ids if zone(c) in (2, 3)), None)
        if top is None:
            continue
        r = rows[top]
        ident = struct.unpack_from("<I", r, 4)[0]
        pile = {"card": NAME[ident], "count": len(ids), "types": []}
        if NAME[d.cards[top][0]] != pile["card"]:
            pile["top"] = NAME[d.cards[top][0]]
        (supply if w <= 0x21 else non).append(pile)
    hdr = struct.unpack_from("<8h", d.header, 0)
    for _ in range(hdr[1]):
        supply.append({"card": "Copper", "count": 0, "types": []})
    ps = []
    for p in range(len(d.players)):
        P = d.players[p]
        z = players[p]
        other = {k: {"count": sum(v.values()), "known": dict(v), "unknown": 0}
                 for k, v in z.items() if k not in ("hand", "deck", "discard", "inPlay")}
        zone_ = lambda k: {"count": sum(z[k].values()), "known": dict(z[k]), "unknown": 0}
        ps.append({"index": p, "name": f"P{p}", "vp": -struct.unpack_from("<h", P, 0x42)[0],
                   "hand": zone_("hand"), "deck": zone_("deck"), "discard": zone_("discard"),
                   "inPlay": zone_("inPlay"), "otherZones": other,
                   "owned": {"known": dict(owned[p]), "unknown": 0},
                   "tokens": {"coffers": struct.unpack_from("<h", P, 0xc)[0],
                              "villagers": struct.unpack_from("<h", P, 0x10)[0],
                              "debt": struct.unpack_from("<h", P, 0xe)[0],
                              "favors": struct.unpack_from("<h", P, 0x12)[0],
                              "vpTokens": struct.unpack_from("<h", P, 0x18)[0]},
                   "counters": {}})
    a = d.players[d.active]
    act, buys, coins, pots = struct.unpack_from("<4h", a, 0)
    return {"seat": d.player, "you": ps[d.player], "opponents": [q for q in ps if q["index"] != d.player],
            "supply": supply, "nonSupply": non,
            "landscapes": [{"card": n, "kind": "event", "types": []} for n in lands],
            "trash": {"count": sum(trash.values()), "known": dict(trash), "unknown": 0},
            "turn": {"number": hdr[5], "player": d.active, "actions": act, "buys": buys,
                     "coins": coins, "potions": pots},
            "game": {"kingdom": [], "landscapes": lands}, "decision": {}}


def row_key(r):
    return (r[0:0x14].hex(), r[0x14:0x1a].hex(), struct.unpack_from("<h", r, 0x1a)[0], r[0x1c:0x24].hex(), r[0x2c:0x68].hex())


FIELDS = ["enum/ident/types/props/zone", "owners", "rank", "flags1c", "tokens"]


def compare(d, report):
    v = view_of(d)
    if v is None:
        report["skipped"] += 1
        return
    pos = bot.Position(v)
    mine = Counter()
    for row in range(1, pos.count):
        r = bytes(pos.data[0x18 + row * 104: 0x18 + (row + 1) * 104])
        mine[row_key(r)] += 1
    native = Counter(row_key(r) for r in d.rows.values() if r[:4] != b"\0" * 4)
    # source-card flag isn't set by Position without a decision: ignore 0x1f
    strip = lambda c: Counter({(k[0], k[1], k[2], k[3][:6] + "00" + k[3][8:], k[4]): n for k, n in c.items()})
    mine, native = strip(mine), strip(native)
    report["decisions"] += 1
    if mine == native:
        report["rows equal"] += 1
    else:
        extra, missing = mine - native, native - mine
        for k in list(missing.elements())[:3]:
            near = [m for m in extra if m[0] == k[0]]
            diff = [FIELDS[i] for i in range(5) if near and near[0][i] != k[i]] if near else ["absent"]
            report["diff " + "/".join(diff)] += 1
            if len(report["examples"]) < 12:
                report["examples"].append((k, near[:1], diff))
    hm, hn = bytes(pos.data[:16]), d.header[:16]
    report["header equal" if hm == hn else "header differs"] += 1
    if hm != hn and len(report["hexamples"]) < 5:
        report["hexamples"].append((struct.unpack("<8h", hm), struct.unpack("<8h", hn)))
    for p in range(len(d.players)):
        pm = bytes(pos.data[bot.PLAYER_OFFSET + p * 68: bot.PLAYER_OFFSET + (p + 1) * 68])
        pn = d.players[p]
        for off in range(0, 68, 2):
            if pm[off:off + 2] != pn[off:off + 2] and off not in (0x24, 0x26, 0x28, 0x2a):
                report[f"player field 0x{off:02x}"] += 1
        for off in (0x24, 0x28):
            a, b = struct.unpack_from("<f", pm, off)[0], struct.unpack_from("<f", pn, off)[0]
            if abs(a - b) > 1e-4:
                report[f"player field 0x{off:02x}"] += 1


if __name__ == "__main__":
    report = Counter(); report["examples"] = []; report["hexamples"] = []
    for path in sys.argv[1:]:
        text = gzip.open(path, "rt", errors="replace").read() if path.endswith(".gz") else Path(path).read_text()
        tmp = Path("/tmp/claude-1004/cmp.txt"); tmp.write_text(text)
        for d in parse(tmp):
            if d.rows:
                compare(d, report)
    ex, hx = report.pop("examples"), report.pop("hexamples")
    for k, v in sorted(report.items()): print(k, v)
    for e in ex: print(e)
    for e in hx: print("header mine/native", e)
