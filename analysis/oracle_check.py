"""Replay native decisions through the stream oracle: does argmax match the native answer?"""
import gzip, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import arena_bot as bot
from compare import view_of, NAME
from dump import parse

def native_state(d):
    s = bytearray(bot.STATE_BYTES)
    s[:0x18] = d.header
    for row, r in d.rows.items():
        s[0x18 + row * 104: 0x18 + (row + 1) * 104] = r
    for p, b in d.players.items():
        s[bot.PLAYER_OFFSET + p * 68: bot.PLAYER_OFFSET + (p + 1) * 68] = b
    return s

def main(paths, limit=400):
    res = Counter()
    with bot.Oracle(Path(__file__).resolve().parents[1] / "checkpoints/dominion.safetensors") as o:
        for path in paths:
            Path("/tmp/claude-1004/oc.txt").write_text(gzip.open(path, "rt", errors="replace").read() if path.endswith(".gz") else Path(path).read_text())
            for d in parse("/tmp/claude-1004/oc.txt")[:limit]:
                if d.kind != 1 or d.maximum != 1 or not d.rows:
                    continue
                state = native_state(d)
                opts = [[oid & 0xffff] for oid, _ in d.options]
                sels = [([], [], 0, 0, 0)] if d.minimum == 0 else []
                sels += [(r, [], 0, 0, 0) for r in opts]
                src = d.source & 0xffff if d.source_kind == 2 else 0
                _, scores = o.score(state, d.player, d.hint, src, sels, False)
                best = max(range(len(sels)), key=scores.__getitem__)
                pick = sels[best][0]
                ans = [a & 0xffff for a in d.answer]
                res[(d.hint, pick == ans)] += 1
    print(sorted(res.items()))

if __name__ == "__main__":
    main(sys.argv[1:])


def mine(paths, limit=400, verbose=False):
    res = Counter()
    with bot.Oracle(Path(__file__).resolve().parents[1] / "checkpoints/dominion.safetensors") as o:
        for path in paths:
            Path("/tmp/claude-1004/oc.txt").write_text(gzip.open(path, "rt", errors="replace").read() if path.endswith(".gz") else Path(path).read_text())
            for d in parse("/tmp/claude-1004/oc.txt")[:limit]:
                if d.kind != 1 or d.maximum != 1 or not d.rows or d.hint not in (1, 3):
                    continue
                v = view_of(d)
                pos = bot.Position(v)
                options = [{"card": NAME[e], "zone": "pile" if d.hint == 3 else "hand", "action": "x"} for _, e in d.options]
                rows = pos.candidates(options, None)
                sels = [([], [], 0, 0, 0)] if d.minimum == 0 else []
                sels += [([r], [], 0, 0, 0) for r in rows]
                names = ([None] if d.minimum == 0 else []) + [NAME[e] for _, e in d.options]
                _, scores = o.score(pos.data, d.player, d.hint, 0, sels, False)
                best = max(range(len(sels)), key=scores.__getitem__)
                ans = [NAME[d.cards[a & 0xffff][0]] for a in d.answer]
                ok = [names[best]] == ans or (names[best] is None and not ans)
                res[(d.hint, ok)] += 1
                if verbose and not ok:
                    print(d.round, d.hint, names[best], ans, [f"{n}:{s:.2f}" for n, s in zip(names, scores)][:12])
    print(sorted(res.items()))
