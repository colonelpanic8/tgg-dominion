"""Map every Arena card name to its TGG catalogue entry."""
import json, re, sys
from pathlib import Path

ARENA = Path(__file__).resolve().parents[3] / "dominion-arena/data/cards"
norm = lambda s: re.sub("[^a-z0-9]", "", s.lower())
ALIASES = {"Loot": "loot_pile"}


def catalog(path):
    by = {}
    for line in Path(path).read_text().splitlines():
        cid, t, f, n = line.split("\t")
        cid = int(cid)
        if cid >> 8 == 0x14:  # set names
            continue
        by.setdefault(norm(n), (cid, int(t), int(f), n))
    return by


def build(catalog_path):
    by = catalog(catalog_path)
    out = {}
    for src in sorted(ARENA.glob("*.json")):
        if src.stem == "arcana":
            continue
        for row in json.loads(src.read_text()):
            name = row["name"]
            entry = by.get(norm(ALIASES.get(name, name)))
            if entry is None:
                sys.exit(f"no TGG card for {name}")
            out[name] = {
                "id": entry[0], "types": entry[1], "props": entry[2], "tgg": entry[3],
                "set": row["set"], "kingdom": bool(row.get("kingdom")),
                "arenaTypes": row.get("types", []),
            }
    return out


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(build(sys.argv[1]), indent=1, sort_keys=True) + "\n")
