import gzip, json, pickle
from collections import Counter, defaultdict
from pathlib import Path
from dump import parse, row_fields

cards = json.loads(Path("cards.json").read_text())
name_of = {v["id"]: k for k, v in cards.items()}
for line in Path(Path("../latest-catalog-audit.dir").read_text().strip(), "catalog.tsv").read_text().splitlines():
    cid, t, f, n = line.split("\t")
    name_of.setdefault(int(cid), n)

where = defaultdict(Counter)       # (where, rel, zone) -> enums
hints = defaultdict(Counter)       # (source, kind, hint) -> count
optwhere = defaultdict(Counter)    # (kind, hint) -> where of options
static = {}                        # enum -> static fields
for f in sorted(Path("../dumps/campaign").glob("*.txt.gz")):
    text = gzip.open(f, "rt", errors="replace").read()
    tmp = Path("/tmp/claude-1004/survey.txt"); tmp.parent.mkdir(exist_ok=True, parents=True); tmp.write_text(text)
    for d in parse(tmp):
        if not d.rows:
            continue
        src = d.cards.get(d.source, (0,))[0] if d.source_kind == 2 else (d.ability_card if d.source_kind == 3 else 0)
        hints[(name_of.get(src, src), d.kind, d.hint)][f.stem.split("-")[0]] += 1
        for oid, oen in d.options[:40]:
            c = d.cards.get(oid & 0xffff)
            optwhere[(d.kind, d.hint)][c[1] if c else ("ability" if d.kind == 6 else "?")] += 1
        for cid, (e, w, o, fl) in d.cards.items():
            r = d.rows.get(cid)
            if not r or r[:4] == b"\0\0\0\0":
                continue
            rel = "self" if o == d.player else ("none" if o == -1 else "opp")
            fld = row_fields(r)
            where[(w, rel, fld["zone"])][name_of.get(e, e)] += 1
            key = (fld["ident"], fld["types"], fld["props"], r[0x2f:0x43].hex())
            static.setdefault(e, Counter())[key] += 1
pickle.dump(dict(where=where, hints=hints, optwhere=optwhere, static=static), open("survey.pkl", "wb"))
