"""Run native encode dumps over kingdoms covering every card and landscape."""
import gzip, json, random, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT.parent / "apk/assets/assets/xbin/res/net/dominion.net2.xbin"
LANDSCAPE = {"Event", "Landmark", "Project", "Way", "Ally", "Trait", "Prophecy"}
cards = json.loads((ROOT / "analysis/cards.json").read_text())
arena = {}
for src in Path(__file__).resolve().parents[3] / "dominion-arena/data/cards".glob("*.json"):
    for row in json.loads(src.read_text()):
        arena[row["name"]] = row


def plan(seed=0, repeat=1):
    rng = random.Random(seed)
    games = []
    sets = sorted({v["set"] for v in cards.values()})
    for s in sets:
        kingdom = [n for n, v in cards.items() if v["set"] == s and v["kingdom"]
                   and not arena[n].get("unimplemented")]
        lands = [n for n, v in cards.items() if v["set"] == s and LANDSCAPE & set(v["arenaTypes"])]
        for r in range(repeat):
            rng.shuffle(kingdom)
            rng.shuffle(lands)
            groups = [kingdom[i:i + 10] for i in range(0, len(kingdom), 10)]
            if len(groups[-1]) < 10:
                groups[-1] += [c for c in kingdom if c not in groups[-1]][: 10 - len(groups[-1])]
            single = {"Ally", "Prophecy"}
            plain = [l for l in lands if not single & set(cards[l]["arenaTypes"])]
            special = {k: [l for l in lands if k in cards[l]["arenaTypes"]] for k in single}
            n = max(len(groups), -(-len(plain) // 3), *(len(v) for v in special.values()))
            for i in range(n):
                g = groups[i % len(groups)]
                ls = plain[i * 3:(i + 1) * 3]
                for v in special.values():
                    if v:
                        ls.append(v[i % len(v)])
                games.append((f"{s}-{r}-{i}", g, ls[:4]))
    return games


def run(game, rounds, out):
    name, kingdom, lands = game
    path = out / f"{name}.txt.gz"
    if path.exists():
        return name, "skip"
    cmd = [sys.executable, str(ROOT / "run_probe.py"), str(WEIGHTS), "--encode-dump", "--rounds",
           str(rounds), "--seed", str(abs(hash(name)) % 100000), "--kingdom-ids",
           *[str(cards[c]["id"]) for c in kingdom]]
    if lands:
        cmd += ["--landscape-ids", *[str(cards[c]["id"]) for c in lands]]
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        f.write(f"# {name} kingdom={kingdom} landscapes={lands}\n")
        f.flush()
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=1800)
        f.write(p.stdout)
    tmp.rename(path)
    tail = p.stdout.strip().splitlines()[-1:] or [""]
    return name, f"rc={p.returncode} {tail[0][:120]}"


if __name__ == "__main__":
    out = ROOT / "dumps/campaign"
    out.mkdir(parents=True, exist_ok=True)
    games = plan(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
    (out / "plan.json").write_text(json.dumps(games, indent=1))
    print(len(games), "games", flush=True)
    with ThreadPoolExecutor(16) as pool:
        for name, status in pool.map(lambda g: run(g, 16, out), games):
            print(name, status, flush=True)
