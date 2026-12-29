# TGG Dominion model extraction

The Android 1.0.3315 asset pack contains both checkpoints under
`apk/assets/assets/xbin/res/net/`. The app's AI initialization selects
`dominion.net2.xbin` for Hard. The same checkpoint serves Medium. Easy
and Very Easy select `dominion_tiny.net2.xbin`. This comes from the
difficulty keys in `GetAILevelKey` and the asset passed to `LoadWeightsTGG`
by `DomAIInitOne`. Each difficulty also sets its search configuration.

| Export | Tensors | Float32 values | Card embedding shape |
| --- | ---: | ---: | --- |
| `checkpoints/dominion.safetensors` | 78 | 2,237,138 | 8192 × 256 |
| `checkpoints/dominion_tiny.safetensors` | 58 | 298,434 | 8192 × 32 |

The export preserves tensor names, shapes, order, and little-endian data.
The source SHA-256 is in the safetensors metadata. The model archive and
the Android library live in this work directory.

## Reproduce

From `~/projects/tgg-dominion`, use fresh output paths when exporting.

```sh
mkdir -p model-re/checkpoints
for stem in dominion dominion_tiny; do
    python3 model-re/extract_weights.py \
      "apk/assets/assets/xbin/res/net/${stem}.net2.xbin" \
      "model-re/checkpoints/${stem}.safetensors"
done

bash model-re/build_probe.sh
nix-shell -p 'python314.withPackages (ps: [ ps.safetensors ])' \
  --run 'python model-re/verify.py'
```

The verifier opens both exports with the safetensors library and checks
every tensor against the original bytes. The probe also runs the original
`ComputeNet` and `ComputePolicy` entry points on each checkpoint before
and after conversion. The model receives three synthetic two-player
fixtures, including a Copper supply row and a raw policy input. Loading
the library uses an isolated filesystem, PID namespace and network
namespace. Clang and LLD build the small probe against the existing
Android system libraries.

The base APK, ARMv7 split and asset split passed Android v1, v2 and v3
signature verification with the same signing certificate. The library and
model files match their signed archive entries byte for byte. The APK
bundle was obtained from APKPure. The signer was not independently matched
to a Google Play install.

## Play in Dominion Arena

`tgg/` (`tgg-bot`, Rust) plays Arena token seats from every set Arena implements except
Arcana, with any landscapes, Shelters, Colonies and non-Supply piles, for two to six
players. It reads the seat's authorized `agent-view@2`, encodes it as TGG's
`StateInput`, and answers with legal option indices through Arena's HTTP API. `net.rs`
is a port of TGG's `ComputeNet` and `ComputePolicy`: it reads the full checkpoint once and
scores candidates in the bot's own process.

The flake builds it against its `dominion-arena` input (follow your server's, so the
saved games it reads are the same build's) and wraps it with the probe, qemu-arm and
bubblewrap:

```sh
nix build github:colonelpanic8/tgg-dominion   # result/bin/tgg-bot
nix run github:colonelpanic8/tgg-dominion -- check --work /path/to/tgg-dominion
```

`check` compares the port with the original library, which `probe/oracle` runs under
qemu-arm in a sandbox with no network. `--emulated` plays with the library in place of the
port, as the bot used to.

The probe links against stand-ins for Android's libc and libdl (`probe/stubs`), so
building needs none of the app's files. They are never packaged: `--work` (else
`$TGG_DOMINION_DIR`, else `~/projects/tgg-dominion`) is a directory with
`apk/assets/assets/xbin/res/net/dominion.net2.xbin`, which is all that playing needs, and
for `check` and `--emulated` also `libTGGAndroid.so` from the Android 1.0.3315 build and
`sysimg/root/system` (an Android system image's `/system`). For
development, the crate's path dependencies expect a dominion-arena checkout beside this
project (`../../dominion-arena` from the repository root):

```sh
cd tgg && nix develop ~/projects/dominion-arena -c cargo build --release
```

Without the flake's wrapper, `tgg-bot` looks for the probe at `<work>/model-re/probe/oracle`
(`./build_probe.sh`) and for qemu-arm's store path in `<work>/sysimg/qemu-path`.

The Python bridge it replaced was retired once the port gave the same network requests
and answers at all 3327 decisions of 16 random all-set games (`tgg-bot parity`).

### Tables

[`tables/cards.json`](tables/cards.json) maps every Arena card name (846 of them) to its
TGG card ID, its pile's ID (a split or mixed pile's member is encoded with the pile's),
type and property flags, printed VP and the Artifacts it brings. `tgg-bot check` compares every
ID with the library's `DomExpGet`. Arena's Loot randomizer is
TGG's `loot_pile`. [`tables/hints.json`](tables/hints.json) is the `DomChoiceAIHint`
each card's native script passes, by choice kind, and
[`tables/oks.json`](tables/oks.json) the `DomOKTypeEnum` values of each card's "choose"
modes in printed order. Both come from the native dumps below; a card they lack falls
back to its purpose's usual hint, and a mode choice without OK values to a fixed rule.

### What goes to the model

| Arena decision | Native form scored |
| --- | --- |
| Action / Night move | hint 1, the card to play; ending the phase is the empty selection |
| Buy move | hint 3, the pile's or landscape's row; Treasures are played first, Debt paid, Coffers spent toward $5/6/8/11 |
| Cards (trash, discard, top-deck, pass, ...) | the source card's own hint, up to 128 distinct selections |
| Ordering | hint 56 as a list choice |
| Gain from a pile | hint 12; other pile choices hint 51 |
| Way | hint 24, the Way's row, or the empty selection to play the card as itself |
| A card's "choose" modes | hint 48 with the modes' OK values |
| Name a card | hint 27 with the named card |
| Triggers, reactions, yes/no, numbers | fixed rules |

A decision the bridge can't model is answered with the least legal answer (end the
phase, decline, the first options) and counted under `fallback` in the stats.

### Running a seat

```sh
tgg-bot new http://127.0.0.1:PORT --sets Seaside Empires
DOMINION_SEAT_TOKEN=... tgg-bot join http://127.0.0.1:PORT
```

`new` makes a game and prints a private human seat link; `--kingdom` and `--landscapes`
take comma-separated names, `--players` sets the table size, `--turn-limit` ends a game
after that many turns per player (60 by default; the policy can loop forever, e.g.
trashing its whole deck) and `--self-play` plays every seat. `join` plays the seat of
`DOMINION_SEAT_TOKEN` (the URL may come from `DOMINION_SERVER`, as Arena's runner
starts an external agent). `--verbose` prints the chosen moves and each search,
`tgg-bot match URL OUTDIR --a FLAGS --b FLAGS` plays two flag sets against each other on
fresh random games, seats alternating. `tgg-bot check` checks the card table against the
library's catalogue and the ported network against the library's over the positions of
random games. `tgg-bot bench --seed N` times searches in random games. `tgg-bot review GAME.json SEAT` replays a finished saved game and
prints the policy's preferences beside each answer the seat played.

To offer it in Arena's lobby and agent pickers, configure it as an external agent of
the server's runner (dominion-arena README, "External program agents"):

```toml
[[agents]]
name = "TGG Search"
program = "external"
command = "/nix/store/...-tgg-bot-0.1.0/bin/tgg-bot"
args = ["--work", "/path/to/tgg-dominion", "--search-iterations", "800",
        "--state-dir", "/var/lib/dominion/games", "join"]
```

### Encoding, checked against the native encoder

`--encode-dump` (on `run_probe.py`, with `--rounds`, `--seed`, `--kingdom-ids` and
`--landscape-ids`) plays the original engine with the policy on both seats and prints,
at each decision, the yield, every card's `DomWhere`, owner and flags, and the
`StateInput` that `FUN_0044ae80` builds for the deciding player.
`analysis/campaign.py` runs 124 such games covering every kingdom card and landscape;
`analysis/survey.py` tabulates them; `analysis/compare.py` rebuilds an agent view from
each dump and diffs `Position` against the native rows; `analysis/oracle_check.py`
replays native decisions through the stream oracle. Some native games crash in QEMU
after the game ends or at Allies' and Rising Sun's setup; their dumps are kept up to
the crash.

What the dumps established, and the bridge now does:

- Zones: in play 6, hand 7, deck 8, discard 9, trash 1, Supply 2, non-Supply piles and
  unclaimed Artifacts 3, landscapes 4, revealed or looked-at cards 10, set aside 11,
  Durations kept from an earlier turn 12, Tavern 15, Exile 16, owned cards whose place
  the viewer doesn't know 28 (with bytes 0x1d and 0x1e set). Cards a lasting effect
  holds use the holder's zone (Haven 21, Archive 25, ...). The Base/Intrigue bridge
  had used deck 6, discard 1, in play 9 and trash 4.
- Player rows: actions, buys, coins, potions at 0..6 (the old bridge put buys at 6);
  Coffers 0xc, Debt 0xe, Villagers 0x10, Favors 0x12, VP tokens 0x18; hand size 0x1a;
  only 0x3e marks the active player.
- Pile tokens: Embargo 0x44, Trade Route 0x46, VP 0x48, Debt 0x4a; a Prophecy's Suns
  0x4e.
- The second card ID is the pile's: Knights, Castles and split piles carry theirs.

With a view rebuilt from the dump, `Position` reproduces the native rows except where
the native viewer flags an opponent's discards as unseen, and replaying native play
and buy decisions through either the native rows or `Position` gives the native answer
in all 54 cases checked.

### Lookahead

The policy alone is weak. Native policy-only self-play (the probe's `prior` on both
seats) buys Curses with $0 and scores −3–1 after 16 rounds of a Chapel/Witch Base game.
TGG's Hard AI runs 800 MCTS iterations over that prior (`DomAIInitOne`, difficulty 2);
its easier settings instead switch on fixed nudges applied after the prior
(`FUN_00456720`: config 0x28 adds −999 to buying a Curse, 0x7c delays Victory cards,
0x80/0x81 handicaps; Hard has them all off). The policy-only bridge applies the one of
those that only removes a mistake: buying or gaining a Curse gets −999. The search
leaves it off, as Hard does. The retired Python bridge's `--lookahead` tried a one-ply stand-in for the search: for each buy or
gain it can write down (the card into the discard pile, the pile one smaller, coins and
buys spent), it asks the value head for the seat's win chance after it and takes the
best, leaving Events and Projects to the policy. The value head barely tells those
states apart (it preferred Copper to Moat and Militia to Province), and in 9 random
all-set games against the policy alone it went 3–6 with a mean margin of −18 VP, so it
is off by default. Real strength needs TGG's search over a simulator, which for Arena
games means either a native `DomGame` built from each Arena view or the network run
outside QEMU against Arena's own engine.

### Search over Arena's engine

`--search-iterations N --state-dir DIR` runs TGG's own search, as its Hard AI does,
at every decision where the bridge would weigh more than one answer; N is Hard's
budget, 800. It is a port of `MCTS_CreateRoot`, `MCTS_Run`, `MCTS_MakeDecision`, the
backup (`FUN_0044e0f4`) and `MCTS_ExtractBest`, with `DomAIInitOne`'s settings for
difficulty 2 (`search::HARD`), read from the decompiled library:

- One tree of information sets per game and seat, kept between the seat's decisions (a
  node reached before is reused as the root, with its visits). A node is what the
  searching seat knows at a decision, with who decides it; a move's edge leads to a
  child per outcome it had, and its value is the children's, weighted by visits.
- Each simulation starts from one of 75 worlds the seat can't tell from the real one
  (TGG reseeds from 75 streams by simulation number), sampled from the server's saved
  game: within each of the seat's knowledge groups (cards it can't tell apart, e.g. the
  opponent's hand and deck, or its own deck) the identities are permuted, groups of one
  family pooled, in the game and the knowledge alike, and the random generator is
  reseeded, so draws and shuffles differ between worlds. An opponent's node has the
  answers of every world it was reached in; a simulation picks among those its world
  allows.
- Selection is PUCT with c_base 19652 and c_init 0.8218 over the softmax of TGG's policy
  scores. An unvisited answer starts at the node's value, less 0.2·√(prior already
  visited) unless it has the highest prior. At the root an answer visited fewer than
  √(2·prior·visits) times gets +1 (forced playouts). An answer whose every outcome is a
  won ending gets +10/steps at the searcher's node and −1 at the opponent's. On turns
  after the root's, only buying, trashing and gaining (hints 3, 7, 9, 12) are searched;
  other decisions there take the highest prior.
- A position's utility per seat is the network's win chance plus 0.09·asinh(its score
  output), +0.1 for a certain win; a finished game's uses the VP margin to the leader
  (or the leader's lead). Leaves are valued from the searching seat's view.
- The budget is network evaluations: N·(1 + 4·0.35), at least two per answer, at most
  three times that in simulations, and none beyond two per answer for a Way. Root
  answers that can no longer catch the most visited one are pruned, and the search stops
  once fewer than two remain. The answer played is the most visited (of the proven ones,
  if any), ties to the better value.

Where Arena differs from TGG's engine: candidates are the bridge's (fixed-rule
decisions branched with the rule's pick at prior 0.5), and an opponent's priors come
from the network on that opponent's view of the world, where TGG encodes its search from
the searcher's. `--search-threads` (default 8) share the tree, with a virtual loss on paths in flight; one thread searches exactly as
TGG does, in order. Search runs in two-player games; with more players the policy plays.
`DIR` may be `host:/path` to read a remote server's state over ssh.

The search reads the server's saved game, so it runs only where the bridge can read the
state directory, and its honesty rests on the permutation: the seat's groups, and so
what it may know, come from the server's own knowledge model. Where a group is "some of
a family's identities" the pool's true multiset is kept, which can say a little more
than the seat knows.

### Test runs

Against the policy alone on 8 random all-set kingdoms (seeds 2000–2007, seats
alternating): the earlier 8-world search (400 iterations over 8 worlds) went 5–3 in its
first version (c_init 1.25, fixed-rule decisions not branched), 6–1 with a tie at c_init
0.6 (+23 VP a game on average), and 6–2 after porting to Rust. The TGG Hard search port
(800 evaluations, 75 sampled worlds in one shared tree, 8 threads) went 7–1 on the same
8 seeds (+24.5 VP a game on average; 811 searched decisions, 190 overrides, no search
errors, world mismatches, fallbacks or refused answers). On two Base kingdoms at $3 and
$4 openings (4 positions), it picked the same opening buys as TGG's native
`--search-opening` (Chapel/$3, Chapel/$4; Silver/$3, Militia/$4).

Against Sol High (Arena's direct OpenAI agent, `gpt-6.2-sol` at high effort) through
Arena's own runner, `tgg-bot` as an external agent at 400 iterations over 8 worlds went
4–4 on 8 random all-set kingdoms (seeds 3000–3007, seats alternating). Its wins were close (48–47, 31–28, 41–33, 33–28); two of its
losses were collapses where TGG's network misjudged the kingdom (12–36: a thin
trashing deck against fast Provinces; 0–52: Asceticism thrice, Displace into eight
Havens, never a Province), which `tgg-bot review` showed came from the policy's own
preferences rather than from search.

On a private test server, 10 two-player self-play games dealt from every
set finished with no fallback answers and no refused answers; 3-, 4- and 6-player games
finished too. Before the stream oracle accepted viewers above seat 1, every
decision of seats 2 and up fell back to ending the phase.

## Play against TGG’s native tree search

The native probe starts an offline two-player Base game using the original
Android rules engine. The AI evaluates moves with the full model and the
original `MCTS_CreateRoot`, `MCTS_Run` and `MCTS_ExtractBest` functions.
Its small terminal interface shows your hand, the Supply and the engine’s
choices for the fixture kingdom. Cards from the Supply are marked in the
menu. Type numbers separated by spaces, leave the line blank to skip an
optional choice, or type `q` to quit.

```sh
bash model-re/build_probe.sh
weights=apk/assets/assets/xbin/res/net/dominion.net2.xbin
python3 model-re/run_probe.py "$weights" --play-native
```

The default budget of 36 iterations is small enough for interactive
QEMU use. `--iterations 800` sets the main Hard iteration budget and
takes substantially longer. The app’s engine and assets remain intact.

`--search-smoke` checks the first search and applies the answer to the
original engine. `--search-game` seats the original search on both sides.
`--search-vs-policy` and `--policy-vs-search` keep the opening seed,
kingdom, rules engine and model fixed while swapping the sides. The native
smoke, self-play and comparison commands accept `--kingdom-ids` with ten
current Base or Intrigue IDs from `--cards`. For a quick snapshot, pass
`--iterations 12 --rounds 12` to score before the game ends. The policy
seat uses the original `MCTS_ExtractPrior` with sampling disabled. These
comparisons use the original engine’s feature encoder. The Arena bridge uses
its own encoder for direct policy calls and the original engine for opening search.

The 800-iteration opening smoke test reached the next legal decision.
The original XBIN and extracted safetensors produced identical search
output at the default smoke-test budget. At the 12-round cutoff and
12-iteration budget the seed-42 fixtures scored 0–0 with search first and
2–−3 with policy first. The uncapped 12-iteration Base fixtures finished
−2–56 with search first and 45–3 with policy first. The 36-iteration
comparisons exceeded their six-minute test window. A native Intrigue
comparison ran for 202 decisions and reached its round-12 cutoff at 1–7
with search first.

## Arena matches against Neon High

| Kingdom | Neon High | TGG bridge | Rounds | TGG mode |
| --- | ---: | ---: | ---: | --- |
| Base | 54 | 24 | 27 | Policy |
| Base and Intrigue | 22 | 2 | 12 | Original search for the first buy, then policy |

In the mixed game, TGG opened Masquerade and Neon opened Chapel. Neon
ended the game on round 12 by emptying Bridge and Nobles with Village
already empty. The bridge scored Masquerade's passes with its generic
action-play hint. The native engine uses hint 16 for these choices.

## Inference details

`LoadWeightsTGG` copies stored row-major weights into its Eigen matrices
and sets up scratch buffers shared by `ComputeNet` and `ComputePolicy`.
The full export includes the embeddings, two attention blocks, and the
value and policy heads.

`FUN_0044ae80` in the local disassembly encodes a game and decision into
`StateInput`. The 83,632-byte input has game fields at the start, 800
card rows of 104 bytes at offset 0x18, and six player rows of 68 bytes at
offset 0x14518. Each card row starts with the TGG enum used to index the
embedding table. The bridge reads card enums and type flags from the loaded
library's `DomExpGet`.

### Expansion data in Android build 1.0.3315

The Android package ships two NET2 checkpoints, one full and one tiny.
Both contain a shared `card_embed/embeddings` tensor indexed by card ID.
Enumerating the native catalogue yielded 933 distinct IDs, including
cards from all 16 expansions through Rising Sun, promos and campaign
entries. All 933 IDs have finite, nonzero embedding rows in both files.
The original policy function returned distinct finite logits for 17
sample cards, one each from Base and the 16 expansions, using each
checkpoint. This smoke test exercises scoring, with policy strength and
later-turn Arena integration left to game tests.

The Arena bridge now uses all of them (see "Play in Dominion Arena").
