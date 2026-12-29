//! TGG's network, version 15 (`ComputeNet` and `ComputePolicy` in libTGGAndroid.so): a
//! pre-norm transformer of two layers over a token per card, one per seat, one for the
//! game and four the network keeps for itself, with a value head per seat and a policy
//! head per candidate. `tgg-bot check` compares it with the library's own code.

use crate::encode::{CARD_BYTES, PLAYER_BYTES, PLAYER_OFFSET, ROWS_OFFSET};
use crate::lanes::{Lane, Plain, Simd, ZERO};
use crate::oracle::{Net, STATE_BYTES, Scorer, Selection};
use anyhow::{Context, Result, bail, ensure};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

const WIDTH: usize = 32;
const LAYERS: usize = 2;
const HEADS: usize = 4;
const EMBED: usize = 256;
const CARDS: usize = 8192;
const MEMORY: usize = 4;
const SEATS: usize = 2;
pub const HINTS: usize = 61;

const CARD_FEATURES: usize = 457;
const PLAYER_FEATURES: usize = 375;
const GAME_FEATURES: usize = 120;
const TYPE_BITS: usize = 268;
const ZONE: usize = 318;
const ZONES: usize = 29;

/// Where the policy head's input keeps each part.
const GAME: usize = HINTS;
const VIEWER: usize = GAME + WIDTH;
const SOURCE: usize = VIEWER + WIDTH;
const MEAN: usize = SOURCE + WIDTH;
const MAX: usize = MEAN + WIDTH;
const COUNT: usize = MAX + WIDTH;
const OKS: usize = COUNT;
const MAX_OK: u32 = 249;
const NUMBER: usize = OKS + 250;
const MAX_NUMBER: u32 = 41;
const NUMBER_SIZE: usize = NUMBER + 41;
const NAME: usize = NUMBER_SIZE + 1;
const PLACE: usize = NAME + EMBED;
const MAX_PLACE: u32 = 28;
const FIRST: usize = PLACE + 28;
const LAST: usize = FIRST + WIDTH;
const POLICY_FEATURES: usize = LAST + WIDTH;

/// Row bytes that turn a feature on when nonzero.
const FLAGS: [(usize, usize, usize); 7] = [
    (0x14, 350, 6),
    (0x1C, 347, 3),
    (0x1F, 405, 3),
    (0x22, 408, 1),
    (0x23, 409, 12),
    (0x2F, 421, 20),
    (0x52, 441, 16),
];
/// Row counters: feature `first + k` is on while the value is above `k`.
const COUNTERS: [(usize, usize, usize); 7] = [
    (0x44, 356, 5),
    (0x46, 404, 1),
    (0x48, 361, 6),
    (0x4A, 367, 5),
    (0x4C, 372, 9),
    (0x4E, 381, 15),
    (0x50, 396, 8),
];

type Token = [Lane; 4];
type Hidden = [Lane; 5];

/// A dense layer's weights by input, `O` lanes of outputs each.
struct Dense<const O: usize> {
    weights: Vec<[Lane; O]>,
    bias: [Lane; O],
}

struct Norm {
    scale: Token,
    shift: Token,
}

struct Layer {
    before_attention: Norm,
    /// Queries, keys and values side by side.
    query: Dense<4>,
    key_value: Dense<8>,
    attention: Dense<4>,
    before_dense: Norm,
    wide: [Dense<8>; 2],
    narrow: Dense<4>,
}

pub struct Network {
    embeddings: Vec<f32>,
    card: Dense<4>,
    counters: Vec<Vec<Token>>,
    player: Dense<4>,
    game: Dense<4>,
    memory: [Token; MEMORY],
    layers: Vec<Layer>,
    value: Dense<5>,
    win: Hidden,
    score: Hidden,
    policy: Dense<5>,
    hints: Vec<Hidden>,
    /// Each card's token before its row's state is added, by the types and properties
    /// it was first seen with.
    bases: Vec<OnceLock<(u64, Token)>>,
}

struct Tensors(HashMap<String, (Vec<usize>, Vec<f32>)>);

impl Tensors {
    /// Reads a NET2 asset (`extract_weights.py` documents the format).
    fn parse(data: &[u8]) -> Result<Tensors> {
        let word = |at: usize| -> Result<usize> {
            let b = data
                .get(at..at + 4)
                .context("the checkpoint is cut short")?;
            Ok(u32::from_le_bytes(b.try_into()?) as usize)
        };
        let payload = data
            .get(word(24)?..)
            .context("the checkpoint is cut short")?;
        let long = |at: usize| -> Result<usize> {
            let b = payload
                .get(at..at + 8)
                .context("the checkpoint is cut short")?;
            Ok(u64::from_le_bytes(b.try_into()?) as usize)
        };
        let (table, count) = (long(0)?, long(8)?);
        ensure!(count < 1000, "the checkpoint isn't a NET2 asset");
        let mut out = HashMap::new();
        for i in 0..count {
            let field = |f: usize| long(table + i * 40 + f * 8);
            let (name, shape, rank, values, len) =
                (field(0)?, field(1)?, field(2)?, field(3)?, field(4)?);
            let part = |from: usize, len: usize| -> Result<&[u8]> {
                payload
                    .get(from..from.saturating_add(len))
                    .context("a tensor lies outside the checkpoint")
            };
            let name = part(name, shape.saturating_sub(name))?
                .split(|&b| b == 0)
                .next()
                .unwrap_or_default();
            let shape = part(shape, rank * 4)?.as_chunks::<4>().0;
            let values = part(values, len * 4)?.as_chunks::<4>().0;
            out.insert(
                String::from_utf8(name.to_vec())?,
                (
                    shape
                        .iter()
                        .map(|b| u32::from_le_bytes(*b) as usize)
                        .collect(),
                    values.iter().map(|b| f32::from_le_bytes(*b)).collect(),
                ),
            );
        }
        Ok(Tensors(out))
    }

    fn get(&self, name: &str, shape: &[usize]) -> Result<&[f32]> {
        let (found, values) = self
            .0
            .get(name)
            .with_context(|| format!("the checkpoint has no {name}"))?;
        ensure!(
            found == shape && values.len() == shape.iter().product::<usize>(),
            "{name} is {found:?}, not {shape:?}"
        );
        Ok(values)
    }

    /// Outputs `from..from + 8 * O` of a dense layer with `outputs` in all.
    fn dense<const O: usize>(
        &self,
        name: &str,
        inputs: usize,
        outputs: usize,
        from: usize,
    ) -> Result<Dense<O>> {
        let kernel = self.get(&format!("{name}/kernel"), &[inputs, outputs])?;
        let bias = self.get(&format!("{name}/bias"), &[outputs])?;
        Ok(Dense {
            weights: kernel
                .chunks_exact(outputs)
                .map(|row| lanes(&row[from..from + 8 * O]))
                .collect(),
            bias: lanes(&bias[from..from + 8 * O]),
        })
    }

    fn norm(&self, name: &str) -> Result<Norm> {
        Ok(Norm {
            scale: lanes(self.get(&format!("{name}/kernel"), &[WIDTH])?),
            shift: lanes(self.get(&format!("{name}/bias"), &[WIDTH])?),
        })
    }

    fn layer(&self, i: usize) -> Result<Layer> {
        let name = |part: &str| format!("card_encode{i}_{part}");
        let square = |part: &str| self.dense::<4>(&name(part), WIDTH, WIDTH, 0);
        let mut query = square("q")?;
        // Attention scores are divided by √(width / heads).
        let scale = 1.0 / ((WIDTH / HEADS) as f32).sqrt();
        for lane in query
            .weights
            .iter_mut()
            .flatten()
            .chain(query.bias.iter_mut())
        {
            lane.0 = lane.0.map(|v| v * scale);
        }
        let (key, value) = (square("k")?, square("v")?);
        let join =
            |k: &Token, v: &Token| std::array::from_fn(|o| if o < 4 { k[o] } else { v[o - 4] });
        Ok(Layer {
            before_attention: self.norm(&name("layernorm1"))?,
            query,
            key_value: Dense {
                weights: key
                    .weights
                    .iter()
                    .zip(&value.weights)
                    .map(|(k, v)| join(k, v))
                    .collect(),
                bias: join(&key.bias, &value.bias),
            },
            attention: square("attention")?,
            before_dense: self.norm(&name("layernorm2"))?,
            wide: [
                self.dense(&name("dense1"), WIDTH, 4 * WIDTH, 0)?,
                self.dense(&name("dense1"), WIDTH, 4 * WIDTH, 2 * WIDTH)?,
            ],
            narrow: self.dense(&name("dense2"), 4 * WIDTH, WIDTH, 0)?,
        })
    }
}

fn lanes<const O: usize>(values: &[f32]) -> [Lane; O] {
    std::array::from_fn(|o| Lane(std::array::from_fn(|i| values[o * 8 + i])))
}

fn floats<const O: usize>(l: &[Lane; O]) -> &[f32] {
    // SAFETY: a `Lane` is exactly eight floats.
    unsafe { std::slice::from_raw_parts(l.as_ptr().cast(), O * 8) }
}

impl Network {
    pub fn parse(checkpoint: &[u8]) -> Result<Network> {
        let t = Tensors::parse(checkpoint)?;
        ensure!(
            t.get("parameters", &[4])? == [15.0, LAYERS as f32, HEADS as f32, 0.0],
            "only version 15 of the network is known"
        );
        let embeddings = t.get("card_embed/embeddings", &[CARDS, EMBED])?.to_vec();
        let card = t.dense::<4>("card_pre", CARD_FEATURES, WIDTH, 0)?;
        let counters = COUNTERS
            .iter()
            .map(|&(_, first, n)| {
                let mut sum = [ZERO; 4];
                let mut out = vec![sum];
                for w in &card.weights[first..first + n] {
                    add::<Plain, 4>(&mut sum, w);
                    out.push(sum);
                }
                out
            })
            .collect();
        let final_of = |name: &str| -> Result<Hidden> { Ok(lanes(t.get(name, &[40, 1])?)) };
        let policy_final = t.get("policy_final/kernel", &[40, HINTS])?;
        Ok(Network {
            memory: std::array::from_fn(|i| lanes(&embeddings[(i + 1) * EMBED..])),
            embeddings,
            card,
            counters,
            player: t.dense("player_pre", PLAYER_FEATURES, WIDTH, 0)?,
            game: t.dense("game_pre", GAME_FEATURES, WIDTH, 0)?,
            layers: (0..LAYERS).map(|i| t.layer(i)).collect::<Result<_>>()?,
            value: t.dense("value_dense", 4 * WIDTH, 40, 0)?,
            win: final_of("value_final/kernel")?,
            score: final_of("score_mean/kernel")?,
            policy: t.dense("policy_dense", POLICY_FEATURES, 40, 0)?,
            hints: (0..HINTS)
                .map(|h| {
                    let column: Vec<f32> = (0..40).map(|i| policy_final[i * HINTS + h]).collect();
                    lanes(&column)
                })
                .collect(),
            bases: (0..CARDS).map(|_| OnceLock::new()).collect(),
        })
    }

    fn embedding(&self, card: usize) -> &[f32] {
        &self.embeddings[card * EMBED..(card + 1) * EMBED]
    }

    fn base(&self, card: usize, bits: u64) -> Token {
        let make = || {
            let mut out = self.card.bias;
            sparse::<Plain, 4>(&mut out, &self.card.weights, self.embedding(card));
            for b in (0..50).filter(|b| bits >> b & 1 != 0) {
                add::<Plain, 4>(&mut out, &self.card.weights[TYPE_BITS + b]);
            }
            out
        };
        let (seen, token) = self.bases[card].get_or_init(|| (bits, make()));
        if *seen == bits { *token } else { make() }
    }
}

#[inline(always)]
fn add<S: Simd, const O: usize>(to: &mut [Lane; O], w: &[Lane; O]) {
    for (t, w) in to.iter_mut().zip(w) {
        S::load(t).add(S::load(w)).store(t);
    }
}

#[inline(always)]
fn loads<S: Simd, const O: usize>(l: &[Lane; O]) -> [S; O] {
    std::array::from_fn(|o| S::load(&l[o]))
}

#[inline(always)]
fn stores<S: Simd, const O: usize>(v: [S; O], l: &mut [Lane; O]) {
    for (v, l) in v.into_iter().zip(l) {
        v.store(l);
    }
}

/// Adds the inputs' weights to `out`, for inputs that are mostly zero.
#[inline(always)]
fn sparse<S: Simd, const O: usize>(out: &mut [Lane; O], weights: &[[Lane; O]], x: &[f32]) {
    let mut acc = loads::<S, O>(out);
    for (&x, w) in x.iter().zip(weights) {
        if x != 0.0 {
            let x = S::splat(x);
            for o in 0..O {
                acc[o] = x.fma(S::load(&w[o]), acc[o]);
            }
        }
    }
    stores(acc, out);
}

/// `start + x · weights`, over two accumulators so narrow layers don't wait on each sum.
#[inline(always)]
fn dense<S: Simd, const O: usize>(start: [S; O], weights: &[[Lane; O]], x: &[f32]) -> [S; O] {
    debug_assert!(x.len().is_multiple_of(2) && x.len() == weights.len());
    let mut even = start;
    let mut odd = [S::splat(0.0); O];
    for (x, w) in x.as_chunks::<2>().0.iter().zip(weights.as_chunks::<2>().0) {
        let (a, b) = (S::splat(x[0]), S::splat(x[1]));
        for o in 0..O {
            even[o] = a.fma(S::load(&w[0][o]), even[o]);
        }
        for o in 0..O {
            odd[o] = b.fma(S::load(&w[1][o]), odd[o]);
        }
    }
    std::array::from_fn(|o| even[o].add(odd[o]))
}

/// The same with one accumulator, for layers wide enough to keep the processor busy.
#[inline(always)]
fn dense_wide<S: Simd, const O: usize>(layer: &Dense<O>, x: &[f32]) -> [S; O] {
    let mut acc = loads::<S, O>(&layer.bias);
    for (&x, w) in x.iter().zip(&layer.weights) {
        let x = S::splat(x);
        for o in 0..O {
            acc[o] = x.fma(S::load(&w[o]), acc[o]);
        }
    }
    acc
}

#[inline(always)]
fn dot<S: Simd>(a: [S; 5], b: &Hidden) -> f32 {
    let mut sum = a[0].mul(S::load(&b[0]));
    for o in 1..5 {
        sum = a[o].fma(S::load(&b[o]), sum);
    }
    sum.total()
}

#[inline(always)]
fn normalize<S: Simd>(norm: &Norm, x: &Token) -> Token {
    let x = loads::<S, 4>(x);
    let mean = S::splat(x[0].add(x[1]).add(x[2].add(x[3])).total() / WIDTH as f32);
    let x = x.map(|v| v.sub(mean));
    let squares = x[0]
        .mul(x[0])
        .add(x[1].mul(x[1]))
        .add(x[2].mul(x[2]).add(x[3].mul(x[3])));
    let scale = S::splat(1.0 / (squares.total() / WIDTH as f32 + 1e-5).sqrt());
    let mut out = [ZERO; 4];
    for o in 0..4 {
        x[o].mul(scale)
            .fma(S::load(&norm.scale[o]), S::load(&norm.shift[o]))
            .store(&mut out[o]);
    }
    out
}

/// Eight tokens' keys or values for one head: a lane of tokens per number.
type Block = [Lane; 8];

/// What an evaluation works in, kept between them.
#[derive(Default)]
pub struct Scratch {
    tokens: Vec<Token>,
    /// Each state row's token, or none for an empty row.
    token_of: Vec<Option<u32>>,
    keys: Vec<Block>,
    values: Vec<Block>,
    queries: Vec<(u32, Token)>,
    weights: Vec<Lane>,
    wanted: Vec<bool>,
}

struct Request<'a> {
    state: &'a [u8],
    viewer: u8,
    hint: u32,
    source: u32,
    selections: &'a [Selection],
    list_choice: bool,
}

fn short(state: &[u8], at: usize) -> i16 {
    i16::from_le_bytes([state[at], state[at + 1]])
}

fn word(state: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([state[at], state[at + 1], state[at + 2], state[at + 3]])
}

impl Request<'_> {
    fn check(&self) -> Result<()> {
        ensure!(
            self.state.len() == STATE_BYTES,
            "the state has the wrong size"
        );
        let rows = short(self.state, 0);
        ensure!((1..=800).contains(&rows), "the state has {rows} rows");
        let row = |r: u32| r < rows as u32;
        ensure!((self.hint as usize) < HINTS, "no hint {}", self.hint);
        ensure!(row(self.source), "no source row {}", self.source);
        for s in self.selections {
            ensure!(s.cards.iter().all(|&c| row(c)), "no such row in {s:?}");
            ensure!(
                s.oks.iter().all(|&o| o <= MAX_OK)
                    && s.number <= MAX_NUMBER
                    && s.place <= MAX_PLACE
                    && (s.name as usize) < CARDS,
                "outside the policy's input: {s:?}"
            );
        }
        Ok(())
    }
}

/// `count` thermometer features from `value`: feature k is on while it is above k.
fn thermometer(out: &mut [f32], value: i16, count: usize) {
    out[..(value.max(0) as usize).min(count)].fill(1.0);
}

fn player_features(state: &[u8], seat: usize) -> [f32; PLAYER_FEATURES] {
    let at = PLAYER_OFFSET + seat * PLAYER_BYTES;
    let s = |k: usize| short(state, at + 2 * k);
    let mut f = [0.0; PLAYER_FEATURES];
    f[0] = 1.0;
    f[1 + seat] = 1.0;
    // Each counter's field, steps, and what divides it before the asinh that follows them.
    let mut col = 7;
    for (field, steps, divisor) in [
        (0, 10, 5.0),
        (1, 10, 5.0),
        (2, 30, 5.0),
        (3, 5, 2.0),
        (4, 10, 5.0),
        (5, 10, 5.0),
        (12, 50, 10.0),
        (6, 20, 5.0),
        (8, 10, 5.0),
        (9, 10, 5.0),
        (7, 40, 5.0),
        (13, 15, 5.0),
        (14, 5, 5.0),
    ] {
        thermometer(&mut f[col..], s(field), steps);
        f[col + steps] = (s(field) as f32 / divisor).asinh() - 1.0;
        col += steps + 1;
    }
    f[col] = f32::from_bits(word(state, at + 0x24));
    f[col + 1] = f32::from_bits(word(state, at + 0x28));
    col += 2;
    for field in [15, 16] {
        thermometer(&mut f[col..], s(field), 20);
        f[col + 20] = (s(field) as f32 / 5.0).asinh() - 1.0;
        col += 21;
    }
    for (field, steps) in [
        (22, 8),
        (23, 8),
        (24, 4),
        (25, 4),
        (26, 4),
        (27, 4),
        (30, 4),
    ] {
        thermometer(&mut f[col..], s(field), steps);
        col += steps;
    }
    let mut flag = |col: usize, byte: usize| f[col] = (state[at + byte] != 0) as u8 as f32;
    for (i, byte) in [0x38, 0x39, 0x3A, 0x3E, 0x3F, 0x40].into_iter().enumerate() {
        flag(col + i, byte);
    }
    for (i, byte) in [0x14, 0x15, 0x16].into_iter().enumerate() {
        flag(PLAYER_FEATURES - 3 + i, byte);
    }
    col += 6;
    thermometer(&mut f[col..], s(33), 40);
    f[col + 40] = (s(33) as f32 / 10.0).asinh() - 1.0;
    debug_assert_eq!(col + 44, PLAYER_FEATURES);
    f
}

fn game_features(state: &[u8]) -> [f32; GAME_FEATURES] {
    let mut f = [0.0; GAME_FEATURES];
    f[SEATS - 2] = 1.0;
    for (first, field, steps) in [
        (5, 1, 3),
        (8, 2, 12),
        (20, 3, 30),
        (50, 6, 10),
        (60, 7, 40),
        (100, 5, 20),
    ] {
        thermometer(&mut f[first..], short(state, 2 * field), steps);
    }
    f
}

impl Network {
    #[inline(always)]
    fn card_token<S: Simd>(&self, row: &[u8]) -> Result<Token> {
        let card = word(row, 0) as usize;
        let bits = word(row, 0x08) as u64 | (word(row, 0x0C) as u64) << 32;
        let (zone, rank) = (word(row, 0x10) as usize, short(row, 0x1A));
        ensure!(
            card < CARDS && zone < ZONES && (0..=12).contains(&rank),
            "a row holds card {card}, zone {zone}, rank {rank}"
        );
        let mut token = self.base(card, bits);
        let w = &self.card.weights;
        add::<S, 4>(&mut token, &w[EMBED - 1 + rank as usize]);
        add::<S, 4>(&mut token, &w[ZONE + zone]);
        for (at, first, n) in FLAGS {
            for (i, _) in row[at..at + n].iter().enumerate().filter(|(_, b)| **b != 0) {
                add::<S, 4>(&mut token, &w[first + i]);
            }
        }
        for (&(at, _, n), sums) in COUNTERS.iter().zip(&self.counters) {
            let value = short(row, at);
            // The one-step field counts any nonzero value.
            let steps = if n == 1 {
                (value != 0) as usize
            } else {
                (value.max(0) as usize).min(n)
            };
            if steps > 0 {
                add::<S, 4>(&mut token, &sums[steps]);
            }
        }
        Ok(token)
    }

    /// Fills the scratch's tokens: cards, the network's own, seats, the game.
    #[inline(always)]
    fn tokens<S: Simd>(&self, state: &[u8], at: &mut Scratch) -> Result<()> {
        at.tokens.clear();
        at.token_of.clear();
        let rows = short(state, 0) as usize;
        for row in state[ROWS_OFFSET..]
            .as_chunks::<CARD_BYTES>()
            .0
            .iter()
            .take(rows)
        {
            if word(row, 0) == 0 {
                at.token_of.push(None);
            } else {
                at.token_of.push(Some(at.tokens.len() as u32));
                at.tokens.push(self.card_token::<S>(row)?);
            }
        }
        at.tokens.extend(self.memory);
        for seat in 0..SEATS {
            let mut token = self.player.bias;
            sparse::<S, 4>(
                &mut token,
                &self.player.weights,
                &player_features(state, seat),
            );
            at.tokens.push(token);
        }
        let mut token = self.game.bias;
        sparse::<S, 4>(&mut token, &self.game.weights, &game_features(state));
        at.tokens.push(token);
        Ok(())
    }

    /// One transformer layer, leaving tokens nobody `wanted` as they were.
    #[inline(always)]
    fn layer<S: Simd>(&self, layer: &Layer, at: &mut Scratch, wanted: impl Fn(usize) -> bool) {
        let n = at.tokens.len();
        let blocks = n.div_ceil(8);
        at.keys.clear();
        at.keys.resize(HEADS * blocks, [ZERO; 8]);
        at.values.clear();
        at.values.resize(HEADS * blocks, [ZERO; 8]);
        at.weights.resize(blocks, ZERO);
        at.queries.clear();
        for (t, token) in at.tokens.iter().enumerate() {
            let y = normalize::<S>(&layer.before_attention, token);
            if wanted(t) {
                let q = dense::<S, 4>(loads(&layer.query.bias), &layer.query.weights, floats(&y));
                let mut query = [ZERO; 4];
                stores(q, &mut query);
                at.queries.push((t as u32, query));
            }
            let mut kv = [ZERO; 8];
            stores(dense_wide::<S, 8>(&layer.key_value, floats(&y)), &mut kv);
            let (block, lane) = (t / 8, t % 8);
            for h in 0..HEADS {
                let k = &mut at.keys[h * blocks + block];
                let v = &mut at.values[h * blocks + block];
                for d in 0..8 {
                    k[d].0[lane] = kv[h].0[d];
                    v[d].0[lane] = kv[HEADS + h].0[d];
                }
            }
        }
        let beyond = f32::NEG_INFINITY;
        for (t, query) in &at.queries {
            let mut mixed = [ZERO; 4];
            for h in 0..HEADS {
                let q: [S; 8] = std::array::from_fn(|d| S::splat(query[h].0[d]));
                let keys = &at.keys[h * blocks..(h + 1) * blocks];
                for (k, a) in keys.iter().zip(&mut at.weights) {
                    let mut sum = q[0].mul(S::load(&k[0]));
                    for d in 1..8 {
                        sum = q[d].fma(S::load(&k[d]), sum);
                    }
                    sum.store(a);
                }
                if !n.is_multiple_of(8) {
                    at.weights[blocks - 1].0[n % 8..].fill(beyond);
                }
                let mut top = S::splat(beyond);
                for a in &at.weights {
                    top = top.max(S::load(a));
                }
                let top = S::splat(top.largest());
                let mut total = S::splat(0.0);
                let mut out = [S::splat(0.0); 8];
                let values = &at.values[h * blocks..(h + 1) * blocks];
                for (v, a) in values.iter().zip(&at.weights) {
                    let a = S::load(a).sub(top).exp();
                    total = total.add(a);
                    for d in 0..8 {
                        out[d] = a.fma(S::load(&v[d]), out[d]);
                    }
                }
                S::sums(out)
                    .mul(S::splat(1.0 / total.total()))
                    .store(&mut mixed[h]);
            }
            let token = &mut at.tokens[*t as usize];
            let x = loads::<S, 4>(token);
            let bias = loads::<S, 4>(&layer.attention.bias);
            let start = std::array::from_fn(|o| x[o].add(bias[o]));
            stores(
                dense::<S, 4>(start, &layer.attention.weights, floats(&mixed)),
                token,
            );
            let y = normalize::<S>(&layer.before_dense, token);
            let mut wide = [ZERO; 16];
            for (half, out) in layer.wide.iter().zip(wide.as_chunks_mut::<8>().0) {
                stores(dense_wide::<S, 8>(half, floats(&y)).map(|v| v.mish()), out);
            }
            let x = loads::<S, 4>(token);
            let bias = loads::<S, 4>(&layer.narrow.bias);
            let start = std::array::from_fn(|o| x[o].add(bias[o]));
            stores(
                dense::<S, 4>(start, &layer.narrow.weights, floats(&wide)),
                token,
            );
        }
    }

    #[inline(always)]
    fn values<S: Simd>(&self, seats: &[Token], game: &Token) -> Net {
        let mut net = Net::default();
        let mut logits = [0.0f32; SEATS];
        for seat in 0..SEATS {
            // Itself, then the mean and the maximum (from 0) of the others.
            let other = &seats[1 - seat];
            let mut x = [ZERO; 16];
            x[..4].copy_from_slice(game);
            x[4..8].copy_from_slice(&seats[seat]);
            x[8..12].copy_from_slice(other);
            for o in 0..4 {
                x[12 + o].0 = other[o].0.map(|v| v.max(0.0));
            }
            let hidden = dense::<S, 5>(loads(&self.value.bias), &self.value.weights, floats(&x))
                .map(|v| v.mish());
            logits[seat] = dot(hidden, &self.win);
            net.score[seat] = 50.0 * dot(hidden, &self.score);
        }
        let top = logits[0].max(logits[1]);
        let e = logits.map(|l| (l - top).exp());
        net.win = e.map(|v| v / (e[0] + e[1]));
        net.relative = net.win.map(|w| w - net.win[0]);
        net
    }

    #[inline(always)]
    fn policy<S: Simd>(&self, start: &Hidden, r: &Request, s: &Selection, at: &Scratch) -> f32 {
        let w = &self.policy.weights;
        let zero = [S::splat(0.0); 4];
        let token = |row: u32| at.token_of[row as usize].map(|t| &at.tokens[t as usize]);
        let (mut mean, mut max) = (zero, zero);
        for t in s.cards.iter().filter_map(|&c| token(c)) {
            for o in 0..4 {
                let v = S::load(&t[o]);
                mean[o] = mean[o].add(v);
                max[o] = max[o].max(v);
            }
        }
        let count = s.cards.len();
        let mut x = [ZERO; 8];
        let share = S::splat(1.0 / count.max(1) as f32);
        for o in 0..4 {
            mean[o].mul(share).store(&mut x[o]);
            max[o].store(&mut x[4 + o]);
        }
        let mut hidden = dense::<S, 5>(loads(start), &w[MEAN..COUNT], floats(&x));
        let mut feature = |i: usize, v: f32| {
            let v = S::splat(v);
            for o in 0..5 {
                hidden[o] = v.fma(S::load(&w[i][o]), hidden[o]);
            }
        };
        // The count shares its column with an ok of 0, which overwrites it.
        if !s.oks.contains(&0) {
            feature(COUNT, (count as f32 / 3.0).asinh() - 1.0);
        }
        for (i, &ok) in s.oks.iter().enumerate() {
            if !s.oks[..i].contains(&ok) {
                feature(OKS + ok as usize, 1.0);
            }
        }
        if s.number > 0 {
            feature(NUMBER + s.number as usize - 1, 1.0);
            feature(NUMBER_SIZE, (s.number as f32 - 21.0) / 20.0);
        }
        if s.place != 0 {
            feature(PLACE + s.place as usize - 1, 1.0);
        }
        if s.name != 0 {
            hidden = dense(hidden, &w[NAME..PLACE], self.embedding(s.name as usize));
        }
        if r.list_choice && count > 0 {
            // Averages weighted by halves from the first card and from the last.
            let (mut first, mut last, mut total) = (zero, zero, 0.0f32);
            for (i, &c) in s.cards.iter().enumerate() {
                let (a, b) = (0.5f32.powi(i as i32), 0.5f32.powi((count - 1 - i) as i32));
                total += a;
                if let Some(t) = token(c) {
                    for o in 0..4 {
                        let v = S::load(&t[o]);
                        first[o] = v.fma(S::splat(a), first[o]);
                        last[o] = v.fma(S::splat(b), last[o]);
                    }
                }
            }
            let share = S::splat(1.0 / total);
            for o in 0..4 {
                first[o].mul(share).store(&mut x[o]);
                last[o].mul(share).store(&mut x[4 + o]);
            }
            hidden = dense(hidden, &w[FIRST..], floats(&x));
        }
        dot(hidden.map(|v| v.mish()), &self.hints[r.hint as usize])
    }

    #[inline(always)]
    fn evaluate<S: Simd>(&self, r: &Request, at: &mut Scratch) -> Result<(Net, Vec<f32>)> {
        self.tokens::<S>(r.state, at)?;
        let game = at.tokens.len() - 1;
        let seats = game - SEATS;
        // The heads read only some of the last layer's tokens.
        let mut wanted = std::mem::take(&mut at.wanted);
        wanted.clear();
        wanted.resize(seats, false);
        wanted.resize(game + 1, true);
        let rows = r.selections.iter().flat_map(|s| &s.cards);
        for &row in rows.chain([&r.source]) {
            if let Some(t) = at.token_of[row as usize] {
                wanted[t as usize] = true;
            }
        }
        if r.viewer as usize >= SEATS {
            wanted[0] = true;
        }
        let (last, before) = self.layers.split_last().expect("layers");
        for layer in before {
            self.layer::<S>(layer, at, |_| true);
        }
        self.layer::<S>(last, at, |t| wanted[t]);
        at.wanted = wanted;

        let net = self.values::<S>(&at.tokens[seats..game], &at.tokens[game]);
        let mut scores = Vec::with_capacity(r.selections.len());
        if !r.selections.is_empty() {
            let w = &self.policy.weights;
            let mut hidden = loads::<S, 5>(&self.policy.bias);
            for o in 0..5 {
                hidden[o] = hidden[o].add(S::load(&w[r.hint as usize][o]));
            }
            let mut part = |from: usize, t: usize| {
                hidden = dense(hidden, &w[from..from + WIDTH], floats(&at.tokens[t]));
            };
            part(GAME, game);
            // The library knows two seats; others read its first token.
            part(
                VIEWER,
                if (r.viewer as usize) < SEATS {
                    seats + r.viewer as usize
                } else {
                    0
                },
            );
            if let Some(t) = at.token_of[r.source as usize] {
                part(SOURCE, t as usize);
            }
            let mut start = [ZERO; 5];
            stores(hidden, &mut start);
            for s in r.selections {
                scores.push(self.policy::<S>(&start, r, s, at));
            }
        }
        Ok((net, scores))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn evaluate_wide(&self, r: &Request, at: &mut Scratch) -> Result<(Net, Vec<f32>)> {
        self.evaluate::<crate::lanes::Wide>(r, at)
    }
}

/// The network with its own working memory; clones share the weights.
pub struct Brain {
    network: Arc<Network>,
    scratch: Scratch,
}

impl Brain {
    pub fn new(network: Arc<Network>) -> Brain {
        Brain {
            network,
            scratch: Scratch::default(),
        }
    }
}

impl Scorer for Brain {
    fn score(
        &mut self,
        state: &[u8],
        viewer: u8,
        hint: u32,
        source: u32,
        selections: &[Selection],
        list_choice: bool,
    ) -> Result<(Net, Vec<f32>)> {
        let request = Request {
            state,
            viewer,
            hint,
            source,
            selections,
            list_choice,
        };
        request.check()?;
        #[cfg(target_arch = "x86_64")]
        if crate::lanes::has_wide() {
            // SAFETY: the processor has the instructions.
            let (net, scores) = unsafe { self.network.evaluate_wide(&request, &mut self.scratch) }?;
            return finite(net, scores);
        }
        let (net, scores) = self
            .network
            .evaluate::<Plain>(&request, &mut self.scratch)?;
        finite(net, scores)
    }
}

fn finite(net: Net, scores: Vec<f32>) -> Result<(Net, Vec<f32>)> {
    if !net
        .win
        .iter()
        .chain(&net.score)
        .chain(&scores)
        .all(|f| f.is_finite())
    {
        bail!("the network returned a non-finite score");
    }
    Ok((net, scores))
}
