//! Compares the Rust network with the library's own code, and times searches.

use crate::encode::{CARD_BYTES, PLAYER_BYTES, PLAYER_OFFSET, ROWS_OFFSET};
use crate::net::{Brain, HINTS};
use crate::oracle::{Native, Net, Oracle, Scorer, Selection};
use crate::policy::Policy;
use crate::search::{self, Search};
use crate::tables::{CardInfo, Tables};
use crate::world::StateDir;
use anyhow::{Result, anyhow, bail, ensure};
use dominion_agent::{Answer, Table};
use dominion_engine::{GameConfig, Set};
use rand::rngs::StdRng;
use rand::seq::IndexedRandom;
use rand::{Rng, SeedableRng};
use std::collections::BTreeMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::time::{Duration, Instant};

struct Asked {
    state: Vec<u8>,
    viewer: u8,
    hint: u32,
    source: u32,
    selections: Vec<Selection>,
    list_choice: bool,
}

/// Answers from the network and keeps what it was asked.
struct Listener {
    brain: Brain,
    asked: Vec<Asked>,
}

impl Scorer for Listener {
    fn score(
        &mut self,
        state: &[u8],
        viewer: u8,
        hint: u32,
        source: u32,
        selections: &[Selection],
        list_choice: bool,
    ) -> Result<(Net, Vec<f32>)> {
        self.asked.push(Asked {
            state: state.to_vec(),
            viewer,
            hint,
            source,
            selections: selections.to_vec(),
            list_choice,
        });
        self.brain
            .score(state, viewer, hint, source, selections, list_choice)
    }
}

fn deal(players: u8, seed: u64) -> Result<Table> {
    // TGG has every set but Arcana.
    let sets: Vec<Set> = (Set::ALL.iter().copied())
        .filter(|s| *s != Set::Arcana)
        .collect();
    Table::new("check", GameConfig::random(players, &sets, seed), vec![])
        .map_err(|e| anyhow!("{e}"))
}

/// Plays a game by the policy alone, showing each decision to `at` first.
fn play(
    tables: &Tables,
    mut table: Table,
    scorer: &mut dyn Scorer,
    mut at: impl FnMut(&Table) -> Result<bool>,
) -> Result<()> {
    let mut policy = Policy::new(tables, false);
    let mut decisions = 0;
    while let Some(seat) = table.deciding() {
        decisions += 1;
        if decisions > 4000 || !at(&table)? {
            break;
        }
        let view = table.view_from(seat, table.game().log().len());
        let answer = Answer {
            decision: table.decision_id().unwrap_or_default(),
            indices: Some(policy.answer(&view, scorer)),
            name: None,
        };
        if table.answer(seat, &answer).is_err() {
            break;
        }
    }
    Ok(())
}

/// The request with its position and candidates redrawn, to reach inputs games rarely do.
fn scramble(asked: &Asked, cards: &[&CardInfo], rng: &mut StdRng) -> Asked {
    let mut state = asked.state.clone();
    let rows = i16::from_le_bytes([state[0], state[1]]) as usize;
    let short = |state: &mut [u8], at: usize, v: i16| {
        state[at..at + 2].copy_from_slice(&v.to_le_bytes());
    };
    for field in [1, 2, 3, 5, 6, 7] {
        short(&mut state, 2 * field, rng.random_range(-2..45));
    }
    for row in 1..rows {
        let row = &mut state[ROWS_OFFSET + row * CARD_BYTES..][..CARD_BYTES];
        if rng.random_bool(0.1) {
            row.fill(0);
            continue;
        }
        let card = cards.choose(rng).expect("cards");
        let zone = rng.random_range(0..29);
        for (i, v) in [card.id, card.ident, card.types, card.props, zone]
            .into_iter()
            .enumerate()
        {
            row[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        short(row, 0x1A, rng.random_range(0..=12));
        for at in (0x14..0x1A).chain(0x1C..0x43).chain(0x52..0x62) {
            row[at] = rng.random_bool(0.1) as u8;
        }
        for at in (0x44..0x52).step_by(2) {
            let v = if rng.random_bool(0.2) {
                rng.random_range(-2..20)
            } else {
                0
            };
            short(row, at, v);
        }
    }
    for seat in 0..6 {
        let player = &mut state[PLAYER_OFFSET + seat * PLAYER_BYTES..][..PLAYER_BYTES];
        for at in (0..PLAYER_BYTES).step_by(2) {
            short(player, at, rng.random_range(-3..60));
        }
        for at in [0x14, 0x15, 0x16, 0x38, 0x39, 0x3A, 0x3E, 0x3F, 0x40] {
            player[at] = rng.random_bool(0.5) as u8;
        }
        for at in [0x24, 0x28] {
            player[at..at + 4].copy_from_slice(&rng.random::<f32>().to_le_bytes());
        }
    }
    let filled: Vec<u32> = (0..rows as u32)
        .filter(|&r| state[ROWS_OFFSET + r as usize * CARD_BYTES..][..4] != [0; 4])
        .collect();
    let list_choice = !filled.is_empty() && rng.random_bool(0.5);
    let mut maybe = |max: u32| {
        if rng.random_bool(0.3) {
            rng.random_range(0..=max)
        } else {
            0
        }
    };
    let selections = (0..24)
        .map(|_| Selection {
            cards: (0..maybe(9))
                .map(|_| {
                    let row = maybe(rows as u32 - 1);
                    // The library reads outside its tokens for a list's empty rows.
                    if list_choice {
                        filled[row as usize % filled.len()]
                    } else {
                        row
                    }
                })
                .collect(),
            oks: (0..maybe(5)).map(|_| maybe(249)).collect(),
            name: match maybe(cards.len() as u32) {
                0 => 0,
                i => cards[i as usize - 1].id,
            },
            number: maybe(41),
            place: maybe(28),
        })
        .collect();
    Asked {
        state,
        viewer: maybe(5) as u8,
        hint: rng.random_range(0..HINTS as u32),
        source: rng.random_range(0..rows as u32),
        selections,
        list_choice,
    }
}

/// Largest differences seen, per kind of output.
#[derive(Default)]
struct Differences {
    requests: usize,
    scores: usize,
    win: f32,
    score: f32,
    policy: f32,
    /// Requests whose best candidate differs by more than rounding.
    choices: usize,
    network: Duration,
    library: Duration,
}

const WIN_TOLERANCE: f32 = 1e-3;
const TOLERANCE: f32 = 1e-2;

impl Differences {
    fn compare(&mut self, a: &Asked, brain: &mut Brain, oracle: &mut Oracle) -> Result<()> {
        let started = Instant::now();
        let ours = brain.score(
            &a.state,
            a.viewer,
            a.hint,
            a.source,
            &a.selections,
            a.list_choice,
        )?;
        self.network += started.elapsed();
        let started = Instant::now();
        let theirs = oracle.score(
            &a.state,
            a.viewer,
            a.hint,
            a.source,
            &a.selections,
            a.list_choice,
        )?;
        self.library += started.elapsed();
        self.requests += 1;
        self.scores += a.selections.len();
        let worst = |a: &[f32], b: &[f32], scale: bool| {
            a.iter()
                .zip(b)
                .map(|(a, b)| (a - b).abs() / if scale { 1.0 + b.abs() } else { 1.0 })
                .fold(0.0, f32::max)
        };
        self.win = self
            .win
            .max(worst(&ours.0.win, &theirs.0.win, false))
            .max(worst(&ours.0.relative, &theirs.0.relative, false));
        self.score = self.score.max(worst(&ours.0.score, &theirs.0.score, true));
        self.policy = self.policy.max(worst(&ours.1, &theirs.1, true));
        let best = |s: &[f32]| (0..s.len()).fold(0, |b, i| if s[i] > s[b] { i } else { b });
        let (o, t) = (best(&ours.1), best(&theirs.1));
        if o != t && theirs.1[t] - theirs.1[o] > 1e-4 {
            self.choices += 1;
        }
        Ok(())
    }

    fn report(&self, what: &str) -> Result<()> {
        println!(
            "{what}: {} requests, {} candidates; largest differences: win {:.1e}, score {:.1e}, \
             policy {:.1e}, {} other choices; {:.0} µs a request here, {:.0} µs in the library",
            self.requests,
            self.scores,
            self.win,
            self.score,
            self.policy,
            self.choices,
            self.network.as_secs_f64() * 1e6 / self.requests as f64,
            self.library.as_secs_f64() * 1e6 / self.requests as f64,
        );
        ensure!(
            self.win < WIN_TOLERANCE
                && self.score < TOLERANCE
                && self.policy < TOLERANCE
                && self.choices == 0,
            "the network doesn't match the library's"
        );
        Ok(())
    }
}

/// Runs positions from `games` random games, and as many scrambled ones, through both.
pub fn network(tables: &Tables, native: &Native, games: u64) -> Result<()> {
    let network = native.network()?;
    let mut listener = Listener {
        brain: Brain::new(network.clone()),
        asked: Vec::new(),
    };
    for seed in 0..games {
        let players = if seed % 4 == 3 { 3 } else { 2 };
        play(tables, deal(players, seed)?, &mut listener, |_| Ok(true))?;
    }
    let asked = listener.asked;
    let mut cards: Vec<&CardInfo> = tables.cards.values().collect();
    cards.sort_by_key(|c| c.id);
    let threads = std::thread::available_parallelism()?.get().min(8);
    let (mut real, mut scrambled) = (Differences::default(), Differences::default());
    let parts: Vec<Result<(Differences, Differences)>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                let (asked, cards, network) = (&asked, &cards, network.clone());
                s.spawn(move || {
                    let mut oracle = Oracle::start(native)?;
                    let mut brain = Brain::new(network);
                    let mut rng = StdRng::seed_from_u64(t as u64);
                    let (mut real, mut odd) = (Differences::default(), Differences::default());
                    // A few of each game's requests, spread over the threads.
                    for a in asked.iter().skip(t).step_by(threads * 5) {
                        real.compare(a, &mut brain, &mut oracle)?;
                        odd.compare(&scramble(a, cards, &mut rng), &mut brain, &mut oracle)?;
                    }
                    Ok((real, odd))
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(anyhow!("a thread panicked")))
            })
            .collect()
    });
    for part in parts {
        let (a, b) = part?;
        for (all, d) in [(&mut real, a), (&mut scrambled, b)] {
            all.requests += d.requests;
            all.scores += d.scores;
            all.win = all.win.max(d.win);
            all.score = all.score.max(d.score);
            all.policy = all.policy.max(d.policy);
            all.choices += d.choices;
            all.network += d.network;
            all.library += d.library;
        }
    }
    let result = real.report("played positions");
    scrambled.report("scrambled positions")?;
    result
}

/// Times the search as the server runs it, over decisions of seeded random games.
pub fn bench(tables: &Tables, native: &Native, options: Bench) -> Result<()> {
    if options.config.iterations == 0 {
        bail!("give --search-iterations");
    }
    let dir = std::env::temp_dir().join(format!("tgg-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let result = bench_in(&dir, tables, native, options);
    std::fs::remove_dir_all(&dir)?;
    result
}

pub struct Bench {
    pub config: search::Config,
    pub threads: usize,
    pub emulated: bool,
    pub first: u64,
    pub games: u64,
    pub every: usize,
}

fn bench_in(dir: &std::path::Path, tables: &Tables, native: &Native, options: Bench) -> Result<()> {
    let mut answers = DefaultHasher::new();
    let mut times = Vec::new();
    let mut evals = 0;
    for game in options.first..options.first + options.games {
        let state = Some(StateDir::Local(dir.into()));
        let mut search = Search::new(
            native.clone(),
            state,
            options.config,
            options.threads,
            options.emulated,
            false,
        );
        let mut scorer = native.scorer(options.emulated)?;
        let mut searcher = native.scorer(options.emulated)?;
        let mut policy = Policy::new(tables, false);
        let mut decision = 0;
        play(tables, deal(2, game)?, scorer.as_mut(), |table| {
            decision += 1;
            if decision % options.every != 0 {
                return Ok(true);
            }
            let seat = table.deciding().expect("a decision");
            let name = format!("bench{game}");
            let saved = serde_json::to_vec(&BTreeMap::from([("table", table)]))?;
            std::fs::write(dir.join(format!("{name}.json")), saved)?;
            let view = table.view_from(seat, table.game().log().len());
            let started = Instant::now();
            match search.choose(tables, &mut policy, searcher.as_mut(), &name, &view) {
                Ok(Some((answer, stats))) => {
                    times.push(started.elapsed().as_secs_f64());
                    evals += stats.evals;
                    (decision, answer, stats.evals).hash(&mut answers);
                }
                Ok(None) => {}
                Err(e) => eprintln!("not searched: game {game}, decision {decision}: {e:#}"),
            }
            Ok(true)
        })?;
    }
    ensure!(!times.is_empty(), "no decision was searched");
    let total: f64 = times.iter().sum();
    times.sort_by(f64::total_cmp);
    println!(
        "{} searches: {:.3} s each (median {:.3}, longest {:.3}), {:.0} evaluations each, {:.0} a second, answers {:016x}",
        times.len(),
        total / times.len() as f64,
        times[times.len() / 2],
        times[times.len() - 1],
        evals as f64 / times.len() as f64,
        evals as f64 / total,
        answers.finish(),
    );
    Ok(())
}
