//! PUCT search over sampled worlds of a hosted game, with TGG's network for priors and
//! values. Each world has its own tree, thread and network process; the root answer with
//! the most visits over all worlds is played.

use crate::oracle::{Native, Oracle, Scorer};
use crate::policy::Policy;
use crate::tables::Tables;
use crate::world::{StateDir, sample};
use anyhow::{Result, anyhow, bail};
use dominion_agent::{AgentView, Answer, Table};
use dominion_engine::PlayerId;
use rand::SeedableRng;
use rand::rngs::StdRng;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

const C_BASE: f32 = 19652.0;
const C_INIT: f32 = 0.6;
const MAX_CHAIN: usize = 400;

/// A root answer's indices, visits, total value for the seat and prior.
type RootEdge = (Vec<u32>, u32, f32, f32);

struct Edge {
    indices: Vec<u32>,
    prior: f32,
    child: Option<Box<Node>>,
    visits: u32,
    total: [f32; 2],
}

struct Node {
    table: Table,
    seat: usize,
    terminal: Option<[f32; 2]>,
    edges: Vec<Edge>,
    visits: u32,
    value: [f32; 2],
}

fn softmax(scores: &[f32]) -> Vec<f32> {
    let top = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = scores.iter().map(|s| (s - top).exp()).collect();
    let total: f32 = exps.iter().sum();
    exps.iter().map(|e| e / total).collect()
}

fn view_of(table: &Table, seat: PlayerId) -> AgentView {
    table.view_from(seat, table.game().log().len())
}

struct Worker {
    oracle: Oracle,
}

impl Worker {
    /// The first node at or after `table` with more than one answer to consider.
    fn node(&mut self, policy: &mut Policy, mut table: Table) -> Result<Node> {
        for _ in 0..MAX_CHAIN {
            if let Some(outcome) = table.game().outcome() {
                let mut v = [0.0; 2];
                for w in &outcome.winners {
                    if w.index() < 2 {
                        v[w.index()] = 1.0 / outcome.winners.len() as f32;
                    }
                }
                return Ok(Node {
                    table,
                    seat: 0,
                    terminal: Some(v),
                    edges: vec![],
                    visits: 0,
                    value: v,
                });
            }
            let seat = table
                .deciding()
                .ok_or_else(|| anyhow!("no decision and no outcome"))?;
            let view = view_of(&table, seat);
            let exp = policy.expand(&view, &mut self.oracle);
            if exp.candidates.len() > 1 {
                let priors = softmax(&exp.candidates.iter().map(|c| c.1).collect::<Vec<_>>());
                let value = match exp.win {
                    Some(w) => w,
                    None => policy.values(&view, &mut self.oracle)?,
                };
                let edges = exp
                    .candidates
                    .into_iter()
                    .zip(priors)
                    .map(|((indices, _), prior)| Edge {
                        indices,
                        prior,
                        child: None,
                        visits: 0,
                        total: [0.0; 2],
                    })
                    .collect();
                return Ok(Node {
                    table,
                    seat: seat.index(),
                    terminal: None,
                    edges,
                    visits: 0,
                    value,
                });
            }
            let indices = exp
                .candidates
                .into_iter()
                .next()
                .map(|c| c.0)
                .unwrap_or_default();
            answer(&mut table, seat, indices)?;
        }
        bail!("no branching decision within the chain limit")
    }

    /// One iteration below `node`: descend by PUCT, expand one edge, back the value up.
    fn simulate(&mut self, policy: &mut Policy, node: &mut Node) -> Result<[f32; 2]> {
        if let Some(t) = node.terminal {
            return Ok(t);
        }
        let e = select(node);
        let seat = PlayerId(node.seat as u8);
        let values = match node.edges[e].child.as_deref_mut() {
            Some(child) => self.simulate(policy, child)?,
            None => {
                let mut table = node.table.clone();
                answer(&mut table, seat, node.edges[e].indices.clone())?;
                let child = self.node(policy, table)?;
                let v = child.terminal.unwrap_or(child.value);
                node.edges[e].child = Some(Box::new(child));
                v
            }
        };
        node.visits += 1;
        let edge = &mut node.edges[e];
        edge.visits += 1;
        edge.total[0] += values[0];
        edge.total[1] += values[1];
        Ok(values)
    }
}

fn answer(table: &mut Table, seat: PlayerId, indices: Vec<u32>) -> Result<()> {
    let answer = Answer {
        decision: table.decision_id().unwrap_or_default(),
        indices: Some(indices),
        name: None,
    };
    table.answer(seat, &answer).map_err(|e| anyhow!("{e}"))
}

fn select(node: &Node) -> usize {
    let scale = ((1.0 + node.visits as f32 + C_BASE) / C_BASE).ln() + C_INIT;
    let root_n = (node.visits.max(1) as f32).sqrt();
    let fpu = node.value[node.seat];
    let mut best = 0;
    let mut best_score = f32::NEG_INFINITY;
    for (i, e) in node.edges.iter().enumerate() {
        let q = if e.visits > 0 {
            e.total[node.seat] / e.visits as f32
        } else {
            fpu
        };
        let s = q + scale * e.prior * root_n / (1.0 + e.visits as f32);
        if s > best_score {
            best = i;
            best_score = s;
        }
    }
    best
}

pub struct Search {
    pub iterations: u32,
    pub verbose: bool,
    state: StateDir,
    native: Native,
    workers: Vec<Worker>,
    worlds: usize,
}

pub struct Stats {
    pub overridden: bool,
}

impl Search {
    pub fn new(
        native: Native,
        state: StateDir,
        iterations: u32,
        worlds: usize,
        verbose: bool,
    ) -> Search {
        Search {
            iterations,
            verbose,
            state,
            native,
            workers: Vec::new(),
            worlds: worlds.max(1),
        }
    }

    /// The searched answer, or None where search doesn't apply.
    pub fn choose(
        &mut self,
        tables: &Tables,
        policy: &mut Policy,
        scorer: &mut dyn Scorer,
        game: &str,
        view: &AgentView,
    ) -> Result<Option<(Vec<u32>, Stats)>> {
        if view.opponents.len() != 1 || self.iterations == 0 {
            return Ok(None);
        }
        let exp = policy.expand(view, scorer);
        if exp.candidates.len() < 2 {
            return Ok(None);
        }
        let wanted: HashSet<Vec<u32>> = exp.candidates.iter().map(|c| c.0.clone()).collect();
        let prior_best = {
            let p = softmax(&exp.candidates.iter().map(|c| c.1).collect::<Vec<_>>());
            let i = (0..p.len()).fold(0, |b, i| if p[i] > p[b] { i } else { b });
            exp.candidates[i].0.clone()
        };
        while self.workers.len() < self.worlds {
            self.workers.push(Worker {
                oracle: Oracle::start(&self.native)?,
            });
        }
        let decision = view
            .decision
            .as_ref()
            .ok_or_else(|| anyhow!("no decision"))?;
        let seat = view.seat.ok_or_else(|| anyhow!("no seat"))? as usize;
        let started = Instant::now();
        let saved = self.state.table(game, &decision.id)?;
        let share = (self.iterations as usize / self.worlds).max(1);
        let verbose = self.verbose;
        let results: Vec<Result<Option<Vec<RootEdge>>>> = std::thread::scope(|s| {
            let handles: Vec<_> = self
                .workers
                .iter_mut()
                .map(|w| {
                    let saved = &saved;
                    let wanted = &wanted;
                    s.spawn(move || -> Result<Option<Vec<RootEdge>>> {
                        let mut rng = StdRng::from_os_rng();
                        let mut policy = Policy::new(tables, verbose);
                        let table = sample(saved, seat, &mut rng)?;
                        if table.deciding() != Some(PlayerId(seat as u8)) {
                            bail!("the seat isn't deciding in the saved game");
                        }
                        let mut root = w.node(&mut policy, table)?;
                        let got: HashSet<Vec<u32>> =
                            root.edges.iter().map(|e| e.indices.clone()).collect();
                        if root.terminal.is_some() || root.seat != seat || &got != wanted {
                            return Ok(None);
                        }
                        for _ in 0..share {
                            w.simulate(&mut policy, &mut root)?;
                        }
                        Ok(Some(
                            root.edges
                                .iter()
                                .map(|e| (e.indices.clone(), e.visits, e.total[seat], e.prior))
                                .collect(),
                        ))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err(anyhow!("a search thread panicked")))
                })
                .collect()
        });
        let mut visits: HashMap<Vec<u32>, (u32, f32, f32)> = HashMap::new();
        for r in results {
            let Some(edges) = r? else {
                policy.count_pub("search root mismatches");
                return Ok(None);
            };
            for (ix, n, total, prior) in edges {
                let e = visits.entry(ix).or_insert((0, 0.0, prior));
                e.0 += n;
                e.1 += total;
            }
        }
        let best = visits
            .iter()
            .max_by(|a, b| (a.1.0, a.1.2).partial_cmp(&(b.1.0, b.1.2)).unwrap())
            .map(|(k, _)| k.clone())
            .ok_or_else(|| anyhow!("no root edges"))?;
        if self.verbose {
            let labels: HashMap<u32, &str> = decision
                .options
                .iter()
                .map(|o| (o.index, o.label.as_str()))
                .collect();
            let mut top: Vec<_> = visits.iter().collect();
            top.sort_by_key(|e| std::cmp::Reverse(e.1.0));
            let text: Vec<String> = top
                .iter()
                .take(5)
                .map(|(k, (n, t, p))| {
                    let name = k
                        .iter()
                        .map(|i| labels.get(i).copied().unwrap_or("?"))
                        .collect::<Vec<_>>()
                        .join("+");
                    let q = if *n > 0 { t / *n as f32 } else { f32::NAN };
                    format!(
                        "{} n={n} p={p:.2} q={q:.3}",
                        if name.is_empty() { "none".into() } else { name }
                    )
                })
                .collect();
            println!(
                "search {} ({:.1}s): {}",
                decision.prompt,
                started.elapsed().as_secs_f32(),
                text.join("; ")
            );
        }
        let overridden = best != prior_best;
        Ok(Some((best, Stats { overridden })))
    }
}
