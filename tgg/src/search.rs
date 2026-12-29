//! TGG's search at Hard, over Arena's engine: `MCTS_CreateRoot`, `MCTS_Run`,
//! `MCTS_MakeDecision`, its backup (`FUN_0044e0f4`) and `MCTS_ExtractBest` in
//! libTGGAndroid.so 1.0.3315, with `DomAIInitOne`'s settings for difficulty 2.
//!
//! One tree of information sets, kept between decisions of a game. Each simulation
//! starts from one of 75 sampled worlds (TGG reseeds its generator from 75 streams by
//! simulation number), so a move leads to as many children as outcomes it had. A node
//! is what the searching seat knows there, with the seat to decide; its edges are the
//! answers seen in any world, of which a simulation picks among those its world allows.
//! Leaves are valued by the network from the searching seat's view.
//!
//! Where Arena differs from TGG's engine: candidates are the bridge's, an opponent's
//! priors come from that opponent's view of the world, and worker threads share the tree
//! with a virtual loss on paths in flight (one thread searches exactly as TGG does).

use crate::oracle::{Native, Net, Scorer};
use crate::policy::{Expansion, Policy};
use crate::tables::Tables;
use crate::world::{StateDir, WorldSource};
use anyhow::{Result, anyhow, bail};
use dominion_agent::{AgentView, Answer, Determinizer, FromViewError, Table, map_answer_to_view};
use dominion_engine::PlayerId;
use rand::SeedableRng;
use rand::rngs::StdRng;
use serde::Serialize;
use std::collections::HashMap;
use std::hash::BuildHasher;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// `MCTSConfig` as `DomAIInitOne` sets it for Hard in a two-player game.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// 0x1c: simulations' target, in network evaluations.
    pub iterations: u32,
    /// 0x08, 0x0c: the AlphaZero exploration schedule.
    pub c_base: f32,
    pub c_init: f32,
    /// 0x20: root pruning; with it the target grows by `1 + prune * PRUNE_BUDGET`.
    pub prune: f32,
    /// 0x4c: weight of asinh(score) in a position's utility.
    pub score_weight: f32,
    /// Seeds the sampled worlds, for searches that can be repeated (on one thread).
    pub seed: Option<u64>,
}

pub const HARD: Config = Config {
    iterations: 800,
    c_base: 19652.0,
    c_init: 0.8218,
    prune: 4.0,
    score_weight: 0.6,
    seed: None,
};

const PRUNE_BUDGET: f32 = 0.35;
const SCORE_SCALE: f32 = 0.15;
const CERTAIN_WIN: f32 = 0.1;
const FPU_REDUCTION: f32 = 0.2;
const FORCED_PLAYOUTS: f32 = 2.0;
const PROVEN_BONUS: f32 = 10.0;
const PROVEN_PENALTY: f32 = 1.0;
const WORLDS: usize = 75;
/// Hints searched on turns after the root's (`MCTS_MakeDecision`'s mask 0x251 from hint
/// 3): buying, trashing and gaining. Other decisions on those turns go by the prior.
const LATER_TURN_HINTS: [u32; 4] = [3, 7, 9, 12];
/// A Way decision gets no budget beyond two simulations an answer.
const WAY: u32 = 24;
const MAX_CHAIN: usize = 400;
const MAX_NODES: usize = 1_000_000;
/// Tables one search keeps to pass through again, in bytes. Past it, simulations play
/// their answers again.
const MAX_KEPT: usize = 2 << 30;

type Values = [f32; 2];
type TurnKey = (Option<u32>, Option<u8>, Option<String>);

struct Edge {
    key: String,
    logit: f32,
    visits: u32,
    inflight: u32,
    q: Values,
    /// Steps to a won ending whatever the opponent does, 0 if not proven.
    proven: u32,
    pruned: bool,
    /// Child nodes this answer led to and how often.
    children: Vec<(usize, u32)>,
}

struct Node {
    seat: usize,
    turn: TurnKey,
    hint: Option<u32>,
    terminal: bool,
    own: Values,
    mean: Values,
    visits: u32,
    inflight: u32,
    proven: u32,
    edges: Vec<Edge>,
    /// By the options a world offers here.
    variants: HashMap<u64, Variant>,
}

struct Variant {
    /// The edges the options allow and each one's indices.
    allowed: Vec<(usize, Vec<u32>)>,
    priors: Vec<f32>,
    max_prior: f32,
}

#[derive(Default)]
struct Tree {
    searcher: usize,
    nodes: Vec<Node>,
    index: HashMap<u64, usize>,
    /// Decisions with one answer, stepped through: by (node key, options).
    passes: HashMap<(u64, u64), Vec<u32>>,
    evals: u64,
}

/// A position's utility per seat (`FUN_0044d2d8`): win chance plus the squashed score,
/// with a bonus for a certain win.
fn utility(net: &Net, cfg: &Config) -> Values {
    std::array::from_fn(|i| {
        let u = net.win[i] + cfg.score_weight * SCORE_SCALE * net.score[i].asinh();
        if net.win[i] == 1.0 {
            u + CERTAIN_WIN
        } else {
            u
        }
    })
}

/// A finished game's utility per seat and whether the searcher won it outright
/// (`FUN_00456a38`): the score term is the margin to the leader, or the leader's lead.
fn ending(table: &Table, searcher: usize, cfg: &Config) -> Option<(Values, bool)> {
    let outcome = table.game().outcome()?;
    let mut win = [0.0f32; 2];
    let winners: Vec<usize> = outcome.winners.iter().map(|w| w.index()).collect();
    for &w in &winners {
        if w < 2 {
            win[w] = 1.0 / winners.len() as f32;
        }
    }
    let scores: Vec<i32> = (0..2)
        .map(|i| outcome.scores.get(i).copied().unwrap_or(0))
        .collect();
    let mut sorted = scores.clone();
    sorted.sort_by(|a, b| b.cmp(a));
    let mut u = [0.0; 2];
    for i in 0..2 {
        let margin = if scores[i] == sorted[0] {
            sorted[0] - sorted[1]
        } else {
            scores[i] - sorted[0]
        };
        u[i] = win[i] + cfg.score_weight * SCORE_SCALE * (margin as f32).asinh();
        if win[i] == 1.0 {
            u[i] += CERTAIN_WIN;
        }
    }
    Some((u, win[searcher] == 1.0))
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let top = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|s| (s - top).exp()).collect();
    let total: f32 = exps.iter().sum();
    exps.iter().map(|e| e / total).collect()
}

fn hash_of(parts: &impl Serialize) -> Result<u64> {
    Ok(foldhash::quality::FixedState::default().hash_one(serde_json::to_vec(parts)?))
}

/// `seat`'s view, without the log or the decision's id: what tells positions apart.
fn view_of(table: &Table, seat: PlayerId) -> AgentView {
    let mut view = table.view_from(seat, table.game().log().len());
    if let Some(d) = view.decision.as_mut() {
        d.id.clear();
    }
    view
}

/// What the searcher knows at a decision, and who decides what: the node's key.
fn node_key(searcher: &AgentView, deciding: &AgentView) -> Result<u64> {
    let theirs = match (&deciding.decision, deciding.seat == searcher.seat) {
        (_, true) => None,
        (Some(d), false) => Some((deciding.seat, &d.kind, &d.purpose, &d.prompt, &d.source)),
        (None, false) => bail!("the deciding seat has no decision"),
    };
    hash_of(&(searcher, theirs))
}

/// The options a world offers at a decision.
fn variant_key(deciding: &AgentView) -> Result<u64> {
    let d = deciding
        .decision
        .as_ref()
        .ok_or_else(|| anyhow!("no decision"))?;
    hash_of(&(&d.groups, &d.options, d.min, d.max))
}

fn turn_of(view: &AgentView) -> TurnKey {
    (view.turn.number, view.turn.player, view.turn.extra.clone())
}

fn answer(table: &mut Table, seat: PlayerId, indices: Vec<u32>) -> Result<()> {
    let answer = Answer {
        decision: table.decision_id().unwrap_or_default(),
        indices: Some(indices),
        name: None,
    };
    table.answer(seat, &answer).map_err(|e| anyhow!("{e}"))
}

impl Tree {
    fn add_variant(&mut self, n: usize, sig: u64, exp: &Expansion) {
        let node = &mut self.nodes[n];
        if node.variants.contains_key(&sig) {
            return;
        }
        let mut allowed = Vec::with_capacity(exp.candidates.len());
        for ((indices, logit), key) in exp.candidates.iter().zip(&exp.keys) {
            let e = match node.edges.iter().position(|e| &e.key == key) {
                Some(e) => e,
                None => {
                    node.edges.push(Edge {
                        key: key.clone(),
                        logit: *logit,
                        visits: 0,
                        inflight: 0,
                        q: [0.0; 2],
                        proven: 0,
                        pruned: false,
                        children: Vec::new(),
                    });
                    node.edges.len() - 1
                }
            };
            allowed.push((e, indices.clone()));
        }
        let logits: Vec<f32> = allowed.iter().map(|(e, _)| node.edges[*e].logit).collect();
        let priors = softmax(&logits);
        let variant = Variant {
            max_prior: priors.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
            allowed,
            priors,
        };
        node.variants.insert(sig, variant);
    }

    #[allow(clippy::too_many_arguments)]
    fn insert(
        &mut self,
        key: u64,
        seat: usize,
        turn: TurnKey,
        hint: Option<u32>,
        terminal: bool,
        values: Values,
        proven: bool,
    ) -> usize {
        if let Some(&n) = self.index.get(&key) {
            return n;
        }
        self.nodes.push(Node {
            seat,
            turn,
            hint,
            terminal,
            own: values,
            mean: values,
            visits: 0,
            inflight: 0,
            proven: if terminal && proven { 1 } else { 0 },
            edges: Vec::new(),
            variants: HashMap::new(),
        });
        let n = self.nodes.len() - 1;
        self.index.insert(key, n);
        n
    }

    /// `MCTS_MakeDecision`'s choice among the answers this world allows, as an index
    /// into the node's edges.
    fn select(&self, n: usize, sig: u64, depth: usize, root_turn: &TurnKey, cfg: &Config) -> usize {
        let node = &self.nodes[n];
        let Variant {
            allowed,
            priors,
            max_prior,
        } = &node.variants[&sig];
        let visited_mass: f32 = allowed
            .iter()
            .zip(priors)
            .filter(|((e, _), _)| node.edges[*e].visits > 0)
            .map(|(_, p)| p)
            .sum();
        let fpu = node.mean[node.seat] - FPU_REDUCTION * visited_mass.sqrt();
        let prior_only =
            &node.turn != root_turn && !node.hint.is_some_and(|h| LATER_TURN_HINTS.contains(&h));
        let parent = (node.visits + node.inflight) as f32;
        let scale = parent.sqrt() * (cfg.c_init + ((parent + cfg.c_base + 1.0) / cfg.c_base).ln());
        let searcher_node = node.seat == self.searcher;
        let mut best = (usize::MAX, -999.0f32);
        for ((e, _), &p) in allowed.iter().zip(priors) {
            let edge = &node.edges[*e];
            if depth == 0 && edge.pruned {
                continue;
            }
            let score = if prior_only {
                p
            } else {
                let mut q = if edge.visits == 0 {
                    if p < *max_prior {
                        fpu
                    } else {
                        node.mean[node.seat]
                    }
                } else {
                    let mut q = edge.q[node.seat];
                    if edge.proven > 0 {
                        if searcher_node {
                            q += PROVEN_BONUS / edge.proven as f32;
                        } else {
                            q -= PROVEN_PENALTY;
                        }
                    }
                    if depth == 0
                        && ((edge.visits + edge.inflight) as i32)
                            < (FORCED_PLAYOUTS * p * parent).sqrt() as i32
                    {
                        q += 1.0;
                    }
                    q
                };
                if edge.inflight > 0 {
                    q -= edge.inflight as f32 / (edge.visits + edge.inflight) as f32;
                }
                q + p * scale / (1.0 + (edge.visits + edge.inflight) as f32)
            };
            if score > best.1 {
                best = (*e, score);
            }
        }
        if best.0 == usize::MAX {
            allowed[0].0
        } else {
            best.0
        }
    }

    /// Counts a finished simulation along its path and works every node on it out again
    /// from its children, leaf first (`FUN_0044e0f4`).
    fn backup(&mut self, path: &[(usize, usize)], leaf: usize) {
        for (i, &(n, e)) in path.iter().enumerate() {
            let child = path.get(i + 1).map_or(leaf, |p| p.0);
            let node = &mut self.nodes[n];
            node.visits += 1;
            node.inflight -= 1;
            let edge = &mut node.edges[e];
            edge.visits += 1;
            edge.inflight -= 1;
            match edge.children.iter_mut().find(|c| c.0 == child) {
                Some(c) => c.1 += 1,
                None => edge.children.push((child, 1)),
            }
        }
        for &(n, _) in path.iter().rev() {
            self.recompute(n);
        }
    }

    fn recompute(&mut self, n: usize) {
        if self.nodes[n].terminal {
            return;
        }
        let searcher = self.searcher;
        let mut edges = std::mem::take(&mut self.nodes[n].edges);
        for e in edges.iter_mut().filter(|e| e.visits > 0) {
            e.proven = if e.children.iter().any(|c| self.nodes[c.0].proven == 0) {
                0
            } else {
                e.children
                    .iter()
                    .map(|c| self.nodes[c.0].proven)
                    .max()
                    .unwrap_or(0)
            };
            let total: u32 = e.children.iter().map(|c| c.1).sum();
            let mut q = [0.0; 2];
            for &(c, count) in &e.children {
                for (s, v) in q.iter_mut().enumerate() {
                    *v += count as f32 * self.nodes[c].mean[s];
                }
            }
            for v in q.iter_mut() {
                *v /= total.max(1) as f32;
            }
            e.q = q;
        }
        let all_proven = edges.iter().all(|e| e.visits > 0 && e.proven > 0);
        let shortest = edges
            .iter()
            .filter(|e| e.visits > 0 && e.proven > 0)
            .map(|e| e.proven)
            .min();
        let node = &mut self.nodes[n];
        let steps = shortest.map_or(0, |s| s + 1);
        node.proven = if node.seat == searcher || all_proven {
            steps
        } else {
            0
        };
        let mut sum = node.own;
        let mut weight = 1.0;
        for e in edges.iter().filter(|e| e.visits > 0) {
            weight += e.visits as f32;
            for (s, q) in sum.iter_mut().zip(e.q) {
                *s += e.visits as f32 * q;
            }
        }
        node.mean = [sum[0] / weight, sum[1] / weight];
        node.edges = edges;
    }
}

struct Worker {
    scorer: Box<dyn Scorer + Send>,
}

/// Where a world got to in the tree. The same answers always lead it to the same place,
/// so later simulations in that world pass through without playing them again.
enum Place {
    Decision(Box<Decision>),
    /// The game ended, at this node.
    End(usize),
}

struct Decision {
    table: Table,
    seat: PlayerId,
    node: usize,
    /// The node's variant this world offers.
    sig: u64,
    /// Where each edge taken so far led.
    next: Mutex<HashMap<usize, Arc<Place>>>,
}

impl Place {
    /// About how many bytes it takes: a table is mostly its log, which grows all game
    /// and doubles its room when a copy is added to.
    fn size(&self) -> usize {
        match self {
            Place::Decision(d) => 50_000 + 2 * size_of_val(d.table.game().log()),
            Place::End(_) => 0,
        }
    }
}

/// What one search shares among its threads.
struct Run<'a> {
    cfg: Config,
    tree: &'a Mutex<Tree>,
    source: &'a WorldSource,
    seat: usize,
    root: usize,
    root_key: u64,
    root_turn: TurnKey,
    /// Where each sampled world starts, or none if that isn't the decision searched.
    worlds: Vec<OnceLock<Option<Arc<Place>>>>,
    /// About how many bytes the places kept take.
    kept: AtomicUsize,
    started: AtomicU32,
    stop: AtomicBool,
    target: u32,
    max_iterations: u32,
    evals_at_start: u64,
    mismatches: AtomicU32,
}

enum Step {
    Done,
    Mismatch,
}

impl Run<'_> {
    fn world(&self, i: usize) -> Result<Table> {
        let mut rng = match self.cfg.seed {
            Some(seed) => StdRng::seed_from_u64(seed ^ (i % self.worlds.len()) as u64),
            None => StdRng::from_os_rng(),
        };
        self.source.sample(self.seat, &mut rng)
    }

    /// Prunes root answers that can no longer catch the most visited one and says
    /// whether the search should go on (`MCTS_Run`), then claims a simulation.
    fn claim(&self, tree: &mut Tree) -> Option<u32> {
        if self.stop.load(Ordering::SeqCst) {
            return None;
        }
        let i = self.started.load(Ordering::SeqCst);
        if self.cfg.prune > 0.0 {
            let root = &mut tree.nodes[self.root];
            let remaining = self.target.saturating_sub(i) as f32;
            let most = root.edges.iter().map(|e| e.visits).max().unwrap_or(0);
            let floor = (most as f32 - remaining / self.cfg.prune) as i64;
            let mut alive = 0;
            for e in root.edges.iter_mut() {
                e.pruned = (e.visits as i64) < floor;
                alive += (!e.pruned) as u32;
            }
            if i > 10 && alive < 2 {
                self.stop.store(true, Ordering::SeqCst);
                return None;
            }
        }
        if i > self.max_iterations {
            self.stop.store(true, Ordering::SeqCst);
            return None;
        }
        self.started.store(i + 1, Ordering::SeqCst);
        Some(i)
    }

    fn finished(&self, tree: &Tree) {
        let root = &tree.nodes[self.root];
        if tree.evals - self.evals_at_start >= self.target as u64
            && (root.visits >= self.target || root.visits as usize >= root.edges.len())
        {
            self.stop.store(true, Ordering::SeqCst);
        }
    }

    fn work(&self, w: &mut Worker, policy: &mut Policy) -> Result<()> {
        loop {
            let i = {
                let mut tree = self.tree.lock().unwrap();
                match self.claim(&mut tree) {
                    Some(i) => i,
                    None => return Ok(()),
                }
            };
            match self.simulate(w, policy, i as usize)? {
                Step::Done => {}
                Step::Mismatch => {
                    if self.mismatches.fetch_add(1, Ordering::SeqCst) > 2 * WORLDS as u32 {
                        bail!("sampled worlds don't reach the searched decision");
                    }
                }
            }
            self.finished(&self.tree.lock().unwrap());
        }
    }

    /// One simulation: down the tree in this world to a node not yet in it (or the
    /// end of the game), which is evaluated and backed up.
    fn simulate(&self, w: &mut Worker, policy: &mut Policy, world: usize) -> Result<Step> {
        let mut path: Vec<(usize, usize)> = Vec::new();
        let result = self.descend(w, policy, world, &mut path);
        let mut tree = self.tree.lock().unwrap();
        if let Ok(Some(leaf)) = result {
            tree.backup(&path, leaf);
            return Ok(Step::Done);
        }
        for &(n, e) in &path {
            tree.nodes[n].inflight -= 1;
            tree.nodes[n].edges[e].inflight -= 1;
        }
        result.map(|_| Step::Mismatch)
    }

    fn descend(
        &self,
        w: &mut Worker,
        policy: &mut Policy,
        world: usize,
        path: &mut Vec<(usize, usize)>,
    ) -> Result<Option<usize>> {
        let root = &self.worlds[world % self.worlds.len()];
        let mut place = match root.get() {
            Some(place) => place.clone(),
            None => {
                let place = self
                    .settle(w, policy, self.world(world)?, true)?
                    .map(|(place, _)| place);
                root.get_or_init(|| place).clone()
            }
        };
        loop {
            let here = match place.as_deref() {
                None => return Ok(None),
                Some(Place::End(n)) => {
                    self.tree.lock().unwrap().nodes[*n].visits += 1;
                    return Ok(Some(*n));
                }
                Some(Place::Decision(here)) => here,
            };
            let (e, indices) = {
                let mut tree = self.tree.lock().unwrap();
                let n = here.node;
                let e = tree.select(n, here.sig, path.len(), &self.root_turn, &self.cfg);
                let indices = tree.nodes[n].variants[&here.sig]
                    .allowed
                    .iter()
                    .find(|(x, _)| *x == e)
                    .map(|(_, ix)| ix.clone())
                    .ok_or_else(|| anyhow!("the chosen answer isn't allowed here"))?;
                tree.nodes[n].inflight += 1;
                tree.nodes[n].edges[e].inflight += 1;
                path.push((n, e));
                (e, indices)
            };
            let reached = here.next.lock().unwrap().get(&e).cloned();
            if reached.is_some() {
                place = reached;
                continue;
            }
            let mut table = here.table.clone();
            answer(&mut table, here.seat, indices)?;
            let Some((next, leaf)) = self.settle(w, policy, table, false)? else {
                return Ok(None);
            };
            if self.kept.load(Ordering::Relaxed) < MAX_KEPT {
                self.kept.fetch_add(next.size(), Ordering::Relaxed);
                here.next.lock().unwrap().insert(e, next.clone());
            }
            if leaf && let Place::Decision(next) = &*next {
                return Ok(Some(next.node));
            }
            place = Some(next);
        }
    }

    /// Steps through decisions with one answer to the next with more, or the end of the
    /// game, and finds or makes its node; whether the network just valued it. None if
    /// this world's `root` isn't the decision searched.
    fn settle(
        &self,
        w: &mut Worker,
        policy: &mut Policy,
        mut table: Table,
        root: bool,
    ) -> Result<Option<(Arc<Place>, bool)>> {
        let searcher = PlayerId(self.seat as u8);
        for passes in 0..=MAX_CHAIN {
            if let Some((values, proven)) = ending(&table, self.seat, &self.cfg) {
                let sv = view_of(&table, searcher);
                let key = hash_of(&("end", &sv))?;
                let mut tree = self.tree.lock().unwrap();
                let n = tree.insert(key, self.seat, turn_of(&sv), None, true, values, proven);
                return Ok(Some((Arc::new(Place::End(n)), false)));
            }
            let d = table
                .deciding()
                .ok_or_else(|| anyhow!("no decision and no outcome"))?;
            let sv = view_of(&table, searcher);
            let theirs = (d != searcher).then(|| view_of(&table, d));
            let dv = theirs.as_ref().unwrap_or(&sv);
            let key = node_key(&sv, dv)?;
            let sig = variant_key(dv)?;
            if root && passes == 0 && key != self.root_key {
                return Ok(None);
            }
            let (known, pass) = {
                let tree = self.tree.lock().unwrap();
                let pass = tree.passes.get(&(key, sig)).cloned();
                let known = tree
                    .index
                    .get(&key)
                    .map(|&n| (n, tree.nodes[n].variants.contains_key(&sig)));
                (known, pass)
            };
            if let Some(indices) = pass {
                answer(&mut table, d, indices)?;
                continue;
            }
            let exp = match known {
                Some((_, true)) => None,
                _ => Some(policy.expand(dv, w.scorer.as_mut())),
            };
            if let Some(exp) = &exp
                && exp.candidates.len() < 2
            {
                let indices = exp
                    .candidates
                    .first()
                    .map(|c| c.0.clone())
                    .unwrap_or_default();
                self.tree
                    .lock()
                    .unwrap()
                    .passes
                    .insert((key, sig), indices.clone());
                answer(&mut table, d, indices)?;
                continue;
            }
            let values = match (known, &exp) {
                (None, Some(exp)) => {
                    let net = match (d == searcher, exp.net) {
                        (true, Some(net)) => net,
                        _ => policy.values(&sv, w.scorer.as_mut())?,
                    };
                    Some(utility(&net, &self.cfg))
                }
                _ => None,
            };
            let mut tree = self.tree.lock().unwrap();
            let node = match (tree.index.get(&key).copied(), values, &exp) {
                // Another thread may have made this node while this one valued it.
                (Some(n), _, _) => n,
                (None, Some(values), Some(exp)) => {
                    let n =
                        tree.insert(key, d.index(), turn_of(dv), exp.hint, false, values, false);
                    tree.evals += 1;
                    tree.nodes[n].visits = 1;
                    n
                }
                _ => bail!("a node left the tree"),
            };
            if let Some(exp) = &exp {
                tree.add_variant(node, sig, exp);
            }
            drop(tree);
            let place = Place::Decision(Box::new(Decision {
                table,
                seat: d,
                node,
                sig,
                next: Mutex::default(),
            }));
            return Ok(Some((Arc::new(place), values.is_some())));
        }
        bail!("no branching decision within the chain limit")
    }
}

pub struct Search {
    pub cfg: Config,
    pub verbose: bool,
    threads: usize,
    emulated: bool,
    state: Option<StateDir>,
    native: Native,
    workers: Vec<Worker>,
    /// A tree per game and seat, kept between that seat's decisions.
    trees: HashMap<(String, usize), Mutex<Tree>>,
}

pub struct Stats {
    pub overridden: bool,
    /// Network evaluations the search added to its tree.
    pub evals: u64,
}

impl Search {
    pub fn new(
        native: Native,
        state: Option<StateDir>,
        cfg: Config,
        threads: usize,
        emulated: bool,
        verbose: bool,
    ) -> Search {
        Search {
            cfg,
            verbose,
            threads: threads.max(1),
            emulated,
            state,
            native,
            workers: Vec::new(),
            trees: HashMap::new(),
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
        if view.opponents.len() != 1 || self.cfg.iterations == 0 {
            return Ok(None);
        }
        let decision = view
            .decision
            .as_ref()
            .ok_or_else(|| anyhow!("no decision"))?;
        let seat = view.seat.ok_or_else(|| anyhow!("no seat"))? as usize;
        let searcher = PlayerId(seat as u8);
        let started_at = Instant::now();
        let saved = match self.state.as_ref() {
            Some(state) => state.try_table(game, &decision.id)?,
            None => None,
        };
        let (real, source, from_view) = match saved {
            Some(real) => (real.clone(), WorldSource::Saved(Box::new(real)), false),
            None => {
                let det = match Determinizer::from_view(view) {
                    Ok(det) => det,
                    Err(FromViewError::NotTurnDecision) => {
                        policy.count_pub("search skipped (non-turn)");
                        return Ok(None);
                    }
                    Err(FromViewError::Unsupported(why)) => {
                        policy.count_pub("search skipped (unsupported)");
                        if self.verbose {
                            eprintln!("search skipped at {}: {why}", decision.prompt);
                        }
                        return Ok(None);
                    }
                    Err(e) => return Err(anyhow!("{e}")),
                };
                let mut rng = StdRng::from_os_rng();
                let real = det.sample(&mut rng).map_err(|e| anyhow!("{e}"))?;
                (real, WorldSource::View(Box::new(det)), true)
            }
        };
        if real.deciding() != Some(searcher) {
            bail!("the seat isn't deciding in the saved game");
        }
        let rv = view_of(&real, searcher);
        let mut root_policy = Policy::new(tables, self.verbose);
        root_policy.curse_guard = false;
        let exp = root_policy.expand(&rv, scorer);
        if exp.candidates.len() < 2 {
            return Ok(None);
        }
        let prior_best = {
            let p = softmax(&exp.candidates.iter().map(|c| c.1).collect::<Vec<_>>());
            let i = (0..p.len()).fold(0, |b, i| if p[i] > p[b] { i } else { b });
            exp.candidates[i].0.clone()
        };
        let root_key = node_key(&rv, &rv)?;
        let sig = variant_key(&rv)?;
        self.trees.retain(|(g, _), _| g == game);
        let tree_lock = self
            .trees
            .entry((game.to_string(), seat))
            .or_insert_with(|| Mutex::new(Tree::default()));
        {
            let tree = tree_lock.get_mut().unwrap();
            if tree.nodes.len() > MAX_NODES {
                *tree = Tree::default();
            }
            tree.searcher = seat;
            if !tree.index.contains_key(&root_key) {
                let net = match exp.net {
                    Some(net) => net,
                    None => root_policy.values(&rv, scorer)?,
                };
                let n = tree.insert(
                    root_key,
                    seat,
                    turn_of(&rv),
                    exp.hint,
                    false,
                    utility(&net, &self.cfg),
                    false,
                );
                tree.evals += 1;
                tree.nodes[n].visits = 1;
            }
            let n = tree.index[&root_key];
            tree.add_variant(n, sig, &exp);
        }
        while self.workers.len() < self.threads {
            self.workers.push(Worker {
                scorer: self.native.scorer(self.emulated)?,
            });
        }
        let tree_lock = &self.trees[&(game.to_string(), seat)];
        let (root, target, max_iterations, evals_at_start) = {
            let mut tree = tree_lock.lock().unwrap();
            let n = tree.index[&root_key];
            for e in tree.nodes[n].edges.iter_mut() {
                e.pruned = false;
            }
            let node = &tree.nodes[n];
            let scale = if node.hint == Some(WAY) { 0.0 } else { 1.0 };
            let mut target = (self.cfg.iterations as f32 * scale) as i64;
            if self.cfg.prune > 0.0 {
                target = ((self.cfg.prune * PRUNE_BUDGET + 1.0) * target as f32) as i64;
            }
            let edges = node.edges.len() as i64;
            let visits = node.visits as i64;
            if edges == 1 {
                target /= 10;
            }
            if target + visits < 2 * edges {
                target = 2 * edges - visits;
            }
            let total = (target + visits).max(2 * edges);
            let max_iterations = (3 * (total - visits)).max(0);
            (n, target.max(0) as u32, max_iterations as u32, tree.evals)
        };
        let mut run = Run {
            cfg: self.cfg,
            tree: tree_lock,
            source: &source,
            seat,
            root,
            root_key,
            root_turn: turn_of(&rv),
            worlds: (0..WORLDS).map(|_| OnceLock::new()).collect(),
            kept: AtomicUsize::new(0),
            started: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            target,
            max_iterations,
            evals_at_start,
            mismatches: AtomicU32::new(0),
        };
        let verbose = self.verbose;
        let results: Vec<Result<()>> = std::thread::scope(|s| {
            let handles: Vec<_> = self
                .workers
                .iter_mut()
                .map(|w| {
                    let run = &run;
                    s.spawn(move || -> Result<()> {
                        let mut policy = Policy::new(tables, verbose);
                        policy.curse_guard = false;
                        let r = run.work(w, &mut policy);
                        if r.is_err() {
                            run.stop.store(true, Ordering::SeqCst);
                        }
                        r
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
        // Freeing every world's tables takes a while, and the answer needn't wait for it.
        let worlds = std::mem::take(&mut run.worlds);
        std::thread::spawn(move || drop(worlds));
        for r in results {
            r?;
        }
        let tree = tree_lock.lock().unwrap();
        let node = &tree.nodes[root];
        let allowed = &node.variants[&sig].allowed;
        let best = extract_best(node, allowed, seat);
        let answer = allowed
            .iter()
            .find(|(e, _)| *e == best)
            .map(|(_, ix)| ix.clone())
            .ok_or_else(|| anyhow!("no root answer"))?;
        let engine_decision = rv
            .decision
            .as_ref()
            .ok_or_else(|| anyhow!("no reconstructed decision"))?;
        if self.verbose {
            let labels: HashMap<u32, &str> = engine_decision
                .options
                .iter()
                .map(|o| (o.index, o.label.as_str()))
                .collect();
            let mut top: Vec<_> = allowed.iter().zip(&node.variants[&sig].priors).collect();
            top.sort_by_key(|((e, _), _)| std::cmp::Reverse(node.edges[*e].visits));
            let text: Vec<String> = top
                .iter()
                .take(5)
                .map(|((e, ix), p)| {
                    let edge = &node.edges[*e];
                    let name = ix
                        .iter()
                        .map(|i| labels.get(i).copied().unwrap_or("?"))
                        .collect::<Vec<_>>()
                        .join("+");
                    format!(
                        "{} n={} p={p:.2} q={:.3}{}",
                        if name.is_empty() { "none".into() } else { name },
                        edge.visits,
                        edge.q[seat],
                        if edge.proven > 0 { " proven" } else { "" }
                    )
                })
                .collect();
            println!(
                "search {} ({:.1}s, {} sims, {} evals, {} nodes): {}",
                decision.prompt,
                started_at.elapsed().as_secs_f32(),
                run.started.load(Ordering::SeqCst),
                tree.evals - evals_at_start,
                tree.nodes.len(),
                text.join("; ")
            );
        }
        let mismatches = run.mismatches.load(Ordering::SeqCst);
        if mismatches > 0 {
            policy.count_pub("search world mismatches");
        }
        let overridden = answer != prior_best;
        let evals = tree.evals - evals_at_start;
        let final_answer = if from_view {
            match map_answer_to_view(engine_decision, decision, &answer) {
                Some(mapped) => mapped,
                None => {
                    policy.count_pub("search unmapped answer");
                    return Ok(None);
                }
            }
        } else {
            answer
        };
        Ok(Some((final_answer, Stats { overridden, evals })))
    }
}

/// `MCTS_ExtractBest` (`FUN_0044ea34`): among the most visited answers (of the proven
/// ones, if any), the best for the seat.
fn extract_best(node: &Node, allowed: &[(usize, Vec<u32>)], seat: usize) -> usize {
    let edges: Vec<&Edge> = allowed.iter().map(|(e, _)| &node.edges[*e]).collect();
    let proven = edges.iter().any(|e| e.proven > 0);
    let most = edges
        .iter()
        .filter(|e| !proven || e.proven > 0)
        .map(|e| e.visits)
        .max()
        .unwrap_or(0);
    let mut best = (allowed[0].0, f32::NEG_INFINITY);
    for (i, e) in edges.iter().enumerate() {
        if (proven && e.proven == 0) || e.visits < most {
            continue;
        }
        if e.q[seat] > best.1 {
            best = (allowed[i].0, e.q[seat]);
        }
    }
    best.0
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROOT: TurnKey = (Some(1), Some(0), None);

    fn expansion(logits: &[f32]) -> Expansion {
        Expansion {
            candidates: logits
                .iter()
                .enumerate()
                .map(|(i, l)| (vec![i as u32], *l))
                .collect(),
            keys: (0..logits.len()).map(|i| format!("a{i}")).collect(),
            net: None,
            hint: Some(3),
        }
    }

    fn node(tree: &mut Tree, key: u64, seat: usize, own: Values, logits: &[f32]) -> usize {
        let n = tree.insert(key, seat, ROOT, Some(3), false, own, false);
        tree.nodes[n].visits = 1;
        tree.add_variant(n, 0, &expansion(logits));
        n
    }

    fn leaf(tree: &mut Tree, key: u64, values: Values, terminal: bool, won: bool) -> usize {
        let n = tree.insert(key, 1, ROOT, None, terminal, values, won);
        tree.nodes[n].visits = 1;
        n
    }

    fn visit(tree: &mut Tree, path: &[(usize, usize)], leaf: usize) {
        for &(n, e) in path {
            tree.nodes[n].inflight += 1;
            tree.nodes[n].edges[e].inflight += 1;
        }
        tree.backup(path, leaf);
    }

    #[test]
    fn backup_weights_outcomes_and_the_nodes_own_value() {
        let mut tree = Tree::default();
        let root = node(&mut tree, 1, 0, [0.5, 0.5], &[0.0, 0.0]);
        let a = leaf(&mut tree, 2, [1.0, 0.0], false, false);
        let b = leaf(&mut tree, 3, [0.0, 1.0], false, false);
        visit(&mut tree, &[(root, 0)], a);
        visit(&mut tree, &[(root, 0)], a);
        visit(&mut tree, &[(root, 0)], b);
        let edge = &tree.nodes[root].edges[0];
        assert_eq!(edge.visits, 3);
        assert!((edge.q[0] - 2.0 / 3.0).abs() < 1e-6);
        // (own 0.5 + 3 visits at 2/3) / 4
        assert!((tree.nodes[root].mean[0] - 2.5 / 4.0).abs() < 1e-6);
    }

    #[test]
    fn a_win_is_proven_by_one_answer_for_the_searcher_and_all_for_the_opponent() {
        let mut tree = Tree::default();
        let mine = node(&mut tree, 1, 0, [0.5, 0.5], &[0.0, 0.0]);
        let theirs = node(&mut tree, 2, 1, [0.5, 0.5], &[0.0, 0.0]);
        let won = leaf(&mut tree, 3, [1.1, 0.0], true, true);
        let open = leaf(&mut tree, 4, [0.4, 0.6], false, false);
        visit(&mut tree, &[(mine, 0), (theirs, 0)], won);
        assert_eq!(tree.nodes[theirs].proven, 0);
        visit(&mut tree, &[(mine, 0), (theirs, 1)], open);
        assert_eq!(tree.nodes[theirs].proven, 0);
        visit(&mut tree, &[(mine, 0), (theirs, 1)], won);
        // The second answer led once to an unproven position.
        assert_eq!(tree.nodes[theirs].proven, 0);
        let mut tree = Tree::default();
        let mine = node(&mut tree, 1, 0, [0.5, 0.5], &[0.0, 0.0]);
        let won = leaf(&mut tree, 3, [1.1, 0.0], true, true);
        visit(&mut tree, &[(mine, 1)], won);
        assert_eq!(tree.nodes[mine].edges[1].proven, 1);
        assert_eq!(tree.nodes[mine].proven, 2);
    }

    #[test]
    fn unvisited_answers_start_below_the_node_unless_most_likely() {
        let mut tree = Tree::default();
        let root = node(&mut tree, 1, 0, [0.6, 0.4], &[2.0, 1.0, 0.0]);
        let low = leaf(&mut tree, 2, [0.1, 0.9], false, false);
        for _ in 0..3 {
            visit(&mut tree, &[(root, 0)], low);
        }
        // The top answer now looks bad; the unvisited second gets the node's value
        // less 0.2·√(prior of the first), the third the same.
        let pick = tree.select(root, 0, 1, &ROOT, &HARD);
        assert_eq!(pick, 1);
        // At the root, an answer below √(2·p·N) visits is pushed with +1.
        let other = leaf(&mut tree, 3, [0.9, 0.1], false, false);
        for _ in 0..40 {
            visit(&mut tree, &[(root, 1)], other);
        }
        assert_eq!(tree.select(root, 0, 0, &ROOT, &HARD), 0);
        assert_ne!(tree.select(root, 0, 1, &ROOT, &HARD), 0);
    }

    #[test]
    fn the_answer_played_is_the_most_visited_preferring_proven_ones() {
        let mut tree = Tree::default();
        let root = node(&mut tree, 1, 0, [0.5, 0.5], &[0.0, 0.0, 0.0]);
        let good = leaf(&mut tree, 2, [0.9, 0.1], false, false);
        let won = leaf(&mut tree, 3, [1.1, 0.0], true, true);
        for _ in 0..5 {
            visit(&mut tree, &[(root, 0)], good);
        }
        visit(&mut tree, &[(root, 2)], won);
        let allowed = &tree.nodes[root].variants[&0].allowed;
        assert_eq!(extract_best(&tree.nodes[root], allowed, 0), 2);
    }

    #[test]
    fn virtual_loss_lowers_inflight_edges_even_when_q_is_negative() {
        let mut tree = Tree::default();
        let root = node(&mut tree, 1, 0, [-0.25, 1.25], &[0.0, 0.0]);
        let bad = leaf(&mut tree, 2, [-0.30, 1.30], false, false);
        visit(&mut tree, &[(root, 0)], bad);
        visit(&mut tree, &[(root, 1)], bad);
        // Mark edge 0 as in-flight; even though q is negative (-0.30), virtual loss must
        // push another thread onto edge 1 rather than pulling it back onto edge 0.
        tree.nodes[root].inflight += 1;
        tree.nodes[root].edges[0].inflight += 1;
        assert_eq!(tree.select(root, 0, 1, &ROOT, &HARD), 1);

        // Same for an unvisited edge in a losing position (fpu < 0).
        let mut tree = Tree::default();
        let root = node(&mut tree, 1, 0, [-0.25, 1.25], &[0.1, 0.0]);
        tree.nodes[root].inflight += 1;
        tree.nodes[root].edges[0].inflight += 1;
        assert_eq!(tree.select(root, 0, 1, &ROOT, &HARD), 1);
    }

    #[test]
    fn forced_playouts_count_inflight_visits() {
        let mut tree = Tree::default();
        let root = node(&mut tree, 1, 0, [0.5, 0.5], &[1.0, 0.0]);
        let good = leaf(&mut tree, 2, [0.9, 0.1], false, false);
        let bad = leaf(&mut tree, 3, [0.1, 0.9], false, false);
        for _ in 0..30 {
            visit(&mut tree, &[(root, 0)], good);
        }
        visit(&mut tree, &[(root, 1)], bad);
        // With 1 visit, edge 1 is below √(2·p·N) (~4), so forced playouts pick it at root.
        assert_eq!(tree.select(root, 0, 0, &ROOT, &HARD), 1);
        // Once enough threads are already in flight on edge 1 to cover the forced target,
        // another thread should go back to the better edge 0.
        tree.nodes[root].inflight += 4;
        tree.nodes[root].edges[1].inflight += 4;
        assert_eq!(tree.select(root, 0, 0, &ROOT, &HARD), 0);
    }

    #[test]
    fn maps_reconstructed_turn_answer_to_official_multi_group_view() {
        use dominion_agent::{AgentDecision, AgentOption, DecisionGroup};
        let opt = |index, group, action: &str, label: &str, card: Option<&str>| AgentOption {
            index,
            group,
            action: action.into(),
            label: label.into(),
            card: card.map(String::from),
            zone: None,
            cost: None,
            value: None,
            player: None,
        };
        let engine = AgentDecision {
            id: "d1".into(),
            player: Some(0),
            prompt: "Buy".into(),
            kind: "turn".into(),
            purpose: "turn".into(),
            source: None,
            phase: Some("buy".into()),
            ordered: false,
            name_any: false,
            min: Some(1),
            max: Some(1),
            groups: vec![],
            alternatives: vec![],
            options: vec![
                opt(0, 0, "buy", "Buy Silver", Some("Silver")),
                opt(1, 0, "buy", "Buy Copper", Some("Copper")),
                opt(2, 0, "end-phase", "End Buy phase", None),
            ],
        };
        let official = AgentDecision {
            id: "q7".into(),
            player: Some(0),
            prompt: "You may buy cards Answer from one alternative only: (a) options 0-2; (b) options 3-3.".into(),
            kind: "choose".into(),
            purpose: "either".into(),
            source: None,
            phase: Some("buy".into()),
            ordered: false,
            name_any: false,
            min: None,
            max: None,
            groups: vec![
                DecisionGroup {
                    group: 0,
                    kind: "cards".into(),
                    prompt: "Buy".into(),
                    min: 0,
                    max: 1,
                },
                DecisionGroup {
                    group: 1,
                    kind: "choose".into(),
                    prompt: "Force".into(),
                    min: 0,
                    max: 1,
                },
            ],
            alternatives: vec![vec![0], vec![1]],
            options: vec![
                opt(0, 0, "buy", "Buy Copper", Some("Copper")),
                opt(1, 0, "buy", "Buy Silver", Some("Silver")),
                opt(2, 0, "end-phase", "End Buys", None),
                opt(3, 1, "end-phase", "Force end turn", None),
            ],
        };
        assert_eq!(map_answer_to_view(&engine, &official, &[0]), Some(vec![1]));
        assert_eq!(map_answer_to_view(&engine, &official, &[1]), Some(vec![0]));
        assert_eq!(map_answer_to_view(&engine, &official, &[2]), Some(vec![2]));
    }
}
