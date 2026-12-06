//! What the bridge considers at each decision and how TGG's policy scores it.

use crate::encode::{ACTION, Position};
use crate::oracle::{Net, Scorer, Selection};
use crate::tables::Tables;
use anyhow::{Result, anyhow, bail};
use dominion_agent::{AgentOption, AgentView};
use std::collections::{BTreeMap, HashSet};

pub const MAX_OPTIONS: usize = 128;
const PLAY: u32 = 1;
const BUY: u32 = 3;
const GAIN: u32 = 12;
const WAY: u32 = 24;
const PILE: u32 = 51;
const ORDER: u32 = 56;
const MODE: u32 = 48;
const NAME: u32 = 27;
const RULE_BRANCHES: usize = 16;
const RULE_PRIOR_REST: f32 = 0.5;

fn purpose_hints(purpose: &str) -> &'static [u32] {
    match purpose {
        "trash" => &[7, 9],
        "discard" => &[5, 60, 59],
        "gain" => &[12],
        "top-deck" => &[14],
        "play" => &[53, 1],
        "pass" => &[16],
        "set-aside" => &[18, 10, 23, 17],
        "move" => &[11, 10, 14],
        "return" => &[11, 20],
        "exile" => &[7, 20],
        "reveal" => &[23, 10],
        _ => &[],
    }
}

fn default_hint(purpose: &str) -> u32 {
    match purpose {
        "trash" => 7,
        "discard" => 5,
        "gain" => 12,
        "top-deck" => 14,
        "play" => 53,
        "pass" => 16,
        "set-aside" => 18,
        "move" => 11,
        "return" => 20,
        "exile" => 7,
        "reveal" => 23,
        _ => 1,
    }
}

/// What tells two options apart: action, card, zone and label.
type OptionKey = (String, Option<String>, Option<String>, String);

/// How a decision was settled: by the policy over candidates, or by a fixed rule.
pub enum Decided {
    Model {
        indices: Vec<Vec<u32>>,
        keys: Vec<Vec<OptionKey>>,
        scores: Vec<f32>,
        net: Net,
        hint: u32,
        best: usize,
    },
    Rule(Vec<u32>),
}

impl Decided {
    fn answer(&self) -> Vec<u32> {
        match self {
            Decided::Model { indices, best, .. } => indices[*best].clone(),
            Decided::Rule(i) => i.clone(),
        }
    }
}

/// The answers search should consider, each with the policy's score and a key that
/// names it by its options (the same answer in another world has the same key), the
/// network's outputs and the hint when the model was asked.
pub struct Expansion {
    pub candidates: Vec<(Vec<u32>, f32)>,
    pub keys: Vec<String>,
    pub net: Option<Net>,
    pub hint: Option<u32>,
}

pub struct Policy<'t> {
    pub tables: &'t Tables,
    pub stats: BTreeMap<String, u64>,
    pub verbose: bool,
    /// Never choose to buy or gain a Curse (TGG's guard for its easier settings,
    /// `FUN_00456720` with config 0x28; Hard leaves it off).
    pub curse_guard: bool,
}

fn option_key(o: &AgentOption) -> OptionKey {
    (
        o.action.clone(),
        o.card.clone(),
        o.zone.clone(),
        o.label.clone(),
    )
}

fn answer_key(keys: &[OptionKey]) -> String {
    format!("{keys:?}")
}

fn source_hint(tables: &Tables, source: Option<&str>, purpose: &str) -> u32 {
    let known = source
        .and_then(|s| tables.hints.get(s))
        .and_then(|k| k.get("1"))
        .map(|o| o.0.clone())
        .unwrap_or_default();
    let wanted = purpose_hints(purpose);
    let mut sorted = known.clone();
    sorted.sort_by_key(|(_, n)| std::cmp::Reverse(*n));
    for (hint, _) in &sorted {
        if let Ok(h) = hint.parse::<u32>()
            && wanted.contains(&h)
        {
            return h;
        }
    }
    if known.len() == 1
        && wanted.is_empty()
        && let Ok(h) = known[0].0.parse()
    {
        return h;
    }
    default_hint(purpose)
}

fn hand_actions(tables: &Tables, view: &AgentView) -> u32 {
    view.you
        .as_ref()
        .map(|y| {
            y.hand
                .known
                .iter()
                .filter(|(n, _)| tables.cards.get(*n).is_some_and(|c| c.types & ACTION != 0))
                .map(|(_, c)| *c)
                .sum()
        })
        .unwrap_or(0)
}

fn signature(o: &AgentOption) -> (String, String) {
    (
        o.card.clone().unwrap_or_else(|| o.label.clone()),
        o.zone.clone().unwrap_or_default(),
    )
}

/// Distinct selections of `count` options, in itertools order, at most `limit`.
fn unique_selections(
    options: &[&AgentOption],
    count: usize,
    ordered: bool,
    limit: usize,
) -> Vec<Vec<usize>> {
    let sigs: Vec<(String, String)> = options.iter().map(|o| signature(o)).collect();
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut current = Vec::with_capacity(count);
    let mut used = vec![false; options.len()];
    #[allow(clippy::too_many_arguments)]
    fn walk(
        n: usize,
        count: usize,
        ordered: bool,
        limit: usize,
        sigs: &[(String, String)],
        current: &mut Vec<usize>,
        used: &mut [bool],
        seen: &mut HashSet<Vec<(String, String)>>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if out.len() >= limit {
            return;
        }
        if current.len() == count {
            let mut keys: Vec<(String, String)> =
                current.iter().map(|&i| sigs[i].clone()).collect();
            if !ordered {
                keys.sort();
            }
            if seen.insert(keys) {
                out.push(current.clone());
            }
            return;
        }
        let start = if ordered {
            0
        } else {
            current.last().map_or(0, |&l| l + 1)
        };
        for i in start..n {
            if used[i] {
                continue;
            }
            used[i] = true;
            current.push(i);
            walk(n, count, ordered, limit, sigs, current, used, seen, out);
            current.pop();
            used[i] = false;
            if out.len() >= limit {
                return;
            }
        }
    }
    walk(
        options.len(),
        count,
        ordered,
        limit,
        &sigs,
        &mut current,
        &mut used,
        &mut seen,
        &mut out,
    );
    out
}

fn card_selections(options: &[&AgentOption], min: u32, max: u32, ordered: bool) -> Vec<Vec<usize>> {
    let max = (max as usize).min(options.len());
    let min = min as usize;
    if min > max {
        return Vec::new();
    }
    let batches: Vec<Vec<Vec<usize>>> = (min..=max)
        .map(|n| unique_selections(options, n, ordered, MAX_OPTIONS))
        .collect();
    let mut out = Vec::new();
    let longest = batches.iter().map(Vec::len).max().unwrap_or(0);
    for i in 0..longest {
        for batch in &batches {
            if let Some(choice) = batch.get(i) {
                out.push(choice.clone());
                if out.len() == MAX_OPTIONS {
                    return out;
                }
            }
        }
    }
    out
}

fn safe_answer(options: &[&AgentOption], min: u32, max: u32) -> Vec<u32> {
    for action in ["end-phase", "decline", "no"] {
        for o in options {
            if o.action == action && min <= 1 && 1 <= max {
                return vec![o.index];
            }
        }
    }
    if min == 0 {
        return Vec::new();
    }
    options.iter().take(min as usize).map(|o| o.index).collect()
}

fn mode_oks(tables: &Tables, source: Option<&str>, options: &[&AgentOption]) -> Option<Vec<u32>> {
    let oks = tables.oks.get(source?)?;
    if oks.is_empty()
        || !options
            .iter()
            .all(|o| o.action == "mode" && o.value.is_some())
    {
        return None;
    }
    let base = oks[0];
    if oks.iter().enumerate().any(|(i, &v)| v != base + i as u32) {
        return None;
    }
    let values: Vec<i32> = options.iter().map(|o| o.value.unwrap()).collect();
    if values.iter().any(|&v| v < 0 || v as usize >= oks.len()) {
        return None;
    }
    Some(values.iter().map(|&v| base + v as u32).collect())
}

fn argmax(scores: &[f32]) -> usize {
    let mut best = 0;
    for (i, &s) in scores.iter().enumerate() {
        if s > scores[best] {
            best = i;
        }
    }
    best
}

impl<'t> Policy<'t> {
    pub fn new(tables: &'t Tables, verbose: bool) -> Policy<'t> {
        Policy {
            tables,
            stats: BTreeMap::new(),
            verbose,
            curse_guard: true,
        }
    }

    fn count(&mut self, key: impl Into<String>) {
        *self.stats.entry(key.into()).or_insert(0) += 1;
    }

    fn groups(view: &AgentView) -> Vec<(Vec<&AgentOption>, u32, u32, String)> {
        let d = view.decision.as_ref().expect("a decision");
        if d.groups.len() == 1 {
            let g = &d.groups[0];
            return vec![(
                d.options.iter().collect(),
                d.min.unwrap_or(g.min),
                d.max.unwrap_or(g.max),
                d.kind.clone(),
            )];
        }
        d.groups
            .iter()
            .map(|g| {
                (
                    d.options.iter().filter(|o| o.group == g.group).collect(),
                    g.min,
                    g.max,
                    g.kind.clone(),
                )
            })
            .collect()
    }

    /// The bridge's answer without search.
    pub fn answer(&mut self, view: &AgentView, scorer: &mut dyn Scorer) -> Vec<u32> {
        let d = view.decision.as_ref().expect("a decision");
        if let Some(phase) = infer_turn_phase(view) {
            let all: Vec<&AgentOption> = d.options.iter().collect();
            return match self.turn_phase(view, &all, phase, scorer) {
                Ok(decided) => decided.answer(),
                Err(e) => {
                    self.count("fallback answers");
                    if self.verbose {
                        eprintln!("fallback for {}: {e:#}", d.prompt);
                    }
                    safe_answer(&all, 1, 1)
                }
            };
        }
        let groups = Self::groups(view);
        // Official dominion.games Complex(OR) decisions offer mutually exclusive
        // alternatives across groups; answering more than one group is rejected.
        if groups.len() > 1 && d.prompt.contains("Answer from one alternative only:") {
            let (options, min, max, kind) = &groups[0];
            return self.group(view, options, *min, *max, kind, scorer).answer();
        }
        let mut out = Vec::new();
        for (options, min, max, kind) in groups {
            out.extend(self.group(view, &options, min, max, &kind, scorer).answer());
        }
        out
    }

    pub fn expand(&mut self, view: &AgentView, scorer: &mut dyn Scorer) -> Expansion {
        let groups = Self::groups(view);
        let d = view.decision.as_ref().expect("a decision");
        if groups.len() != 1 {
            let mut out = Vec::new();
            for (options, min, max, kind) in groups {
                out.extend(self.group(view, &options, min, max, &kind, scorer).answer());
            }
            let key = Self::key_of(d, &out);
            return Expansion {
                candidates: vec![(out, 0.0)],
                keys: vec![key],
                net: None,
                hint: None,
            };
        }
        let (options, min, max, kind) = &groups[0];
        match self.group(view, options, *min, *max, kind, scorer) {
            Decided::Model {
                indices,
                keys,
                scores,
                net,
                hint,
                ..
            } => {
                let mut seen = HashSet::new();
                let mut candidates = Vec::new();
                let mut names = Vec::new();
                for ((ix, mut key), score) in indices.into_iter().zip(keys).zip(scores) {
                    if !d.ordered {
                        key.sort_by_key(|k| format!("{k:?}"));
                    }
                    let name = answer_key(&key);
                    if seen.insert(key) {
                        candidates.push((ix, score));
                        names.push(name);
                    }
                }
                Expansion {
                    candidates,
                    keys: names,
                    net: Some(net),
                    hint: Some(hint),
                }
            }
            Decided::Rule(indices) => {
                if *min == 1
                    && *max == 1
                    && matches!(kind.as_str(), "choose" | "name" | "number")
                    && (2..=RULE_BRANCHES).contains(&options.len())
                    && indices.len() == 1
                {
                    let rest = (RULE_PRIOR_REST / (options.len() - 1) as f32).ln();
                    let pick = (1.0 - RULE_PRIOR_REST).ln();
                    let candidates = options
                        .iter()
                        .map(|o| {
                            (
                                vec![o.index],
                                if o.index == indices[0] { pick } else { rest },
                            )
                        })
                        .collect();
                    let keys = options
                        .iter()
                        .map(|o| answer_key(&[option_key(o)]))
                        .collect();
                    return Expansion {
                        candidates,
                        keys,
                        net: None,
                        hint: None,
                    };
                }
                let key = Self::key_of(d, &indices);
                Expansion {
                    candidates: vec![(indices, 0.0)],
                    keys: vec![key],
                    net: None,
                    hint: None,
                }
            }
        }
    }

    fn key_of(d: &dominion_agent::AgentDecision, indices: &[u32]) -> String {
        let mut keys: Vec<OptionKey> = indices
            .iter()
            .filter_map(|i| d.options.iter().find(|o| o.index == *i))
            .map(option_key)
            .collect();
        if !d.ordered {
            keys.sort_by_key(|k| format!("{k:?}"));
        }
        answer_key(&keys)
    }

    /// The network's outputs for this view.
    pub fn values(&mut self, view: &AgentView, scorer: &mut dyn Scorer) -> Result<Net> {
        let p = Position::new(self.tables, view)?;
        let (net, _) = scorer.score(
            &p.data,
            view.seat.unwrap_or(0),
            PLAY,
            0,
            &[Selection::default()],
            false,
        )?;
        Ok(net)
    }

    fn group(
        &mut self,
        view: &AgentView,
        options: &[&AgentOption],
        min: u32,
        max: u32,
        kind: &str,
        scorer: &mut dyn Scorer,
    ) -> Decided {
        match self.decide(view, options, min, max, kind, scorer) {
            Ok(d) => d,
            Err(e) => {
                let d = view.decision.as_ref().unwrap();
                self.count("fallback answers");
                self.count(format!(
                    "fallback {} {}",
                    d.purpose,
                    d.source.as_deref().unwrap_or(kind)
                ));
                if self.verbose {
                    eprintln!("fallback for {}: {e:#}", d.prompt);
                }
                Decided::Rule(safe_answer(options, min, max))
            }
        }
    }

    fn decide(
        &mut self,
        view: &AgentView,
        options: &[&AgentOption],
        min: u32,
        max: u32,
        kind: &str,
        scorer: &mut dyn Scorer,
    ) -> Result<Decided> {
        let d = view.decision.as_ref().unwrap();
        let (purpose, source) = (d.purpose.as_str(), d.source.as_deref());
        if options.is_empty() {
            return Ok(Decided::Rule(Vec::new()));
        }
        if min == max && max as usize == options.len() && !d.ordered {
            self.count("forced answers");
            return Ok(Decided::Rule(options.iter().map(|o| o.index).collect()));
        }
        let tables = self.tables;
        match kind {
            "turn" => self.turn(view, options, scorer),
            "cards" => {
                let hint = if d.ordered {
                    ORDER
                } else {
                    source_hint(tables, source, purpose)
                };
                let choices = card_selections(options, min, max, d.ordered);
                self.model(
                    view,
                    options,
                    choices,
                    hint,
                    Some("hand"),
                    d.ordered,
                    None,
                    false,
                    false,
                    scorer,
                )
            }
            "pile" => {
                let hint = if purpose == "gain" {
                    GAIN
                } else if matches!(purpose, "trash" | "exile" | "return") {
                    source_hint(tables, source, purpose)
                } else {
                    PILE
                };
                let choices = card_selections(options, min, max, false);
                self.model(
                    view,
                    options,
                    choices,
                    hint,
                    Some("pile"),
                    false,
                    None,
                    false,
                    false,
                    scorer,
                )
            }
            "choose" => {
                let ways: Vec<&str> = view
                    .landscapes
                    .iter()
                    .filter(|l| l.kind == "way")
                    .map(|l| l.card.as_str())
                    .collect();
                if max == 1
                    && options
                        .iter()
                        .any(|o| o.card.as_deref().is_some_and(|c| ways.contains(&c)))
                {
                    let choices = (0..options.len()).map(|i| vec![i]).collect();
                    return self.model(
                        view,
                        options,
                        choices,
                        WAY,
                        Some("pile"),
                        false,
                        None,
                        false,
                        true,
                        scorer,
                    );
                }
                if let Some(oks) = mode_oks(tables, source, options) {
                    let choices = card_selections(options, min, max, false);
                    return self.model(
                        view,
                        options,
                        choices,
                        MODE,
                        None,
                        false,
                        Some(oks),
                        false,
                        false,
                        scorer,
                    );
                }
                if !matches!(purpose, "trigger" | "reaction")
                    && options
                        .iter()
                        .all(|o| o.card.as_deref().is_some_and(|c| tables.has(c)))
                {
                    let choices = card_selections(options, min, max, false);
                    let hint = source_hint(tables, source, purpose);
                    return self.model(
                        view,
                        options,
                        choices,
                        hint,
                        Some("pile"),
                        false,
                        None,
                        false,
                        false,
                        scorer,
                    );
                }
                self.count("card-effect defaults");
                Ok(Decided::Rule(self.choose_effect(view, options, min, max)))
            }
            "name" => {
                if options
                    .iter()
                    .all(|o| o.card.as_deref().is_some_and(|c| tables.has(c)))
                {
                    let choices = (0..options.len()).map(|i| vec![i]).collect();
                    return self.model(
                        view, options, choices, NAME, None, false, None, true, false, scorer,
                    );
                }
                self.count("card-effect defaults");
                Ok(Decided::Rule(vec![self.name_card(view, options)]))
            }
            "number" => {
                self.count("card-effect defaults");
                let best = options.iter().max_by_key(|o| o.value.unwrap_or(0)).unwrap();
                let first = options.iter().find(|o| o.value == best.value).unwrap();
                Ok(Decided::Rule(vec![first.index]))
            }
            other => bail!("unsupported decision kind {other}"),
        }
    }

    fn choose_effect(
        &self,
        view: &AgentView,
        options: &[&AgentOption],
        min: u32,
        max: u32,
    ) -> Vec<u32> {
        let d = view.decision.as_ref().unwrap();
        let source = d.source.as_deref().unwrap_or("");
        let needs_actions = hand_actions(self.tables, view) > view.turn.actions.unwrap_or(0);
        let priorities: &[&str] = match source {
            "Courtier" if needs_actions => &["+1 Action", "+$3", "Gain a Gold", "+1 Buy"],
            "Courtier" => &["Gain a Gold", "+$3", "+1 Action", "+1 Buy"],
            "Minion" => &["+$2"],
            "Nobles" if needs_actions => &["+2 Actions"],
            "Nobles" => &["+3 Cards"],
            "Pawn" if needs_actions => &["+1 Action", "+1 Card", "+$1"],
            "Pawn" => &["+1 Card", "+$1"],
            _ => &[],
        };
        let declines: &[&str] = if source == "Library" {
            &["yes"]
        } else {
            &["no", "decline"]
        };
        let rank = |o: &AgentOption| match priorities.iter().position(|p| *p == o.label) {
            Some(i) => i,
            None => priorities.len() + declines.contains(&o.action.as_str()) as usize,
        };
        let mut sorted: Vec<&&AgentOption> = options.iter().collect();
        sorted.sort_by_key(|o| rank(o));
        let count = min.max(1).min(max) as usize;
        sorted.iter().take(count).map(|o| o.index).collect()
    }

    fn name_card(&self, view: &AgentView, options: &[&AgentOption]) -> u32 {
        let you = view.you.as_ref();
        let left = |name: &str| -> i64 {
            let Some(y) = you else { return 0 };
            let get = |m: &dominion_agent::CardCount| m.get(name).copied().unwrap_or(0) as i64;
            get(&y.owned.known) - get(&y.hand.known) - get(&y.discard.known) - get(&y.in_play.known)
        };
        let mut best = options[0];
        for o in options {
            if left(o.card.as_deref().unwrap_or("")) > left(best.card.as_deref().unwrap_or("")) {
                best = o;
            }
        }
        best.index
    }

    fn turn(
        &mut self,
        view: &AgentView,
        options: &[&AgentOption],
        scorer: &mut dyn Scorer,
    ) -> Result<Decided> {
        let d = view.decision.as_ref().unwrap();
        let phase = d
            .phase
            .as_deref()
            .or(view.turn.phase.as_deref())
            .unwrap_or("");
        self.turn_phase(view, options, phase, scorer)
    }

    fn turn_phase(
        &mut self,
        view: &AgentView,
        options: &[&AgentOption],
        phase: &str,
        scorer: &mut dyn Scorer,
    ) -> Result<Decided> {
        let turn = &view.turn;
        let of = |a: &str| {
            options
                .iter()
                .copied()
                .filter(|o| o.action == a)
                .collect::<Vec<_>>()
        };
        let coins = turn.coins.unwrap_or(0);
        if let Some(o) = of("pay-debt").first()
            && coins > 0
        {
            self.count("debt payments");
            return Ok(Decided::Rule(vec![o.index]));
        }
        if phase == "buy" {
            if let Some(o) = of("play").first() {
                self.count("treasure plays");
                return Ok(Decided::Rule(vec![o.index]));
            }
            if let Some(o) = of("spend-coffers").first() {
                let coffers = view.you.as_ref().map_or(0, |y| y.tokens.coffers);
                if [5, 6, 8, 11]
                    .iter()
                    .any(|&t| coins < t && t <= coins + coffers)
                    && coins < 11
                {
                    self.count("coffers spent");
                    return Ok(Decided::Rule(vec![o.index]));
                }
            }
        }
        if phase == "action"
            && of("play").is_empty()
            && hand_actions(self.tables, view) > 0
            && let Some(o) = of("spend-villager").first()
        {
            self.count("villagers spent");
            return Ok(Decided::Rule(vec![o.index]));
        }
        let has_normal_end = options
            .iter()
            .any(|o| o.action == "end-phase" && o.label != "Force end turn");
        let moves: Vec<&AgentOption> = options
            .iter()
            .copied()
            .filter(|o| match o.action.as_str() {
                "play" | "buy" | "buy-landscape" => true,
                "end-phase" => !has_normal_end || o.label != "Force end turn",
                _ => false,
            })
            .collect();
        if moves.is_empty() {
            bail!("no move the model scores");
        }
        let supply = phase == "buy";
        let choices = (0..moves.len()).map(|i| vec![i]).collect();
        let (hint, zone) = if supply {
            (BUY, "pile")
        } else {
            (PLAY, "hand")
        };
        self.model(
            view,
            &moves,
            choices,
            hint,
            Some(zone),
            false,
            None,
            false,
            false,
            scorer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn model(
        &mut self,
        view: &AgentView,
        options: &[&AgentOption],
        choices: Vec<Vec<usize>>,
        hint: u32,
        zone: Option<&str>,
        ordered: bool,
        oks: Option<Vec<u32>>,
        named: bool,
        way: bool,
        scorer: &mut dyn Scorer,
    ) -> Result<Decided> {
        let d = view.decision.as_ref().unwrap();
        if choices.len() == 1 {
            self.count("forced answers");
            return Ok(Decided::Rule(
                choices[0].iter().map(|&i| options[i].index).collect(),
            ));
        }
        if choices.is_empty() || choices.len() > MAX_OPTIONS {
            bail!("unsupported candidate count for {}", d.prompt);
        }
        let mut position = Position::new(self.tables, view)?;
        let rows = position.candidates(options, zone)?;
        let mut selections = Vec::with_capacity(choices.len());
        for choice in &choices {
            let s = if named {
                let name = options[choice[0]]
                    .card
                    .as_deref()
                    .ok_or_else(|| anyhow!("no card"))?;
                Selection {
                    name: self.tables.card(name)?.id,
                    ..Default::default()
                }
            } else if let Some(oks) = &oks {
                Selection {
                    oks: choice.iter().map(|&i| oks[i]).collect(),
                    ..Default::default()
                }
            } else {
                Selection {
                    cards: choice
                        .iter()
                        .filter(|&&i| rows[i] != 0 && !(way && options[i].action == "no"))
                        .map(|&i| rows[i] as u32)
                        .collect(),
                    ..Default::default()
                }
            };
            selections.push(s);
        }
        let source = position.source(view);
        let (net, mut scores) = scorer.score(
            &position.data,
            view.seat.unwrap_or(0),
            hint,
            source as u32,
            &selections,
            ordered,
        )?;
        if self.curse_guard && (hint == BUY || hint == GAIN) {
            for (i, choice) in choices.iter().enumerate() {
                if choice
                    .iter()
                    .any(|&j| options[j].card.as_deref() == Some("Curse"))
                {
                    scores[i] -= 999.0;
                }
            }
        }
        let best = argmax(&scores);
        self.count("model decisions");
        self.count(format!("model {} {} h{hint}", d.kind, d.purpose));
        let indices = choices
            .iter()
            .map(|c| c.iter().map(|&i| options[i].index).collect())
            .collect();
        let keys = choices
            .iter()
            .map(|c| c.iter().map(|&i| option_key(options[i])).collect())
            .collect();
        Ok(Decided::Model {
            indices,
            keys,
            scores,
            net,
            hint,
            best,
        })
    }
}

impl Policy<'_> {
    pub fn count_pub(&mut self, key: &str) {
        self.count(key);
    }
}

/// Infers `"action"`, `"buy"`, or `"night"` when `view.decision` is a phase-level turn
/// decision (from either Arena or dominion.games).
pub fn infer_turn_phase(view: &AgentView) -> Option<&'static str> {
    let d = view.decision.as_ref()?;
    if d.kind == "turn" {
        return match d.phase.as_deref().or(view.turn.phase.as_deref()) {
            Some("action") => Some("action"),
            Some("buy") => Some("buy"),
            Some("night") => Some("night"),
            _ => None,
        };
    }
    if d.source.is_some() || d.ordered || d.name_any {
        return None;
    }
    if d.options.iter().any(|o| {
        matches!(
            o.action.as_str(),
            "trigger" | "mode" | "number" | "name" | "yes" | "pile"
        )
    }) {
        return None;
    }
    let has_buy = d.options.iter().any(|o| o.action == "buy");
    let has_autoplay = d.options.iter().any(|o| o.label == "Autoplay Treasures");
    let has_villager = d.options.iter().any(|o| o.action == "spend-villager");
    let end_labels: Vec<&str> = d
        .options
        .iter()
        .filter(|o| o.action == "end-phase")
        .map(|o| o.label.as_str())
        .collect();
    if d.purpose == "turn"
        || has_buy
        || has_autoplay
        || end_labels
            .iter()
            .any(|l| matches!(*l, "End Buys" | "No Treasures"))
    {
        return Some("buy");
    }
    if has_villager || end_labels.contains(&"End Actions") {
        return Some("action");
    }
    if !end_labels.is_empty() {
        let play_cards: Vec<dominion_engine::Card> = d
            .options
            .iter()
            .filter(|o| o.action == "play")
            .filter_map(|o| o.card.as_deref())
            .filter_map(dominion_engine::Card::from_name)
            .collect();
        if play_cards
            .iter()
            .any(|c| c.is(dominion_engine::Types::NIGHT))
        {
            return Some("night");
        }
        if play_cards.iter().any(|c| {
            c.is(dominion_engine::Types::ACTION) && !c.is(dominion_engine::Types::TREASURE)
        }) {
            return Some("action");
        }
        if play_cards
            .iter()
            .any(|c| c.is(dominion_engine::Types::TREASURE))
        {
            return Some("buy");
        }
        if play_cards
            .iter()
            .any(|c| c.is(dominion_engine::Types::ACTION))
        {
            return Some("action");
        }
    }
    None
}
