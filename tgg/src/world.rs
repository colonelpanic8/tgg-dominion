//! Worlds a seat can't tell from the saved game: within each of the seat's knowledge
//! groups (cards it can't tell apart) the identities are permuted among those cards,
//! groups of one family pooled, in the game and the knowledge alike, and the game's
//! random generator is reseeded so that draws inside the search are fresh.

use anyhow::{Context, Result, anyhow, bail};
use dominion_agent::{AgentView, Table};
use rand::Rng;
use rand::seq::SliceRandom;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

/// Where the server saves the game: a local state directory or `host:/path` over ssh.
#[derive(Clone, Debug)]
pub enum StateDir {
    Local(PathBuf),
    Remote { host: String, dir: String },
}

impl StateDir {
    pub fn parse(s: &str) -> StateDir {
        match s.split_once(':') {
            Some((host, dir)) if !host.contains('/') && !host.is_empty() => StateDir::Remote {
                host: host.into(),
                dir: dir.into(),
            },
            _ => StateDir::Local(s.into()),
        }
    }

    fn read(&self, game: &str) -> Result<Vec<u8>> {
        match self {
            StateDir::Local(dir) => {
                let path = dir.join(format!("{game}.json"));
                std::fs::read(&path).with_context(|| path.display().to_string())
            }
            StateDir::Remote { host, dir } => {
                let out = Command::new("ssh")
                    .args(["-o", "BatchMode=yes", host, "cat"])
                    .arg(format!("{dir}/{game}.json"))
                    .output()?;
                if !out.status.success() {
                    bail!(
                        "ssh {host}: {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    );
                }
                Ok(out.stdout)
            }
        }
    }

    /// Like [`StateDir::table`], returning `Ok(None)` immediately when this decision or
    /// game cannot be backed by a saved Arena table (e.g. a dominion.games official seat).
    pub fn try_table(&self, game: &str, decision: &str) -> Result<Option<Value>> {
        let Some(seq_str) = decision.strip_prefix('d') else {
            return Ok(None);
        };
        if seq_str.parse::<u64>().is_err() {
            return Ok(None);
        }
        if let StateDir::Local(dir) = self
            && !dir.join(format!("{game}.json")).exists()
        {
            return Ok(None);
        }
        self.table(game, decision).map(Some)
    }

    /// The saved table once it holds decision `d<seq>`, without its recording.
    pub fn table(&self, game: &str, decision: &str) -> Result<Value> {
        let seq: u64 = decision.trim_start_matches('d').parse()?;
        for attempt in 0..20u64 {
            let mut saved: Value = serde_json::from_slice(&self.read(game)?)?;
            let mut table = match saved.get_mut("table") {
                Some(t) => t.take(),
                None => saved,
            };
            if table["seq"].as_u64() == Some(seq) {
                let obj = table
                    .as_object_mut()
                    .ok_or_else(|| anyhow!("the table is no object"))?;
                obj.insert("recorder".into(), Value::Null);
                obj.insert("unwritten".into(), Value::Null);
                let game = obj
                    .get_mut("game")
                    .and_then(Value::as_object_mut)
                    .ok_or_else(|| anyhow!("the table has no game"))?;
                game.insert("journal".into(), Value::Null);
                game.insert("chance".into(), Value::Null);
                return Ok(table);
            }
            std::thread::sleep(Duration::from_millis(100 * (attempt + 1)));
        }
        bail!("the saved game never reached decision {decision}")
    }
}

pub fn sample(table: &Value, seat: usize, rng: &mut impl Rng) -> Result<Table> {
    let mut table = table.clone();
    let groups = table["knowledge"]["minds"][seat]["groups"]
        .as_array()
        .ok_or_else(|| anyhow!("no knowledge for the seat"))?
        .clone();
    let mut pools: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (i, group) in groups.iter().enumerate() {
        let cards: Vec<usize> = group["cards"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(Value::as_u64)
                    .map(|c| c as usize)
                    .collect()
            })
            .unwrap_or_default();
        if cards.len() < 2 && group["family"].is_null() {
            continue;
        }
        let key = match &group["family"] {
            Value::Null => format!("g{i}"),
            f => format!("f{f}"),
        };
        pools.entry(key).or_default().extend(cards);
    }
    let cards = table["game"]["cards"]
        .as_array()
        .ok_or_else(|| anyhow!("no cards"))?
        .clone();
    let mut is = table["knowledge"]["is"]
        .as_array()
        .ok_or_else(|| anyhow!("no identities"))?
        .clone();
    let mut game_cards = cards.clone();
    for ids in pools.values() {
        let mut identities: Vec<Value> = ids.iter().map(|&c| cards[c].clone()).collect();
        identities.shuffle(rng);
        for (&c, identity) in ids.iter().zip(identities) {
            if c < is.len() {
                is[c] = identity.clone();
            }
            game_cards[c] = identity;
        }
    }
    table["game"]["cards"] = Value::Array(game_cards);
    table["knowledge"]["is"] = Value::Array(is);
    let seed: Vec<u8> = (0..32).map(|_| rng.random()).collect();
    table["game"]["rng"] = json!({"seed": seed, "stream": 0, "word_pos": 0});
    Ok(serde_json::from_value(table)?)
}

/// How the search obtains determinized worlds for its simulations.
pub enum WorldSource {
    /// Exact saved Arena table JSON, permuted within the seat's knowledge groups.
    Saved(Value),
    /// Reconstructed directly from a seat's [`AgentView`] (e.g. dominion.games or Arena
    /// without `--state-dir`).
    View(Box<AgentView>),
}

impl WorldSource {
    pub fn sample(&self, seat: usize, rng: &mut impl Rng) -> Result<Table> {
        match self {
            WorldSource::Saved(table) => sample(table, seat, rng),
            WorldSource::View(view) => Table::from_view(view, rng).map_err(|e| anyhow!("{e}")),
        }
    }
}
