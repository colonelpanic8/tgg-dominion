//! Worlds a seat can't tell from the live game: either a saved Arena [`Table`] permuted
//! within the seat's knowledge pools via [`Table::determinize`], or a reusable
//! [`Determinizer`] constructed once from a seat's [`AgentView`].

use anyhow::{Context, Result, anyhow, bail};
use dominion_agent::{Determinizer, Table};
use dominion_engine::PlayerId;
use rand::Rng;
use serde_json::Value;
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
    pub fn try_table(&self, game: &str, decision: &str) -> Result<Option<Table>> {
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

    /// The saved [`Table`] once it holds decision `d<seq>`, without its recording.
    pub fn table(&self, game: &str, decision: &str) -> Result<Table> {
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
                return Ok(serde_json::from_value(table)?);
            }
            std::thread::sleep(Duration::from_millis(100 * (attempt + 1)));
        }
        bail!("the saved game never reached decision {decision}")
    }
}

/// How the search obtains determinized worlds for its simulations.
pub enum WorldSource {
    /// Exact saved Arena table, permuted within the seat's knowledge pools.
    Saved(Box<Table>),
    /// Reusable determinizer prepared once from a seat's [`dominion_agent::AgentView`].
    View(Box<Determinizer>),
}

impl WorldSource {
    pub fn sample(&self, seat: usize, rng: &mut impl Rng) -> Result<Table> {
        match self {
            WorldSource::Saved(table) => Ok(table.determinize(PlayerId(seat as u8), rng)),
            WorldSource::View(det) => det.sample(rng).map_err(|e| anyhow!("{e}")),
        }
    }
}
