//! Arena's HTTP API, as a token seat uses it.

use anyhow::{Result, anyhow, bail};
use dominion_agent::AgentView;
use serde::Deserialize;
use serde_json::{Value, json};
use std::time::Duration;

#[derive(Deserialize)]
pub struct SeatState {
    pub view: AgentView,
    pub deciding: Option<u8>,
}

#[derive(Deserialize)]
struct Created {
    game_id: String,
    seats: Vec<CreatedSeat>,
}

#[derive(Deserialize)]
struct CreatedSeat {
    token: Option<String>,
}

#[derive(Deserialize)]
pub struct Seat {
    #[serde(rename = "gameId")]
    pub game_id: String,
    pub seat: u8,
}

pub enum Refused {
    Conflict(String),
    Other(String),
}

pub struct Arena {
    pub url: String,
    agent: ureq::Agent,
}

impl Arena {
    pub fn new(url: &str) -> Result<Arena> {
        if !(url.starts_with("http://") || url.starts_with("https://")) {
            bail!("provide the Arena server's http(s) URL");
        }
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(60)))
            .http_status_as_error(false)
            .build()
            .into();
        Ok(Arena {
            url: url.trim_end_matches('/').to_string(),
            agent,
        })
    }

    fn get<T: for<'de> Deserialize<'de>>(&self, path: &str, token: &str) -> Result<T> {
        let mut r = self
            .agent
            .get(format!("{}/api{path}", self.url))
            .header("Authorization", format!("Bearer {token}"))
            .call()?;
        if !r.status().is_success() {
            bail!(
                "GET {path}: HTTP {}: {}",
                r.status(),
                r.body_mut().read_to_string().unwrap_or_default()
            );
        }
        Ok(r.body_mut().read_json()?)
    }

    pub fn seat(&self, token: &str) -> Result<Seat> {
        self.get("/seat", token)
    }

    pub fn view(&self, game: &str, token: &str) -> Result<SeatState> {
        self.get(&format!("/games/{game}/view"), token)
    }

    pub fn answer(
        &self,
        game: &str,
        token: &str,
        decision: &str,
        indices: &[u32],
    ) -> Result<Result<SeatState, Refused>> {
        let mut r = self
            .agent
            .post(format!("{}/api/games/{game}/answer", self.url))
            .header("Authorization", format!("Bearer {token}"))
            .send_json(json!({"decision": decision, "indices": indices}))?;
        let status = r.status();
        if status.is_success() {
            return Ok(Ok(r.body_mut().read_json()?));
        }
        let detail = r.body_mut().read_to_string().unwrap_or_default();
        Ok(Err(if status.as_u16() == 409 {
            Refused::Conflict(detail)
        } else {
            Refused::Other(detail)
        }))
    }

    pub fn create(&self, setup: Value) -> Result<(String, Vec<String>)> {
        let mut r = self
            .agent
            .post(format!("{}/api/games", self.url))
            .send_json(setup)?;
        if !r.status().is_success() {
            bail!(
                "creating the game: HTTP {}: {}",
                r.status(),
                r.body_mut().read_to_string().unwrap_or_default()
            );
        }
        let c: Created = r.body_mut().read_json()?;
        let tokens = c
            .seats
            .into_iter()
            .map(|s| s.token.ok_or_else(|| anyhow!("a seat without a token")))
            .collect::<Result<_>>()?;
        Ok((c.game_id, tokens))
    }
}
