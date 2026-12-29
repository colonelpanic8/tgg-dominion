//! The StateInput TGG's native encoder (`FUN_0044ae80`) would build for a seat's view.

use crate::oracle::STATE_BYTES;
use crate::tables::Tables;
use anyhow::{Result, bail};
use dominion_agent::{AgentOption, AgentView, PileView, PlayerView};
use std::collections::{BTreeMap, HashMap};

pub const CARD_BYTES: usize = 104;
pub const PLAYER_OFFSET: usize = 0x14518;
pub const PLAYER_BYTES: usize = 68;
pub const ROWS_OFFSET: usize = 0x18;
pub const ACTION: u32 = 4;
pub const TREASURE: u32 = 2;

pub const TRASH: u32 = 1;
pub const SUPPLY: u32 = 2;
pub const NON_SUPPLY: u32 = 3;
pub const LANDSCAPE: u32 = 4;
pub const IN_PLAY: u32 = 6;
pub const HAND: u32 = 7;
pub const DECK: u32 = 8;
pub const DISCARD: u32 = 9;
pub const LOOKING: u32 = 10;
pub const SET_ASIDE: u32 = 11;
pub const DURATION: u32 = 12;
pub const TAVERN: u32 = 15;
pub const EXILE: u32 = 16;
pub const UNKNOWN: u32 = 28;

fn other_zone(key: &str) -> Option<u32> {
    Some(match key {
        "looking" => LOOKING,
        "setAside" | "island" | "nativeVillage" => SET_ASIDE,
        "tavern" => TAVERN,
        "exile" => EXILE,
        _ => return None,
    })
}

/// Cards a lasting effect sets aside with, where the native engine gives them a mat zone.
fn holder_zone(card: &str) -> Option<u32> {
    Some(match card {
        "Haven" | "Gear" | "Cargo Ship" | "Research" | "Puzzle Box" | "Church" => 21,
        "Blockade" => 24,
        "Archive" | "Crypt" => 25,
        "Ghost" => 22,
        "Quartermaster" => 23,
        "Prince" => 19,
        "Cage" => 27,
        "Grotto" => 26,
        "Royal Galley" | "Contract" => 5,
        _ => return None,
    })
}

type RowKey = (Option<u8>, Option<String>, String);

pub struct Position<'t> {
    tables: &'t Tables,
    pub data: Vec<u8>,
    count: usize,
    viewer: u8,
    board: HashMap<String, usize>,
    landscapes: HashMap<String, usize>,
    rows: HashMap<RowKey, Vec<usize>>,
    ranks: HashMap<(Option<u8>, u32, String), i32>,
    player_rows: HashMap<u8, Vec<(usize, String, u32)>>,
    used: HashMap<RowKey, usize>,
}

pub fn players(view: &AgentView) -> Vec<&PlayerView> {
    let mut players: Vec<&PlayerView> = view.you.iter().chain(&view.opponents).collect();
    players.sort_by_key(|p| p.index);
    players
}

impl<'t> Position<'t> {
    pub fn new(tables: &'t Tables, view: &AgentView) -> Result<Position<'t>> {
        let mut p = Position {
            tables,
            data: vec![0; STATE_BYTES],
            count: 1,
            viewer: view.seat.unwrap_or(0),
            board: HashMap::new(),
            landscapes: HashMap::new(),
            rows: HashMap::new(),
            ranks: HashMap::new(),
            player_rows: HashMap::new(),
            used: HashMap::new(),
        };
        let turn = &view.turn;
        let players = players(view);
        let active = turn.player;

        let mut supply_ranks = Vec::new();
        for pile in &view.supply {
            supply_ranks.push(pile.count.min(12) as i32);
            if pile.count > 0 && !pile.hidden {
                let name = pile.top.clone().unwrap_or_else(|| pile.card.clone());
                let row = p.add(
                    &name,
                    SUPPLY,
                    Some(pile.count.min(12) as i32),
                    None,
                    Some(&pile.card),
                )?;
                p.board.insert(pile.card.clone(), row);
                p.board.insert(name, row);
                p.pile_tokens(pile);
            }
        }
        for pile in &view.non_supply {
            if pile.count > 0 && !pile.hidden {
                let name = pile.top.clone().unwrap_or_else(|| pile.card.clone());
                let row = p.add(
                    &name,
                    NON_SUPPLY,
                    Some(pile.count.min(12) as i32),
                    None,
                    Some(&pile.card),
                )?;
                p.board.insert(pile.card.clone(), row);
                p.board.insert(name, row);
            }
        }
        for landscape in &view.landscapes {
            let row = p.add(&landscape.card, LANDSCAPE, Some(1), None, None)?;
            p.landscapes.insert(landscape.card.clone(), row);
            for &owner in &landscape.owners {
                p.set_owner(row, owner);
            }
            if let Some(vp) = landscape.vp.filter(|&v| v != 0) {
                p.short(row, 0x48, vp);
            }
            if let Some(suns) = landscape.suns.filter(|&s| s != 0) {
                p.short(row, 0x4E, suns as i32);
            }
        }

        let mut held: Vec<String> = players
            .iter()
            .flat_map(|p| p.artifacts.iter().cloned())
            .collect();
        for name in &view.game.kingdom {
            if let Some(info) = tables.cards.get(name) {
                for artifact in &info.artifacts {
                    if !held.contains(artifact) && tables.has(artifact) {
                        held.push(artifact.clone());
                        p.add(artifact, NON_SUPPLY, Some(1), None, None)?;
                    }
                }
            }
        }

        let mut ranks = supply_ranks.clone();
        ranks.sort();
        let count_of = |name: &str| {
            view.supply
                .iter()
                .find(|p| p.card == name)
                .map(|p| p.count.min(12) as i32)
        };
        let mut ending = count_of("Province").unwrap_or(0);
        if let Some(colony) = count_of("Colony")
            && colony < ending
        {
            ending = colony;
        }
        let trade_route = view.supply.iter().filter(|p| p.tokens.trade_route).count() as i32;
        let header = [
            p.count as i32,
            ranks.iter().filter(|&&r| r == 0).count() as i32,
            ending,
            ranks.iter().take(3).sum(),
            players.len() as i32,
            turn.number.unwrap_or(0) as i32,
            trade_route,
            0,
        ];
        for (i, v) in header.iter().enumerate() {
            p.put_short(i * 2, *v);
        }

        let max_vp = players.iter().map(|p| p.vp.unwrap_or(0)).max().unwrap_or(0);
        let mut holders = holders(view);
        for player in &players {
            let mut mine = holders.remove(&player.index).unwrap_or_default();
            p.cards(player, active, &mut mine)?;
        }
        for player in &players {
            p.player(player, view, active, max_vp);
        }
        for (name, &count) in &view.trash.known {
            for _ in 0..count {
                let row = p.add(name, TRASH, None, None, None)?;
                p.rows
                    .entry((None, Some("trash".into()), name.clone()))
                    .or_default()
                    .push(row);
            }
        }
        p.put_short(0, p.count as i32);
        Ok(p)
    }

    fn put_short(&mut self, at: usize, v: i32) {
        let v = v.clamp(-32768, 32767) as i16;
        self.data[at..at + 2].copy_from_slice(&v.to_le_bytes());
    }

    fn short(&mut self, row: usize, offset: usize, value: i32) {
        self.put_short(ROWS_OFFSET + row * CARD_BYTES + offset, value);
    }

    fn byte(&mut self, row: usize, offset: usize, value: u8) {
        self.data[ROWS_OFFSET + row * CARD_BYTES + offset] = value;
    }

    fn set_owner(&mut self, row: usize, owner: u8) {
        if owner < 6 {
            self.byte(row, 0x14 + owner as usize, 1);
        }
    }

    fn add(
        &mut self,
        name: &str,
        zone: u32,
        rank: Option<i32>,
        owner: Option<u8>,
        ident: Option<&str>,
    ) -> Result<usize> {
        if self.count >= 800 {
            bail!("state exceeds the model's 799 usable card rows");
        }
        let info = self.tables.card(name)?.clone();
        let row = self.count;
        self.count += 1;
        let rank = match rank {
            Some(r) => r,
            None => {
                let r = self
                    .ranks
                    .entry((owner, zone, name.to_string()))
                    .or_insert(0);
                *r += 1;
                *r
            }
        };
        let ident = match ident.and_then(|i| self.tables.cards.get(i)) {
            Some(i) => i.ident,
            None => info.ident,
        };
        let offset = ROWS_OFFSET + row * CARD_BYTES;
        for (i, v) in [info.id, ident, info.types, info.props, zone]
            .iter()
            .enumerate()
        {
            self.data[offset + i * 4..offset + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        if let Some(owner) = owner {
            self.set_owner(row, owner);
            self.player_rows
                .entry(owner)
                .or_default()
                .push((row, name.to_string(), zone));
        }
        if zone == UNKNOWN {
            self.byte(row, 0x1D, 1);
            self.byte(row, 0x1E, 1);
        }
        self.put_short(offset + 0x1A, rank.min(12));
        Ok(row)
    }

    fn pile_tokens(&mut self, pile: &PileView) {
        let t = &pile.tokens;
        let row = self.board[&pile.card];
        if t.embargo != 0 {
            self.short(row, 0x44, t.embargo as i32);
        }
        if t.trade_route {
            self.short(row, 0x46, 1);
        }
        if t.vp != 0 {
            self.short(row, 0x48, t.vp);
        }
        if t.debt != 0 {
            self.short(row, 0x4A, t.debt);
        }
    }

    fn cards(
        &mut self,
        player: &PlayerView,
        active: Option<u8>,
        held: &mut BTreeMap<String, Vec<(u32, i32)>>,
    ) -> Result<()> {
        let index = player.index;
        let mine = index == self.viewer;
        let mut unlocated: Vec<(String, i64)> = player
            .owned
            .known
            .iter()
            .map(|(k, &v)| (k.clone(), v as i64))
            .collect();
        let their_turn = active == Some(index);
        let fixed: [(&str, &dominion_agent::CardCount, u32); 4] = [
            (
                "inPlay",
                &player.in_play.known,
                if their_turn { IN_PLAY } else { DURATION },
            ),
            ("hand", &player.hand.known, HAND),
            ("deck", &player.deck.known, DECK),
            ("discard", &player.discard.known, DISCARD),
        ];
        for (key, known, zone) in fixed {
            self.place(index, mine, key, known, &mut unlocated, |_| zone)?;
        }
        for (key, zone) in &player.other_zones {
            let default = other_zone(key).unwrap_or(SET_ASIDE);
            let set_aside = key == "setAside";
            self.place(index, mine, key, &zone.known, &mut unlocated, |name| {
                if set_aside && let Some(zones) = held.get_mut(name) {
                    for (z, n) in zones.iter_mut() {
                        if *n != 0 {
                            *n -= 1;
                            return *z;
                        }
                    }
                }
                default
            })?;
        }
        for name in player.artifacts.iter().chain(&player.states) {
            if self.tables.has(name) {
                self.add(name, IN_PLAY, None, Some(index), None)?;
            }
        }
        for (name, count) in unlocated {
            for _ in 0..count.max(0) {
                self.add(&name, UNKNOWN, None, Some(index), None)?;
            }
        }
        Ok(())
    }

    fn place(
        &mut self,
        index: u8,
        mine: bool,
        key: &str,
        known: &dominion_agent::CardCount,
        unlocated: &mut Vec<(String, i64)>,
        mut zone_of: impl FnMut(&str) -> u32,
    ) -> Result<()> {
        for (name, &count) in known {
            match unlocated.iter_mut().find(|(n, _)| n == name) {
                Some(entry) => entry.1 -= count as i64,
                None => unlocated.push((name.clone(), -(count as i64))),
            }
            for _ in 0..count {
                let zone = zone_of(name);
                let row = self.add(name, zone, None, Some(index), None)?;
                self.rows
                    .entry((Some(index), Some(key.to_string()), name.clone()))
                    .or_default()
                    .push(row);
                if key == "deck" && mine {
                    self.byte(row, 0x1E, 1);
                }
            }
        }
        Ok(())
    }

    fn player(&mut self, player: &PlayerView, view: &AgentView, active: Option<u8>, max_vp: i32) {
        let index = player.index;
        if index >= 6 {
            return;
        }
        let turn = &view.turn;
        let offset = PLAYER_OFFSET + index as usize * PLAYER_BYTES;
        let (mut actions, mut buys, mut coins, mut potions) = (0, 0, 0, 0);
        if active == Some(index) {
            actions = turn.actions.unwrap_or(0) as i32;
            buys = turn.buys.unwrap_or(0) as i32;
            coins = turn.coins.unwrap_or(0) as i32;
            potions = turn.potions.unwrap_or(0) as i32;
        }
        for (i, v) in [actions, buys, coins, potions].iter().enumerate() {
            self.put_short(offset + i * 2, *v);
        }
        let t = &player.tokens;
        let counter = |key: &str| player.counters.get(key).copied().unwrap_or(0) as i32;
        let amount = |v: i32, key: &str| if v != 0 { v } else { counter(key) };
        for (field, v) in [
            (0x08, amount(t.pirate_ship as i32, "pirateShip")),
            (0x0C, amount(t.coffers as i32, "coffers")),
            (0x0E, amount(t.debt as i32, "debt")),
            (0x10, amount(t.villagers as i32, "villagers")),
            (0x12, amount(t.favors as i32, "favors")),
            (0x18, amount(t.vp_tokens, "vpTokens")),
        ] {
            self.put_short(offset + field, v);
        }
        if t.journey_face_up == Some(true) {
            self.data[offset + 0x14] = 1;
        }
        if t.minus_coin {
            self.data[offset + 0x15] = 1;
        }
        if t.minus_card {
            self.data[offset + 0x16] = 1;
        }
        let rows = self.player_rows.get(&index).cloned().unwrap_or_default();
        let types = |name: &str| self.tables.cards.get(name).map(|c| c.types).unwrap_or(0);
        let hand_actions = rows
            .iter()
            .filter(|(_, n, z)| *z == HAND && types(n) & ACTION != 0)
            .count() as i32;
        let mut distinct: Vec<&String> = rows.iter().map(|(_, n, _)| n).collect();
        distinct.sort();
        distinct.dedup();
        let mut in_play: Vec<&String> = rows
            .iter()
            .filter(|(_, _, z)| *z == IN_PLAY || *z == DURATION)
            .map(|(_, n, _)| n)
            .collect();
        in_play.sort();
        in_play.dedup();
        let vals = [
            player.hand.count as i32,
            actions.min(hand_actions),
            distinct.len() as i32,
            in_play.len() as i32,
        ];
        for (i, v) in vals.iter().enumerate() {
            self.put_short(offset + 0x1A + i * 2, *v);
        }
        if !rows.is_empty() {
            for (field, mask) in [(0x24, ACTION), (0x28, TREASURE)] {
                let share = rows.iter().filter(|(_, n, _)| types(n) & mask != 0).count();
                let f = share as f32 / rows.len() as f32;
                self.data[offset + field..offset + field + 4].copy_from_slice(&f.to_le_bytes());
            }
        }
        if active == Some(index) {
            self.data[offset + 0x3E] = 1;
        }
        self.put_short(offset + 0x42, max_vp - player.vp.unwrap_or(0));
    }

    fn row_for(&mut self, option: &AgentOption, default_zone: Option<&str>) -> Result<usize> {
        let Some(name) = option.card.as_deref().filter(|n| self.tables.has(n)) else {
            return Ok(0);
        };
        let zone = option.zone.as_deref().or(default_zone);
        if let Some(&row) = self.landscapes.get(name) {
            return Ok(row);
        }
        if zone == Some("pile") || (zone.is_none() && self.board.contains_key(name)) {
            return Ok(self.board.get(name).copied().unwrap_or(0));
        }
        let owner = if zone == Some("trash") {
            None
        } else {
            Some(self.viewer)
        };
        let key: RowKey = (owner, zone.map(str::to_string), name.to_string());
        let ordinal = {
            let u = self.used.entry(key.clone()).or_insert(0);
            *u += 1;
            *u - 1
        };
        if let Some(&row) = self.rows.get(&key).and_then(|r| r.get(ordinal)) {
            return Ok(row);
        }
        let zone_id = match zone {
            Some("hand") => HAND,
            Some("deck") => DECK,
            Some("discard") => DISCARD,
            Some("inPlay") => IN_PLAY,
            Some("trash") => TRASH,
            Some(z) => other_zone(z).unwrap_or(LOOKING),
            None => LOOKING,
        };
        let row = self.add(name, zone_id, None, owner, None)?;
        self.put_short(0, self.count as i32);
        Ok(row)
    }

    pub fn candidates(
        &mut self,
        options: &[&AgentOption],
        default_zone: Option<&str>,
    ) -> Result<Vec<usize>> {
        self.used.clear();
        options
            .iter()
            .map(|o| self.row_for(o, default_zone))
            .collect()
    }

    pub fn source(&mut self, view: &AgentView) -> usize {
        let Some(source) = view.decision.as_ref().and_then(|d| d.source.as_deref()) else {
            return 0;
        };
        if !self.tables.has(source) {
            return 0;
        }
        let viewer = self.viewer;
        let mut keys: Vec<RowKey> = vec![
            (Some(viewer), Some("inPlay".into()), source.to_string()),
            (Some(viewer), Some("hand".into()), source.to_string()),
        ];
        keys.extend((0..6).map(|o| (Some(o), Some("inPlay".into()), source.to_string())));
        for key in keys {
            if let Some(&row) = self.rows.get(&key).and_then(|r| r.last()) {
                self.byte(row, 0x1F, 1);
                return row;
            }
        }
        0
    }
}

fn holders(view: &AgentView) -> HashMap<u8, BTreeMap<String, Vec<(u32, i32)>>> {
    let mut out: HashMap<u8, BTreeMap<String, Vec<(u32, i32)>>> = HashMap::new();
    for lasting in &view.lasting {
        if let Some(zone) = holder_zone(&lasting.card) {
            for name in &lasting.cards {
                let zones = out
                    .entry(lasting.owner)
                    .or_default()
                    .entry(name.clone())
                    .or_default();
                match zones.iter_mut().find(|(z, _)| *z == zone) {
                    Some(e) => e.1 += 1,
                    None => zones.push((zone, 1)),
                }
            }
        }
    }
    out
}
