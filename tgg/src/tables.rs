//! The tables the native dumps produced: TGG card ids, each card's choice hints and modes.

use anyhow::{Result, anyhow};
use serde::de::{Deserialize, Deserializer, MapAccess, Visitor};
use std::collections::HashMap;
use std::fmt;
use std::marker::PhantomData;

#[derive(Clone, Debug, serde::Deserialize)]
pub struct CardInfo {
    pub id: u32,
    pub ident: u32,
    pub types: u32,
    pub props: u32,
    pub tgg: String,
    #[serde(default)]
    pub artifacts: Vec<String>,
}

/// A JSON object read in its written order.
#[derive(Clone, Debug, Default)]
pub struct Ordered<V>(pub Vec<(String, V)>);

impl<'de, V: Deserialize<'de>> Deserialize<'de> for Ordered<V> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V2<V>(PhantomData<V>);
        impl<'de, V: Deserialize<'de>> Visitor<'de> for V2<V> {
            type Value = Ordered<V>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("an object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::new();
                while let Some((k, v)) = map.next_entry()? {
                    out.push((k, v));
                }
                Ok(Ordered(out))
            }
        }
        d.deserialize_map(V2(PhantomData))
    }
}

pub struct Tables {
    pub cards: HashMap<String, CardInfo>,
    /// Source card -> choice kind -> hint -> times seen, in the dumps' order.
    pub hints: HashMap<String, HashMap<String, Ordered<u32>>>,
    pub oks: HashMap<String, Vec<u32>>,
}

impl Tables {
    pub fn load() -> Result<Tables> {
        Ok(Tables {
            cards: serde_json::from_str(include_str!("../../tables/cards.json"))?,
            hints: serde_json::from_str(include_str!("../../tables/hints.json"))?,
            oks: serde_json::from_str(include_str!("../../tables/oks.json"))?,
        })
    }

    pub fn card(&self, name: &str) -> Result<&CardInfo> {
        self.cards
            .get(name)
            .ok_or_else(|| anyhow!("no TGG card for {name}"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.cards.contains_key(name)
    }
}
