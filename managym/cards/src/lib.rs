//! The link-time catalog of cards, tokens and emblems for the rules engine.
//!
//! Definitions are authored as JSON under `data/`: one `<set>.json` per set of
//! first printing, plus `tokens.json`, `emblems.json` and `meld_results.json`.
//! Each row is the engine's own definition type. `build.rs` reads, validates
//! and compiles them into binary blobs that this crate embeds and decodes on
//! first use.
//!
//! Card behavior tests live in `tests/cards/<set>.rs`.

/// A definition blob written by `build.rs`.
macro_rules! blob {
    ($name:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".bin"))
    };
}

mod collation;
mod printings;

use std::sync::OnceLock;

pub use collation::collations;
use managym_state::{
    card::{CardDefinition, CardSets, EmblemDefinition, TokenDefinition},
    catalog_bin::Reader,
};
pub use printings::{cards_in_booster, cards_printed_in};

#[no_mangle]
pub fn managym_card_sets() -> CardSets {
    CardSets {
        cards: catalog,
        tokens: token_catalog,
        emblems: emblem_catalog,
        meld_results: || Reader::new(blob!("meld_results")).rows(),
        cards_printed_in,
        cards_in_booster,
        collations,
    }
}

/// Every card definition from every set, sorted by key. Tokens are in
/// [`token_catalog`].
pub fn catalog() -> &'static [CardDefinition] {
    static CATALOG: OnceLock<Vec<CardDefinition>> = OnceLock::new();
    CATALOG.get_or_init(|| Reader::new(blob!("cards")).rows())
}

/// Every token definition, sorted by key.
pub fn token_catalog() -> &'static [TokenDefinition] {
    static TOKENS: OnceLock<Vec<TokenDefinition>> = OnceLock::new();
    TOKENS.get_or_init(|| Reader::new(blob!("tokens")).rows())
}

/// Every emblem definition, in file order.
pub fn emblem_catalog() -> &'static [EmblemDefinition] {
    static EMBLEMS: OnceLock<Vec<EmblemDefinition>> = OnceLock::new();
    EMBLEMS.get_or_init(|| Reader::new(blob!("emblems")).rows())
}
