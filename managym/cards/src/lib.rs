//! The link-time catalog of cards, tokens and emblems for the rules engine.
//!
//! Each card is defined in the sibling set file of its first printing as a
//! [`CardDefinition`], and listed in that file's `cards()`. To add a set,
//! mount its file in the matching `sets/<name>/src/lib.rs` and add its
//! `cards()` to that crate's collection. Register new set crates in `SETS`.
//! Set files stay at the same paths as build partitioning changes. Tokens
//! and emblems are compiled by their own crate.
//!
//! Card behavior tests live in `tests/cards/<set>.rs`.

mod collation;
mod printings;

use std::sync::OnceLock;

pub use collation::collations;
pub use managym_cards_tokens::emblem_catalog;
use managym_state::card::{CardDefinition, CardSets, TokenDefinition};
pub use printings::{cards_in_booster, cards_printed_in};

#[no_mangle]
pub fn managym_card_sets() -> CardSets {
    CardSets {
        cards: catalog,
        tokens: token_catalog,
        emblems: emblem_catalog,
        meld_results: || {
            vec![
                managym_cards_d_g::chittering_host(),
                managym_cards_fin::ragnarok(),
            ]
        },
        cards_printed_in,
        cards_in_booster,
        collations,
    }
}

/// Every card definition from every set, sorted by key. Tokens are in
/// [`token_catalog`].
pub fn catalog() -> &'static [CardDefinition] {
    static CATALOG: OnceLock<Vec<CardDefinition>> = OnceLock::new();
    CATALOG.get_or_init(|| {
        let mut definitions = Vec::new();
        for cards in SETS {
            definitions.extend(cards());
        }
        definitions.sort_by_key(|definition| definition.key);
        definitions
    })
}

/// Every token definition, sorted by key.
pub fn token_catalog() -> &'static [TokenDefinition] {
    static TOKENS: OnceLock<Vec<TokenDefinition>> = OnceLock::new();
    TOKENS.get_or_init(|| {
        let mut definitions = managym_cards_tokens::tokens();
        definitions.sort_by_key(|definition| definition.key);
        definitions
    })
}

const SETS: &[fn() -> Vec<CardDefinition>] = &[
    managym_cards_a_c::cards,
    managym_cards_d_g::cards,
    managym_cards_fdn::cards,
    managym_cards_fin::cards,
    managym_cards_fra::cards,
    managym_cards_h_l::cards,
    managym_cards_hob::cards,
    managym_cards_m::cards,
    managym_cards_n_r::cards,
    managym_cards_s_z::cards,
    managym_cards_sos::cards,
    managym_cards_tdm::cards,
    managym_cards_tla::cards,
    managym_cards_tle::cards,
    managym_cards_vow::cards,
];
