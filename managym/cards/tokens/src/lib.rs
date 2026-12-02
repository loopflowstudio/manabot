//! Printed tokens and emblems for the default catalog.

#[path = "../../src/emblems.rs"]
mod emblems;
#[path = "../../src/tokens.rs"]
mod tokens;

pub use emblems::emblem_catalog;
use managym_state::card::TokenDefinition;

pub fn tokens() -> Vec<TokenDefinition> {
    tokens::tokens()
}
