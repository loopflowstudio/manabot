#[path = "../../../src/tla.rs"]
mod tla;

use managym_state::card::CardDefinition;

pub fn cards() -> Vec<CardDefinition> {
    tla::cards()
}
