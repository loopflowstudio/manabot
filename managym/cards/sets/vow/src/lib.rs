#[path = "../../../src/vow.rs"]
mod vow;

use managym_state::card::CardDefinition;

pub fn cards() -> Vec<CardDefinition> {
    vow::cards()
}
