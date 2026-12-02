#[path = "../../../src/hob.rs"]
mod hob;

use managym_state::card::CardDefinition;

pub fn cards() -> Vec<CardDefinition> {
    hob::cards()
}
