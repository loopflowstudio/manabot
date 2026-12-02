#[path = "../../../src/tdm.rs"]
mod tdm;

use managym_state::card::CardDefinition;

pub fn cards() -> Vec<CardDefinition> {
    tdm::cards()
}
