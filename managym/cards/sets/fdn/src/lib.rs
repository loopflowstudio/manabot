#[path = "../../../src/fdn.rs"]
mod fdn;

use managym_state::card::CardDefinition;

pub fn cards() -> Vec<CardDefinition> {
    fdn::cards()
}
