#[path = "../../../src/tle.rs"]
mod tle;

use managym_state::card::CardDefinition;

pub fn cards() -> Vec<CardDefinition> {
    tle::cards()
}
