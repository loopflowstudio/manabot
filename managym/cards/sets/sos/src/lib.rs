#[path = "../../../src/sos.rs"]
mod sos;

use managym_cards_shared::enters_prepared;
use managym_state::card::CardDefinition;

pub fn cards() -> Vec<CardDefinition> {
    sos::cards()
}
