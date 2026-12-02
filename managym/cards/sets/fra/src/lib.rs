#[path = "../../../src/fra.rs"]
mod fra;

use managym_cards_shared::enters_prepared;
use managym_state::card::CardDefinition;

pub fn cards() -> Vec<CardDefinition> {
    fra::cards()
}
