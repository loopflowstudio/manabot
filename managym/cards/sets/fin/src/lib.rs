#[path = "../../../src/fin.rs"]
mod fin;

pub use fin::ragnarok;
use managym_state::card::CardDefinition;

pub fn cards() -> Vec<CardDefinition> {
    fin::cards()
}
