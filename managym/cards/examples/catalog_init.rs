//! Temporary migration probe: cold initialization of the card catalogs.
//! `none` skips them, so the difference between two runs is their cost.
use std::time::Instant;

fn main() {
    if std::env::args().nth(1).as_deref() == Some("none") {
        return;
    }
    let start = Instant::now();
    let cards = managym_cards::catalog();
    let card_time = start.elapsed();
    let tokens = managym_cards::token_catalog();
    let emblems = managym_cards::emblem_catalog();
    println!(
        "cards {} in {:?}; all {}+{}+{} in {:?}",
        cards.len(),
        card_time,
        cards.len(),
        tokens.len(),
        emblems.len(),
        start.elapsed()
    );
}
