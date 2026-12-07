//! Set and booster membership by card definition key. Printing metadata
//! lives outside the rules definition and its digest, tokens and CardDefId.

use std::{
    collections::{BTreeSet, HashMap},
    sync::OnceLock,
};

type PrintingIndex = HashMap<&'static str, BTreeSet<&'static str>>;

/// Definition keys with a printing in the given set code.
pub fn cards_printed_in(set: &str) -> Option<&'static BTreeSet<&'static str>> {
    static PRINTINGS: OnceLock<PrintingIndex> = OnceLock::new();
    PRINTINGS
        .get_or_init(|| {
            let mut sets = PrintingIndex::new();
            for card in crate::catalog() {
                let (set, _) = card.key.split_once('.').expect("card key has a set code");
                sets.entry(set).or_default().insert(card.key);
            }
            add_printings(&mut sets, include_str!("reprints.tsv"));
            sets
        })
        .get(set)
}

/// Definition keys in the booster pool for the given set code.
///
/// A set with a collation answers from it (its admitted cards); other sets
/// answer from `boosters.tsv`.
pub fn cards_in_booster(set: &str) -> Option<&'static BTreeSet<&'static str>> {
    static BOOSTERS: OnceLock<PrintingIndex> = OnceLock::new();
    BOOSTERS
        .get_or_init(|| {
            let mut sets = PrintingIndex::new();
            add_printings(&mut sets, include_str!("boosters.tsv"));
            for collation in crate::collations() {
                sets.insert(collation.set, collation.keys().collect());
            }
            sets
        })
        .get(set)
}

fn add_printings(index: &mut PrintingIndex, table: &'static str) {
    for line in table.lines().skip(1) {
        let (key, sets) = line.split_once('\t').expect("printing record");
        for set in sets.split_ascii_whitespace() {
            index.entry(set).or_default().insert(key);
        }
    }
}
