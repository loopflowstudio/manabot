//! Set membership by card definition key. The authored printing is already
//! on the definition. Other printings are catalog metadata outside the rules
//! definition, so they do not change its digest, tokens or CardDefId.

use std::{
    collections::{BTreeSet, HashMap},
    sync::OnceLock,
};

/// Definition keys with a printing in the given set code.
pub fn cards_printed_in(set: &str) -> Option<&'static BTreeSet<&'static str>> {
    static PRINTINGS: OnceLock<HashMap<&str, BTreeSet<&str>>> = OnceLock::new();
    PRINTINGS
        .get_or_init(|| {
            let mut sets = HashMap::<_, BTreeSet<_>>::new();
            for card in crate::catalog() {
                let (set, _) = card.key.split_once('.').expect("card key has a set code");
                sets.entry(set).or_default().insert(card.key);
            }
            for line in include_str!("reprints.tsv").lines().skip(1) {
                let (key, reprints) = line.split_once('\t').expect("reprint record");
                for set in reprints.split_ascii_whitespace() {
                    sets.entry(set).or_default().insert(key);
                }
            }
            sets
        })
        .get(set)
}
