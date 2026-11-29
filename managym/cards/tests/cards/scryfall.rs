//! Every card names the Scryfall printing of the set file it lives in, and
//! every token its first token printing unless it was never printed.
//! `check_scryfall.py` beside these tests confirms names and sets online; this
//! offline checks validate ids, definition keys and the reprint table.

use std::collections::BTreeSet;

use managym_cards::{catalog, token_catalog};

fn well_formed(id: &str) -> bool {
    let groups = id.split('-').collect::<Vec<_>>();
    groups.iter().map(|group| group.len()).eq([8, 4, 4, 4, 12])
        && groups.iter().all(|group| {
            group
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        })
}

/// Every printed id, cards' then tokens', with the key that carries it.
fn printed_ids() -> impl Iterator<Item = (&'static str, &'static str)> {
    catalog()
        .iter()
        .map(|object| (object.key, object.scryfall_id))
        .chain(
            token_catalog()
                .iter()
                .filter_map(|token| Some((token.key, token.scryfall_id?))),
        )
}

#[test]
fn every_printed_definition_has_a_well_formed_unique_scryfall_id() {
    let mut seen = BTreeSet::new();
    for (key, id) in printed_ids() {
        assert!(well_formed(id), "{key}: malformed Scryfall id {id:?}");
        assert!(seen.insert(id), "{key}: duplicate Scryfall id");
    }
}

#[test]
fn every_card_key_names_its_set_and_is_unique() {
    let mut keys = BTreeSet::new();
    for definition in catalog() {
        let (set, card) = definition.key.split_once('.').expect("<set>.<card> key");
        assert!(!set.is_empty() && !card.is_empty(), "{}", definition.key);
        assert_ne!(
            set, "token",
            "{}: tokens are TokenDefinitions",
            definition.key
        );
        assert!(
            keys.insert(definition.key),
            "duplicate key {}",
            definition.key
        );
    }
}

#[test]
fn reprint_rows_name_sorted_catalog_keys_and_other_sets() {
    let keys: BTreeSet<_> = catalog().iter().map(|card| card.key).collect();
    let mut previous = "";
    for line in include_str!("../../src/reprints.tsv").lines().skip(1) {
        let (key, sets) = line.split_once('\t').expect("reprint record");
        assert!(keys.contains(key), "{key}: unknown card definition");
        assert!(
            previous < key,
            "{key}: expected a unique key after {previous}"
        );
        previous = key;

        let (authored_set, _) = key.split_once('.').expect("<set>.<card> key");
        assert!(
            sets.split_ascii_whitespace().next().is_some(),
            "{key}: no reprints"
        );
        for set in sets.split_ascii_whitespace() {
            assert!(
                set.bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit()),
                "{key}: invalid set code {set:?}"
            );
            assert_ne!(set, authored_set, "{key}: includes its authored set");
        }
    }
}

#[test]
fn every_token_key_is_a_unique_token_key() {
    let mut keys = BTreeSet::new();
    for token in token_catalog() {
        let name = token.key.strip_prefix("token.").expect("token.<name> key");
        assert!(!name.is_empty(), "{}", token.key);
        assert!(keys.insert(token.key), "duplicate key {}", token.key);
    }
}
