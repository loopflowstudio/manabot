//! Every card names the Scryfall printing of the set file it lives in, and
//! every token its first token printing unless it was never printed.
//! `check_scryfall.py` beside these tests confirms names and sets online. The
//! offline checks validate ids, definition keys, reprints and booster pools.

use std::collections::BTreeSet;

use managym_cards::{cards_in_booster, cards_printed_in, catalog, token_catalog};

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
fn printing_tables_name_sorted_catalog_keys_and_set_codes() {
    let keys: BTreeSet<_> = catalog().iter().map(|card| card.key).collect();
    for table in [
        include_str!("../../src/reprints.tsv"),
        include_str!("../../src/boosters.tsv"),
    ] {
        let mut previous_key = "";
        for line in table.lines().skip(1) {
            let (key, sets) = line.split_once('\t').expect("printing record");
            assert!(keys.contains(key), "{key}: unknown card definition");
            assert!(
                previous_key < key,
                "{key}: expected a unique key after {previous_key}"
            );
            previous_key = key;

            let mut previous_set = "";
            for set in sets.split_ascii_whitespace() {
                assert!(
                    set.bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit()),
                    "{key}: invalid set code {set:?}"
                );
                assert!(previous_set < set, "{key}: duplicate or unsorted set {set}");
                previous_set = set;
            }
            assert!(!previous_set.is_empty(), "{key}: no set codes");
        }
    }
}

#[test]
fn reprint_rows_exclude_the_authored_set() {
    for line in include_str!("../../src/reprints.tsv").lines().skip(1) {
        let (key, sets) = line.split_once('\t').expect("reprint record");
        let (authored, _) = key.split_once('.').expect("<set>.<card> key");
        assert!(!sets.split_ascii_whitespace().any(|set| set == authored));
    }
}

fn bonus_sheet_rows() -> impl Iterator<Item = (&'static str, &'static str, &'static str)> {
    include_str!("../../src/bonus_sheets.tsv")
        .lines()
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let (host, rest) = line.split_once('\t').expect("bonus sheet host");
            let (sheet, selector) = rest.split_once('\t').expect("bonus sheet selector");
            (host, sheet, selector)
        })
}

#[test]
fn whole_bonus_sheets_are_indexed_under_their_host_sets() {
    let mut hosts = BTreeSet::new();
    for (host, sheet, _) in bonus_sheet_rows().filter(|&(_, _, selector)| selector == "*") {
        assert!(hosts.insert(host), "duplicate whole-sheet host {host}");
        let bonus = cards_printed_in(sheet).unwrap();
        let pool = cards_in_booster(host).unwrap();
        assert!(bonus.is_subset(pool), "missing {sheet} cards from {host}");
        assert!(cards_in_booster(sheet).is_none(), "standalone {sheet} pool");
    }
    assert_eq!(hosts, BTreeSet::from(["bro", "fin", "mom", "stx", "woe"]));
}

#[test]
fn tla_booster_pool_combines_its_set_with_exactly_the_source_material_sheet() {
    let tla = cards_printed_in("tla").unwrap();
    let tle = cards_printed_in("tle").unwrap();
    let mut expected = tla.clone();
    let mut printing_ids = BTreeSet::new();
    for (host, sheet, printing) in bonus_sheet_rows().filter(|&(_, _, selector)| selector != "*") {
        assert_eq!((host, sheet), ("tla", "tle"));
        assert!(well_formed(printing), "malformed Scryfall id {printing:?}");
        assert!(
            printing_ids.insert(printing),
            "duplicate printing {printing}"
        );
    }
    assert_eq!(tla.len(), 286);
    for line in include_str!("../fixtures/tle-bonus-sheet.jsonl").lines() {
        let row: serde_json::Value = serde_json::from_str(line).unwrap();
        let printing = row["tle_printing_id"].as_str().unwrap();
        assert!(
            printing_ids.remove(printing),
            "missing TLE printing {printing}"
        );
        let name = row["card_name"].as_str().unwrap();
        let card = catalog()
            .iter()
            .find(|card| card.printed.name == name)
            .unwrap();
        assert!(tle.contains(card.key), "{name} has no TLE printing");
        assert!(expected.insert(card.key), "{name} is already in the pool");
    }
    assert!(
        printing_ids.is_empty(),
        "unexpected TLE printings {printing_ids:?}"
    );
    assert_eq!(expected.len(), 347);
    assert_eq!(cards_in_booster("tla").unwrap(), &expected);
}

#[test]
fn non_limited_products_and_unflagged_sets_have_no_booster_index() {
    for set in ["acr", "plst", "tle", "fra", "sos", "hob", "msh", "tmt"] {
        assert!(
            cards_printed_in(set).is_some(),
            "missing printings for {set}"
        );
        assert!(cards_in_booster(set).is_none(), "standalone {set} pool");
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
