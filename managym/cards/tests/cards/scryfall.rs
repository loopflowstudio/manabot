//! Every card names the Scryfall printing of the set file it lives in, and
//! every token its first token printing unless it was never printed.
//! The Python snapshot check compares printing structure and shell fields,
//! and `conformance_tests` compares Oracle text and keywords. The checks here
//! validate ids, definition keys, reprints and booster pools.

use std::collections::{BTreeMap, BTreeSet};

use managym_cards::{cards_in_booster, cards_printed_in, catalog, collations, token_catalog};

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

#[test]
fn whole_bonus_sheets_are_indexed_under_their_host_sets() {
    for (host, sheet) in [
        ("bro", "brr"),
        ("fin", "fca"),
        ("mom", "mul"),
        ("stx", "sta"),
        ("woe", "wot"),
    ] {
        let bonus = cards_printed_in(sheet).unwrap();
        let pool = cards_in_booster(host).unwrap();
        assert!(bonus.is_subset(pool), "missing {sheet} cards from {host}");
        assert!(cards_in_booster(sheet).is_none(), "standalone {sheet} pool");
    }
}

#[test]
fn tla_booster_pool_combines_its_set_with_exactly_the_source_material_sheet() {
    let tla = cards_printed_in("tla").unwrap();
    let tle = cards_printed_in("tle").unwrap();
    let mut expected = tla.clone();
    assert_eq!(tla.len(), 286);
    for line in include_str!("../fixtures/tle-bonus-sheet.jsonl").lines() {
        let row: serde_json::Value = serde_json::from_str(line).unwrap();
        let name = row["card_name"].as_str().unwrap();
        let card = catalog()
            .iter()
            .find(|card| card.printed.name == name)
            .unwrap();
        assert!(tle.contains(card.key), "{name} has no TLE printing");
        assert!(expected.insert(card.key), "{name} is already in the pool");
    }
    assert_eq!(expected.len(), 347);
    assert_eq!(cards_in_booster("tla").unwrap(), &expected);
}

#[test]
fn fdn_booster_pool_combines_its_set_with_exactly_the_special_guests_sheet() {
    let fdn = cards_printed_in("fdn").unwrap();
    let spg = cards_printed_in("spg").unwrap();
    let pool = cards_in_booster("fdn").unwrap();
    let mut bonus = BTreeSet::new();
    for line in include_str!("../fixtures/fdn-spg-bonus-sheet.jsonl").lines() {
        let row: serde_json::Value = serde_json::from_str(line).unwrap();
        let name = row["card_name"].as_str().unwrap();
        let card = catalog()
            .iter()
            .find(|card| card.printed.name == name)
            .unwrap();
        assert!(spg.contains(card.key), "{name} has no SPG printing");
        assert!(bonus.insert(card.key), "duplicate Special Guest {name}");
    }
    assert_eq!(bonus.len(), 10);
    assert_eq!(
        pool.difference(fdn).copied().collect::<BTreeSet<_>>(),
        bonus
    );
    assert_eq!(pool.intersection(fdn).count(), 276);
    assert_eq!(pool.len(), 286);
    for name in ["Aggressive Mammoth", "Arcanis the Omnipotent"] {
        let card = catalog()
            .iter()
            .find(|card| card.printed.name == name)
            .unwrap();
        assert!(fdn.contains(card.key), "{name} has no FDN printing");
        assert!(!pool.contains(card.key), "{name} is outside Play Boosters");
    }
}

#[test]
fn fra_booster_pool_combines_its_set_with_exactly_the_special_guests_sheet() {
    let fra = cards_printed_in("fra").unwrap();
    let spg = cards_printed_in("spg").unwrap();
    let guests = BTreeSet::from([
        "lea.mind_twist",
        "lrw.austere_command",
        "m21.sublime_epiphany",
        "mh3.consign_to_memory",
        "mh3.necrodominance",
        "mid.consider",
        "roe.splinter_twin",
        "tmp.root_maze",
        "who.flesh_duplicate",
        "wwk.eye_of_ugin",
    ]);
    assert_eq!(fra.len(), 285);
    assert!(guests.is_disjoint(fra));
    assert!(guests.is_subset(spg));
    let expected = fra | &guests;
    assert_eq!(cards_in_booster("fra").unwrap(), &expected);
}

/// Every Crimson Vow definition is a main-set booster card, so a refresh that
/// drops its printing rows would reject it from VOW Limited decks.
#[test]
fn every_vow_definition_is_in_the_vow_booster_pool() {
    let printed = cards_printed_in("vow").unwrap();
    let pool = cards_in_booster("vow").unwrap();
    let authored: Vec<_> = catalog()
        .iter()
        .filter(|card| card.key.starts_with("vow."))
        .map(|card| card.key)
        .collect();
    assert!(!authored.is_empty());
    for key in authored {
        assert!(printed.contains(key), "{key} has no VOW printing row");
        assert!(pool.contains(key), "{key} is missing from VOW boosters");
    }
}

#[test]
fn non_limited_products_and_unflagged_sets_have_no_booster_index() {
    for set in ["acr", "plst", "spg", "tle", "sos", "msh", "tmt"] {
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

/// CR 111.4: a token keeps the name its creating effect gives it; any other
/// token is named for its subtypes followed by "Token". The tokens with a
/// given name are listed in `explicit_token_names.json`, which
/// `check_scryfall.py` reads too.
#[test]
fn unnamed_tokens_are_named_for_their_subtypes() {
    use managym::state::card::default_token_name;

    let named: BTreeMap<String, String> =
        serde_json::from_str(include_str!("../fixtures/explicit_token_names.json"))
            .expect("explicit token names");
    let mut seen = BTreeSet::new();
    for token in token_catalog() {
        let expected = match named.get(token.key) {
            Some(name) => {
                seen.insert(token.key);
                name.clone()
            }
            None => default_token_name(&token.subtypes),
        };
        assert_eq!(token.name, expected, "{}", token.key);
    }
    assert_eq!(
        seen.len(),
        named.len(),
        "every named token is in the catalog"
    );
    assert_eq!(default_token_name(&[]), "Token");
}

/// `boosters.tsv` is Scryfall's booster flags: the cross-check on collation
/// membership, which `cards_in_booster` answers from for collated sets.
#[test]
fn collations_match_scryfall_booster_flags_and_are_well_formed() {
    let mut flagged: std::collections::HashMap<&str, BTreeSet<&str>> = Default::default();
    for line in include_str!("../../src/boosters.tsv").lines().skip(1) {
        let (key, sets) = line.split_once('\t').unwrap();
        for set in sets.split_ascii_whitespace() {
            flagged.entry(set).or_default().insert(key);
        }
    }
    const CLOSED_COLLATIONS: &[&str] = &["fdn", "fra", "hob", "tla", "vow"];
    let sets: Vec<_> = collations().iter().map(|collation| collation.set).collect();
    assert_eq!(sets, ["fdn", "fin", "fra", "hob", "tla", "vow"]);
    for collation in collations() {
        let set = collation.set;
        let unadmitted = collation.unadmitted().count();
        if CLOSED_COLLATIONS.contains(&set) {
            assert_eq!(unadmitted, 0, "{set}: {unadmitted} unadmitted");
        }
        let members: BTreeSet<_> = collation.keys().collect();
        assert_eq!(cards_in_booster(set).unwrap(), &members, "{set}");
        match flagged.get(set) {
            Some(flagged) => assert_eq!(&members, flagged, "{set} vs Scryfall booster flags"),
            None => assert_eq!(set, "hob", "{set} has no Scryfall booster flags"),
        }
        for booster in [&collation.paper, &collation.arena] {
            for sheet in &booster.sheets {
                assert!(!sheet.cards.is_empty(), "{set}: empty sheet");
                for &(card, weight) in &sheet.cards {
                    assert!(
                        card < collation.cards.len() && weight > 0,
                        "{set}: bad sheet row"
                    );
                }
            }
            for variant in &booster.variants {
                assert!(variant.weight > 0, "{set}: zero-weight layout");
                for &(sheet, _) in &variant.draws {
                    assert!(sheet < booster.sheets.len(), "{set}: unknown sheet");
                }
            }
        }
    }
}
