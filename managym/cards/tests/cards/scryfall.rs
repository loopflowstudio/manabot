//! Every card names the Scryfall printing of the set file it lives in, and
//! every token its first token printing unless it was never printed.
//! The Python snapshot check compares printing structure and shell fields,
//! and `conformance_tests` compares Oracle text and keywords. The checks here
//! validate ids, definition keys, reprints, booster pools and test coverage.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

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

fn after_block_comment(mut source: &str) -> Option<&str> {
    let mut depth = 1;
    while depth > 0 {
        let index = source.find(['/', '*'])?;
        let (mark, rest) = source[index..].split_at(1);
        source = match (mark, rest.as_bytes().first()) {
            ("/", Some(b'*')) => {
                depth += 1;
                &rest[1..]
            }
            ("*", Some(b'/')) => {
                depth -= 1;
                &rest[1..]
            }
            _ => rest,
        };
    }
    Some(source)
}

fn string_escape(escape: char, source: &mut &str) -> Option<char> {
    Some(match escape {
        'n' => '\n',
        'r' => '\r',
        't' => '\t',
        '0' => '\0',
        '\\' | '"' | '\'' => escape,
        'x' => {
            let digits = source.get(..2)?;
            let value = u8::from_str_radix(digits, 16).ok()?;
            *source = &source[2..];
            char::from(value)
        }
        'u' => {
            let (digits, rest) = source.strip_prefix('{')?.split_once('}')?;
            let value = u32::from_str_radix(&digits.replace('_', ""), 16).ok()?;
            *source = rest;
            char::from_u32(value)?
        }
        _ => return None,
    })
}

fn cooked_string(mut source: &str) -> Option<(Option<String>, &str)> {
    let mut value = String::new();
    let mut valid = true;
    while let Some(index) = source.find(['"', '\\']) {
        value.push_str(&source[..index]);
        let (mark, rest) = source[index..].split_at(1);
        if mark == "\"" {
            return Some((valid.then_some(value), rest));
        }
        let escape = rest.chars().next()?;
        source = &rest[escape.len_utf8()..];
        if escape == '\n' {
            source = source.trim_start_matches([' ', '\t', '\r', '\n']);
        } else if let Some(decoded) = string_escape(escape, &mut source) {
            value.push(decoded);
        } else {
            valid = false;
        }
    }
    None
}

// Keep the literal and comment rules aligned with scripts/cards/coverage.py.
fn rust_strings(source: &str) -> BTreeSet<String> {
    let normalized;
    let mut source = if source.contains("\r\n") {
        normalized = source.replace("\r\n", "\n");
        &normalized
    } else {
        source
    };
    let mut strings = BTreeSet::new();
    while let Some(index) = source.find(['/', '\'', '"', 'r']) {
        let (mark, rest) = source[index..].split_at(1);
        source = rest;
        match mark {
            "/" if rest.starts_with('/') => {
                source = rest.split_once('\n').map_or("", |(_, tail)| tail);
            }
            "/" if rest.starts_with('*') => {
                source = after_block_comment(&rest[1..]).unwrap_or("");
            }
            "'" => {
                // Skip a character literal, but leave a lifetime like 'a alone.
                let body = rest.strip_prefix('\\').unwrap_or(rest);
                if let Some(tail) = body
                    .chars()
                    .next()
                    .filter(|c| rest.starts_with('\\') || !matches!(c, '\'' | '\n'))
                    .and_then(|c| body[c.len_utf8()..].strip_prefix('\''))
                {
                    source = tail;
                }
            }
            "r" => {
                let after_hashes = rest.trim_start_matches('#');
                if let Some(body) = after_hashes.strip_prefix('"') {
                    let hashes = &rest[..rest.len() - after_hashes.len()];
                    if let Some((value, tail)) = body.split_once(&format!("\"{hashes}")) {
                        strings.insert(value.to_owned());
                        source = tail;
                    }
                }
            }
            "\"" => {
                if let Some((value, tail)) = cooked_string(rest) {
                    strings.extend(value);
                    source = tail;
                }
            }
            _ => {}
        }
    }
    strings
}

#[test]
fn rust_strings_matches_python_audit_corpus() {
    let expected: BTreeSet<String> =
        serde_json::from_str(include_str!("../fixtures/rust_literals.json")).unwrap();
    let source = include_str!("../fixtures/rust_literals.txt");
    assert_eq!(rust_strings(source), expected);
}

#[test]
fn every_admitted_card_is_named_in_its_definition_set_tests() {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/cards");
    let mut test_sets = BTreeMap::new();
    for entry in fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|extension| extension == "rs") {
            let set = path.file_stem().unwrap().to_str().unwrap().to_owned();
            let source =
                fs::read_to_string(&path).unwrap_or_else(|err| panic!("{}: {err}", path.display()));
            test_sets.insert(set, rust_strings(&source));
        }
    }

    let mut failures = Vec::new();
    for card in catalog() {
        let key = card.key;
        let name = card.printed.name.as_str();
        let (set, _) = key.split_once('.').expect("<set>.<card> key");
        if test_sets.get(set).is_some_and(|names| names.contains(name)) {
            continue;
        }
        let hints = test_sets
            .iter()
            .filter(|(_, names)| names.contains(name))
            .map(|(other, _)| format!("{other}.rs"))
            .collect::<Vec<_>>();
        let hint = if hints.is_empty() {
            String::new()
        } else {
            format!(" (also named in {})", hints.join(", "))
        };
        failures.push(format!(
            "admitted_untested: {key} ({name}) — no literal in {set}.rs{hint}"
        ));
    }
    failures.sort();
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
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
    let pool = cards_in_booster("tla").unwrap();
    let bonus: BTreeSet<_> = pool.difference(tla).copied().collect();
    assert_eq!(tla.len(), 286);
    assert!(tla.is_subset(pool));
    assert_eq!(bonus.len(), 61);
    assert!(bonus.is_subset(tle));
}

#[test]
fn fdn_booster_pool_combines_its_set_with_exactly_the_special_guests_sheet() {
    let fdn = cards_printed_in("fdn").unwrap();
    let spg = cards_printed_in("spg").unwrap();
    let pool = cards_in_booster("fdn").unwrap();
    let bonus: BTreeSet<_> = pool.difference(fdn).copied().collect();
    assert_eq!(bonus.len(), 10);
    assert!(bonus.is_subset(spg));
    assert!(bonus.contains("dis.condemn"));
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

#[test]
fn collations_are_well_formed_and_have_no_scryfall_booster_rows() {
    const CLOSED_COLLATIONS: &[&str] = &["fdn", "fra", "hob", "tla", "vow"];
    let collated: BTreeSet<_> = collations().iter().map(|collation| collation.set).collect();
    assert!(CLOSED_COLLATIONS.iter().all(|set| collated.contains(set)));
    for line in include_str!("../../src/boosters.tsv").lines().skip(1) {
        let (key, sets) = line.split_once('\t').unwrap();
        for set in sets.split_ascii_whitespace() {
            assert!(
                !collated.contains(set),
                "{key}: redundant {set} booster row"
            );
        }
    }
    for collation in collations() {
        let set = collation.set;
        let unadmitted = collation.unadmitted().count();
        if CLOSED_COLLATIONS.contains(&set) {
            assert_eq!(unadmitted, 0, "{set}: {unadmitted} unadmitted");
        }
        let members: BTreeSet<_> = collation.keys().collect();
        assert_eq!(cards_in_booster(set).unwrap(), &members, "{set}");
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
