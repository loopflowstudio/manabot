use std::collections::{BTreeSet, HashMap, HashSet};

use serde::Deserialize;

use super::ledger_guard::{
    read_shards, registered_modules, valid_publication_date, valid_summary, Status,
};

const ORACLE_IDS: &str = include_str!("../../cards/src/oracle_ids.tsv");

// Deduplicated WotC ruling counts from the scoped live census, including reprints.
const CLOSED_SETS: &[(&str, &str, usize)] = &[
    ("fdn", "Foundations", 822),
    ("fin", "Final Fantasy", 1058),
    ("fra", "Reality Fracture", 703),
    ("hob", "The Hobbit", 553),
    ("sos", "Secrets of Strixhaven", 729),
    ("tla", "Avatar: The Last Airbender", 826),
    ("tle", "Avatar: The Last Airbender Eternal", 230),
    ("vow", "Innistrad: Crimson Vow", 363),
];

#[derive(Deserialize)]
struct Ruling {
    card: String,
    published_at: String,
    ruling_hash: String,
    summary: String,
    #[serde(flatten)]
    status: Status,
}

fn lower_hex(byte: u8) -> bool {
    byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)
}

fn valid_oracle_id(oracle_id: &str) -> bool {
    oracle_id.len() == 36
        && oracle_id
            .bytes()
            .enumerate()
            .all(|(index, byte)| match index {
                8 | 13 | 18 | 23 => byte == b'-',
                _ => lower_hex(byte),
            })
}

fn same_classification(a: &Status, b: &Status) -> bool {
    match (a, b) {
        (Status::Tested { .. }, Status::Tested { .. }) => true,
        (Status::Needs { needs: a }, Status::Needs { needs: b }) => a == b,
        (Status::OutOfScope { reason: a }, Status::OutOfScope { reason: b }) => a == b,
        _ => false,
    }
}

#[test]
fn oracle_rulings_ledger_is_valid() {
    let catalog: BTreeSet<_> = managym_cards::catalog()
        .iter()
        .map(|card| card.key)
        .collect();
    let mut oracle_ids = HashSet::new();
    let mut catalog_keys = catalog.iter().copied();
    for (line, row) in ORACLE_IDS.lines().enumerate() {
        if row.starts_with('#') {
            continue;
        }
        let (card, id) = row
            .split_once('\t')
            .unwrap_or_else(|| panic!("oracle_ids.tsv:{}: expected card and Oracle ID", line + 1));
        assert_eq!(
            Some(card),
            catalog_keys.next(),
            "oracle_ids.tsv:{}: expected the next catalog key in sorted order",
            line + 1,
        );
        assert!(
            valid_oracle_id(id),
            "oracle_ids.tsv: invalid Oracle ID for {card}"
        );
        assert!(
            oracle_ids.insert(id),
            "oracle_ids.tsv: duplicate Oracle ID {id}"
        );
    }
    if let Some(card) = catalog_keys.next() {
        panic!("oracle_ids.tsv: missing catalog key {card}");
    }

    let modules = registered_modules();
    let mut rows = Vec::new();
    for (set, path, text) in read_shards("oracle_rulings", ".jsonl") {
        for (line, row) in text.lines().enumerate() {
            let ruling: Ruling = serde_json::from_str(row)
                .unwrap_or_else(|error| panic!("{}:{}: {error}", path.display(), line + 1));
            assert_eq!(
                ruling.card.split_once('.').map(|(set, _)| set),
                Some(set.as_str()),
                "{}:{}: misplaced ruling for {}",
                path.display(),
                line + 1,
                ruling.card
            );
            rows.push(ruling);
        }
    }
    let mut classifications = HashMap::<_, &Ruling>::new();
    let mut hashes_by_card = HashMap::<_, HashSet<_>>::new();
    for row in &rows {
        let (card, published_at, ruling_hash) = (
            row.card.as_str(),
            row.published_at.as_str(),
            row.ruling_hash.as_str(),
        );
        let label = format!("{card} {ruling_hash}");
        assert!(catalog.contains(card), "{label}: unknown card");
        assert!(
            valid_publication_date(published_at, 1),
            "{label}: invalid published_at"
        );
        assert!(
            ruling_hash.len() == 12 && ruling_hash.bytes().all(lower_hex),
            "{label}: invalid ruling hash"
        );
        assert!(
            hashes_by_card.entry(card).or_default().insert(ruling_hash),
            "{label}: duplicate ruling"
        );
        assert!(
            valid_summary(&row.summary),
            "{label}: supply a one-line paraphrase"
        );
        let first = classifications.entry(ruling_hash).or_insert(row);
        assert!(
            first.summary == row.summary && same_classification(&first.status, &row.status),
            "{label}: classification differs from {} for the same ruling text",
            first.card
        );
        row.status
            .validate(&modules)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
    }

    let zero_rulings: Vec<_> = read_shards("oracle_rulings", ".none.txt").collect();
    for (set, path, text) in &zero_rulings {
        for card in text.lines() {
            assert!(
                catalog.contains(card),
                "{}: unknown card {card:?}",
                path.display()
            );
            assert_eq!(
                card.split_once('.').map(|(set, _)| set),
                Some(set.as_str()),
                "{}: misplaced card {card}",
                path.display()
            );
            assert!(
                hashes_by_card.insert(card, HashSet::new()).is_none(),
                "{card}: duplicate zero-ruling entry or also in ruling ledger"
            );
        }
    }

    let missing: Vec<_> = catalog
        .iter()
        .filter(|&&card| !hashes_by_card.contains_key(card))
        .collect();
    assert!(
        missing.is_empty(),
        "catalog cards not yet audited for Oracle rulings: {missing:?}",
    );

    for &(set, name, expected) in CLOSED_SETS {
        assert!(
            !name.trim().is_empty(),
            "{set}: closed set needs its set name"
        );
        let scope = managym_cards::cards_printed_in(set).unwrap_or_else(|| {
            panic!("{set} ({name}): closed Oracle ruling set has no built cards")
        });
        let actual: usize = scope.iter().map(|card| hashes_by_card[card].len()).sum();
        assert_eq!(
            actual, expected,
            "{set} ({name}): pinned Oracle ruling count differs. Verify the live census before updating CLOSED_SETS",
        );
    }
}
