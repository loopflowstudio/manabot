use std::collections::{BTreeSet, HashMap, HashSet};

use serde::Deserialize;

use super::ledger_guard::{registered_modules, valid_summary, Status};

const LEDGER: &str = include_str!("../fixtures/oracle_rulings.jsonl");
const NONE: &str = include_str!("../fixtures/oracle_rulings_none.txt");
const ORACLE_IDS: &str = include_str!("../../cards/src/oracle_ids.tsv");

// Deduplicated WotC ruling counts from the scoped live census, including reprints.
const CLOSED_SETS: &[(&str, usize)] = &[("fra", 703), ("vow", 363)];

#[derive(Deserialize)]
struct Ruling {
    card: String,
    published_at: String,
    ruling_hash: String,
    summary: String,
    #[serde(flatten)]
    status: Status,
}

fn valid_date(date: &str) -> bool {
    let mut parts = date.split('-');
    let (Some(year), Some(month), Some(day), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    let digits = |part: &str, length| {
        (part.len() == length && part.bytes().all(|byte| byte.is_ascii_digit()))
            .then(|| part.parse::<u16>().unwrap())
    };
    let (Some(year), Some(month), Some(day)) = (digits(year, 4), digits(month, 2), digits(day, 2))
    else {
        return false;
    };
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let days = match month {
        2 => {
            if leap {
                29
            } else {
                28
            }
        }
        4 | 6 | 9 | 11 => 30,
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        _ => return false,
    };
    year > 0 && (1..=days).contains(&day)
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
    let mut card_keys = BTreeSet::new();
    let mut previous = None;
    for (line, row) in ORACLE_IDS.lines().enumerate() {
        if row.starts_with('#') {
            continue;
        }
        let (card, id) = row
            .split_once('\t')
            .unwrap_or_else(|| panic!("oracle_ids.tsv:{}: expected card and Oracle ID", line + 1));
        assert!(
            previous.is_none_or(|prior| prior < card),
            "oracle_ids.tsv: {card} is out of order"
        );
        assert!(
            valid_oracle_id(id),
            "oracle_ids.tsv: invalid Oracle ID for {card}"
        );
        assert!(
            oracle_ids.insert(id),
            "oracle_ids.tsv: duplicate Oracle ID {id}"
        );
        card_keys.insert(card);
        previous = Some(card);
    }
    assert!(
        card_keys == catalog,
        "oracle_ids.tsv differs from catalog. Missing: {:?}. Unknown: {:?}",
        catalog.difference(&card_keys).collect::<Vec<_>>(),
        card_keys.difference(&catalog).collect::<Vec<_>>(),
    );

    let mut classified_cards = BTreeSet::new();
    let mut previous = None;
    for card in NONE.lines() {
        assert!(
            catalog.contains(card),
            "zero-ruling list: unknown card {card:?}"
        );
        assert!(
            previous.is_none_or(|prior| prior < card),
            "zero-ruling list: {card} is out of order"
        );
        classified_cards.insert(card);
        previous = Some(card);
    }

    let modules = registered_modules();
    let rows: Vec<Ruling> = LEDGER
        .lines()
        .enumerate()
        .map(|(line, row)| {
            serde_json::from_str(row)
                .unwrap_or_else(|error| panic!("oracle_rulings.jsonl:{}: {error}", line + 1))
        })
        .collect();
    let mut previous = None;
    let mut identities = HashSet::new();
    let mut classifications = HashMap::<_, &Ruling>::new();
    let mut ledger_cards = BTreeSet::new();
    for row in &rows {
        let (card, published_at, ruling_hash) = (
            row.card.as_str(),
            row.published_at.as_str(),
            row.ruling_hash.as_str(),
        );
        let label = format!("{card} {ruling_hash}");
        assert!(catalog.contains(card), "{label}: unknown card");
        assert!(
            !classified_cards.contains(card),
            "{label}: also on the zero-ruling list"
        );
        assert!(valid_date(published_at), "{label}: invalid published_at");
        assert!(
            ruling_hash.len() == 12 && ruling_hash.bytes().all(lower_hex),
            "{label}: invalid ruling hash"
        );
        assert!(
            identities.insert((card, ruling_hash)),
            "{label}: duplicate ruling"
        );
        let order = (card, published_at, ruling_hash);
        assert!(
            previous.is_none_or(|prior| prior < order),
            "{label}: out of order"
        );
        previous = Some(order);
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
        ledger_cards.insert(card);
    }

    classified_cards.extend(ledger_cards);
    for &(set, expected) in CLOSED_SETS {
        let scope = managym_cards::cards_printed_in(set)
            .unwrap_or_else(|| panic!("{set}: closed Oracle ruling set has no built cards"));
        let missing: Vec<_> = scope.difference(&classified_cards).collect();
        assert!(
            missing.is_empty(),
            "{set}: cards not yet audited for Oracle rulings: {missing:?}",
        );
        let actual = rows
            .iter()
            .filter(|row| scope.contains(row.card.as_str()))
            .count();
        assert_eq!(
            actual, expected,
            "{set}: pinned Oracle ruling count differs. Verify the live census before updating CLOSED_SETS",
        );
    }
}
