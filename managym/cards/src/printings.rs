//! Set and booster membership by card definition key. Printing metadata
//! lives outside the rules definition and its digest, tokens and CardDefId.

mod sources;

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    sync::OnceLock,
};

use sources::SOURCES;

type PrintingIndex = HashMap<&'static str, BTreeSet<&'static str>>;

struct Printing {
    key: &'static str,
    oracle_id: &'static str,
    reprints: &'static str,
    boosters: &'static str,
}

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
            for row in records() {
                for set in set_codes(row.reprints) {
                    sets.entry(set).or_default().insert(row.key);
                }
            }
            sets
        })
        .get(set)
}

/// Definition keys in the booster pool for the given set code.
///
/// A set with a collation answers from it (its admitted cards); other sets
/// answer from the printing records.
pub fn cards_in_booster(set: &str) -> Option<&'static BTreeSet<&'static str>> {
    static BOOSTERS: OnceLock<PrintingIndex> = OnceLock::new();
    BOOSTERS
        .get_or_init(|| {
            let mut sets = PrintingIndex::new();
            for row in records() {
                for set in set_codes(row.boosters) {
                    sets.entry(set).or_default().insert(row.key);
                }
            }
            for collation in crate::collations() {
                sets.insert(collation.set, collation.keys().collect());
            }
            sets
        })
        .get(set)
}

pub(crate) fn keys_by_oracle_id() -> HashMap<&'static str, &'static str> {
    records()
        .iter()
        .map(|row| (row.oracle_id, row.key))
        .collect()
}

fn set_codes(text: &str) -> impl Iterator<Item = &str> {
    text.split(' ').filter(move |_| text != "-")
}

fn valid_set(code: &str) -> bool {
    !code.is_empty()
        && code
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
}

fn valid_oracle_id(id: &str) -> bool {
    id.len() == 36
        && id.bytes().enumerate().all(|(index, byte)| match index {
            8 | 13 | 18 | 23 => byte == b'-',
            _ => byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte),
        })
}

fn records() -> &'static [Printing] {
    static RECORDS: OnceLock<Vec<Printing>> = OnceLock::new();
    RECORDS.get_or_init(|| parse(SOURCES))
}

fn parse(sources: &[(&'static str, &'static str)]) -> Vec<Printing> {
    let mut rows = Vec::new();
    let mut keys = HashSet::new();
    let mut oracle_ids = HashSet::new();
    for &(set, text) in sources {
        assert!(valid_set(set), "invalid printing shard set {set:?}");
        for (index, line) in text.lines().enumerate() {
            let mut fields = line.split('\t');
            let key = fields.next().unwrap_or_default();
            let (Some(oracle_id), Some(reprints), Some(boosters), None) =
                (fields.next(), fields.next(), fields.next(), fields.next())
            else {
                panic!("printings/{set}.tsv:{}: expected four columns", index + 1)
            };
            assert!(
                key.split_once('.')
                    .is_some_and(|(prefix, name)| prefix == set && !name.is_empty()),
                "printings/{set}.tsv: misplaced definition key {key:?}"
            );
            assert!(keys.insert(key), "duplicate definition key {key}");
            assert!(
                valid_oracle_id(oracle_id),
                "{key}: invalid Oracle ID {oracle_id:?}"
            );
            assert!(
                oracle_ids.insert(oracle_id),
                "{key}: duplicate Oracle ID {oracle_id}"
            );
            for field in [reprints, boosters] {
                let mut previous = "";
                for code in set_codes(field) {
                    assert!(
                        valid_set(code) && previous < code,
                        "{key}: invalid, repeated or unsorted set code {code:?}"
                    );
                    previous = code;
                }
            }
            assert!(
                !set_codes(reprints).any(|code| code == set),
                "{key}: reprints include the authored set"
            );
            rows.push(Printing {
                key,
                oracle_id,
                reprints,
                boosters,
            });
        }
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALPHA: &str = "abc.alpha\t11111111-1111-1111-1111-111111111111\txyz\tabc\n";
    const BETA: &str = "abc.beta\t22222222-2222-2222-2222-222222222222\t-\txyz\n";

    #[test]
    fn printing_records_cover_the_catalog_and_all_shards() {
        let catalog: BTreeSet<_> = crate::catalog().iter().map(|card| card.key).collect();
        let indexed: BTreeSet<_> = records().iter().map(|row| row.key).collect();
        assert_eq!(catalog, indexed);
        let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/printings");
        let files: BTreeSet<_> = std::fs::read_dir(directory)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|extension| extension == "tsv"))
            .map(|path| path.file_stem().unwrap().to_str().unwrap().to_owned())
            .collect();
        let embedded: BTreeSet<_> = SOURCES.iter().map(|(set, _)| (*set).to_owned()).collect();
        assert_eq!(files, embedded);
        assert_eq!(
            embedded.len(),
            SOURCES.len(),
            "duplicate shard registrations"
        );

        let collated: HashSet<_> = crate::collations().iter().map(|table| table.set).collect();
        for row in records() {
            for set in set_codes(row.boosters) {
                assert!(
                    !collated.contains(set),
                    "{}: redundant {set} booster row",
                    row.key
                );
            }
        }
    }

    #[test]
    fn printing_records_accept_union_merge_order() {
        let rows = parse(&[(
            "abc",
            concat!(
                "abc.beta\t22222222-2222-2222-2222-222222222222\t-\txyz\n",
                "abc.alpha\t11111111-1111-1111-1111-111111111111\txyz\tabc\n",
            ),
        )]);
        assert_eq!(
            rows.iter().map(|row| row.key).collect::<Vec<_>>(),
            ["abc.beta", "abc.alpha"]
        );
        assert_eq!(set_codes(rows[0].reprints).count(), 0);
    }

    #[test]
    #[should_panic(expected = "duplicate definition key abc.alpha")]
    fn printing_records_reject_duplicate_definition_keys() {
        parse(&[("abc", ALPHA), ("abc", ALPHA)]);
    }

    #[test]
    #[should_panic(expected = "duplicate Oracle ID")]
    fn printing_records_reject_duplicate_oracle_ids_across_sets() {
        parse(&[
            ("abc", BETA),
            (
                "xyz",
                "xyz.beta\t22222222-2222-2222-2222-222222222222\t-\t-\n",
            ),
        ]);
    }
}
