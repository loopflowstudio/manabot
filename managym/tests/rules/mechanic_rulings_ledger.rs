use std::collections::BTreeMap;

use serde::Deserialize;

use super::ledger_guard::{
    read_shards, registered_modules, rule_number, slug_part, valid_slug, valid_summary, Status,
};

const SETS: &[(&str, &str, usize)] = &[
    (
        "eoe",
        "https://magic.wizards.com/en/news/feature/edge-of-eternities-release-notes",
        26,
    ),
    (
        "ecl",
        "https://magic.wizards.com/en/news/feature/lorwyn-eclipsed-release-notes",
        34,
    ),
    (
        "fdn",
        "https://magic.wizards.com/en/news/feature/foundations-release-notes",
        26,
    ),
    (
        "dft",
        "https://magic.wizards.com/en/news/feature/aetherdrift-release-notes",
        26,
    ),
    (
        "fin",
        "https://magic.wizards.com/en/news/feature/final-fantasy-release-notes",
        68,
    ),
    (
        "fra",
        "https://magic.wizards.com/en/news/feature/reality-fracture-release-notes",
        26,
    ),
    (
        "hob",
        "https://magic.wizards.com/en/news/feature/the-hobbit-release-notes",
        31,
    ),
    (
        "msh",
        "https://magic.wizards.com/en/news/feature/marvel-super-heroes-release-notes",
        30,
    ),
    (
        "sos",
        "https://magic.wizards.com/en/news/feature/secrets-of-strixhaven-release-notes",
        37,
    ),
    (
        "spm",
        "https://magic.wizards.com/en/news/feature/spider-man-release-notes",
        26,
    ),
    (
        "tmt",
        "https://magic.wizards.com/en/news/feature/teenage-mutant-ninja-turtles-release-notes",
        22,
    ),
    (
        "tdm",
        "https://magic.wizards.com/en/news/feature/tarkir-dragonstorm-release-notes",
        28,
    ),
    (
        "tla",
        "https://magic.wizards.com/en/news/feature/avatar-the-last-airbender-release-notes",
        36,
    ),
    (
        "vow",
        "https://magic.wizards.com/en/news/feature/innistrad-crimson-vow-release-notes-2021-11-10",
        54,
    ),
];

#[derive(Deserialize)]
struct Ruling {
    set: String,
    mechanic: String,
    n: u16,
    rule: String,
    summary: String,
    #[serde(flatten)]
    status: Status,
}

#[derive(Default)]
struct Counts {
    tested: usize,
    ignored: usize,
    needs: usize,
    out_of_scope: usize,
}

impl Counts {
    fn total(&self) -> usize {
        self.tested + self.ignored + self.needs + self.out_of_scope
    }
}

#[test]
fn mechanic_rulings_ledger_is_valid() {
    let modules = registered_modules();
    let mut sections = BTreeMap::<(String, String), Counts>::new();
    let mut rows = Vec::new();
    for (set, path, text) in read_shards("mechanic_rulings", ".jsonl") {
        for (line, row) in text.lines().enumerate() {
            let ruling: Ruling = serde_json::from_str(row)
                .unwrap_or_else(|error| panic!("{}:{}: {error}", path.display(), line + 1));
            assert_eq!(
                ruling.set,
                set,
                "{}:{}: misplaced ruling",
                path.display(),
                line + 1
            );
            rows.push(ruling);
        }
    }
    rows.sort_by(|a, b| (&a.set, &a.mechanic, a.n).cmp(&(&b.set, &b.mechanic, b.n)));
    for ruling in rows {
        let label = format!("{}/{} #{}", ruling.set, ruling.mechanic, ruling.n);
        assert!(
            slug_part(&ruling.set) && valid_slug(&ruling.mechanic),
            "{label}: invalid set or mechanic slug"
        );
        assert!(
            SETS.iter().any(|(set, _, _)| *set == ruling.set),
            "{label}: set is not pinned in SETS"
        );
        assert!(
            rule_number(&ruling.rule).is_some(),
            "{label}: invalid rule number"
        );
        assert!(
            valid_summary(&ruling.summary),
            "{label}: supply a one-line paraphrase"
        );

        let key = (ruling.set, ruling.mechanic);
        let counts = sections.entry(key).or_default();
        let expected = counts.total() + 1;
        assert_eq!(
            usize::from(ruling.n),
            expected,
            "{label}: expected ordinal {expected}, duplicate or missing ruling"
        );

        let ignored = ruling
            .status
            .validate(&modules)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        match ruling.status {
            Status::Tested { .. } if ignored => counts.ignored += 1,
            Status::Tested { .. } => counts.tested += 1,
            Status::Needs { .. } => counts.needs += 1,
            Status::OutOfScope { .. } => counts.out_of_scope += 1,
        }
    }

    for &(set, url, expected) in SETS {
        let actual: usize = sections
            .iter()
            .filter(|((code, _), _)| code == set)
            .map(|(_, counts)| counts.total())
            .sum();
        assert_eq!(actual, expected, "{set}: ruling count from {url}");
    }

    println!(
        "{:<4} {:<25} {:>5} {:>7} {:>8} {:>6} {:>12}",
        "set", "mechanic", "total", "tested", "ignored", "needs", "out-of-scope"
    );
    for ((set, mechanic), counts) in sections {
        println!(
            "{set:<4} {mechanic:<25} {:>5} {:>7} {:>8} {:>6} {:>12}",
            counts.total(),
            counts.tested,
            counts.ignored,
            counts.needs,
            counts.out_of_scope
        );
    }
}

#[test]
fn mechanic_rulings_reject_unknown_fields() {
    let json = r#"{"set":"vow","mechanic":"cleave","n":1,"rule":"702.148a","status":"tested","test":"cards::vow::a_test","summary":"A paraphrase.","extra":true}"#;
    assert!(serde_json::from_str::<Ruling>(json).is_err());
}
