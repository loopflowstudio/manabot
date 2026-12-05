use serde::Deserialize;

use super::ledger_guard::{registered_modules, rule_number, valid_summary, Status};

const LEDGER: &str = include_str!("../fixtures/cr_examples.jsonl");
const RULES_EDITION: &str = "2026-11-06";
const EXAMPLE_COUNT: usize = 278;

#[derive(Deserialize)]
struct Example {
    rule: String,
    n: u16,
    summary: String,
    #[serde(flatten)]
    status: Status,
}

#[test]
fn cr_examples_ledger_is_valid() {
    let modules = registered_modules();
    let mut previous = None;

    assert_eq!(
        LEDGER.lines().count(),
        EXAMPLE_COUNT,
        "expected {EXAMPLE_COUNT} examples from the {RULES_EDITION} rules"
    );
    for (line, source) in LEDGER.lines().enumerate() {
        let example: Example = serde_json::from_str(source)
            .unwrap_or_else(|error| panic!("ledger line {}: {error}: {source}", line + 1));
        let label = format!("{} #{}", example.rule, example.n);
        let rule =
            rule_number(&example.rule).unwrap_or_else(|| panic!("{label}: invalid rule number"));
        let expected = match previous {
            Some((prior, ordinal)) if prior == rule => ordinal + 1,
            Some((prior, _)) if prior > rule => panic!("{label}: rules are out of order"),
            _ => 1,
        };
        assert_eq!(example.n, expected, "{label}: expected ordinal {expected}");
        previous = Some((rule, example.n));

        assert!(
            valid_summary(&example.summary),
            "{label}: supply a one-line paraphrase"
        );
        example
            .status
            .validate(&modules)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
    }
}
