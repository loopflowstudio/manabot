use std::collections::HashSet;

use serde::Deserialize;

use super::ledger_guard::{
    registered_modules, rule_number, valid_publication_date, valid_summary, Status,
};

const LEDGER: &str = include_str!("../fixtures/judge_qa.jsonl");
const PREFIX: &str = "https://www.cranial-insertion.com/article/";

#[derive(Deserialize)]
struct Question {
    url: String,
    date: String,
    rule: Option<String>,
    summary: String,
    #[serde(default)]
    cites: Vec<String>,
    superseded: Option<String>,
    disagreement: Option<String>,
    #[serde(flatten)]
    status: Status,
}

fn positive_decimal(value: &str) -> bool {
    !value.is_empty() && !value.starts_with('0') && value.bytes().all(|c| c.is_ascii_digit())
}

fn question_url(url: &str) -> bool {
    url.strip_prefix(PREFIX)
        .and_then(|suffix| suffix.split_once("#q"))
        .is_some_and(|(id, anchor)| positive_decimal(id) && positive_decimal(anchor))
}

#[test]
fn judge_qa_ledger_is_valid() {
    assert!(!LEDGER.is_empty(), "expected at least one judge Q&A row");
    let modules = registered_modules();
    let mut urls = HashSet::new();
    let mut previous = None;

    for (line, source) in LEDGER.lines().enumerate() {
        let label = format!("judge Q&A ledger line {}", line + 1);
        let row: Question =
            serde_json::from_str(source).unwrap_or_else(|error| panic!("{label}: {error}"));
        assert!(
            question_url(&row.url),
            "{label}: invalid question permalink"
        );
        assert!(
            urls.insert(row.url.clone()),
            "{label}: duplicate question URL"
        );
        assert!(
            valid_publication_date(&row.date, 2021),
            "{label}: invalid publication date"
        );
        assert!(
            valid_summary(&row.summary),
            "{label}: supply a one-line paraphrase"
        );

        let rule = match row.rule {
            Some(rule) => {
                Some(rule_number(&rule).unwrap_or_else(|| panic!("{label}: invalid rule number")))
            }
            None if matches!(row.status, Status::OutOfScope { .. }) => None,
            None => panic!("{label}: only out-of-scope questions may omit the rule"),
        };
        let order = (rule, row.url);
        assert!(
            previous.as_ref().is_none_or(|prior| prior < &order),
            "{label}: question is out of order"
        );
        previous = Some(order);

        let mut cites = HashSet::new();
        for cite in row.cites {
            assert!(
                rule_number(&cite).is_some(),
                "{label}: invalid source citation {cite}"
            );
            assert!(cites.insert(cite), "{label}: duplicate source citation");
        }
        for note in [row.superseded, row.disagreement].into_iter().flatten() {
            assert!(
                valid_summary(&note),
                "{label}: supply a one-line provenance note"
            );
        }

        row.status
            .validate(&modules)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
    }
}
