use std::collections::HashSet;

use serde::Deserialize;

use super::ledger_guard::{registered_modules, rule_number, valid_summary, Status};

const LEDGER: &str = include_str!("../fixtures/external_scenarios.jsonl");

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[serde(rename_all = "lowercase")]
enum Engine {
    Forge,
    Phase,
    Xmage,
}

#[derive(Deserialize)]
struct Scenario {
    engine: Engine,
    source_file: String,
    source_test: String,
    rule: String,
    summary: String,
    #[serde(flatten)]
    status: Status,
}

#[test]
fn external_scenarios_ledger_is_valid() {
    let modules = registered_modules();
    let mut sources = HashSet::new();
    let mut tested_engines = HashSet::new();
    let mut previous = None;

    for (line, source) in LEDGER.lines().enumerate() {
        let label = format!("external scenarios ledger line {}", line + 1);
        let scenario: Scenario =
            serde_json::from_str(source).unwrap_or_else(|error| panic!("{label}: {error}"));
        let Scenario {
            engine,
            source_file,
            source_test,
            rule,
            summary,
            status,
        } = scenario;
        assert!(
            !source_file.contains(['\\', '\r', '\n'])
                && source_file
                    .split('/')
                    .all(|part| !matches!(part, "" | "." | "..")),
            "{label}: expected a repository-relative source file"
        );
        assert!(
            !source_test.is_empty() && !source_test.contains(char::is_whitespace),
            "{label}: expected a source test name"
        );
        assert!(
            sources.insert((engine, source_file.clone(), source_test.clone())),
            "{label}: duplicate source test"
        );
        let rule = rule_number(&rule).unwrap_or_else(|| panic!("{label}: invalid rule number"));
        let order = (rule, engine, source_file, source_test);
        assert!(
            previous.as_ref().is_none_or(|prior| prior < &order),
            "{label}: scenario is out of order"
        );
        previous = Some(order);
        assert!(
            valid_summary(&summary),
            "{label}: supply a one-line paraphrase"
        );

        match &status {
            Status::Tested { .. } => {
                tested_engines.insert(engine);
            }
            Status::Needs { .. } => {}
            Status::OutOfScope { .. } => panic!("{label}: expected status tested or needs"),
        }
        status
            .validate(&modules)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
    }

    for engine in [Engine::Forge, Engine::Phase, Engine::Xmage] {
        assert!(
            tested_engines.contains(&engine),
            "missing tested scenario from {engine:?}"
        );
    }
}
