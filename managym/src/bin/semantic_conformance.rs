// semantic_conformance.rs
// Noninteractive CLI for checked semantic-kernel replay and bounded fuzzing.

use std::{
    collections::BTreeMap,
    env,
    path::{Path, PathBuf},
    process::ExitCode,
};

use managym::conformance::{
    check_root, coverage, fuzz, record_root, replay_receipt, validate_contract_root, CoverageScope,
    DEFAULT_CASE_TIMEOUT_MS,
};

const USAGE: &str = "usage: semantic_conformance <command> [options]
  check    --root <dir>
  record   --root <dir>
  fuzz     --root <dir> --seed <n> --cases <n> --max-commands <n> --failure-dir <dir>
  coverage (--sets all|<csv> | --cards <set.slug,...>) --seed <n> --max-commands <n>
           --report <file> --failure-dir <dir> [--summary-md <file>] [--case-timeout-ms <n>]
  replay   <receipt.json>";

fn options(arguments: &[String]) -> Result<BTreeMap<String, String>, String> {
    let mut out = BTreeMap::new();
    let mut index = 0;
    while index < arguments.len() {
        let key = arguments[index]
            .strip_prefix("--")
            .ok_or_else(|| format!("expected --option, got {}", arguments[index]))?;
        let value = arguments
            .get(index + 1)
            .ok_or_else(|| format!("--{key} requires a value"))?;
        if out.insert(key.to_string(), value.clone()).is_some() {
            return Err(format!("--{key} was provided more than once"));
        }
        index += 2;
    }
    Ok(out)
}

fn required(options: &BTreeMap<String, String>, key: &str) -> Result<String, String> {
    options
        .get(key)
        .cloned()
        .ok_or_else(|| format!("missing --{key}"))
}

fn number<T>(options: &BTreeMap<String, String>, key: &str) -> Result<T, String>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    required(options, key)?
        .parse()
        .map_err(|error| format!("invalid --{key}: {error}"))
}

fn run() -> Result<String, String> {
    let mut arguments: Vec<String> = env::args().skip(1).collect();
    if arguments.is_empty() {
        return Err(USAGE.to_string());
    }
    let command = arguments.remove(0);
    let help = |argument: &String| matches!(argument.as_str(), "--help" | "-h");
    if command == "help" || help(&command) || arguments.iter().any(help) {
        return Ok(USAGE.to_string());
    }
    if command == "replay" {
        if arguments.len() != 1 {
            return Err("usage: semantic_conformance replay <receipt.json>".to_string());
        }
        return replay_receipt(&PathBuf::from(&arguments[0]));
    }

    let options = options(&arguments)?;
    match command.as_str() {
        "check" => {
            let root = PathBuf::from(required(&options, "root")?);
            let summary = check_root(&root)?;
            Ok(format!(
                "checked {} replay cases / {} commands and {} Phase rows",
                summary.replay_cases, summary.replay_commands, summary.phase_rows
            ))
        }
        "record" => {
            let root = PathBuf::from(required(&options, "root")?);
            let summary = record_root(&root)?;
            Ok(format!(
                "recorded {} replay cases / {} commands and {} Phase rows",
                summary.replay_cases, summary.replay_commands, summary.phase_rows
            ))
        }
        "fuzz" => {
            let root = PathBuf::from(required(&options, "root")?);
            validate_contract_root(&root)?;
            let seed: u64 = number(&options, "seed")?;
            let cases: usize = number(&options, "cases")?;
            let max_commands: usize = number(&options, "max-commands")?;
            let failure_directory = PathBuf::from(required(&options, "failure-dir")?);
            let summary = fuzz(seed, cases, max_commands, &failure_directory)?;
            Ok(format!(
                "fuzzed {} cases / {} commands from seed {}",
                summary.cases, summary.commands, seed
            ))
        }
        "coverage" => {
            let scope = match (options.get("sets"), options.get("cards")) {
                (Some(sets), None) => CoverageScope::Sets(sets),
                (None, Some(cards)) => CoverageScope::Cards(cards),
                _ => return Err("coverage takes exactly one of --sets or --cards".into()),
            };
            let report = PathBuf::from(required(&options, "report")?);
            let summary_md = options.get("summary-md").map(Path::new);
            let failure_directory = PathBuf::from(required(&options, "failure-dir")?);
            let timeout = if options.contains_key("case-timeout-ms") {
                number(&options, "case-timeout-ms")?
            } else {
                DEFAULT_CASE_TIMEOUT_MS
            };
            let summary = coverage(
                scope,
                number(&options, "seed")?,
                number(&options, "max-commands")?,
                timeout,
                &report,
                summary_md,
                &failure_directory,
            )?;
            println!("{summary}\nreport: {}", report.display());
            if let Some(path) = summary_md {
                println!("summary: {}", path.display());
            }
            if summary.failures > 0 {
                return Err(format!("{} distinct case failures", summary.failures));
            }
            Ok(format!(
                "played {} cases / {} commands",
                summary.cases, summary.commands
            ))
        }
        other => Err(format!("unknown command {other}")),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(message) => {
            println!("{message}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("semantic conformance failed: {error}");
            ExitCode::FAILURE
        }
    }
}
