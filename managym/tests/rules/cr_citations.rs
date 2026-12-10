//! Every Comprehensive Rules citation names a rule of the pinned CR.
//!
//! The rule list is the one `scripts/judge_qa_census.py` already checks in.
//! The guard proves a cited number exists, not that it is the right rule.

use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

const INDEX: &str = include_str!("../fixtures/judge_qa_index.json");

fn pinned_rules() -> BTreeSet<String> {
    let index: serde_json::Value = serde_json::from_str(INDEX).expect("judge QA index");
    let rules = index["cr_rules"].as_array().expect("cr_rules");
    let mut known: BTreeSet<String> = rules
        .iter()
        .map(|rule| rule.as_str().expect("rule number").to_owned())
        .collect();
    // A bare section (`605`) is citable when it has rules.
    let sections: Vec<String> = known
        .iter()
        .filter_map(|rule| rule.split_once('.').map(|(section, _)| section.to_owned()))
        .collect();
    known.extend(sections);
    known
}

/// Joins wrapped comment lines so `(CR\n/// 601.2a)` reads as one citation,
/// keeping the line number of every byte.
fn unwrap_lines(source: &str) -> (String, Vec<usize>) {
    let mut text = String::new();
    let mut lines = Vec::new();
    for (number, line) in source.lines().enumerate() {
        let line = line.trim_start();
        let line = ["///", "//!", "//", "#", ">"]
            .iter()
            .find_map(|marker| line.strip_prefix(marker))
            .unwrap_or(line);
        text.push_str(line.trim());
        text.push(' ');
        lines.resize(text.len(), number + 1);
    }
    (text, lines)
}

/// `605`, `605.1` or `605.1a` at the start of `text`.
fn rule_number(text: &str) -> Option<&str> {
    let bytes = text.as_bytes();
    let digits = |from: usize| {
        bytes[from..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count()
    };
    if digits(0) != 3 {
        return None;
    }
    let mut end = 3;
    if bytes.get(end) == Some(&b'.') && bytes.get(end + 1).is_some_and(u8::is_ascii_digit) {
        end += 1;
        end += digits(end);
        end += bytes[end..]
            .iter()
            .take_while(|b| b.is_ascii_lowercase())
            .count();
    }
    Some(&text[..end])
}

/// The next member of a list or range: a full number (`, 605.3b`), or a bare
/// subrule letter that reuses the previous number (`704.5g-h`, `601.2a, c`).
/// Returns the cited rule and the text after it.
fn continuation<'a>(previous: &str, text: &'a str) -> Option<(String, &'a str)> {
    const SEPARATORS: [&str; 9] = [",", "/", "–", "—", "-", "&", "+", "and ", "or "];
    let text = text.trim_start();
    let (separator, rest) = SEPARATORS
        .iter()
        .find_map(|sep| text.strip_prefix(sep).map(|rest| (*sep, rest)))?;
    let rest = rest.trim_start();
    let rest = rest.strip_prefix("and ").unwrap_or(rest);
    if let Some(number) = rule_number(rest).filter(|number| number.contains('.')) {
        return Some((number.to_owned(), &rest[number.len()..]));
    }

    let stem = previous.trim_end_matches(|c: char| c.is_ascii_lowercase());
    if stem == previous {
        return None;
    }
    let letter = rest.chars().next().filter(char::is_ascii_lowercase)?;
    let after = &rest[1..];
    // "i.e." and "e.g." follow a citation as often as a subrule letter does.
    let abbreviation = after
        .strip_prefix('.')
        .is_some_and(|tail| tail.starts_with(|c: char| c.is_alphabetic()));
    if abbreviation || after.starts_with(|c: char| c.is_alphanumeric()) {
        return None;
    }
    // After a comma, "a" is usually the article.
    if separator == "," && after.starts_with(' ') {
        return None;
    }
    Some((format!("{stem}{letter}"), after))
}

/// Every `(line, rule)` cited in `source`.
fn citations(source: &str) -> Vec<(usize, String)> {
    let (text, lines) = unwrap_lines(source);
    let mut found = Vec::new();
    for (at, _) in text.match_indices("CR ") {
        if text[..at].ends_with(|c: char| c.is_alphanumeric() || c == '_') {
            continue;
        }
        let start = text[at + 3..].trim_start();
        let Some(first) = rule_number(start) else {
            continue;
        };
        let mut previous = first.to_owned();
        let mut rest = &start[first.len()..];
        found.push((lines[at], previous.clone()));
        while let Some((next, after)) = continuation(&previous, rest) {
            found.push((lines[at], next.clone()));
            previous = next;
            rest = after;
        }
    }
    found
}

fn scanned_files(directory: &Path, found: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(directory).expect("scanned directory") {
        let path = entry.expect("scanned entry").path();
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("");
        if path.is_dir() {
            if name != "target" && name != "node_modules" && !name.starts_with('.') {
                scanned_files(&path, found);
            }
            continue;
        }
        let extension = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        // Card JSON carries rules comments in `notes`.
        let card_data = extension == "json" && path.parent().unwrap().ends_with("cards/data");
        if matches!(extension, "rs" | "py" | "md") || card_data {
            found.push(path);
        }
    }
}

#[test]
fn cr_citations_are_valid() {
    let managym = Path::new(env!("CARGO_MANIFEST_DIR"));
    let root = managym.parent().expect("repository root");
    let mut files = Vec::new();
    scanned_files(managym, &mut files);
    // Absent from a packaged crate.
    if root.join("docs").is_dir() {
        scanned_files(&root.join("docs"), &mut files);
    }
    files.sort();

    let known = pinned_rules();
    let mut unknown = Vec::new();
    // The release-note ledger names its rule in a field, without the `CR`.
    for entry in fs::read_dir(managym.join("tests/fixtures/mechanic_rulings")).expect("ledger") {
        let path = entry.expect("ledger entry").path();
        let ledger = fs::read_to_string(&path).expect("ledger rows");
        for (line, row) in ledger.lines().enumerate() {
            let row: serde_json::Value = serde_json::from_str(row).expect("ledger row");
            let rule = row["rule"].as_str().expect("ledger rule");
            if !known.contains(rule) {
                let name = path.strip_prefix(root).unwrap_or(&path).display();
                unknown.push(format!("{name}:{}: CR {rule}", line + 1));
            }
        }
    }
    for path in files {
        let source = fs::read_to_string(&path).expect("scanned source");
        let name = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .display()
            .to_string();
        for (line, rule) in citations(&source) {
            if !known.contains(&rule) {
                unknown.push(format!("{name}:{line}: CR {rule}"));
            }
        }
    }
    assert!(
        unknown.is_empty(),
        "citations absent from the pinned Comprehensive Rules:\n{}",
        unknown.join("\n")
    );
}

#[test]
fn cr_citations_read_lists_ranges_and_wrapped_comments() {
    // Built at run time so the guard does not read its own examples.
    let source = [
        "(@ 602.2i, 605.3b), @ 601.2a–i and @ 704.5g-h.",
        "/// the draw step (@",
        "/// 500.11), @ 605; @ 603.2, a trigger / @ 613.7e/f",
        "@ 605.1a, i.e. a mana ability; @ 605.1b, e.g. one that triggers.",
    ]
    .join("\n")
    .replace('@', "CR");
    let cited: Vec<String> = citations(&source)
        .into_iter()
        .map(|(line, rule)| format!("{line}:{rule}"))
        .collect();
    assert_eq!(
        cited,
        [
            "1:602.2i", "1:605.3b", "1:601.2a", "1:601.2i", "1:704.5g", "1:704.5h", "2:500.11",
            "3:605", "3:603.2", "3:613.7e", "3:613.7f", "4:605.1a", "4:605.1b",
        ]
    );
}

#[test]
fn cr_citations_reject_a_rule_that_moved() {
    let known = pinned_rules();
    assert!(known.contains("713.5c") && known.contains("605"));
    assert!(!known.contains("712.8e"));
}
