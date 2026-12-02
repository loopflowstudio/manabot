use std::{
    cell::OnceCell,
    collections::HashMap,
    ffi::OsStr,
    fs,
    path::{Path, PathBuf},
};

use serde::Deserialize;
use syn::{Attribute, Expr, Item, Lit, Meta};

const LEDGER: &str = include_str!("../fixtures/cr_examples.jsonl");
const RULES_EDITION: &str = "2026-11-06";
const EXAMPLE_COUNT: usize = 278;

// Add a section here when every example in it has been reviewed.
const REVIEWED: &[u16] = &[
    101, 106, 107, 110, 111, 112, 113, 115, 118, 120, 123, 400, 500, 508, 509, 510, 601, 602, 603,
    605, 606, 607, 608, 704,
];

#[derive(Deserialize)]
struct Example {
    rule: String,
    n: u16,
    summary: String,
    #[serde(flatten)]
    status: Status,
}

#[derive(Deserialize)]
#[serde(tag = "status", rename_all = "kebab-case", deny_unknown_fields)]
enum Status {
    Tested { test: String },
    Bug { test: String },
    Needs { needs: Vec<String> },
    OutOfScope { reason: String },
    Unreviewed,
}

/// Subrule numbers are numeric, so for example 107.4e sorts before 107.11.
fn rule_number(rule: &str) -> Option<(u16, u16, Option<u8>)> {
    let (section, subrule) = rule.split_once('.')?;
    let digits = subrule.trim_end_matches(|c: char| c.is_ascii_lowercase());
    let suffix = &subrule[digits.len()..];
    let section: u16 = section.parse().ok()?;
    let number: u16 = digits.parse().ok()?;
    (section >= 100
        && number > 0
        && suffix.len() <= 1
        && format!("{section}.{number}{suffix}") == rule)
        .then_some((section, number, suffix.bytes().next()))
}

fn module_source(path: &Path) -> syn::File {
    let source =
        fs::read_to_string(path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    syn::parse_file(&source).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

fn text_attribute(attr: &Attribute) -> Option<String> {
    let Meta::NameValue(value) = &attr.meta else {
        return None;
    };
    let Expr::Lit(value) = &value.value else {
        return None;
    };
    match &value.lit {
        Lit::Str(text) => Some(text.value()),
        _ => None,
    }
}

fn is_bug_reason(reason: &str) -> bool {
    reason
        .strip_prefix("MTG-")
        .and_then(|rest| rest.split_once(':'))
        .is_some_and(|(id, detail)| {
            !id.is_empty() && id.bytes().all(|c| c.is_ascii_digit()) && !detail.trim().is_empty()
        })
}

fn unconditional(attrs: &[Attribute]) -> bool {
    attrs
        .iter()
        .all(|attr| !attr.path().is_ident("cfg") && !attr.path().is_ident("cfg_attr"))
}

struct TestModule {
    path: PathBuf,
    source: OnceCell<syn::File>,
}

/// The ledger uses stable suite names even when card sets move between test roots.
fn registered_modules() -> HashMap<String, TestModule> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut modules = HashMap::new();
    let mut register = |suite: &str, root: &Path| {
        for item in module_source(root).items {
            let Item::Mod(module) = item else { continue };
            if module.content.is_some() || !unconditional(&module.attrs) {
                continue;
            }
            let name = module.ident;
            let file = format!("{name}.rs");
            let path = module
                .attrs
                .iter()
                .find(|attr| attr.path().is_ident("path"));
            let relative = match (suite, path) {
                ("rules", None) => file,
                ("cards", Some(attr)) if text_attribute(attr) == Some(format!("cards/{file}")) => {
                    format!("cards/{file}")
                }
                _ => continue,
            };
            modules.insert(
                format!("{suite}::{name}"),
                TestModule {
                    path: root.with_file_name(relative),
                    source: OnceCell::new(),
                },
            );
        }
    };
    register("rules", &manifest.join("tests/rules/mod.rs"));
    for entry in fs::read_dir(manifest.join("cards/tests")).unwrap() {
        let root = entry.unwrap().path();
        if root.extension() == Some(OsStr::new("rs")) && root.is_file() {
            register("cards", &root);
        }
    }
    modules
}

fn referenced_test(
    path: &str,
    bug: bool,
    modules: &HashMap<String, TestModule>,
) -> Result<(), String> {
    let (module, function) = path
        .rsplit_once("::")
        .ok_or_else(|| format!("invalid test path {path}"))?;
    let module = modules
        .get(module)
        .ok_or_else(|| format!("unregistered test module in {path}"))?;
    let source = module.source.get_or_init(|| module_source(&module.path));
    let Some(attrs) = source.items.iter().find_map(|item| match item {
        Item::Fn(item) if item.sig.ident == function => Some(&item.attrs),
        _ => None,
    }) else {
        return Err(format!("missing test {path}"));
    };
    if !attrs.iter().any(|attr| attr.path().is_ident("test")) || !unconditional(attrs) {
        return Err(format!("{path} must be an unconditional #[test]"));
    }
    let ignore = attrs.iter().find(|attr| attr.path().is_ident("ignore"));
    match (bug, ignore) {
        (false, None) => Ok(()),
        (true, Some(attr)) if text_attribute(attr).is_some_and(|reason| is_bug_reason(&reason)) => {
            Ok(())
        }
        (false, Some(_)) => Err(format!("tested row refers to ignored test {path}")),
        (true, None) => Err(format!(
            "{path} is no longer ignored; change this row to `tested`"
        )),
        (true, Some(_)) => Err(format!(
            "{path} needs #[ignore = \"MTG-<number>: <reason>\"]"
        )),
    }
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

        let summary = example.summary.trim();
        assert!(
            !summary.is_empty() && !summary.starts_with("Example:") && !summary.contains('\n'),
            "{label}: supply a one-line paraphrase"
        );
        match example.status {
            Status::Tested { ref test } | Status::Bug { ref test } => {
                referenced_test(test, matches!(example.status, Status::Bug { .. }), &modules)
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
            }
            Status::Needs { needs } => {
                let slug = |value: &String| {
                    value.split('-').all(|part| {
                        !part.is_empty()
                            && part
                                .bytes()
                                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
                    })
                };
                assert!(
                    !needs.is_empty() && needs.iter().all(slug),
                    "{label}: expected one or more mechanic slugs"
                );
            }
            Status::OutOfScope { reason } => {
                assert!(!reason.trim().is_empty(), "{label}: missing scope reason");
            }
            Status::Unreviewed => {
                assert!(
                    !REVIEWED.contains(&rule.0),
                    "{label}: example in a reviewed section is unreviewed"
                );
            }
        }
    }
}
