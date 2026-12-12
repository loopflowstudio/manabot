use std::{
    cell::OnceCell,
    collections::HashMap,
    ffi::OsStr,
    fs,
    path::{Path, PathBuf},
};

use serde::Deserialize;
use syn::{Attribute, Expr, Item, Lit, Meta};

pub(super) fn read_shards(
    directory: &str,
    suffix: &'static str,
) -> impl Iterator<Item = (String, PathBuf, String)> {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(directory);
    let mut paths: Vec<_> = fs::read_dir(&directory)
        .unwrap_or_else(|error| panic!("{}: {error}", directory.display()))
        .map(|entry| entry.expect("rulings directory entry").path())
        .collect();
    paths.sort();
    paths.into_iter().filter_map(move |path| {
        let name = path.file_name()?.to_str()?;
        let set = name.strip_suffix(suffix)?.to_owned();
        let text =
            fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        Some((set, path, text))
    })
}

#[derive(Deserialize)]
#[serde(tag = "status", rename_all = "kebab-case", deny_unknown_fields)]
pub(super) enum Status {
    Tested { test: String },
    Needs { needs: Vec<String> },
    OutOfScope { reason: String },
}

/// Subrule numbers are numeric, so for example 107.4e sorts before 107.11.
pub(super) fn rule_number(rule: &str) -> Option<(u16, u16, Option<u8>)> {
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
    reason.split_once(':').is_some_and(|(id, detail)| {
        !detail.trim().is_empty()
            && if let Some(number) = id.strip_prefix("MTG-") {
                !number.is_empty() && number.bytes().all(|c| c.is_ascii_digit())
            } else {
                id.len() == 6 && id.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
            }
    })
}

fn unconditional(attrs: &[Attribute]) -> bool {
    attrs
        .iter()
        .all(|attr| !attr.path().is_ident("cfg") && !attr.path().is_ident("cfg_attr"))
}

pub(super) struct TestModule {
    path: PathBuf,
    source: OnceCell<syn::File>,
}

/// The ledger uses stable suite names even when card sets move between test roots.
pub(super) fn registered_modules() -> HashMap<String, TestModule> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut modules = HashMap::new();
    let mut register = |suite: &str, root: &Path| {
        for item in module_source(root).items {
            let Item::Mod(module) = item else { continue };
            if module.content.is_some() || !unconditional(&module.attrs) {
                continue;
            }
            let name = module.ident.to_string();
            // Rust modules cannot start with a digit: set `5dn` mounts as `_5dn`.
            let stem = match name.strip_prefix('_') {
                Some(rest) if rest.starts_with(|c: char| c.is_ascii_digit()) => rest,
                _ => name.as_str(),
            };
            let file = format!("{stem}.rs");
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
                format!("{suite}::{stem}"),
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

fn referenced_test(path: &str, modules: &HashMap<String, TestModule>) -> Result<bool, String> {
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
    match ignore {
        None => Ok(false),
        Some(attr) if text_attribute(attr).is_some_and(|reason| is_bug_reason(&reason)) => Ok(true),
        Some(_) => Err(format!(
            "{path} needs #[ignore = \"MTG-<number>: <reason>\"] or #[ignore = \"<6-hex-id>: <reason>\"]"
        )),
    }
}

pub(super) fn valid_publication_date(value: &str, earliest_year: u16) -> bool {
    let [year, month, day]: [&str; 3] = match value.split('-').collect::<Vec<_>>().try_into() {
        Ok(parts) => parts,
        Err(_) => return false,
    };
    if year.len() != 4
        || month.len() != 2
        || day.len() != 2
        || ![year, month, day]
            .iter()
            .all(|part| part.bytes().all(|c| c.is_ascii_digit()))
    {
        return false;
    }
    let year: u16 = year.parse().unwrap();
    let month: u8 = month.parse().unwrap();
    let day: u8 = day.parse().unwrap();
    let days = match month {
        2 => {
            28 + u8::from(
                year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400)),
            )
        }
        4 | 6 | 9 | 11 => 30,
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        _ => return false,
    };
    year >= earliest_year && (1..=days).contains(&day)
}

pub(super) fn valid_summary(summary: &str) -> bool {
    let summary = summary.trim();
    !summary.is_empty() && !summary.starts_with("Example:") && !summary.contains('\n')
}

pub(super) fn slug_part(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
}

pub(super) fn valid_slug(value: &str) -> bool {
    value.split('-').all(slug_part)
}

impl Status {
    /// A valid status returns true only for a test ignored with a bug reference.
    pub(super) fn validate(&self, modules: &HashMap<String, TestModule>) -> Result<bool, String> {
        match self {
            Self::Tested { test } => referenced_test(test, modules),
            Self::Needs { needs } => {
                if needs.is_empty() || !needs.iter().all(|need| valid_slug(need)) {
                    return Err("expected one or more mechanic slugs".into());
                }
                Ok(false)
            }
            Self::OutOfScope { reason } if reason.trim().is_empty() => {
                Err("missing scope reason".into())
            }
            Self::OutOfScope { .. } => Ok(false),
        }
    }
}
