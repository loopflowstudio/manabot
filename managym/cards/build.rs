//! Compile `data/*.json`, the authoring form of every definition, into the
//! blobs the crate embeds. A bad row fails the build, naming its file, key and
//! JSON path.

use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    path::PathBuf,
};

use managym_state::{
    authoring::{Authored, Authoring, Definition, Json, Path},
    card::{
        CardDefinition, EmblemDefinition, MeldResultDefinition, PrintedCharacteristics,
        TokenDefinition,
    },
    catalog_bin::CatalogBin,
};

/// The data files that are not a set of cards.
const TOKENS: &str = "tokens.json";
const EMBLEMS: &str = "emblems.json";
const MELD_RESULTS: &str = "meld_results.json";

fn main() {
    println!("cargo:rerun-if-changed=data");
    let data = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("cargo")).join("data");
    let mut files: Vec<String> = fs::read_dir(&data)
        .unwrap_or_else(|error| panic!("{}: {error}", data.display()))
        .map(|entry| entry.expect("data entry").file_name())
        .map(|name| name.into_string().expect("a UTF-8 file name"))
        // Editors leave hidden `.#lea.json` lock links beside open files.
        .filter(|name| name.ends_with(".json") && !name.starts_with('.'))
        .collect();
    files.sort();
    let text = |file: &str| {
        fs::read_to_string(data.join(file)).unwrap_or_else(|error| panic!("{file}: {error}"))
    };

    // Card and meld result names share the naming vocabulary (CR 201.4).
    let mut names = Names::default();
    let mut cards = BTreeMap::new();
    for file in &files {
        if [TOKENS, EMBLEMS, MELD_RESULTS].contains(&file.as_str()) {
            continue;
        }
        let prefix = format!("{}.", file.trim_end_matches(".json"));
        for card in rows::<CardDefinition>(file, &text(file)) {
            let key = card.key;
            assert!(
                key.starts_with(&prefix),
                "{file}: {key}: key must start with \"{prefix}\""
            );
            names.claim(file, key, &card.printed);
            assert!(
                cards.insert(key, card).is_none(),
                "{file}: {key}: duplicate key"
            );
        }
    }

    let mut tokens = BTreeMap::new();
    for token in rows::<TokenDefinition>(TOKENS, &text(TOKENS)) {
        let key = token.key;
        assert!(
            tokens.insert(key, token).is_none(),
            "{TOKENS}: {key}: duplicate key"
        );
    }

    let emblems = rows::<EmblemDefinition>(EMBLEMS, &text(EMBLEMS));
    unique(EMBLEMS, emblems.iter().map(|emblem| emblem.key));
    let meld_results = rows::<MeldResultDefinition>(MELD_RESULTS, &text(MELD_RESULTS));
    for result in &meld_results {
        names.claim(MELD_RESULTS, result.key, &result.printed);
    }

    let out = PathBuf::from(env::var_os("OUT_DIR").expect("cargo"));
    let write = |name: &str, blob: Vec<u8>| {
        fs::write(out.join(name), blob).unwrap_or_else(|error| panic!("{name}: {error}"));
    };
    write("cards.bin", blob(cards.values()));
    write("tokens.bin", blob(tokens.values()));
    write("emblems.bin", blob(emblems.iter()));
    write("meld_results.bin", blob(meld_results.iter()));
}

/// Every row of one data file, read strictly and validated.
fn rows<T: Definition>(file: &str, text: &str) -> Vec<T> {
    let rows = match Json::parse(text) {
        Ok(Json::Array(rows)) => rows,
        Ok(_) => panic!("{file}: expected an array of rows"),
        Err(error) => panic!("{file}: {error}"),
    };
    rows.into_iter()
        .enumerate()
        .map(|(index, row)| {
            let name = match &row {
                Json::Object(entries) => entries.iter().find_map(|entry| match entry {
                    (field, Json::Str(key)) if field == "key" => Some(key.clone()),
                    _ => None,
                }),
                _ => None,
            }
            .unwrap_or_else(|| format!("[{index}]"));
            let row = Authored::<T>::from_json(row, &mut Path::default())
                .unwrap_or_else(|error| panic!("{file}: {name}: {error}"));
            row.definition
                .validate()
                .unwrap_or_else(|error| panic!("{file}: {name}: {error}"));
            row.definition
        })
        .collect()
}

#[derive(Default)]
struct Names(BTreeSet<String>);

impl Names {
    fn claim(&mut self, file: &str, key: &str, printed: &PrintedCharacteristics) {
        assert!(
            self.0.insert(printed.name.clone()),
            "{file}: {key}: duplicate name \"{}\"",
            printed.name
        );
    }
}

fn unique<'a>(file: &str, keys: impl Iterator<Item = &'a str>) {
    let mut seen = BTreeSet::new();
    for key in keys {
        assert!(seen.insert(key), "{file}: {key}: duplicate key");
    }
}

/// A row count followed by the rows, as `Reader::rows` reads it.
fn blob<'a, T: CatalogBin + 'a>(rows: impl ExactSizeIterator<Item = &'a T>) -> Vec<u8> {
    let mut out = Vec::new();
    rows.len().encode(&mut out);
    for row in rows {
        row.encode(&mut out);
    }
    out
}
