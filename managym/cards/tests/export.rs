//! Temporary migration harness: write `data/*.json` from the Rust catalog and
//! prove that reading it back gives the same definitions.
//!
//! `MANAGYM_CARDS_EXPORT=write cargo test -p managym-cards --test export`
//! rewrites the files; without it the test fails if they are stale.

use std::{collections::BTreeMap, fmt::Debug, path::PathBuf, process::Command};

use managym::cards::content_pack::ContentPack;
use managym_state::{
    authoring::{Authored, Authoring, Definition, Json},
    card::{
        CardDefinition, EmblemDefinition, MeldResultDefinition, ObjectDefinition, TokenDefinition,
    },
    catalog_bin::{CatalogBin, Reader},
};

/// `ContentPack::default().content_digest()` over the Rust-authored catalog.
const CONTENT_DIGEST: &str = "b93983167ae7c1e7fca4bfafb19de862b2d6d4eec0de5bd9687ccca32e5e651c";

type Notes = BTreeMap<String, Vec<String>>;

fn notes() -> Notes {
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/export_notes.py");
    let out = Command::new("python3")
        .arg(script)
        .output()
        .expect("python3");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("notes are JSON")
}

/// The wire digests of a row's definitions: its front, and its back face.
fn card_digests(card: &CardDefinition) -> Vec<blake3::Hash> {
    std::iter::once(ObjectDefinition::card(card))
        .chain(
            card.back_face
                .as_deref()
                .map(|face| ObjectDefinition::face(face.clone())),
        )
        .map(|definition| digest(&definition))
        .collect()
}

fn digest(value: &impl serde::Serialize) -> blake3::Hash {
    blake3::hash(&serde_json::to_vec(value).expect("definitions serialize"))
}

/// Write or check one data file, then read it back through the whole build
/// path: text, definition, validation, blob, definition.
fn export<T>(
    file: &str,
    rows: &[(&str, T)],
    notes: &mut Notes,
    digests: impl Fn(&T) -> Vec<blake3::Hash>,
) where
    T: Definition + CatalogBin + Clone + PartialEq + Debug,
{
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("data")
        .join(file);
    let written: Vec<Json> = rows
        .iter()
        .map(|(note_key, definition)| {
            Authored {
                notes: notes.remove(*note_key).unwrap_or_default(),
                definition: definition.clone(),
            }
            .to_json()
        })
        .collect();
    let text = Json::Array(written).pretty();
    if std::env::var("MANAGYM_CARDS_EXPORT").as_deref() == Ok("write") {
        std::fs::create_dir_all(path.parent().expect("data directory")).expect("create data");
        std::fs::write(&path, &text).expect("write data file");
    }
    let stored = std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{file}: {error}"));
    assert_eq!(stored, text, "{file} is stale");

    let read =
        Vec::<Authored<T>>::from_str(&stored).unwrap_or_else(|error| panic!("{file}: {error}"));
    assert_eq!(read.len(), rows.len(), "{file}");
    let mut blob = Vec::new();
    read.len().encode(&mut blob);
    for (row, (name, original)) in read.iter().zip(rows) {
        let definition = &row.definition;
        definition
            .validate()
            .unwrap_or_else(|error| panic!("{file}: {name}: {error}"));
        assert_eq!(definition, original, "{file}: {name} from JSON");
        definition.encode(&mut blob);
    }
    println!(
        "{file}: {} text bytes, {} blob bytes",
        stored.len(),
        blob.len()
    );
    let decoded: Vec<T> = Reader::new(blob.leak()).rows();
    for (definition, (name, original)) in decoded.iter().zip(rows) {
        assert_eq!(definition, original, "{file}: {name} from the blob");
        assert_eq!(digests(definition), digests(original), "{file}: {name}");
    }
    assert_eq!(decoded.len(), rows.len(), "{file}");
}

#[test]
fn data_files_hold_the_rust_catalog() {
    let mut notes = notes();

    let mut sets: BTreeMap<&str, Vec<(&str, CardDefinition)>> = BTreeMap::new();
    for card in managym_cards::catalog() {
        let (set, _) = card.key.split_once('.').expect("a set prefix");
        sets.entry(set).or_default().push((card.key, card.clone()));
    }
    for (set, cards) in &sets {
        export(&format!("{set}.json"), cards, &mut notes, card_digests);
    }

    let tokens: Vec<_> = managym_cards::token_catalog()
        .iter()
        .map(|token| (token.key, token.clone()))
        .collect();
    export(
        "tokens.json",
        &tokens,
        &mut notes,
        |token: &TokenDefinition| vec![digest(&ObjectDefinition::token(token))],
    );

    let emblems: Vec<_> = managym_cards::emblem_catalog()
        .iter()
        .map(|emblem| (emblem.key, emblem.clone()))
        .collect();
    export(
        "emblems.json",
        &emblems,
        &mut notes,
        |emblem: &EmblemDefinition| vec![digest(&emblem.printed)],
    );

    // The note scanner knows the meld results by their function names.
    let meld: Vec<_> = ["chittering_host", "ragnarok"]
        .into_iter()
        .zip((managym_cards::managym_card_sets().meld_results)())
        .collect();
    export(
        "meld_results.json",
        &meld,
        &mut notes,
        |result: &MeldResultDefinition| vec![digest(&result.printed)],
    );

    assert!(notes.is_empty(), "notes without a row: {:?}", notes.keys());
    let counts = (
        sets.values().map(Vec::len).sum::<usize>(),
        tokens.len(),
        emblems.len(),
        meld.len(),
    );
    assert_eq!(counts, (3272, 145, 7, 2));
    assert_eq!(ContentPack::default().content_digest(), CONTENT_DIGEST);
}
