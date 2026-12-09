//! The data files are in the writer's canonical form: explicit defaults, key
//! order and row order cannot drift under hand edits.

use std::{fs, path::PathBuf};

use managym_cards::{catalog, token_catalog};
use managym_state::{
    authoring::{Authored, Authoring, Definition, Json},
    card::{
        CardDefinition, EmblemDefinition, MeldResultDefinition, PrintedCharacteristics,
        TokenDefinition,
    },
};

/// The canonical text of one data file; `key` orders the rows when given.
fn canonical<T: Definition>(file: &str, text: &str, key: Option<fn(&T) -> &str>) -> String {
    let mut rows =
        Vec::<Authored<T>>::from_str(text).unwrap_or_else(|error| panic!("{file}: {error}"));
    if let Some(key) = key {
        rows.sort_by(|a, b| key(&a.definition).cmp(key(&b.definition)));
    }
    Json::Array(rows.iter().map(Authoring::to_json).collect()).pretty()
}

#[test]
fn data_files_are_canonical() {
    let write = std::env::var("MANAGYM_CARDS_FORMAT").as_deref() == Ok("write");
    let data = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data");
    let mut stale = Vec::new();
    for entry in fs::read_dir(data).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|extension| extension != "json") {
            continue;
        }
        let file = path.file_name().unwrap().to_str().unwrap();
        let text = fs::read_to_string(&path).unwrap();
        let formatted = match file {
            "tokens.json" => canonical::<TokenDefinition>(file, &text, Some(|token| token.key)),
            // Emblem and meld result order is part of the catalog.
            "emblems.json" => canonical::<EmblemDefinition>(file, &text, None),
            "meld_results.json" => canonical::<MeldResultDefinition>(file, &text, None),
            _ => canonical::<CardDefinition>(file, &text, Some(|card| card.key)),
        };
        if formatted == text {
            continue;
        }
        if write {
            fs::write(&path, formatted).unwrap();
        } else {
            stale.push(file.to_owned());
        }
    }
    stale.sort();
    assert!(
        stale.is_empty(),
        "run MANAGYM_CARDS_FORMAT=write cargo test -p managym-cards --test catalog: {stale:?}"
    );
}

/// JSON rows cannot share a face, so the copies are held equal here.
#[test]
fn copied_faces_match_their_cards() {
    let card = |key: &str| -> &PrintedCharacteristics {
        &catalog()
            .iter()
            .find(|card| card.key == key)
            .unwrap_or_else(|| panic!("{key}"))
            .printed
    };
    let inset = |key: &str| card(key).inset.as_ref().expect(key).characteristics();
    assert_eq!(
        &**inset("sos.blazing_firesinger"),
        card("mrd.seething_song")
    );
    assert_eq!(
        &**inset("sos.emeritus_of_conflict"),
        card("lea.lightning_bolt")
    );
    assert_eq!(
        &**inset("sos.emeritus_of_truce"),
        card("lea.swords_to_plowshares")
    );
    let token = token_catalog()
        .iter()
        .find(|token| token.key == "token.tarmogoyf")
        .expect("the Tarmogoyf token");
    assert_eq!(&token.printed, card("fut.tarmogoyf"));
}
