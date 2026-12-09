//! The data files are in the writer's canonical form: explicit defaults, key
//! order and row order cannot drift under hand edits.

use std::{fs, path::PathBuf};

use managym_cards::{catalog, token_catalog};
use managym_state::{
    ability::{
        Ability, Condition, Effect, EffectValue, ObjectSelector, PaymentCost, TargetSpec,
        TriggerCondition,
    },
    authoring::{Authored, Authoring, Definition, Json, Path as JsonPath},
    card::{
        ActivatedAbilityDefinition, CardDefinition, EmblemDefinition, EntryCopyScope,
        MeldResultDefinition, PrintedCharacteristics, ReplacementEffect, StaticAbility,
        TokenDefinition,
    },
    cost_modification::CostSubject,
    mana::{ManaRestriction, SpendEffect},
    permission::PlayScope,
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
        let file = path.file_name().unwrap().to_str().unwrap();
        if !file.ends_with(".json") || file.starts_with('.') {
            continue;
        }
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

fn read<T: Authoring>(value: &Json) -> Result<(), String> {
    T::from_json(value.clone(), &mut JsonPath::default())
        .map(drop)
        .map_err(|error| format!("{}: {error}", std::any::type_name::<T>()))
}

type Read = fn(&Json) -> Result<(), String>;

/// The tag key a value holds names its type.
const TAGGED: [(&str, Read); 11] = [
    ("effect", read::<Effect>),
    ("select", read::<ObjectSelector>),
    ("when", read::<TriggerCondition>),
    ("if", read::<Condition>),
    ("value", read::<EffectValue>),
    ("cost", read::<PaymentCost>),
    ("replace", read::<ReplacementEffect>),
    ("static", read::<StaticAbility>),
    ("subject", read::<CostSubject>),
    ("spend", read::<SpendEffect>),
    ("scope", read::<PlayScope>),
];

/// What an untagged documented value may be.
const UNTAGGED: [Read; 10] = [
    read::<PrintedCharacteristics>,
    read::<TargetSpec>,
    read::<ActivatedAbilityDefinition>,
    read::<Ability>,
    read::<StaticAbility>,
    read::<TriggerCondition>,
    read::<EntryCopyScope>,
    read::<ManaRestriction>,
    read::<ObjectSelector>,
    read::<EffectValue>,
];

fn check_documented(value: &Json) -> Result<(), String> {
    if let Json::Object(entries) = value {
        let has = |name: &str| entries.iter().any(|(key, _)| key == name);
        if has("key") {
            return read::<CardDefinition>(value);
        }
        if let Some((_, read)) = TAGGED.iter().find(|(tag, _)| has(tag)) {
            return read(value);
        }
    }
    let mut errors = Vec::new();
    for read in UNTAGGED {
        match read(value) {
            Ok(()) => return Ok(()),
            Err(error) => errors.push(error),
        }
    }
    Err(errors.join("\n  "))
}

/// Every JSON value in the authoring reference reads as the engine's types.
#[test]
fn engine_doc_json_snippets_parse() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/engine.md");
    let doc = fs::read_to_string(&path).expect("docs/engine.md");
    let mut lines = doc.lines().enumerate();
    assert!(
        lines.any(|(_, line)| line == "## Cards as programs"),
        "docs/engine.md has no \"Cards as programs\" section"
    );

    let mut failures = Vec::new();
    let mut values = 0;
    while let Some((start, line)) = lines.next() {
        if line.starts_with("## ") {
            break;
        }
        let Some(language) = line.trim_start().strip_prefix("```") else {
            continue;
        };
        let mut block = String::new();
        for (_, line) in lines.by_ref() {
            if line.trim_start().starts_with("```") {
                break;
            }
            // A blanked comment keeps later values on their doc lines.
            if !line.trim_start().starts_with("//") {
                block.push_str(line);
            }
            block.push('\n');
        }
        if !matches!(language, "json" | "jsonc") {
            continue;
        }
        let mut stream = serde_json::Deserializer::from_str(&block).into_iter::<Json>();
        loop {
            let rest = &block[stream.byte_offset()..];
            let skipped = &block[..block.len() - rest.trim_start().len()];
            // The fence is doc line `start + 1`.
            let at = start + 2 + skipped.matches('\n').count();
            let Some(value) = stream.next() else {
                break;
            };
            match value {
                Ok(value) => {
                    values += 1;
                    if let Err(error) = check_documented(&value) {
                        failures.push(format!("docs/engine.md:{at}: {error}"));
                    }
                }
                Err(error) => {
                    failures.push(format!("docs/engine.md:{at}: {error}"));
                    break;
                }
            }
        }
    }
    assert!(values > 0, "no JSON values in the authoring reference");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
