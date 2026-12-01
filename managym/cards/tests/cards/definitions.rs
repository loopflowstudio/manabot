//! Definition checks that the type system leaves open: a resolution-only
//! `Condition` (one that reads the resolving spell or ability) appears only
//! as the condition of an `Effect::If`, never in a static, an `ActiveIf` or an
//! intervening-if clause, where no resolution exists to ask. A source
//! question (one that reads the ability's source permanent) may also be an
//! intervening-if, a state trigger's condition or the "as long as" of a
//! static the source projects on itself (a type grant, a land-type
//! overwrite), never a scoped static's
//! condition or an `ActiveIf`.

use std::{
    collections::BTreeMap,
    ffi::OsStr,
    fs,
    path::{Path, PathBuf},
};

use managym::state::{
    ability::{Ability, Actor, Condition, Effect, TriggerCondition, TurnStep},
    card::{CardType, PrintedCharacteristics, StaticAbility, StaticScope, StaticTypeGrant},
    effect::Modification,
    permanent::CounterKind,
    predicate::CardPredicate,
    subtype::subtype_category,
};
use managym_cards::{catalog, emblem_catalog, token_catalog};
use serde_json::Value;

fn directory_paths(dir: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<_> = fs::read_dir(dir)
        .unwrap_or_else(|error| panic!("read {}: {error}", dir.display()))
        .map(|entry| entry.unwrap().path())
        .collect();
    paths.sort();
    paths
}

fn rust_files(dir: &Path) -> impl Iterator<Item = PathBuf> {
    directory_paths(dir)
        .into_iter()
        .filter(|path| path.is_file() && path.extension() == Some(OsStr::new("rs")))
}

fn has_line(source: &str, line: &str) -> bool {
    source.lines().any(|candidate| candidate.trim() == line)
}

#[test]
fn every_set_file_is_registered_and_every_card_test_file_is_mounted() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let catalog = fs::read_to_string(root.join("src/lib.rs")).unwrap();
    let set_crates: Vec<_> = directory_paths(&root.join("sets"))
        .into_iter()
        .filter(|path| path.is_dir())
        .map(|path| (path.file_name().unwrap().to_str().unwrap().to_owned(), path))
        .filter(|(name, _)| has_line(&catalog, &format!("managym_cards_{name}::cards,")))
        .map(|(name, path)| (name, fs::read_to_string(path.join("src/lib.rs")).unwrap()))
        .collect();

    // Follow both calls: a mounted module can still be missing from its
    // crate's collection, and a crate can be missing from the catalog.
    let mut set_owners = BTreeMap::new();
    for path in rust_files(&root.join("src")) {
        let set = path.file_stem().unwrap().to_str().unwrap();
        if matches!(set, "lib" | "printings" | "tokens" | "emblems") {
            continue;
        }
        let mount = format!(r#"#[path = "../../../src/{set}.rs"]"#);
        let mut owners = set_crates
            .iter()
            .filter(|(_, source)| {
                has_line(source, &mount)
                    && (has_line(source, &format!("{set}::cards(),"))
                        || has_line(source, &format!("{set}::cards()")))
            })
            .map(|(name, _)| name.as_str());
        let owner = owners
            .next()
            .unwrap_or_else(|| panic!("src/{set}.rs is missing from the catalog"));
        if let Some(other) = owners.next() {
            panic!("src/{set}.rs is registered by both sets/{owner} and sets/{other}");
        }
        set_owners.insert(set.to_owned(), owner);
    }

    let test_roots: Vec<_> = rust_files(&root.join("tests"))
        .map(|path| {
            let name = path.file_stem().unwrap().to_str().unwrap().to_owned();
            (name, fs::read_to_string(path).unwrap())
        })
        .collect();
    for path in rust_files(&root.join("tests/cards")) {
        let file = path.file_name().unwrap().to_str().unwrap();
        let set = path.file_stem().unwrap().to_str().unwrap();
        let expected_root = match set {
            "definitions" | "scryfall" => "catalog",
            "observability" => "observability",
            _ => set_owners
                .get(set)
                .copied()
                .unwrap_or_else(|| panic!("tests/cards/{file} has no matching set file")),
        };
        let mount = format!(r#"#[path = "cards/{file}"]"#);
        let mounted_roots: Vec<_> = test_roots
            .iter()
            .filter(|(_, source)| has_line(source, &mount))
            .map(|(name, _)| name.as_str())
            .collect();
        assert_eq!(
            mounted_roots,
            [expected_root],
            "tests/cards/{file} must be mounted exactly once by tests/{expected_root}.rs"
        );
    }
}

/// Where a condition sits: an `Effect::If` condition may ask anything; an
/// intervening-if and a source-projected static's "as long as" may also ask
/// about the source.
#[derive(Clone, Copy, PartialEq)]
enum Place {
    Elsewhere,
    InterveningIf,
    SourceStatic,
    IfCondition,
}

/// Paths (JSON pointers) of resolution-only conditions outside an
/// `Effect::If` condition, and of source questions outside an `Effect::If`
/// condition, an intervening-if clause or a type grant's / land-type
/// overwrite's / P/T buff's / battlefield keyword grant's own condition
/// (layers ask those of the source).
fn misplaced_resolution_conditions(definition: &PrintedCharacteristics) -> Vec<String> {
    let value = serde_json::to_value(definition).expect("definitions serialize");
    let mut found = Vec::new();
    walk(&value, String::new(), Place::Elsewhere, &mut found);
    found
}

fn walk(value: &Value, path: String, place: Place, found: &mut Vec<String>) {
    let source_allowed = place != Place::Elsewhere;
    match value {
        Value::String(name) if name == "TargetDealtDamageThisTurn" => {
            if place != Place::IfCondition {
                found.push(path);
            }
        }
        Value::String(name)
            if matches!(name.as_str(), "Kicked" | "SourceTapped") && !source_allowed =>
        {
            found.push(path)
        }
        Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                walk(item, format!("{path}/{index}"), place, found);
            }
        }
        Value::Object(fields) => {
            for (key, field) in fields {
                let child = format!("{path}/{key}");
                let misplaced = match key.as_str() {
                    "TargetMatches" => place != Place::IfCondition,
                    "SourceCountersAtLeast" | "namesake" => !source_allowed,
                    _ => false,
                };
                if misplaced {
                    found.push(child.clone());
                }
                match (key.as_str(), field) {
                    ("If", Value::Object(branch)) => {
                        for (part, inner) in branch {
                            let place = if part == "condition" {
                                Place::IfCondition
                            } else {
                                place
                            };
                            walk(inner, format!("{child}/{part}"), place, found);
                        }
                    }
                    ("EntersWithCounters", Value::Object(entry)) => {
                        if let Some(condition) = entry.get("condition") {
                            walk(
                                condition,
                                format!("{child}/condition"),
                                Place::SourceStatic,
                                found,
                            );
                        }
                    }
                    ("intervening_if", _) => walk(field, child, Place::InterveningIf, found),
                    // A state trigger (CR 603.8) asks its condition of its source.
                    ("State", _) => walk(field, child, Place::SourceStatic, found),
                    (
                        "TypeGrant" | "SetsLandType" | "KeywordGrant" | "Continuous",
                        Value::Object(ability),
                    ) => {
                        // Layers ask a battlefield grant's condition of its
                        // source; a grant to spells has no source permanent.
                        let to_spells = matches!(key.as_str(), "KeywordGrant" | "Continuous")
                            && ability
                                .get("scope")
                                .and_then(Value::as_object)
                                .is_some_and(|scope| scope.contains_key("SpellsYouControl"));
                        for (part, inner) in ability {
                            let place = if part == "condition" && !to_spells {
                                Place::SourceStatic
                            } else {
                                place
                            };
                            walk(inner, format!("{child}/{part}"), place, found);
                        }
                    }
                    _ => walk(field, child, place, found),
                }
            }
        }
        _ => {}
    }
}

/// The printed characteristics of every card face, token and emblem.
fn authored_definitions() -> impl Iterator<Item = &'static PrintedCharacteristics> {
    catalog()
        .iter()
        .flat_map(|card| std::iter::once(&card.printed).chain(card.back_face.as_deref()))
        .chain(token_catalog().iter().map(|token| &token.printed))
        .chain(emblem_catalog().iter().map(|emblem| &emblem.printed))
}

#[test]
fn resolution_only_conditions_appear_only_in_effect_if() {
    for definition in authored_definitions() {
        let misplaced = misplaced_resolution_conditions(definition);
        assert!(misplaced.is_empty(), "{}: {misplaced:?}", definition.name);
    }
}

#[test]
fn the_check_rejects_a_resolution_only_intervening_if_and_active_if() {
    let allowed = PrintedCharacteristics {
        name: "Witness".into(),
        spell_effects: vec![Effect::If {
            condition: Condition::AnyOf(vec![
                Condition::Kicked,
                Condition::TargetMatches(CardPredicate::creature()),
            ]),
            then: vec![Effect::discard()],
            otherwise: vec![],
        }],
        ..Default::default()
    };
    assert!(misplaced_resolution_conditions(&allowed).is_empty());

    let intervening = PrintedCharacteristics {
        name: "Witness".into(),
        abilities: vec![Ability::Triggered {
            condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
            intervening_if: Some(Condition::TargetDealtDamageThisTurn),
            effects: vec![Effect::discard()],
        }],
        ..Default::default()
    };
    assert_eq!(misplaced_resolution_conditions(&intervening).len(), 1);

    let active = PrintedCharacteristics {
        name: "Witness".into(),
        abilities: vec![Ability::Triggered {
            condition: TriggerCondition::ActiveIf {
                active_if: Condition::Kicked,
                condition: Box::new(TriggerCondition::beginning_of(TurnStep::End, Actor::You)),
            },
            intervening_if: None,
            effects: vec![Effect::discard()],
        }],
        ..Default::default()
    };
    assert_eq!(misplaced_resolution_conditions(&active).len(), 1);

    let source_intervening = PrintedCharacteristics {
        name: "Witness".into(),
        abilities: vec![Ability::Triggered {
            condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
            intervening_if: Some(Condition::SourceTapped),
            effects: vec![Effect::discard()],
        }],
        ..Default::default()
    };
    assert!(misplaced_resolution_conditions(&source_intervening).is_empty());

    let source_active = PrintedCharacteristics {
        name: "Witness".into(),
        abilities: vec![Ability::Triggered {
            condition: TriggerCondition::ActiveIf {
                active_if: Condition::SourceTapped,
                condition: Box::new(TriggerCondition::beginning_of(TurnStep::End, Actor::You)),
            },
            intervening_if: None,
            effects: vec![Effect::discard()],
        }],
        ..Default::default()
    };
    assert_eq!(misplaced_resolution_conditions(&source_active).len(), 1);

    let fire = Condition::SourceCountersAtLeast {
        kind: CounterKind::Fire,
        count: 3,
    };
    let source_type_grant = PrintedCharacteristics {
        name: "Witness".into(),
        statics: vec![StaticAbility::TypeGrant(StaticTypeGrant {
            scope: StaticScope::This,
            types: vec![CardType::Creature],
            subtypes: Vec::new(),
            condition: Some(fire.clone()),
        })],
        ..Default::default()
    };
    assert!(misplaced_resolution_conditions(&source_type_grant).is_empty());

    // Beastmaster Ascension: layers ask a buff's condition of its source.
    let source_buff = PrintedCharacteristics {
        name: "Witness".into(),
        statics: vec![StaticAbility::continuous(
            StaticScope::This,
            Some(fire.clone()),
            vec![Modification::pump(1, 1)],
        )],
        ..Default::default()
    };
    assert!(misplaced_resolution_conditions(&source_buff).is_empty());

    let source_unblockable = PrintedCharacteristics {
        name: "Witness".into(),
        statics: vec![StaticAbility::CantBeBlockedIf(fire)],
        ..Default::default()
    };
    assert_eq!(
        misplaced_resolution_conditions(&source_unblockable).len(),
        1
    );
}

/// Planning inventory is audited against the catalog, never used to admit a
/// card. Back faces and tokens exist but are not independent deck entries.
#[test]
fn tla_allocation_has_every_face_and_fixed_token_in_the_catalog() {
    use managym::cards::{content_pack::default_content_pack, world_pool, Eligibility};
    use std::collections::BTreeSet;
    let catalog = default_content_pack();
    let pool = world_pool();
    let mut identities = BTreeSet::new();
    let (mut faces, mut tokens, mut markers, mut excluded) = (0, 0, 0, 0);
    for line in include_str!("../fixtures/tla-allocation.jsonl").lines() {
        let row: Value = serde_json::from_str(line).unwrap();
        let name = row["face_name"].as_str().unwrap();
        match row["kind"].as_str().unwrap() {
            "card_face" => {
                faces += 1;
                identities.insert(row["oracle_id"].as_str().unwrap().to_owned());
                let id = catalog
                    .definition_id(name)
                    .unwrap_or_else(|| panic!("undefined allocated face {name}"));
                let entry = pool
                    .definitions
                    .iter()
                    .find(|row| row.card_def_id == id)
                    .unwrap();
                assert_eq!(
                    entry.eligibility == Eligibility::Eligible,
                    row["face_index"] == 0,
                    "{name}"
                );
            }
            "token_template" if row["in_tla_closure"] == true => {
                tokens += 1;
                let token = token_catalog()
                    .iter()
                    .find(|token| token.name == name)
                    .unwrap_or_else(|| panic!("undefined allocated token {name}"));
                let id = catalog.token_id(token.key).unwrap();
                assert!(
                    catalog.definition(id).unwrap().kind
                        == managym_state::game_object::ObjectKind::Token,
                    "{name}"
                );
            }
            "copy_marker" => {
                markers += 1;
                assert_eq!(name, "Copy");
                assert!(catalog.definition_id(name).is_none());
            }
            "token_template" => {
                excluded += 1;
                assert_eq!(name, "Treasure");
                assert!(row["planned_pr"].is_null());
                assert_eq!(row["in_tla_closure"], false);
            }
            kind => panic!("unreviewed allocation kind {kind}"),
        }
    }
    assert_eq!(
        (identities.len(), faces, tokens, markers, excluded),
        (286, 294, 9, 1, 1)
    );
}

/// Every subtype a definition, token or modification names, as JSON strings
/// under the fields that hold subtypes.
fn named_subtypes(value: &Value, key: Option<&str>, found: &mut Vec<String>) {
    const SUBTYPE_FIELDS: [&str; 6] = [
        "subtypes",
        "creature_types",
        "subtypes_any",
        "subtype",
        "AddSubtypes",
        "SetCreatureTypes",
    ];
    match value {
        Value::String(name) if key.is_some_and(|k| SUBTYPE_FIELDS.contains(&k)) => {
            found.push(name.clone())
        }
        Value::Array(items) => {
            for item in items {
                named_subtypes(item, key, found);
            }
        }
        Value::Object(fields) => {
            for (field, item) in fields {
                named_subtypes(item, Some(field), found);
            }
        }
        _ => {}
    }
}

/// CR 205.3: the shared subtype table classifies every subtype the catalog
/// names, so no rule infers a creature type from an unlisted name.
#[test]
fn every_authored_subtype_has_a_category() {
    let mut found = Vec::new();
    for definition in authored_definitions() {
        let value = serde_json::to_value(definition).expect("definitions serialize");
        named_subtypes(&value, None, &mut found);
    }
    found.sort();
    found.dedup();
    assert!(found.len() > 50, "the scan reaches the catalog's subtypes");
    let missing: Vec<_> = found
        .iter()
        .filter(|name| subtype_category(name).is_none())
        .collect();
    assert!(missing.is_empty(), "unclassified subtypes: {missing:?}");
}
