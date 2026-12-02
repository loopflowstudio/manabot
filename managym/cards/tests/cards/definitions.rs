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
    ability::{
        Ability, Actor, Aggregate, Condition, Effect, EffectValue, ObjectSelector,
        TriggerCondition, TurnStep,
    },
    card::{CardType, PrintedCharacteristics, StaticAbility, StaticScope, StaticTypeGrant},
    effect::Modification,
    permanent::CounterKind,
    predicate::CardPredicate,
    subtype::subtype_category,
    zone::ZoneType,
};
use managym_cards::{catalog, emblem_catalog, managym_card_sets, token_catalog};
use serde_json::Value;

fn entries(dir: PathBuf) -> impl Iterator<Item = PathBuf> {
    fs::read_dir(&dir)
        .unwrap_or_else(|error| panic!("read {}: {error}", dir.display()))
        .map(|entry| entry.unwrap().path())
}

fn rust_files(dir: PathBuf) -> impl Iterator<Item = PathBuf> {
    entries(dir).filter(|path| path.extension() == Some(OsStr::new("rs")) && path.is_file())
}

fn stem(path: &Path) -> &str {
    path.file_stem().unwrap().to_str().unwrap()
}

fn mounted_modules<'a>(source: &'a str, prefix: &'a str) -> impl Iterator<Item = &'a str> {
    source.lines().filter_map(move |line| {
        line.trim()
            .strip_prefix("#[path = \"")?
            .strip_prefix(prefix)?
            .strip_suffix(".rs\"]")
    })
}

#[test]
fn every_set_file_is_registered_and_every_card_test_file_is_mounted() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let catalog = fs::read_to_string(root.join("src/lib.rs")).unwrap();
    let mut set_owners = BTreeMap::new();
    for dir in entries(root.join("sets")).filter(|dir| dir.is_dir()) {
        let owner = stem(&dir);
        let registration = format!("managym_cards_{owner}::cards,");
        assert!(
            catalog.lines().any(|line| line.trim() == registration),
            "sets/{owner} is missing from SETS in src/lib.rs"
        );
        let source = fs::read_to_string(dir.join("src/lib.rs")).unwrap();
        for set in mounted_modules(&source, "../../../src/") {
            // A mounted set contributes nothing until the crate calls its cards().
            let call = format!("{set}::cards()");
            assert!(
                source
                    .lines()
                    .any(|line| line.trim().trim_end_matches(',') == call),
                "sets/{owner} does not collect src/{set}.rs"
            );
            if let Some(other) = set_owners.insert(set.to_owned(), owner.to_owned()) {
                panic!("src/{set}.rs is registered by both sets/{owner} and sets/{other}");
            }
        }
    }
    for path in rust_files(root.join("src")) {
        let set = stem(&path);
        if !matches!(set, "lib" | "printings" | "tokens" | "emblems") {
            assert!(
                set_owners.contains_key(set),
                "src/{set}.rs is not mounted by any sets/<name>/src/lib.rs; see src/lib.rs"
            );
        }
    }

    let mut test_owners = BTreeMap::new();
    for path in rust_files(root.join("tests")) {
        let owner = stem(&path);
        let source = fs::read_to_string(&path).unwrap();
        for module in mounted_modules(&source, "cards/") {
            if let Some(other) = test_owners.insert(module.to_owned(), owner.to_owned()) {
                panic!("tests/cards/{module}.rs mounted twice in tests/{other}.rs and tests/{owner}.rs");
            }
        }
    }
    for path in rust_files(root.join("tests/cards")) {
        let set = stem(&path);
        let expected = match set {
            "definitions" | "scryfall" => "catalog",
            "observability" => "observability",
            _ => set_owners
                .get(set)
                .unwrap_or_else(|| panic!("tests/cards/{set}.rs has no matching set file")),
        };
        assert_eq!(
            test_owners.get(set).map(String::as_str),
            Some(expected),
            "tests/cards/{set}.rs must be mounted by tests/{expected}.rs"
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
                    "SourceCountersAtLeast" => !source_allowed,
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

/// Authored slots evaluated without the ability's source. Keep these aligned
/// with the pending choices, derived effects and sampling constraints.
fn sourceless_predicate_slot(path: &[String], key: &str, parent: &Value, cda: bool) -> bool {
    let kind = path.last().map_or("", String::as_str);
    match (kind, key) {
        // Stored permissions and mana or activation costs can outlive the source.
        (_, "triggered_mana_abilities" | "LoyaltyAtInstantSpeed" | "tap_cost" | "sacrifice") => {
            true
        }
        // Pending choices read their own predicate when listing or submitting offers.
        (
            "EachPlayerChoosesToExile"
            | "EachPlayerSacrifices"
            | "CastFromHandFree"
            | "CastFromGraveyard"
            | "CastExiledWithSource"
            | "RevealHandDiscardChosen"
            | "SearchDistinctNames",
            "predicate",
        ) => true,
        ("AdditionalCombatPhase", "attackers") => true,
        // These quantities and conditions are evaluated for the controller alone.
        ("CostsLess", "amount" | "condition")
        | ("SpellsCostLess", "generic" | "condition")
        | ("AlternativeMana" | "GrantPlay", "condition")
        | ("Restriction", "unless")
        | (
            _,
            "CostsLessByGreatestPower" | "FlashIf" | "CantBeBlockedIf" | "AttacksDespiteDefender",
        ) => true,
        ("KeywordGrant", "condition") => parent
            .get("scope")
            .is_some_and(|scope| scope.get("SpellsYouControl").is_some()),
        ("SpellGainsKeyword" | "CopySpell", "spell") => true,
        // Only zone selectors store their predicate for selection sampling.
        ("SelectCards", "predicate") => parent.get("from").is_some_and(|from| {
            from.get("Zone").is_some() || from.get("TargetPlayersZone").is_some()
        }),
        // Retained printings evaluate characteristic-defining power without an appearance.
        (_, "SetBasePt") => cda,
        // Payment can resume a mana activation after the source has left.
        ("AddManaPerColor", "predicate") => path.iter().any(|part| {
            matches!(
                part.as_str(),
                "activated_abilities" | "AttachedHas" | "GrantActivated"
            )
        }),
        _ => false,
    }
}

fn misplaced_source_relations(definition: &PrintedCharacteristics) -> Vec<String> {
    fn visit(
        value: &Value,
        path: &mut Vec<String>,
        sourceless: bool,
        cda: bool,
        found: &mut Vec<String>,
    ) {
        match value {
            Value::Array(items) => {
                for (index, child) in items.iter().enumerate() {
                    path.push(index.to_string());
                    visit(child, path, sourceless, cda, found);
                    path.pop();
                }
            }
            Value::Object(fields) => {
                for (key, child) in fields {
                    let sourceless = sourceless || sourceless_predicate_slot(path, key, value, cda);
                    path.push(key.clone());
                    let cda = if key == "Continuous" {
                        child
                            .get("characteristic_defining")
                            .and_then(Value::as_bool)
                            == Some(true)
                    } else {
                        cda
                    };
                    if sourceless && key == "source_relation" {
                        found.push(format!("/{}", path.join("/")));
                    } else {
                        visit(child, path, sourceless, cda, found);
                    }
                    path.pop();
                }
            }
            _ => {}
        }
    }
    let value = serde_json::to_value(definition).expect("definitions serialize");
    let mut found = Vec::new();
    visit(&value, &mut Vec::new(), false, false, &mut found);
    found
}

#[test]
fn authored_predicates_only_read_source_where_available() {
    let check = |definition: &PrintedCharacteristics| {
        let misplaced = misplaced_source_relations(definition);
        assert!(misplaced.is_empty(), "{}: {misplaced:?}", definition.name);
    };
    authored_definitions().for_each(check);
    for meld in (managym_card_sets().meld_results)() {
        check(&meld.printed);
    }
}

#[test]
fn rejects_nested_source_relation_in_sourceless_choice() {
    let mut definition = PrintedCharacteristics {
        spell_effects: vec![Effect::EachPlayerChoosesToExile {
            predicate: CardPredicate::excluding(CardPredicate::namesake()),
        }],
        ..Default::default()
    };
    assert_eq!(
        misplaced_source_relations(&definition),
        ["/spell_effects/0/EachPlayerChoosesToExile/predicate/none_of/0/source_relation"]
    );
    definition.spell_effects.clear();
    definition
        .statics
        .push(StaticAbility::SpellsCantBeCountered(
            CardPredicate::namesake(),
        ));
    assert!(misplaced_source_relations(&definition).is_empty());
}

#[test]
fn rejects_source_relation_in_stored_loyalty_permission() {
    let definition = PrintedCharacteristics {
        spell_effects: vec![Effect::until_end_of_turn(
            ObjectSelector::You,
            Modification::LoyaltyAtInstantSpeed(Box::new(CardPredicate::namesake())),
        )],
        ..Default::default()
    };
    assert_eq!(
        misplaced_source_relations(&definition),
        ["/spell_effects/0/ApplyContinuous/modification/LoyaltyAtInstantSpeed/source_relation"]
    );
}

#[test]
fn rejects_source_relation_in_frameless_cost_reduction() {
    let condition = Condition::not(Condition::GraveyardAtLeast {
        count: 1,
        predicate: CardPredicate::namesake(),
    });
    let definition = PrintedCharacteristics {
        statics: vec![StaticAbility::CostsLess {
            amount: EffectValue::GreatestPowerYouControl {
                predicate: CardPredicate::namesake(),
            },
            condition: Some(condition.clone()),
        }],
        spell_effects: vec![Effect::If {
            condition,
            then: Vec::new(),
            otherwise: Vec::new(),
        }],
        ..Default::default()
    };
    assert_eq!(
        misplaced_source_relations(&definition),
        [
            "/statics/0/CostsLess/amount/GreatestPowerYouControl/predicate/source_relation",
            "/statics/0/CostsLess/condition/Not/GraveyardAtLeast/predicate/source_relation",
        ]
    );
}

#[test]
fn only_zone_selections_store_the_predicate_without_its_source() {
    let select = |from| Effect::SelectCards {
        from,
        distinct_names: false,
        may: false,
        predicate: CardPredicate::namesake(),
        min: 0,
        max: EffectValue::Fixed(1),
        max_mana_value: None,
        effects: Vec::new(),
        if_declined: Vec::new(),
    };
    let definition = PrintedCharacteristics {
        spell_effects: vec![
            select(ObjectSelector::Zone(ZoneType::Library)),
            select(ObjectSelector::CardsThisWay),
        ],
        ..Default::default()
    };
    assert_eq!(
        misplaced_source_relations(&definition),
        ["/spell_effects/0/SelectCards/predicate/source_relation"]
    );
}

#[test]
fn cost_reduction_can_read_its_source_but_retained_cda_cannot() {
    let mut definition = PrintedCharacteristics {
        statics: vec![StaticAbility::ActivatedAbilitiesCostLess {
            predicate: CardPredicate::namesake(),
            generic: 1,
        }],
        ..Default::default()
    };
    assert!(misplaced_source_relations(&definition).is_empty());

    definition
        .statics
        .push(StaticAbility::cda(vec![Modification::SetBasePt {
            power: Some(
                ObjectSelector::each_you_control(CardPredicate::namesake()).property(
                    managym::state::ability::ObjectProperty::Colors,
                    Aggregate::Distinct,
                ),
            ),
            toughness: None,
        }]));
    assert_eq!(
        misplaced_source_relations(&definition),
        ["/statics/1/Continuous/modifications/0/SetBasePt/power/Property/of/Each/predicate/source_relation"]
    );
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

/// The token each TLA allocation template names, by key.
const TLA_TOKEN_KEYS: [(&str, &str); 9] = [
    ("Spirit", "token.spirit"),
    ("Ally", "token.ally"),
    ("Dragon", "token.dragon"),
    ("Monk", "token.monk"),
    ("Soldier", "token.soldier"),
    ("Bear", "token.bear"),
    ("Ballistic Boulder", "token.ballistic_boulder"),
    ("Clue", "token.clue"),
    ("Food", "token.food"),
];

fn catalog_definition(name: &str) -> Option<&'static managym::state::card::CardDefinition> {
    catalog().iter().find(|card| card.printed.name == name)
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
                // Several tokens share a name (`token.flying_spirit` is also a
                // Spirit Token), so the allocation binds each template by key.
                let key = *TLA_TOKEN_KEYS
                    .iter()
                    .find_map(|(face, key)| (*face == name).then_some(key))
                    .unwrap_or_else(|| panic!("no key bound for allocated token {name}"));
                let id = catalog
                    .token_id(key)
                    .unwrap_or_else(|| panic!("undefined allocated token {key}"));
                let token = catalog.definition(id).unwrap();
                assert_eq!(
                    token.kind,
                    managym_state::game_object::ObjectKind::Token,
                    "{key}"
                );
                assert!(
                    token.name == name || token.name == format!("{name} Token"),
                    "{key} is named {}, not {name}",
                    token.name
                );
                for producer in row["producers"].as_array().unwrap() {
                    let producer = producer.as_str().unwrap();
                    let front = producer.split(" // ").next().unwrap();
                    let definition = catalog_definition(front)
                        .unwrap_or_else(|| panic!("undefined producer {producer}"));
                    let text = serde_json::to_string(&(
                        &definition.printed,
                        definition.back_face.as_deref(),
                    ))
                    .unwrap();
                    assert!(
                        text.contains(&format!("\"{key}\"")),
                        "{producer} does not create {key}"
                    );
                }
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
