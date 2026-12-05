//! Audit which game bindings authored values and conditions can read.

use managym::state::cost_modification::{CostModification, CostSubject};
use managym::state::{
    ability::{
        Ability, Actor, Aggregate, Condition, Effect, EffectValue, EntryCounters, ObjectProperty,
        ObjectSelector, TriggerCondition, TurnStep, ValueNeeds,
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

/// The JSON walk reaches inset spells, nested grants and effect programs. Slots
/// identify typed nodes so identical spellings such as Moved are unambiguous.
fn misplaced_value_reads(definition: &PrintedCharacteristics) -> Vec<String> {
    let value = serde_json::to_value(definition).expect("definitions serialize");
    let mut found = Vec::new();
    walk_values(&value, "", "", ValueNeeds::default(), &mut found);
    found
}

fn walk_values(
    value: &Value,
    path: &str,
    parent: &str,
    bindings: ValueNeeds,
    found: &mut Vec<String>,
) {
    use ValueNeeds as Needs;
    let value_needs = |field: &Value| {
        serde_json::from_value::<EffectValue>(field.clone())
            .ok()
            .map(|value| value.needs())
    };
    match value {
        Value::Array(items) => {
            for (index, item) in items.iter().enumerate() {
                walk_values(item, &format!("{path}/{index}"), parent, bindings, found);
            }
        }
        Value::Object(fields) => {
            // These tagged shapes identify a composed value even in an unknown slot.
            if fields.len() == 1
                && fields.keys().any(|key| {
                    matches!(
                        key.as_str(),
                        "Arithmetic"
                            | "Objects"
                            | "Player"
                            | "TurnHistory"
                            | "Property"
                            | "SpellsCastBeforeTriggering"
                    )
                })
                && serde_json::from_value::<EffectValue>(value.clone()).is_ok()
            {
                found.push(format!("unclassified value slot: {path}"));
                return;
            }
            for (key, field) in fields {
                let child = format!("{path}/{key}");
                let bindings = match (parent, key.as_str()) {
                    (_, "effects" | "spell_effects") | ("PreventAndRemoveCounters", "then") => {
                        Needs::RESOLUTION
                    }
                    (
                        _,
                        "statics"
                        | "replacement_effects"
                        | "restrictions"
                        | "triggered_mana_abilities",
                    ) => Needs::default(),
                    (_, "intervening_if" | "State") => Needs::SOURCE.union(Needs::TRIGGERING),
                    (_, "FlashIf")
                    | ("AlternativeMana" | "terms" | "Prohibit", "condition")
                    | ("TriggerModes", "up_to") => Needs::default(),
                    ("Restriction", "unless")
                    | ("ControllerHas" | "CastSpellsAsThoughFlash", "condition") => Needs::SOURCE,
                    (
                        _,
                        "active_if" | "CostModification" | "cost_modifications" | "TypeGrant"
                        | "SetsLandType",
                    ) => Needs::SOURCE,
                    ("CostModification", "change")
                        if fields.get("subject").is_some_and(|subject| {
                            subject == "This" || subject.get("Spells").is_some()
                        }) =>
                    {
                        Needs::SOURCE.union(Needs::CAST_SPELL)
                    }
                    (_, "EntersWithCounters" | "EntersTappedUnless") => Needs::RESOLUTION,
                    (_, "ModifyDamage" | "CantBeBlockedIf") | ("CombatRule", "condition") => {
                        Needs::SOURCE
                    }
                    (_, "Continuous" | "KeywordGrant") => {
                        if field
                            .get("scope")
                            .is_some_and(|scope| scope.get("SpellsYouControl").is_some())
                        {
                            Needs::default()
                        } else {
                            Needs::SOURCE
                        }
                    }
                    ("Continuous", "modifications") => {
                        if fields.get("characteristic_defining") == Some(&Value::Bool(true)) {
                            Needs::AFFECTED
                        } else {
                            bindings.union(Needs::AFFECTED)
                        }
                    }
                    _ => bindings,
                };
                let (needs, suffix) = match key.as_str() {
                    "condition"
                    | "intervening_if"
                    | "active_if"
                    | "State"
                    | "unless"
                    | "Condition"
                    | "FlashIf"
                    | "CantBeBlockedIf"
                    | "AttacksDespiteDefender" => (
                        serde_json::from_value::<Condition>(field.clone())
                            .ok()
                            .map(|condition| condition.needs()),
                        "",
                    ),
                    "Generic" if parent == "amount" || parent == "Increase" => {
                        (value_needs(field), "")
                    }
                    "amount" | "count" | "power" | "toughness" | "generic" | "division"
                    | "look" | "min" | "max" | "max_mana_value" | "exact_mana_value" | "x"
                    | "up_to" | "LibraryTop" | "Below" | "TotalAtMost" | "Add" => {
                        (value_needs(field), "")
                    }
                    "base_pt" if parent == "CreateToken" => {
                        if let Some(values) = field.as_array() {
                            for (index, value) in values.iter().enumerate() {
                                if value_needs(value).is_some_and(|needs| !needs.fits(bindings)) {
                                    found.push(format!("{child}/{index}"));
                                }
                            }
                        }
                        continue;
                    }
                    "with_counter" if parent == "Move" => {
                        // EntryCounters serializes a computed count as (kind, count).
                        (field.get(1).and_then(value_needs), "/1")
                    }
                    _ => (None, ""),
                };
                if let Some(needs) = needs {
                    if !needs.fits(bindings) {
                        found.push(format!("{child}{suffix}"));
                    }
                } else {
                    walk_values(field, &child, key, bindings, found);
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
        ("MayCast" | "RevealHandDiscardChosen", "predicate") => true,
        ("AdditionalCombatPhase", "attackers") => true,
        // These conditions are evaluated for the controller alone.
        ("AlternativeMana" | "terms", "condition") | (_, "FlashIf") => true,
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
                    // A zone selection captures its land-type relation as it
                    // is made, so sampling never reads the source.
                    let captured = key == "source_relation"
                        && path.ends_with(&[
                            "SelectCards".into(),
                            "predicate".into(),
                            "source_relation".into(),
                        ])
                        && child.as_str() == Some("SharesNoLandTypeWithYourLands");
                    if sourceless && key == "source_relation" && !captured {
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
        spell_effects: vec![Effect::RevealHandDiscardChosen {
            target: managym::state::ability::TargetSpec::opponent(),
            predicate: CardPredicate::excluding(CardPredicate::namesake()),
            optional: false,
        }],
        ..Default::default()
    };
    assert_eq!(
        misplaced_source_relations(&definition),
        ["/spell_effects/0/RevealHandDiscardChosen/predicate/none_of/0/source_relation"]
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
fn cost_reduction_and_resolution_both_bind_the_source() {
    let condition = Condition::not(Condition::at_least(
        ObjectSelector::graveyard(Actor::You, CardPredicate::namesake()).count(),
        1,
    ));
    let definition = PrintedCharacteristics {
        statics: vec![CostModification::reduce(
            CostSubject::This,
            ObjectSelector::each_you_control(CardPredicate::namesake())
                .property(ObjectProperty::Power, Aggregate::Max),
        )
        .when(condition.clone())
        .into()],
        spell_effects: vec![Effect::If {
            condition,
            then: Vec::new(),
            otherwise: Vec::new(),
        }],
        ..Default::default()
    };
    assert!(misplaced_source_relations(&definition).is_empty());
    assert!(misplaced_value_reads(&definition).is_empty());
}

#[test]
fn only_zone_selections_store_the_predicate_without_its_source() {
    let select = |from| Effect::SelectCards {
        from,
        distinct_names: false,
        random: false,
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
        statics: vec![CostModification::reduce_with_floor(
            CostSubject::activated(CardPredicate::namesake()),
            1,
            1,
        )
        .into()],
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
fn values_and_conditions_read_only_the_context_available_to_them() {
    let mut misplaced = Vec::new();
    let mut check = |definition: &PrintedCharacteristics| {
        misplaced.extend(
            misplaced_value_reads(definition)
                .into_iter()
                .map(|path| format!("{}: {path}", definition.name)),
        );
    };
    authored_definitions().for_each(&mut check);
    for meld in (managym_card_sets().meld_results)() {
        check(&meld.printed);
    }
    assert!(misplaced.is_empty(), "{}", misplaced.join("\n"));
}

#[test]
fn the_check_rejects_a_resolution_only_intervening_if_and_active_if() {
    let compares_x = Condition::at_least(EffectValue::X.plus(1), 2);
    let allowed = PrintedCharacteristics {
        name: "Witness".into(),
        spell_effects: vec![Effect::If {
            condition: Condition::AnyOf(vec![
                Condition::Kicked,
                Condition::TargetMatches(CardPredicate::creature()),
                compares_x.clone(),
            ]),
            then: vec![Effect::discard()],
            otherwise: vec![],
        }],
        ..Default::default()
    };
    assert!(misplaced_value_reads(&allowed).is_empty());

    let intervening = PrintedCharacteristics {
        name: "Witness".into(),
        abilities: vec![Ability::Triggered {
            condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
            intervening_if: Some(Condition::TargetDealtDamageThisTurn),
            effects: vec![Effect::discard()],
        }],
        ..Default::default()
    };
    assert_eq!(misplaced_value_reads(&intervening).len(), 1);

    let active = PrintedCharacteristics {
        name: "Witness".into(),
        abilities: vec![Ability::Triggered {
            condition: TriggerCondition::ActiveIf {
                active_if: Condition::AnyOf(vec![Condition::Kicked, compares_x]),
                condition: Box::new(TriggerCondition::beginning_of(TurnStep::End, Actor::You)),
            },
            intervening_if: None,
            effects: vec![Effect::discard()],
        }],
        ..Default::default()
    };
    assert_eq!(
        misplaced_value_reads(&active),
        ["/abilities/0/Triggered/condition/ActiveIf/active_if"]
    );

    let source_intervening = PrintedCharacteristics {
        name: "Witness".into(),
        abilities: vec![Ability::Triggered {
            condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
            intervening_if: Some(Condition::SourceTapped),
            effects: vec![Effect::discard()],
        }],
        ..Default::default()
    };
    assert!(misplaced_value_reads(&source_intervening).is_empty());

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
    assert!(misplaced_value_reads(&source_active).is_empty());

    let fire = Condition::at_least(
        ObjectSelector::This.property(ObjectProperty::Counters(CounterKind::Fire), Aggregate::Sum),
        3,
    );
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
    assert!(misplaced_value_reads(&source_type_grant).is_empty());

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
    assert!(misplaced_value_reads(&source_buff).is_empty());

    // Combat supplies the attacking creature as the source.
    let source_unblockable = PrintedCharacteristics {
        name: "Witness".into(),
        statics: vec![StaticAbility::CantBeBlockedIf(fire)],
        ..Default::default()
    };
    assert!(misplaced_value_reads(&source_unblockable).is_empty());
}

#[test]
fn value_slots_report_unavailable_bindings_and_unknown_slots_at_their_json_pointers() {
    let affected = ObjectSelector::Affected.property(ObjectProperty::Power, Aggregate::Sum);
    let definition = PrintedCharacteristics {
        statics: vec![
            CostModification::reduce(CostSubject::This, affected.clone()).into(),
            StaticAbility::continuous(
                StaticScope::This,
                None,
                vec![Modification::ModifyPt {
                    power: affected.clone(),
                    toughness: EffectValue::X,
                }],
            ),
        ],
        spell_effects: vec![
            Effect::gain_life(affected.clone()),
            Effect::return_to_owner(
                ObjectSelector::Remembered,
                false,
                Some(EntryCounters {
                    kind: CounterKind::Revival,
                    count: affected,
                }),
            ),
        ],
        ..Default::default()
    };
    assert_eq!(
        misplaced_value_reads(&definition),
        [
            "/spell_effects/0/GainLife/amount",
            "/spell_effects/1/Move/with_counter/1",
            "/statics/0/CostModification/change/Reduce/amount/Generic",
            "/statics/1/Continuous/modifications/0/ModifyPt/toughness",
        ],
    );

    let unknown_slot = serde_json::json!({
        "spell_effects": [{"Fateseal": {"depth": EffectValue::X.plus(1)}}],
    });
    let mut found = Vec::new();
    walk_values(&unknown_slot, "", "", ValueNeeds::default(), &mut found);
    assert_eq!(
        found,
        ["unclassified value slot: /spell_effects/0/Fateseal/depth"]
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

/// Each `BlockRestriction` anywhere in `value` (printed statics, granted
/// abilities, effect programs) as its JSON pointer and attacker predicate.
fn block_restrictions<'a>(value: &'a Value, path: &str, found: &mut Vec<(String, &'a Value)>) {
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                let path = format!("{path}/{key}");
                if let ("BlockRestriction", Value::Object(restriction)) = (key.as_str(), child) {
                    for (kind, predicate) in restriction {
                        found.push((format!("{path}/{kind}"), predicate));
                    }
                }
                block_restrictions(child, &path, found);
            }
        }
        Value::Array(items) => {
            for (index, child) in items.iter().enumerate() {
                block_restrictions(child, &format!("{path}/{index}"), found);
            }
        }
        _ => {}
    }
}

/// An empty attacker predicate makes "can't block [predicate]" read as an
/// unconditional "can't block", which only `Restriction::CantBlock` reports
/// to eligibility and Academy.
#[test]
fn every_block_restriction_has_a_nonempty_predicate() {
    let empty = serde_json::to_value(CardPredicate::default()).expect("predicates serialize");
    let mut empties = Vec::new();
    let mut scanned = 0;
    let mut check = |definition: &PrintedCharacteristics| {
        let value = serde_json::to_value(definition).expect("definitions serialize");
        let mut found = Vec::new();
        block_restrictions(&value, "", &mut found);
        scanned += found.len();
        for (path, predicate) in found {
            if *predicate == empty {
                empties.push(format!("{}: {path}", definition.name));
            }
        }
    };
    authored_definitions().for_each(&mut check);
    for meld in (managym_card_sets().meld_results)() {
        check(&meld.printed);
    }
    assert!(
        scanned >= 3,
        "the scan reaches the catalog's block restrictions"
    );
    assert!(empties.is_empty(), "{}", empties.join("\n"));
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

/// Inspect nested grants, alternate faces and dynamically installed programs
/// through the same serialized tree as the binding audit.
fn unsupported_cost_modifications(definition: &PrintedCharacteristics) -> Vec<String> {
    fn supported(modifier: &Value, own_ability: bool) -> bool {
        let subject = &modifier["subject"];
        let own = subject == "This";
        let spells = subject.get("Spells").is_some();
        let activated = subject.get("Activated");
        let equip = activated.is_some_and(|subject| subject["equip"] == true);
        let target = modifier.get("target");
        let matching = target.is_some_and(|target| target.get("Matching").is_some());
        let change = &modifier["change"];

        if (own && modifier.get("who").is_some()) || (own_ability && !own) {
            return false;
        }
        if let Some(reduce) = change.get("Reduce") {
            let generic = reduce["amount"].get("Generic").is_some();
            let floor = reduce.get("minimum_mana").is_some();
            return match (own, spells, activated.is_some(), target) {
                (true, _, _, None) | (false, false, true, None) => generic || !floor,
                (false, true, _, None) => !floor,
                (true, _, _, Some(_)) => matching && generic && (own_ability || !floor),
                (false, false, true, Some(target)) => equip && target == "This" && generic,
                _ => false,
            };
        }
        target.is_none()
            && !own_ability
            && ((change.get("Increase").is_some() && (own || spells))
                || (change.get("Loyalty").is_some() && activated.is_some() && !equip)
                || (equip
                    && change.get("Alternative").is_some_and(|mana| {
                        // The catalog uses one distinct alternative, a complete waiver.
                        mana["mana_value"] == 0 && mana.get("x").is_none()
                    })))
    }

    fn visit(value: &Value, path: &str, invalid: &mut Vec<String>) {
        if let Some(fields) = value.as_object() {
            for (key, child) in fields {
                let child_path = format!("{path}/{key}");
                if key == "CostModification" && !supported(child, false) {
                    invalid.push(child_path.clone());
                }
                if key == "cost_modifications" {
                    for (index, modifier) in child.as_array().unwrap().iter().enumerate() {
                        if !supported(modifier, true) {
                            invalid.push(format!("{child_path}/{index}"));
                        }
                    }
                }
                visit(child, &child_path, invalid);
            }
        } else if let Some(items) = value.as_array() {
            for (index, child) in items.iter().enumerate() {
                visit(child, &format!("{path}/{index}"), invalid);
            }
        }
    }

    let mut invalid = Vec::new();
    visit(&serde_json::to_value(definition).unwrap(), "", &mut invalid);
    invalid
}

#[test]
fn every_authored_cost_modification_is_priced() {
    let check = |definition: &PrintedCharacteristics| {
        let invalid = unsupported_cost_modifications(definition);
        assert!(invalid.is_empty(), "{}: {invalid:?}", definition.name);
    };
    authored_definitions().for_each(check);
    for meld in (managym_card_sets().meld_results)() {
        check(&meld.printed);
    }
}

#[test]
fn cost_modification_builder_preserves_serialized_defaults_and_restrictions() {
    use managym::state::cost_modification::CostTarget;
    use serde_json::{json, to_value};

    let modifier = CostModification::reduce(CostSubject::This, 1);
    let change = json!({"Reduce": {"amount": {"Generic": {"Fixed": 1}}}});
    assert_eq!(
        to_value(&modifier).unwrap(),
        json!({"subject": "This", "change": change}),
    );

    let static_ability = StaticAbility::from(
        modifier
            .who(Actor::Opponent)
            .when(Condition::YourTurn)
            .if_targets(CostTarget::This),
    );
    assert_eq!(
        to_value(static_ability).unwrap(),
        json!({
            "CostModification": {
                "subject": "This",
                "who": "Opponent",
                "target": "This",
                "condition": "YourTurn",
                "change": change,
            },
        }),
    );
}

#[test]
fn rejects_cost_modification_at_the_wrong_pricing_stage() {
    use managym::state::{card::ActivatedAbilityDefinition, cost_modification::CostTarget};

    let definition = PrintedCharacteristics {
        statics: vec![CostModification::increase(CostSubject::This, 1)
            .if_targets(CostTarget::Matching {
                predicate: CardPredicate::creature(),
                per_counter: None,
            })
            .into()],
        activated_abilities: vec![ActivatedAbilityDefinition {
            cost_modifications: vec![CostModification::reduce(
                CostSubject::activated(CardPredicate::default()),
                1,
            )],
            ..Default::default()
        }],
        ..Default::default()
    };
    assert_eq!(
        unsupported_cost_modifications(&definition),
        [
            "/activated_abilities/0/cost_modifications/0",
            "/statics/0/CostModification"
        ]
    );
}
