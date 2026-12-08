//! Aether Revolt.
use managym_state::effect::Modification;
use managym_state::{
    ability::{
        Actor, Aggregate, CompareOp, Condition, Effect, ObjectProperty, ObjectSelector,
        TargetRequirement, TargetSpec,
    },
    card::{
        CardDefinition, CardType, CardTypes, EntryChoiceKind, EntryScope, Keyword, Keywords,
        ManaAbility, PrintedCharacteristics, ReplacementEffect, StaticAbility,
    },
    mana::{Mana, ManaCost},
    permanent::CounterKind,
    predicate::{CardPredicate, SourceRelation},
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        druid_of_the_cowl(),
        metallic_mimic(),
        heroic_intervention(),
        fatal_push(),
        sram_senior_edificer(),
    ]
}

fn heroic_intervention() -> CardDefinition {
    let text_box = "Permanents you control gain hexproof and indestructible until end of turn.";
    CardDefinition {
        key: "aer.heroic_intervention",
        scryfall_id: "8f5a620c-fde7-4b72-bf8a-efc4f14560c5",
        printed: PrintedCharacteristics {
            name: "Heroic Intervention".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::until_end_of_turn(
                ObjectSelector::each_you_control(CardPredicate::default()),
                Modification::AddKeywords(Keywords::of(&[
                    Keyword::Hexproof,
                    Keyword::Indestructible,
                ])),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn druid_of_the_cowl() -> CardDefinition {
    let text_box = "{T}: Add {G}.";
    CardDefinition {
        key: "aer.druid_of_the_cowl",
        scryfall_id: "a683f79b-0330-4fac-8279-6c0d888414b8",
        printed: PrintedCharacteristics {
            name: "Druid of the Cowl".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Druid".into()],
            power: Some(1),
            toughness: Some(3),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("G"),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fatal_push() -> CardDefinition {
    let text_box = "Destroy target creature if it has mana value 2 or less.\nRevolt — Destroy that creature if it has mana value 4 or less instead if a permanent left the battlefield under your control this turn.";
    let target = || ObjectSelector::Target(TargetSpec::creature());
    let value_at_most = |n: i32| {
        Condition::compare(
            target().property(ObjectProperty::ManaValue, Aggregate::Sum),
            CompareOp::Le,
            n,
        )
    };
    CardDefinition {
        key: "aer.fatal_push",
        scryfall_id: "b5e81649-9954-424c-89d1-f87d73b66047",
        printed: PrintedCharacteristics {
            name: "Fatal Push".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Instant]),
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            spell_effects: vec![Effect::If {
                condition: Condition::AnyOf(vec![
                    value_at_most(2),
                    Condition::AllOf(vec![
                        Condition::PermanentLeftThisTurn {
                            who: Actor::You,
                            nonland: false,
                        },
                        value_at_most(4),
                    ]),
                ]),
                then: vec![Effect::destroy(target())],
                otherwise: vec![],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sram_senior_edificer() -> CardDefinition {
    use managym_state::{
        ability::{Ability, TriggerCondition},
        predicate::CardPredicate,
    };
    let text_box = "Whenever you cast an Aura, Equipment, or Vehicle spell, draw a card.";
    CardDefinition {
        key: "aer.sram_senior_edificer",
        scryfall_id: "1b323e2c-59dd-4d70-9a48-b10f807bb818",
        printed: PrintedCharacteristics {
            name: "Sram, Senior Edificer".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Dwarf".into(), "Advisor".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(
                    Actor::You,
                    CardPredicate {
                        subtypes_any: vec!["Aura".into(), "Equipment".into(), "Vehicle".into()],
                        ..Default::default()
                    },
                ),
                intervening_if: None,
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn metallic_mimic() -> CardDefinition {
    let text_box = "As this creature enters, choose a creature type.\nThis creature is the chosen type in addition to its other types.\nEach other creature you control of the chosen type enters with an additional +1/+1 counter on it.";
    CardDefinition {
        key: "aer.metallic_mimic",
        scryfall_id: "1aa4eba9-9e91-4beb-9296-a18baa73a318",
        printed: PrintedCharacteristics {
            name: "Metallic Mimic".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Shapeshifter".into()],
            power: Some(2),
            toughness: Some(1),
            replacement_effects: vec![
                ReplacementEffect::AsEntersChoose {
                    kind: EntryChoiceKind::CreatureType,
                    look_at_opponent_hand: false,
                },
                ReplacementEffect::EntersWithCounters {
                    tapped_if: None,
                    on: EntryScope::other_you_control(
                        CardPredicate::creature().with_source(SourceRelation::ChosenSubtype),
                    ),
                    kind: CounterKind::PlusOnePlusOne,
                    count: 1.into(),
                    condition: None,
                },
            ],
            statics: vec![StaticAbility::HasChosenCreatureType],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
