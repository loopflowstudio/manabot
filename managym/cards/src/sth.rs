//! Stronghold.
use managym_state::{
    ability::{
        Ability, Aggregate, Effect, ObjectProperty, ObjectSelector, Scope, TargetSpec,
        TriggerCondition, TriggerSubject,
    },
    card::{
        AdditionalCost, CardDefinition, CardType, CardTypes, Keyword, Keywords,
        PrintedCharacteristics, Restriction, SacrificeCost, StaticAbility, StaticRestriction,
        StaticScope,
    },
    mana::ManaCost,
    payment::How,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![fling(), intruder_alarm(), youthful_knight()]
}

fn fling() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, sacrifice a creature.\nFling deals damage equal to the sacrificed creature's power to any target.";
    CardDefinition {
        key: "sth.fling",
        scryfall_id: "6b144452-2e91-4e46-abe9-ed76b39f8314",
        printed: PrintedCharacteristics {
            name: "Fling".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Instant]),
            additional_costs: vec![AdditionalCost::Sacrifice(Box::new(SacrificeCost {
                predicate: CardPredicate::creature(),
                another: false,
                or_mana: None,
            }))],
            spell_effects: vec![Effect::deal_damage(
                ObjectSelector::Paid(How::Sacrificed)
                    .property(ObjectProperty::Power, Aggregate::Sum),
                ObjectSelector::Target(TargetSpec::AnyTarget),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn youthful_knight() -> CardDefinition {
    let text_box = "First strike";

    CardDefinition {
        key: "sth.youthful_knight",
        scryfall_id: "fcd3b7a7-c5e8-4179-ade3-31625620f3a9",
        printed: PrintedCharacteristics {
            name: "Youthful Knight".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Knight".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::FirstStrike]),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn intruder_alarm() -> CardDefinition {
    let text_box = "Creatures don't untap during their controllers' untap steps.\nWhenever a creature enters, untap all creatures.";
    CardDefinition {
        key: "sth.intruder_alarm",
        scryfall_id: "7e55f653-0952-4713-8d43-ca50acff9e3b",
        printed: PrintedCharacteristics {
            name: "Intruder Alarm".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::All(CardPredicate::creature()),
                kind: Restriction::DoesntUntap,
                unless: None,
            })],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::another(CardPredicate::creature()),
                },
                effects: vec![Effect::untap(ObjectSelector::each(
                    Scope::Battlefield,
                    CardPredicate::creature(),
                ))],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
