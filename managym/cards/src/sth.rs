//! Stronghold.
use managym_state::{
    ability::{
        Ability, Aggregate, Effect, ObjectClause, ObjectProperty, ObjectSelector, PaymentCost,
        TargetSpec, TriggerCondition, TriggerSubject,
    },
    card::{
        AdditionalCost, CardDefinition, CardType, CardTypes, Keyword, Keywords,
        PrintedCharacteristics, Restriction, SacrificeCost, StaticAbility, StaticRestriction,
        StaticScope,
    },
    mana::ManaCost,
    payment::How,
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        intruder_alarm(),
        youthful_knight(),
        wall_of_tears(),
        fling(),
        mulch(),
        shock(),
    ]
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
                scope: StaticScope::all(CardPredicate::creature()),
                kind: Restriction::DoesntUntap,
                unless: None,
            })],
            abilities: vec![Ability::when_enters(
                TriggerSubject::another(CardPredicate::creature()),
                vec![Effect::untap(
                    ObjectSelector::each(ObjectClause::creature()),
                )],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wall_of_tears() -> CardDefinition {
    CardDefinition {
        key: "sth.wall_of_tears",
        scryfall_id: "4638d815-fb86-490c-84d6-777a1c6131d6",
        printed: PrintedCharacteristics {
            name: "Wall of Tears".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Wall".into()],
            power: Some(0),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Defender]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Blocks {
                    subject: TriggerSubject::This,
                    attacker: Some(CardPredicate::default()),
                },
                intervening_if: None,
                program: vec![Effect::at_end_of_combat(
                    ObjectSelector::Triggering,
                    vec![Effect::return_to_hand(ObjectSelector::Remembered)],
                )].into(),
            }],
            text_box: "Defender (This creature can't attack.)\nWhenever this creature blocks a creature, return that creature to its owner's hand at end of combat.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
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
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::Sacrifice(SacrificeCost {
                predicate: CardPredicate::creature(),
                another: false,
                count: 1,
                attached_to_source: false,
            }))],
            spell_effects: vec![Effect::deal_damage(
                ObjectSelector::Paid(How::Sacrificed)
                    .property(ObjectProperty::Power, Aggregate::Sum),
                ObjectSelector::Target(TargetSpec::any_target()),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mulch() -> CardDefinition {
    let revealed = |predicate| ObjectSelector::Matching {
        of: Box::new(ObjectSelector::CardsThisWay),
        predicate,
    };
    CardDefinition {
        key: "sth.mulch",
        scryfall_id: "4cf9e9a9-325a-4010-acb8-1406adcaeca9",
        printed: PrintedCharacteristics {
            name: "Mulch".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::Reveal {
                    what: ObjectSelector::LibraryTop(Box::new(4.into())),
                },
                Effect::move_to(revealed(CardPredicate::card_type(CardType::Land)), ZoneType::Hand),
                Effect::move_to(revealed(CardPredicate::nonland()), ZoneType::Graveyard),
            ],
            text_box: "Reveal the top four cards of your library. Put all land cards revealed this way into your hand and the rest into your graveyard.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn shock() -> CardDefinition {
    CardDefinition {
        key: "sth.shock",
        scryfall_id: "f9b2ff2a-6dfe-4635-8da2-22d525e82b94",
        printed: PrintedCharacteristics {
            name: "Shock".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::deal_damage(
                2,
                ObjectSelector::Target(TargetSpec::any_target()),
            )],
            text_box: "Shock deals 2 damage to any target.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
