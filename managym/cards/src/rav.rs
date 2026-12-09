//! Ravnica cards expressed in the shared proposed-event rules.
use managym_state::card::{ManaPaymentAssist, ManaPaymentAssists};
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, Effect, EffectValue, ObjectProperty, ObjectSelector,
        PlayerSelector, TargetSpec, TriggerCondition, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, Keyword, Keywords,
        ManaAbility, PrintedCharacteristics, ReplacementEffect, StaticAbility, StaticScope,
    },
    effect::Modification,
    mana::{Color, Colors, Mana, ManaCost},
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        doubling_season(),
        farseek(),
        guardian_of_vitu_ghazi(),
        svogthos_the_restless_tomb(),
        siege_wurm(),
        last_gasp(),
        dark_confidant(),
    ]
}

fn doubling_season() -> CardDefinition {
    let text_box = "If an effect would create one or more tokens under your control, it creates twice that many of those tokens instead.\nIf an effect would put one or more counters on a permanent you control, it puts twice that many of those counters on that permanent instead.";
    CardDefinition {
        key: "rav.doubling_season",
        scryfall_id: "c7e71299-98f6-494e-b187-8d22ce5f50af",
        printed: PrintedCharacteristics {
            name: "Doubling Season".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            replacement_effects: vec![
                ReplacementEffect::MultiplyTokens { multiplier: 2 },
                ReplacementEffect::ModifyCounters {
                    effects_only: true,
                    kind: None,
                    predicate: CardPredicate::default(),
                    multiplier: 2,
                    additional: 0,
                    who: Actor::AnyPlayer,
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn guardian_of_vitu_ghazi() -> CardDefinition {
    let text_box = "Convoke (Your creatures can help cast this spell. Each creature you tap while casting this spell pays for {1} or one mana of that creature's color.)\nVigilance";
    CardDefinition {
        key: "rav.guardian_of_vitu_ghazi",
        scryfall_id: "1c293144-df82-481d-8d24-2bdc164a355f",
        printed: PrintedCharacteristics {
            name: "Guardian of Vitu-Ghazi".into(),
            mana_cost: Some(ManaCost::parse("{6}{G}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elemental".into()],
            power: Some(4),
            toughness: Some(7),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            mana_assists: ManaPaymentAssists::new([ManaPaymentAssist::Convoke]),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn svogthos_the_restless_tomb() -> CardDefinition {
    let text_box = "{T}: Add {C}.\n{3}{B}{G}: Until end of turn, this land becomes a black and green Plant Zombie creature with \"This creature's power and toughness are each equal to the number of creature cards in your graveyard.\" It's still a land.";
    let count = ObjectSelector::graveyard(Actor::You, CardPredicate::creature()).count();
    CardDefinition {
        key: "rav.svogthos_the_restless_tomb",
        scryfall_id: "5cf3ba87-93a0-44db-83d9-92e23a677a62",
        printed: PrintedCharacteristics {
            name: "Svogthos, the Restless Tomb".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![ManaAbility {
                mana: Mana::single(Color::Colorless),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{B}{G}"),
                effects: vec![
                    Effect::until_end_of_turn(ObjectSelector::This, Modification::BecomeCreature),
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::AddSubtypes(vec!["Plant".into(), "Zombie".into()]),
                    ),
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::SetColors(Colors::from_iter([Color::Black, Color::Green])),
                    ),
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::GrantStatic(Box::new(StaticAbility::continuous(
                            StaticScope::This,
                            None,
                            vec![Modification::SetBasePt {
                                power: Some(count.clone()),
                                toughness: Some(count),
                            }],
                        ))),
                    ),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn siege_wurm() -> CardDefinition {
    let text_box = "Convoke (Your creatures can help cast this spell. Each creature you tap while casting this spell pays for {1} or one mana of that creature's color.)\nTrample";
    CardDefinition {
        key: "rav.siege_wurm",
        scryfall_id: "ae199825-563e-4837-a6d2-7b009b93cd4d",
        printed: PrintedCharacteristics {
            name: "Siege Wurm".into(),
            mana_cost: Some(ManaCost::parse("{5}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Wurm".into()],
            power: Some(5),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Trample]),
            mana_assists: ManaPaymentAssists::new([ManaPaymentAssist::Convoke]),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn last_gasp() -> CardDefinition {
    CardDefinition {
        key: "rav.last_gasp",
        scryfall_id: "34e035b3-bd83-43a4-8f31-d2393d29cd94",
        printed: PrintedCharacteristics {
            name: "Last Gasp".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                Modification::pump(-3, -3),
            )],
            text_box: "Target creature gets -3/-3 until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn farseek() -> CardDefinition {
    let text_box = "Search your library for a Plains, Island, Swamp, or Mountain card, put it onto the battlefield tapped, then shuffle.";
    CardDefinition {
        key: "rav.farseek",
        scryfall_id: "8180abec-9459-4b81-987e-b1794e45d543",
        printed: PrintedCharacteristics {
            name: "Farseek".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::search_library(
                CardPredicate {
                    subtypes_any: ["Plains", "Island", "Swamp", "Mountain"]
                        .map(String::from)
                        .into(),
                    ..Default::default()
                },
                EffectValue::Fixed(1),
                vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dark_confidant() -> CardDefinition {
    let text_box = "At the beginning of your upkeep, reveal the top card of your library and put that card into your hand. You lose life equal to its mana value.";
    CardDefinition {
        key: "rav.dark_confidant",
        scryfall_id: "94f7a441-bf2d-46fb-a7b6-9bd6137f86d9",
        printed: PrintedCharacteristics {
            name: "Dark Confidant".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                program: vec![
                    Effect::RevealLibraryTop,
                    Effect::return_to_hand(ObjectSelector::CardsThisWay),
                    Effect::LoseLife {
                        player: PlayerSelector::You,
                        amount: ObjectSelector::Moved
                            .property(ObjectProperty::ManaValue, Aggregate::Sum),
                    },
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
