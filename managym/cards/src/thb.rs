//! Theros Beyond Death.
use std::sync::Arc;

use managym_state::ability::{
    Ability, ObjectClause, Actor, CompareOp, Condition, Effect, ObjectSelector, PaymentCost, PlayerSelector,
    TargetSpec, TriggerCondition, TriggerSubject, TurnStep,
};
use managym_state::card::{
    ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, Keyword, Keywords,
    PrintedCharacteristics, ReplacementEffect, StaticAbility, StaticScope,
};
use managym_state::effect::Modification;
use managym_state::mana::ManaCost;
use managym_state::payment::How;
use managym_state::permission::{PlayCost, PlayKeyword, PlayScope, PlayTerms, StaticPlay};
use managym_state::permanent::CounterKind;
use managym_state::predicate::CardPredicate;
use managym_state::zone::ZoneType;

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        nessian_hornbeetle(),
        shadowspear(),
        terror_of_mount_velus(),
        soul_guide_lantern(),
        nyxbloom_ancient(),
        underworld_breach(),
    ]
}

fn nessian_hornbeetle() -> CardDefinition {
    let text_box = "At the beginning of combat on your turn, if you control another creature with power 4 or greater, put a +1/+1 counter on this creature.";
    CardDefinition {
        key: "thb.nessian_hornbeetle",
        scryfall_id: "8200fcda-e30c-460f-9964-47e657b7c758",
        printed: PrintedCharacteristics {
            name: "Nessian Hornbeetle".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Insect".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: Some(Condition::compare(
                    ObjectSelector::each_other_you_control(CardPredicate {
                        min_power: Some(4),
                        ..CardPredicate::creature()
                    })
                    .count(),
                    CompareOp::Ge,
                    1,
                )),
                program: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn soul_guide_lantern() -> CardDefinition {
    let text_box = "When this artifact enters, exile target card from a graveyard.\n{T}, Sacrifice this artifact: Exile each opponent's graveyard.\n{1}, {T}, Sacrifice this artifact: Draw a card.";
    CardDefinition {
        key: "thb.soul_guide_lantern",
        scryfall_id: "7c850b94-75c9-4457-8b5e-1193352d6fcb",
        printed: PrintedCharacteristics {
            name: "Soul-Guide Lantern".into(),
            types: CardTypes::new([CardType::Artifact]),
            mana_cost: Some(ManaCost::parse("{1}")),
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::exile(ObjectSelector::Target(
                    TargetSpec::graveyard_card(CardPredicate::default()),
                ))],
            )],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::ForPlayer {
                        player: PlayerSelector::EachOpponent,
                        effects: vec![Effect::exile(ObjectSelector::Zone(ZoneType::Graveyard))],
                    }],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    mana_cost: ManaCost::parse("{1}"),
                    effects: vec![Effect::draw_cards(1.into())],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn terror_of_mount_velus() -> CardDefinition {
    let text_box = "Flying\nDouble strike (This creature deals both first-strike and regular combat damage.)\nWhen this creature enters, creatures you control gain double strike until end of turn.";
    CardDefinition {
        key: "thb.terror_of_mount_velus",
        scryfall_id: "332dc6c3-7802-4bde-aa4e-0feab70c216f",
        printed: PrintedCharacteristics {
            name: "Terror of Mount Velus".into(),
            mana_cost: Some(ManaCost::parse("{5}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Dragon".into()],
            power: Some(5),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::DoubleStrike]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate::creature()),
                    Modification::AddKeywords(Keywords::of(&[Keyword::DoubleStrike])),
                )],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn nyxbloom_ancient() -> CardDefinition {
    let text_box = "Trample\nIf you tap a permanent for mana, it produces three times as much of that mana instead.";
    CardDefinition {
        key: "thb.nyxbloom_ancient",
        scryfall_id: "a391da36-0b40-46ea-b771-50d2b920207e",
        printed: PrintedCharacteristics {
            name: "Nyxbloom Ancient".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}{G}{G}")),
            types: CardTypes::new([CardType::Enchantment, CardType::Creature]),
            supertypes: Vec::new(),
            subtypes: vec!["Elemental".into()],
            power: Some(5),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Trample]),
            replacement_effects: vec![ReplacementEffect::MultiplyTappedMana {
                who: Actor::You,
                predicate: CardPredicate::default(),
                multiplier: 3,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn shadowspear() -> CardDefinition {
    let text_box = "Equipped creature gets +1/+1 and has trample and lifelink.\n{1}: Permanents your opponents control lose hexproof and indestructible until end of turn.\nEquip {2}";
    CardDefinition {
        key: "thb.shadowspear",
        scryfall_id: "939c6e19-4b27-4023-bb9c-ae440f91e21c",
        printed: PrintedCharacteristics {
            name: "Shadowspear".into(),
            mana_cost: Some(ManaCost::parse("{1}")),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Equipment".into()],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::pump(1, 1),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Trample, Keyword::Lifelink])),
                ],
            )],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{1}"),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::each(ObjectClause::permanent_opponent_controls(
                            CardPredicate::default(),
                        )),
                        Modification::LoseKeywords(Keywords::of(&[
                            Keyword::Hexproof,
                            Keyword::Indestructible,
                        ])),
                    )],
                    ..Default::default()
                },
                ActivatedAbilityDefinition::equip(ManaCost::parse("{2}")),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn underworld_breach() -> CardDefinition {
    let text_box = "Each nonland card in your graveyard has escape. The escape cost is equal to the card's mana cost plus exile three other cards from your graveyard. (You may cast cards from your graveyard for their escape cost.)\nAt the beginning of the end step, sacrifice this enchantment.";
    CardDefinition {
        key: "thb.underworld_breach",
        scryfall_id: "0e51d796-7279-4c06-87f0-37adbdaa41df",
        printed: PrintedCharacteristics {
            name: "Underworld Breach".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            statics: vec![StaticAbility::PlayPermission(Arc::new(StaticPlay {
                keyword: Some(PlayKeyword::Escape),
                ..StaticPlay::new(
                    PlayScope::Zone {
                        zone: ZoneType::Graveyard,
                        owner: Actor::You,
                    },
                    PlayTerms {
                        predicate: CardPredicate::nonland(),
                        cost: PlayCost::OwnManaCost,
                        additional_costs: vec![PaymentCost::ExileFromGraveyard {
                            predicate: CardPredicate::default(),
                            count: 3,
                        }],
                        ..PlayTerms::default()
                    },
                )
            }))],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::AnyPlayer),
                program: vec![Effect::sacrifice_this()].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
