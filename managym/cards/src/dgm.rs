//! Dragon's Maze.
use std::sync::Arc;

use managym_state::permission::{PlayScope, PlayTerms, StaticPlay};
use managym_state::{
    ability::{Condition, Effect, EffectValue, ObjectSelector, PaymentCost, TargetSpec},
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, Keyword, Keywords,
        PrintedCharacteristics, ReplacementEffect, StaticAbility, StaticScope,
    },
    effect::Modification,
    mana::{Mana, ManaCost},
    payment::How,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![unflinching_courage(), mazes_end(), melek_izzet_paragon()]
}

fn mazes_end() -> CardDefinition {
    CardDefinition {
        key: "dgm.mazes_end",
        scryfall_id: "401f7042-24fd-42a0-ae7c-e6b7de1aa446",
        printed: PrintedCharacteristics {
            name: "Maze's End".into(),
            types: CardTypes::new([CardType::Land]),
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::add_mana(Mana::parse("C"))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped), PaymentCost::source(How::Returned)],
                    mana_cost: ManaCost::parse("{3}"),
                    effects: vec![
                        Effect::search_library(
                            CardPredicate::subtype("Gate"),
                            EffectValue::Fixed(1),
                            vec![Effect::put_onto_battlefield(ObjectSelector::Selected, false)],
                        ),
                        Effect::If {
                            condition: Condition::ControlsDistinctNamesAtLeast { count: 10, predicate: CardPredicate::subtype("Gate") },
                            then: vec![Effect::WinGame],
                            otherwise: vec![],
                        },
                    ],
                    ..Default::default()
                },
            ],
            text_box: "This land enters tapped.\n{T}: Add {C}.\n{3}, {T}, Return this land to its owner's hand: Search your library for a Gate card, put it onto the battlefield, then shuffle. If you control ten or more Gates with different names, you win the game.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn unflinching_courage() -> CardDefinition {
    let text_box = "Enchant creature\nEnchanted creature gets +2/+2 and has trample and lifelink. (Damage dealt by the creature also causes its controller to gain that much life.)";
    CardDefinition {
        key: "dgm.unflinching_courage",
        scryfall_id: "35952c24-d728-4ec6-b0d1-b8183a18554a",
        printed: PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::AddKeywords(Keywords::of(&[Keyword::Trample, Keyword::Lifelink])),
                    Modification::pump(2, 2),
                ],
            )],
            spell_effects: vec![Effect::enchant(TargetSpec::creature())],
            name: "Unflinching Courage".into(),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            mana_cost: Some(ManaCost::parse("{1}{G}{W}")),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn melek_izzet_paragon() -> CardDefinition {
    use managym_state::{
        ability::{Ability, Actor, TriggerCondition},
        zone::ZoneType,
    };

    let text_box = "Play with the top card of your library revealed.\nYou may cast instant and sorcery spells from the top of your library.\nWhenever you cast an instant or sorcery spell from your library, copy it. You may choose new targets for the copy.";
    CardDefinition {
        key: "dgm.melek_izzet_paragon",
        scryfall_id: "3e892d86-f443-4846-8049-40ec6b8c22b4",
        printed: PrintedCharacteristics {
            name: "Melek, Izzet Paragon".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Weird".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(4),
            statics: vec![
                StaticAbility::RevealLibraryTop,
                StaticAbility::PlayPermission(Arc::new(StaticPlay::new(
                    PlayScope::LibraryTop { owner: Actor::You },
                    PlayTerms {
                        predicate: CardPredicate::instant_or_sorcery(),
                        ..PlayTerms::default()
                    },
                ))),
            ],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::FromZone {
                    zone: ZoneType::Library,
                    condition: Box::new(TriggerCondition::casts(
                        Actor::You,
                        CardPredicate::instant_or_sorcery(),
                    )),
                },
                intervening_if: None,
                program: vec![Effect::CopyTriggeringObject].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
