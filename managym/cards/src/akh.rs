//! Amonkhet.
use std::sync::Arc;

use managym_state::ability::ObjectSelector;
use managym_state::ability::{
    Ability, Actor, Effect, PlayerSelector, TargetSpec, TriggerCondition, TriggerSubject,
};
use managym_state::card::{
    CardDefinition, CardType, CardTypes, Keyword, Keywords, PrintedCharacteristics,
    ReplacementEffect, StaticAbility, StaticScope,
};
use managym_state::effect::Modification;
use managym_state::mana::ManaCost;
use managym_state::permission::{PlayScope, PlayTerms, StaticPlay};
use managym_state::predicate::CardPredicate;

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        enigma_drake(),
        regal_caracal(),
        vizier_of_the_menagerie(),
        anointed_procession(),
        dispossess(),
        doomed_dissenter(),
    ]
}

fn anointed_procession() -> CardDefinition {
    CardDefinition {
        key: "akh.anointed_procession",
        scryfall_id: "9a52c265-6920-4929-ba0a-70da08df01f1",
        printed: PrintedCharacteristics {
            name: "Anointed Procession".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            replacement_effects: vec![ReplacementEffect::MultiplyTokens { multiplier: 2 }],
            text_box: "If an effect would create one or more tokens under your control, it creates twice that many of those tokens instead.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn enigma_drake() -> CardDefinition {
    let text_box = "Flying\nEnigma Drake's power is equal to the number of instant and sorcery cards in your graveyard.";
    CardDefinition {
        key: "akh.enigma_drake",
        scryfall_id: "66286631-c16e-410c-b963-25cfe8005d8f",
        printed: PrintedCharacteristics {
            name: "Enigma Drake".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Drake".into()],
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::cda(vec![Modification::SetBasePt {
                power: Some(
                    ObjectSelector::graveyard(
                        Actor::You,
                        CardPredicate {
                            card_types_any: vec![CardType::Instant, CardType::Sorcery],
                            ..Default::default()
                        },
                    )
                    .count(),
                ),
                toughness: None,
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn regal_caracal() -> CardDefinition {
    let text_box = "Other Cats you control get +1/+1 and have lifelink.\nWhen this creature enters, create two 1/1 white Cat creature tokens with lifelink.";
    CardDefinition {
        key: "akh.regal_caracal",
        scryfall_id: "cd349f95-3eae-4ef2-abf8-e911bb8e93e5",
        printed: PrintedCharacteristics {
            name: "Regal Caracal".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Cat".into()],
            power: Some(3),
            toughness: Some(3),
            statics: vec![StaticAbility::continuous(
                StaticScope::other_you_control(CardPredicate::subtype("Cat")),
                None,
                vec![
                    Modification::pump(1, 1),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Lifelink])),
                ],
            )],
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::create_tokens("token.cat_1_1_w_lifelink", 2)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn vizier_of_the_menagerie() -> CardDefinition {
    CardDefinition {
        key: "akh.vizier_of_the_menagerie",
        scryfall_id: "ca204351-7a7e-4e4b-8c2b-f90fa0f9d724",
        printed: PrintedCharacteristics {
            name: "Vizier of the Menagerie".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Snake".into(), "Cleric".into()],
            power: Some(3),
            toughness: Some(4),
            statics: vec![
                StaticAbility::LookAtLibraryTop,
                StaticAbility::PlayPermission(Arc::new(StaticPlay::new(PlayScope::LibraryTop { owner: Actor::You }, PlayTerms { predicate: CardPredicate::creature(), ..PlayTerms::default() }))),
                StaticAbility::controller_has(Modification::SpendAnyManaToCast(Box::new(
                    CardPredicate::creature(),
                ))),
            ],
            text_box: "You may look at the top card of your library any time.\nYou may cast creature spells from the top of your library.\nYou can spend mana of any type to cast creature spells.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dispossess() -> CardDefinition {
    let text_box = "Choose an artifact card name. Search target opponent's graveyard, hand, and library for any number of cards with the chosen name and exile them. Then that player shuffles.";
    CardDefinition {
        key: "akh.dispossess",
        scryfall_id: "4eb88be3-f790-45d7-a6d1-c78f6ba00208",
        printed: PrintedCharacteristics {
            name: "Dispossess".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::NameAndExileFromTargetPlayer {
                player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                count: None,
                artifact_only: true,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn doomed_dissenter() -> CardDefinition {
    CardDefinition {
        key: "akh.doomed_dissenter",
        scryfall_id: "a1c0b645-de43-46d0-84c1-03f295def217",
        printed: PrintedCharacteristics {
            name: "Doomed Dissenter".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into()],
            power: Some(1),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: None,
                program: vec![Effect::create_tokens("token.zombie", 1)].into(),
            }],
            text_box: "When this creature dies, create a 2/2 black Zombie creature token.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
