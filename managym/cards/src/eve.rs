//! Eventide.

use std::sync::Arc;

use managym_state::ability::{ObjectSelector, PaymentCost};
use managym_state::payment::How;
use managym_state::permission::{PlayScope, PlayTerms, StaticPlay};
use managym_state::{
    ability::{Effect, ObjectClause},
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, PrintedCharacteristics,
        StaticAbility,
    },
    mana::ManaCost,
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![bloom_tender(), waves_of_aggression()]
}

fn bloom_tender() -> CardDefinition {
    let text_box =
        "Vivid — {T}: For each color among permanents you control, add one mana of that color.";
    CardDefinition {
        key: "eve.bloom_tender",
        scryfall_id: "d7cc2828-dfe7-410b-9735-10bb7211f0f5",
        printed: PrintedCharacteristics {
            name: "Bloom Tender".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Druid".into()],
            power: Some(1),
            toughness: Some(1),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::AddManaPerColor {
                    predicate: CardPredicate::default(),
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn waves_of_aggression() -> CardDefinition {
    let text_box = "Untap all creatures that attacked this turn. After this main phase, there is an additional combat phase followed by an additional main phase.\nRetrace (You may cast this card from your graveyard by discarding a land card in addition to paying its other costs.)";
    CardDefinition {
        key: "eve.waves_of_aggression",
        scryfall_id: "83d52ba7-ffb3-4c24-85d8-8635ef1880d9",
        printed: PrintedCharacteristics {
            name: "Waves of Aggression".into(),
            mana_cost: Some(ManaCost::parse("{3}{R/W}{R/W}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::untap(ObjectSelector::each(ObjectClause::permanent(
                    CardPredicate {
                        attacked_this_turn: true,
                        ..CardPredicate::creature()
                    },
                ))),
                Effect::AdditionalCombatPhase {
                    attackers: None,
                    followed_by_main: true,
                },
            ],
            statics: vec![StaticAbility::PlayPermission(Arc::new(StaticPlay::new(
                PlayScope::ThisCard(ZoneType::Graveyard),
                PlayTerms {
                    additional_costs: vec![PaymentCost::DiscardMatching(Box::new(
                        CardPredicate::land(),
                    ))],
                    ..PlayTerms::default()
                },
            )))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
