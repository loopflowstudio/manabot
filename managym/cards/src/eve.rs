//! Eventide.

use managym_state::ability::PaymentCost;
use managym_state::payment::How;
use managym_state::{
    ability::Effect,
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, PrintedCharacteristics,
    },
    mana::ManaCost,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![bloom_tender()]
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
