//! Marvel’s Spider-Man.
use managym_state::{
    ability::{Ability, Effect, PaymentCost, TargetSpec},
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, PrintedCharacteristics,
    },
    mana::ManaCost,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![supportive_parents(), web_up()]
}

fn supportive_parents() -> CardDefinition {
    let text_box = "Tap two untapped creatures you control: Add one mana of any color.";
    CardDefinition {
        key: "spm.supportive_parents",
        scryfall_id: "d3fe8a5b-4166-46cc-b910-71cd1a19ae1b",
        printed: PrintedCharacteristics {
            name: "Supportive Parents".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Citizen".into()],
            power: Some(3),
            toughness: Some(3),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::tap(CardPredicate::creature(), 2)],
                effects: vec![Effect::any_color_mana()],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn web_up() -> CardDefinition {
    let text_box = "When this enchantment enters, exile target nonland permanent an opponent controls until this enchantment leaves the battlefield.";
    CardDefinition {
        key: "spm.web_up",
        scryfall_id: "1ab7c1e6-54af-4002-8a81-23a1ccafa3ff",
        printed: PrintedCharacteristics {
            name: "Web Up".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::enters(vec![Effect::exile_until_source_leaves(
                TargetSpec::permanent_opponent_controls(CardPredicate::nonland()),
                1,
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
