//! Portal Second Age.
use managym_state::{
    ability::Effect,
    card::{CardDefinition, CardType, CardTypes, PrintedCharacteristics},
    mana::ManaCost,
};
pub(super) fn cards() -> Vec<CardDefinition> {
    vec![bear_cub(), temporal_manipulation()]
}

fn temporal_manipulation() -> CardDefinition {
    CardDefinition {
        key: "p02.temporal_manipulation",
        scryfall_id: "b3964160-79d6-4cdd-8b43-7a8f5dde9da7",
        printed: PrintedCharacteristics {
            name: "Temporal Manipulation".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::take_extra_turn()],
            text_box: "Take an extra turn after this one.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bear_cub() -> CardDefinition {
    CardDefinition {
        key: "p02.bear_cub",
        scryfall_id: "d71abb70-bee5-4823-83dc-db0707023b37",
        printed: PrintedCharacteristics {
            name: "Bear Cub".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Bear".into()],
            power: Some(2),
            toughness: Some(2),
            ..Default::default()
        },
        ..Default::default()
    }
}
