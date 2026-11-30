//! Starter 1999.
use managym_state::{
    ability::{Effect, PlayerSelector},
    card::{CardDefinition, CardType, CardTypes, PrintedCharacteristics},
    mana::ManaCost,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![grim_tutor()]
}

fn grim_tutor() -> CardDefinition {
    let text_box = "Search your library for a card, put that card into your hand, then shuffle. You lose 3 life.";
    CardDefinition {
        key: "s99.grim_tutor",
        scryfall_id: "ff00e877-3588-4ba9-a1f2-86f726157017",
        printed: PrintedCharacteristics {
            name: "Grim Tutor".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::search_for_card(ZoneType::Hand),
                Effect::LoseLife {
                    player: PlayerSelector::You,
                    amount: 3.into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
