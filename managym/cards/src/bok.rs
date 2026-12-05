//! Betrayers of Kamigawa.
use managym_state::{
    card::{
        CardDefinition, CardType, CardTypes, EntersUnder, PrintedCharacteristics, StaticAbility,
    },
    mana::ManaCost,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![orb_of_dreams()]
}

fn orb_of_dreams() -> CardDefinition {
    let text_box = "Permanents enter tapped.";
    CardDefinition {
        key: "bok.orb_of_dreams",
        scryfall_id: "5fbe52a3-f85e-4b3a-a345-413b64d69c49",
        printed: PrintedCharacteristics {
            name: "Orb of Dreams".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            statics: vec![StaticAbility::EntersTapped {
                under: EntersUnder::AnyPlayer,
                predicate: CardPredicate::default(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
