//! Planeshift.
use managym_state::{
    ability::{Condition, Effect, EffectValue, ObjectSelector},
    card::{
        CardDefinition, CardType, CardTypes, Keyword, Keywords, PrintedCharacteristics,
        SpellCostReduction, StaticAbility,
    },
    mana::{Color, ManaCost},
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![eladamri_s_call(), thunderscape_familiar()]
}

fn eladamri_s_call() -> CardDefinition {
    let text_box = "Search your library for a creature card, reveal that card, put it into your hand, then shuffle.";
    CardDefinition {
        key: "pls.eladamri_s_call",
        scryfall_id: "dcb79f39-5ef3-4ad6-9a43-04beb27d8480",
        printed: PrintedCharacteristics {
            name: "Eladamri's Call".into(),
            mana_cost: Some(ManaCost::parse("{G}{W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::search_library(
                CardPredicate::creature(),
                EffectValue::Fixed(1),
                vec![Effect::return_to_hand(ObjectSelector::Selected)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn thunderscape_familiar() -> CardDefinition {
    CardDefinition {
        key: "pls.thunderscape_familiar",
        scryfall_id: "26c9c0aa-9412-4320-aaee-e05369b8bc7b",
        printed: PrintedCharacteristics {
            name: "Thunderscape Familiar".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Kavu".into()],
            power: Some(1),
            toughness: Some(1),

            keywords: Keywords::of(&[Keyword::FirstStrike]),
            statics: vec![StaticAbility::SpellsCostLess(SpellCostReduction {
                predicate: CardPredicate {
                    colors_any: vec![Color::Black, Color::Green],
                    ..Default::default()
                },
                condition: Condition::Always,
                generic: 1.into(),
                first_on_own_turn: false,
            })],
            text_box: "First strike\nBlack spells and green spells you cast cost {1} less to cast."
                .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
