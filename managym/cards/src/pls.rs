//! Planeshift.
use managym_state::cost_modification::{CastOrigin, CostModification, CostSubject};
use managym_state::{
    ability::{Effect, EffectValue, ObjectSelector},
    card::{
        CardDefinition, CardType, CardTypes, Keyword, Keywords, PrintedCharacteristics,
        StaticAbility,
    },
    mana::{Color, ManaCost},
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![eladamri_s_call(), thunderscape_familiar(), voice_of_all()]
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
            statics: vec![StaticAbility::CostModification(std::sync::Arc::new(
                CostModification::reduce(
                    CostSubject::Spells {
                        predicate: CardPredicate {
                            colors_any: vec![Color::Black, Color::Green],
                            ..Default::default()
                        },
                        origin: CastOrigin::Any,
                    },
                    1,
                ),
            ))],
            text_box: "First strike\nBlack spells and green spells you cast cost {1} less to cast."
                .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn voice_of_all() -> CardDefinition {
    use managym_state::card::{
        EntryChoiceKind, Keyword, Keywords, ReplacementEffect, SourceQuality, StaticAbility,
    };

    let text_box = "Flying\nAs this creature enters, choose a color.\nThis creature has protection from the chosen color.";
    CardDefinition {
        key: "pls.voice_of_all",
        scryfall_id: "75f37536-db3d-4726-9e45-b9108247d0e6",
        printed: PrintedCharacteristics {
            name: "Voice of All".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Angel".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying]),
            replacement_effects: vec![ReplacementEffect::AsEntersChoose {
                kind: EntryChoiceKind::Color,
                look_at_opponent_hand: false,
            }],
            statics: vec![StaticAbility::Protection(SourceQuality::ChosenColor)],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
