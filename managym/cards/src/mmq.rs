//! Mercadian Masques.
use managym_state::{
    ability::{Effect, EffectValue, ObjectSelector, PaymentCost, PlayerSelector, TargetSpec},
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, ManaAbility,
        PrintedCharacteristics,
    },
    mana::{Mana, ManaCost},
    payment::How,
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![bribery(), rishadan_port()]
}

fn rishadan_port() -> CardDefinition {
    let land = TargetSpec::permanent(CardPredicate {
        card_type: Some(CardType::Land),
        ..Default::default()
    });
    CardDefinition {
        key: "mmq.rishadan_port",
        scryfall_id: "477a1f53-5cdf-4b45-b584-2e36b31a3fdb",
        printed: PrintedCharacteristics {
            name: "Rishadan Port".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("C"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::tap(ObjectSelector::Target(land))],
                ..Default::default()
            }],
            text_box: "{T}: Add {C}.\n{1}, {T}: Tap target land.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bribery() -> CardDefinition {
    let text_box = "Search target opponent's library for a creature card and put that card onto the battlefield under your control. Then that player shuffles.";
    let they_shuffle = || Effect::ForPlayer {
        player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
        effects: vec![Effect::ShuffleLibrary],
    };
    CardDefinition {
        key: "mmq.bribery",
        scryfall_id: "dfc0ea8a-62f6-49e8-8eec-9748870bc596",
        printed: PrintedCharacteristics {
            name: "Bribery".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::select_cards(
                ObjectSelector::ZoneOf {
                    player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                    zone: ZoneType::Library,
                },
                CardPredicate::creature(),
                0,
                EffectValue::Fixed(1),
                vec![
                    Effect::Move {
                        unrevealed: false,
                        face_down: false,
                        library_end: None,
                        what: ObjectSelector::Selected,
                        to: ZoneType::Battlefield,
                        tapped: false,
                        transformed: false,
                        attacking: false,
                        under: Some(PlayerSelector::You),
                        with_counter: None,
                        entry_modifications: Vec::new(),
                        linked: None,
                        attacking_player: None,
                        attach_to: None,
                    },
                    they_shuffle(),
                ],
                vec![they_shuffle()],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
