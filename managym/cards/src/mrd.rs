//! Mirrodin.
use managym_cards_shared::seething_song_printed;
use managym_state::ability::PaymentCost;
use managym_state::payment::How;
use managym_state::{
    ability::{
        Ability, Aggregate, Effect, ObjectProperty, ObjectSelector, TriggerCondition,
        TriggerSubject,
    },
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, Keyword, Keywords,
        PrintedCharacteristics, StaticAbility, StaticScope,
    },
    effect::Modification,
    mana::{Mana, ManaCost},
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        solemn_simulacrum(),
        fireshrieker(),
        leonin_skyhunter(),
        gilded_lotus(),
        seething_song(),
        viridian_joiner(),
        thirst_for_knowledge(),
    ]
}

fn thirst_for_knowledge() -> CardDefinition {
    CardDefinition {
        key: "mrd.thirst_for_knowledge",
        scryfall_id: "0ff1f608-203e-4413-8753-37fc49731c87",
        printed: PrintedCharacteristics {
            name: "Thirst for Knowledge".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::draw_cards(3.into()),
                Effect::OptionalPayment {
                    cost: PaymentCost::DiscardMatching(Box::new(CardPredicate {
                        card_type: Some(CardType::Artifact),
                        ..Default::default()
                    })),
                    if_paid: vec![],
                    if_declined: vec![Effect::Discard {
                        what: ObjectSelector::you(),
                        count: 2.into(),
                    }],
                },
            ],
            text_box:
                "Draw three cards. Then discard two cards unless you discard an artifact card."
                    .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn seething_song() -> CardDefinition {
    CardDefinition {
        key: "mrd.seething_song",
        scryfall_id: "9213d580-7953-455f-abbe-99d3db2705cf",
        printed: seething_song_printed(),
        ..Default::default()
    }
}

fn gilded_lotus() -> CardDefinition {
    let text_box = "{T}: Add three mana of any one color.";
    CardDefinition {
        key: "mrd.gilded_lotus",
        scryfall_id: "a1d5e4c8-dfd0-45bc-8000-ebfaccfefec3",
        printed: PrintedCharacteristics {
            name: "Gilded Lotus".into(),
            mana_cost: Some(ManaCost::parse("{5}")),
            types: CardTypes::new([CardType::Artifact]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::mana_choice(
                    ["WWW", "UUU", "BBB", "RRR", "GGG"].map(Mana::parse),
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn leonin_skyhunter() -> CardDefinition {
    let text_box = "Flying";
    CardDefinition {
        key: "mrd.leonin_skyhunter",
        scryfall_id: "275a47e1-816c-44f9-bd05-b8b56410436f",
        printed: PrintedCharacteristics {
            name: "Leonin Skyhunter".into(),
            mana_cost: Some(ManaCost::parse("{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Cat".into(), "Knight".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying]),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fireshrieker() -> CardDefinition {
    let text_box = "Equipped creature has double strike. (It deals both first-strike and regular combat damage.)\nEquip {2} ({2}: Attach to target creature you control. Equip only as a sorcery.)";
    CardDefinition {
        key: "mrd.fireshrieker",
        scryfall_id: "8da0fcc6-6209-4b8e-997d-ad3cc4ff0856",
        printed: PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::AddKeywords(Keywords::of(&[
                    Keyword::DoubleStrike,
                ]))],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))],
            name: "Fireshrieker".into(),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            mana_cost: Some(ManaCost::parse("{3}")),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn solemn_simulacrum() -> CardDefinition {
    let text_box = "When this creature enters, you may search your library for a basic land card, put that card onto the battlefield tapped, then shuffle.\nWhen this creature dies, you may draw a card.";
    CardDefinition {
        key: "mrd.solemn_simulacrum",
        scryfall_id: "00f9955f-a522-47bf-b064-92dd21a76b18",
        printed: PrintedCharacteristics {
            name: "Solemn Simulacrum".into(),
            mana_cost: Some(ManaCost::parse("{4}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Golem".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![
                Ability::when_enters(
                    TriggerSubject::This,
                    vec![Effect::choose_one(vec![
                        vec![Effect::search_library(
                            CardPredicate::basic_land(),
                            1.into(),
                            vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                        )],
                        vec![],
                    ])],
                ),
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::This),
                    intervening_if: None,
                    program: vec![Effect::choose_one(vec![
                        vec![Effect::draw_cards(1.into())],
                        vec![],
                    ])]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn viridian_joiner() -> CardDefinition {
    CardDefinition {
        key: "mrd.viridian_joiner",
        scryfall_id: "b50679df-bf82-4bb2-9fe3-8ebd7a9decde",
        printed: PrintedCharacteristics {
            name: "Viridian Joiner".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Druid".into()],
            power: Some(1),
            toughness: Some(2),

            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::AddMana {
                    mana: Mana::parse("G"),
                    amount: ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
                    until_end_of_combat: false,
                }],
                ..Default::default()
            }],
            text_box: "{T}: Add an amount of {G} equal to this creature's power.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
