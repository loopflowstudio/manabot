//! Kamigawa: Neon Dynasty.
use managym_state::ability::PaymentCost;
use managym_state::payment::How;
use managym_state::{
    ability::{Ability, Effect, ObjectSelector, PlayerSelector, TriggerSubject},
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, EntryChoiceKind,
        ManaAbility, PrintedCharacteristics, ReplacementEffect,
    },
    mana::{CreatureManaPurpose, Mana, ManaCost},
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![secluded_courtyard(), uncharted_haven(), virus_beetle()]
}

fn uncharted_haven() -> CardDefinition {
    let text_box = "This land enters tapped. As it enters, choose a color.\n{T}: Add one mana of the chosen color.";
    CardDefinition {
        key: "neo.uncharted_haven",
        scryfall_id: "1d4ad89a-3a00-4bf4-a357-4a8a089d4a82",
        printed: PrintedCharacteristics {
            name: "Uncharted Haven".into(),
            types: CardTypes::new([CardType::Land]),
            replacement_effects: vec![
                ReplacementEffect::enters_tapped(),
                ReplacementEffect::AsEntersChoose {
                    kind: EntryChoiceKind::Color,
                    look_at_opponent_hand: false,
                },
            ],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::AddOneColorManaValue {
                    amount: 1.into(),
                    chosen_color: true,
                    restriction: None,
                    creature_purposes: vec![],
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn secluded_courtyard() -> CardDefinition {
    let text_box = "As this land enters, choose a creature type.\n{T}: Add {C}.\n{T}: Add one mana of any color. Spend this mana only to cast a creature spell of the chosen type or activate an ability of a creature source of the chosen type.";
    CardDefinition {
        key: "neo.secluded_courtyard",
        scryfall_id: "0539b1a5-8704-476f-ba1f-2fe01190e157",
        printed: PrintedCharacteristics {
            name: "Secluded Courtyard".into(),
            types: CardTypes::new([CardType::Land]),
            replacement_effects: vec![ReplacementEffect::AsEntersChoose {
                kind: EntryChoiceKind::CreatureType,
                look_at_opponent_hand: false,
            }],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("C"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::AddOneColorManaValue {
                    amount: 1.into(),
                    chosen_color: false,
                    restriction: None,
                    creature_purposes: vec![
                        CreatureManaPurpose::Cast,
                        CreatureManaPurpose::Activate,
                    ],
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn virus_beetle() -> CardDefinition {
    CardDefinition {
        key: "neo.virus_beetle",
        scryfall_id: "488ee202-0d28-4cc0-8a7d-644d9878e952",
        printed: PrintedCharacteristics {
            name: "Virus Beetle".into(),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            subtypes: vec!["Insect".into()],
            power: Some(1),
            toughness: Some(1),
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::Discard {
                    what: ObjectSelector::Players(PlayerSelector::EachOpponent),
                    count: 1.into(),
                }],
            )],
            text_box: "When this creature enters, each opponent discards a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
