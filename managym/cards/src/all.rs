//! Alliances.
use managym_state::{
    ability::{Ability, Effect, ObjectSelector, TargetSpec, TriggerCondition, TriggerSubject},
    card::{CardDefinition, CardType, CardTypes, PrintedCharacteristics},
    mana::ManaCost,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![false_demise()]
}

fn false_demise() -> CardDefinition {
    let text_box = "Enchant creature\nWhen enchanted creature dies, return that card to the battlefield under your control.";
    CardDefinition {
        key: "all.false_demise",
        scryfall_id: "69773e2b-bfee-449d-b8e8-5646442f5487",
        printed: PrintedCharacteristics {
            name: "False Demise".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(TargetSpec::creature())],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::Attached,
                },
                intervening_if: None,
                effects: vec![Effect::put_onto_battlefield(
                    ObjectSelector::Triggering,
                    false,
                )],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
