//! Dominaria United Commander.

use managym_state::{
    ability::{Effect, ObjectSelector, PaymentCost},
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, PrintedCharacteristics,
        SacrificeCost,
    },
    mana::ManaCost,
    payment::How,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![the_ever_changing_dane()]
}

fn the_ever_changing_dane() -> CardDefinition {
    CardDefinition {
        key: "dmc.the_ever_changing_dane",
        scryfall_id: "a17c5b28-e7d1-4ca6-bf6b-0a4c8b757232",
        printed: PrintedCharacteristics {
            name: "The Ever-Changing 'Dane".into(),
            mana_cost: Some(ManaCost::parse("{W}{U}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Shapeshifter".into()],
            power: Some(3),
            toughness: Some(3),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}"),
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    predicate: CardPredicate::creature(),
                    another: true,
                    count: 1, attached_to_source: false, })],
                effects: vec![Effect::BecomeCopy {
                    what: ObjectSelector::This,
                    of: ObjectSelector::Paid(How::Sacrificed),
                    exceptions: vec![],
                    retain_ability: true,
                    duration: None,
                }],
                ..Default::default()
            }],
            text_box: "{1}, Sacrifice another creature: The Ever-Changing 'Dane becomes a copy of the sacrificed creature, except it has this ability.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
