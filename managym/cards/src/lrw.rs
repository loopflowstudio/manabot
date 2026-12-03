//! Lorwyn.
use managym_state::ability::PaymentCost;
use managym_state::payment::How;
use managym_state::{
    ability::{Ability, Effect, TriggerSubject},
    card::{
        ActivatedAbilityDefinition, AdditionalCost, CardDefinition, CardType, CardTypes,
        PrintedCharacteristics, StaticAbility, StaticScope,
    },
    effect::Modification,
    mana::ManaCost,
    predicate::CardPredicate,
};
pub(super) fn cards() -> Vec<CardDefinition> {
    vec![imperious_perfect(), silvergill_adept()]
}

fn imperious_perfect() -> CardDefinition {
    let text_box = "Other Elves you control get +1/+1.\n{G}, {T}: Create a 1/1 green Elf Warrior creature token.";
    CardDefinition {
        key: "lrw.imperious_perfect",
        scryfall_id: "706fce74-fed9-4bf7-949d-7df6bef29238",
        printed: PrintedCharacteristics {
            name: "Imperious Perfect".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Warrior".into()],
            power: Some(2),
            toughness: Some(2),
            statics: vec![StaticAbility::continuous(
                StaticScope::OtherYouControl(CardPredicate::subtype("Elf")),
                None,
                vec![Modification::pump(1, 1)],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{G}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::create_tokens("token.elf_warrior_1_1_g", 1)],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn silvergill_adept() -> CardDefinition {
    CardDefinition {
        key: "lrw.silvergill_adept",
        scryfall_id: "9e07a38a-2d88-4b01-9634-f24cbc8d96d6",
        printed: PrintedCharacteristics {
            name: "Silvergill Adept".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Merfolk".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(1),
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::AnyOf(vec![
                PaymentCost::Reveal(CardPredicate::subtype("Merfolk")),
                PaymentCost::Mana(ManaCost::parse("{3}")),
            ]))],
            abilities: vec![Ability::when_enters(TriggerSubject::This, vec![Effect::draw_cards(1.into())])],
            text_box: "As an additional cost to cast this spell, reveal a Merfolk card from your hand or pay {3}.
When this creature enters, draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
