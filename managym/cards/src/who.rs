//! Doctor Who.
use managym_state::ability::Scope;
use managym_state::card::{
    CardDefinition, CardType, CardTypes, EntryCopyScope, PrintedCharacteristics, ReplacementEffect,
    StaticAbility,
};
use managym_state::effect::CopyException;
use managym_state::mana::ManaCost;
use managym_state::predicate::CardPredicate;

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![flesh_duplicate()]
}

fn flesh_duplicate() -> CardDefinition {
    let text_box = "You may have this creature enter as a copy of any creature on the battlefield, except it has vanishing 3 if that creature doesn't have vanishing. (A permanent with vanishing 3 enters with three time counters on it. At the beginning of your upkeep, remove a time counter from it. When the last is removed, sacrifice it.)";
    CardDefinition {
        key: "who.flesh_duplicate",
        scryfall_id: "512e9bd2-77b9-4c1c-8d30-e6249dbd930e",
        printed: PrintedCharacteristics {
            name: "Flesh Duplicate".into(),
            mana_cost: Some(ManaCost::parse("{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Shapeshifter".into(), "Rebel".into()],
            power: Some(0),
            toughness: Some(0),
            replacement_effects: vec![ReplacementEffect::EntersAsCopy {
                on: EntryCopyScope::This {
                    scope: Scope::Battlefield,
                    predicate: CardPredicate::creature(),
                },
                exceptions: vec![CopyException::GrantStaticIfAbsent(Box::new(
                    StaticAbility::Vanishing(3),
                ))],
                additional_counters: None,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
