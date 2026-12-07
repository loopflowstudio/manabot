//! Prophecy.
use managym_state::{
    ability::{
        Ability, Actor, Effect, EffectValue, PaymentCost, PlayerSelector, TriggerCondition,
    },
    card::{CardDefinition, CardType, CardTypes, PrintedCharacteristics},
    mana::ManaCost,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![rhystic_study()]
}

fn rhystic_study() -> CardDefinition {
    let text_box = "Whenever an opponent casts a spell, you may draw a card unless that player pays {1}.";
    let you_may_draw = Effect::choose_one(vec![
        vec![Effect::draw_cards(EffectValue::Fixed(1))],
        vec![],
    ]);
    CardDefinition {
        key: "pcy.rhystic_study",
        scryfall_id: "3394cefd-a3c6-4917-8f46-234e441ecfb6",
        printed: PrintedCharacteristics {
            name: "Rhystic Study".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            // The caster decides whether to pay; unpaid, the Study's
            // controller (the caster's opponent in 1v1) may draw.
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::casts(Actor::Opponent, CardPredicate::default()),
                program: vec![Effect::ForPlayer {
                    player: PlayerSelector::TriggeringPlayer,
                    effects: vec![Effect::OptionalPayment {
                        cost: PaymentCost::Mana(ManaCost::parse("{1}")),
                        if_paid: vec![],
                        if_declined: vec![Effect::ForPlayer {
                            player: PlayerSelector::TriggeringPlayersOpponents,
                            effects: vec![you_may_draw],
                        }],
                    }],
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
