//! Murders at Karlov Manor Commander.
use managym_state::{
    ability::{
        Ability, Actor, AttackSize, AttackedKind, Effect, Per, SpellTargetFilter, TriggerCondition,
        TriggerSubject,
    },
    card::{CardDefinition, CardType, CardTypes, PrintedCharacteristics, ReplacementEffect},
    mana::ManaCost,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![trouble_in_pairs()]
}

fn trouble_in_pairs() -> CardDefinition {
    let draw = || vec![Effect::draw_cards(1.into())].into();
    CardDefinition {
        key: "mkc.trouble_in_pairs",
        scryfall_id: "0dd4d070-38cf-4517-8152-84c9fcf2c984",
        printed: PrintedCharacteristics {
            name: "Trouble in Pairs".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            replacement_effects: vec![ReplacementEffect::SkipExtraTurn {
                who: Actor::Opponent,
            }],
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::Attacks {
                        subject: TriggerSubject::matching(
                            Actor::Opponent,
                            CardPredicate::creature(),
                            false,
                        ),
                        per: Per::Batch,
                        attackers: AttackSize::AtLeastAtDefender(2),
                        attacked: Actor::You,
                        attacked_kind: AttackedKind::Player,
                        nth: None,
                    },
                    intervening_if: None,
                    program: draw(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::Draws {
                        who: Actor::Opponent,
                        nth: Some(2),
                    },
                    intervening_if: None,
                    program: draw(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::Casts {
                        owner: Default::default(),
                        who: Actor::Opponent,
                        predicate: CardPredicate::default(),
                        nth: Some(2),
                        targets: SpellTargetFilter::Any,
                        cast_from: None,
                        cast_outside_hand: false,
                    },
                    intervening_if: None,
                    program: draw(),
                },
            ],
            text_box: "If an opponent would begin an extra turn, that player skips that turn instead.\nWhenever an opponent attacks you with two or more creatures, draws their second card each turn, or casts their second spell each turn, you draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
