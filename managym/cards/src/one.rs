//! Phyrexia: All Will Be One.
use managym_state::permission::PlayDuration;
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, Effect, EffectValue, ObjectProperty, ObjectSelector,
        PaymentCost, Per, TargetSpec, TriggerCondition, TriggerSubject,
    },
    card::{
        CardDefinition, CardType, CardTypes, Keyword, Keywords, PrintedCharacteristics,
        StaticAbility,
    },
    effect::Modification,
    mana::ManaCost,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        ovika_enigma_goliath(),
        offer_immortality(),
        blazing_crescendo(),
        all_will_be_one(),
    ]
}

fn ovika_enigma_goliath() -> CardDefinition {
    let text_box = "Flying\nWard—{3}, Pay 3 life.\nWhenever you cast a noncreature spell, create X 1/1 red Phyrexian Goblin creature tokens, where X is the mana value of that spell. They gain haste until end of turn.";
    CardDefinition {
        key: "one.ovika_enigma_goliath",
        scryfall_id: "b298cf34-7aa5-4f97-a86c-7f28d2113b87",
        printed: PrintedCharacteristics {
            name: "Ovika, Enigma Goliath".into(),
            mana_cost: Some(ManaCost::parse("{5}{U}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Phyrexian".into(), "Nightmare".into()],
            power: Some(6),
            toughness: Some(6),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::Ward(PaymentCost::All(vec![
                PaymentCost::Mana(ManaCost::parse("{3}")),
                PaymentCost::Life(3),
            ]))],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                program: vec![
                    Effect::create_tokens(
                        "token.phyrexian_goblin_1_1_r",
                        ObjectSelector::Triggering
                            .property(ObjectProperty::ManaValue, Aggregate::Sum),
                    ),
                    Effect::until_end_of_turn(
                        ObjectSelector::CreatedThisWay,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                    ),
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn offer_immortality() -> CardDefinition {
    let text_box = "Target creature gains deathtouch and indestructible until end of turn. (Damage and effects that say \"destroy\" don't destroy it.)";
    CardDefinition {
        key: "one.offer_immortality",
        scryfall_id: "b0aac10a-6d47-4a6c-8a10-2b7c06f3ff32",
        printed: PrintedCharacteristics {
            name: "Offer Immortality".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                Modification::AddKeywords(Keywords::of(&[
                    Keyword::Deathtouch,
                    Keyword::Indestructible,
                ])),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn blazing_crescendo() -> CardDefinition {
    let mut effects = vec![Effect::until_end_of_turn(
        ObjectSelector::Target(TargetSpec::creature()),
        Modification::pump(3, 1),
    )];
    effects.extend(Effect::exile_top_to_play(
        1,
        PlayDuration::ThroughYourNextTurn,
    ));
    let text_box = "Target creature gets +3/+1 until end of turn.\nExile the top card of your library. Until the end of your next turn, you may play that card.";
    CardDefinition {
        key: "one.blazing_crescendo",
        scryfall_id: "d6bfc16a-2871-40a4-b279-636b80491a06",
        printed: PrintedCharacteristics {
            name: "Blazing Crescendo".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: effects,
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn all_will_be_one() -> CardDefinition {
    let text_box = "Whenever you put one or more counters on a permanent or player, this enchantment deals that much damage to target opponent, creature an opponent controls, or planeswalker an opponent controls.";
    CardDefinition {
        key: "one.all_will_be_one",
        scryfall_id: "6d75e1f4-bd63-428e-8e6e-131594b3ba44",
        printed: PrintedCharacteristics {
            name: "All Will Be One".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::PutsCountersOn {
                    who: Actor::You,
                    kind: None,
                    subject: TriggerSubject::any(CardPredicate::default()),
                    per: Per::Object,
                    players: true,
                },
                intervening_if: None,
                program: vec![Effect::deal_damage(
                    EffectValue::TriggeringAmount,
                    ObjectSelector::Target(TargetSpec {
                        players: Some(Actor::Opponent),
                        ..TargetSpec::permanent_opponent_controls(CardPredicate {
                            any_of: vec![
                                CardPredicate::creature(),
                                CardPredicate::card_type(CardType::Planeswalker),
                            ],
                            ..Default::default()
                        })
                    }),
                )]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
