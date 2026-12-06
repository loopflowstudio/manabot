//! Shadows over Innistrad.
use managym_state::ability::ObjectClause;
use managym_state::ability::PlayerQuantity;
use managym_state::{
    ability::{
        Ability, Actor, Condition, Effect, EffectValue, ObjectSelector, PlayerSelector,
        TriggerCondition, TriggerSubject, TurnStep,
    },
    card::{
        CardDefinition, CardType, CardTypes, Keyword, Keywords, PrintedCharacteristics,
        ReplacementEffect, StaticAbility,
    },
    mana::ManaCost,
    permanent::CounterKind,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        altered_ego(),
        crow_of_dark_tidings(),
        fevered_visions(),
        tireless_tracker(),
    ]
}

fn altered_ego() -> CardDefinition {
    CardDefinition {
        key: "soi.altered_ego",
        scryfall_id: "c05da08d-8fac-47bc-80d8-78a80d1463d2",
        printed: PrintedCharacteristics {
            name: "Altered Ego".into(),
            mana_cost: Some(ManaCost::parse("{X}{2}{G}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Shapeshifter".into()],
            power: Some(0),
            toughness: Some(0),
            statics: vec![StaticAbility::CantBeCountered],
            replacement_effects: vec![ReplacementEffect::EntersAsCopy {
                on: managym_state::card::EntryCopyScope::This(ObjectClause::creature()),
                exceptions: vec![],
                additional_counters: Some((CounterKind::PlusOnePlusOne, EffectValue::X)),
            }],
            text_box: "This spell can't be countered.\nYou may have this creature enter as a copy of any creature on the battlefield, except it enters with X additional +1/+1 counters on it.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tireless_tracker() -> CardDefinition {
    let text_box = "Landfall — Whenever a land you control enters, investigate. (Create a Clue token. It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")\nWhenever you sacrifice a Clue, put a +1/+1 counter on this creature.";

    CardDefinition {
        key: "soi.tireless_tracker",
        scryfall_id: "ee8e9928-d9b2-4570-adb8-44b34115decd",
        printed: PrintedCharacteristics {
            name: "Tireless Tracker".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Scout".into()],
            power: Some(3),
            toughness: Some(2),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::you_control(CardPredicate {
                            card_type: Some(CardType::Land),
                            ..Default::default()
                        }),
                        per: managym_state::ability::Per::Object,
                    },
                    program: vec![Effect::create_tokens("token.clue", 1)].into(),
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::Sacrificed {
                        subject: TriggerSubject::you_control(CardPredicate {
                            subtype: Some("Clue".into()),
                            ..Default::default()
                        }),
                    },
                    program: vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::PlusOnePlusOne,
                        1,
                    )]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fevered_visions() -> CardDefinition {
    let text_box = "At the beginning of each player's end step, that player draws a card. If the player is your opponent and has four or more cards in hand, this enchantment deals 2 damage to that player.";
    let that_player = |effects| Effect::ForPlayer {
        player: PlayerSelector::TriggeringPlayer,
        effects,
    };
    CardDefinition {
        key: "soi.fevered_visions",
        scryfall_id: "3ee3fc2b-c2e4-421d-ac1d-6a111bb44f44",
        printed: PrintedCharacteristics {
            name: "Fevered Visions".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::AnyPlayer),
                program: vec![
                    that_player(vec![Effect::draw_cards(EffectValue::Fixed(1))]),
                    // It is the step's active player, so an opponent only off your turn.
                    Effect::If {
                        condition: Condition::YourTurn,
                        then: vec![],
                        otherwise: vec![that_player(vec![Effect::If {
                            condition: Condition::at_least(
                                EffectValue::player(
                                    PlayerSelector::You,
                                    PlayerQuantity::CardsInHand,
                                ),
                                4,
                            ),
                            then: vec![Effect::DealDamageToPlayer {
                                by: None,
                                player: PlayerSelector::You,
                                amount: EffectValue::Fixed(2),
                            }],
                            otherwise: vec![],
                        }])],
                    },
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn crow_of_dark_tidings() -> CardDefinition {
    let text_box = "Flying\nWhen this creature enters or dies, mill two cards. (Put the top two cards of your library into your graveyard.)";
    CardDefinition {
        key: "soi.crow_of_dark_tidings",
        scryfall_id: "14e4d1b5-72de-4062-9fdd-e9bfd655ee79",
        printed: PrintedCharacteristics {
            name: "Crow of Dark Tidings".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Zombie".into(), "Bird".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![
                Ability::when_enters(
                    TriggerSubject::This,
                    vec![Effect::MillCards {
                        count: EffectValue::Fixed(2),
                        target: None,
                        player: None,
                    }],
                ),
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::dies(TriggerSubject::This),
                    program: vec![Effect::MillCards {
                        count: EffectValue::Fixed(2),
                        target: None,
                        player: None,
                    }]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
