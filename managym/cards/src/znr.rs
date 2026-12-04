//! Zendikar Rising.
use managym_state::ability::{
    Ability, Aggregate, Condition, Effect, EffectValue, ObjectProperty, ObjectSelector,
    PlayerSelector, Scope, TargetSpec, TriggerCondition, TriggerSubject,
};
use managym_state::card::{
    ActivatedAbilityDefinition, AdditionalCost, CardDefinition, CardType, CardTypes, Keyword,
    Keywords, ManaAbility, PrintedCharacteristics, ReplacementEffect,
};
use managym_state::effect::{CopyException, Modification};
use managym_state::mana::{Color, Mana, ManaCost};
use managym_state::permanent::CounterKind;
use managym_state::predicate::CardPredicate;

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        felidar_retreat(),
        gnarlid_colony(),
        feed_the_swarm(),
        spitfire_lagac(),
        crawling_barrens(),
        broken_wings(),
        highborn_vampire(),
        CardDefinition {
            key: "znr.marauding_blight_priest",
            scryfall_id: "730ddbcd-0814-4e22-85e9-78b0878324b6",
            printed: PrintedCharacteristics {
                name: "Marauding Blight-Priest".into(),
                mana_cost: Some(ManaCost::parse("{2}{B}")),
                types: CardTypes::new([CardType::Creature]),
                subtypes: vec!["Vampire".into(), "Cleric".into()],
                power: Some(3),
                toughness: Some(2),
                abilities: vec![Ability::when_you_gain_life(Effect::LoseLife {
                    player: PlayerSelector::EachOpponent,
                    amount: EffectValue::Fixed(1),
                })],
                text_box: "Whenever you gain life, each opponent loses 1 life.".into(),
                ..Default::default()
            },
            ..Default::default()
        },
        nullpriest_of_oblivion(),
        glasspool_mimic(),
    ]
}

fn felidar_retreat() -> CardDefinition {
    let text_box = "Landfall — Whenever a land you control enters, choose one —\n• Create a 2/2 white Cat Beast creature token.\n• Put a +1/+1 counter on each creature you control. Those creatures gain vigilance until end of turn.";
    let your_creatures = || ObjectSelector::each_you_control(CardPredicate::creature());
    CardDefinition {
        key: "znr.felidar_retreat",
        scryfall_id: "45340647-4d3e-4be1-b0e6-e40cc56a438b",
        printed: PrintedCharacteristics {
            name: "Felidar Retreat".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate {
                    card_type: Some(CardType::Land),
                    ..Default::default()
                }),
                vec![Effect::TriggerModes {
                    min: 0,
                    up_to: None,
                    unchosen: false,
                    modes: vec![
                        vec![Effect::create_tokens("token.cat_beast_2_2_w", 1)],
                        vec![
                            Effect::put_counters(your_creatures(), CounterKind::PlusOnePlusOne, 1),
                            Effect::until_end_of_turn(
                                your_creatures(),
                                Modification::AddKeywords(Keywords::of(&[Keyword::Vigilance])),
                            ),
                        ],
                    ],
                }],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn feed_the_swarm() -> CardDefinition {
    let text_box = "Destroy target creature or enchantment an opponent controls. You lose life equal to that permanent's mana value.";
    let target = || {
        ObjectSelector::Target(TargetSpec::PermanentOpponentControls {
            predicate: CardPredicate {
                card_types_any: vec![CardType::Creature, CardType::Enchantment],
                ..Default::default()
            },
        })
    };
    CardDefinition {
        key: "znr.feed_the_swarm",
        scryfall_id: "f6b2eba7-862a-4efd-9f65-065fb2070855",
        printed: PrintedCharacteristics {
            name: "Feed the Swarm".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::destroy(target()),
                // The permanent as it is, or as it last existed once destroyed.
                Effect::LoseLife {
                    player: PlayerSelector::You,
                    amount: target().property(ObjectProperty::ManaValue, Aggregate::Sum),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn highborn_vampire() -> CardDefinition {
    CardDefinition {
        key: "znr.highborn_vampire",
        scryfall_id: "24c40082-516e-4381-a4cc-e61c5a9a6cac",
        printed: PrintedCharacteristics {
            name: "Highborn Vampire".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into(), "Warrior".into()],
            power: Some(4),
            toughness: Some(3),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn broken_wings() -> CardDefinition {
    CardDefinition {
        key: "znr.broken_wings",
        scryfall_id: "c0fc2dfd-85b0-4add-be18-b39549235921",
        printed: PrintedCharacteristics {
            name: "Broken Wings".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::destroy(ObjectSelector::Target(
                TargetSpec::Permanent {
                    predicate: CardPredicate {
                        any_of: vec![
                            CardPredicate {
                                card_types_any: vec![CardType::Artifact, CardType::Enchantment],
                                ..Default::default()
                            },
                            CardPredicate {
                                keyword: Some(Keyword::Flying),
                                ..CardPredicate::creature()
                            },
                        ],
                        ..Default::default()
                    },
                },
            ))],
            text_box: "Destroy target artifact, enchantment, or creature with flying.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn crawling_barrens() -> CardDefinition {
    let text_box = "{T}: Add {C}.\n{4}: Put two +1/+1 counters on this land. Then you may have it become a 0/0 Elemental creature until end of turn. It's still a land.";
    CardDefinition {
        key: "znr.crawling_barrens",
        scryfall_id: "7bd0e025-7a75-4641-a51a-27df9dcde05f",
        printed: PrintedCharacteristics {
            name: "Crawling Barrens".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("C"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}"),
                effects: vec![
                    Effect::put_counters(
                        ObjectSelector::ExactSource,
                        CounterKind::PlusOnePlusOne,
                        2,
                    ),
                    Effect::Modal {
                        modes: vec![
                            vec![
                                Effect::until_end_of_turn(
                                    ObjectSelector::ExactSource,
                                    Modification::BecomeCreature,
                                ),
                                Effect::until_end_of_turn(
                                    ObjectSelector::ExactSource,
                                    Modification::AddSubtypes(vec!["Elemental".into()]),
                                ),
                                Effect::until_end_of_turn(
                                    ObjectSelector::ExactSource,
                                    Modification::base_pt(Some(0), Some(0)),
                                ),
                            ],
                            vec![],
                        ],
                    },
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spitfire_lagac() -> CardDefinition {
    let text_box = "Landfall — Whenever a land you control enters, this creature deals 1 damage to each opponent.";
    CardDefinition {
        key: "znr.spitfire_lagac",
        scryfall_id: "47f26493-812f-4c14-91c4-d2ab549a7b8a",
        printed: PrintedCharacteristics {
            name: "Spitfire Lagac".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Lizard".into()],
            power: Some(3),
            toughness: Some(4),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate {
                    card_type: Some(CardType::Land),
                    ..Default::default()
                }),
                vec![Effect::DealDamageToPlayer {
                    by: None,
                    player: PlayerSelector::EachOpponent,
                    amount: 1.into(),
                }],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn nullpriest_of_oblivion() -> CardDefinition {
    let text_box = "Kicker {3}{B} (You may pay an additional {3}{B} as you cast this spell.)\nLifelink\nMenace (This creature can't be blocked except by two or more creatures.)\nWhen this creature enters, if it was kicked, return target creature card from your graveyard to the battlefield.";
    CardDefinition {
        key: "znr.nullpriest_of_oblivion",
        scryfall_id: "086fc7fb-efcf-4676-8455-39b63edaec6a",
        printed: PrintedCharacteristics {
            name: "Nullpriest of Oblivion".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into(), "Cleric".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Lifelink, Keyword::Menace]),
            additional_costs: vec![AdditionalCost::Kicker(ManaCost::parse("{3}{B}"))],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                intervening_if: Some(Condition::Kicked),
                effects: vec![Effect::put_onto_battlefield(
                    ObjectSelector::Target(TargetSpec::GraveyardCardYouOwn {
                        predicate: CardPredicate::creature(),
                    }),
                    false,
                )],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gnarlid_colony() -> CardDefinition {
    use managym_state::card::{
        EntryScope, ReplacementEffect, StaticAbility, StaticKeywordGrant, StaticScope,
    };
    CardDefinition {
key: "znr.gnarlid_colony",
scryfall_id: "7327289d-eed8-44b1-8495-7172e2b49d5f",
printed: PrintedCharacteristics {
name: "Gnarlid Colony".into(),
mana_cost: Some(ManaCost::parse("{1}{G}")),
types: CardTypes::new([CardType::Creature]),
subtypes: vec!["Beast".into()],
power: Some(2),
toughness: Some(2),
additional_costs: vec![AdditionalCost::Kicker(ManaCost::parse("{2}{G}"))],
replacement_effects: vec![ReplacementEffect::EntersWithCounters { on: EntryScope::This, kind: CounterKind::PlusOnePlusOne, count: 2.into(), condition: Some(Condition::Kicked) }],
statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
scope: StaticScope::YouControl(CardPredicate { with_counter: Some(CounterKind::PlusOnePlusOne), ..CardPredicate::creature() }),
keywords: Keywords::of(&[Keyword::Trample]), condition: None,
})],
text_box: "Kicker {2}{G} (You may pay an additional {2}{G} as you cast this spell.)\nIf this creature was kicked, it enters with two +1/+1 counters on it.\nEach creature you control with a +1/+1 counter on it has trample. (It can deal excess combat damage to the player or planeswalker it's attacking.)".into(),
..Default::default()
},
..Default::default()
}
}

fn glasspool_mimic() -> CardDefinition {
    let back_text = "This land enters tapped.\n{T}: Add {U}.";
    let text_box = "You may have this creature enter as a copy of a creature you control, except it's a Shapeshifter Rogue in addition to its other types.";
    CardDefinition {
        key: "znr.glasspool_mimic",
        scryfall_id: "5adcb500-8c77-4925-8e2c-1243502827d1",
        printed: PrintedCharacteristics {
            name: "Glasspool Mimic".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Shapeshifter".into(), "Rogue".into()],
            power: Some(0),
            toughness: Some(0),
            modal_back: true,
            replacement_effects: vec![ReplacementEffect::EntersAsCopy {
                on: managym_state::card::EntryCopyScope::This {
                    scope: Scope::YouControl,
                    predicate: CardPredicate::creature(),
                },
                exceptions: vec![CopyException::AddSubtypes(vec![
                    "Shapeshifter".into(),
                    "Rogue".into(),
                ])],
                additional_counters: None,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Glasspool Shore".into(),
            types: CardTypes::new([CardType::Land]),
            replacement_effects: vec![ReplacementEffect::EntersTapped],
            mana_abilities: vec![ManaAbility {
                mana: Mana::single(Color::Blue),
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}
