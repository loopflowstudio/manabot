//! Dissension.
use managym_state::ability::{
    Ability, Actor, Aggregate, Effect, LibraryEnd, ObjectProperty, ObjectSelector, PaymentCost,
    Per, PlayerSelector, TargetRelation, TargetRequirement, TargetSpec, TriggerCondition,
    TriggerSubject, Whose,
};
use managym_state::card::{
    ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, EntryScope, Keyword, Keywords,
    PrintedCharacteristics, ReplacementEffect,
};
use managym_state::effect::{EffectDuration, Modification};
use managym_state::mana::ManaCost;
use managym_state::payment::How;
use managym_state::permanent::CounterKind;
use managym_state::predicate::CardPredicate;

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        trygon_predator(),
        spell_snare(),
        macabre_waltz(),
        condemn(),
        loaming_shaman(),
        cytoplast_manipulator(),
    ]
}

fn condemn() -> CardDefinition {
    let text_box = "Put target attacking creature on the bottom of its owner's library. Its controller gains life equal to its toughness.";
    let attacker = TargetSpec::permanent(CardPredicate {
        attacking: true,
        ..CardPredicate::creature()
    });
    CardDefinition {
        key: "dis.condemn",
        scryfall_id: "58d4f5a0-b2d0-4a60-b1e1-bb2140abfd6d",
        printed: PrintedCharacteristics {
            name: "Condemn".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Instant]),
            targeting: vec![TargetRequirement::one(attacker.clone())],
            spell_effects: vec![
                Effect::put_in_library(
                    ObjectSelector::Target(attacker.clone()),
                    LibraryEnd::Bottom,
                ),
                Effect::ForPlayer {
                    player: PlayerSelector::TargetController,
                    effects: vec![Effect::gain_life(
                        ObjectSelector::Target(attacker)
                            .property(ObjectProperty::Toughness, Aggregate::Sum),
                    )],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn trygon_predator() -> CardDefinition {
    let text_box = "Flying\nWhenever this creature deals combat damage to a player, you may destroy target artifact or enchantment that player controls.";
    // Combat damage reaches only the defending player, so in a two-player
    // game "that player" is the opponent.
    let theirs = || {
        TargetSpec::permanent_opponent_controls(CardPredicate {
            card_types_any: vec![CardType::Artifact, CardType::Enchantment],
            ..Default::default()
        })
    };
    CardDefinition {
        key: "dis.trygon_predator",
        scryfall_id: "f31f54bf-7bf0-48f0-853d-1468713784eb",
        printed: PrintedCharacteristics {
            name: "Trygon Predator".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Beast".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::This,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(theirs()),
                    // "You may": the catalog's zero-cost optional payment.
                    effects: vec![Effect::OptionalPayment {
                        cost: PaymentCost::Mana(ManaCost::default()),
                        if_paid: vec![Effect::destroy(ObjectSelector::Target(theirs()))],
                        if_declined: vec![],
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

fn macabre_waltz() -> CardDefinition {
    let spec = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    let text_box = "Return up to two target creature cards from your graveyard to your hand, then discard a card.";
    CardDefinition {
        key: "dis.macabre_waltz",
        scryfall_id: "d9cd7bc3-73ba-4364-84b2-9954648cd8a9",
        printed: PrintedCharacteristics {
            name: "Macabre Waltz".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::return_to_hand(ObjectSelector::Targets(spec.clone())),
                Effect::discard(),
            ],
            targeting: vec![TargetRequirement::up_to(2, spec)],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn loaming_shaman() -> CardDefinition {
    CardDefinition {
        key: "dis.loaming_shaman",
        scryfall_id: "e34b3f97-1c00-4ad2-a28d-6f064f499761",
        printed: PrintedCharacteristics {
            name: "Loaming Shaman".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Centaur".into(), "Shaman".into()],
            power: Some(3),
            toughness: Some(2),
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![
                    Effect::TargetClause {
                        requirement: TargetRequirement::one(TargetSpec::player()),
                        effects: Vec::new(),
                    },
                    Effect::TargetClause {
                        requirement: TargetRequirement {
                            relation: Some(TargetRelation::OwnedByEarlier(0)),
                            ..TargetRequirement::up_to(
                                TargetRequirement::ANY_NUMBER,
                                TargetSpec::graveyard_card(CardPredicate::default()),
                            )
                        },
                        effects: vec![Effect::ShuffleIntoLibrary {
                            player: PlayerSelector::TargetClause(0),
                            what: ObjectSelector::ClauseTarget(1),
                        }],
                    },
                ],
            )],
            text_box: "When this creature enters, target player shuffles any number of target cards from their graveyard into their library.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cytoplast_manipulator() -> CardDefinition {
    let text_box = "Graft 2 (This creature enters with two +1/+1 counters on it. Whenever another creature enters, you may move a +1/+1 counter from this creature onto it.)\n{U}, {T}: Gain control of target creature with a +1/+1 counter on it for as long as this creature remains on the battlefield.";
    let countered = || {
        TargetSpec::permanent(CardPredicate {
            with_counter: Some(CounterKind::PlusOnePlusOne),
            ..CardPredicate::creature()
        })
    };
    CardDefinition {
        key: "dis.cytoplast_manipulator",
        scryfall_id: "cfb6b06d-b132-44e9-a743-61187afb6152",
        printed: PrintedCharacteristics {
            name: "Cytoplast Manipulator".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Wizard".into(), "Mutant".into()],
            power: Some(0),
            toughness: Some(0),
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                on: EntryScope::This,
                kind: CounterKind::PlusOnePlusOne,
                count: 2.into(),
                condition: None,
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::Matching {
                        whose: Whose::ANY,
                        predicate: Box::new(CardPredicate::creature()),
                        another: true,
                    },
                    per: Per::Object,
                },
                intervening_if: None,
                // "You may": the catalog's zero-cost optional payment.
                program: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::default()),
                    if_paid: vec![Effect::MoveCounters {
                        from: ObjectSelector::This,
                        to: ObjectSelector::Triggering,
                        kind: CounterKind::PlusOnePlusOne,
                        count: 1.into(),
                    }],
                    if_declined: vec![],
                }]
                .into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{U}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::ApplyContinuous {
                    affected: ObjectSelector::Target(countered()),
                    modification: Modification::Control,
                    duration: EffectDuration::WhileSourceOnBattlefield,
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spell_snare() -> CardDefinition {
    CardDefinition {
        key: "dis.spell_snare",
        scryfall_id: "35554fdf-c70a-4baa-a35a-414caa9978be",
        printed: PrintedCharacteristics {
            name: "Spell Snare".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Counter {
                what: ObjectSelector::Target(TargetSpec::spell_matching(CardPredicate {
                    min_mana_value: Some(2),
                    max_mana_value: Some(2),
                    ..Default::default()
                })),
                exile_if: None,
            }],
            text_box: "Counter target spell with mana value 2.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
