//! Core Set 2021.
use managym_state::ability::Modes;
use managym_state::ability::{
    Ability, Actor, Aggregate, Condition, Effect, EffectValue, ObjectProperty, ObjectSelector,
    PaymentCost, PlayerSelector, TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject,
    TurnCount,
};
use managym_state::card::{
    ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, EntryScope, Keyword, Keywords,
    PrintedCharacteristics, ReplacementEffect, StaticAbility, StaticKeywordGrant, StaticScope,
};
use managym_state::cost_modification::{CostModification, CostSubject};
use managym_state::effect::Modification;
use managym_state::mana::ManaCost;
use managym_state::payment::How;
use managym_state::permanent::CounterKind;
use managym_state::predicate::CardPredicate;

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        wildwood_scourge(),
        garruks_uprising(),
        heartfire_immolator(),
        mazemind_tome(),
        primal_might(),
        sanguine_indulgence(),
        shipwreck_dowser(),
        sublime_epiphany(),
    ]
}

fn sublime_epiphany() -> CardDefinition {
    let nonland = TargetSpec::permanent(CardPredicate::nonland());
    let clause = |spec, effect| Effect::TargetClause {
        requirement: TargetRequirement::one(spec),
        effects: vec![effect],
    };
    let clauses = [
        clause(
            TargetSpec::spell(),
            Effect::Counter {
                what: ObjectSelector::Target(TargetSpec::spell()),
                exile_if: None,
            },
        ),
        clause(
            TargetSpec::ability(),
            Effect::Counter {
                what: ObjectSelector::Target(TargetSpec::ability()),
                exile_if: None,
            },
        ),
        clause(
            nonland.clone(),
            Effect::return_to_hand(ObjectSelector::Target(nonland)),
        ),
        clause(
            TargetSpec::creature_you_control(),
            Effect::CreateTokenCopy {
                count: 1.into(),
                of: ObjectSelector::Target(TargetSpec::creature_you_control()),
                exceptions: vec![],
                tapped: false,
                tapped_and_attacking: false,
            },
        ),
        clause(
            TargetSpec::player(),
            Effect::ForPlayer {
                player: PlayerSelector::Target(Box::new(TargetSpec::player())),
                effects: vec![Effect::draw_cards(1.into())],
            },
        ),
    ];
    CardDefinition {
        key: "m21.sublime_epiphany",
        scryfall_id: "ad1bcb44-a562-4f66-b862-6d0ef3546ab4",
        printed: PrintedCharacteristics {
            name: "Sublime Epiphany".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Modal(Modes {
                min: 1,
                up_to: Some(5.into()),
                modes: clauses.into_iter().map(|clause| vec![clause]).collect(),
                unchosen: false,
                unchosen_this_turn: false,
                allow_repeat: false,
                when_kicked: None,
                costs: Vec::new(),
            })],
            text_box: "Choose one or more —\n• Counter target spell.\n• Counter target activated or triggered ability.\n• Return target nonland permanent to its owner's hand.\n• Create a token that's a copy of target creature you control.\n• Target player draws a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn primal_might() -> CardDefinition {
    let text_box = "Target creature you control gets +X/+X until end of turn. Then it fights up to one target creature you don't control. (Each deals damage equal to its power to the other.)";
    CardDefinition {
        key: "m21.primal_might",
        scryfall_id: "1cd8cee8-7ea0-4037-8a3b-39334dc064fb",
        printed: PrintedCharacteristics {
            name: "Primal Might".into(),
            mana_cost: Some(ManaCost::parse("{X}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature_you_control()),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::ClauseTarget(0),
                        Modification::ModifyPt {
                            power: EffectValue::X,
                            toughness: EffectValue::X,
                        },
                    )],
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::up_to(
                        1,
                        TargetSpec::creature_opponent_controls(),
                    ),
                    effects: vec![Effect::fight_last_target()],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mazemind_tome() -> CardDefinition {
    let text_box = "{T}, Put a page counter on this artifact: Scry 1. (Look at the top card of your library. You may put that card on the bottom.)\n{2}, {T}, Put a page counter on this artifact: Draw a card.\nWhen there are four or more page counters on this artifact, exile it. If you do, you gain 4 life.";
    let page = || PaymentCost::AddCounters {
        kind: CounterKind::Page,
        count: 1,
    };
    CardDefinition {
        key: "m21.mazemind_tome",
        scryfall_id: "9fd761f3-6b43-4150-8595-dc3abd85b06c",
        printed: PrintedCharacteristics {
            name: "Mazemind Tome".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Book".into()],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped), page()],
                    effects: vec![Effect::Scry { count: 1 }],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{2}"),
                    costs: vec![PaymentCost::source(How::Tapped), page()],
                    effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    ..Default::default()
                },
            ],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::State(Condition::at_least(
                    ObjectSelector::This
                        .property(ObjectProperty::Counters(CounterKind::Page), Aggregate::Sum),
                    4,
                )),
                program: vec![
                    Effect::exile(ObjectSelector::This),
                    Effect::if_you_do(vec![Effect::gain_life(4)]),
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sanguine_indulgence() -> CardDefinition {
    let text_box = "This spell costs {3} less to cast if you've gained 3 or more life this turn.\nReturn up to two target creature cards from your graveyard to your hand.";
    let spec = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    CardDefinition {
        key: "m21.sanguine_indulgence",
        scryfall_id: "abfcd08a-cfb5-4d34-b950-f57a88c5cb8e",
        printed: PrintedCharacteristics {
            name: "Sanguine Indulgence".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            statics: vec![
                CostModification::reduce(CostSubject::This, EffectValue::Fixed(3))
                    .when(Condition::this_turn_at_least(
                        PlayerSelector::You,
                        TurnCount::LifeGained,
                        3,
                    ))
                    .into(),
            ],
            spell_effects: vec![Effect::return_to_hand(ObjectSelector::Targets(
                spec.clone(),
            ))],
            targeting: vec![TargetRequirement::up_to(2, spec)],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn shipwreck_dowser() -> CardDefinition {
    let text_box = "Prowess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn.)\nWhen this creature enters, return target instant or sorcery card from your graveyard to your hand.";
    CardDefinition {
        key: "m21.shipwreck_dowser",
        scryfall_id: "59d38ef7-5017-4ea3-b97f-a8fe12d03e98",
        printed: PrintedCharacteristics {
            name: "Shipwreck Dowser".into(),
            subtypes: vec!["Merfolk".into(), "Wizard".into()],
            types: CardTypes::new([CardType::Creature]),
            mana_cost: Some(ManaCost::parse("{3}{U}{U}")),
            power: Some(3),
            toughness: Some(3),
            abilities: vec![
                Ability::prowess(),
                Ability::when_enters(
                    TriggerSubject::This,
                    vec![Effect::return_to_hand(ObjectSelector::Target(
                        TargetSpec::graveyard_card_you_own(CardPredicate::instant_or_sorcery()),
                    ))],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn heartfire_immolator() -> CardDefinition {
    let text_box = "Prowess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn.)\n{R}, Sacrifice this creature: It deals damage equal to its power to target creature or planeswalker.";

    CardDefinition {
        key: "m21.heartfire_immolator",
        scryfall_id: "869fb9f1-0d59-4874-aa52-ac665c3cc0e8",
        printed: PrintedCharacteristics {
            name: "Heartfire Immolator".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                program: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(1, 1),
                )]
                .into(),
            }],
            // "Its power": the sacrificed appearance's last known power
            // (CR 608.2h), read through the exact ability source.
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{R}"),
                costs: vec![PaymentCost::source(How::Sacrificed)],
                effects: vec![Effect::deal_damage(
                    ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
                    ObjectSelector::Target(TargetSpec::permanent(CardPredicate {
                        card_types_any: vec![CardType::Creature, CardType::Planeswalker],
                        ..Default::default()
                    })),
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn garruks_uprising() -> CardDefinition {
    let powerful = CardPredicate {
        min_power: Some(4),
        ..CardPredicate::creature()
    };
    let draw = Effect::draw_cards(1.into());
    let text_box = "When this enchantment enters, if you control a creature with power 4 or greater, draw a card.\nCreatures you control have trample. (Each of those creatures can deal excess combat damage to the player or planeswalker it's attacking.)\nWhenever a creature you control with power 4 or greater enters, draw a card.";
    CardDefinition {
        key: "m21.garruks_uprising",
        scryfall_id: "71a4860a-8bb6-45c0-b00a-b4a42da33ab9",
        printed: PrintedCharacteristics {
            name: "Garruk's Uprising".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                        per: managym_state::ability::Per::Object,
                    },
                    intervening_if: Some(Condition::at_least(
                        ObjectSelector::each_you_control(powerful.clone()).count(),
                        1,
                    )),
                    program: vec![draw.clone()].into(),
                },
                Ability::when_enters(TriggerSubject::you_control(powerful), vec![draw]),
            ],
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::you_control(CardPredicate::creature()),
                condition: None,
                keywords: Keywords::of(&[Keyword::Trample]),
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wildwood_scourge() -> CardDefinition {
    let text_box = "This creature enters with X +1/+1 counters on it.\nWhenever one or more +1/+1 counters are put on another non-Hydra creature you control, put a +1/+1 counter on this creature.";
    CardDefinition {
        key: "m21.wildwood_scourge",
        scryfall_id: "46ff0b33-d153-4b0e-ac48-7e5ed70dea09",
        printed: PrintedCharacteristics {
            name: "Wildwood Scourge".into(),
            mana_cost: Some(ManaCost::parse("{X}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Hydra".into()],
            power: Some(0),
            toughness: Some(0),
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                tapped_if: None,
                on: EntryScope::This,
                kind: CounterKind::PlusOnePlusOne,
                count: EffectValue::X,
                condition: None,
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::PutsCountersOn {
                    players: false,
                    who: Actor::AnyPlayer,
                    kind: Some(CounterKind::PlusOnePlusOne),
                    subject: TriggerSubject::another_you_control(
                        CardPredicate::creature().and_not(CardPredicate::subtype("Hydra")),
                    ),
                    per: managym_state::ability::Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
