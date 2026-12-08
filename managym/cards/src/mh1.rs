//! Modern Horizons.
use managym_state::{
    ability::{
        Ability, Actor, Effect, EffectValue, ObjectSelector, PaymentCost, PlayerSelector,
        TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject, TurnCount, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, AdditionalCost, CardDefinition, CardType, CardTypes, Keyword,
        Keywords, PrintedCharacteristics, SacrificeCost, SourceQuality, StaticAbility, StaticScope,
    },
    effect::Modification,
    mana::{Color, Mana, ManaCost},
    payment::How,
    permanent::CounterKind,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        goblin_oriflamme(),
        sword_of_sinew_and_steel(),
        ravenous_giant(),
        good_fortune_unicorn(),
        fists_of_flame(),
        force_of_negation(),
        prismatic_vista(),
        springbloom_druid(),
        sunbaked_canyon(),
        yawgmoth_thran_physician(),
        graveshifter(),
    ]
}

fn springbloom_druid() -> CardDefinition {
    let text_box = "When this creature enters, you may sacrifice a land. If you do, search your library for up to two basic land cards, put them onto the battlefield tapped, then shuffle.";
    CardDefinition {
        key: "mh1.springbloom_druid",
        scryfall_id: "6161d2ed-7cff-4c90-9e74-1d179a6c1498",
        printed: PrintedCharacteristics {
            name: "Springbloom Druid".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Druid".into()],
            power: Some(1),
            toughness: Some(1),
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![
                    Effect::may_sacrifice(
                        CardPredicate {
                            card_type: Some(CardType::Land),
                            ..Default::default()
                        },
                        false,
                    ),
                    Effect::if_you_do(vec![Effect::search_library(
                        CardPredicate::basic_land(),
                        2.into(),
                        vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                    )]),
                ],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn force_of_negation() -> CardDefinition {
    let text_box = "If it's not your turn, you may exile a blue card from your hand rather than pay this spell's mana cost.\nCounter target noncreature spell. If that spell is countered this way, exile it instead of putting it into its owner's graveyard.";
    CardDefinition {
        key: "mh1.force_of_negation",
        scryfall_id: "e9be371c-c688-44ad-ab71-bd4c9f242d58",
        printed: PrintedCharacteristics {
            name: "Force of Negation".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{U}")),
            types: CardTypes::new([CardType::Instant]),
            additional_costs: vec![AdditionalCost::ExileFromHandAlternative {
                predicate: CardPredicate {
                    colors_any: vec![Color::Blue],
                    ..Default::default()
                },
                not_your_turn: true,
            }],
            spell_effects: vec![Effect::Counter {
                what: ObjectSelector::Target(TargetSpec::spell_matching(
                    CardPredicate::noncreature(),
                )),
                exile_if: Some(CardPredicate::default()),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fists_of_flame() -> CardDefinition {
    let text_box = "Draw a card. Until end of turn, target creature gains trample and gets +1/+0 for each card you've drawn this turn. (A creature with trample can deal excess combat damage to the player or planeswalker it's attacking.)";

    CardDefinition {
        key: "mh1.fists_of_flame",
        scryfall_id: "4fa3c0d8-0a3e-43b0-b81e-a3d22ce6a4b2",
        printed: PrintedCharacteristics {
            name: "Fists of Flame".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::draw_cards(EffectValue::Fixed(1)),
                Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature()),
                    Modification::ModifyPt {
                        power: EffectValue::this_turn_count(
                            PlayerSelector::You,
                            TurnCount::CardsDrawn,
                        ),
                        toughness: EffectValue::Fixed(0),
                    },
                ),
                Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature()),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn prismatic_vista() -> CardDefinition {
    let text_box = "{T}, Pay 1 life, Sacrifice this land: Search your library for a basic land card, put it onto the battlefield, then shuffle.";

    CardDefinition {
        key: "mh1.prismatic_vista",
        scryfall_id: "e37da81e-be12-45a2-9128-376f1ad7b3e8",
        printed: PrintedCharacteristics {
            name: "Prismatic Vista".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                    PaymentCost::Life(1),
                ],
                effects: vec![Effect::search_library(
                    CardPredicate::basic_land(),
                    EffectValue::Fixed(1),
                    vec![Effect::put_onto_battlefield(
                        ObjectSelector::Selected,
                        false,
                    )],
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sunbaked_canyon() -> CardDefinition {
    let text_box = "{T}, Pay 1 life: Add {R} or {W}.\n{1}, {T}, Sacrifice this land: Draw a card.";
    CardDefinition {
        key: "mh1.sunbaked_canyon",
        scryfall_id: "c36820fa-ee86-4206-9a0d-737a67cf5208",
        printed: PrintedCharacteristics {
            name: "Sunbaked Canyon".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped), PaymentCost::Life(1)],
                    effects: vec![Effect::mana_choice(["R", "W"].map(Mana::parse))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{1}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn good_fortune_unicorn() -> CardDefinition {
    let text_box =
        "Whenever another creature you control enters, put a +1/+1 counter on that creature.";
    CardDefinition {
        key: "mh1.good_fortune_unicorn",
        scryfall_id: "49d68905-e13e-4751-b028-90c795c11cd5",
        printed: PrintedCharacteristics {
            name: "Good-Fortune Unicorn".into(),
            subtypes: vec!["Unicorn".into()],
            types: CardTypes::new([CardType::Creature]),
            mana_cost: Some(ManaCost::parse("{1}{G}{W}")),
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(CardPredicate::creature()),
                vec![Effect::put_counters(
                    ObjectSelector::Triggering,
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ravenous_giant() -> CardDefinition {
    let text_box = "At the beginning of your upkeep, this creature deals 1 damage to you.";
    CardDefinition {
        key: "mh1.ravenous_giant",
        scryfall_id: "52337d8d-e0ee-4229-848d-9bbd989e15b7",
        printed: PrintedCharacteristics {
            name: "Ravenous Giant".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Giant".into()],
            power: Some(5),
            toughness: Some(5),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                program: vec![Effect::DealDamageToPlayer {
                    by: None,
                    player: PlayerSelector::You,
                    amount: 1.into(),
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn goblin_oriflamme() -> CardDefinition {
    let text_box = "Attacking creatures you control get +1/+0.";
    CardDefinition {
        key: "mh1.goblin_oriflamme",
        scryfall_id: "33ec7cbe-16a0-4dbb-91fe-7e445a5268c8",
        printed: PrintedCharacteristics {
            name: "Goblin Oriflamme".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            statics: vec![StaticAbility::continuous(
                StaticScope::you_control(CardPredicate {
                    card_type: Some(CardType::Creature),
                    attacking: true,
                    ..Default::default()
                }),
                None,
                vec![Modification::pump(1, 0)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn yawgmoth_thran_physician() -> CardDefinition {
    let text_box = "Protection from Humans\nPay 1 life, Sacrifice another creature: Put a -1/-1 counter on up to one target creature and draw a card.\n{B}{B}, Discard a card: Proliferate. (Choose any number of permanents and/or players, then give each another counter of each kind already there.)";
    CardDefinition {
        key: "mh1.yawgmoth_thran_physician",
        scryfall_id: "8690cbcc-f8fd-41f7-9e28-e61c12b04014",
        printed: PrintedCharacteristics {
            name: "Yawgmoth, Thran Physician".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Cleric".into()],
            power: Some(2),
            toughness: Some(4),
            statics: vec![StaticAbility::Protection(SourceQuality::subtype("Human"))],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![
                        PaymentCost::Life(1),
                        PaymentCost::Sacrifice(SacrificeCost {
                            count: 1,
                            predicate: CardPredicate::creature(),
                            another: true,
                            attached_to_source: false,
                        }),
                    ],
                    effects: vec![
                        Effect::TargetClause {
                            requirement: TargetRequirement::up_to(1, TargetSpec::creature()),
                            effects: vec![Effect::put_counters(
                                ObjectSelector::Target(TargetSpec::creature()),
                                CounterKind::MinusOneMinusOne,
                                1,
                            )],
                        },
                        Effect::draw_cards(1.into()),
                    ],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::Discard],
                    mana_cost: ManaCost::parse("{B}{B}"),
                    effects: vec![Effect::Proliferate],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn graveshifter() -> CardDefinition {
    let text_box = "Changeling (This card is every creature type.)\nWhen this creature enters, you may return target creature card from your graveyard to your hand.";
    let card = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    CardDefinition {
        key: "mh1.graveshifter",
        scryfall_id: "128c516b-7eb1-4f81-8b54-428bd0649d92",
        printed: PrintedCharacteristics {
            name: "Graveshifter".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Shapeshifter".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Changeling]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::one(card.clone()),
                effects: vec![Effect::select_cards(
                    ObjectSelector::Target(card),
                    CardPredicate::default(),
                    0,
                    1.into(),
                    vec![Effect::return_to_hand(ObjectSelector::Selected)],
                    vec![],
                )],
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sword_of_sinew_and_steel() -> CardDefinition {
    use managym_state::ability::Per;
    let text_box = "Equipped creature gets +2/+2 and has protection from black and from red.\nWhenever equipped creature deals combat damage to a player, destroy up to one target planeswalker and up to one target artifact.\nEquip {2}";
    let destroy_up_to_one = |kind: CardType| {
        let spec = TargetSpec::permanent(CardPredicate::card_type(kind));
        Effect::TargetClause {
            requirement: TargetRequirement::up_to(1, spec.clone()),
            effects: vec![Effect::destroy(ObjectSelector::Target(spec))],
        }
    };
    CardDefinition {
        key: "mh1.sword_of_sinew_and_steel",
        scryfall_id: "c081e5cf-81e2-4afb-a912-8267de29e88d",
        printed: PrintedCharacteristics {
            name: "Sword of Sinew and Steel".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::pump(2, 2),
                    Modification::GrantStatic(Box::new(StaticAbility::Protection(
                        SourceQuality::Color(Color::Black),
                    ))),
                    Modification::GrantStatic(Box::new(StaticAbility::Protection(
                        SourceQuality::Color(Color::Red),
                    ))),
                ],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::Attached,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![
                    destroy_up_to_one(CardType::Planeswalker),
                    destroy_up_to_one(CardType::Artifact),
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
