//! Scars of Mirrodin.
use managym_state::ability::ObjectClause;
use managym_state::ability::PaymentCost;
use managym_state::payment::How;
use managym_state::{
    ability::{
        Ability, Actor, BoundController, Effect, EffectValue, ObjectSelector, PlayerSelector,
        TriggerCondition,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, CardDefinition, CardType, CardTypes,
        Keyword, Keywords, PrintedCharacteristics, ReplacementEffect,
    },
    effect::{CopyException, Modification},
    mana::ManaCost,
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        genesis_wave(),
        exsanguinate(),
        steel_hellkite(),
        painful_quandary(),
        arc_trail(),
        mimic_vat(),
        quicksilver_gargantuan(),
    ]
}

fn genesis_wave() -> CardDefinition {
    let text_box = "Reveal the top X cards of your library. You may put any number of permanent cards with mana value X or less from among them onto the battlefield. Then put all cards revealed this way that weren't put onto the battlefield into your graveyard.";
    CardDefinition {
        key: "som.genesis_wave",
        scryfall_id: "c920236f-c3d7-421c-b021-103996da790e",
        printed: PrintedCharacteristics {
            name: "Genesis Wave".into(),
            mana_cost: Some(ManaCost::parse("{X}{G}{G}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::Reveal {
                    what: ObjectSelector::LibraryTop(Box::new(EffectValue::X)),
                },
                Effect::SelectCards {
                    may: false,
                    distinct_names: false,
                    random: false,
                    from: ObjectSelector::LibraryTop(Box::new(EffectValue::X)),
                    predicate: CardPredicate::permanent(),
                    max_total_mana_value: None,
                    exact_mana_value: None,
                    slots: Vec::new(),
                    max_mana_value: Some(Box::new(EffectValue::X)),
                    min: 0,
                    max: EffectValue::X,
                    effects: vec![
                        Effect::put_onto_battlefield(ObjectSelector::Selected, false),
                        Effect::move_to(ObjectSelector::Unselected, ZoneType::Graveyard),
                    ],
                    if_declined: vec![Effect::move_to(
                        ObjectSelector::Unselected,
                        ZoneType::Graveyard,
                    )],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn exsanguinate() -> CardDefinition {
    let text_box = "Each opponent loses X life. You gain life equal to the life lost this way.";
    CardDefinition {
        key: "som.exsanguinate",
        scryfall_id: "0878b541-a730-49db-b062-5a01656e269d",
        printed: PrintedCharacteristics {
            name: "Exsanguinate".into(),
            mana_cost: Some(ManaCost::parse("{X}{B}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: text_box.into(),
            spell_effects: vec![
                Effect::LoseLife {
                    player: PlayerSelector::EachOpponent,
                    amount: EffectValue::X,
                },
                Effect::gain_life(EffectValue::LifeLostThisWay),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn steel_hellkite() -> CardDefinition {
    let text_box = "Flying\n{2}: This creature gets +1/+0 until end of turn.\n{X}: Destroy each nonland permanent with mana value X whose controller was dealt combat damage by this creature this turn. Activate only once each turn.";
    CardDefinition {
        key: "som.steel_hellkite",
        scryfall_id: "b126ee24-9597-4ee8-9c4d-5caed585424a",
        printed: PrintedCharacteristics {
            name: "Steel Hellkite".into(),
            mana_cost: Some(ManaCost::parse("{6}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Dragon".into()],
            power: Some(5),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Flying]),
            text_box: text_box.into(),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{2}"),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::ModifyPt {
                            power: EffectValue::Fixed(1),
                            toughness: EffectValue::Fixed(0),
                        },
                    )],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{X}"),
                    restrictions: ActivationRestrictions::once_each_turn(),
                    effects: vec![Effect::destroy(ObjectSelector::Each {
                        clause: ObjectClause::permanent(CardPredicate::nonland()),
                        controller: Some(BoundController::DamagedBySourceInCombat),
                        except: None,
                        max_mana_value: None,
                        exact_mana_value: Some(Box::new(EffectValue::X)),
                    })],
                    ..Default::default()
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn painful_quandary() -> CardDefinition {
    let text_box =
        "Whenever an opponent casts a spell, that player loses 5 life unless they discard a card.";
    CardDefinition {
        key: "som.painful_quandary",
        scryfall_id: "fecf3dae-1a0c-4cf3-b9bd-ec2ad6acaa1b",
        printed: PrintedCharacteristics {
            name: "Painful Quandary".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::Opponent, CardPredicate::default()),
                intervening_if: None,
                // That player chooses: discard a card, or lose 5 life.
                program: vec![Effect::ForPlayer {
                    player: PlayerSelector::TriggeringPlayer,
                    effects: vec![Effect::select_cards(
                        ObjectSelector::Zone(ZoneType::Hand),
                        CardPredicate::default(),
                        0,
                        EffectValue::Fixed(1),
                        vec![Effect::move_to(
                            ObjectSelector::Selected,
                            ZoneType::Graveyard,
                        )],
                        vec![Effect::LoseLife {
                            player: PlayerSelector::You,
                            amount: EffectValue::Fixed(5),
                        }],
                    )],
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn arc_trail() -> CardDefinition {
    use managym_state::ability::{TargetRelation, TargetRequirement, TargetSpec};

    CardDefinition {
        key: "som.arc_trail",
        scryfall_id: "445e3a0a-29a7-4dc0-80fe-569b9e751db3",
        printed: PrintedCharacteristics {
            name: "Arc Trail".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::Simultaneously {
                effects: vec![
                    Effect::deal_damage(2, ObjectSelector::ClauseTarget(0)),
                    Effect::deal_damage(1, ObjectSelector::ClauseTarget(1)),
                ],
            }],
            targeting: vec![
                TargetRequirement::one(TargetSpec::any_target()),
                TargetRequirement {
                    relation: Some(TargetRelation::DistinctFromEarlier),
                    ..TargetRequirement::one(TargetSpec::any_target())
                },
            ],
            text_box: "Arc Trail deals 2 damage to any target and 1 damage to any other target."
                .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mimic_vat() -> CardDefinition {
    use managym_state::{
        ability::{CompareOp, Condition, TriggerSubject},
        effect::EffectDuration,
    };

    let text_box = "Imprint — Whenever a nontoken creature dies, you may exile that card. If you do, return each other card exiled with this artifact to its owner's graveyard.\n{3}, {T}: Create a token that's a copy of a card exiled with this artifact. It gains haste. Exile it at the beginning of the next end step.";
    let nontoken_creature = CardPredicate::creature().and_not(CardPredicate::token());
    let imprint = Ability::Triggered {
        condition: TriggerCondition::dies(TriggerSubject::matching(
            Actor::AnyPlayer,
            nontoken_creature,
            false,
        )),
        intervening_if: None,
        program: vec![
            Effect::Remember {
                what: ObjectSelector::ExiledWithSource,
            },
            Effect::MayExileTriggeringWithSource,
            Effect::If {
                condition: Condition::Moved,
                then: vec![Effect::move_to(
                    ObjectSelector::Remembered,
                    ZoneType::Graveyard,
                )],
                otherwise: vec![],
            },
        ]
        .into(),
    };
    let create_copy = ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{3}"),
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::select_cards(
            ObjectSelector::ExiledWithSource,
            CardPredicate::default(),
            1,
            1.into(),
            vec![
                Effect::create_token_copies(ObjectSelector::Selected, 1),
                Effect::If {
                    condition: Condition::compare(
                        ObjectSelector::CreatedThisWay.count(),
                        CompareOp::Gt,
                        0,
                    ),
                    then: vec![
                        Effect::ApplyContinuous {
                            affected: ObjectSelector::CreatedThisWay,
                            modification: Modification::AddKeywords(Keywords::of(&[
                                Keyword::Haste,
                            ])),
                            duration: EffectDuration::Indefinite,
                        },
                        Effect::at_next_end_step(
                            ObjectSelector::CreatedThisWay,
                            vec![Effect::move_to(ObjectSelector::Remembered, ZoneType::Exile)],
                        ),
                    ],
                    otherwise: vec![],
                },
            ],
            vec![],
        )],
        ..Default::default()
    };
    CardDefinition {
        key: "som.mimic_vat",
        scryfall_id: "736fff86-2417-4a77-b8eb-be2d1d142a9f",
        printed: PrintedCharacteristics {
            name: "Mimic Vat".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            abilities: vec![imprint],
            activated_abilities: vec![create_copy],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn quicksilver_gargantuan() -> CardDefinition {
    let text_box = "You may have this creature enter as a copy of any creature on the battlefield, except it's 7/7.";
    CardDefinition {
        key: "som.quicksilver_gargantuan",
        scryfall_id: "b83f5aea-80f2-4f3d-8508-9619413e0087",
        printed: PrintedCharacteristics {
            name: "Quicksilver Gargantuan".into(),
            mana_cost: Some(ManaCost::parse("{5}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Shapeshifter".into()],
            power: Some(7),
            toughness: Some(7),
            replacement_effects: vec![ReplacementEffect::EntersAsCopy {
                on: managym_state::card::EntryCopyScope::This(ObjectClause::creature()),
                exceptions: vec![CopyException::SetBasePt {
                    power: Some(7.into()),
                    toughness: Some(7.into()),
                }],
                additional_counters: None,
                then: Vec::new(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
