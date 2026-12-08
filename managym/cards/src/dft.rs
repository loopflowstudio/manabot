//! Aetherdrift cards expressed in the shared execution and replacement rules.
use managym_state::{
    ability::{
        Ability, Actor, CompareOp, Condition, Effect, EffectValue, ObjectSelector, PaymentCost,
        Per, PlayerQuantity, PlayerSelector, TargetRequirement, TargetSpec, TriggerCondition,
        TriggerSubject, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, ActivationZone, CardDefinition,
        CardType, CardTypes, CombatRule, Keyword, Keywords, PrintedCharacteristics,
        ReplacementEffect, StaticAbility, StaticScope,
    },
    cost_modification::{ActivatedKind, CostModification, CostSubject},
    effect::Modification,
    mana::{Mana, ManaCost},
    payment::How,
    permanent::CounterKind,
    permission::{PlayScope, PlayTerms, StaticPlay},
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        alacrian_jaguar(),
        caradora_heart_of_alacria(),
        elvish_refueler(),
        loot_the_pathfinder(),
        walking_sarcophagus(),
        streaking_oilgorger(),
        gastal_thrillseeker(),
        muraganda_raceway(),
        starting_column(),
        risen_necroregent(),
        racers_scoreboard(),
        leonin_surveyor(),
        lightwheel_enhancements(),
        the_speed_demon(),
        spikeshell_harrier(),
        afterburner_expert(),
        rangers_refueler(),
        boom_scholar(),
        cloudspire_captain(),
        interface_ace(),
        canyon_vaulter(),
        reckless_velocitaur(),
        rover_blades(),
        guidelight_matrix(),
        valors_flagship(),
        webstrike_elite(),
        magmakin_artillerist(),
        marauding_mako(),
    ]
}

fn caradora_heart_of_alacria() -> CardDefinition {
    let text_box = "When Caradora enters, you may search your library for a Mount or Vehicle card, reveal it, put it into your hand, then shuffle.\nIf one or more +1/+1 counters would be put on a creature or Vehicle you control, that many plus one +1/+1 counters are put on it instead.";
    CardDefinition {
        key: "dft.caradora_heart_of_alacria",
        scryfall_id: "1256d22d-a2a9-41fb-b669-0661ba230bc7",
        printed: PrintedCharacteristics {
            name: "Caradora, Heart of Alacria".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Knight".into()],
            power: Some(4),
            toughness: Some(2),
            abilities: vec![Ability::enters(vec![Effect::choose_one(vec![
                vec![
                    Effect::select_cards(
                        ObjectSelector::Zone(ZoneType::Library),
                        CardPredicate {
                            subtypes_any: vec!["Mount".into(), "Vehicle".into()],
                            ..Default::default()
                        },
                        0,
                        EffectValue::Fixed(1),
                        vec![Effect::return_to_hand(ObjectSelector::Selected)],
                        vec![],
                    ),
                    Effect::ShuffleLibrary,
                ],
                vec![],
            ])])],
            replacement_effects: vec![ReplacementEffect::ModifyCounters {
                effects_only: false,
                kind: Some(CounterKind::PlusOnePlusOne),
                predicate: CardPredicate {
                    any_of: vec![CardPredicate::creature(), CardPredicate::subtype("Vehicle")],
                    ..Default::default()
                },
                multiplier: 1,
                additional: 1,
                who: managym_state::ability::Actor::AnyPlayer,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn alacrian_jaguar() -> CardDefinition {
    let text_box = "Vigilance\nWhenever this creature attacks while saddled, it gets +2/+2 until end of turn.\nSaddle 1 (Tap any number of other creatures you control with total power 1 or more: This Mount becomes saddled until end of turn. Saddle only as a sorcery.)";
    CardDefinition {
        key: "dft.alacrian_jaguar",
        scryfall_id: "2bd40bca-aa54-4e52-8d48-b3709a11e633",
        printed: PrintedCharacteristics {
            name: "Alacrian Jaguar".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Cat".into(), "Mount".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::ActiveIf {
                    active_if: Condition::SourceSaddled,
                    condition: Box::new(TriggerCondition::attacks(
                        TriggerSubject::This,
                        Per::Object,
                    )),
                },
                program: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(2, 2),
                )]
                .into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition::saddle(1)],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn elvish_refueler() -> CardDefinition {
    CardDefinition {
        key: "dft.elvish_refueler",
        scryfall_id: "25dfbcb6-9b67-4151-b10f-dde70c5fd16d",
        printed: PrintedCharacteristics {
            name: "Elvish Refueler".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Druid".into()],
            power: Some(2),
            toughness: Some(3),
            statics: vec![StaticAbility::ReuseExhaustOnceEachTurn],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions { exhaust: true, ..Default::default() },
                mana_cost: ManaCost::parse("{1}{G}"),
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
                ..Default::default()
            }],
            text_box: "During your turn, as long as you haven't activated an exhaust ability this turn, you may activate exhaust abilities as though they haven't been activated.\nExhaust — {1}{G}: Put a +1/+1 counter on this creature. (Activate each exhaust ability only once.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn loot_the_pathfinder() -> CardDefinition {
    let exhaust = |cost, effect| ActivatedAbilityDefinition {
        restrictions: ActivationRestrictions {
            exhaust: true,
            ..Default::default()
        },
        costs: vec![PaymentCost::source(managym_state::payment::How::Tapped)],
        mana_cost: ManaCost::parse(cost),
        effects: vec![effect],
        ..Default::default()
    };
    CardDefinition {
        key: "dft.loot_the_pathfinder",
        scryfall_id: "33c59c04-4c0b-4a60-826e-3a7757d0b2a2",
        printed: PrintedCharacteristics {
            name: "Loot, the Pathfinder".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}{U}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Beast".into(), "Noble".into()],
            power: Some(2),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::DoubleStrike, Keyword::Vigilance, Keyword::Haste]),
            activated_abilities: vec![
                exhaust("G", Effect::mana_choice(["WWW", "UUU", "BBB", "RRR", "GGG"].map(Mana::parse))),
                exhaust("U", Effect::draw_cards(3.into())),
                exhaust("R", Effect::deal_damage(3, ObjectSelector::Target(TargetSpec::any_target()))),
            ],
            text_box: "Double strike, vigilance, haste\nExhaust — {G}, {T}: Add three mana of any one color. (Activate each exhaust ability only once.)\nExhaust — {U}, {T}: Draw three cards.\nExhaust — {R}, {T}: Loot deals 3 damage to any target.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

const START_YOUR_ENGINES: &str = "Start your engines! (If you have no speed, it starts at 1. It increases once on each of your turns when an opponent loses life. Max speed is 4.)";

/// "Max speed — [ability]" on the battlefield (CR 702.178a): a layer-6 grant
/// while the controller's speed is 4.
fn max_speed(modification: Modification<EffectValue>) -> StaticAbility {
    StaticAbility::continuous(
        StaticScope::This,
        Some(Condition::HasMaxSpeed),
        vec![modification],
    )
}

fn engine_card(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: Option<&str>,
    types: &[CardType],
    subtypes: &[&str],
    stats: Option<(i32, i32)>,
    text: &str,
) -> CardDefinition {
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            mana_cost: cost.map(ManaCost::parse),
            types: CardTypes::new(types.iter().copied()),
            subtypes: subtypes.iter().map(|s| s.to_string()).collect(),
            power: stats.map(|s| s.0),
            toughness: stats.map(|s| s.1),
            keywords: Keywords::of(&[Keyword::StartYourEngines]),
            text_box: text.replace("{SYE}", START_YOUR_ENGINES).into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn with(
    mut card: CardDefinition,
    edit: impl FnOnce(&mut PrintedCharacteristics),
) -> CardDefinition {
    edit(&mut card.printed);
    card
}

fn walking_sarcophagus() -> CardDefinition {
    with(
        engine_card(
            "dft.walking_sarcophagus",
            "89ccbd73-9414-48a3-bdcf-e838fcffc08f",
            "Walking Sarcophagus",
            Some("{2}"),
            &[CardType::Artifact, CardType::Creature],
            &["Zombie", "Cat"],
            Some((2, 1)),
            "{SYE}\nMax speed — This creature gets +1/+2.",
        ),
        |p| p.statics = vec![max_speed(Modification::pump(1, 2))],
    )
}

fn streaking_oilgorger() -> CardDefinition {
    with(
        engine_card(
            "dft.streaking_oilgorger",
            "6ff120a2-e2bb-42a2-bcb7-a48eb7a6d9b2",
            "Streaking Oilgorger",
            Some("{4}{B}"),
            &[CardType::Creature],
            &["Vampire"],
            Some((3, 3)),
            "Flying, haste\n{SYE}\nMax speed — This creature has lifelink.",
        ),
        |p| {
            p.keywords =
                Keywords::of(&[Keyword::Flying, Keyword::Haste, Keyword::StartYourEngines]);
            p.statics = vec![max_speed(Modification::AddKeywords(Keywords::of(&[
                Keyword::Lifelink,
            ])))];
        },
    )
}

fn gastal_thrillseeker() -> CardDefinition {
    with(
        engine_card(
            "dft.gastal_thrillseeker",
            "a8e5205d-d734-4292-a3c8-70cf5f131289",
            "Gastal Thrillseeker",
            Some("{B}{R}"),
            &[CardType::Creature],
            &["Lizard", "Berserker"],
            Some((2, 3)),
            "{SYE}\nWhen this creature enters, it deals 1 damage to target opponent and you gain 1 life.\nMax speed — This creature has deathtouch and haste.",
        ),
        |p| {
            p.abilities = vec![Ability::enters(vec![
                Effect::deal_damage(1, ObjectSelector::Target(TargetSpec::opponent())),
                Effect::gain_life(1),
            ])];
            p.statics = vec![max_speed(Modification::AddKeywords(Keywords::of(&[
                Keyword::Deathtouch,
                Keyword::Haste,
            ])))];
        },
    )
}

fn muraganda_raceway() -> CardDefinition {
    let tap_for = |mana: &str| ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::add_mana(Mana::parse(mana))],
        ..Default::default()
    };
    with(
        engine_card(
            "dft.muraganda_raceway",
            "5041ae16-29ff-4ad5-8a37-4736e9409294",
            "Muraganda Raceway",
            None,
            &[CardType::Land],
            &[],
            None,
            "{SYE}\n{T}: Add {C}.\nMax speed — {T}: Add {C}{C}.",
        ),
        |p| {
            p.activated_abilities = vec![tap_for("C")];
            p.statics = vec![max_speed(Modification::GrantActivated(Box::new(tap_for(
                "CC",
            ))))];
        },
    )
}

fn starting_column() -> CardDefinition {
    with(
        engine_card(
            "dft.starting_column",
            "0530b343-98c2-440a-b32e-d1566d318c3b",
            "Starting Column",
            Some("{3}"),
            &[CardType::Artifact],
            &[],
            None,
            "{SYE}\n{T}: Add one mana of any color.\nMax speed — {T}, Sacrifice this artifact: Draw two cards, then discard a card.",
        ),
        |p| {
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::mana_choice(["W", "U", "B", "R", "G"].map(Mana::parse))],
                ..Default::default()
            }];
            p.statics = vec![max_speed(Modification::GrantActivated(Box::new(
                ActivatedAbilityDefinition {
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::draw_cards(2.into()), Effect::discard()],
                    ..Default::default()
                },
            )))];
        },
    )
}

fn risen_necroregent() -> CardDefinition {
    with(
        engine_card(
            "dft.risen_necroregent",
            "5a68482a-401d-48e7-854e-46e3db07ff35",
            "Risen Necroregent",
            Some("{4}{B}"),
            &[CardType::Creature],
            &["Zombie", "Cat", "Knight"],
            Some((5, 4)),
            "{SYE}\nMax speed — At the beginning of your end step, create a 2/2 black Zombie creature token.",
        ),
        |p| {
            p.statics = vec![max_speed(Modification::GrantTriggered(Box::new(Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: None,
                program: vec![Effect::create_tokens("token.zombie_2_2_b", 1)].into(),
            })))];
        },
    )
}

fn racers_scoreboard() -> CardDefinition {
    with(
        engine_card(
            "dft.racers_scoreboard",
            "50bae2ba-a6a0-4a6a-96e9-0e0372e55108",
            "Racers' Scoreboard",
            Some("{4}"),
            &[CardType::Artifact],
            &[],
            None,
            "{SYE}\nWhen this artifact enters, draw two cards, then discard a card.\nMax speed — Spells you cast cost {1} less to cast.",
        ),
        |p| {
            p.abilities = vec![Ability::enters(vec![Effect::draw_cards(2.into()), Effect::discard()])];
            p.statics = vec![CostModification::reduce(
                CostSubject::spells(CardPredicate::default()),
                1,
            )
            .when(Condition::HasMaxSpeed)
            .into()];
        },
    )
}

fn leonin_surveyor() -> CardDefinition {
    with(
        engine_card(
            "dft.leonin_surveyor",
            "e08e4107-213f-491b-a032-8e3367009ba8",
            "Leonin Surveyor",
            Some("{1}{W}"),
            &[CardType::Creature],
            &["Cat", "Scout"],
            Some((2, 2)),
            "{SYE}\nDuring your turn, this creature has first strike.\nMax speed — {3}, Exile this card from your graveyard: Draw a card.",
        ),
        |p| {
            p.statics = vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::YourTurn),
                vec![Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike]))],
            )];
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                restrictions: ActivationRestrictions {
                    condition: Some(Condition::HasMaxSpeed),
                    ..Default::default()
                },
                costs: vec![PaymentCost::source(How::Exiled)],
                mana_cost: ManaCost::parse("{3}"),
                effects: vec![Effect::draw_cards(1.into())],
                ..Default::default()
            }];
        },
    )
}

fn lightwheel_enhancements() -> CardDefinition {
    let enchantable = TargetSpec::permanent(CardPredicate {
        any_of: vec![CardPredicate::creature(), CardPredicate::subtype("Vehicle")],
        ..Default::default()
    });
    with(
        engine_card(
            "dft.lightwheel_enhancements",
            "9ab169c1-4e25-4a5d-8961-4f06298c3781",
            "Lightwheel Enhancements",
            Some("{W}"),
            &[CardType::Enchantment],
            &["Aura"],
            None,
            "Enchant creature or Vehicle\n{SYE}\nEnchanted permanent gets +1/+1 and has vigilance.\nMax speed — You may cast this card from your graveyard.",
        ),
        |p| {
            p.spell_effects = vec![Effect::enchant(enchantable)];
            p.statics = vec![
                StaticAbility::continuous(
                    StaticScope::Attached,
                    None,
                    vec![
                        Modification::pump(1, 1),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Vigilance])),
                    ],
                ),
                StaticAbility::PlayPermission(std::sync::Arc::new(StaticPlay::new(
                    PlayScope::ThisCard(ZoneType::Graveyard),
                    PlayTerms {
                        condition: Some(Condition::HasMaxSpeed),
                        ..PlayTerms::default()
                    },
                ))),
            ];
        },
    )
}

fn the_speed_demon() -> CardDefinition {
    let speed = || EffectValue::player(PlayerSelector::You, PlayerQuantity::Speed);
    with(
        engine_card(
            "dft.the_speed_demon",
            "62242a80-0444-4a0e-a868-97eabcc77648",
            "The Speed Demon",
            Some("{3}{B}{B}"),
            &[CardType::Creature],
            &["Demon"],
            Some((5, 5)),
            "Flying, trample\n{SYE}\nAt the beginning of your end step, you draw X cards and lose X life, where X is your speed.",
        ),
        |p| {
            p.supertypes = vec!["Legendary".into()];
            p.keywords = Keywords::of(&[Keyword::Flying, Keyword::Trample, Keyword::StartYourEngines]);
            p.abilities = vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: None,
                program: vec![
                    Effect::draw_cards(speed()),
                    Effect::LoseLife { player: PlayerSelector::You, amount: speed() },
                ]
                .into(),
            }];
        },
    )
}

fn spikeshell_harrier() -> CardDefinition {
    let speed = |who| EffectValue::player(who, PlayerQuantity::Speed);
    let victim = || {
        ObjectSelector::Target(TargetSpec::permanent_opponent_controls(CardPredicate {
            any_of: vec![CardPredicate::creature(), CardPredicate::subtype("Vehicle")],
            ..Default::default()
        }))
    };
    let mut card = engine_card(
        "dft.spikeshell_harrier",
        "8f1ece22-ca32-45bb-b5f4-480f9b366cb5",
        "Spikeshell Harrier",
        Some("{4}{U}"),
        &[CardType::Artifact, CardType::Creature],
        &["Robot", "Turtle"],
        Some((4, 4)),
        "When this creature enters, return target creature or Vehicle an opponent controls to its owner's hand. If that opponent's speed is greater than each other player's speed, reduce that opponent's speed by 1. This effect can't reduce their speed below 1.",
    );
    card.printed.keywords = Keywords::default();
    card.printed.abilities = vec![Ability::enters(vec![
        Effect::return_to_hand(victim()),
        Effect::If {
            condition: Condition::compare(
                speed(PlayerSelector::TargetController),
                CompareOp::Gt,
                speed(PlayerSelector::You),
            ),
            then: vec![Effect::ChangeSpeed {
                player: PlayerSelector::TargetController,
                delta: -1,
                floor: 1,
            }],
            otherwise: vec![],
        },
    ])];
    card
}

fn exhaust_ability(cost: &str, effects: Vec<Effect>) -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        restrictions: ActivationRestrictions {
            exhaust: true,
            ..Default::default()
        },
        mana_cost: ManaCost::parse(cost),
        effects,
        ..Default::default()
    }
}

fn activates_exhaust_ability() -> TriggerCondition {
    TriggerCondition::ActivatesAbility {
        who: Actor::You,
        source: CardPredicate::default(),
        exhaust_only: true,
    }
}

fn afterburner_expert() -> CardDefinition {
    CardDefinition {
        key: "dft.afterburner_expert",
        scryfall_id: "555e1bfc-6d07-4979-a914-b2bd1fb031f2",
        printed: PrintedCharacteristics {
            name: "Afterburner Expert".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Artificer".into()],
            power: Some(4),
            toughness: Some(2),
            activated_abilities: vec![exhaust_ability(
                "{2}{G}{G}",
                vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    2,
                )],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::InGraveyard {
                    condition: Box::new(activates_exhaust_ability()),
                },
                intervening_if: None,
                program: vec![Effect::put_onto_battlefield(ObjectSelector::This, false)].into(),
            }],
            text_box: "Exhaust — {2}{G}{G}: Put two +1/+1 counters on this creature. (Activate each exhaust ability only once.)\nWhenever you activate an exhaust ability, return this card from your graveyard to the battlefield.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rangers_refueler() -> CardDefinition {
    CardDefinition {
        key: "dft.rangers_refueler",
        scryfall_id: "67d2d713-8acb-4e3d-bd1d-0416fe9b9ef6",
        printed: PrintedCharacteristics {
            name: "Rangers' Refueler".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Vehicle".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                condition: activates_exhaust_ability(),
                intervening_if: None,
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            activated_abilities: vec![
                exhaust_ability(
                    "{4}",
                    vec![
                        Effect::indefinitely(ObjectSelector::This, Modification::BecomeCreature),
                        Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                    ],
                ),
                ActivatedAbilityDefinition::crew(2),
            ],
            text_box: "Whenever you activate an exhaust ability, draw a card.\nExhaust — {4}: This Vehicle becomes an artifact creature. Put a +1/+1 counter on it. (Activate each exhaust ability only once.)\nCrew 2".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn boom_scholar() -> CardDefinition {
    let creatures_and_vehicles = CardPredicate {
        any_of: vec![CardPredicate::creature(), CardPredicate::subtype("Vehicle")],
        ..Default::default()
    };
    CardDefinition {
        key: "dft.boom_scholar",
        scryfall_id: "f2b84684-10c9-4635-a922-620f04809bb1",
        printed: PrintedCharacteristics {
            name: "Boom Scholar".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Advisor".into()],
            power: Some(3),
            toughness: Some(3),
            statics: vec![CostModification::reduce(
                CostSubject::Activated {
                    source: CardPredicate::default(),
                    ability: Some(ActivatedKind::Exhaust),
                    other: true,
                },
                2,
            )
            .into()],
            activated_abilities: vec![exhaust_ability(
                "{4}{R}{G}",
                vec![
                    Effect::until_end_of_turn(
                        ObjectSelector::each_you_control(creatures_and_vehicles),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                    ),
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 2),
                ],
            )],
            text_box: "Exhaust abilities of other permanents you control cost {2} less to activate.\nExhaust — {4}{R}{G}: Creatures and Vehicles you control gain trample until end of turn. Put two +1/+1 counters on this creature. (Activate each exhaust ability only once.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mount_or_vehicle() -> CardPredicate {
    CardPredicate {
        any_of: vec![
            CardPredicate::subtype("Mount"),
            CardPredicate::subtype("Vehicle"),
        ],
        ..Default::default()
    }
}

fn combat_rule(rule: CombatRule) -> StaticAbility {
    StaticAbility::CombatRule {
        scope: StaticScope::This,
        rule,
        condition: None,
    }
}

fn cloudspire_captain() -> CardDefinition {
    CardDefinition {
        key: "dft.cloudspire_captain",
        scryfall_id: "3380d87a-c460-409c-8d47-9b2fc5ddd2ea",
        printed: PrintedCharacteristics {
            name: "Cloudspire Captain".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Pilot".into()],
            power: Some(2),
            toughness: Some(3),
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::you_control(mount_or_vehicle()),
                    None,
                    vec![Modification::pump(1, 1)],
                ),
                combat_rule(CombatRule::CrewSaddlePowerBonus(2)),
            ],
            text_box: "Mounts and Vehicles you control get +1/+1.\nThis creature saddles Mounts and crews Vehicles as though its power were 2 greater.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn interface_ace() -> CardDefinition {
    CardDefinition {
        key: "dft.interface_ace",
        scryfall_id: "fcfd487a-a9e6-44e3-80af-bc384316106f",
        printed: PrintedCharacteristics {
            name: "Interface Ace".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Robot".into(), "Pilot".into()],
            power: Some(0),
            toughness: Some(4),
            statics: vec![combat_rule(CombatRule::CrewSaddleWithToughness)],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::ActiveIf {
                        active_if: Condition::YourTurn,
                        condition: Box::new(TriggerCondition::BecomesTapped {
                            subject: TriggerSubject::This,
                            toward: None,
                            per: Per::Object,
                            first_this_turn: false,
                        }),
                    }),
                },
                intervening_if: None,
                program: vec![Effect::untap(ObjectSelector::This)].into(),
            }],
            text_box: "This creature saddles Mounts and crews Vehicles using its toughness rather than its power.\nWhenever this creature becomes tapped during your turn, untap it. This ability triggers only once each turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// "Whenever this creature saddles a Mount or crews a Vehicle during your main phase".
fn pilot_main_phase_trigger(effects: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::ActiveIf {
            active_if: Condition::AllOf(vec![Condition::YourTurn, Condition::DuringMainPhase]),
            condition: Box::new(TriggerCondition::crews_or_saddles(TriggerSubject::This)),
        },
        intervening_if: None,
        program: effects.into(),
    }
}

fn canyon_vaulter() -> CardDefinition {
    CardDefinition {
        key: "dft.canyon_vaulter",
        scryfall_id: "cc0b15da-a45c-42f5-aafc-20ad9e38bf24",
        printed: PrintedCharacteristics {
            name: "Canyon Vaulter".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Kor".into(), "Pilot".into()],
            power: Some(3),
            toughness: Some(1),
            abilities: vec![pilot_main_phase_trigger(vec![Effect::until_end_of_turn(
                ObjectSelector::Triggering,
                Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
            )])],
            text_box: "Whenever this creature saddles a Mount or crews a Vehicle during your main phase, that Mount or Vehicle gains flying until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn reckless_velocitaur() -> CardDefinition {
    CardDefinition {
        key: "dft.reckless_velocitaur",
        scryfall_id: "8edd18be-3861-4510-ba6d-38ccba60bb5b",
        printed: PrintedCharacteristics {
            name: "Reckless Velocitaur".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Minotaur".into(), "Pilot".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![pilot_main_phase_trigger(vec![
                Effect::until_end_of_turn(ObjectSelector::Triggering, Modification::pump(2, 0)),
                Effect::until_end_of_turn(
                    ObjectSelector::Triggering,
                    Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                ),
            ])],
            text_box: "Whenever this creature saddles a Mount or crews a Vehicle during your main phase, that Mount or Vehicle gets +2/+0 and gains trample until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rover_blades() -> CardDefinition {
    CardDefinition {
        key: "dft.rover_blades",
        scryfall_id: "8855a999-83f6-4c0d-9444-3ff292f77d58",
        printed: PrintedCharacteristics {
            name: "Rover Blades".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into(), "Vehicle".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::DoubleStrike]),
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::AddKeywords(Keywords::of(&[Keyword::DoubleStrike]))],
            )],
            activated_abilities: vec![
                ActivatedAbilityDefinition::equip(ManaCost::parse("{4}")),
                ActivatedAbilityDefinition::crew(2),
            ],
            text_box: "Double strike\nEquipped creature has double strike.\nEquip {4}\nCrew 2 (Tap any number of creatures you control with total power 2 or more: This Vehicle becomes an artifact creature until end of turn. Creatures can't be attached to other permanents.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn guidelight_matrix() -> CardDefinition {
    let tap_for =
        |effect: Effect, restrictions: ActivationRestrictions| ActivatedAbilityDefinition {
            restrictions,
            costs: vec![PaymentCost::source(How::Tapped)],
            mana_cost: ManaCost::parse("{2}"),
            effects: vec![effect],
            ..Default::default()
        };
    let you_control = |subtype| {
        ObjectSelector::Target(TargetSpec::permanent_you_control(CardPredicate::subtype(
            subtype,
        )))
    };
    CardDefinition {
        key: "dft.guidelight_matrix",
        scryfall_id: "cccf7fb5-c043-4a1f-ad2f-edb280cb5037",
        printed: PrintedCharacteristics {
            name: "Guidelight Matrix".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::draw_cards(1.into())],
            )],
            activated_abilities: vec![
                tap_for(
                    Effect::until_end_of_turn(you_control("Mount"), Modification::Saddled),
                    ActivationRestrictions::sorcery(),
                ),
                tap_for(
                    Effect::until_end_of_turn(you_control("Vehicle"), Modification::BecomeCreature),
                    ActivationRestrictions::default(),
                ),
            ],
            text_box: "When this artifact enters, draw a card.\n{2}, {T}: Target Mount you control becomes saddled until end of turn. Activate only as a sorcery.\n{2}, {T}: Target Vehicle you control becomes an artifact creature until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// "When you cycle this card, ..."
fn when_you_cycle_this(program: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::YouCycleThis,
        intervening_if: None,
        program: program.into(),
    }
}

/// "Whenever you discard one or more cards, ..." (one trigger per simultaneous batch).
fn when_you_discard_cards(program: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::Discards {
            who: Actor::You,
            per: Per::Batch,
            card: TriggerSubject::any(CardPredicate::default()),
        },
        intervening_if: None,
        program: program.into(),
    }
}

fn valors_flagship() -> CardDefinition {
    CardDefinition {
        key: "dft.valors_flagship",
        scryfall_id: "8af1dddf-6c95-448b-acc8-df5a99202e9a",
        printed: PrintedCharacteristics {
            name: "Valor's Flagship".into(),
            mana_cost: Some(ManaCost::parse("{4}{W}{W}{W}")),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Vehicle".into()],
            power: Some(7),
            toughness: Some(7),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::FirstStrike, Keyword::Lifelink]),
            abilities: vec![when_you_cycle_this(vec![Effect::create_tokens(
                "token.pilot_1_1_c_crew_saddle",
                EffectValue::X,
            )])],
            activated_abilities: vec![
                ActivatedAbilityDefinition::crew(3),
                ActivatedAbilityDefinition::cycling(ManaCost::parse("{X}{2}{W}")),
            ],
            text_box: "Flying, first strike, lifelink\nCrew 3\nCycling {X}{2}{W} ({X}{2}{W}, Discard this card: Draw a card.)\nWhen you cycle this card, create X 1/1 colorless Pilot creature tokens with \"This token saddles Mounts and crews Vehicles as though its power were 2 greater.\"".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn webstrike_elite() -> CardDefinition {
    let target = TargetSpec::permanent(CardPredicate {
        card_types_any: vec![CardType::Artifact, CardType::Enchantment],
        ..Default::default()
    });
    CardDefinition {
        key: "dft.webstrike_elite",
        scryfall_id: "064cc22d-d424-4bc9-b8f0-88b170fd6c28",
        printed: PrintedCharacteristics {
            name: "Webstrike Elite".into(),
            mana_cost: Some(ManaCost::parse("{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Insect".into(), "Archer".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Reach]),
            abilities: vec![when_you_cycle_this(vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    min: 0,
                    exact_mana_value: Some(Box::new(EffectValue::X)),
                    ..TargetRequirement::one(target.clone())
                },
                effects: vec![Effect::destroy(ObjectSelector::Target(target))],
            }])],
            activated_abilities: vec![ActivatedAbilityDefinition::cycling(ManaCost::parse(
                "{X}{G}{G}",
            ))],
            text_box: "Reach\nCycling {X}{G}{G} ({X}{G}{G}, Discard this card: Draw a card.)\nWhen you cycle this card, destroy up to one target artifact or enchantment with mana value X.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn magmakin_artillerist() -> CardDefinition {
    CardDefinition {
        key: "dft.magmakin_artillerist",
        scryfall_id: "2ac26341-a100-424d-be84-33fbbf1b4078",
        printed: PrintedCharacteristics {
            name: "Magmakin Artillerist".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elemental".into(), "Pirate".into()],
            power: Some(1),
            toughness: Some(4),
            abilities: vec![
                when_you_discard_cards(vec![Effect::DealDamageToPlayer {
                    by: None,
                    player: PlayerSelector::EachOpponent,
                    amount: EffectValue::TriggeringAmount,
                }]),
                when_you_cycle_this(vec![Effect::DealDamageToPlayer {
                    by: None,
                    player: PlayerSelector::EachOpponent,
                    amount: 1.into(),
                }]),
            ],
            activated_abilities: vec![ActivatedAbilityDefinition::cycling(ManaCost::parse(
                "{1}{R}",
            ))],
            text_box: "Whenever you discard one or more cards, this creature deals that much damage to each opponent.\nCycling {1}{R} ({1}{R}, Discard this card: Draw a card.)\nWhen you cycle this card, it deals 1 damage to each opponent.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn marauding_mako() -> CardDefinition {
    CardDefinition {
        key: "dft.marauding_mako",
        scryfall_id: "9efbfd67-e0f5-43e0-9fff-1eb4a2bed0d8",
        printed: PrintedCharacteristics {
            name: "Marauding Mako".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Shark".into(), "Pirate".into()],
            power: Some(1),
            toughness: Some(1),
            abilities: vec![when_you_discard_cards(vec![Effect::put_counters(
                ObjectSelector::This,
                CounterKind::PlusOnePlusOne,
                EffectValue::TriggeringAmount,
            )])],
            activated_abilities: vec![ActivatedAbilityDefinition::cycling(ManaCost::parse(
                "{2}",
            ))],
            text_box: "Whenever you discard one or more cards, put that many +1/+1 counters on this creature.\nCycling {2} ({2}, Discard this card: Draw a card.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
