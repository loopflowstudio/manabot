//! Innistrad: Crimson Vow.
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, CompareOp, Condition, DamageKind, DayNight, Effect, EffectValue,
        LinkedExile, ObjectProperty, ObjectSelector, Per, PlayWindow, PlayerSelector,
        TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, AdditionalCost, BlockRestriction, CardDefinition, CardType,
        CardTypes, GraveyardExileCost, Keyword, Keywords, PrintedCharacteristics, Restriction,
        StaticAbility, StaticKeywordGrant, StaticRestriction, StaticScope,
    },
    effect::Modification,
    mana::{Color, Colors, ManaCost},
    permanent::CounterKind,
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        halana_and_alena_partners(),
        undying_malice(),
        fearful_villager(),
        hookhand_mariner(),
        weary_prisoner(),
        oakshade_stalker(),
        weaver_of_blossoms(),
        lambholt_raconteur(),
        avabruck_caretaker(),
        child_of_the_pack(),
        infestation_expert(),
        wolfkin_outcast(),
        volatile_arsonist(),
        wolf_strike(),
        into_the_night(),
        howlpack_piper(),
        concealing_curtains(),
        ill_tempered_loner(),
        ballista_watcher(),
        kessig_wolfrider(),
        voltaic_visionary(),
    ]
}

// ---------------------------------------------------------------------------
// Day/night werewolves (CR 702.145)
// ---------------------------------------------------------------------------

/// A daybound werewolf: `front` gains daybound and `back` nightbound, the
/// keywords that turn the card over as day and night change.
fn werewolf(
    key: &'static str,
    scryfall_id: &'static str,
    mut front: PrintedCharacteristics,
    mut back: PrintedCharacteristics,
) -> CardDefinition {
    front.keywords.insert(Keyword::Daybound);
    back.keywords.insert(Keyword::Nightbound);
    CardDefinition {
        key,
        scryfall_id,
        printed: front,
        back_face: Some(Box::new(back)),
    }
}

/// A werewolf's back face: a Werewolf creature with a color indicator.
fn night_face(
    name: &str,
    colors: &[Color],
    power: i32,
    toughness: i32,
    text_box: &str,
) -> PrintedCharacteristics {
    PrintedCharacteristics {
        name: name.into(),
        types: CardTypes::new([CardType::Creature]),
        subtypes: vec!["Werewolf".into()],
        power: Some(power),
        toughness: Some(toughness),
        color_override: Some(Colors::from_iter(colors.iter().copied())),
        text_box: text_box.into(),
        ..Default::default()
    }
}

/// A werewolf's front face: a Human Werewolf creature card.
fn day_face(
    name: &str,
    mana_cost: &str,
    power: i32,
    toughness: i32,
    text_box: &str,
) -> PrintedCharacteristics {
    PrintedCharacteristics {
        name: name.into(),
        mana_cost: Some(ManaCost::parse(mana_cost)),
        types: CardTypes::new([CardType::Creature]),
        subtypes: vec!["Human".into(), "Werewolf".into()],
        power: Some(power),
        toughness: Some(toughness),
        text_box: text_box.into(),
        ..Default::default()
    }
}

const DAYBOUND: &str =
    "Daybound (If a player casts no spells during their own turn, it becomes night next turn.)";
const NIGHTBOUND: &str = "Nightbound (If a player casts at least two spells during their own turn, it becomes day next turn.)";

/// "Wolf or Werewolf".
fn wolf_or_werewolf() -> CardPredicate {
    CardPredicate {
        any_of: vec![
            CardPredicate::subtype("Wolf"),
            CardPredicate::subtype("Werewolf"),
        ],
        ..Default::default()
    }
}

fn fearful_villager() -> CardDefinition {
    let menace = "Menace (This creature can't be blocked except by two or more creatures.)";
    werewolf(
        "vow.fearful_villager",
        "5eb3a08e-1d31-4ab9-854f-a86b060696ec",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            ..day_face(
                "Fearful Villager",
                "{2}{R}",
                2,
                3,
                &format!("{menace}\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            ..night_face(
                "Fearsome Werewolf",
                &[Color::Red],
                4,
                3,
                &format!("{menace}\n{NIGHTBOUND}"),
            )
        },
    )
}

fn hookhand_mariner() -> CardDefinition {
    werewolf(
        "vow.hookhand_mariner",
        "54a4b031-0919-44aa-a35e-68da7a27235a",
        day_face("Hookhand Mariner", "{3}{G}", 4, 4, DAYBOUND),
        PrintedCharacteristics {
            statics: vec![StaticAbility::BlockRestriction(
                BlockRestriction::CantBeBlockedBy(CardPredicate {
                    max_power: Some(2),
                    ..CardPredicate::creature()
                }),
            )],
            ..night_face(
                "Riphook Raider",
                &[Color::Green],
                6,
                4,
                &format!(
                    "This creature can't be blocked by creatures with power 2 or less.\n{NIGHTBOUND}"
                ),
            )
        },
    )
}

fn weary_prisoner() -> CardDefinition {
    werewolf(
        "vow.weary_prisoner",
        "e641467b-ac2e-4d29-aed7-5cc227c3b1ce",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Defender]),
            ..day_face(
                "Weary Prisoner",
                "{3}{R}",
                2,
                6,
                &format!("Defender\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::This,
                unless: None,
                kind: Restriction::AttacksEachCombat,
            })],
            ..night_face(
                "Wrathful Jailbreaker",
                &[Color::Red],
                6,
                6,
                &format!("This creature attacks each combat if able.\n{NIGHTBOUND}"),
            )
        },
    )
}

fn oakshade_stalker() -> CardDefinition {
    werewolf(
        "vow.oakshade_stalker",
        "8bcaa944-4e45-457c-be9c-07377b6ed08b",
        PrintedCharacteristics {
            subtypes: vec!["Human".into(), "Ranger".into(), "Werewolf".into()],
            additional_costs: vec![AdditionalCost::FlashSurcharge(ManaCost::parse("{2}"))],
            ..day_face(
                "Oakshade Stalker",
                "{2}{G}",
                3,
                3,
                &format!("You may cast this spell as though it had flash if you pay {{2}} more to cast it.\n{DAYBOUND}"),
            )
        },
        night_face("Moonlit Ambusher", &[Color::Green], 6, 3, NIGHTBOUND),
    )
}

fn weaver_of_blossoms() -> CardDefinition {
    werewolf(
        "vow.weaver_of_blossoms",
        "73bf2a0a-b97d-4b90-abd6-d1755734ea15",
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                tap_source: true,
                effects: vec![Effect::any_color_mana()],
                ..Default::default()
            }],
            ..day_face(
                "Weaver of Blossoms",
                "{2}{G}",
                2,
                3,
                &format!("{{T}}: Add one mana of any color.\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                tap_source: true,
                effects: vec![Effect::AddOneColorManaValue {
                    amount: 2.into(),
                    chosen_color: false,
                    creature_purposes: vec![],
                }],
                ..Default::default()
            }],
            ..night_face(
                "Blossom-Clad Werewolf",
                &[Color::Green],
                3,
                4,
                &format!("{{T}}: Add two mana of any one color.\n{NIGHTBOUND}"),
            )
        },
    )
}

/// "Whenever you cast a noncreature spell, this creature deals N damage to
/// each opponent."
fn noncreature_spell_pings(amount: i32) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::casts(
            Actor::You,
            CardPredicate {
                not_card_types: vec![CardType::Creature],
                ..Default::default()
            },
        ),
        intervening_if: None,
        effects: vec![Effect::DealDamageToPlayer {
            player: PlayerSelector::EachOpponent,
            amount: EffectValue::Fixed(amount),
        }],
    }
}

fn lambholt_raconteur() -> CardDefinition {
    werewolf(
        "vow.lambholt_raconteur",
        "0cbee24c-9147-46cb-a5f9-8d919c021aa4",
        PrintedCharacteristics {
            abilities: vec![noncreature_spell_pings(1)],
            ..day_face(
                "Lambholt Raconteur",
                "{3}{R}",
                2,
                4,
                &format!("Whenever you cast a noncreature spell, this creature deals 1 damage to each opponent.\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            abilities: vec![noncreature_spell_pings(2)],
            ..night_face(
                "Lambholt Ravager",
                &[Color::Red],
                4,
                4,
                &format!("Whenever you cast a noncreature spell, this creature deals 2 damage to each opponent.\n{NIGHTBOUND}"),
            )
        },
    )
}

fn avabruck_caretaker() -> CardDefinition {
    let combat = |effects| Ability::Triggered {
        condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
        intervening_if: None,
        effects,
    };
    werewolf(
        "vow.avabruck_caretaker",
        "c0c358b4-5af2-438f-8bd5-beb0ee6b518b",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Hexproof]),
            abilities: vec![combat(vec![Effect::TargetClause {
                requirement: TargetRequirement::another(TargetSpec::CreatureYouControl),
                effects: vec![Effect::put_counters(
                    ObjectSelector::Target(TargetSpec::CreatureYouControl),
                    CounterKind::PlusOnePlusOne,
                    2,
                )],
            }])],
            ..day_face(
                "Avabruck Caretaker",
                "{4}{G}{G}",
                4,
                4,
                &format!("Hexproof\nAt the beginning of combat on your turn, put two +1/+1 counters on another target creature you control.\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Hexproof]),
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::OtherYouControl(CardPredicate::permanent()),
                condition: None,
                keywords: Keywords::of(&[Keyword::Hexproof]),
            })],
            abilities: vec![combat(vec![Effect::put_counters(
                ObjectSelector::each_you_control(CardPredicate::creature()),
                CounterKind::PlusOnePlusOne,
                2,
            )])],
            ..night_face(
                "Hollowhenge Huntmaster",
                &[Color::Green],
                6,
                6,
                &format!("Hexproof\nOther permanents you control have hexproof.\nAt the beginning of combat on your turn, put two +1/+1 counters on each creature you control.\n{NIGHTBOUND}"),
            )
        },
    )
}

fn child_of_the_pack() -> CardDefinition {
    werewolf(
        "vow.child_of_the_pack",
        "cb168e3c-2c78-4e70-a39b-06aa6a47998c",
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{R}{G}"),
                effects: vec![Effect::create_tokens("token.wolf_2_2_g", 1)],
                ..Default::default()
            }],
            ..day_face(
                "Child of the Pack",
                "{2}{R}{G}",
                2,
                5,
                &format!("{{2}}{{R}}{{G}}: Create a 2/2 green Wolf creature token.\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            statics: vec![StaticAbility::continuous(
                StaticScope::OtherYouControl(CardPredicate::creature()),
                None,
                vec![Modification::pump(1, 0)],
            )],
            ..night_face(
                "Savage Packmate",
                &[Color::Red, Color::Green],
                5,
                5,
                &format!("Trample\nOther creatures you control get +1/+0.\n{NIGHTBOUND}"),
            )
        },
    )
}

/// "Whenever this creature enters or attacks, create N 1/1 green Insect
/// creature tokens."
fn insects_on_enter_or_attack(count: i32) -> Vec<Ability> {
    let insects = vec![Effect::create_tokens("token.insect_1_1_g", count)];
    vec![
        Ability::when_enters(TriggerSubject::This, insects.clone()),
        Ability::Triggered {
            condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
            intervening_if: None,
            effects: insects,
        },
    ]
}

fn infestation_expert() -> CardDefinition {
    werewolf(
        "vow.infestation_expert",
        "0936761c-7cdc-49ef-8a0d-ed79219f1056",
        PrintedCharacteristics {
            abilities: insects_on_enter_or_attack(1),
            ..day_face(
                "Infestation Expert",
                "{4}{G}",
                3,
                4,
                &format!("Whenever this creature enters or attacks, create a 1/1 green Insect creature token.\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            abilities: insects_on_enter_or_attack(2),
            ..night_face(
                "Infested Werewolf",
                &[Color::Green],
                4,
                5,
                &format!("Whenever this creature enters or attacks, create two 1/1 green Insect creature tokens.\n{NIGHTBOUND}"),
            )
        },
    )
}

fn wolfkin_outcast() -> CardDefinition {
    werewolf(
        "vow.wolfkin_outcast",
        "7a743426-6333-4ca6-9207-163b325ba435",
        PrintedCharacteristics {
            statics: vec![StaticAbility::CostsLess {
                amount: EffectValue::Fixed(2),
                condition: Some(Condition::ControlsAtLeast {
                    count: 1,
                    distinct_names: false,
                    predicate: wolf_or_werewolf(),
                }),
            }],
            ..day_face(
                "Wolfkin Outcast",
                "{5}{G}",
                5,
                4,
                &format!("This spell costs {{2}} less to cast if you control a Wolf or Werewolf.\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::ThisOr(Box::new(
                        TriggerSubject::another_you_control(wolf_or_werewolf()),
                    )),
                },
                intervening_if: None,
                effects: vec![Effect::DrawCards { count: 1.into() }],
            }],
            ..night_face(
                "Wedding Crasher",
                &[Color::Green],
                6,
                5,
                &format!("Whenever this creature or another Wolf or Werewolf you control dies, draw a card.\n{NIGHTBOUND}"),
            )
        },
    )
}

/// "Whenever this creature attacks, it deals N damage to each of up to one
/// target creature, up to one target player, and/or up to one target
/// planeswalker": three independent target clauses (CR 601.2c).
fn arsonist_attack(amount: i32) -> Ability {
    let planeswalker = TargetSpec::Permanent {
        predicate: CardPredicate {
            card_type: Some(CardType::Planeswalker),
            ..Default::default()
        },
    };
    Ability::Triggered {
        condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
        intervening_if: None,
        effects: vec![
            Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, TargetSpec::Creature),
                effects: vec![Effect::deal_damage(
                    amount,
                    ObjectSelector::Target(TargetSpec::Creature),
                )],
            },
            Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, TargetSpec::Player),
                effects: vec![Effect::DealDamageToPlayer {
                    player: PlayerSelector::Target(Box::new(TargetSpec::Player)),
                    amount: amount.into(),
                }],
            },
            Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, planeswalker.clone()),
                effects: vec![Effect::deal_damage(
                    amount,
                    ObjectSelector::Target(planeswalker),
                )],
            },
        ],
    }
}

fn volatile_arsonist() -> CardDefinition {
    let keywords = Keywords::of(&[Keyword::Menace, Keyword::Haste]);
    werewolf(
        "vow.volatile_arsonist",
        "87a02ac1-c43a-43cc-9c2b-628cfdeb4cbf",
        PrintedCharacteristics {
            keywords,
            abilities: vec![arsonist_attack(1)],
            ..day_face(
                "Volatile Arsonist",
                "{3}{R}{R}",
                4,
                4,
                &format!("Menace, haste\nWhenever this creature attacks, it deals 1 damage to each of up to one target creature, up to one target player, and/or up to one target planeswalker.\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            keywords,
            abilities: vec![arsonist_attack(2)],
            ..night_face(
                "Dire-Strain Anarchist",
                &[Color::Red],
                5,
                5,
                &format!("Menace, haste\nWhenever this creature attacks, it deals 2 damage to each of up to one target creature, up to one target player, and/or up to one target planeswalker.\n{NIGHTBOUND}"),
            )
        },
    )
}

fn wolf_strike() -> CardDefinition {
    let text_box = "Target creature you control gets +2/+0 until end of turn if it's night. Then it deals damage equal to its power to target creature you don't control.";
    CardDefinition {
        key: "vow.wolf_strike",
        scryfall_id: "02e9cd00-7ffd-44e1-aa0f-c94489ff4a0f",
        printed: PrintedCharacteristics {
            name: "Wolf Strike".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Instant]),
            targeting: vec![
                TargetRequirement::one(TargetSpec::CreatureYouControl),
                TargetRequirement::one(TargetSpec::CreatureOpponentControls),
            ],
            spell_effects: vec![
                Effect::If {
                    condition: Condition::DayNight(DayNight::Night),
                    then: vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::CreatureYouControl),
                        Modification::pump(2, 0),
                    )],
                    otherwise: vec![],
                },
                Effect::TargetCreaturesDealPowerDamageToLastTarget,
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn into_the_night() -> CardDefinition {
    let text_box =
        "It becomes night. Discard any number of cards, then draw that many cards plus one.";
    CardDefinition {
        key: "vow.into_the_night",
        scryfall_id: "b5a96286-0dda-4761-a1c5-241288c36275",
        printed: PrintedCharacteristics {
            name: "Into the Night".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::SetDayNight(DayNight::Night),
                Effect::SelectCards {
                    from: ObjectSelector::Zone(ZoneType::Hand),
                    predicate: CardPredicate::default(),
                    max_mana_value: None,
                    min: 0,
                    max: EffectValue::CardsInHand,
                    effects: vec![
                        Effect::move_to(ObjectSelector::Selected, ZoneType::Graveyard),
                        Effect::DrawCards {
                            count: ObjectSelector::Moved.count(),
                        },
                        Effect::DrawCards { count: 1.into() },
                    ],
                    if_declined: vec![Effect::DrawCards { count: 1.into() }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Transform triggers (CR 701.27)
// ---------------------------------------------------------------------------

fn howlpack_piper() -> CardDefinition {
    let piper = "This spell can't be countered.\n{1}{G}, {T}: You may put a creature card from your hand onto the battlefield. If it's a Wolf or Werewolf, untap this creature. Activate only as a sorcery.";
    let howler = "Whenever this creature enters or transforms into Wildsong Howler, look at the top six cards of your library. You may reveal a creature card from among them and put it into your hand. Put the rest on the bottom of your library in a random order.";
    let look = || {
        vec![Effect::LookAndSelect {
            random_order: true,
            reveal: true,
            to_battlefield: false,
            look: EffectValue::Fixed(6),
            min_select: 0,
            max_select: 1,
            predicate: CardPredicate::creature(),
            max_mana_value: None,
        }]
    };
    let put_wolf = Effect::SelectCards {
        from: ObjectSelector::Zone(ZoneType::Hand),
        predicate: CardPredicate::creature(),
        max_mana_value: None,
        min: 0,
        max: EffectValue::Fixed(1),
        effects: vec![
            Effect::move_to(ObjectSelector::Selected, ZoneType::Battlefield),
            Effect::If {
                condition: Condition::Compare {
                    left: Box::new(
                        ObjectSelector::Matching {
                            of: Box::new(ObjectSelector::Moved),
                            predicate: wolf_or_werewolf(),
                        }
                        .count(),
                    ),
                    op: CompareOp::Ge,
                    right: Box::new(EffectValue::Fixed(1)),
                },
                then: vec![Effect::untap(ObjectSelector::This)],
                otherwise: vec![],
            },
        ],
        if_declined: vec![],
    };
    werewolf(
        "vow.howlpack_piper",
        "c7ceaf83-09c0-4492-a75d-4c47bd421858",
        PrintedCharacteristics {
            statics: vec![StaticAbility::CantBeCountered],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{G}"),
                tap_source: true,
                sorcery_timing: true,
                effects: vec![put_wolf],
                ..Default::default()
            }],
            ..day_face(
                "Howlpack Piper",
                "{3}{G}",
                2,
                2,
                &format!("{piper}\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            // "Enters or transforms into" is one ability with two trigger
            // events; no event is both, so two abilities trigger alike.
            abilities: vec![
                Ability::when_enters(TriggerSubject::This, look()),
                Ability::Triggered {
                    condition: TriggerCondition::Transforms {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: look(),
                },
            ],
            ..night_face(
                "Wildsong Howler",
                &[Color::Green],
                4,
                4,
                &format!("{howler}\n{NIGHTBOUND}"),
            )
        },
    )
}

fn concealing_curtains() -> CardDefinition {
    let curtains = "Defender\n{2}{B}: Transform this creature. Activate only as a sorcery.";
    let eye = "Menace\nWhen this creature transforms into Revealing Eye, target opponent reveals their hand. You may choose a nonland card from it. If you do, that player discards that card, then draws a card.";
    CardDefinition {
        key: "vow.concealing_curtains",
        scryfall_id: "612b2e6e-fe8d-49ad-b845-6fa7fa59ffd1",
        printed: PrintedCharacteristics {
            name: "Concealing Curtains".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Wall".into()],
            power: Some(0),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Defender]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{B}"),
                sorcery_timing: true,
                effects: vec![Effect::TransformSource],
                ..Default::default()
            }],
            text_box: curtains.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Revealing Eye".into(),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Eye".into(), "Horror".into()],
            power: Some(3),
            toughness: Some(4),
            color_override: Some(Colors::from_iter([Color::Black])),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Transforms {
                    subject: TriggerSubject::This,
                },
                intervening_if: None,
                effects: vec![
                    Effect::RevealHandDiscardChosen {
                        target: TargetSpec::Opponent,
                        predicate: CardPredicate {
                            not_card_types: vec![CardType::Land],
                            ..Default::default()
                        },
                        optional: true,
                    },
                    Effect::if_you_do(vec![Effect::ForPlayer {
                        player: PlayerSelector::Target(Box::new(TargetSpec::Opponent)),
                        effects: vec![Effect::DrawCards { count: 1.into() }],
                    }]),
                ],
            }],
            text_box: eye.into(),
            ..Default::default()
        })),
    }
}

fn halana_and_alena_partners() -> CardDefinition {
    let text_box = "Reach (This creature can block creatures with flying.)\nFirst strike (This creature deals combat damage before creatures without first strike.)\nAt the beginning of combat on your turn, put X +1/+1 counters on another target creature you control, where X is Halana and Alena's power. That creature gains haste until end of turn.";
    CardDefinition {
        key: "vow.halana_and_alena_partners",
        scryfall_id: "608fa232-f5fe-4c58-9efe-fb780f454b19",
        printed: PrintedCharacteristics {
            name: "Halana and Alena, Partners".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Ranger".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Reach, Keyword::FirstStrike]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::another(TargetSpec::CreatureYouControl),
                    effects: vec![
                        Effect::put_counters(
                            ObjectSelector::Target(TargetSpec::CreatureYouControl),
                            CounterKind::PlusOnePlusOne,
                            ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
                        ),
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(TargetSpec::CreatureYouControl),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                        ),
                    ],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn undying_malice() -> CardDefinition {
    let text_box = "Until end of turn, target creature gains \"When this creature dies, return it to the battlefield tapped under its owner's control with a +1/+1 counter on it.\"";
    CardDefinition {
        key: "vow.undying_malice",
        scryfall_id: "8eb38041-043a-4b18-9d9a-f1283684e8f1",
        printed: PrintedCharacteristics {
            name: "Undying Malice".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Instant]),
            targeting: vec![TargetRequirement::one(TargetSpec::Creature)],
            spell_effects: vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::Creature),
                Modification::GrantTriggered(Box::new(Ability::Triggered {
                    condition: TriggerCondition::Dies {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![Effect::return_to_owner(
                        ObjectSelector::This,
                        true,
                        Some(CounterKind::PlusOnePlusOne.into()),
                    )],
                })),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Damage recipients (CR 120.3)
// ---------------------------------------------------------------------------

/// "Whenever [subject] is dealt damage, this deals that much damage to any target."
fn dealt_damage_returns(subject: TriggerSubject) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::IsDealtDamage {
            subject,
            kind: DamageKind::Any,
        },
        intervening_if: None,
        effects: vec![Effect::deal_damage(
            EffectValue::TriggeringAmount,
            ObjectSelector::Target(TargetSpec::AnyTarget),
        )],
    }
}

/// "{1}{R}: This creature gets +2/+0 until end of turn."
fn firebreathing_two() -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{1}{R}"),
        effects: vec![Effect::until_end_of_turn(
            ObjectSelector::This,
            Modification::pump(2, 0),
        )],
        ..Default::default()
    }
}

fn ill_tempered_loner() -> CardDefinition {
    werewolf(
        "vow.ill_tempered_loner",
        "f3d1e90b-0c99-46da-b4f6-4b7be27dbd5c",
        PrintedCharacteristics {
            abilities: vec![dealt_damage_returns(TriggerSubject::This)],
            activated_abilities: vec![firebreathing_two()],
            ..day_face(
                "Ill-Tempered Loner",
                "{2}{R}{R}",
                3,
                3,
                &format!("Whenever this creature is dealt damage, it deals that much damage to any target.\n{{1}}{{R}}: This creature gets +2/+0 until end of turn.\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            abilities: vec![dealt_damage_returns(TriggerSubject::you_control(
                CardPredicate::permanent(),
            ))],
            activated_abilities: vec![firebreathing_two()],
            ..night_face(
                "Howlpack Avenger",
                &[Color::Red],
                4,
                4,
                &format!("Whenever a permanent you control is dealt damage, this creature deals that much damage to any target.\n{{1}}{{R}}: This creature gets +2/+0 until end of turn.\n{NIGHTBOUND}"),
            )
        },
    )
}

fn ballista_watcher() -> CardDefinition {
    let ping = || Effect::deal_damage(1, ObjectSelector::Target(TargetSpec::AnyTarget));
    werewolf(
        "vow.ballista_watcher",
        "63d96c52-66ce-4b46-9a0b-7cd9a43f9253",
        PrintedCharacteristics {
            subtypes: vec!["Human".into(), "Soldier".into(), "Werewolf".into()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{R}"),
                tap_source: true,
                effects: vec![ping()],
                ..Default::default()
            }],
            ..day_face(
                "Ballista Watcher",
                "{2}{R}{R}",
                4,
                3,
                &format!("{{2}}{{R}}, {{T}}: This creature deals 1 damage to any target.\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{R}"),
                effects: vec![
                    ping(),
                    Effect::until_end_of_turn(
                        ObjectSelector::Matching {
                            of: Box::new(ObjectSelector::DamagedThisWay),
                            predicate: CardPredicate::creature(),
                        },
                        Modification::CantBlock,
                    ),
                ],
                ..Default::default()
            }],
            ..night_face(
                "Ballista Wielder",
                &[Color::Red],
                5,
                5,
                &format!("{{2}}{{R}}: This creature deals 1 damage to any target. A creature dealt damage this way can't block this turn.\n{NIGHTBOUND}"),
            )
        },
    )
}

// ---------------------------------------------------------------------------
// Graveyard-exile costs and linked exile (CR 602.2b, 607.2a)
// ---------------------------------------------------------------------------

fn kessig_wolfrider() -> CardDefinition {
    let text_box = "Menace\n{2}{R}, {T}, Exile three cards from your graveyard: Create a 3/2 red Wolf creature token.";
    CardDefinition {
        key: "vow.kessig_wolfrider",
        scryfall_id: "180b1a4f-c071-4742-9c57-9d775be0ed4f",
        printed: PrintedCharacteristics {
            name: "Kessig Wolfrider".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Knight".into()],
            power: Some(1),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Menace]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{R}"),
                tap_source: true,
                exile_from_graveyard: Some(GraveyardExileCost {
                    predicate: CardPredicate::default(),
                    count: 3,
                }),
                effects: vec![Effect::create_tokens("token.wolf_3_2_r", 1)],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: None,
    }
}

fn voltaic_visionary() -> CardDefinition {
    let front = "{T}: This creature deals 2 damage to you. Exile the top card of your library. You may play that card this turn. Activate only as a sorcery.\nWhen you play a card exiled with this creature, transform this creature.";
    CardDefinition {
        key: "vow.voltaic_visionary",
        scryfall_id: "a8b85386-462b-46f8-9412-fd47ed1dc1da",
        printed: PrintedCharacteristics {
            name: "Voltaic Visionary".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Wizard".into()],
            power: Some(3),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::PlaysExiledWithThis { who: Actor::You },
                intervening_if: None,
                effects: vec![Effect::TransformSource],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                tap_source: true,
                sorcery_timing: true,
                effects: vec![
                    Effect::deal_damage(2, ObjectSelector::You),
                    Effect::exile_linked(
                        ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(1))),
                        LinkedExile::WithSource,
                    ),
                    Effect::GrantPlay {
                        what: ObjectSelector::Moved,
                        until: PlayWindow::ThisTurn,
                        play_lands: true,
                        flashback: false,
                        face_down: false,
                        condition: None,
                    },
                ],
                ..Default::default()
            }],
            text_box: front.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Volt-Charged Berserker".into(),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Berserker".into()],
            power: Some(4),
            toughness: Some(3),
            color_override: Some(Colors::from_iter([Color::Red])),
            statics: vec![StaticAbility::BlockRestriction(
                BlockRestriction::CantBlock(CardPredicate::default()),
            )],
            text_box: "This creature can't block.".into(),
            ..Default::default()
        })),
    }
}
