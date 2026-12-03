//! Innistrad: Crimson Vow.
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, CompareOp, Condition, DamageKind, DayNight, Effect, EffectValue,
        LinkedExile, ObjectProperty, ObjectSelector, PaymentCost, Per, PlayWindow, PlayerSelector,
        SpellTargetFilter, TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject,
        TurnCount, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, AdditionalCost, BlockRestriction,
        CardDefinition, CardType, CardTypes, DamageRecipient, DamageSource, DamageTransform,
        EntryScope, Keyword, Keywords, PrintedCharacteristics, ReplacementEffect, Restriction,
        SacrificeCost, StaticAbility, StaticKeywordGrant, StaticRestriction, StaticScope,
    },
    effect::Modification,
    mana::{Color, Colors, ManaCost},
    payment::How,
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
        ragged_recluse(),
        hungry_ridgewolf(),
        packsong_pup(),
        lightning_wolf(),
        snarling_wolf(),
        sporeback_wolf(),
        runebound_wolf(),
        ascendant_packleader(),
        flourishing_hunter(),
        howling_moon(),
        desperate_farmer(),
        panicked_bystander(),
        ulvenwald_oddity(),
        diver_skaab(),
        overcharged_amalgam(),
        repository_skaab(),
        stitched_assistant(),
        fell_stinger(),
        graf_reaver(),
        mindleech_ghoul(),
        rot_tide_gargantua(),
        skull_skaab(),
        gryff_rider(),
        gryffwing_cavalry(),
        hopeful_initiate(),
        parish_blade_trainee(),
        savior_of_ollenbock(),
        apprentice_sharpshooter(),
        cloaked_cadet(),
        rural_recruit(),
        torens_fist_of_the_angels(),
        magma_pummeler(),
        patchwork_crawler(),
        geralf_visionary_stitcher(),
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

fn creature_face(
    name: &str,
    subtypes: &[&str],
    power: i32,
    toughness: i32,
    text_box: &str,
) -> PrintedCharacteristics {
    PrintedCharacteristics {
        name: name.into(),
        types: CardTypes::new([CardType::Creature]),
        subtypes: subtypes.iter().map(|&subtype| subtype.into()).collect(),
        power: Some(power),
        toughness: Some(toughness),
        text_box: text_box.into(),
        ..Default::default()
    }
}

fn creature(
    name: &str,
    mana_cost: &str,
    subtypes: &[&str],
    power: i32,
    toughness: i32,
    text_box: &str,
) -> PrintedCharacteristics {
    PrintedCharacteristics {
        mana_cost: Some(ManaCost::parse(mana_cost)),
        ..creature_face(name, subtypes, power, toughness, text_box)
    }
}

fn back_face(
    name: &str,
    colors: &[Color],
    subtypes: &[&str],
    power: i32,
    toughness: i32,
    text_box: &str,
) -> PrintedCharacteristics {
    PrintedCharacteristics {
        color_override: Some(Colors::from_iter(colors.iter().copied())),
        ..creature_face(name, subtypes, power, toughness, text_box)
    }
}

fn day_face(
    name: &str,
    mana_cost: &str,
    power: i32,
    toughness: i32,
    text_box: &str,
) -> PrintedCharacteristics {
    creature(
        name,
        mana_cost,
        &["Human", "Werewolf"],
        power,
        toughness,
        text_box,
    )
}

fn night_face(
    name: &str,
    colors: &[Color],
    power: i32,
    toughness: i32,
    text_box: &str,
) -> PrintedCharacteristics {
    back_face(name, colors, &["Werewolf"], power, toughness, text_box)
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
                costs: vec![PaymentCost::source(How::Tapped)],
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
                costs: vec![PaymentCost::source(How::Tapped)],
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
        condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
        intervening_if: None,
        effects: vec![Effect::DealDamageToPlayer {
            player: PlayerSelector::EachOpponent,
            amount: EffectValue::Fixed(amount),
            by: None,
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
                effects: vec![Effect::draw_cards(1.into())],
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

/// Choose the three optional targets independently (CR 601.2c), then deal
/// damage to the remaining legal targets in one batch (CR 608.2b).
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
                effects: vec![],
            },
            Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, TargetSpec::Player),
                effects: vec![],
            },
            Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, planeswalker),
                effects: vec![],
            },
            Effect::Simultaneously {
                effects: (0..3)
                    .map(|clause| Effect::deal_damage(amount, ObjectSelector::ClauseTarget(clause)))
                    .collect(),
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
                    distinct_names: false,
                    may: false,
                    from: ObjectSelector::Zone(ZoneType::Hand),
                    predicate: CardPredicate::default(),
                    max_mana_value: None,
                    min: 0,
                    max: EffectValue::CardsInHand,
                    effects: vec![
                        Effect::move_to(ObjectSelector::Selected, ZoneType::Graveyard),
                        Effect::draw_cards(ObjectSelector::Moved.count()),
                        Effect::draw_cards(1.into()),
                    ],
                    if_declined: vec![Effect::draw_cards(1.into())],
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
    let put_wolf = Effect::SelectCards {
        distinct_names: false,
        may: false,
        from: ObjectSelector::Zone(ZoneType::Hand),
        predicate: CardPredicate::creature(),
        max_mana_value: None,
        min: 0,
        max: EffectValue::Fixed(1),
        effects: vec![
            Effect::move_to(ObjectSelector::Selected, ZoneType::Battlefield),
            Effect::If {
                condition: Condition::compare(
                    ObjectSelector::Matching {
                        of: Box::new(ObjectSelector::Moved),
                        predicate: wolf_or_werewolf(),
                    }
                    .count(),
                    CompareOp::Ge,
                    1,
                ),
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
                costs: vec![PaymentCost::source(How::Tapped)],
                restrictions: ActivationRestrictions::sorcery(),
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
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Transforms {
                    subject: TriggerSubject::This,
                    into: Some(CardPredicate {
                        named: Some("Wildsong Howler".into()),
                        ..Default::default()
                    }),
                    or_enters: true,
                },
                intervening_if: None,
                effects: vec![Effect::LookAndSelect {
                    random_order: true,
                    reveal: true,
                    to_battlefield: false,
                    look: EffectValue::Fixed(6),
                    min_select: 0,
                    max_select: 1,
                    predicate: CardPredicate::creature(),
                    max_mana_value: None,
                }],
            }],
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
            keywords: Keywords::of(&[Keyword::Defender]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{B}"),
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::TransformSource],
                ..Default::default()
            }],
            ..creature("Concealing Curtains", "{B}", &["Wall"], 0, 4, curtains)
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Transforms {
                    subject: TriggerSubject::This,
                    into: Some(CardPredicate {
                        named: Some("Revealing Eye".into()),
                        ..Default::default()
                    }),
                    or_enters: false,
                },
                intervening_if: None,
                effects: vec![
                    Effect::RevealHandDiscardChosen {
                        target: TargetSpec::Opponent,
                        predicate: CardPredicate::nonland(),
                        optional: true,
                    },
                    Effect::if_you_do(vec![Effect::DrawCards {
                        who: PlayerSelector::Target(Box::new(TargetSpec::Opponent)),
                        count: 1.into(),
                    }]),
                ],
            }],
            ..back_face(
                "Revealing Eye",
                &[Color::Black],
                &["Eye", "Horror"],
                3,
                4,
                eye,
            )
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
                costs: vec![PaymentCost::source(How::Tapped)],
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
            keywords: Keywords::of(&[Keyword::Menace]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{R}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::ExileFromGraveyard {
                        predicate: CardPredicate::default(),
                        count: 3,
                    },
                ],
                effects: vec![Effect::create_tokens("token.wolf_3_2_r", 1)],
                ..Default::default()
            }],
            ..creature(
                "Kessig Wolfrider",
                "{R}",
                &["Human", "Knight"],
                1,
                2,
                text_box,
            )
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
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::PlaysExiledWithThis { who: Actor::You },
                intervening_if: None,
                effects: vec![Effect::TransformSource],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                restrictions: ActivationRestrictions::sorcery(),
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
            ..creature(
                "Voltaic Visionary",
                "{1}{R}",
                &["Human", "Wizard"],
                3,
                1,
                front,
            )
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            statics: vec![StaticAbility::BlockRestriction(
                BlockRestriction::CantBlock(CardPredicate::default()),
            )],
            ..back_face(
                "Volt-Charged Berserker",
                &[Color::Red],
                &["Human", "Berserker"],
                4,
                3,
                "This creature can't block.",
            )
        })),
    }
}

// ---------------------------------------------------------------------------
// Wolves and transforming humans
// ---------------------------------------------------------------------------

/// "At the beginning of your end step, if [condition], transform this creature."
fn end_step_transform(condition: Condition) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
        intervening_if: Some(condition),
        effects: vec![Effect::TransformSource],
    }
}

/// "if you control another Wolf or Werewolf": the source is left out by
/// identity, whatever its own creature types (CR 109.4).
fn another_wolf_or_werewolf() -> Condition {
    Condition::compare(
        ObjectSelector::each_other_you_control(wolf_or_werewolf()).count(),
        CompareOp::Ge,
        1,
    )
}

/// "{cost}: This creature gains [keyword] until end of turn."
fn gains_until_end_of_turn(cost: &str, keyword: Keyword) -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse(cost),
        effects: vec![Effect::until_end_of_turn(
            ObjectSelector::This,
            Modification::AddKeywords(Keywords::of(&[keyword])),
        )],
        ..Default::default()
    }
}

fn ragged_recluse() -> CardDefinition {
    CardDefinition {
        key: "vow.ragged_recluse",
        scryfall_id: "7fb728de-0d6e-4b32-b0c4-edd7382d1391",
        printed: PrintedCharacteristics {
            abilities: vec![end_step_transform(Condition::this_turn_at_least(
                PlayerSelector::You,
                TurnCount::CardsDiscarded,
                1,
            ))],
            ..creature(
                "Ragged Recluse",
                "{1}{B}",
                &["Human", "Peasant"],
                2,
                1,
                "At the beginning of your end step, if you discarded a card this turn, transform this creature.",
            )
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                // Two players: the defending player (CR 506.2) is the
                // opponent, whether it attacks them or their planeswalker.
                effects: vec![
                    Effect::LoseLife {
                        player: PlayerSelector::EachOpponent,
                        amount: 1.into(),
                    },
                    Effect::gain_life(1),
                ],
            }],
            ..back_face(
                "Odious Witch",
                &[Color::Black],
                &["Human", "Warlock"],
                3,
                3,
                "Whenever this creature attacks, defending player loses 1 life and you gain 1 life.",
            )
        })),
    }
}

fn hungry_ridgewolf() -> CardDefinition {
    CardDefinition {
        key: "vow.hungry_ridgewolf",
        scryfall_id: "804e0e1d-9c9c-46e6-8533-88e18a91ceff",
        printed: PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(another_wolf_or_werewolf()),
                vec![
                    Modification::pump(1, 0),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                ],
            )],
            ..creature(
                "Hungry Ridgewolf",
                "{1}{R}",
                &["Wolf"],
                2,
                2,
                "As long as you control another Wolf or Werewolf, this creature gets +1/+0 and has trample.",
            )
        },
        back_face: None,
    }
}

fn packsong_pup() -> CardDefinition {
    CardDefinition {
        key: "vow.packsong_pup",
        scryfall_id: "d43d9686-a5e4-413b-8a34-3430788dd1b9",
        printed: PrintedCharacteristics {
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                    intervening_if: Some(another_wolf_or_werewolf()),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                },
                Ability::Triggered {
                    condition: TriggerCondition::Dies {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![Effect::gain_life(EffectValue::SourcePower)],
                },
            ],
            ..creature(
                "Packsong Pup",
                "{1}{G}",
                &["Wolf"],
                1,
                1,
                "At the beginning of combat on your turn, if you control another Wolf or Werewolf, put a +1/+1 counter on this creature.\nWhen this creature dies, you gain life equal to its power.",
            )
        },
        back_face: None,
    }
}

fn lightning_wolf() -> CardDefinition {
    CardDefinition {
        key: "vow.lightning_wolf",
        scryfall_id: "7211e4c3-e940-41da-88e4-4630eab447a6",
        printed: PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions::sorcery(),
                ..gains_until_end_of_turn("{1}{R}", Keyword::FirstStrike)
            }],
            ..creature(
                "Lightning Wolf",
                "{3}{R}",
                &["Wolf"],
                4,
                3,
                "{1}{R}: This creature gains first strike until end of turn. Activate only as a sorcery.",
            )
        },
        back_face: None,
    }
}

fn snarling_wolf() -> CardDefinition {
    CardDefinition {
        key: "vow.snarling_wolf",
        scryfall_id: "ecd271d7-a3c8-4448-b8e2-bcef5d7e9118",
        printed: PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{G}"),
                restrictions: ActivationRestrictions::once_each_turn(),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(2, 2),
                )],
                ..Default::default()
            }],
            ..creature(
                "Snarling Wolf",
                "{G}",
                &["Wolf"],
                1,
                1,
                "{1}{G}: This creature gets +2/+2 until end of turn. Activate only once each turn.",
            )
        },
        back_face: None,
    }
}

fn sporeback_wolf() -> CardDefinition {
    CardDefinition {
        key: "vow.sporeback_wolf",
        scryfall_id: "3fb04879-9348-4d4f-9a23-c82fd99d04c6",
        printed: PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::YourTurn),
                vec![Modification::pump(0, 2)],
            )],
            ..creature(
                "Sporeback Wolf",
                "{1}{G}",
                &["Wolf"],
                2,
                2,
                "During your turn, this creature gets +0/+2.",
            )
        },
        back_face: None,
    }
}

fn runebound_wolf() -> CardDefinition {
    CardDefinition {
        key: "vow.runebound_wolf",
        scryfall_id: "6f9615f0-376f-4ac0-b269-5f497f2b5223",
        printed: PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{R}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::deal_damage(
                    ObjectSelector::each_you_control(wolf_or_werewolf()).count(),
                    ObjectSelector::Target(TargetSpec::Opponent),
                )],
                ..Default::default()
            }],
            ..creature(
                "Runebound Wolf",
                "{1}{R}",
                &["Wolf"],
                2,
                2,
                "{3}{R}, {T}: This creature deals damage equal to the number of Wolves and Werewolves you control to target opponent.",
            )
        },
        back_face: None,
    }
}

fn ascendant_packleader() -> CardDefinition {
    let mana_value_four = |predicate: CardPredicate| CardPredicate {
        min_mana_value: Some(4),
        ..predicate
    };
    CardDefinition {
        key: "vow.ascendant_packleader",
        scryfall_id: "142c5b67-5de9-41da-b57f-7ce771457a3e",
        printed: PrintedCharacteristics {
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                on: EntryScope::This,
                kind: CounterKind::PlusOnePlusOne,
                count: 1.into(),
                condition: Some(Condition::ControlsAtLeast {
                    distinct_names: false,
                    count: 1,
                    predicate: mana_value_four(CardPredicate::permanent()),
                }),
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Casts {
                    who: Actor::You,
                    predicate: mana_value_four(CardPredicate::default()),
                    nth: None,
                    targets: SpellTargetFilter::Any,
                },
                intervening_if: None,
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            }],
            ..creature(
                "Ascendant Packleader",
                "{G}",
                &["Wolf"],
                2,
                1,
                "This creature enters with a +1/+1 counter on it if you control a permanent with mana value 4 or greater.\nWhenever you cast a spell with mana value 4 or greater, put a +1/+1 counter on this creature.",
            )
        },
        back_face: None,
    }
}

fn flourishing_hunter() -> CardDefinition {
    CardDefinition {
        key: "vow.flourishing_hunter",
        scryfall_id: "2abc54df-773d-4f46-b241-e1f42af8ab95",
        printed: PrintedCharacteristics {
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::gain_life(
                    ObjectSelector::each_other_you_control(CardPredicate::creature())
                        .property(ObjectProperty::Toughness, Aggregate::Max),
                )],
            )],
            ..creature(
                "Flourishing Hunter",
                "{4}{G}{G}",
                &["Wolf", "Spirit"],
                6,
                6,
                "When this creature enters, you gain life equal to the greatest toughness among other creatures you control.",
            )
        },
        back_face: None,
    }
}

fn howling_moon() -> CardDefinition {
    let text_box = "At the beginning of combat on your turn, target Wolf or Werewolf you control gets +2/+2 until end of turn.\nWhenever an opponent casts their second spell each turn, create a 2/2 green Wolf creature token.";
    let wolf = TargetSpec::PermanentYouControl {
        predicate: wolf_or_werewolf(),
    };
    CardDefinition {
        key: "vow.howling_moon",
        scryfall_id: "ca50b6a5-2e58-4de3-b0e1-0b33536f69a6",
        printed: PrintedCharacteristics {
            name: "Howling Moon".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                    intervening_if: None,
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(wolf),
                        Modification::pump(2, 2),
                    )],
                },
                Ability::Triggered {
                    condition: TriggerCondition::Casts {
                        who: Actor::Opponent,
                        predicate: CardPredicate::default(),
                        nth: Some(2),
                        targets: SpellTargetFilter::Any,
                    },
                    intervening_if: None,
                    effects: vec![Effect::create_tokens("token.wolf_2_2_g", 1)],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: None,
    }
}

fn desperate_farmer() -> CardDefinition {
    let lifelink = Keywords::of(&[Keyword::Lifelink]);
    CardDefinition {
        key: "vow.desperate_farmer",
        scryfall_id: "467c566e-7f6a-40c9-8fd7-da6ae96df56c",
        printed: PrintedCharacteristics {
            keywords: lifelink,
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::another_you_control(CardPredicate::creature()),
                },
                intervening_if: None,
                effects: vec![Effect::TransformSource],
            }],
            ..creature(
                "Desperate Farmer",
                "{2}{B}",
                &["Human", "Peasant"],
                2,
                2,
                "Lifelink\nWhen another creature you control dies, transform this creature.",
            )
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            keywords: lifelink,
            ..back_face(
                "Depraved Harvester",
                &[Color::Black],
                &["Human", "Knight"],
                4,
                3,
                "Lifelink",
            )
        })),
    }
}

fn panicked_bystander() -> CardDefinition {
    let mourn = || Ability::Triggered {
        condition: TriggerCondition::Dies {
            subject: TriggerSubject::ThisOr(Box::new(TriggerSubject::another_you_control(
                CardPredicate::creature(),
            ))),
        },
        intervening_if: None,
        effects: vec![Effect::gain_life(1)],
    };
    let mourn_text =
        "Whenever this creature or another creature you control dies, you gain 1 life.";
    CardDefinition {
        key: "vow.panicked_bystander",
        scryfall_id: "031c5cff-e579-432a-bcee-864b12eb0558",
        printed: PrintedCharacteristics {
            abilities: vec![
                mourn(),
                end_step_transform(Condition::this_turn_at_least(
                    PlayerSelector::You,
                    TurnCount::LifeGained,
                    3,
                )),
            ],
            ..creature(
                "Panicked Bystander",
                "{1}{W}",
                &["Human", "Peasant"],
                2,
                2,
                &format!("{mourn_text}\nAt the beginning of your end step, if you gained 3 or more life this turn, transform this creature."),
            )
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            abilities: vec![mourn()],
            activated_abilities: vec![gains_until_end_of_turn("{1}{B}", Keyword::Deathtouch)],
            ..back_face(
                "Cackling Culprit",
                &[Color::Black],
                &["Human", "Rogue"],
                3,
                5,
                &format!("{mourn_text}\n{{1}}{{B}}: This creature gains deathtouch until end of turn."),
            )
        })),
    }
}

fn ulvenwald_oddity() -> CardDefinition {
    let trample_haste = Keywords::of(&[Keyword::Trample, Keyword::Haste]);
    CardDefinition {
        key: "vow.ulvenwald_oddity",
        scryfall_id: "5fdf5fc4-69c8-4a59-9095-c2feefb64371",
        printed: PrintedCharacteristics {
            keywords: trample_haste,
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}{G}{G}"),
                effects: vec![Effect::TransformSource],
                ..Default::default()
            }],
            ..creature(
                "Ulvenwald Oddity",
                "{2}{G}{G}",
                &["Beast"],
                4,
                4,
                "Trample, haste\n{5}{G}{G}: Transform this creature.",
            )
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            keywords: trample_haste,
            statics: vec![StaticAbility::continuous(
                StaticScope::OtherYouControl(CardPredicate::creature()),
                None,
                vec![
                    Modification::pump(1, 1),
                    Modification::AddKeywords(trample_haste),
                ],
            )],
            ..back_face(
                "Ulvenwald Behemoth",
                &[Color::Green],
                &["Beast", "Horror"],
                8,
                8,
                "Trample, haste\nOther creatures you control get +1/+1 and have trample and haste.",
            )
        })),
    }
}

const EXPLOIT: &str = "Exploit (When this creature enters, you may sacrifice a creature.)";

/// A Zombie creature with exploit and the rest of its printed abilities.
fn exploit_zombie(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    subtypes: &[&str],
    (power, toughness): (i32, i32),
    keywords: &[Keyword],
    abilities: Vec<Ability>,
    text_box: String,
) -> CardDefinition {
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            mana_cost: Some(ManaCost::parse(cost)),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes.iter().map(|&subtype| subtype.into()).collect(),
            power: Some(power),
            toughness: Some(toughness),
            keywords: Keywords::of(keywords),
            abilities: std::iter::once(Ability::exploit())
                .chain(abilities)
                .collect(),
            text_box,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn diver_skaab() -> CardDefinition {
    let target = TargetSpec::Creature;
    exploit_zombie(
        "vow.diver_skaab",
        "38b5fdf4-3884-436f-8066-bc7593e72b02",
        "Diver Skaab",
        "{3}{U}{U}",
        &["Zombie"],
        (3, 5),
        &[],
        vec![Ability::when_exploits(vec![Effect::TargetClause {
            requirement: TargetRequirement::one(target.clone()),
            effects: vec![Effect::OwnerPutsIntoLibrary {
                target,
                top: true,
                if_top: Vec::new(),
            }],
        }])],
        format!("{EXPLOIT}\nWhen this creature exploits a creature, target creature's owner puts it on their choice of the top or bottom of their library."),
    )
}

fn overcharged_amalgam() -> CardDefinition {
    exploit_zombie(
        "vow.overcharged_amalgam",
        "dbbcd63d-6c25-47a6-a76c-ac53bf12949c",
        "Overcharged Amalgam",
        "{2}{U}{U}",
        &["Zombie", "Horror"],
        (3, 3),
        &[Keyword::Flash, Keyword::Flying],
        vec![Ability::when_exploits(vec![Effect::TargetClause {
            requirement: TargetRequirement::one(TargetSpec::SpellOrAbility),
            effects: vec![Effect::CounterStackObject {
                what: ObjectSelector::Target(TargetSpec::SpellOrAbility),
            }],
        }])],
        format!("Flash\nFlying\n{EXPLOIT}\nWhen this creature exploits a creature, counter target spell, activated ability, or triggered ability."),
    )
}

fn repository_skaab() -> CardDefinition {
    exploit_zombie(
        "vow.repository_skaab",
        "7cc22c2a-535a-46b5-817c-da5850abd669",
        "Repository Skaab",
        "{3}{U}",
        &["Zombie"],
        (3, 3),
        &[],
        vec![Ability::when_exploits(vec![Effect::return_to_hand(
            ObjectSelector::Target(TargetSpec::GraveyardCardYouOwn {
                predicate: CardPredicate::instant_or_sorcery(),
            }),
        )])],
        format!("{EXPLOIT}\nWhen this creature exploits a creature, return target instant or sorcery card from your graveyard to your hand."),
    )
}

fn stitched_assistant() -> CardDefinition {
    exploit_zombie(
        "vow.stitched_assistant",
        "c1debb8c-d5e0-49e5-ab27-2d50e6f9d8d2",
        "Stitched Assistant",
        "{2}{U}",
        &["Zombie"],
        (3, 2),
        &[],
        vec![Ability::when_exploits(vec![
            Effect::Scry { count: 1 },
            Effect::draw_cards(EffectValue::Fixed(1)),
        ])],
        format!("{EXPLOIT}\nWhen this creature exploits a creature, scry 1, then draw a card. (To scry 1, look at the top card of your library, then you may put that card on the bottom.)"),
    )
}

fn fell_stinger() -> CardDefinition {
    let player = PlayerSelector::Target(Box::new(TargetSpec::Player));
    exploit_zombie(
        "vow.fell_stinger",
        "27347849-6c07-42c0-bee4-74f93d7ad511",
        "Fell Stinger",
        "{2}{B}",
        &["Zombie", "Scorpion"],
        (3, 2),
        &[Keyword::Deathtouch],
        vec![Ability::when_exploits(vec![
            Effect::DrawCards {
                who: player.clone(),
                count: 2.into(),
            },
            Effect::LoseLife {
                player,
                amount: 2.into(),
            },
        ])],
        format!("Deathtouch\n{EXPLOIT}\nWhen this creature exploits a creature, target player draws two cards and loses 2 life."),
    )
}

fn graf_reaver() -> CardDefinition {
    exploit_zombie(
        "vow.graf_reaver",
        "0bb2103b-3462-4439-a1e1-243a15c5f318",
        "Graf Reaver",
        "{1}{B}",
        &["Zombie", "Warrior"],
        (3, 3),
        &[],
        vec![
            Ability::when_exploits(vec![Effect::destroy(ObjectSelector::Target(
                TargetSpec::Permanent {
                    predicate: CardPredicate::card_type(CardType::Planeswalker),
                },
            ))]),
            Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                effects: vec![Effect::DealDamageToPlayer {
                    by: None,
                    player: PlayerSelector::You,
                    amount: 1.into(),
                }],
            },
        ],
        format!("{EXPLOIT}\nWhen this creature exploits a creature, destroy target planeswalker.\nAt the beginning of your upkeep, this creature deals 1 damage to you."),
    )
}

fn mindleech_ghoul() -> CardDefinition {
    exploit_zombie(
        "vow.mindleech_ghoul",
        "f5c4e00d-128a-4ddb-9e1b-3ee93121b262",
        "Mindleech Ghoul",
        "{1}{B}",
        &["Zombie"],
        (2, 2),
        &[],
        vec![Ability::when_exploits(vec![Effect::ForPlayer {
            player: PlayerSelector::EachOpponent,
            effects: vec![Effect::SelectCards {
                may: false,
                distinct_names: false,
                from: ObjectSelector::Zone(ZoneType::Hand),
                predicate: CardPredicate::default(),
                max_mana_value: None,
                min: 1,
                max: EffectValue::Fixed(1),
                effects: vec![Effect::move_to(ObjectSelector::Selected, ZoneType::Exile)],
                if_declined: vec![],
            }],
        }])],
        format!("{EXPLOIT}\nWhen this creature exploits a creature, each opponent exiles a card from their hand."),
    )
}

fn rot_tide_gargantua() -> CardDefinition {
    exploit_zombie(
        "vow.rot_tide_gargantua",
        "1eafefd0-3a9e-400e-8c75-0825aeb2ded1",
        "Rot-Tide Gargantua",
        "{3}{B}{B}",
        &["Zombie", "Kraken"],
        (5, 4),
        &[],
        vec![Ability::when_exploits(vec![Effect::ForPlayer {
            player: PlayerSelector::EachOpponent,
            effects: vec![Effect::sacrifice(CardPredicate::creature())],
        }])],
        format!("{EXPLOIT}\nWhen this creature exploits a creature, each opponent sacrifices a creature of their choice."),
    )
}

fn skull_skaab() -> CardDefinition {
    exploit_zombie(
        "vow.skull_skaab",
        "268fd7e7-0105-4c39-a3ea-77ed32214ff3",
        "Skull Skaab",
        "{U}{B}",
        &["Zombie"],
        (2, 2),
        &[],
        vec![Ability::Triggered {
            intervening_if: None,
            condition: TriggerCondition::Exploits {
                subject: TriggerSubject::you_control(CardPredicate::creature()),
                sacrificed: CardPredicate::creature().and_not(CardPredicate::token()),
            },
            effects: vec![Effect::create_tokens("token.zombie", 1)],
        }],
        format!("{EXPLOIT}\nWhenever a creature you control exploits a nontoken creature, create a 2/2 black Zombie creature token."),
    )
}

// ---------------------------------------------------------------------------
// Training (CR 702.149)
// ---------------------------------------------------------------------------

const TRAINING: &str = "Training (Whenever this creature attacks with another creature with greater power, put a +1/+1 counter on this creature.)";

/// A creature with training before the rest of its printed abilities.
fn trainee(
    key: &'static str,
    scryfall_id: &'static str,
    mut printed: PrintedCharacteristics,
) -> CardDefinition {
    printed.abilities.insert(0, Ability::training());
    CardDefinition {
        key,
        scryfall_id,
        printed,
        ..Default::default()
    }
}

fn gryff_rider() -> CardDefinition {
    trainee(
        "vow.gryff_rider",
        "5317077b-370e-41a9-9162-c713362fd7f4",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(
                "Gryff Rider",
                "{2}{W}",
                &["Human", "Knight"],
                2,
                1,
                &format!("Flying\n{TRAINING}"),
            )
        },
    )
}

fn gryffwing_cavalry() -> CardDefinition {
    let attacking_without_flying = TargetSpec::Permanent {
        predicate: CardPredicate {
            attacking: true,
            ..CardPredicate::creature()
        }
        .and_not(CardPredicate::keyword(Keyword::Flying)),
    };
    trainee(
        "vow.gryffwing_cavalry",
        "792d5b41-27f3-455b-890e-a1771944fc7d",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(attacking_without_flying.clone()),
                    effects: vec![Effect::OptionalPayment {
                        cost: PaymentCost::Mana(ManaCost::parse("{1}{W}")),
                        if_paid: vec![Effect::until_end_of_turn(
                            ObjectSelector::Target(attacking_without_flying),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                        )],
                        if_declined: vec![],
                    }],
                }],
            }],
            ..creature(
                "Gryffwing Cavalry",
                "{3}{W}",
                &["Human", "Knight"],
                2,
                2,
                &format!("Flying\n{TRAINING}\nWhenever this creature attacks, you may pay {{1}}{{W}}. If you do, target attacking creature without flying gains flying until end of turn."),
            )
        },
    )
}

fn hopeful_initiate() -> CardDefinition {
    let target = TargetSpec::Permanent {
        predicate: CardPredicate {
            card_types_any: vec![CardType::Artifact, CardType::Enchantment],
            ..Default::default()
        },
    };
    trainee(
        "vow.hopeful_initiate",
        "ec1b3fd1-952a-4bc6-9b31-bd9bd13072f5",
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{W}"),
                costs: vec![PaymentCost::RemoveCounters {
                    from: ObjectSelector::each_you_control(CardPredicate::creature()),
                    kind: CounterKind::PlusOnePlusOne,
                    count: 2,
                }],
                effects: vec![Effect::destroy(ObjectSelector::Target(target))],
                ..Default::default()
            }],
            ..creature(
                "Hopeful Initiate",
                "{W}",
                &["Human", "Warlock"],
                1,
                2,
                &format!("{TRAINING}\n{{2}}{{W}}, Remove two +1/+1 counters from among creatures you control: Destroy target artifact or enchantment."),
            )
        },
    )
}

fn parish_blade_trainee() -> CardDefinition {
    let target = TargetSpec::CreatureYouControl;
    trainee(
        "vow.parish_blade_trainee",
        "9845cdf2-e5ba-44a0-8136-72a1eb03a6a1",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(target.clone()),
                    effects: vec![Effect::PutCountersFrom {
                        from: ObjectSelector::This,
                        on: ObjectSelector::Target(target),
                    }],
                }],
            }],
            ..creature(
                "Parish-Blade Trainee",
                "{1}{W}",
                &["Human", "Soldier"],
                1,
                2,
                &format!("{TRAINING}\nWhen this creature dies, put its counters on target creature you control."),
            )
        },
    )
}

fn savior_of_ollenbock() -> CardDefinition {
    let target = TargetSpec::PermanentOrGraveyardCard {
        predicate: CardPredicate::creature(),
    };
    trainee(
        "vow.savior_of_ollenbock",
        "ba77e83b-1846-4c42-bea0-2e304429fbe0",
        PrintedCharacteristics {
            abilities: vec![
                Ability::when_trains(vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        another: true,
                        ..TargetRequirement::up_to(1, target.clone())
                    },
                    effects: vec![Effect::exile_linked(
                        ObjectSelector::Target(target),
                        LinkedExile::WithSource,
                    )],
                }]),
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::LeavesTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::return_to_owner(
                        ObjectSelector::ExiledWithSource,
                        false,
                        None,
                    )],
                },
            ],
            ..creature(
                "Savior of Ollenbock",
                "{1}{W}{W}",
                &["Human", "Soldier"],
                1,
                2,
                &format!("{TRAINING}\nWhenever this creature trains, exile up to one other target creature from the battlefield or creature card from a graveyard.\nWhen this creature leaves the battlefield, put the exiled cards onto the battlefield under their owners' control."),
            )
        },
    )
}

fn apprentice_sharpshooter() -> CardDefinition {
    trainee(
        "vow.apprentice_sharpshooter",
        "f03f0790-cdc9-4bb4-ae54-2c248435b0a4",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach]),
            ..creature(
                "Apprentice Sharpshooter",
                "{2}{G}",
                &["Human", "Archer"],
                1,
                4,
                &format!("Reach\n{TRAINING}"),
            )
        },
    )
}

fn cloaked_cadet() -> CardDefinition {
    trainee(
        "vow.cloaked_cadet",
        "06d86c79-d2c7-4900-9474-4d4bc4c74d44",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::PutsCountersOn {
                        who: Actor::AnyPlayer,
                        kind: CounterKind::PlusOnePlusOne,
                        subject: TriggerSubject::you_control(CardPredicate::subtype("Human")),
                    }),
                },
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
            }],
            ..creature(
                "Cloaked Cadet",
                "{4}{G}",
                &["Human", "Ranger"],
                2,
                4,
                &format!("{TRAINING}\nWhenever one or more +1/+1 counters are put on one or more Humans you control, draw a card. This ability triggers only once each turn."),
            )
        },
    )
}

fn rural_recruit() -> CardDefinition {
    trainee(
        "vow.rural_recruit",
        "1bf35971-f1c4-4ccb-af5c-fd396391bb4b",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.boar_3_1_g",
                1,
            )])],
            ..creature(
                "Rural Recruit",
                "{3}{G}",
                &["Human", "Peasant"],
                1,
                1,
                &format!("{TRAINING}\nWhen this creature enters, create a 3/1 green Boar creature token."),
            )
        },
    )
}

fn torens_fist_of_the_angels() -> CardDefinition {
    trainee(
        "vow.torens_fist_of_the_angels",
        "bd111dc9-b8de-4e92-a63d-75a961b2db3b",
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::casts(Actor::You, CardPredicate::creature()),
                effects: vec![Effect::create_tokens("token.human_soldier_training", 1)],
            }],
            ..creature(
                "Torens, Fist of the Angels",
                "{1}{G}{W}",
                &["Human", "Cleric"],
                2,
                2,
                &format!("{TRAINING}\nWhenever you cast a creature spell, create a 1/1 green and white Human Soldier creature token with training."),
            )
        },
    )
}

// ---------------------------------------------------------------------------
// Counter-removal prevention, linked-exile abilities and sized tokens
// ---------------------------------------------------------------------------

fn magma_pummeler() -> CardDefinition {
    let text_box = "This creature enters with X +1/+1 counters on it.\nIf damage would be dealt to this creature while it has a +1/+1 counter on it, prevent that damage and remove that many +1/+1 counters from it. When one or more counters are removed from this creature this way, it deals that much damage to any target.";
    CardDefinition {
        key: "vow.magma_pummeler",
        scryfall_id: "42f133d6-35c3-49b7-85f6-d6cfa6bac3d9",
        printed: PrintedCharacteristics {
            replacement_effects: vec![
                ReplacementEffect::EntersWithCounters {
                    on: EntryScope::This,
                    kind: CounterKind::PlusOnePlusOne,
                    count: EffectValue::X,
                    condition: None,
                },
                ReplacementEffect::ModifyDamage {
                    source: DamageSource::any(Actor::AnyPlayer),
                    recipient: DamageRecipient::this(),
                    combat: None,
                    transform: DamageTransform::PreventAndRemoveCounters {
                        kind: CounterKind::PlusOnePlusOne,
                        then: vec![Effect::deal_damage(
                            EffectValue::X,
                            ObjectSelector::Target(TargetSpec::AnyTarget),
                        )],
                    },
                },
            ],
            ..creature(
                "Magma Pummeler",
                "{X}{R}{R}",
                &["Elemental"],
                0,
                0,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn patchwork_crawler() -> CardDefinition {
    let text_box = "{2}{U}: Exile target creature card from your graveyard and put a +1/+1 counter on this creature.\nThis creature has all activated abilities of all creature cards exiled with it.";
    CardDefinition {
        key: "vow.patchwork_crawler",
        scryfall_id: "6bb86ebf-f145-43c1-8f05-f4b55ded59b6",
        printed: PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{U}"),
                effects: vec![
                    Effect::exile_linked(
                        ObjectSelector::Target(TargetSpec::GraveyardCardYouOwn {
                            predicate: CardPredicate::creature(),
                        }),
                        LinkedExile::WithSource,
                    ),
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                ],
                ..Default::default()
            }],
            statics: vec![StaticAbility::HasActivatedAbilitiesOfExiled(
                CardPredicate::creature(),
            )],
            ..creature(
                "Patchwork Crawler",
                "{1}{U}",
                &["Zombie", "Horror"],
                1,
                2,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn geralf_visionary_stitcher() -> CardDefinition {
    let text_box = "Zombies you control have flying.\n{U}, {T}, Sacrifice another nontoken creature: Create an X/X blue Zombie creature token, where X is the sacrificed creature's toughness.";
    // The sacrificed creature's toughness as it last existed (CR 608.2h).
    let toughness = || {
        ObjectSelector::Paid(How::Sacrificed).property(ObjectProperty::Toughness, Aggregate::Sum)
    };
    CardDefinition {
        key: "vow.geralf_visionary_stitcher",
        scryfall_id: "69890076-9cc4-434f-8618-63b00fdf4515",
        printed: PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::YouControl(CardPredicate::subtype("Zombie")),
                condition: None,
                keywords: Keywords::of(&[Keyword::Flying]),
            })],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{U}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::Sacrifice(SacrificeCost {
                        count: 1,
                        predicate: CardPredicate {
                            card_type: Some(CardType::Creature),
                            ..CardPredicate::nontoken()
                        },
                        another: true,
                    }),
                ],
                effects: vec![Effect::create_sized_token(
                    "token.zombie_x_u",
                    toughness(),
                    toughness(),
                )],
                ..Default::default()
            }],
            ..creature(
                "Geralf, Visionary Stitcher",
                "{2}{U}",
                &["Human", "Wizard"],
                1,
                4,
                text_box,
            )
        },
        ..Default::default()
    }
}
