//! Innistrad: Crimson Vow.
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, CompareOp, Condition, DamageKind, DayNight, DelayedEvent,
        DelayedExpiry, DelayedFrequency, Effect, EffectValue, LinkedExile, ObjectProperty,
        ObjectSelector, PaymentCost, Per, PlayWindow, PlayerSelector, Scope, SpellTargetFilter,
        TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject, TurnCount, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, ActivationZone, AdditionalCost,
        BlockRestriction, CardDefinition, CardType, CardTypes, CombatRule, EntryCopyScope,
        EntryScope, GraveyardMover, Keyword, Keywords, PrintedCharacteristics, Redirect,
        ReplacementEffect, Restriction, SourceQuality, StaticAbility, StaticKeywordGrant,
        StaticRestriction, StaticScope,
    },
    effect::{CopyException, EffectDuration, Modification},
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
        distracting_geist(),
        drogskol_infantry(),
        kindly_ancestor(),
        twinblade_geist(),
        binding_geist(),
        lantern_bearer(),
        mirrorhall_mimic(),
        mischievous_catgeist(),
        dorothea_vengeful_victim(),
        faithbound_judge(),
        radiant_grace(),
        soulcipher_board(),
        katilda_dawnhart_martyr(),
        brine_comber(),
        stormchaser_drake(),
        gutter_skulker(),
        militia_rallier(),
        dreamshackle_geist(),
        fleeting_spirit(),
        dawnhart_geist(),
        hallowed_haunting(),
        heron_blessed_geist(),
        nebelgast_beguiler(),
        nurturing_presence(),
        sigardas_imprisonment(),
        supernatural_rescue(),
        voice_of_the_blessed(),
        cradle_of_safety(),
        fear_of_death(),
        geistlight_snare(),
        steelclad_spirit(),
        wanderlight_spirit(),
        whispering_wizard(),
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
                &format!(
                    "You may cast this spell as though it had flash if you pay {{2}} more to cast it.\n{DAYBOUND}"
                ),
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
                &format!(
                    "Whenever you cast a noncreature spell, this creature deals 1 damage to each opponent.\n{DAYBOUND}"
                ),
            )
        },
        PrintedCharacteristics {
            abilities: vec![noncreature_spell_pings(2)],
            ..night_face(
                "Lambholt Ravager",
                &[Color::Red],
                4,
                4,
                &format!(
                    "Whenever you cast a noncreature spell, this creature deals 2 damage to each opponent.\n{NIGHTBOUND}"
                ),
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
                &format!(
                    "Hexproof\nAt the beginning of combat on your turn, put two +1/+1 counters on another target creature you control.\n{DAYBOUND}"
                ),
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
                &format!(
                    "Hexproof\nOther permanents you control have hexproof.\nAt the beginning of combat on your turn, put two +1/+1 counters on each creature you control.\n{NIGHTBOUND}"
                ),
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
                &format!(
                    "Whenever this creature enters or attacks, create a 1/1 green Insect creature token.\n{DAYBOUND}"
                ),
            )
        },
        PrintedCharacteristics {
            abilities: insects_on_enter_or_attack(2),
            ..night_face(
                "Infested Werewolf",
                &[Color::Green],
                4,
                5,
                &format!(
                    "Whenever this creature enters or attacks, create two 1/1 green Insect creature tokens.\n{NIGHTBOUND}"
                ),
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
                &format!(
                    "This spell costs {{2}} less to cast if you control a Wolf or Werewolf.\n{DAYBOUND}"
                ),
            )
        },
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::ThisOr(Box::new(TriggerSubject::another_you_control(
                        wolf_or_werewolf(),
                    ))),
                },
                intervening_if: None,
                effects: vec![Effect::draw_cards(1.into())],
            }],
            ..night_face(
                "Wedding Crasher",
                &[Color::Green],
                6,
                5,
                &format!(
                    "Whenever this creature or another Wolf or Werewolf you control dies, draw a card.\n{NIGHTBOUND}"
                ),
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
                &format!(
                    "Menace, haste\nWhenever this creature attacks, it deals 1 damage to each of up to one target creature, up to one target player, and/or up to one target planeswalker.\n{DAYBOUND}"
                ),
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
                &format!(
                    "Menace, haste\nWhenever this creature attacks, it deals 2 damage to each of up to one target creature, up to one target player, and/or up to one target planeswalker.\n{NIGHTBOUND}"
                ),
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
                &format!(
                    "Whenever this creature is dealt damage, it deals that much damage to any target.\n{{1}}{{R}}: This creature gets +2/+0 until end of turn.\n{DAYBOUND}"
                ),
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
                &format!(
                    "Whenever a permanent you control is dealt damage, this creature deals that much damage to any target.\n{{1}}{{R}}: This creature gets +2/+0 until end of turn.\n{NIGHTBOUND}"
                ),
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
                &format!(
                    "{{2}}{{R}}, {{T}}: This creature deals 1 damage to any target.\n{DAYBOUND}"
                ),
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
                &format!(
                    "{{2}}{{R}}: This creature deals 1 damage to any target. A creature dealt damage this way can't block this turn.\n{NIGHTBOUND}"
                ),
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
                &format!(
                    "{mourn_text}\nAt the beginning of your end step, if you gained 3 or more life this turn, transform this creature."
                ),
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
                &format!(
                    "{mourn_text}\n{{1}}{{B}}: This creature gains deathtouch until end of turn."
                ),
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

// Disturb ------------------------------------------------------------------

const DISTURB_REMINDER: &str =
    "(You may cast this card from your graveyard transformed for its disturb cost.)";

/// A disturb front face's printed line: "Disturb {cost} (reminder)".
fn disturb_line(cost: &str) -> String {
    format!("Disturb {cost} {DISTURB_REMINDER}")
}

/// The back face of a disturb card (CR 702.146): an Aura with a color
/// indicator, exiled instead of put into a graveyard from anywhere. `rules` is the text between the enchant and exile lines.
fn disturbed_aura(
    name: &str,
    colors: &[Color],
    enchant: TargetSpec,
    statics: Vec<StaticAbility>,
    abilities: Vec<Ability>,
    rules: &str,
) -> PrintedCharacteristics {
    let mut aura = back_aura(name, colors, enchant, statics, abilities, rules);
    aura.replacement_effects = vec![ReplacementEffect::GraveyardInstead {
        what: GraveyardMover::This,
        to: Redirect::Exile,
    }];
    aura.text_box = format!(
        "{}\nIf {name} would be put into a graveyard from anywhere, exile it instead.",
        aura.text_box
    );
    aura
}

/// The Aura back face of a transforming card: "Enchant creature" or, for a
/// Curse, "Enchant player" (CR 303.4, 702.5d), with a color indicator.
fn back_aura(
    name: &str,
    colors: &[Color],
    enchant: TargetSpec,
    statics: Vec<StaticAbility>,
    abilities: Vec<Ability>,
    rules: &str,
) -> PrintedCharacteristics {
    let (curse, enchant_line) = match enchant {
        TargetSpec::Player => (true, "Enchant player"),
        _ => (false, "Enchant creature"),
    };
    let mut face = aura(name, enchant, &format!("{enchant_line}\n{rules}"));
    if curse {
        face.subtypes.push("Curse".into());
    }
    PrintedCharacteristics {
        color_override: Some(colors.iter().copied().collect()),
        statics,
        abilities,
        ..face
    }
}

/// An Aura enchanting what `enchant` names (CR 303.4a); its mana cost or
/// color indicator, abilities and full printed text are the caller's.
fn aura(name: &str, enchant: TargetSpec, text_box: &str) -> PrintedCharacteristics {
    PrintedCharacteristics {
        name: name.into(),
        types: CardTypes::new([CardType::Enchantment]),
        subtypes: vec!["Aura".into()],
        spell_effects: vec![Effect::enchant(enchant)],
        text_box: text_box.into(),
        ..Default::default()
    }
}

/// "Enchanted creature [gets/has] ...": one continuous effect on the
/// enchanted creature.
fn enchanted(modifications: Vec<Modification<EffectValue>>) -> Vec<StaticAbility> {
    vec![StaticAbility::continuous(
        StaticScope::Attached,
        None,
        modifications,
    )]
}

/// A front-face Spirit creature with disturb.
fn disturb_spirit(
    name: &str,
    mana_cost: &str,
    subtypes: &[&str],
    (power, toughness): (i32, i32),
    disturb: &str,
    rest: PrintedCharacteristics,
) -> PrintedCharacteristics {
    let mut statics = rest.statics;
    statics.push(StaticAbility::Disturb(ManaCost::parse(disturb)));
    let rules = if rest.text_box.is_empty() {
        disturb_line(disturb)
    } else {
        format!("{}\n{}", rest.text_box, disturb_line(disturb))
    };
    PrintedCharacteristics {
        name: name.into(),
        mana_cost: Some(ManaCost::parse(mana_cost)),
        types: CardTypes::new([CardType::Creature]),
        subtypes: subtypes.iter().map(|subtype| (*subtype).into()).collect(),
        power: Some(power),
        toughness: Some(toughness),
        statics,
        text_box: rules,
        ..rest
    }
}

/// "Whenever this creature attacks, tap target creature defending player
/// controls." In a two-player game the defending player is the attacking
/// creature's controller's opponent (CR 506.2).
fn attacks_tap_defender() -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
        intervening_if: None,
        effects: vec![Effect::TargetClause {
            requirement: TargetRequirement::one(TargetSpec::CreatureOpponentControls),
            effects: vec![Effect::tap(ObjectSelector::Target(
                TargetSpec::CreatureOpponentControls,
            ))],
        }],
    }
}

fn distracting_geist() -> CardDefinition {
    let trigger = "Whenever this creature attacks, tap target creature defending player controls.";
    CardDefinition {
        key: "vow.distracting_geist",
        scryfall_id: "a7fc0939-6286-44de-a727-c83bfd3fa752",
        printed: disturb_spirit(
            "Distracting Geist",
            "{2}{W}",
            &["Spirit"],
            (2, 1),
            "{4}{W}",
            PrintedCharacteristics {
                abilities: vec![attacks_tap_defender()],
                text_box: trigger.into(),
                ..Default::default()
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Clever Distraction",
            &[Color::White],
            TargetSpec::Creature,
            enchanted(vec![Modification::GrantTriggered(Box::new(
                attacks_tap_defender(),
            ))]),
            vec![],
            &format!("Enchanted creature has \"{trigger}\""),
        ))),
        ..Default::default()
    }
}

fn drogskol_infantry() -> CardDefinition {
    CardDefinition {
        key: "vow.drogskol_infantry",
        scryfall_id: "f88e269e-ff3d-4775-8520-5b7a6dddf23d",
        printed: disturb_spirit(
            "Drogskol Infantry",
            "{1}{W}",
            &["Spirit", "Soldier"],
            (2, 2),
            "{3}{W}",
            PrintedCharacteristics::default(),
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Drogskol Armaments",
            &[Color::White],
            TargetSpec::Creature,
            enchanted(vec![Modification::pump(2, 2)]),
            vec![],
            "Enchanted creature gets +2/+2.",
        ))),
        ..Default::default()
    }
}

fn kindly_ancestor() -> CardDefinition {
    CardDefinition {
        key: "vow.kindly_ancestor",
        scryfall_id: "25193485-7f41-4b05-9a69-4c112679f97c",
        printed: disturb_spirit(
            "Kindly Ancestor",
            "{2}{W}",
            &["Spirit"],
            (2, 3),
            "{1}{W}",
            PrintedCharacteristics {
                keywords: Keywords::of(&[Keyword::Lifelink]),
                text_box: "Lifelink".into(),
                ..Default::default()
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Ancestor's Embrace",
            &[Color::White],
            TargetSpec::Creature,
            enchanted(vec![Modification::AddKeywords(Keywords::of(&[
                Keyword::Lifelink,
            ]))]),
            vec![],
            "Enchanted creature has lifelink.",
        ))),
        ..Default::default()
    }
}

fn twinblade_geist() -> CardDefinition {
    CardDefinition {
        key: "vow.twinblade_geist",
        scryfall_id: "f1deb24b-3d8f-4251-a901-85eeb891f26f",
        printed: disturb_spirit(
            "Twinblade Geist",
            "{1}{W}",
            &["Spirit", "Warrior"],
            (1, 1),
            "{2}{W}",
            PrintedCharacteristics {
                keywords: Keywords::of(&[Keyword::DoubleStrike]),
                text_box: "Double strike".into(),
                ..Default::default()
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Twinblade Invocation",
            &[Color::White],
            TargetSpec::Creature,
            enchanted(vec![Modification::AddKeywords(Keywords::of(&[
                Keyword::DoubleStrike,
            ]))]),
            vec![],
            "Enchanted creature has double strike.",
        ))),
        ..Default::default()
    }
}

fn binding_geist() -> CardDefinition {
    let target = || ObjectSelector::Target(TargetSpec::CreatureOpponentControls);
    CardDefinition {
        key: "vow.binding_geist",
        scryfall_id: "730e4629-dc54-415d-9493-88885788ca19",
        printed: disturb_spirit(
            "Binding Geist",
            "{2}{U}",
            &["Spirit"],
            (3, 1),
            "{1}{U}",
            PrintedCharacteristics {
                abilities: vec![Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(TargetSpec::CreatureOpponentControls),
                        effects: vec![Effect::until_end_of_turn(
                            target(),
                            Modification::pump(-2, 0),
                        )],
                    }],
                }],
                text_box: "Whenever this creature attacks, target creature an opponent controls gets -2/-0 until end of turn.".into(),
                ..Default::default()
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Spectral Binding",
            &[Color::Blue],
            TargetSpec::Creature,
            enchanted(vec![Modification::pump(-2, 0)]),
            vec![],
            "Enchanted creature gets -2/-0.",
        ))),
        ..Default::default()
    }
}

fn lantern_bearer() -> CardDefinition {
    CardDefinition {
        key: "vow.lantern_bearer",
        scryfall_id: "a4d3652a-6774-4b16-aa8b-cb11d72ec7aa",
        printed: disturb_spirit(
            "Lantern Bearer",
            "{U}",
            &["Spirit"],
            (1, 1),
            "{2}{U}",
            PrintedCharacteristics {
                keywords: Keywords::of(&[Keyword::Flying]),
                text_box: "Flying".into(),
                ..Default::default()
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Lanterns' Lift",
            &[Color::Blue],
            TargetSpec::Creature,
            enchanted(vec![
                Modification::pump(1, 1),
                Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
            ]),
            vec![],
            "Enchanted creature gets +1/+1 and has flying.",
        ))),
        ..Default::default()
    }
}

fn mirrorhall_mimic() -> CardDefinition {
    let spirit = || vec![CopyException::AddSubtypes(vec!["Spirit".into()])];
    CardDefinition {
        key: "vow.mirrorhall_mimic",
        scryfall_id: "823ad188-bd56-476d-9853-bed90bfad582",
        printed: disturb_spirit(
            "Mirrorhall Mimic",
            "{3}{U}",
            &["Spirit"],
            (0, 0),
            "{3}{U}{U}",
            PrintedCharacteristics {
                replacement_effects: vec![ReplacementEffect::EntersAsCopy {
                    on: EntryCopyScope::This {
                        scope: Scope::Battlefield,
                        predicate: CardPredicate::creature(),
                    },
                    exceptions: spirit(),
                    additional_counters: None,
                }],
                text_box: "You may have this creature enter as a copy of any creature on the battlefield, except it's a Spirit in addition to its other types.".into(),
                ..Default::default()
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Ghastly Mimicry",
            &[Color::Blue],
            TargetSpec::Creature,
            vec![],
            vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                effects: vec![Effect::CreateTokenCopy {
                    count: EffectValue::Fixed(1),
                    of: ObjectSelector::Attached,
                    exceptions: vec![CopyException::AddSubtypes(vec!["Spirit".into()])],
                }],
            }],
            "At the beginning of your upkeep, create a token that's a copy of enchanted creature, except it's a Spirit in addition to its other types.",
        ))),
        ..Default::default()
    }
}

/// "Whenever this creature deals combat damage to a player, draw a card."
fn combat_damage_draws() -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::DealsCombatDamage {
            subject: TriggerSubject::This,
            to: Some(Actor::AnyPlayer),
            per: Per::Object,
        },
        intervening_if: None,
        effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
    }
}

fn mischievous_catgeist() -> CardDefinition {
    let trigger = "Whenever this creature deals combat damage to a player, draw a card.";
    CardDefinition {
        key: "vow.mischievous_catgeist",
        scryfall_id: "a3ff628a-ef8e-45c4-84e7-a33ec28f025a",
        printed: disturb_spirit(
            "Mischievous Catgeist",
            "{1}{U}",
            &["Cat", "Spirit"],
            (1, 1),
            "{2}{U}",
            PrintedCharacteristics {
                abilities: vec![combat_damage_draws()],
                text_box: trigger.into(),
                ..Default::default()
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Catlike Curiosity",
            &[Color::Blue],
            TargetSpec::Creature,
            enchanted(vec![Modification::GrantTriggered(Box::new(
                combat_damage_draws(),
            ))]),
            vec![],
            &format!("Enchanted creature has \"{trigger}\""),
        ))),
        ..Default::default()
    }
}

/// "Sacrifice [what] at end of combat": a delayed trigger at the beginning
/// of this turn's end of combat step (CR 511.2) for the remembered object.
fn sacrifice_at_end_of_combat(remember: ObjectSelector) -> Effect {
    Effect::CreateDelayedTrigger {
        remember: Some(remember),
        event: DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
            TurnStep::EndOfCombat,
            Actor::AnyPlayer,
        ))),
        frequency: DelayedFrequency::Once,
        expiry: DelayedExpiry::ThisTurn,
        effects: vec![Effect::Sacrifice {
            who: PlayerSelector::You,
            what: ObjectSelector::Remembered,
            optional: false,
        }],
    }
}

fn dorothea_vengeful_victim() -> CardDefinition {
    let retribution = Ability::Triggered {
        condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
        intervening_if: None,
        effects: vec![
            Effect::CreateToken {
                token: "token.spirit_4_4_w_flying".into(),
                count: EffectValue::Fixed(1),
                tapped_and_attacking: true,
                tapped: false,
            },
            sacrifice_at_end_of_combat(ObjectSelector::CreatedThisWay),
        ],
    };
    CardDefinition {
        key: "vow.dorothea_vengeful_victim",
        scryfall_id: "8c927707-abb5-4a9d-ac53-25df182d6e9b",
        printed: PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            ..disturb_spirit(
                "Dorothea, Vengeful Victim",
                "{W}{U}",
                &["Spirit"],
                (4, 4),
                "{1}{W}{U}",
                PrintedCharacteristics {
                    keywords: Keywords::of(&[Keyword::Flying]),
                    abilities: vec![Ability::Triggered {
                        condition: TriggerCondition::AnyOf(vec![
                            TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                            TriggerCondition::Blocks {
                                subject: TriggerSubject::This,
                                attacker: None,
                            },
                        ]),
                        intervening_if: None,
                        effects: vec![sacrifice_at_end_of_combat(ObjectSelector::This)],
                    }],
                    text_box:
                        "Flying\nWhen Dorothea attacks or blocks, sacrifice it at end of combat."
                            .into(),
                    ..Default::default()
                },
            )
        },
        back_face: Some(Box::new(disturbed_aura(
            "Dorothea's Retribution",
            &[Color::White, Color::Blue],
            TargetSpec::Creature,
            enchanted(vec![Modification::GrantTriggered(Box::new(retribution))]),
            vec![],
            "Enchanted creature has \"Whenever this creature attacks, create a 4/4 white Spirit creature token with flying that's tapped and attacking. Sacrifice that token at end of combat.\"",
        ))),
        ..Default::default()
    }
}

/// "The number of permanents you control that are Spirits and/or
/// enchantments": a Spirit enchantment counts once.
fn spirits_and_enchantments_you_control() -> EffectValue {
    ObjectSelector::each_you_control(CardPredicate {
        any_of: vec![
            CardPredicate::subtype("Spirit"),
            CardPredicate::card_type(CardType::Enchantment),
        ],
        ..Default::default()
    })
    .count()
}

fn katilda_dawnhart_martyr() -> CardDefinition {
    let count = spirits_and_enchantments_you_control();
    let protection = || StaticAbility::Protection(SourceQuality::subtype("Vampire"));
    CardDefinition {
        key: "vow.katilda_dawnhart_martyr",
        scryfall_id: "0ef240aa-2a88-4ec4-888a-918466372adb",
        printed: PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            power: None,
            toughness: None,
            ..disturb_spirit(
                "Katilda, Dawnhart Martyr",
                "{1}{W}{W}",
                &["Spirit", "Warlock"],
                (0, 0),
                "{3}{W}{W}",
                PrintedCharacteristics {
                    keywords: Keywords::of(&[Keyword::Flying, Keyword::Lifelink]),
                    statics: vec![
                        protection(),
                        StaticAbility::cda(vec![Modification::SetBasePt {
                            power: Some(count.clone()),
                            toughness: Some(count.clone()),
                        }]),
                    ],
                    text_box: "Flying, lifelink, protection from Vampires\nKatilda's power and toughness are each equal to the number of permanents you control that are Spirits and/or enchantments.".into(),
                    ..Default::default()
                },
            )
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            ..disturbed_aura(
                "Katilda's Rising Dawn",
                &[Color::White],
                TargetSpec::Creature,
                enchanted(vec![
                    Modification::AddKeywords(Keywords::of(&[Keyword::Flying, Keyword::Lifelink])),
                    Modification::GrantStatic(Box::new(protection())),
                    Modification::ModifyPt {
                        power: count.clone(),
                        toughness: count,
                    },
                ]),
                vec![],
                "Enchanted creature has flying, lifelink, and protection from Vampires, and it gets +X/+X, where X is the number of permanents you control that are Spirits and/or enchantments.",
            )
        })),
        ..Default::default()
    }
}

/// "[Whenever subject] becomes the target of an Aura spell, create a 1/1
/// white Spirit creature token with flying", also on entering.
fn spirit_on_enter_or_aura_target(subject: TriggerSubject) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::AnyOf(vec![
            TriggerCondition::EntersTheBattlefield {
                subject: TriggerSubject::This,
            },
            TriggerCondition::BecomesTargeted {
                subject,
                by: Actor::AnyPlayer,
                spell: Some(CardPredicate::subtype("Aura")),
            },
        ]),
        intervening_if: None,
        effects: vec![Effect::create_tokens("token.flying_spirit", 1)],
    }
}

fn brine_comber() -> CardDefinition {
    CardDefinition {
        key: "vow.brine_comber",
        scryfall_id: "8d233bc5-8a08-4d38-abd4-21a112141afd",
        printed: disturb_spirit(
            "Brine Comber",
            "{1}{W}{U}",
            &["Spirit"],
            (1, 1),
            "{W}{U}",
            PrintedCharacteristics {
                abilities: vec![spirit_on_enter_or_aura_target(TriggerSubject::This)],
                text_box: "Whenever this creature enters or becomes the target of an Aura spell, create a 1/1 white Spirit creature token with flying.".into(),
                ..Default::default()
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Brinebound Gift",
            &[Color::White, Color::Blue],
            TargetSpec::Creature,
            vec![],
            vec![spirit_on_enter_or_aura_target(TriggerSubject::Attached)],
            "Whenever this Aura enters or enchanted creature becomes the target of an Aura spell, create a 1/1 white Spirit creature token with flying.",
        ))),
        ..Default::default()
    }
}

fn stormchaser_drake() -> CardDefinition {
    CardDefinition {
        key: "vow.stormchaser_drake",
        scryfall_id: "3dd5c860-9d27-40d9-af38-aaf40bd52423",
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::BecomesTargeted {
                    subject: TriggerSubject::This,
                    by: Actor::You,
                    spell: Some(CardPredicate::default()),
                },
                intervening_if: None,
                effects: vec![Effect::draw_cards(1.into())],
            }],
            ..creature(
                "Stormchaser Drake",
                "{1}{U}",
                &["Drake"],
                2,
                1,
                "Flying\nWhenever this creature becomes the target of a spell you control, draw a card.",
            )
        },
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Enchant player Curses and omen counters
// ---------------------------------------------------------------------------

fn faithbound_judge() -> CardDefinition {
    let judgment = || Condition::SourceCountersAtLeast {
        kind: CounterKind::Judgment,
        count: 3,
    };
    let text_box = "Defender, flying, vigilance\nAt the beginning of your upkeep, if this creature has two or fewer judgment counters on it, put a judgment counter on it.\nAs long as this creature has three or more judgment counters on it, it can attack as though it didn't have defender.";
    let sinners_judgment = disturbed_aura(
            "Sinner's Judgment",
            &[Color::White],
            TargetSpec::Player,
        vec![],
        vec![Ability::Triggered {
            condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
            intervening_if: None,
            effects: vec![
                Effect::put_counters(ObjectSelector::This, CounterKind::Judgment, 1),
                Effect::If {
                    condition: judgment(),
                    then: vec![Effect::ForPlayer {
                        player: PlayerSelector::EnchantedPlayer,
                        effects: vec![Effect::LoseGame],
                    }],
                    otherwise: vec![],
                },
            ],
        }],
        "At the beginning of your upkeep, put a judgment counter on this Aura. Then if there are three or more judgment counters on it, enchanted player loses the game.",
    );
    CardDefinition {
        key: "vow.faithbound_judge",
        scryfall_id: "db791fb6-b0ff-4ded-bd3d-9447cf398312",
        printed: disturb_spirit(
            "Faithbound Judge",
            "{1}{W}{W}",
            &["Spirit", "Soldier"],
            (4, 4),
            "{5}{W}{W}",
            PrintedCharacteristics {
                keywords: Keywords::of(&[Keyword::Defender, Keyword::Flying, Keyword::Vigilance]),
                abilities: vec![Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                    intervening_if: Some(Condition::not(judgment())),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::Judgment,
                        1,
                    )],
                }],
                statics: vec![StaticAbility::CombatRule {
                    scope: StaticScope::This,
                    rule: CombatRule::AttacksDespiteDefender,
                    condition: Some(judgment()),
                }],
                text_box: text_box.into(),
                ..Default::default()
            },
        ),
        back_face: Some(Box::new(sinners_judgment)),
        ..Default::default()
    }
}

fn radiant_grace() -> CardDefinition {
    let text_box = "Enchant creature\nEnchanted creature gets +1/+0 and has vigilance.\nWhen enchanted creature dies, return this card to the battlefield transformed under your control attached to target opponent.";
    CardDefinition {
        key: "vow.radiant_grace",
        scryfall_id: "4a708243-42a1-4fa7-8b0b-9d5163da84bb",
        printed: PrintedCharacteristics {
            name: "Radiant Grace".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(TargetSpec::Creature)],
            statics: enchanted(vec![
                Modification::pump(1, 0),
                Modification::AddKeywords(Keywords::of(&[Keyword::Vigilance])),
            ]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::Attached,
                },
                intervening_if: None,
                effects: vec![Effect::Move {
                    unrevealed: false,
                    face_down: false,
                    library_end: None,
                    what: ObjectSelector::This,
                    to: ZoneType::Battlefield,
                    tapped: false,
                    transformed: true,
                    under: None,
                    with_counter: None,
                    add_type: None,
                    linked: None,
                    attach_to: Some(PlayerSelector::Target(Box::new(TargetSpec::Opponent))),
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(back_aura(
            "Radiant Restraints",
            &[Color::White],
            TargetSpec::Player,
            vec![StaticAbility::EnchantedPlayerEntersTapped(
                CardPredicate::creature(),
            )],
            vec![],
            "Creatures enchanted player controls enter tapped.",
        ))),
        ..Default::default()
    }
}

fn soulcipher_board() -> CardDefinition {
    let text_box = "This artifact enters with three omen counters on it.\n{1}{U}, {T}: Look at the top two cards of your library. Put one of them into your graveyard.\nWhenever a creature card is put into your graveyard from anywhere, remove an omen counter from this artifact. Then if it has no omen counters on it, transform it.";
    CardDefinition {
        key: "vow.soulcipher_board",
        scryfall_id: "3c0fae23-1278-499f-9df7-4a29691726b1",
        printed: PrintedCharacteristics {
            name: "Soulcipher Board".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Artifact]),
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                on: EntryScope::This,
                condition: None,
                kind: CounterKind::Omen,
                count: 3.into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{U}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::SelectCards {
                    may: false,
                    distinct_names: false,
                    from: ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(2))),
                    predicate: CardPredicate::default(),
                    max_mana_value: None,
                    min: 1,
                    max: EffectValue::Fixed(1),
                    effects: vec![Effect::move_to(ObjectSelector::Selected, ZoneType::Graveyard)],
                    if_declined: vec![],
                }],
                ..Default::default()
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::PutIntoGraveyard {
                    whose: Actor::You,
                    predicate: CardPredicate::creature(),
                    except_from: None,
                },
                intervening_if: None,
                effects: vec![
                    Effect::RemoveCounters {
                        from: ObjectSelector::This,
                        up_to: 1,
                        chosen: Some(CounterKind::Omen),
                    },
                    Effect::If {
                        condition: Condition::not(Condition::SourceCountersAtLeast {
                            kind: CounterKind::Omen,
                            count: 1,
                        }),
                        then: vec![Effect::TransformSource],
                        otherwise: vec![],
                    },
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::BlockRestriction(BlockRestriction::CantBlock(
                CardPredicate::creature().and_not(CardPredicate::keyword(Keyword::Flying)),
            ))],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{U}"),
                effects: vec![Effect::draw_cards(2.into()), Effect::discard()],
                ..Default::default()
            }],
            ..back_face(
                "Cipherbound Spirit",
                &[Color::Blue],
                &["Spirit"],
                3,
                2,
                "Flying\nThis creature can block only creatures with flying.\n{3}{U}: Draw two cards, then discard a card.",
            )
        })),
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Attacking alone, untap-step freezes and graveyard-exile costs
// ---------------------------------------------------------------------------

/// "This creature can't be blocked as long as it's attacking alone"
/// (CR 506.5): asked of the creature that has the ability.
fn unblockable_attacking_alone() -> StaticAbility {
    StaticAbility::CantBeBlockedIf(Condition::SourceAttackingAlone)
}

fn gutter_skulker() -> CardDefinition {
    CardDefinition {
        key: "vow.gutter_skulker",
        scryfall_id: "ceb84515-7b8f-444d-b6a9-61231621f9b7",
        printed: disturb_spirit(
            "Gutter Skulker",
            "{3}{U}",
            &["Spirit"],
            (3, 3),
            "{3}{U}",
            PrintedCharacteristics {
                statics: vec![unblockable_attacking_alone()],
                text_box: "This creature can't be blocked as long as it's attacking alone.".into(),
                ..Default::default()
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Gutter Shortcut",
            &[Color::Blue],
            TargetSpec::Creature,
            enchanted(vec![Modification::GrantStatic(Box::new(
                unblockable_attacking_alone(),
            ))]),
            vec![],
            "Enchanted creature can't be blocked as long as it's attacking alone.",
        ))),
        ..Default::default()
    }
}

fn militia_rallier() -> CardDefinition {
    let text_box =
        "This creature can't attack alone.\nWhenever this creature attacks, untap target creature.";
    CardDefinition {
        key: "vow.militia_rallier",
        scryfall_id: "51b3ff40-3185-4369-985e-17613bb6ad22",
        printed: PrintedCharacteristics {
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                kind: Restriction::CantAttackAlone,
                scope: StaticScope::This,
                unless: None,
            })],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::Creature),
                    effects: vec![Effect::untap(ObjectSelector::Target(TargetSpec::Creature))],
                }],
            }],
            ..creature(
                "Militia Rallier",
                "{2}{W}",
                &["Human", "Soldier"],
                3,
                3,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn dreamshackle_geist() -> CardDefinition {
    let text_box = "Flying\nAt the beginning of combat on your turn, choose up to one —\n• Tap target creature.\n• Target creature doesn't untap during its controller's next untap step.";
    CardDefinition {
        key: "vow.dreamshackle_geist",
        scryfall_id: "1b81d90b-708a-48c9-a478-e3b0a3d7e982",
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                effects: vec![Effect::TriggerModes {
                    min: 0,
                    up_to: Some(1.into()),
                    unchosen: false,
                    modes: vec![
                        vec![Effect::tap(ObjectSelector::Target(TargetSpec::Creature))],
                        vec![Effect::ApplyContinuous {
                            affected: ObjectSelector::Target(TargetSpec::Creature),
                            modification: Modification::DoesntUntap,
                            duration: EffectDuration::UntilControllersNextUntap,
                        }],
                    ],
                }],
            }],
            ..creature(
                "Dreamshackle Geist",
                "{1}{U}{U}",
                &["Spirit"],
                3,
                1,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn fleeting_spirit() -> CardDefinition {
    let text_box = "{W}, Exile three cards from your graveyard: This creature gains first strike until end of turn.\nDiscard a card: Exile this creature. Return it to the battlefield under its owner's control at the beginning of the next end step.";
    CardDefinition {
        key: "vow.fleeting_spirit",
        scryfall_id: "db9d80f7-9742-4437-a9f4-6717a678f935",
        printed: PrintedCharacteristics {
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::ExileFromGraveyard {
                        predicate: CardPredicate::default(),
                        count: 3,
                    }],
                    ..gains_until_end_of_turn("{W}", Keyword::FirstStrike)
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::Discard],
                    effects: vec![
                        Effect::exile(ObjectSelector::This),
                        Effect::at_next_end_step(
                            ObjectSelector::Moved,
                            vec![Effect::return_to_owner(
                                ObjectSelector::Remembered,
                                false,
                                None,
                            )],
                        ),
                    ],
                    ..Default::default()
                },
            ],
            ..creature("Fleeting Spirit", "{1}{W}", &["Spirit"], 3, 1, text_box)
        },
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// White and blue Spirits, Auras and enchantments
// ---------------------------------------------------------------------------

/// "if you control a [predicate]" / "you control seven or more
/// [predicate]s".
fn you_control_at_least(count: usize, predicate: CardPredicate) -> Condition {
    Condition::ControlsAtLeast {
        distinct_names: false,
        count,
        predicate,
    }
}

fn enchantment() -> CardPredicate {
    CardPredicate::card_type(CardType::Enchantment)
}

/// "Whenever you cast an enchantment spell, [effects]."
fn on_enchantment_cast(effects: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::casts(Actor::You, enchantment()),
        intervening_if: None,
        effects,
    }
}

fn dawnhart_geist() -> CardDefinition {
    CardDefinition {
        key: "vow.dawnhart_geist",
        scryfall_id: "a1d27617-2d3d-44a1-b93f-0694253b6774",
        printed: PrintedCharacteristics {
            abilities: vec![on_enchantment_cast(vec![Effect::gain_life(2)])],
            ..creature(
                "Dawnhart Geist",
                "{1}{W}",
                &["Spirit", "Warlock"],
                1,
                3,
                "Whenever you cast an enchantment spell, you gain 2 life.",
            )
        },
        ..Default::default()
    }
}

fn hallowed_haunting() -> CardDefinition {
    let text_box = "As long as you control seven or more enchantments, creatures you control have flying and vigilance.\nWhenever you cast an enchantment spell, create a white Spirit Cleric creature token with \"This token's power and toughness are each equal to the number of Spirits you control.\"";
    CardDefinition {
        key: "vow.hallowed_haunting",
        scryfall_id: "674c0a50-9c37-4c29-84d8-eb3e34f34d37",
        printed: PrintedCharacteristics {
            name: "Hallowed Haunting".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::YouControl(CardPredicate::creature()),
                condition: Some(you_control_at_least(7, enchantment())),
                keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            })],
            abilities: vec![on_enchantment_cast(vec![Effect::create_tokens(
                "token.spirit_cleric",
                1,
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn heron_blessed_geist() -> CardDefinition {
    let text_box = "Flying\n{3}{W}, Exile this card from your graveyard: Create two 1/1 white Spirit creature tokens with flying. Activate only if you control an enchantment and only as a sorcery.";
    CardDefinition {
        key: "vow.heron_blessed_geist",
        scryfall_id: "83bacf4a-4e99-4008-97e4-3a82dddd4e45",
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{3}{W}"),
                costs: vec![PaymentCost::source(How::Exiled)],
                restrictions: ActivationRestrictions {
                    sorcery_timing: true,
                    condition: Some(you_control_at_least(1, enchantment())),
                    ..Default::default()
                },
                effects: vec![Effect::create_tokens("token.flying_spirit", 2)],
                ..Default::default()
            }],
            ..creature("Heron-Blessed Geist", "{4}{W}", &["Spirit"], 3, 3, text_box)
        },
        ..Default::default()
    }
}

fn nebelgast_beguiler() -> CardDefinition {
    CardDefinition {
        key: "vow.nebelgast_beguiler",
        scryfall_id: "04c68dbd-e61b-49a7-aa17-da6b26c9fd29",
        printed: PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{W}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::tap(ObjectSelector::Target(TargetSpec::Creature))],
                ..Default::default()
            }],
            ..creature(
                "Nebelgast Beguiler",
                "{4}{W}",
                &["Spirit"],
                2,
                5,
                "{W}, {T}: Tap target creature.",
            )
        },
        ..Default::default()
    }
}

fn nurturing_presence() -> CardDefinition {
    let text_box = "Enchant creature\nEnchanted creature has \"Whenever a creature you control enters, this creature gets +1/+1 until end of turn.\"\nWhen this Aura enters, create a 1/1 white Spirit creature token with flying.";
    let grows = Ability::when_enters(
        TriggerSubject::you_control(CardPredicate::creature()),
        vec![Effect::until_end_of_turn(
            ObjectSelector::This,
            Modification::pump(1, 1),
        )],
    );
    CardDefinition {
        key: "vow.nurturing_presence",
        scryfall_id: "35e109ea-8b86-4432-b15e-5a6201caf2aa",
        printed: PrintedCharacteristics {
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            statics: enchanted(vec![Modification::GrantTriggered(Box::new(grows))]),
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.flying_spirit",
                1,
            )])],
            ..aura("Nurturing Presence", TargetSpec::Creature, text_box)
        },
        ..Default::default()
    }
}

fn sigardas_imprisonment() -> CardDefinition {
    let text_box = "Enchant creature\nEnchanted creature can't attack or block.\n{4}{W}: Exile enchanted creature. Create a Blood token. (It's an artifact with \"{1}, {T}, Discard a card, Sacrifice this token: Draw a card.\")";
    CardDefinition {
        key: "vow.sigardas_imprisonment",
        scryfall_id: "118995a6-8471-47ac-9404-700ce7fc46f6",
        printed: PrintedCharacteristics {
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                kind: Restriction::CantAttackOrBlock,
                scope: StaticScope::Attached,
                unless: None,
            })],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}{W}"),
                effects: vec![
                    Effect::exile(ObjectSelector::Attached),
                    Effect::create_tokens("token.blood", 1),
                ],
                ..Default::default()
            }],
            ..aura("Sigarda's Imprisonment", TargetSpec::Creature, text_box)
        },
        ..Default::default()
    }
}

fn supernatural_rescue() -> CardDefinition {
    let text_box = "This spell has flash as long as you control a Spirit.\nWhen you cast this spell, tap up to two target creatures you don't control.\nEnchant creature you control\nEnchanted creature gets +1/+2.";
    CardDefinition {
        key: "vow.supernatural_rescue",
        scryfall_id: "960ca69c-916d-4af3-82a4-5f6fb614d6a4",
        printed: PrintedCharacteristics {
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            statics: vec![
                StaticAbility::FlashIf(you_control_at_least(1, CardPredicate::subtype("Spirit"))),
                StaticAbility::continuous(
                    StaticScope::Attached,
                    None,
                    vec![Modification::pump(1, 2)],
                ),
            ],
            // In a two-player game "creatures you don't control" are the
            // opponent's.
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::YouCastThis,
                intervening_if: None,
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(2, TargetSpec::CreatureOpponentControls),
                    effects: vec![Effect::tap(ObjectSelector::Targets(
                        TargetSpec::CreatureOpponentControls,
                    ))],
                }],
            }],
            ..aura(
                "Supernatural Rescue",
                TargetSpec::CreatureYouControl,
                text_box,
            )
        },
        ..Default::default()
    }
}

/// "As long as this creature has `count` or more +1/+1 counters on it, it
/// has [keywords]."
fn keywords_at_counters(count: i32, keywords: &[Keyword]) -> StaticAbility {
    StaticAbility::KeywordGrant(StaticKeywordGrant {
        scope: StaticScope::This,
        condition: Some(Condition::SourceCountersAtLeast {
            kind: CounterKind::PlusOnePlusOne,
            count,
        }),
        keywords: Keywords::of(keywords),
    })
}

fn voice_of_the_blessed() -> CardDefinition {
    let text_box = "Whenever you gain life, put a +1/+1 counter on this creature.\nAs long as this creature has four or more +1/+1 counters on it, it has flying and vigilance.\nAs long as this creature has ten or more +1/+1 counters on it, it has indestructible.";
    CardDefinition {
        key: "vow.voice_of_the_blessed",
        scryfall_id: "a16c0871-3f40-4d5a-9d21-e7f944b64a65",
        printed: PrintedCharacteristics {
            abilities: vec![Ability::when_you_gain_life(Effect::put_counters(
                ObjectSelector::This,
                CounterKind::PlusOnePlusOne,
                1,
            ))],
            statics: vec![
                keywords_at_counters(4, &[Keyword::Flying, Keyword::Vigilance]),
                keywords_at_counters(10, &[Keyword::Indestructible]),
            ],
            ..creature(
                "Voice of the Blessed",
                "{W}{W}",
                &["Spirit", "Cleric"],
                2,
                2,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn cradle_of_safety() -> CardDefinition {
    let text_box = "Flash\nEnchant creature you control\nWhen this Aura enters, enchanted creature gains hexproof until end of turn. (It can't be the target of spells or abilities your opponents control.)\nEnchanted creature gets +1/+1.";
    CardDefinition {
        key: "vow.cradle_of_safety",
        scryfall_id: "42cbad81-152a-435f-9289-f4b6483a059b",
        printed: PrintedCharacteristics {
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::enters(vec![Effect::until_end_of_turn(
                ObjectSelector::Attached,
                Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
            )])],
            statics: enchanted(vec![Modification::pump(1, 1)]),
            ..aura("Cradle of Safety", TargetSpec::CreatureYouControl, text_box)
        },
        ..Default::default()
    }
}

fn fear_of_death() -> CardDefinition {
    let text_box = "Enchant creature\nWhen this Aura enters, mill two cards. (Put the top two cards of your library into your graveyard.)\nEnchanted creature gets -X/-0, where X is the number of cards in your graveyard.";
    CardDefinition {
        key: "vow.fear_of_death",
        scryfall_id: "b81704d2-d555-4894-b36c-6b65d1ebe681",
        printed: PrintedCharacteristics {
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            abilities: vec![Ability::enters(vec![Effect::MillCards {
                count: 2.into(),
                target: None,
                player: None,
            }])],
            statics: enchanted(vec![Modification::ModifyPt {
                power: EffectValue::Scaled {
                    factor: -1,
                    divisor: None,
                    value: Box::new(EffectValue::GraveyardMatching {
                        base: 0,
                        predicate: CardPredicate::default(),
                    }),
                },
                toughness: 0.into(),
            }]),
            ..aura("Fear of Death", TargetSpec::Creature, text_box)
        },
        ..Default::default()
    }
}

fn geistlight_snare() -> CardDefinition {
    let text_box = "This spell costs {1} less to cast if you control a Spirit. It also costs {1} less to cast if you control an enchantment.\nCounter target spell unless its controller pays {3}.";
    let costs_one_less = |predicate| StaticAbility::CostsLess {
        amount: 1.into(),
        condition: Some(you_control_at_least(1, predicate)),
    };
    CardDefinition {
        key: "vow.geistlight_snare",
        scryfall_id: "7302b5da-cac5-4ce7-ad38-2ff4e410891b",
        printed: PrintedCharacteristics {
            name: "Geistlight Snare".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Instant]),
            statics: vec![
                costs_one_less(CardPredicate::subtype("Spirit")),
                costs_one_less(enchantment()),
            ],
            targeting: vec![TargetRequirement::one(TargetSpec::Spell)],
            spell_effects: vec![Effect::CounterUnlessPays {
                cost: PaymentCost::Mana(ManaCost::parse("{3}")),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn steelclad_spirit() -> CardDefinition {
    let text_box = "Defender\nWhenever an enchantment you control enters, this creature can attack this turn as though it didn't have defender.";
    CardDefinition {
        key: "vow.steelclad_spirit",
        scryfall_id: "55fb1426-5a6f-48dd-938b-c64b1a28ee59",
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Defender]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(enchantment()),
                vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::GrantStatic(Box::new(StaticAbility::CombatRule {
                        scope: StaticScope::This,
                        rule: CombatRule::AttacksDespiteDefender,
                        condition: None,
                    })),
                )],
            )],
            ..creature("Steelclad Spirit", "{1}{U}", &["Spirit"], 3, 3, text_box)
        },
        ..Default::default()
    }
}

fn wanderlight_spirit() -> CardDefinition {
    CardDefinition {
        key: "vow.wanderlight_spirit",
        scryfall_id: "7bb3ce5d-330d-427e-a053-8cc4eeb2941b",
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::BlockRestriction(
                BlockRestriction::CantBlock(CardPredicate::excluding(CardPredicate::keyword(
                    Keyword::Flying,
                ))),
            )],
            ..creature(
                "Wanderlight Spirit",
                "{2}{U}",
                &["Spirit"],
                2,
                3,
                "Flying\nThis creature can block only creatures with flying.",
            )
        },
        ..Default::default()
    }
}

fn whispering_wizard() -> CardDefinition {
    let text_box = "Whenever you cast a noncreature spell, create a 1/1 white Spirit creature token with flying. This ability triggers only once each turn.";
    CardDefinition {
        key: "vow.whispering_wizard",
        scryfall_id: "54fb422d-71f2-44ed-9589-32630ab87050",
        printed: PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::casts(
                        Actor::You,
                        CardPredicate::noncreature(),
                    )),
                },
                intervening_if: None,
                effects: vec![Effect::create_tokens("token.flying_spirit", 1)],
            }],
            ..creature(
                "Whispering Wizard",
                "{3}{U}",
                &["Human", "Wizard"],
                3,
                2,
                text_box,
            )
        },
        ..Default::default()
    }
}
