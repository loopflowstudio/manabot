//! Innistrad: Crimson Vow.
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, AttackSize, AttackedKind, CompareOp, Condition, DamageKind,
        DamageRecipientFilter, Effect, EffectValue, LibraryEnd, ObjectProperty, ObjectSelector,
        Per, PlayerSelector, TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject,
        TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, ActivationZone, BlockRestriction, CardDefinition, CardType,
        CardTypes, Keyword, Keywords, PrintedCharacteristics, SacrificeCost, StaticAbility,
        StaticScope,
    },
    effect::{EffectDuration, Modification},
    mana::{Color, Colors, Mana, ManaCost, ManaExpiry},
    permanent::CounterKind,
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        halana_and_alena_partners(),
        undying_malice(),
        falkenrath_forebear(),
        restless_bloodseeker(),
        olivia_crimson_bride(),
        runo_stromkirk(),
        alluring_suitor(),
        vampire_slayer(),
        dominating_vampire(),
        gift_of_fangs(),
        circle_of_confinement(),
        odric_blood_cursed(),
        edgar_charmed_groom(),
    ]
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

/// A Blood token (CR 111.10g): what "Blood token" names in a cost or count.
fn blood_token() -> CardPredicate {
    CardPredicate {
        subtype: Some("Blood".into()),
        token: Some(true),
        ..Default::default()
    }
}

/// "Sacrifice two Blood tokens" as an activation cost.
fn sacrifice_two_blood() -> Option<SacrificeCost> {
    Some(SacrificeCost {
        predicate: blood_token(),
        another: false,
        or_mana: None,
        count: 2,
    })
}

fn create_blood() -> Effect {
    Effect::create_tokens("token.blood", 1)
}

fn falkenrath_forebear() -> CardDefinition {
    let text_box = "Flying\nThis creature can't block.\nWhenever this creature deals combat damage to a player, create a Blood token. (It's an artifact with \"{1}, {T}, Discard a card, Sacrifice this token: Draw a card.\")\n{B}, Sacrifice two Blood tokens: Return this card from your graveyard to the battlefield.";
    CardDefinition {
        key: "vow.falkenrath_forebear",
        scryfall_id: "451559d0-b62d-4757-8eb5-f6b0e240899c",
        printed: PrintedCharacteristics {
            name: "Falkenrath Forebear".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(3),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::BlockRestriction(
                BlockRestriction::CantBlock(CardPredicate::default()),
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::This,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Object,
                },
                intervening_if: None,
                effects: vec![create_blood()],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{B}"),
                sacrifice: sacrifice_two_blood(),
                effects: vec![Effect::put_onto_battlefield(ObjectSelector::This, false)],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn restless_bloodseeker() -> CardDefinition {
    let blood_text = "At the beginning of your end step, if you gained life this turn, create a Blood token. (It's an artifact with \"{1}, {T}, Discard a card, Sacrifice this token: Draw a card.\")";
    let text_box = format!(
        "{blood_text}\nSacrifice two Blood tokens: Transform this creature. Activate only as a sorcery."
    );
    let back_text =
        format!("{blood_text}\n{{4}}{{B}}: Each opponent loses 2 life and you gain 2 life.");
    let end_step_blood = Ability::Triggered {
        condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
        intervening_if: Some(Condition::Compare {
            left: Box::new(EffectValue::LifeGainedThisTurn(PlayerSelector::You)),
            op: CompareOp::Gt,
            right: Box::new(EffectValue::Fixed(0)),
        }),
        effects: vec![create_blood()],
    };
    CardDefinition {
        key: "vow.restless_bloodseeker",
        scryfall_id: "71f67ac0-7901-4248-9cb7-2200fb8f893e",
        printed: PrintedCharacteristics {
            name: "Restless Bloodseeker".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(1),
            toughness: Some(3),
            abilities: vec![end_step_blood.clone()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                sacrifice: sacrifice_two_blood(),
                sorcery_timing: true,
                effects: vec![Effect::TransformSource],
                ..Default::default()
            }],
            text_box,
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Bloodsoaked Reveler".into(),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(3),
            toughness: Some(3),
            color_override: Some(Colors::from_iter([Color::Black])),
            abilities: vec![end_step_blood],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}{B}"),
                effects: vec![Effect::DrainLife {
                    amount: EffectValue::Fixed(2),
                }],
                ..Default::default()
            }],
            text_box: back_text,
            ..Default::default()
        })),
    }
}

fn olivia_crimson_bride() -> CardDefinition {
    let text_box = "Flying, haste\nWhenever Olivia attacks, return target creature card from your graveyard to the battlefield tapped and attacking. It gains \"When you don't control a legendary Vampire, exile this creature.\"";
    let returned = TargetSpec::GraveyardCardYouOwn {
        predicate: CardPredicate::creature(),
    };
    let legendary_vampire = CardPredicate {
        supertype: Some("Legendary".into()),
        subtype: Some("Vampire".into()),
        ..Default::default()
    };
    CardDefinition {
        key: "vow.olivia_crimson_bride",
        scryfall_id: "301dacc9-ef92-4515-b907-a70d6c3fd73e",
        printed: PrintedCharacteristics {
            name: "Olivia, Crimson Bride".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Vampire".into(), "Noble".into()],
            power: Some(3),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Haste]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(returned.clone()),
                    effects: vec![
                        Effect::Move {
                            unrevealed: false,
                            face_down: false,
                            library_end: None,
                            what: ObjectSelector::Target(returned),
                            to: ZoneType::Battlefield,
                            tapped: true,
                            transformed: false,
                            attacking: true,
                            under: None,
                            with_counter: None,
                            linked: None,
                        },
                        // A state trigger (CR 603.8) the returned creature
                        // keeps for as long as it is that object.
                        Effect::indefinitely(
                            ObjectSelector::Moved,
                            Modification::GrantTriggered(Box::new(Ability::Triggered {
                                condition: TriggerCondition::State(Condition::Not(Box::new(
                                    Condition::ControlsAtLeast {
                                        distinct_names: false,
                                        count: 1,
                                        predicate: legendary_vampire,
                                    },
                                ))),
                                intervening_if: None,
                                effects: vec![Effect::exile(ObjectSelector::This)],
                            })),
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

fn runo_stromkirk() -> CardDefinition {
    let text_box = "Flying\nWhen Runo enters, put up to one target creature card from your graveyard on top of your library.\nAt the beginning of your upkeep, look at the top card of your library. You may reveal that card. If a creature card with mana value 6 or greater is revealed this way, transform Runo.";
    let back_text = "Flying\nWhenever Krothuss attacks, create a tapped and attacking token that's a copy of another target attacking creature. If that creature is a Kraken, Leviathan, Octopus, or Serpent, create two of those tokens instead.";
    let buried = TargetSpec::GraveyardCardYouOwn {
        predicate: CardPredicate::creature(),
    };
    let attacking = TargetSpec::Permanent {
        predicate: CardPredicate {
            attacking: true,
            ..CardPredicate::creature()
        },
    };
    let copies = |count: i32| Effect::CreateTokenCopy {
        count: count.into(),
        of: ObjectSelector::Target(attacking.clone()),
        exceptions: Vec::new(),
        tapped_and_attacking: true,
    };
    CardDefinition {
        key: "vow.runo_stromkirk",
        scryfall_id: "f6c0fca5-b759-4543-95e2-8d712aae5281",
        printed: PrintedCharacteristics {
            name: "Runo Stromkirk".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Vampire".into(), "Cleric".into()],
            power: Some(1),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![
                Ability::enters(vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 0,
                        ..TargetRequirement::one(buried.clone())
                    },
                    effects: vec![Effect::put_in_library(
                        ObjectSelector::Target(buried),
                        LibraryEnd::Top,
                    )],
                }]),
                // Looking is private to Runo's controller; only a card they
                // choose to reveal becomes public (CR 701.20).
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                    intervening_if: None,
                    effects: vec![Effect::SelectCards {
                        from: ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(1))),
                        predicate: CardPredicate::default(),
                        max_mana_value: None,
                        min: 0,
                        max: EffectValue::Fixed(1),
                        effects: vec![
                            Effect::Reveal {
                                what: ObjectSelector::Selected,
                            },
                            Effect::If {
                                condition: Condition::CardsThisWayMatch(CardPredicate {
                                    min_mana_value: Some(6),
                                    ..CardPredicate::creature()
                                }),
                                then: vec![Effect::TransformSource],
                                otherwise: Vec::new(),
                            },
                        ],
                        if_declined: Vec::new(),
                    }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Krothuss, Lord of the Deep".into(),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Kraken".into(), "Horror".into()],
            power: Some(3),
            toughness: Some(5),
            color_override: Some(Colors::from_iter([Color::Blue, Color::Black])),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::another(attacking.clone()),
                    effects: vec![Effect::If {
                        condition: Condition::TargetMatches(CardPredicate {
                            subtypes_any: vec![
                                "Kraken".into(),
                                "Leviathan".into(),
                                "Octopus".into(),
                                "Serpent".into(),
                            ],
                            ..Default::default()
                        }),
                        then: vec![copies(2)],
                        otherwise: vec![copies(1)],
                    }],
                }],
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn vampire() -> CardPredicate {
    CardPredicate {
        subtype: Some("Vampire".into()),
        ..Default::default()
    }
}

fn alluring_suitor() -> CardDefinition {
    let text_box = "When you attack with exactly two creatures, transform this creature.";
    let back_text = "Trample\nWhen this creature transforms into Deadly Dancer, add {R}{R}. Until end of turn, you don't lose this mana as steps and phases end.\n{R}{R}: This creature and another target creature each get +1/+0 until end of turn.";
    let other = TargetSpec::Creature;
    CardDefinition {
        key: "vow.alluring_suitor",
        scryfall_id: "397ffd01-c090-4233-9f5a-5f765886d498",
        printed: PrintedCharacteristics {
            name: "Alluring Suitor".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(2),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Attacks {
                    subject: TriggerSubject::you_control(CardPredicate::creature()),
                    per: Per::Batch,
                    attackers: AttackSize::Exact(2),
                    attacked: Actor::AnyPlayer,
                    attacked_kind: AttackedKind::PlayerOrPlaneswalker,
                    nth: None,
                },
                intervening_if: None,
                effects: vec![Effect::TransformSource],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Deadly Dancer".into(),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(3),
            toughness: Some(3),
            color_override: Some(Colors::from_iter([Color::Red])),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Transforms {
                    subject: TriggerSubject::This,
                },
                intervening_if: None,
                effects: vec![Effect::add_mana(
                    Mana::parse("RR").with_expiry(ManaExpiry::EndOfTurn),
                )],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{R}{R}"),
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::another(other.clone()),
                    effects: vec![
                        Effect::until_end_of_turn(ObjectSelector::This, Modification::pump(1, 0)),
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(other),
                            Modification::pump(1, 0),
                        ),
                    ],
                }],
                ..Default::default()
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn vampire_slayer() -> CardDefinition {
    let text_box = "Whenever this creature deals damage to a Vampire, destroy that creature.";
    CardDefinition {
        key: "vow.vampire_slayer",
        scryfall_id: "a8f6f03b-5a4e-4532-9c9e-24c75df2769f",
        printed: PrintedCharacteristics {
            name: "Vampire Slayer".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsDamage {
                    kind: DamageKind::Any,
                    source: TriggerSubject::This,
                    to: DamageRecipientFilter::Permanent(Box::new(TriggerSubject::any(vampire()))),
                },
                intervening_if: None,
                effects: vec![Effect::destroy(ObjectSelector::Triggering)],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dominating_vampire() -> CardDefinition {
    let text_box = "When this creature enters, gain control of target creature with mana value less than or equal to the number of Vampires you control until end of turn. Untap that creature. It gains haste until end of turn.";
    let stolen = || ObjectSelector::Target(TargetSpec::Creature);
    CardDefinition {
        key: "vow.dominating_vampire",
        scryfall_id: "4b11d234-c6e4-45b2-a3c2-dcacc77cc084",
        printed: PrintedCharacteristics {
            name: "Dominating Vampire".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    max_mana_value: Some(Box::new(EffectValue::BattlefieldMatching {
                        predicate: vampire(),
                    })),
                    ..TargetRequirement::one(TargetSpec::Creature)
                },
                effects: vec![
                    Effect::GainControl {
                        player: PlayerSelector::You,
                        what: stolen(),
                        duration: EffectDuration::EndOfTurn,
                    },
                    Effect::untap(stolen()),
                    Effect::until_end_of_turn(
                        stolen(),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                    ),
                ],
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gift_of_fangs() -> CardDefinition {
    let text_box = "Enchant creature\nEnchanted creature gets +2/+2 as long as it's a Vampire. Otherwise, it gets -2/-2.";
    let is_vampire = Condition::AttachedMatches(vampire());
    CardDefinition {
        key: "vow.gift_of_fangs",
        scryfall_id: "a864375f-99c3-4c68-9440-bc25ff6d0dc0",
        printed: PrintedCharacteristics {
            name: "Gift of Fangs".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(TargetSpec::Creature)],
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::Attached,
                    Some(is_vampire.clone()),
                    vec![Modification::pump(2, 2)],
                ),
                StaticAbility::continuous(
                    StaticScope::Attached,
                    Some(Condition::Not(Box::new(is_vampire))),
                    vec![Modification::pump(-2, -2)],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn circle_of_confinement() -> CardDefinition {
    let text_box = "When this enchantment enters, exile target creature an opponent controls with mana value 3 or less until this enchantment leaves the battlefield.\nWhenever an opponent casts a Vampire spell with the same name as a card exiled with this enchantment, you gain 2 life.";
    CardDefinition {
        key: "vow.circle_of_confinement",
        scryfall_id: "13031fb6-9d5a-4add-9a86-28b2a9373fd2",
        printed: PrintedCharacteristics {
            name: "Circle of Confinement".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::enters(vec![Effect::exile_until_source_leaves(
                    TargetSpec::PermanentOpponentControls {
                        predicate: CardPredicate {
                            max_mana_value: Some(3),
                            ..CardPredicate::creature()
                        },
                    },
                    1,
                )]),
                Ability::Triggered {
                    condition: TriggerCondition::casts(
                        Actor::Opponent,
                        CardPredicate {
                            exiled_with_source_name: true,
                            ..vampire()
                        },
                    ),
                    intervening_if: None,
                    effects: vec![Effect::gain_life(2)],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn odric_blood_cursed() -> CardDefinition {
    let text_box = "When Odric enters, create X Blood tokens, where X is the number of abilities from among flying, first strike, double strike, deathtouch, haste, hexproof, indestructible, lifelink, menace, reach, trample, and vigilance found among creatures you control. (Count each ability only once.)";
    let listed = Keywords::of(&[
        Keyword::Flying,
        Keyword::FirstStrike,
        Keyword::DoubleStrike,
        Keyword::Deathtouch,
        Keyword::Haste,
        Keyword::Hexproof,
        Keyword::Indestructible,
        Keyword::Lifelink,
        Keyword::Menace,
        Keyword::Reach,
        Keyword::Trample,
        Keyword::Vigilance,
    ]);
    CardDefinition {
        key: "vow.odric_blood_cursed",
        scryfall_id: "81a79f5f-a65a-4b43-b58c-cdfa09cc7855",
        printed: PrintedCharacteristics {
            name: "Odric, Blood-Cursed".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Vampire".into(), "Soldier".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.blood",
                EffectValue::DistinctKeywords {
                    of: Box::new(ObjectSelector::each_you_control(CardPredicate::creature())),
                    listed,
                },
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn edgar_charmed_groom() -> CardDefinition {
    let text_box = "Other Vampires you control get +1/+1.\nWhen Edgar dies, return it to the battlefield transformed under its owner's control.";
    let back_text = "At the beginning of your upkeep, create a 1/1 white and black Vampire creature token with lifelink and put a bloodline counter on Edgar Markov's Coffin. Then if there are three or more bloodline counters on it, remove those counters and transform it.";
    let wb = || Colors::from_iter([Color::White, Color::Black]);
    CardDefinition {
        key: "vow.edgar_charmed_groom",
        scryfall_id: "63ba8eef-b834-4031-b0a1-0f8505d53813",
        printed: PrintedCharacteristics {
            name: "Edgar, Charmed Groom".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Vampire".into(), "Noble".into()],
            power: Some(4),
            toughness: Some(4),
            statics: vec![StaticAbility::continuous(
                StaticScope::OtherYouControl(vampire()),
                None,
                vec![Modification::pump(1, 1)],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::This,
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
                    attacking: false,
                    under: Some(PlayerSelector::Owner),
                    with_counter: None,
                    linked: None,
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Edgar Markov's Coffin".into(),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            color_override: Some(wb()),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                effects: vec![
                    Effect::create_tokens("token.vampire_1_1_wb_lifelink", 1),
                    Effect::put_counters(ObjectSelector::This, CounterKind::Bloodline, 1),
                    Effect::If {
                        condition: Condition::SourceCountersAtLeast {
                            kind: CounterKind::Bloodline,
                            count: 3,
                        },
                        then: vec![
                            Effect::RemoveAllCounters {
                                from: ObjectSelector::This,
                                kind: Some(CounterKind::Bloodline),
                            },
                            Effect::TransformSource,
                        ],
                        otherwise: Vec::new(),
                    },
                ],
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}
