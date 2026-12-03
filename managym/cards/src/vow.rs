//! Innistrad: Crimson Vow.
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, AttackSize, AttackedKind, CompareOp, Condition, DamageKind,
        DamageRecipientFilter, Effect, EffectValue, Except, LibraryEnd, ObjectProperty,
        ObjectSelector, PaymentCost, Per, PlayerSelector, Scope, TargetRelation, TargetRequirement,
        TargetSpec, TriggerCondition, TriggerSubject, TurnCount, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, ActivationZone, BlockRestriction, CardDefinition, CardType,
        CardTypes, Keyword, Keywords, LayerCount, LayerValue, ManaAbility, PrintedCharacteristics,
        SacrificeCost, StaticAbility, StaticScope,
    },
    effect::{EffectDuration, Modification},
    mana::{Color, Colors, Mana, ManaCost, ManaExpiry, ManaRestriction},
    permanent::CounterKind,
    predicate::{CardPredicate, SourceRelation},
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
        syphon_essence(),
        blood_fountain(),
        bloodcrazed_socialite(),
        bloodvial_purveyor(),
        gluttonous_guest(),
        grisly_ritual(),
        pointed_discussion(),
        vampires_kiss(),
        voldaren_bloodcaster(),
        belligerent_guest(),
        blood_hypnotist(),
        blood_petal_celebrant(),
        bloody_betrayal(),
        falkenrath_celebrants(),
        lacerate_flesh(),
        olivias_attendants(),
        sanguine_statuette(),
        vampires_vengeance(),
        voldaren_epicure(),
        anje_maid_of_dishonor(),
        bloodtithe_harvester(),
        old_rutstein(),
        blood_servitor(),
        ceremonial_knife(),
        voldaren_estate(),
        welcoming_vampire(),
        bloodsworn_squire(),
        henrika_domnathi(),
        innocent_traveler(),
        skulking_killer(),
        markov_retribution(),
        markov_purifier(),
        markov_waltzer(),
        wedding_invitation(),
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
        token: true,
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

/// The Blood token (CR 111.10g) every Blood maker creates.
const BLOOD: &str = "token.blood";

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
                effects: vec![Effect::create_tokens(BLOOD, 1)],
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
        intervening_if: Some(Condition::this_turn_at_least(
            PlayerSelector::You,
            TurnCount::LifeGained,
            1,
        )),
        effects: vec![Effect::create_tokens(BLOOD, 1)],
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
            text_box: text_box.into(),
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
            text_box: back_text.into(),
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
                            add_type: None,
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
                                // That battlefield appearance only: once it
                                // has left, the trigger finds nothing to exile.
                                effects: vec![Effect::exile(ObjectSelector::ExactSource)],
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
                    into: None,
                    or_enters: false,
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
                        vampire().with_source(SourceRelation::ExiledWithSourceName),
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
                BLOOD,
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
                    add_type: None,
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

// ---------------------------------------------------------------------------
// Blood makers and sacrifice payoffs
// ---------------------------------------------------------------------------

/// Reminder text a card prints after "create a Blood token".
const BLOOD_REMINDER: &str =
    "(It's an artifact with \"{1}, {T}, Discard a card, Sacrifice this token: Draw a card.\")";
/// Reminder text a card prints after "create two Blood tokens".
const BLOODS_REMINDER: &str =
    "(They're artifacts with \"{1}, {T}, Discard a card, Sacrifice this token: Draw a card.\")";

/// "Whenever you sacrifice a Blood token": only its controller can sacrifice
/// a permanent (CR 701.21a), matched as it last existed.
fn you_sacrifice_blood() -> TriggerCondition {
    TriggerCondition::Sacrificed {
        subject: TriggerSubject::you_control(blood_token()),
    }
}

fn syphon_essence() -> CardDefinition {
    let text_box = format!(
        "Counter target creature or planeswalker spell. Create a Blood token. {BLOOD_REMINDER}"
    );
    CardDefinition {
        key: "vow.syphon_essence",
        scryfall_id: "435a2d31-ac2c-45aa-8369-6c2d6fbba4e4",
        printed: PrintedCharacteristics {
            name: "Syphon Essence".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::CounterSpell {
                    what: ObjectSelector::Target(TargetSpec::SpellMatching {
                        predicate: CardPredicate::creature_or_planeswalker(),
                    }),
                    exile: false,
                },
                Effect::create_tokens(BLOOD, 1),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn blood_fountain() -> CardDefinition {
    let text_box = format!(
        "When this artifact enters, create a Blood token. {BLOOD_REMINDER}\n{{3}}{{B}}, {{T}}, Sacrifice this artifact: Return up to two target creature cards from your graveyard to your hand."
    );
    let creature_cards = TargetSpec::GraveyardCardYouOwn {
        predicate: CardPredicate::creature(),
    };
    CardDefinition {
        key: "vow.blood_fountain",
        scryfall_id: "dd03651e-ada0-41dc-8722-0eba476943e3",
        printed: PrintedCharacteristics {
            name: "Blood Fountain".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Artifact]),
            abilities: vec![Ability::enters(vec![Effect::create_tokens(BLOOD, 1)])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{B}"),
                tap_source: true,
                sacrifice_source: true,
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(2, creature_cards.clone()),
                    effects: vec![Effect::return_to_hand(ObjectSelector::Targets(
                        creature_cards,
                    ))],
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bloodcrazed_socialite() -> CardDefinition {
    let text_box = format!(
        "Menace\nWhen this creature enters, create a Blood token. {BLOOD_REMINDER}\nWhenever this creature attacks, you may sacrifice a Blood token. If you do, it gets +2/+2 until end of turn."
    );
    CardDefinition {
        key: "vow.bloodcrazed_socialite",
        scryfall_id: "8b12c378-1103-4a50-88fa-cf5a2deef463",
        printed: PrintedCharacteristics {
            name: "Bloodcrazed Socialite".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![
                Ability::enters(vec![Effect::create_tokens(BLOOD, 1)]),
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    effects: vec![
                        Effect::may_sacrifice(blood_token(), false),
                        Effect::if_you_do(vec![Effect::until_end_of_turn(
                            ObjectSelector::This,
                            Modification::pump(2, 2),
                        )]),
                    ],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bloodvial_purveyor() -> CardDefinition {
    let text_box = format!(
        "Flying, trample\nWhenever an opponent casts a spell, that player creates a Blood token. {BLOOD_REMINDER}\nWhenever this creature attacks, it gets +1/+0 until end of turn for each Blood token defending player controls."
    );
    // The game has two players, so the defending player is the attacking
    // player's opponent (CR 506.2).
    let defenders_blood = EffectValue::Objects {
        of: Box::new(ObjectSelector::each(Scope::OpponentsControl, blood_token())),
        predicate: None,
        in_zone: None,
    };
    CardDefinition {
        key: "vow.bloodvial_purveyor",
        scryfall_id: "4889c58b-8b84-42af-a56c-e886655aa997",
        printed: PrintedCharacteristics {
            name: "Bloodvial Purveyor".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(5),
            toughness: Some(6),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Trample]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::casts(Actor::Opponent, CardPredicate::default()),
                    intervening_if: None,
                    effects: vec![Effect::ForPlayer {
                        player: PlayerSelector::TriggeringPlayer,
                        effects: vec![Effect::create_tokens(BLOOD, 1)],
                    }],
                },
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::ModifyPt {
                            power: defenders_blood,
                            toughness: EffectValue::Fixed(0),
                        },
                    )],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gluttonous_guest() -> CardDefinition {
    let text_box = format!(
        "When this creature enters, create a Blood token. {BLOOD_REMINDER}\nWhenever you sacrifice a Blood token, you gain 1 life."
    );
    CardDefinition {
        key: "vow.gluttonous_guest",
        scryfall_id: "18c07288-1c71-4e71-bdf5-910eb583a1d8",
        printed: PrintedCharacteristics {
            name: "Gluttonous Guest".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(1),
            toughness: Some(4),
            abilities: vec![
                Ability::enters(vec![Effect::create_tokens(BLOOD, 1)]),
                Ability::Triggered {
                    condition: you_sacrifice_blood(),
                    intervening_if: None,
                    effects: vec![Effect::gain_life(1)],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn grisly_ritual() -> CardDefinition {
    let text_box = format!(
        "Destroy target creature or planeswalker. Create two Blood tokens. {BLOODS_REMINDER}"
    );
    CardDefinition {
        key: "vow.grisly_ritual",
        scryfall_id: "53cdf2ab-3acd-49bd-8273-84c1cfc92883",
        printed: PrintedCharacteristics {
            name: "Grisly Ritual".into(),
            mana_cost: Some(ManaCost::parse("{5}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::destroy(ObjectSelector::Target(TargetSpec::Permanent {
                    predicate: CardPredicate::creature_or_planeswalker(),
                })),
                Effect::create_tokens(BLOOD, 2),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn pointed_discussion() -> CardDefinition {
    let text_box =
        format!("You draw two cards, lose 2 life, then create a Blood token. {BLOOD_REMINDER}");
    CardDefinition {
        key: "vow.pointed_discussion",
        scryfall_id: "076deb63-f7e2-498f-a66a-8a190370a3b3",
        printed: PrintedCharacteristics {
            name: "Pointed Discussion".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::DrawCards { count: 2.into() },
                Effect::LoseLife {
                    player: PlayerSelector::You,
                    amount: EffectValue::Fixed(2),
                },
                Effect::create_tokens(BLOOD, 1),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn vampires_kiss() -> CardDefinition {
    let text_box = format!(
        "Target player loses 2 life and you gain 2 life. Create two Blood tokens. {BLOODS_REMINDER}"
    );
    CardDefinition {
        key: "vow.vampires_kiss",
        scryfall_id: "974bf8cc-4259-48cc-8e7f-1580bb010d3f",
        printed: PrintedCharacteristics {
            name: "Vampire's Kiss".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::LoseLife {
                    player: PlayerSelector::Target(Box::new(TargetSpec::Player)),
                    amount: EffectValue::Fixed(2),
                },
                Effect::gain_life(2),
                Effect::create_tokens(BLOOD, 2),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn voldaren_bloodcaster() -> CardDefinition {
    let text_box = format!(
        "Flying\nWhenever this creature or another nontoken creature you control dies, create a Blood token. {BLOOD_REMINDER}\nWhenever you create a Blood token, if you control five or more Blood tokens, transform this creature."
    );
    let back_text = "Flying\nAt the beginning of combat on your turn, up to one target Blood token you control becomes a 2/2 black Bat creature with flying and haste in addition to its other types.";
    let your_blood = TargetSpec::PermanentYouControl {
        predicate: blood_token(),
    };
    let becomes = |modification| {
        Effect::indefinitely(ObjectSelector::Target(your_blood.clone()), modification)
    };
    CardDefinition {
        key: "vow.voldaren_bloodcaster",
        scryfall_id: "ca5297a5-bcaa-41fd-a397-e44dc4e00ba3",
        printed: PrintedCharacteristics {
            name: "Voldaren Bloodcaster".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![
                // "This creature or another nontoken creature": the source
                // counts even as a token copy.
                Ability::Triggered {
                    condition: TriggerCondition::Dies {
                        subject: TriggerSubject::ThisOr(Box::new(
                            TriggerSubject::another_you_control(
                                CardPredicate::creature().and_not(CardPredicate::token()),
                            ),
                        )),
                    },
                    intervening_if: None,
                    effects: vec![Effect::create_tokens(BLOOD, 1)],
                },
                // "You create" is a Blood token coming into being under
                // your control (CR 111.1), not a copied spell resolving as
                // one. A second creation that resolves after the flip leaves
                // it alone (CR 701.27f).
                Ability::Triggered {
                    condition: TriggerCondition::WasCreated {
                        condition: Box::new(TriggerCondition::EntersTheBattlefield {
                            subject: TriggerSubject::you_control(blood_token()),
                        }),
                    },
                    intervening_if: Some(Condition::ControlsAtLeast {
                        distinct_names: false,
                        count: 5,
                        predicate: blood_token(),
                    }),
                    effects: vec![Effect::TransformSource],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Bloodbat Summoner".into(),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into(), "Wizard".into()],
            power: Some(3),
            toughness: Some(3),
            color_override: Some(Colors::from_iter([Color::Black])),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, your_blood.clone()),
                    effects: vec![
                        becomes(Modification::BecomeCreature),
                        becomes(Modification::AddSubtypes(vec!["Bat".into()])),
                        becomes(Modification::base_pt(Some(2), Some(2))),
                        becomes(Modification::SetColors(Colors::from_iter([Color::Black]))),
                        becomes(Modification::AddKeywords(Keywords::of(&[
                            Keyword::Flying,
                            Keyword::Haste,
                        ]))),
                    ],
                }],
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn belligerent_guest() -> CardDefinition {
    let text_box = format!(
        "Trample (This creature can deal excess combat damage to the player or planeswalker it's attacking.)\nWhenever this creature deals combat damage to a player, create a Blood token. {BLOOD_REMINDER}"
    );
    CardDefinition {
        key: "vow.belligerent_guest",
        scryfall_id: "1bb844c4-f41c-4411-a80a-c19e1d97b272",
        printed: PrintedCharacteristics {
            name: "Belligerent Guest".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(3),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::This,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Object,
                },
                intervening_if: None,
                effects: vec![Effect::create_tokens(BLOOD, 1)],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn blood_hypnotist() -> CardDefinition {
    let text_box = "This creature can't block.\nWhenever you sacrifice one or more Blood tokens, target creature can't block this turn. This ability triggers only once each turn.";
    CardDefinition {
        key: "vow.blood_hypnotist",
        scryfall_id: "d85e0477-9176-4a3e-badc-f1c1c734e59c",
        printed: PrintedCharacteristics {
            name: "Blood Hypnotist".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(3),
            toughness: Some(3),
            statics: vec![StaticAbility::BlockRestriction(
                BlockRestriction::CantBlock(CardPredicate::default()),
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(you_sacrifice_blood()),
                },
                intervening_if: None,
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::Creature),
                    Modification::CantBlock,
                )],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn blood_petal_celebrant() -> CardDefinition {
    let text_box = format!(
        "This creature has first strike as long as it's attacking.\nWhen this creature dies, create a Blood token. {BLOOD_REMINDER}"
    );
    CardDefinition {
        key: "vow.blood_petal_celebrant",
        scryfall_id: "0c3a4927-f06c-424d-92a9-b40cf8e3e209",
        printed: PrintedCharacteristics {
            name: "Blood Petal Celebrant".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(2),
            toughness: Some(1),
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::SourceMatches(CardPredicate {
                    attacking: true,
                    ..Default::default()
                })),
                vec![Modification::AddKeywords(Keywords::of(&[
                    Keyword::FirstStrike,
                ]))],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::This,
                },
                intervening_if: None,
                effects: vec![Effect::create_tokens(BLOOD, 1)],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bloody_betrayal() -> CardDefinition {
    let text_box = format!(
        "Gain control of target creature until end of turn. Untap that creature. It gains haste until end of turn. Create a Blood token. {BLOOD_REMINDER}"
    );
    let stolen = || ObjectSelector::Target(TargetSpec::Creature);
    CardDefinition {
        key: "vow.bloody_betrayal",
        scryfall_id: "8970a5d6-dcab-415a-851b-20e228ef7d16",
        printed: PrintedCharacteristics {
            name: "Bloody Betrayal".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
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
                Effect::create_tokens(BLOOD, 1),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn falkenrath_celebrants() -> CardDefinition {
    let text_box = format!(
        "Menace (This creature can't be blocked except by two or more creatures.)\nWhen this creature enters, create two Blood tokens. {BLOODS_REMINDER}"
    );
    CardDefinition {
        key: "vow.falkenrath_celebrants",
        scryfall_id: "4c3c5778-4760-4a8c-8d8d-693e29a0a74b",
        printed: PrintedCharacteristics {
            name: "Falkenrath Celebrants".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::enters(vec![Effect::create_tokens(BLOOD, 2)])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn lacerate_flesh() -> CardDefinition {
    let text_box = format!(
        "Lacerate Flesh deals 4 damage to target creature. Create a number of Blood tokens equal to the amount of excess damage dealt to that creature this way. {BLOODS_REMINDER}"
    );
    CardDefinition {
        key: "vow.lacerate_flesh",
        scryfall_id: "c7e0c0dc-2d35-4e5a-81da-dd5f35b8e579",
        printed: PrintedCharacteristics {
            name: "Lacerate Flesh".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::deal_damage(4, ObjectSelector::Target(TargetSpec::Creature)),
                // Excess is measured as the damage is dealt (CR 120.4a).
                Effect::create_tokens(BLOOD, EffectValue::ExcessDamage),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn olivias_attendants() -> CardDefinition {
    let text_box = format!(
        "Menace\nWhenever this creature deals damage, create that many Blood tokens. {BLOODS_REMINDER}\n{{2}}{{R}}: This creature deals 1 damage to any target."
    );
    CardDefinition {
        key: "vow.olivias_attendants",
        scryfall_id: "d9702fa3-9323-4e2f-92c9-6c31df198af2",
        printed: PrintedCharacteristics {
            name: "Olivia's Attendants".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(6),
            toughness: Some(6),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::SourceDealsDamage,
                intervening_if: None,
                effects: vec![Effect::create_tokens(BLOOD, EffectValue::TriggerDamage)],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{R}"),
                effects: vec![Effect::deal_damage(
                    1,
                    ObjectSelector::Target(TargetSpec::AnyTarget),
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sanguine_statuette() -> CardDefinition {
    let text_box = format!(
        "When this artifact enters, create a Blood token. {BLOOD_REMINDER}\nWhenever you sacrifice a Blood token, you may have this artifact become a 3/3 Vampire artifact creature with haste until end of turn."
    );
    let becomes =
        |modification| Effect::until_end_of_turn(ObjectSelector::ExactSource, modification);
    CardDefinition {
        key: "vow.sanguine_statuette",
        scryfall_id: "706fafd4-443f-4e16-972e-86c16f22670a",
        printed: PrintedCharacteristics {
            name: "Sanguine Statuette".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Artifact]),
            abilities: vec![
                Ability::enters(vec![Effect::create_tokens(BLOOD, 1)]),
                Ability::Triggered {
                    condition: you_sacrifice_blood(),
                    intervening_if: None,
                    effects: vec![Effect::Modal {
                        modes: vec![
                            vec![
                                becomes(Modification::BecomeCreature),
                                becomes(Modification::AddSubtypes(vec!["Vampire".into()])),
                                becomes(Modification::base_pt(Some(3), Some(3))),
                                becomes(Modification::AddKeywords(Keywords::of(&[Keyword::Haste]))),
                            ],
                            vec![],
                        ],
                    }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn vampires_vengeance() -> CardDefinition {
    let text_box = format!(
        "Vampires' Vengeance deals 2 damage to each non-Vampire creature. Create a Blood token. {BLOOD_REMINDER}"
    );
    CardDefinition {
        key: "vow.vampires_vengeance",
        scryfall_id: "20d2d886-13a2-44f1-966a-ec674622fd01",
        printed: PrintedCharacteristics {
            name: "Vampires' Vengeance".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::deal_damage(
                    2,
                    ObjectSelector::each(
                        Scope::Battlefield,
                        CardPredicate::creature().and_not(vampire()),
                    ),
                ),
                Effect::create_tokens(BLOOD, 1),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// A creature with this keyword, for "creatures with flying, deathtouch,
/// and/or lifelink".
fn with_keyword(keyword: Keyword) -> CardPredicate {
    CardPredicate {
        keyword: Some(keyword),
        ..Default::default()
    }
}

fn voldaren_epicure() -> CardDefinition {
    let text_box = format!(
        "When this creature enters, it deals 1 damage to each opponent. Create a Blood token. {BLOOD_REMINDER}"
    );
    CardDefinition {
        key: "vow.voldaren_epicure",
        scryfall_id: "ae154e64-f626-45fb-bd52-840c1c27b2d3",
        printed: PrintedCharacteristics {
            name: "Voldaren Epicure".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(1),
            toughness: Some(1),
            abilities: vec![Ability::enters(vec![
                Effect::DealDamageToPlayer {
                    by: None,
                    player: PlayerSelector::EachOpponent,
                    amount: EffectValue::Fixed(1),
                },
                Effect::create_tokens(BLOOD, 1),
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn anje_maid_of_dishonor() -> CardDefinition {
    let text_box = format!(
        "Whenever Anje and/or one or more other Vampires you control enter, create a Blood token. This ability triggers only once each turn. {BLOOD_REMINDER}\n{{2}}, Sacrifice another creature or a Blood token: Each opponent loses 2 life and you gain 2 life."
    );
    CardDefinition {
        key: "vow.anje_maid_of_dishonor",
        scryfall_id: "1bfac4ab-97f1-448c-8554-42ed03eb5656",
        printed: PrintedCharacteristics {
            name: "Anje, Maid of Dishonor".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Vampire".into()],
            power: Some(4),
            toughness: Some(5),
            // "Anje and/or other Vampires": Anje counts even if an effect
            // removes her Vampire type; once each turn, however many enter.
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::ThisOr(Box::new(
                            TriggerSubject::another_you_control(vampire()),
                        )),
                    }),
                },
                intervening_if: None,
                effects: vec![Effect::create_tokens(BLOOD, 1)],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                sacrifice: Some(SacrificeCost {
                    predicate: CardPredicate {
                        any_of: vec![CardPredicate::creature(), blood_token()],
                        ..Default::default()
                    },
                    another: true,
                    or_mana: None,
                    count: 1,
                }),
                effects: vec![
                    Effect::LoseLife {
                        player: PlayerSelector::EachOpponent,
                        amount: EffectValue::Fixed(2),
                    },
                    Effect::gain_life(2),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bloodtithe_harvester() -> CardDefinition {
    let text_box = format!(
        "When this creature enters, create a Blood token. {BLOOD_REMINDER}\n{{T}}, Sacrifice this creature: Target creature gets -X/-X until end of turn, where X is twice the number of Blood tokens you control. Activate only as a sorcery."
    );
    let minus_twice_blood = || EffectValue::Scaled {
        factor: -2,
        value: Box::new(ObjectSelector::each_you_control(blood_token()).count()),
    };
    CardDefinition {
        key: "vow.bloodtithe_harvester",
        scryfall_id: "f0192cf7-3391-4720-b9c8-72dec5dde01e",
        printed: PrintedCharacteristics {
            name: "Bloodtithe Harvester".into(),
            mana_cost: Some(ManaCost::parse("{B}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(3),
            toughness: Some(2),
            abilities: vec![Ability::enters(vec![Effect::create_tokens(BLOOD, 1)])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                tap_source: true,
                sacrifice_source: true,
                sorcery_timing: true,
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::Creature),
                    Modification::ModifyPt {
                        power: minus_twice_blood(),
                        toughness: minus_twice_blood(),
                    },
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Old Rutstein's mill: one token per kind of card the milled card is, so a
/// land creature makes a Treasure and an Insect.
fn rutstein_mill() -> Vec<Effect> {
    let milled = |predicate: CardPredicate, token: &'static str| Effect::If {
        condition: Condition::CardsThisWayMatch(predicate),
        then: vec![Effect::create_tokens(token, 1)],
        otherwise: vec![],
    };
    vec![
        Effect::MillCards {
            count: EffectValue::Fixed(1),
            target: None,
            player: None,
        },
        milled(CardPredicate::card_type(CardType::Land), "token.treasure"),
        milled(CardPredicate::creature(), "token.insect_1_1_g"),
        milled(
            CardPredicate::excluding(CardPredicate::creature())
                .and_not(CardPredicate::card_type(CardType::Land)),
            BLOOD,
        ),
    ]
}

fn old_rutstein() -> CardDefinition {
    let text_box = "When Old Rutstein enters and at the beginning of your upkeep, mill a card. If a land card is milled this way, create a Treasure token. If a creature card is milled this way, create a 1/1 green Insect creature token. If a noncreature, nonland card is milled this way, create a Blood token.";
    CardDefinition {
        key: "vow.old_rutstein",
        scryfall_id: "625b8023-2ef1-4b7b-9e48-4f774fee14e0",
        printed: PrintedCharacteristics {
            name: "Old Rutstein".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Peasant".into()],
            power: Some(1),
            toughness: Some(4),
            abilities: vec![
                Ability::enters(rutstein_mill()),
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                    intervening_if: None,
                    effects: rutstein_mill(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn blood_servitor() -> CardDefinition {
    let text_box = format!("When this creature enters, create a Blood token. {BLOOD_REMINDER}");
    CardDefinition {
        key: "vow.blood_servitor",
        scryfall_id: "87845cc2-bf5d-491d-bfa2-b33b034557a4",
        printed: PrintedCharacteristics {
            name: "Blood Servitor".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Construct".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::enters(vec![Effect::create_tokens(BLOOD, 1)])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ceremonial_knife() -> CardDefinition {
    let text_box = format!(
        "Equipped creature gets +1/+0 and has \"Whenever this creature deals combat damage, create a Blood token.\" {BLOOD_REMINDER}\nEquip {{2}} ({{2}}: Attach to target creature you control. Equip only as a sorcery.)"
    );
    CardDefinition {
        key: "vow.ceremonial_knife",
        scryfall_id: "9ccb4b1e-ef8f-4c5f-8b5b-6148455442f7",
        printed: PrintedCharacteristics {
            name: "Ceremonial Knife".into(),
            mana_cost: Some(ManaCost::parse("{1}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::pump(1, 0),
                    Modification::GrantTriggered(Box::new(Ability::Triggered {
                        condition: TriggerCondition::SourceDealsCombatDamage,
                        intervening_if: None,
                        effects: vec![Effect::create_tokens(BLOOD, 1)],
                    })),
                ],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn voldaren_estate() -> CardDefinition {
    let text_box = format!(
        "{{T}}: Add {{C}}.\n{{T}}, Pay 1 life: Add one mana of any color. Spend this mana only to cast a Vampire spell.\n{{5}}, {{T}}: Create a Blood token. This ability costs {{1}} less to activate for each Vampire you control. {BLOOD_REMINDER}"
    );
    let vampire_mana = Effect::mana_choice((0..5).map(|slot| {
        let mut amounts = [0; 6];
        amounts[slot] = 1;
        Mana::restricted_to(ManaRestriction::spell(["Vampire"]), amounts)
    }));
    CardDefinition {
        key: "vow.voldaren_estate",
        scryfall_id: "2577e5fd-903a-44ce-989a-d53d56511ad3",
        printed: PrintedCharacteristics {
            name: "Voldaren Estate".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("1"),
            }],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    tap_source: true,
                    life_cost: 1,
                    effects: vec![vampire_mana],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{5}"),
                    tap_source: true,
                    cost_reduction_per: Some(vampire()),
                    effects: vec![Effect::create_tokens(BLOOD, 1)],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn welcoming_vampire() -> CardDefinition {
    let text_box = "Flying\nWhenever one or more other creatures you control with power 2 or less enter, draw a card. This ability triggers only once each turn.";
    CardDefinition {
        key: "vow.welcoming_vampire",
        scryfall_id: "d8f69cea-823c-482b-a605-8138b3d950e6",
        printed: PrintedCharacteristics {
            name: "Welcoming Vampire".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::another_you_control(CardPredicate {
                            max_power: Some(2),
                            ..CardPredicate::creature()
                        }),
                    }),
                },
                intervening_if: None,
                effects: vec![Effect::DrawCards {
                    count: EffectValue::Fixed(1),
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Bloodsworn Squire's and Knight's "{1}{B}, Discard a card: This creature
/// gains indestructible until end of turn. Tap it." with `then` after.
fn bloodsworn_activation(then: Vec<Effect>) -> ActivatedAbilityDefinition {
    let mut effects = vec![
        Effect::until_end_of_turn(
            ObjectSelector::This,
            Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
        ),
        Effect::tap(ObjectSelector::This),
    ];
    effects.extend(then);
    ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{1}{B}"),
        discard_card: Some(Box::default()),
        effects,
        ..Default::default()
    }
}

fn bloodsworn_squire() -> CardDefinition {
    let text_box = "{1}{B}, Discard a card: This creature gains indestructible until end of turn. Tap it. Then if there are four or more creature cards in your graveyard, transform this creature. (Damage and effects that say \"destroy\" don't destroy it.)";
    let back_text = "Bloodsworn Knight's power and toughness are each equal to the number of creature cards in your graveyard.\n{1}{B}, Discard a card: This creature gains indestructible until end of turn. Tap it. (Damage and effects that say \"destroy\" don't destroy it.)";
    let creature_cards = LayerValue::count(LayerCount::Graveyard {
        who: Actor::You,
        predicate: CardPredicate::creature(),
    });
    CardDefinition {
        key: "vow.bloodsworn_squire",
        scryfall_id: "a7cbdd54-7685-4921-ab60-dc36e647a4c5",
        printed: PrintedCharacteristics {
            name: "Bloodsworn Squire".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into(), "Soldier".into()],
            power: Some(3),
            toughness: Some(3),
            activated_abilities: vec![bloodsworn_activation(vec![Effect::If {
                condition: Condition::GraveyardAtLeast {
                    count: 4,
                    predicate: CardPredicate::creature(),
                },
                then: vec![Effect::TransformSource],
                otherwise: vec![],
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Bloodsworn Knight".into(),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into(), "Knight".into()],
            color_override: Some(Colors::from_iter([Color::Black])),
            statics: vec![StaticAbility::cda(vec![Modification::SetBasePt {
                power: Some(creature_cards.clone()),
                toughness: Some(creature_cards),
            }])],
            activated_abilities: vec![bloodsworn_activation(vec![])],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn henrika_domnathi() -> CardDefinition {
    let text_box = "Flying\nAt the beginning of combat on your turn, choose one that hasn't been chosen —\n• Each player sacrifices a creature of their choice.\n• You draw a card and you lose 1 life.\n• Transform Henrika.";
    let back_text = "Flying, deathtouch, lifelink\n{1}{B}{B}: Each creature you control with flying, deathtouch, and/or lifelink gets +1/+0 until end of turn.";
    CardDefinition {
        key: "vow.henrika_domnathi",
        scryfall_id: "946ca338-5f43-4cff-bd93-1b28449c5fdc",
        printed: PrintedCharacteristics {
            name: "Henrika Domnathi".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Vampire".into()],
            power: Some(1),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                effects: vec![Effect::TriggerModes {
                    min: 0,
                    up_to: None,
                    unchosen: true,
                    modes: vec![
                        vec![Effect::EachPlayerSacrifices {
                            predicate: CardPredicate::creature(),
                            count: 1,
                        }],
                        vec![
                            Effect::DrawCards {
                                count: EffectValue::Fixed(1),
                            },
                            Effect::LoseLife {
                                player: PlayerSelector::You,
                                amount: EffectValue::Fixed(1),
                            },
                        ],
                        vec![Effect::TransformSource],
                    ],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Henrika, Infernal Seer".into(),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Vampire".into()],
            power: Some(3),
            toughness: Some(4),
            color_override: Some(Colors::from_iter([Color::Black])),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Deathtouch, Keyword::Lifelink]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{B}{B}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate {
                        any_of: vec![
                            with_keyword(Keyword::Flying),
                            with_keyword(Keyword::Deathtouch),
                            with_keyword(Keyword::Lifelink),
                        ],
                        ..CardPredicate::creature()
                    }),
                    Modification::pump(1, 0),
                )],
                ..Default::default()
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn innocent_traveler() -> CardDefinition {
    let text_box = "At the beginning of your upkeep, any opponent may sacrifice a creature of their choice. If no one does, transform this creature.";
    let back_text = "Flying\nThis creature gets +2/+0 as long as an opponent controls a Human.";
    CardDefinition {
        key: "vow.innocent_traveler",
        scryfall_id: "13a5e5fd-a67a-4c0e-97ae-923bdbc1be20",
        printed: PrintedCharacteristics {
            name: "Innocent Traveler".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into()],
            power: Some(1),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                effects: vec![
                    Effect::ForPlayer {
                        player: PlayerSelector::EachOpponent,
                        effects: vec![Effect::may_sacrifice(CardPredicate::creature(), false)],
                    },
                    Effect::If {
                        condition: Condition::Moved,
                        then: vec![],
                        otherwise: vec![Effect::TransformSource],
                    },
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Malicious Invader".into(),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(3),
            toughness: Some(3),
            color_override: Some(Colors::from_iter([Color::Black])),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::compare(
                    ObjectSelector::each(Scope::OpponentsControl, CardPredicate::subtype("Human"))
                        .count(),
                    CompareOp::Ge,
                    1,
                )),
                vec![Modification::pump(2, 0)],
            )],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn skulking_killer() -> CardDefinition {
    let text_box = "When this creature enters, target creature an opponent controls gets -2/-2 until end of turn if that opponent controls no other creatures.";
    // The game has two players, so "that opponent" is your opponent.
    let others = ObjectSelector::Each {
        of: Scope::OpponentsControl,
        predicate: CardPredicate::creature(),
        except: Some(Except::Target),
        max_mana_value: None,
        exact_mana_value: None,
    };
    CardDefinition {
        key: "vow.skulking_killer",
        scryfall_id: "497b94b9-c5d7-4e94-87c2-ca1342588d79",
        printed: PrintedCharacteristics {
            name: "Skulking Killer".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into(), "Assassin".into()],
            power: Some(4),
            toughness: Some(2),
            abilities: vec![Ability::enters(vec![Effect::If {
                condition: Condition::compare(others.count(), CompareOp::Eq, 0),
                then: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::CreatureOpponentControls),
                    Modification::pump(-2, -2),
                )],
                otherwise: vec![],
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn markov_retribution() -> CardDefinition {
    let text_box = "Choose one or both —\n• Creatures you control get +1/+0 until end of turn.\n• Target Vampire you control deals damage equal to its power to another target creature.";
    let anthem = Effect::until_end_of_turn(
        ObjectSelector::each_you_control(CardPredicate::creature()),
        Modification::pump(1, 0),
    );
    let your_vampire = TargetSpec::PermanentYouControl {
        predicate: CardPredicate::subtype("Vampire"),
    };
    let bite = vec![
        Effect::TargetClause {
            requirement: TargetRequirement::one(your_vampire.clone()),
            effects: vec![Effect::Remember {
                what: ObjectSelector::Target(your_vampire),
            }],
        },
        Effect::TargetClause {
            requirement: TargetRequirement {
                relation: Some(TargetRelation::DistinctFromEarlier),
                ..TargetRequirement::one(TargetSpec::Creature)
            },
            effects: vec![Effect::If {
                condition: Condition::compare(ObjectSelector::Remembered.count(), CompareOp::Ge, 1),
                then: vec![Effect::DealDamage {
                    amount: ObjectSelector::Remembered
                        .property(ObjectProperty::Power, Aggregate::Sum),
                    what: ObjectSelector::Target(TargetSpec::Creature),
                    by: Some(ObjectSelector::Remembered),
                }],
                otherwise: vec![],
            }],
        },
    ];
    let both = std::iter::once(anthem.clone())
        .chain(bite.clone())
        .collect();
    CardDefinition {
        key: "vow.markov_retribution",
        scryfall_id: "48d3840c-db27-4512-bfe3-92249094e5b4",
        printed: PrintedCharacteristics {
            name: "Markov Retribution".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::Modal {
                modes: vec![vec![anthem], bite, both],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn markov_purifier() -> CardDefinition {
    let text_box = "Lifelink\nAt the beginning of your end step, if you gained life this turn, you may pay {2}. If you do, draw a card.";
    CardDefinition {
        key: "vow.markov_purifier",
        scryfall_id: "bb95d34a-0b13-4533-9efc-08381c81e6cd",
        printed: PrintedCharacteristics {
            name: "Markov Purifier".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into(), "Cleric".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Lifelink]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: Some(Condition::this_turn_at_least(
                    PlayerSelector::You,
                    TurnCount::LifeGained,
                    1,
                )),
                effects: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::parse("{2}")),
                    if_paid: vec![Effect::DrawCards {
                        count: EffectValue::Fixed(1),
                    }],
                    if_declined: vec![],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn markov_waltzer() -> CardDefinition {
    let text_box = "Flying, haste\nAt the beginning of combat on your turn, up to two target creatures you control each get +1/+0 until end of turn.";
    CardDefinition {
        key: "vow.markov_waltzer",
        scryfall_id: "c2f45bc0-36ed-44ec-9bc8-31ea7c7fafdb",
        printed: PrintedCharacteristics {
            name: "Markov Waltzer".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(1),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Haste]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(2, TargetSpec::CreatureYouControl),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::Targets(TargetSpec::CreatureYouControl),
                        Modification::pump(1, 0),
                    )],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wedding_invitation() -> CardDefinition {
    let text_box = "When this artifact enters, draw a card.\n{T}, Sacrifice this artifact: Target creature can't be blocked this turn. If it's a Vampire, it also gains lifelink until end of turn.";
    let target = || ObjectSelector::Target(TargetSpec::Creature);
    CardDefinition {
        key: "vow.wedding_invitation",
        scryfall_id: "ddc22ff6-4081-47ce-bc8a-e063f5f4d044",
        printed: PrintedCharacteristics {
            name: "Wedding Invitation".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact]),
            abilities: vec![Ability::enters(vec![Effect::DrawCards {
                count: EffectValue::Fixed(1),
            }])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                tap_source: true,
                sacrifice_source: true,
                effects: vec![
                    Effect::until_end_of_turn(target(), Modification::CantBeBlocked),
                    Effect::If {
                        condition: Condition::TargetMatches(vampire()),
                        then: vec![Effect::until_end_of_turn(
                            target(),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Lifelink])),
                        )],
                        otherwise: vec![],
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
