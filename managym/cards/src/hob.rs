//! The Hobbit cards, expressed in the engine's shared rules vocabulary.
use managym_state::ability::TriggerProgram;
use managym_state::ability::{CastFrom, CastWindow, SpellTargetFilter, TurnCount};
use managym_state::card::{DamageRecipient, DamageSource, DamageTransform};
use managym_state::cost_modification::{CastOrigin, CostModification, CostSubject, CostTarget};
use managym_state::permission::{LeaveStack, PlayCost, PlayDuration, PlayTerms};
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, AttachHost, AttackSize, BoundController, CompareOp, Condition,
        DelayedEvent, DelayedExpiry, DelayedFrequency, Effect, EffectValue, Except, LibraryEnd,
        LinkedExile, Modes, ObjectClause, ObjectProperty, ObjectSelector, PaymentCost, Per,
        PlayerSelector, TargetRequirement, TargetSpec, TargetsTogether, TriggerCondition,
        TriggerSubject, TurnStep, Whose,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, ActivationZone, AdditionalCost,
        AdditionalTriggers, BlockRestriction, CardDefinition, CardType, CardTypes, EntryChoiceKind,
        EntryUnless, GiftKind, InheritedAbilitySource, InsetSpell, Keyword, Keywords, ManaAbility,
        PrintedCharacteristics, ReplacementEffect, Restriction, SacrificeCost, StaticAbility,
        StaticContinuous, StaticKeywordGrant, StaticRestriction, StaticScope, StaticTriggeredGrant,
    },
    effect::{CopyException, EffectDuration, Modification},
    mana::{Mana, ManaCost, ManaRestriction},
    payment::How,
    permanent::CounterKind,
    predicate::{CardPredicate, SourceRelation},
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        ori_keeper_of_songs(),
        bombur_gentle_dreamer(),
        oin_the_brave(),
        fili_the_pathfinder(),
        thorin_oakenshield(),
        balin_loremaster(),
        bifur_melodic_rider(),
        dain_lord_of_the_iron_hills(),
        smaug_wicked_worm(),
        woodland_weavemaster(),
        bolgs_company(),
        dwarven_mauler(),
        kili_the_resourceful(),
        elrond_moon_reader(),
        great_fierce_bee(),
        the_great_goblin(),
        desert_were_worm(),
        gollum_riddle_master(),
        key_to_the_side_door(),
        masters_councillors(),
        the_master_of_laketown(),
        gleaming_splendor(),
        belladonna_took(),
        lake_town_toymaker(),
        magnificent_end(),
        the_queen_of_dale(),
        lakeshore_apothecary(),
        the_lord_of_the_eagles(),
        uncover_the_moon_letters(),
        desolation_prowler(),
        dreaded_bat_cloud(),
        nighthowl_pursuer(),
        ravening_warg(),
        stir_up_trouble(),
        desolation_of_smaug(),
        smaug_the_magnificent(),
        dancing_from_dark_to_dawn(),
        nasty_little_rabbit(),
        wargling(),
        wilderland_scrounger(),
        bard_the_bowman(),
        the_chief_warg(),
        elvenkings_halls(),
        goblin_town(),
        iron_hills(),
        lake_town(),
        the_lonely_mountain(),
        mirkwood(),
        an_unexpected_party(),
        beorns_hospitality(),
        down_in_the_valley(),
        dwarven_mattock(),
        enchanted_rivers_grasp(),
        galion_elvenkings_butler(),
        gollum_the_abandoned(),
        great_ugly_looking_goblin(),
        gundabad_opportunist(),
        iron_hills_stalwart(),
        mirkwood_pathmaker(),
        moment_of_glory(),
        plunder_the_trollshaws(),
        snowslope_hunter(),
        the_notary_hobbits(),
        tidings_of_war(),
        dwalin_weaponmaster(),
        sting_bilbos_sword(),
        radagast_of_rhosgobel(),
        chief_wargs_company(),
        thranduils_company(),
        wizards_staff(),
        bilbo_luckwearer(),
        eagles_rescue(),
        thorin_mountain_king(),
        vow_to_erebor(),
        long_bodied_grey_dog(),
        celebrate_the_mountain_king(),
        dwarven_shortsword(),
        esgaroth_garrison(),
        iron_hills_blacksmith(),
        lake_town_lookout(),
        the_mountain_kings_return(),
        great_gilded_boat(),
        long_lake_nuisance(),
        roll_roll_roll_roll(),
        sound_the_trumpets(),
        gnashing_of_teeth(),
        the_sackville_bagginses(),
        the_misty_mountains_cold(),
        pinecone_strike(),
        ragged_short_spear(),
        stone_giant_of_high_pass(),
        bards_company(),
        mirkwood_nurturer(),
        patient_instructor(),
        silvan_reveler(),
        the_black_arrow(),
        dain_ironfoot(),
        the_eagles_are_coming(),
        gandalf_wandering_wizard(),
        gandalf_spark_starter(),
        most_decrepit_old_bird(),
        my_precious(),
        thranduil_sindarin_liege(),
        thranduil_the_elvenking(),
        supper_for_spiders(),
        bilbos_gambit(),
        inside_information(),
        thranduils_decree(),
        tom_bert_and_william(),
        laketown_mariners(),
        gollum_silent_slinker(),
        gloin_the_mighty(),
        the_arkenstone(),
        bilbo_baggins_burglar(),
        velvetwing_butterflies(),
        bofur_reliable_guardian(),
        beorn_the_fierce(),
        beorn_reluctant_host(),
        smaug_the_great_calamity(),
        bilbo_thief_in_the_night(),
        glamdring_foe_hammer(),
        gandalf_goblins_bane(),
        last_light_of_durins_day(),
        getaway_barrel(),
        through_the_forest_gate(),
        boughside_wanderers(),
        dains_company(),
        part_in_friendship(),
        riddles_in_the_dark(),
        old_thrush(),
        troop_of_ponies(),
        roads_go_ever_ever_on(),
        elven_passage(),
        hobbit_hole(),
        dwarven_provisioner(),
        eagle_of_the_great_shelf(),
        stone_by_sunlight(),
        thorins_last_stand(),
        confusticate_and_bebother(),
        elven_raft_steerer(),
        elvenkings_harper(),
        fateful_discovery(),
        mirkwood_meditator(),
        ravenhill_flock(),
        uneasy_partings(),
        bilbos_deadly_slice(),
        crude_bent_blade(),
        front_porch_sentries(),
        reverent_howl(),
        stony_voiced_goblins(),
        burn_burn_tree_and_fern(),
        dori_bearer_of_friends(),
        smaugs_fury(),
        attercop(),
        bejeweled_warg(),
        cantankerous_keepers(),
        gigantic_big_bear(),
        guardian_of_the_halls(),
        little_bear(),
        old_fat_spider(),
        ordinary_bear(),
        quarrel(),
        troll_negotiations(),
        warg_tactics(),
        duskwatch_hunter(),
        large_bear(),
        nori_teller_of_tales(),
        giants_boulder(),
        orcrist_goblin_cleaver(),
        thrors_map(),
        well_worn_spatula(),
        bard_king_of_dale(),
        along_the_crooked_way(),
        azog_morias_ruin(),
        down_down_to_goblin_town(),
        gathering_of_darkness(),
        rage_into_the_valley(),
        rhovanion_rampager(),
        bothersome_noisemaker(),
        goblin_town_flunkies(),
        misty_mountains_raider(),
        bolg_of_the_north(),
        fearsome_goblin_pair(),
        goblin_plate_mail(),
        old_fat_spider_cant_see_me(),
        head_of_the_hunt(),
    ]
}

fn beorn_the_fierce() -> CardDefinition {
    let text_box = "Trample\nOther Bears you control get +2/+2.\nAt the beginning of combat on your turn, put a trample counter on up to one target creature you control. It becomes a Bear in addition to its other types. Then if you control three or more Bears, draw two cards.";
    CardDefinition {
        key: "hob.beorn_the_fierce",
        scryfall_id: "367d5f8b-77ee-47f7-bc71-972d62c280a9",
        printed: PrintedCharacteristics {
            name: "Beorn the Fierce".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Bear".into(), "Shapeshifter".into(), "Warrior".into()],
            power: Some(6),
            toughness: Some(6),
            keywords: Keywords::of(&[Keyword::Trample]),
            statics: vec![StaticAbility::Continuous(StaticContinuous {
                scope: StaticScope::other_you_control(CardPredicate::subtype("Bear")),
                condition: None,
                characteristic_defining: false,
                modifications: vec![Modification::ModifyPt {
                    power: EffectValue::Fixed(2),
                    toughness: EffectValue::Fixed(2),
                }],
            })],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, TargetSpec::creature_you_control()),
                    effects: vec![
                        Effect::put_counters(
                            ObjectSelector::Target(TargetSpec::creature_you_control()),
                            CounterKind::Trample,
                            1,
                        ),
                        Effect::indefinitely(
                            ObjectSelector::Target(TargetSpec::creature_you_control()),
                            Modification::AddSubtypes(vec!["Bear".into()]),
                        ),
                        Effect::If {
                            condition: Condition::at_least(
                                ObjectSelector::each_you_control(CardPredicate::subtype("Bear"))
                                    .count(),
                                3,
                            ),
                            then: vec![Effect::draw_cards(EffectValue::Fixed(2))],
                            otherwise: vec![],
                        },
                    ],
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn smaug_the_great_calamity() -> CardDefinition {
    CardDefinition {
        key: "hob.smaug_the_great_calamity",
        scryfall_id: "419ca9e5-8413-4378-a4ef-eda5a1024218",
        printed: PrintedCharacteristics {
            name: "Smaug, the Great Calamity".into(),
            mana_cost: Some(ManaCost::parse("{5}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Dragon".into()],
            power: Some(5),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Flying]),
            text_box: "Flying".into(),
            inset: Some(InsetSpell::Adventure(
                PrintedCharacteristics {
                    name: "Spew Flame".into(),
                    mana_cost: Some(ManaCost::parse("{4}{R}")),
                    types: CardTypes::new([CardType::Sorcery]),
                    subtypes: vec!["Adventure".into()],
                    spell_effects: vec![Effect::deal_damage(
                        5,
                        ObjectSelector::Target(TargetSpec::creature()),
                    )],
                    text_box: "Spew Flame deals 5 damage to target creature.".into(),
                    ..Default::default()
                }
                .into(),
            )),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bilbo_thief_in_the_night() -> CardDefinition {
    use managym_state::ability::{Per, TriggerSubject};
    CardDefinition {
        key: "hob.bilbo_thief_in_the_night",
        scryfall_id: "484c7f83-8339-4ae1-8350-68ce1f7d05a3",
        printed: PrintedCharacteristics {
            name: "Bilbo, Thief in the Night".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Halfling".into(), "Rogue".into()],
            power: Some(2), toughness: Some(2),
            statics: vec![CostModification::reduce(
                CostSubject::Spells {
                    predicate: CardPredicate::default(),
                    origin: CastOrigin::OutsideHand,
                },
                1,
            ).into()],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::MayCast(CastWindow {
                    predicate: CardPredicate {card_types_any: vec![CardType::Artifact, CardType::Instant, CardType::Sorcery], ..Default::default()},
                    leave_stack: LeaveStack::ExileInsteadOfGraveyard,
                    ..CastWindow::new(CastFrom::Graveyard)
                })].into()
            }],
            text_box: "Spells you cast from anywhere other than your hand cost {1} less to cast.\nWhenever Bilbo attacks, you may cast an artifact, instant, or sorcery spell from your graveyard. If an instant or sorcery spell cast this way would be put into your graveyard, exile it instead.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bofur_reliable_guardian() -> CardDefinition {
    let rules_text = "Target artifact or creature you control gains hexproof and indestructible until end of turn. (Then exile this card. You may cast the creature later from exile.)";
    let inset = PrintedCharacteristics {
        name: "Concerted Care".into(),
        mana_cost: Some(ManaCost::parse("{1}{W}")),
        types: CardTypes::new([CardType::Instant]),
        subtypes: vec!["Adventure".into()],
        spell_effects: vec![Effect::until_end_of_turn(
            ObjectSelector::Target(TargetSpec::permanent_you_control(CardPredicate {
                card_types_any: vec![CardType::Artifact, CardType::Creature],
                ..Default::default()
            })),
            Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible, Keyword::Hexproof])),
        )],
        text_box: rules_text.into(),
        ..Default::default()
    };
    CardDefinition {
        key: "hob.bofur_reliable_guardian",
        scryfall_id: "6b8e6435-7de4-41d5-bc7d-8e24c11897d0",
        printed: PrintedCharacteristics {
            name: "Bofur, Reliable Guardian".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Dwarf".into(), "Scout".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Lifelink]),
            inset: Some(InsetSpell::Adventure(inset.into())),
            text_box: "Lifelink".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn velvetwing_butterflies() -> CardDefinition {
    let rules_text = "Tap one or two target creatures. (Then exile this card. You may cast the creature later from exile.)";
    let inset = PrintedCharacteristics {
        name: "Gaze in Wonder".into(),
        mana_cost: Some(ManaCost::parse("{1}{W}")),
        types: CardTypes::new([CardType::Instant]),
        subtypes: vec!["Adventure".into()],
        spell_effects: vec![Effect::TargetClause {
            requirement: TargetRequirement {
                min: 1,
                ..TargetRequirement::up_to(2, TargetSpec::creature())
            },
            effects: vec![Effect::tap(ObjectSelector::Targets(TargetSpec::creature()))],
        }],
        text_box: rules_text.into(),
        ..Default::default()
    };
    CardDefinition {
        key: "hob.velvetwing_butterflies",
        scryfall_id: "5cc0f994-5048-4898-926e-b56cbc97e0ca",
        printed: PrintedCharacteristics {
            name: "Velvetwing Butterflies".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Insect".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying]),
            inset: Some(InsetSpell::Adventure(inset.into())),
            text_box: "Flying".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dwalin_weaponmaster() -> CardDefinition {
    let text_box = "First strike\nWhenever Dwalin enters or attacks, put a hone counter on each Equipment you control. (Each hone counter on an Equipment grants +1/+0 to equipped creature.)";
    hob_creature(
        "hob.dwalin_weaponmaster",
        "196d9287-a37d-4b27-a83b-a5489a54f081",
        "Dwalin, Weaponmaster",
        "{1}{R/W}",
        &["Dwarf", "Warrior"],
        (2, 1),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            keywords: Keywords::of(&[Keyword::FirstStrike]),
            abilities: enters_or_attacks(vec![Effect::put_counters(
                ObjectSelector::each_you_control(equipment()),
                CounterKind::Hone,
                1,
            )]),
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn sting_bilbos_sword() -> CardDefinition {
    let text_box = "Flash\nWhen Sting enters, put a hone counter on Sting for each creature target opponent controls. Attach Sting to up to one target creature you control. (Each hone counter on an Equipment grants +1/+0 to equipped creature.)\nEquip {3}";
    let yours = TargetSpec::creature_you_control();
    hob_artifact(
        "hob.sting_bilbos_sword",
        "d6a8d698-c454-42c4-ad4e-9a7625d5569f",
        "Sting, Bilbo's Sword",
        "{2}",
        (&["Legendary"], &["Equipment"]),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash]),
            // Each target is its own clause, so either can become illegal
            // without stopping the other (CR 608.2b).
            abilities: vec![Ability::enters(vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::opponent()),
                    effects: vec![Effect::PutCounters {
                        on: ObjectSelector::This,
                        kind: CounterKind::Hone,
                        amount: ObjectSelector::each_controlled_by(
                            BoundController::TargetPlayer,
                            CardPredicate::creature(),
                        )
                        .count(),
                    }],
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, yours.clone()),
                    effects: vec![Effect::attach(ObjectSelector::Target(yours))],
                },
            ])],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{3}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn radagast_of_rhosgobel() -> CardDefinition {
    let text_box = "The first creature spell you cast each turn costs {2} less to cast and can be cast as though it had flash.";
    // Casts this turn include those before Radagast entered; the spell
    // being cast is recorded only after its timing and cost are locked in
    // (CR 601.2a, 601.2f, 601.2i).
    let first = Condition::not(Condition::CastThisTurn(CardPredicate::creature()));
    hob_creature(
        "hob.radagast_of_rhosgobel",
        "5741bbad-a6e4-45e0-b827-73f48c9975bf",
        "Radagast of Rhosgobel",
        "{2}{G}{G}",
        &["Avatar", "Wizard"],
        (2, 5),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            statics: vec![
                CostModification::reduce(
                    CostSubject::spells(CardPredicate::creature()),
                    EffectValue::Fixed(2),
                )
                .when(first.clone())
                .into(),
                StaticAbility::CastSpellsAsThoughFlash {
                    predicate: CardPredicate::creature(),
                    condition: Some(first),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn chief_wargs_company() -> CardDefinition {
    let text_box = "Trample\nThis creature can't attack unless you control two or more other Wolves.\nAt the beginning of your upkeep, create a 2/2 green Wolf creature token.";
    hob_creature(
        "hob.chief_wargs_company",
        "bbc634af-63d2-444a-8123-85f16fe3e364",
        "Chief Warg's Company",
        "{1}{B}{G}",
        &["Wolf"],
        (5, 3),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::This,
                kind: Restriction::CantAttack,
                unless: Some(Condition::at_least(
                    ObjectSelector::each_other_you_control(CardPredicate::subtype("Wolf")).count(),
                    2,
                )),
            })],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                program: vec![Effect::create_tokens("token.wolf_2_2_g", 1)].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn thranduils_company() -> CardDefinition {
    let text_box = "As long as you control another Elf, you may play an additional land on each of your turns.\nLandfall — Whenever a land you control enters, put two +1/+1 counters on target creature you control. It gains vigilance until end of turn.";
    let yours = TargetSpec::creature_you_control();
    hob_creature(
        "hob.thranduils_company",
        "abdb9d4e-e6ca-409b-b589-0cf71724340b",
        "Thranduil's Company",
        "{2}{G}{U}",
        &["Elf", "Soldier"],
        (3, 4),
        PrintedCharacteristics {
            statics: vec![StaticAbility::PlayerHas {
                who: Actor::You,
                modification: Box::new(Modification::AdditionalLandPlay),
                condition: Some(Condition::at_least(
                    ObjectSelector::each_other_you_control(CardPredicate::subtype("Elf")).count(),
                    1,
                )),
            }],
            abilities: vec![landfall(vec![
                Effect::put_counters(
                    ObjectSelector::Target(yours.clone()),
                    CounterKind::PlusOnePlusOne,
                    2,
                ),
                Effect::until_end_of_turn(
                    ObjectSelector::Target(yours),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Vigilance])),
                ),
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn wizards_staff() -> CardDefinition {
    let text_box = "Equipped creature has prowess. (Whenever its controller casts a noncreature spell, that creature gets +1/+1 until end of turn.)\nIf a triggered ability of equipped creature triggers, that ability triggers an additional time.\nEquip Wizard {1}\nEquip {3}";
    let wizard = TargetSpec::permanent_you_control(CardPredicate {
        card_type: Some(CardType::Creature),
        ..CardPredicate::subtype("Wizard")
    });
    hob_artifact(
        "hob.wizards_staff",
        "0de529a7-bdc5-4581-a169-1ad123bc099a",
        "Wizard's Staff",
        "{1}{U}",
        (&[], &["Equipment"]),
        PrintedCharacteristics {
            statics: vec![
                StaticAbility::TriggeredGrant(StaticTriggeredGrant {
                    scope: StaticScope::Attached,
                    ability: Box::new(Ability::prowess()),
                }),
                StaticAbility::TriggersAdditionalTime(AdditionalTriggers::of(
                    StaticScope::Attached,
                )),
            ],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    effects: vec![Effect::attach(ObjectSelector::Target(wizard))],
                    ..ActivatedAbilityDefinition::equip(ManaCost::parse("{1}"))
                },
                ActivatedAbilityDefinition::equip(ManaCost::parse("{3}")),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn bilbo_luckwearer() -> CardDefinition {
    let rules_text = "Exchange control of two target nonland permanents that share a card type. (Then exile this card. You may cast the creature later from exile.)";
    let pair = TargetSpec::permanent(CardPredicate::nonland());
    let inset = PrintedCharacteristics {
        name: "Burglar's Plot".into(),
        mana_cost: Some(ManaCost::parse("{4}{U}")),
        types: CardTypes::new([CardType::Sorcery]),
        subtypes: vec!["Adventure".into()],
        spell_effects: vec![Effect::TargetClause {
            requirement: TargetRequirement {
                together: Some(TargetsTogether::ShareCardType),
                min: 2,
                max: 2,
                ..TargetRequirement::one(pair.clone())
            },
            effects: vec![Effect::ExchangeControl {
                what: ObjectSelector::Targets(pair),
            }],
        }],
        text_box: rules_text.into(),
        ..Default::default()
    };
    hob_creature(
        "hob.bilbo_luckwearer",
        "8bff0aa6-16d9-4c83-b598-ef00a3b33d2c",
        "Bilbo, Luckwearer",
        "{1}{U}",
        &["Halfling", "Rogue"],
        (1, 1),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            statics: vec![StaticAbility::restriction(StaticScope::This, Restriction::CantBeBlocked)],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::This,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::draw_cards(1.into()), Effect::discard()].into(),
            }],
            inset: Some(InsetSpell::Adventure(inset.into())),
            text_box: "Bilbo can't be blocked.\nWhenever Bilbo deals combat damage to a player, draw a card, then discard a card.".into(),
            ..Default::default()
        },
    )
}

fn eagles_rescue() -> CardDefinition {
    let text_box = "Enchant creature\nEnchanted creature gets +2/+2 and has flying.\n{2}{W/U}{W/U}: Return this card from your graveyard to the battlefield attached to target creature you control with power 1 or less. Activate only as a sorcery.";
    let small = TargetSpec::permanent_you_control(CardPredicate {
        max_power: Some(1),
        ..CardPredicate::creature()
    });
    hob_card(
        "hob.eagles_rescue",
        "12c8f2cc-ac9d-4cf6-9025-efe366b4e07f",
        "Eagle's Rescue",
        "{2}{W/U}{W/U}",
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(TargetSpec::creature())],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::pump(2, 2),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                ],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{2}{W/U}{W/U}"),
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::Move {
                    entry_modifications: Vec::new(),
                    what: ObjectSelector::This,
                    to: ZoneType::Battlefield,
                    tapped: false,
                    attacking: false,
                    transformed: false,
                    under: None,
                    with_counter: None,
                    linked: None,
                    attacking_player: None,
                    attach_to: Some(AttachHost::Permanent(Box::new(ObjectSelector::Target(
                        small,
                    )))),
                    library_end: None,
                    face_down: false,
                    unrevealed: false,
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn equipment() -> CardPredicate {
    CardPredicate::subtype("Equipment")
}

fn thorin_mountain_king() -> CardDefinition {
    let text_box = "Trample\nWhen Thorin enters, attach any number of target Equipment you control to target creature you control. When one or more Equipment become attached to that creature this way, that creature deals damage equal to its power to up to one target creature.";
    let victim = TargetSpec::creature();
    hob_creature(
        "hob.thorin_mountain_king",
        "117347af-0dd7-4350-901d-8c8a81387e22",
        "Thorin, Mountain-king",
        "{3}{R}",
        &["Dwarf", "Noble"],
        (3, 4),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::enters(vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::up_to(
                        TargetRequirement::ANY_NUMBER,
                        TargetSpec::permanent_you_control(equipment()),
                    ),
                    effects: Vec::new(),
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature_you_control()),
                    effects: vec![
                        Effect::Attach {
                            attachment: ObjectSelector::ClauseTarget(0),
                            what: ObjectSelector::ClauseTarget(1),
                            optional: false,
                        },
                        // CR 603.12: one reflexive trigger, only when an
                        // Equipment actually became attached (CR 701.3b).
                        Effect::if_you_do(vec![
                            Effect::Remember {
                                what: ObjectSelector::ClauseTarget(1),
                            },
                            Effect::WhenYouDo {
                                x: None,
                                program: vec![Effect::TargetClause {
                                    requirement: TargetRequirement::up_to(1, victim.clone()),
                                    effects: vec![Effect::DealDamage {
                                        amount: ObjectSelector::Remembered
                                            .property(ObjectProperty::Power, Aggregate::Sum),
                                        what: ObjectSelector::Target(victim),
                                        by: Some(ObjectSelector::Remembered),
                                    }],
                                }]
                                .into(),
                            },
                        ]),
                    ],
                },
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn vow_to_erebor() -> CardDefinition {
    let text_box = "Untap target creature you control. It gets +2/+2 until end of turn. If it's a Dwarf, you may attach an Equipment you control to it.";
    let yours = TargetSpec::creature_you_control();
    hob_instant(
        "hob.vow_to_erebor",
        "8d4f3eb5-fedf-45d6-8bd8-aacbe0ce33b2",
        "Vow to Erebor",
        "{1}{W}",
        text_box,
        vec![
            Effect::untap(ObjectSelector::Target(yours.clone())),
            Effect::until_end_of_turn(
                ObjectSelector::Target(yours.clone()),
                Modification::pump(2, 2),
            ),
            Effect::If {
                condition: Condition::target_matches(CardPredicate::subtype("Dwarf")),
                then: vec![Effect::Attach {
                    attachment: ObjectSelector::chosen(equipment()),
                    what: ObjectSelector::Target(yours),
                    optional: true,
                }],
                otherwise: Vec::new(),
            },
        ],
    )
}

fn bilbo_baggins_burglar() -> CardDefinition {
    let rules_text = "Scry 2. (Then exile this card. You may cast the creature later from exile.)";
    let inset = PrintedCharacteristics {
        name: "Take a Glance".into(),
        mana_cost: Some(ManaCost::parse("{U}")),
        types: CardTypes::new([CardType::Sorcery]),
        subtypes: vec!["Adventure".into()],
        spell_effects: vec![Effect::Scry { count: 2 }],
        text_box: rules_text.into(),
        ..Default::default()
    };
    CardDefinition {
        key: "hob.bilbo_baggins_burglar",
        scryfall_id: "6a109b3e-9f5b-4625-abb7-6b992c10530b",
        printed: PrintedCharacteristics {
            name: "Bilbo Baggins, Burglar".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Halfling".into(), "Rogue".into()],
            power: Some(2),
            toughness: Some(1),
            abilities: vec![Ability::enters(vec![Effect::draw_cards(
                EffectValue::Fixed(1),
            )])],
            inset: Some(InsetSpell::Adventure(inset.into())),
            text_box: "When Bilbo Baggins enters, draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn laketown_mariners() -> CardDefinition {
    let front_text="Vigilance\nWard {2} (Whenever this creature becomes the target of a spell or ability an opponent controls, counter it unless that player pays {2}.)";
    let spell_text="Exile two target creatures and/or lands you control, then return them to the battlefield under their owner's control.";
    let controlled = TargetSpec::permanent_you_control(CardPredicate {
        card_types_any: vec![CardType::Creature, CardType::Land],
        ..Default::default()
    });
    let inset = PrintedCharacteristics {
        name: "Gone Fishing".into(),
        mana_cost: Some(ManaCost::parse("{3}{U}")),
        types: CardTypes::new([CardType::Instant]),
        subtypes: vec!["Adventure".into()],
        text_box: spell_text.into(),
        spell_effects: vec![Effect::TargetClause {
            requirement: TargetRequirement {
                min: 2,
                ..TargetRequirement::up_to(2, controlled.clone())
            },
            effects: vec![
                Effect::exile(ObjectSelector::Targets(controlled)),
                Effect::Move {
                    unrevealed: false,
                    face_down: false,
                    what: ObjectSelector::Moved,
                    to: ZoneType::Battlefield,
                    library_end: None,
                    tapped: false,
                    transformed: false,
                    attacking: false,
                    under: Some(PlayerSelector::Owner),
                    with_counter: None,
                    entry_modifications: Vec::new(),
                    linked: None,
                    attacking_player: None,
                    attach_to: None,
                },
            ],
        }],
        ..Default::default()
    };
    CardDefinition {
        key: "hob.laketown_mariners",
        scryfall_id: "4202a678-a5f4-47f9-9c18-e88ab9ad20a4",
        printed: PrintedCharacteristics {
            name: "Lake-town Mariners".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Citizen".into()],
            power: Some(6),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            text_box: front_text.into(),
            statics: vec![StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse(
                "{2}",
            )))],
            inset: Some(InsetSpell::Adventure(inset.into())),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gollum_silent_slinker() -> CardDefinition {
    let front_text = "Menace (This creature can't be blocked except by two or more creatures.)";
    let spell_text="Put a +1/+1 counter on up to one target creature. Target player gains 2 life. (Then exile this card. You may cast the creature later from exile.)";

    let inset = PrintedCharacteristics {
        name: "Meager Meal".into(),
        mana_cost: Some(ManaCost::parse("{B}")),
        types: CardTypes::new([CardType::Sorcery]),
        subtypes: vec!["Adventure".into()],
        text_box: spell_text.into(),
        spell_effects: vec![
            Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, TargetSpec::creature()),
                effects: vec![Effect::put_counters(
                    ObjectSelector::Target(TargetSpec::creature()),
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            },
            Effect::TargetClause {
                requirement: TargetRequirement::one(TargetSpec::player()),
                effects: vec![Effect::ForPlayer {
                    player: PlayerSelector::Target(Box::new(TargetSpec::player())),
                    effects: vec![Effect::gain_life(2)],
                }],
            },
        ],
        ..Default::default()
    };
    CardDefinition {
        key: "hob.gollum_silent_slinker",
        scryfall_id: "6cfaa182-3fec-4907-8814-b4d29c33cec3",
        printed: PrintedCharacteristics {
            name: "Gollum, Silent Slinker".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Halfling".into(), "Horror".into()],
            power: Some(4),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Menace]),
            text_box: front_text.into(),
            inset: Some(InsetSpell::Adventure(inset.into())),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gloin_the_mighty() -> CardDefinition {
    let front_text = "At the beginning of your first main phase, add {R}{R}.";
    let spell_text="Easy Pickings deals 1 damage to each creature your opponents control. (Then exile this card. You may cast the creature later from exile.)";

    let inset = PrintedCharacteristics {
        name: "Easy Pickings".into(),
        mana_cost: Some(ManaCost::parse("{2}{R}")),
        types: CardTypes::new([CardType::Sorcery]),
        subtypes: vec!["Adventure".into()],
        text_box: spell_text.into(),
        spell_effects: vec![Effect::deal_damage(
            1,
            ObjectSelector::each(ObjectClause::creature_opponent_controls()),
        )],
        ..Default::default()
    };
    CardDefinition {
        key: "hob.gloin_the_mighty",
        scryfall_id: "5793b8eb-2fc5-454d-8fa2-20346fef167a",
        printed: PrintedCharacteristics {
            name: "Glóin the Mighty".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Dwarf".into(), "Warrior".into()],
            power: Some(4),
            toughness: Some(3),
            text_box: front_text.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::FirstMain, Actor::You),
                intervening_if: None,
                program: vec![Effect::add_mana(Mana::parse("RR"))].into(),
            }],
            inset: Some(InsetSpell::Adventure(inset.into())),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_arkenstone() -> CardDefinition {
    let front_text =
        "Creatures you control get +1/+1.\nAt the beginning of your end step, draw a card.";
    let spell_text="Search your library for a legendary creature card, reveal it, put it into your hand, then shuffle. (Then exile this card. You may cast the artifact later from exile.)";

    let inset = PrintedCharacteristics {
        name: "Seek the Heart".into(),
        mana_cost: Some(ManaCost::parse("{2}{W}")),
        types: CardTypes::new([CardType::Sorcery]),
        subtypes: vec!["Adventure".into()],
        text_box: spell_text.into(),
        spell_effects: vec![Effect::search_library(
            CardPredicate {
                supertype: Some("Legendary".into()),
                ..CardPredicate::creature()
            },
            EffectValue::Fixed(1),
            vec![Effect::return_to_hand(ObjectSelector::Selected)],
        )],
        ..Default::default()
    };
    CardDefinition {
        key: "hob.the_arkenstone",
        scryfall_id: "a56a88ba-fcfa-4b56-bdae-a080b297b871",
        printed: PrintedCharacteristics {
            name: "The Arkenstone".into(),
            mana_cost: Some(ManaCost::parse("{5}")),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            text_box: front_text.into(),
            statics: vec![StaticAbility::Continuous(StaticContinuous {
                scope: StaticScope::you_control(CardPredicate::creature()),
                condition: None,
                characteristic_defining: false,
                modifications: vec![Modification::ModifyPt {
                    power: EffectValue::Fixed(1),
                    toughness: EffectValue::Fixed(1),
                }],
            })],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: None,
                program: vec![Effect::draw_cards(EffectValue::Fixed(1))].into(),
            }],
            inset: Some(InsetSpell::Adventure(inset.into())),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn beorn_reluctant_host() -> CardDefinition {
    let till_and_tend = PrintedCharacteristics {
        name: "Till and Tend".into(),
        mana_cost: Some(ManaCost::parse("{1}{G}")),
        types: CardTypes::new([CardType::Sorcery]),
        subtypes: vec!["Adventure".into()],
        text_box: "You may play an additional land this turn. (Then exile this card. You may cast the creature later from exile.)".into(),
        spell_effects: vec![Effect::until_end_of_turn(ObjectSelector::You, Modification::AdditionalLandPlay)],
        ..Default::default()
    };
    CardDefinition {
        key: "hob.beorn_reluctant_host",
        scryfall_id: "804589b7-3ef9-473d-97cc-c61a2d41f70d",
        printed: PrintedCharacteristics {
            name: "Beorn, Reluctant Host".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Bear".into(), "Shapeshifter".into()],
            keywords: Keywords::of(&[Keyword::Trample]),
            power: Some(5),
            toughness: Some(5),
            text_box: "Trample".into(),
            inset: Some(InsetSpell::Adventure(till_and_tend.into())),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Keep the mill result bound while the caster chooses from those cards.
fn mill_then_recover(count: i32, predicate: CardPredicate, min: usize, max: i32) -> Vec<Effect> {
    vec![
        Effect::MillCards {
            count: EffectValue::Fixed(count),
            target: None,
            player: None,
        },
        Effect::select_cards(
            ObjectSelector::CardsThisWay,
            predicate,
            min,
            EffectValue::Fixed(max),
            vec![Effect::return_to_hand(ObjectSelector::Selected)],
            vec![],
        ),
    ]
}

fn most_decrepit_old_bird() -> CardDefinition {
    let text = "Flying\nThreshold — This creature gets +1/+1 as long as there are seven or more cards in your graveyard.";
    let adventure_text =
        "Mill four cards, then put an instant or sorcery card from among them into your hand.";
    let inset = PrintedCharacteristics {
        name: "Speak Secrets".into(),
        mana_cost: Some(ManaCost::parse("{1}{U}")),
        types: CardTypes::new([CardType::Sorcery]),
        subtypes: vec!["Adventure".into()],
        spell_effects: mill_then_recover(
            4,
            CardPredicate {
                card_types_any: vec![CardType::Instant, CardType::Sorcery],
                ..Default::default()
            },
            1,
            1,
        ),
        text_box: adventure_text.into(),
        ..Default::default()
    };
    CardDefinition {
        key: "hob.most_decrepit_old_bird",
        scryfall_id: "2d838feb-89f2-4cdb-a5ab-ec880f28d873",
        printed: PrintedCharacteristics {
            name: "Most Decrepit Old Bird".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Bird".into()],
            power: Some(1),
            toughness: Some(1),
            text_box: text.into(),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::Continuous(StaticContinuous {
                scope: StaticScope::This,
                condition: Some(Condition::at_least(
                    ObjectSelector::graveyard(Actor::You, CardPredicate::default()).count(),
                    7,
                )),
                characteristic_defining: false,
                modifications: vec![Modification::ModifyPt {
                    power: EffectValue::Fixed(1),
                    toughness: EffectValue::Fixed(1),
                }],
            })],
            inset: Some(InsetSpell::Adventure(inset.into())),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn thranduil_sindarin_liege() -> CardDefinition {
    let text = "Other Elves you control get +1/+1.\nLandfall — Whenever a land you control enters, create a 1/1 green Elf creature token.";
    let adventure_text = "Mill four cards, then put up to two land cards from among them into your hand. (Then exile this card. You may cast the creature later from exile.)";
    let inset = PrintedCharacteristics {
        name: "Silvan Rally".into(),
        mana_cost: Some(ManaCost::parse("{1}{G/U}{G/U}")),
        types: CardTypes::new([CardType::Sorcery]),
        subtypes: vec!["Adventure".into()],
        spell_effects: mill_then_recover(
            4,
            CardPredicate {
                card_type: Some(CardType::Land),
                ..Default::default()
            },
            0,
            2,
        ),
        text_box: adventure_text.into(),
        ..Default::default()
    };
    CardDefinition {
        key: "hob.thranduil_sindarin_liege",
        scryfall_id: "481870ee-d1f7-421b-86e1-570ea933bbbc",
        printed: PrintedCharacteristics {
            name: "Thranduil, Sindarin Liege".into(),
            mana_cost: Some(ManaCost::parse("{2}{G/U}{G/U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Noble".into()],
            supertypes: vec!["Legendary".into()],
            power: Some(2),
            toughness: Some(3),
            text_box: text.into(),
            statics: vec![StaticAbility::Continuous(StaticContinuous {
                scope: StaticScope::other_you_control(CardPredicate::subtype("Elf")),
                condition: None,
                characteristic_defining: false,
                modifications: vec![Modification::ModifyPt {
                    power: EffectValue::Fixed(1),
                    toughness: EffectValue::Fixed(1),
                }],
            })],
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate {
                    card_type: Some(CardType::Land),
                    ..Default::default()
                }),
                vec![Effect::create_tokens("token.elf", 1)],
            )],
            inset: Some(InsetSpell::Adventure(inset.into())),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn thranduil_the_elvenking() -> CardDefinition {
    let text_box = "Thranduil has all activated abilities of all Elf cards in your graveyard.\nWhenever another legendary Elf you control enters, draw two cards, then discard a card.";
    hob_creature(
        "hob.thranduil_the_elvenking",
        "fe2fe8fa-3b99-44c1-bab9-922e5c864952",
        "Thranduil, the Elvenking",
        "{2}{B}{G}{U}",
        &["Elf", "Noble"],
        (5, 6),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            text_box: text_box.into(),
            statics: vec![StaticAbility::HasActivatedAbilitiesOf {
                source: InheritedAbilitySource::Graveyard(Actor::You),
                predicate: CardPredicate::subtype("Elf"),
            }],
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(CardPredicate {
                    supertype: Some("legendary".into()),
                    ..CardPredicate::subtype("Elf")
                }),
                vec![Effect::draw_cards(2.into()), Effect::discard()],
            )],
            ..Default::default()
        },
    )
}

fn bilbos_gambit() -> CardDefinition {
    let text_box = "Gift a Treasure (You may promise an opponent a gift as you cast this spell. If you do, they create a Treasure token before its other effects. It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")\nReturn target spell to its owner's hand. If the gift was promised, players can't cast spells this turn.";
    hob_card(
        "hob.bilbos_gambit",
        "45ad01f0-cda8-4931-82bb-cb4949e56ae9",
        "Bilbo's Gambit",
        "{1}{W}",
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Instant]),
            additional_costs: vec![AdditionalCost::Gift(GiftKind::Treasure)],
            targeting: vec![TargetRequirement::one(TargetSpec::spell())],
            spell_effects: vec![
                Effect::return_to_hand(ObjectSelector::Target(TargetSpec::spell())),
                Effect::If {
                    condition: Condition::Kicked,
                    then: vec![Effect::ForPlayer {
                        player: PlayerSelector::EachPlayer,
                        effects: vec![Effect::ApplyContinuous {
                            affected: ObjectSelector::You,
                            modification: Modification::CantCast(Box::default()),
                            duration: EffectDuration::EndOfTurn,
                        }],
                    }],
                    otherwise: Vec::new(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn inside_information() -> CardDefinition {
    let text_box = "Exile the top X cards of target opponent's library. You may play those cards this turn. If you cast a spell this way, pay life equal to its mana value rather than pay its mana cost.";
    hob_card(
        "hob.inside_information",
        "9763bd56-fa4b-4907-ad15-c3f040c5fc0a",
        "Inside Information",
        "{X}{B}{B}",
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Sorcery]),
            targeting: vec![TargetRequirement::one(TargetSpec::opponent())],
            spell_effects: vec![
                Effect::ForPlayer {
                    player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                    effects: vec![Effect::exile(ObjectSelector::LibraryTop(Box::new(
                        EffectValue::X,
                    )))],
                },
                Effect::GrantPlay {
                    what: ObjectSelector::Moved,
                    until: PlayDuration::ThisTurn,
                    terms: Box::new(PlayTerms {
                        play_lands: true,
                        cost: PlayCost::PayLifeManaValue,
                        ..PlayTerms::default()
                    }),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn thranduils_decree() -> CardDefinition {
    let text_box = "Counter target spell. If a permanent spell is countered this way, exile it instead of putting it into its owner's graveyard. You may cast that card without paying its mana cost for as long as it remains exiled.";
    hob_instant(
        "hob.thranduils_decree",
        "e4ded4c1-0e3e-47c5-8fdc-e7c187f68b12",
        "Thranduil's Decree",
        "{4}{U}{U}",
        text_box,
        vec![
            Effect::Counter {
                what: ObjectSelector::Target(TargetSpec::spell()),
                exile_if: Some(CardPredicate::permanent()),
            },
            Effect::GrantPlay {
                what: ObjectSelector::Moved,
                until: PlayDuration::WhileInZone,
                terms: Box::new(PlayTerms {
                    cost: PlayCost::WithoutPayingManaCost,
                    ..PlayTerms::default()
                }),
            },
        ],
    )
}

fn supper_for_spiders() -> CardDefinition {
    let text_box = "Put onto the battlefield under your control all creature cards in your opponents' graveyards that were put there from the battlefield this turn. They are Food artifacts with \"{2}, {T}, Sacrifice this artifact: You gain 3 life.\" (They lose all other types and subtypes.)";
    let food = ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{2}"),
        costs: vec![
            PaymentCost::source(How::Tapped),
            PaymentCost::source(How::Sacrificed),
        ],
        effects: vec![Effect::gain_life(3)],
        ..Default::default()
    };
    hob_instant(
        "hob.supper_for_spiders",
        "5b25e454-06bb-43ca-9a9f-57164f7a70c4",
        "Supper for Spiders",
        "{1}{B}",
        text_box,
        vec![Effect::Move {
            unrevealed: false,
            face_down: false,
            library_end: None,
            what: ObjectSelector::graveyard(
                Actor::Opponent,
                CardPredicate {
                    from_battlefield_this_turn: true,
                    ..CardPredicate::creature()
                },
            ),
            to: ZoneType::Battlefield,
            tapped: false,
            transformed: false,
            attacking: false,
            under: Some(PlayerSelector::You),
            with_counter: None,
            entry_modifications: vec![
                Modification::SetTypes {
                    types: vec![CardType::Artifact],
                    subtypes: vec!["Food".into()],
                },
                Modification::GrantActivated(Box::new(food)),
            ],
            linked: None,
            attacking_player: None,
            attach_to: None,
        }],
    )
}

fn tom_bert_and_william() -> CardDefinition {
    let text_box = "{1}, Sacrifice another creature: Draw cards equal to the sacrificed creature's power, then discard a card.\nWhen Tom, Bert, and William die, if they were a creature, return them to the battlefield. They're an artifact. (They're no longer a creature.)";
    hob_creature(
        "hob.tom_bert_and_william",
        "211a9764-3c60-46ba-bb53-e6692640ec8f",
        "Tom, Bert, and William",
        "{3}{B}{G}",
        &["Troll"],
        (5, 5),
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}"),
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    count: 1,
                    predicate: CardPredicate::creature(),
                    another: true,
                    attached_to_source: false,
                })],
                effects: vec![
                    Effect::draw_cards(
                        ObjectSelector::Paid(How::Sacrificed)
                            .property(ObjectProperty::Power, Aggregate::Sum),
                    ),
                    Effect::discard(),
                ],
                ..Default::default()
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: Some(Condition::TriggeringMatches(CardPredicate::creature())),
                program: vec![Effect::Move {
                    unrevealed: false,
                    face_down: false,
                    library_end: None,
                    what: ObjectSelector::This,
                    to: ZoneType::Battlefield,
                    tapped: false,
                    transformed: false,
                    attacking: false,
                    under: None,
                    with_counter: None,
                    entry_modifications: vec![Modification::SetTypes {
                        types: vec![CardType::Artifact],
                        subtypes: vec![],
                    }],
                    linked: None,
                    attacking_player: None,
                    attach_to: None,
                }]
                .into(),
            }],
            supertypes: vec!["Legendary".into()],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn glamdring_foe_hammer() -> CardDefinition {
    let text = "Instant and sorcery spells you cast cost {X} less to cast, where X is equipped creature's power.\nEquip {2}";
    let adventure_text = "Mill six cards, then put all instant and sorcery cards from among them into your hand. (Then exile this card. You may cast the artifact later from exile.)";
    let spells = || CardPredicate {
        card_types_any: vec![CardType::Instant, CardType::Sorcery],
        ..Default::default()
    };
    let inset = PrintedCharacteristics {
        name: "Gleam of Death".into(),
        mana_cost: Some(ManaCost::parse("{3}{U}")),
        types: CardTypes::new([CardType::Sorcery]),
        subtypes: vec!["Adventure".into()],
        spell_effects: vec![
            Effect::MillCards {
                count: EffectValue::Fixed(6),
                target: None,
                player: None,
            },
            Effect::return_to_hand(ObjectSelector::Matching {
                of: Box::new(ObjectSelector::CardsThisWay),
                predicate: spells(),
            }),
        ],
        text_box: adventure_text.into(),
        ..Default::default()
    };
    CardDefinition {
        key: "hob.glamdring_foe_hammer",
        scryfall_id: "a5cfbfde-783e-46ca-b3cf-11f16209d6cb",
        printed: PrintedCharacteristics {
            name: "Glamdring, Foe-hammer".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            supertypes: vec!["Legendary".into()],
            text_box: text.into(),
            statics: vec![CostModification::reduce(
                CostSubject::spells(spells()),
                ObjectSelector::Attached
                    .matching(CardPredicate::creature())
                    .property(ObjectProperty::Power, Aggregate::Sum)
                    .non_negative(),
            )
            .into()],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))],
            inset: Some(InsetSpell::Adventure(inset.into())),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn my_precious() -> CardDefinition {
    let text = "Equipped creature has hexproof and can't be blocked.\nEquip—{2}, Pay 2 life.";
    let adventure_text =
        "As an additional cost to cast this spell, sacrifice a creature.\nDraw two cards.";
    let inset = PrintedCharacteristics {
        name: "Allure of Power".into(),
        mana_cost: Some(ManaCost::parse("{1}{B}")),
        types: CardTypes::new([CardType::Instant]),
        subtypes: vec!["Adventure".into()],
        spell_effects: vec![Effect::draw_cards(2.into())],
        text_box: adventure_text.into(),
        additional_costs: vec![AdditionalCost::Pay(PaymentCost::Sacrifice(SacrificeCost {
            count: 1,
            predicate: CardPredicate::creature(),
            another: false,
            attached_to_source: false,
        }))],
        ..Default::default()
    };
    CardDefinition {
        key: "hob.my_precious",
        scryfall_id: "15ae4d50-be2f-412c-bb6b-b0a06b60474a",
        printed: PrintedCharacteristics {
            name: "My Precious".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            supertypes: vec!["Legendary".into()],
            text_box: text.into(),
            statics: vec![
                StaticAbility::KeywordGrant(managym_state::card::StaticKeywordGrant {
                    scope: StaticScope::Attached,
                    condition: None,
                    keywords: Keywords::of(&[Keyword::Hexproof]),
                }),
                StaticAbility::Restriction(managym_state::card::StaticRestriction {
                    scope: StaticScope::Attached,
                    kind: managym_state::card::Restriction::CantBeBlocked,
                    unless: None,
                }),
            ],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Life(2)],
                ..ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))
            }],
            inset: Some(InsetSpell::Adventure(inset.into())),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn controls_a_wizard() -> Condition {
    Condition::at_least(
        ObjectSelector::each_you_control(CardPredicate::subtype("Wizard")).count(),
        1,
    )
}

fn gandalf_goblins_bane() -> CardDefinition {
    let text = "Whenever you cast a noncreature spell, Gandalf gets +1/+1 until end of turn and deals 1 damage to each opponent.";
    let adventure_text = "Look at the top two cards of your library and exile them face down. For as long as they remain exiled, you may play them if you control a Wizard. (Then exile this card. You may cast the creature later from exile.)";
    let inset = PrintedCharacteristics {
        name: "Flameshape".into(),
        mana_cost: Some(ManaCost::parse("{1}{R}")),
        types: CardTypes::new([CardType::Sorcery]),
        subtypes: vec!["Adventure".into()],
        spell_effects: vec![
            Effect::Move {
                unrevealed: false,
                face_down: true,
                library_end: None,
                what: ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(2))),
                to: ZoneType::Exile,
                tapped: false,
                transformed: false,
                attacking: false,
                under: None,
                with_counter: None,
                entry_modifications: Vec::new(),
                linked: None,
                attacking_player: None,
                attach_to: None,
            },
            Effect::GrantPlay {
                what: ObjectSelector::Moved,
                until: PlayDuration::WhileInZone,
                terms: Box::new(PlayTerms {
                    play_lands: true,
                    condition: Some(controls_a_wizard()),
                    ..PlayTerms::default()
                }),
            },
            Effect::MayLookAtWhileExiled {
                what: ObjectSelector::Moved,
                viewer: managym_state::ability::ExileViewer::You,
                condition: Some(controls_a_wizard()),
            },
        ],
        text_box: adventure_text.into(),
        ..Default::default()
    };
    CardDefinition {
        key: "hob.gandalf_goblins_bane",
        scryfall_id: "9b0d29a1-7da9-4fb3-8536-8ff8d8acae0b",
        printed: PrintedCharacteristics {
            name: "Gandalf, Goblins' Bane".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Avatar".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(3),
            text_box: text.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                intervening_if: None,
                program: vec![
                    Effect::until_end_of_turn(ObjectSelector::This, Modification::pump(1, 1)),
                    Effect::DealDamageToPlayer {
                        by: None,
                        player: PlayerSelector::EachOpponent,
                        amount: EffectValue::Fixed(1),
                    },
                ]
                .into(),
            }],
            inset: Some(InsetSpell::Adventure(inset.into())),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn last_light_of_durins_day() -> CardDefinition {
    let text_box = "Whenever a Mountain you control enters, put a quest counter on this enchantment. If it has six or more quest counters on it, sacrifice it. If you do, search your hand and/or library for a Dragon card and put it onto the battlefield. If you search your library this way, shuffle.\nMountaincycling {2} ({2}, Discard this card: Search your library for a Mountain card, reveal it, put it into your hand, then shuffle.)";
    let dragon = CardPredicate::subtype("Dragon");
    let take = Effect::put_onto_battlefield(ObjectSelector::Selected, false);
    let from_hand = Effect::select_cards(
        ObjectSelector::Zone(ZoneType::Hand),
        dragon.clone(),
        0,
        1.into(),
        vec![take.clone()],
        vec![],
    );
    // The player already sees their hand. A library search can fall back
    // to the hand before shuffling, while a hand-only search skips the shuffle.
    let from_library = Effect::select_cards(
        ObjectSelector::Zone(ZoneType::Library),
        dragon,
        0,
        1.into(),
        vec![take, Effect::ShuffleLibrary],
        vec![from_hand.clone(), Effect::ShuffleLibrary],
    );
    CardDefinition {
        key: "hob.last_light_of_durins_day",
        scryfall_id: "df29484b-de4b-4bab-995a-7605745780d9",
        printed: PrintedCharacteristics {
            name: "Last Light of Durin's Day".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::subtype("Mountain")),
                vec![
                    Effect::put_counters(ObjectSelector::This, CounterKind::Quest, 1),
                    Effect::If {
                        condition: Condition::at_least(
                            ObjectSelector::This.property(
                                ObjectProperty::Counters(CounterKind::Quest),
                                Aggregate::Sum,
                            ),
                            6,
                        ),
                        then: vec![
                            Effect::sacrifice_this(),
                            Effect::if_you_do(vec![Effect::choose_one(vec![
                                vec![from_library],
                                vec![from_hand],
                            ])]),
                        ],
                        otherwise: vec![],
                    },
                ],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition::typecycling(
                ManaCost::parse("{2}"),
                CardPredicate::subtype("Mountain"),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn getaway_barrel() -> CardDefinition {
    let text_box = "When this artifact is put into a graveyard from the battlefield, reveal the top thirteen cards of your library. Put a random creature card from among them onto the battlefield. Put the rest on the bottom of your library in a random order.";
    let rest = Effect::put_in_library(ObjectSelector::Unselected, LibraryEnd::BottomRandom);
    CardDefinition {
        key: "hob.getaway_barrel",
        scryfall_id: "e4819aa6-5d28-4a37-942d-89523e30c4e1",
        printed: PrintedCharacteristics {
            name: "Getaway Barrel".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Artifact]),
            text_box: text_box.into(),
            abilities: vec![Ability::Triggered {
                // "Put into a graveyard from the battlefield" is dying (CR 700.4).
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: None,
                program: vec![
                    Effect::Reveal {
                        what: ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(13))),
                    },
                    Effect::SelectCards {
                        may: false,
                        distinct_names: false,
                        random: true,
                        from: ObjectSelector::CardsThisWay,
                        predicate: CardPredicate::creature(),
                        max_total_mana_value: None,
                        slots: Vec::new(),
                        max_mana_value: None,
                        min: 1,
                        max: EffectValue::Fixed(1),
                        effects: vec![
                            Effect::put_onto_battlefield(ObjectSelector::Selected, false),
                            rest.clone(),
                        ],
                        if_declined: vec![rest],
                    },
                ]
                .into(),
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn through_the_forest_gate() -> CardDefinition {
    let text_box = "Look at the top twenty cards of your library, put any number of land cards from among them onto the battlefield tapped, then shuffle. You gain 8 life.";
    CardDefinition {
        key: "hob.through_the_forest_gate",
        scryfall_id: "880adfc8-69cf-4062-a804-e65b6cb6056d",
        printed: PrintedCharacteristics {
            name: "Through the Forest Gate".into(),
            mana_cost: Some(ManaCost::parse("{6}{G}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: text_box.into(),
            spell_effects: vec![
                Effect::select_cards(
                    ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(20))),
                    CardPredicate::card_type(CardType::Land),
                    0,
                    EffectValue::Fixed(20),
                    vec![
                        Effect::put_onto_battlefield(ObjectSelector::Selected, true),
                        Effect::ShuffleLibrary,
                    ],
                    vec![Effect::ShuffleLibrary],
                ),
                Effect::gain_life(8),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

/// "Look at the top four cards of your library. You may reveal a [predicate]
/// card from among them and put it into your hand. Put the rest on the
/// bottom of your library in a random order."
fn look_at_four_for(predicate: CardPredicate) -> Effect {
    Effect::look_at_top(
        4,
        predicate,
        0,
        1,
        Effect::move_to(ObjectSelector::Selected, ZoneType::Hand),
        LibraryEnd::BottomRandom,
    )
}

fn boughside_wanderers() -> CardDefinition {
    let text_box = "When this creature enters, look at the top four cards of your library. You may reveal a permanent card from among them and put it into your hand. Put the rest on the bottom of your library in a random order.\nLandfall — Whenever a land you control enters, this creature gets +2/+2 until end of turn.";
    CardDefinition {
        key: "hob.boughside_wanderers",
        scryfall_id: "71bec005-2925-4944-be16-2cc5eb30f5d6",
        printed: PrintedCharacteristics {
            name: "Boughside Wanderers".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Scout".into()],
            power: Some(4),
            toughness: Some(4),
            text_box: text_box.into(),
            abilities: vec![
                Ability::enters(vec![look_at_four_for(CardPredicate::permanent())]),
                landfall(vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(2, 2),
                )]),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dains_company() -> CardDefinition {
    let text_box = "This creature has lifelink as long as you control another Dwarf.\nWhen this creature enters, look at the top four cards of your library. You may reveal a Dwarf or Equipment card from among them and put it into your hand. Put the rest on the bottom of your library in a random order.";
    CardDefinition {
        key: "hob.dains_company",
        scryfall_id: "36db4405-8589-481f-b627-f26087488337",
        printed: PrintedCharacteristics {
            name: "Dáin's Company".into(),
            mana_cost: Some(ManaCost::parse("{R}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Dwarf".into(), "Warrior".into()],
            power: Some(2),
            toughness: Some(2),
            text_box: text_box.into(),
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                // "Another" leaves the source out by identity (CR 109.4).
                Some(Condition::at_least(
                    ObjectSelector::each_other_you_control(CardPredicate::subtype("Dwarf")).count(),
                    1,
                )),
                vec![Modification::AddKeywords(Keywords::of(&[
                    Keyword::Lifelink,
                ]))],
            )],
            abilities: vec![Ability::enters(vec![look_at_four_for(CardPredicate {
                subtypes_any: vec!["Dwarf".into(), "Equipment".into()],
                ..Default::default()
            })])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn part_in_friendship() -> CardDefinition {
    let text_box = "Whenever a nontoken creature you control dies, reveal cards from the top of your library until you reveal a creature card. If its mana value is less than or equal to the number of lands you control, put it onto the battlefield. Otherwise, put it into your hand. Put the rest on the bottom of your library in a random order. This ability triggers only once each turn.";
    CardDefinition {
        key: "hob.part_in_friendship",
        scryfall_id: "b4ff1eac-6d97-40ab-9b7c-c2fdca0917d9",
        printed: PrintedCharacteristics {
            name: "Part in Friendship".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            text_box: text_box.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::dies(TriggerSubject::you_control(
                        CardPredicate::creature().and_not(CardPredicate::token()),
                    ))),
                },
                intervening_if: None,
                // With no creature revealed, nothing is selected and both
                // moves of the match do nothing.
                program: vec![Effect::RevealUntil {
                    predicate: CardPredicate::creature(),
                    effects: vec![
                        Effect::If {
                            condition: Condition::compare(
                                ObjectSelector::Selected
                                    .property(ObjectProperty::ManaValue, Aggregate::Sum),
                                CompareOp::Le,
                                ObjectSelector::each_you_control(CardPredicate::card_type(
                                    CardType::Land,
                                ))
                                .count(),
                            ),
                            then: vec![Effect::put_onto_battlefield(
                                ObjectSelector::Selected,
                                false,
                            )],
                            otherwise: vec![Effect::return_to_hand(ObjectSelector::Selected)],
                        },
                        Effect::put_in_library(
                            ObjectSelector::Unselected,
                            LibraryEnd::BottomRandom,
                        ),
                    ],
                }]
                .into(),
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn riddles_in_the_dark() -> CardDefinition {
    let text_box = "Look at the top four cards of your library and separate them into a face-down pile and a face-up pile. An opponent chooses one of the piles. Put that pile into your hand and the other into your graveyard.";
    CardDefinition {
        key: "hob.riddles_in_the_dark",
        scryfall_id: "a6129286-7437-4ba4-be55-586a22cd67ca",
        printed: PrintedCharacteristics {
            name: "Riddles in the Dark".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::SeparatePiles {
                look: 4,
                public: false,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn old_thrush() -> CardDefinition {
    let text_box = "Flying\nWhen this creature enters, you gain 2 life. You may search your library for a basic land card, reveal it, then shuffle and put that card on top.";
    CardDefinition {
        key: "hob.old_thrush",
        scryfall_id: "3ad02b56-13ec-46ef-92bd-ae078b8bb517",
        printed: PrintedCharacteristics {
            name: "Old Thrush".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Bird".into()],
            power: Some(1),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying]),
            text_box: text_box.into(),
            abilities: vec![Ability::enters(vec![
                Effect::gain_life(2),
                // Not searching leaves the library unshuffled.
                Effect::choose_one(vec![
                    vec![Effect::select_cards(
                        ObjectSelector::Zone(ZoneType::Library),
                        CardPredicate::basic_land(),
                        0,
                        EffectValue::Fixed(1),
                        vec![
                            Effect::Reveal {
                                what: ObjectSelector::Selected,
                            },
                            Effect::shuffle_and_place(ObjectSelector::Selected, LibraryEnd::Top),
                        ],
                        vec![Effect::ShuffleLibrary],
                    )],
                    vec![],
                ]),
            ])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn troop_of_ponies() -> CardDefinition {
    let text_box = "{2}, {T}, Sacrifice this creature: Search your library for up to two basic land cards, reveal them, put one onto the battlefield tapped and the other into your hand, then shuffle.";
    CardDefinition {
        key: "hob.troop_of_ponies",
        scryfall_id: "0b4b1c59-bcec-4779-9e27-0e6f9feb4e11",
        printed: PrintedCharacteristics {
            name: "Troop of Ponies".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Horse".into()],
            power: Some(2),
            toughness: Some(1),
            text_box: text_box.into(),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                ],
                effects: vec![Effect::search_library(
                    CardPredicate::basic_land(),
                    EffectValue::Fixed(2),
                    Effect::one_tapped_other_to_hand(),
                )],
                ..Default::default()
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn roads_go_ever_ever_on() -> CardDefinition {
    let text_box = "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after IV.)\nI — Search your library for up to two basic Plains cards, exile them, then shuffle. You gain 2 life.\nII, III — Put a card exiled with this Saga into its owner's hand.\nIV — Whenever you attack this turn, target creature you control gets +1/+1 until end of turn for each Plains you control.";
    let return_one = || {
        vec![Effect::select_cards(
            ObjectSelector::ExiledWithSource,
            CardPredicate::default(),
            1,
            EffectValue::Fixed(1),
            vec![Effect::return_to_hand(ObjectSelector::Selected)],
            vec![],
        )]
    };
    let plains = || ObjectSelector::each_you_control(CardPredicate::subtype("Plains")).count();
    let creature_you_control = ObjectSelector::Target(TargetSpec::creature_you_control());
    CardDefinition {
        key: "hob.roads_go_ever_ever_on",
        scryfall_id: "b3c1ebd6-967f-4b8c-8f1f-442ce8c1da24",
        printed: PrintedCharacteristics {
            name: "Roads Go Ever, Ever On".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            text_box: text_box.into(),
            abilities: vec![
                Ability::chapter(
                    1,
                    vec![
                        Effect::search_library(
                            CardPredicate {
                                subtype: Some("Plains".into()),
                                ..CardPredicate::basic_land()
                            },
                            EffectValue::Fixed(2),
                            vec![Effect::exile_linked(
                                ObjectSelector::Selected,
                                LinkedExile::WithSource,
                            )],
                        ),
                        Effect::gain_life(2),
                    ],
                ),
                Ability::chapter(2, return_one()),
                Ability::chapter(3, return_one()),
                Ability::chapter(
                    4,
                    vec![Effect::CreateDelayedTrigger {
                        intervening_if: None,
                        x: None,
                        event: DelayedEvent::Whenever(Box::new(TriggerCondition::attacks(
                            TriggerSubject::you_control(CardPredicate::creature()),
                            Per::Batch,
                        ))),
                        frequency: DelayedFrequency::EachMatch,
                        expiry: DelayedExpiry::ThisTurn,
                        remember: None,
                        program: vec![Effect::until_end_of_turn(
                            creature_you_control,
                            Modification::ModifyPt {
                                power: plains(),
                                toughness: plains(),
                            },
                        )]
                        .into(),
                    }],
                ),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn elven_passage() -> CardDefinition {
    let text_box = "{T}, Pay 1 life, Sacrifice this land: Search your library for a basic land card, put it onto the battlefield tapped, then shuffle. You may behold an Elf. If you do, untap that land. (To behold an Elf, choose an Elf you control or reveal an Elf card from your hand.)";
    let behold_elf = Effect::OptionalPayment {
        cost: PaymentCost::Behold(CardPredicate::subtype("Elf")),
        if_paid: vec![Effect::untap(ObjectSelector::Moved)],
        if_declined: vec![],
    };
    CardDefinition {
        key: "hob.elven_passage",
        scryfall_id: "dd1fd2ab-2565-4798-a832-fc849df82f74",
        printed: PrintedCharacteristics {
            name: "Elven Passage".into(),
            types: CardTypes::new([CardType::Land]),
            text_box: text_box.into(),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::Life(1),
                    PaymentCost::source(How::Sacrificed),
                ],
                // "That land" is the move in the search scope. Beholding
                // is optional even when the search finds nothing.
                effects: vec![Effect::select_cards(
                    ObjectSelector::Zone(ZoneType::Library),
                    CardPredicate::basic_land(),
                    0,
                    EffectValue::Fixed(1),
                    vec![
                        Effect::put_onto_battlefield(ObjectSelector::Selected, true),
                        Effect::ShuffleLibrary,
                        behold_elf.clone(),
                    ],
                    vec![Effect::ShuffleLibrary, behold_elf],
                )],
                ..Default::default()
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn hobbit_hole() -> CardDefinition {
    let text_box = "{T}, Sacrifice this land: Search your library for a basic land card, put it onto the battlefield tapped, then shuffle.\nHalflingcycling {4} ({4}, Discard this card: Search your library for a Halfling card, reveal it, put it into your hand, then shuffle.)";
    CardDefinition {
        key: "hob.hobbit_hole",
        scryfall_id: "0365c439-30bf-4d32-a791-166751bdb996",
        printed: PrintedCharacteristics {
            name: "Hobbit Hole".into(),
            types: CardTypes::new([CardType::Land]),
            text_box: text_box.into(),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::search_library(
                        CardPredicate::basic_land(),
                        EffectValue::Fixed(1),
                        vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                    )],
                    ..Default::default()
                },
                ActivatedAbilityDefinition::typecycling(
                    ManaCost::parse("{4}"),
                    CardPredicate::subtype("Halfling"),
                ),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

/// A HOB card with only printed characteristics beyond its name and cost.
fn hob_card(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    printed: PrintedCharacteristics,
) -> CardDefinition {
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            mana_cost: Some(ManaCost::parse(cost)),
            ..printed
        },
        ..Default::default()
    }
}

/// A vanilla-framed HOB creature: name, cost, types, P/T and its rules.
fn hob_creature(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    subtypes: &[&str],
    (power, toughness): (i32, i32),
    printed: PrintedCharacteristics,
) -> CardDefinition {
    hob_card(
        key,
        scryfall_id,
        name,
        cost,
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes.iter().map(|subtype| (*subtype).into()).collect(),
            power: Some(power),
            toughness: Some(toughness),
            ..printed
        },
    )
}

/// A HOB instant whose text is its spell effects.
fn hob_instant(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    text_box: &str,
    spell_effects: Vec<Effect>,
) -> CardDefinition {
    hob_card(
        key,
        scryfall_id,
        name,
        cost,
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Instant]),
            spell_effects,
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn creatures_you_control() -> ObjectSelector {
    ObjectSelector::each_you_control(CardPredicate::creature())
}

fn landfall(effects: impl Into<TriggerProgram>) -> Ability {
    Ability::when_enters(
        TriggerSubject::you_control(CardPredicate::card_type(CardType::Land)),
        effects,
    )
}

fn dwarven_provisioner() -> CardDefinition {
    hob_creature(
        "hob.dwarven_provisioner",
        "1f9a61a1-454e-4d5b-a6dd-1a79fe9dedf3",
        "Dwarven Provisioner",
        "{1}{W}",
        &["Dwarf", "Citizen"],
        (2, 2),
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{W}"),
                effects: vec![Effect::until_end_of_turn(
                    creatures_you_control(),
                    Modification::pump(1, 1),
                )],
                ..Default::default()
            }],
            text_box: "{3}{W}: Creatures you control get +1/+1 until end of turn.".into(),
            ..Default::default()
        },
    )
}

fn eagle_of_the_great_shelf() -> CardDefinition {
    let text_box = "Flying\nWhenever this creature attacks, it gets +1/+1 until end of turn for each other creature you control.";
    let others = || ObjectSelector::each_other_you_control(CardPredicate::creature()).count();
    hob_creature(
        "hob.eagle_of_the_great_shelf",
        "3feca644-5f65-4477-bbc8-d505cec6f3a5",
        "Eagle of the Great Shelf",
        "{4}{W}",
        &["Bird", "Soldier"],
        (2, 5),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::ModifyPt {
                        power: others(),
                        toughness: others(),
                    },
                )]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn stone_by_sunlight() -> CardDefinition {
    let text_box = "Choose one —\n• Destroy target creature with power 4 or greater.\n• Until end of turn, target creature becomes an artifact in addition to its other types and gains indestructible. (Damage and effects that say \"destroy\" don't destroy it.)";
    let creature = || ObjectSelector::Target(TargetSpec::creature());
    hob_instant(
        "hob.stone_by_sunlight",
        "c5752731-253c-4b41-bdd8-94c26d715206",
        "Stone by Sunlight",
        "{1}{W}",
        text_box,
        vec![Effect::choose_one(vec![
            vec![Effect::destroy(ObjectSelector::Target(
                TargetSpec::permanent(CardPredicate {
                    min_power: Some(4),
                    ..CardPredicate::creature()
                }),
            ))],
            vec![
                Effect::until_end_of_turn(
                    creature(),
                    Modification::AddTypes(vec![CardType::Artifact]),
                ),
                Effect::until_end_of_turn(
                    creature(),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
                ),
            ],
        ])],
    )
}

fn thorins_last_stand() -> CardDefinition {
    let text_box = "Choose one —\n• Creatures you control get +2/+1 until end of turn.\n• Destroy target artifact or enchantment. You gain 2 life.";
    hob_instant(
        "hob.thorins_last_stand",
        "127367b6-9cfe-4516-9bfd-5b951468a25c",
        "Thorin's Last Stand",
        "{2}{W}{W}",
        text_box,
        vec![Effect::choose_one(vec![
            vec![Effect::until_end_of_turn(
                creatures_you_control(),
                Modification::pump(2, 1),
            )],
            vec![
                Effect::destroy(ObjectSelector::Target(TargetSpec::permanent(
                    CardPredicate {
                        card_types_any: vec![CardType::Artifact, CardType::Enchantment],
                        ..Default::default()
                    },
                ))),
                Effect::gain_life(2),
            ],
        ])],
    )
}

fn confusticate_and_bebother() -> CardDefinition {
    let text_box = "Choose one —\n• Counter target spell unless its controller pays {4}.\n• Draw two cards, then discard a card.";
    hob_instant(
        "hob.confusticate_and_bebother",
        "9de48690-e5ae-495a-addf-305f1db7ec21",
        "Confusticate and Bebother",
        "{2}{U}",
        text_box,
        vec![Effect::choose_one(vec![
            vec![Effect::TargetClause {
                requirement: TargetRequirement::one(TargetSpec::spell()),
                effects: vec![Effect::CounterUnlessPays {
                    x: None,
                    cost: PaymentCost::Mana(ManaCost::parse("{4}")),
                    exile_if: None,
                }],
            }],
            vec![Effect::draw_cards(2.into()), Effect::discard()],
        ])],
    )
}

fn elven_raft_steerer() -> CardDefinition {
    let text_box = "Landfall — Whenever a land you control enters, choose one —\n• Tap target creature an opponent controls.\n• Untap target creature you control.";
    hob_creature(
        "hob.elven_raft_steerer",
        "c141695c-c108-41d5-85cb-1f7485d9d533",
        "Elven Raft-Steerer",
        "{2}{U}",
        &["Elf", "Pilot"],
        (3, 2),
        PrintedCharacteristics {
            abilities: vec![landfall(TriggerProgram::Modes(Modes {
                modes: vec![
                    vec![Effect::tap(ObjectSelector::Target(
                        TargetSpec::creature_opponent_controls(),
                    ))],
                    vec![Effect::untap(ObjectSelector::Target(
                        TargetSpec::creature_you_control(),
                    ))],
                ],
                ..Default::default()
            }))],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn elvenkings_harper() -> CardDefinition {
    hob_creature(
        "hob.elvenkings_harper",
        "9c50656d-c74a-4e90-9ef7-afa237682516",
        "Elvenking's Harper",
        "{1}{U}",
        &["Elf", "Bard"],
        (2, 2),
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}{U}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature()),
                    Modification::Restriction(Restriction::CantBeBlocked),
                )],
                ..Default::default()
            }],
            text_box: "{4}{U}: Target creature can't be blocked this turn.".into(),
            ..Default::default()
        },
    )
}

fn fateful_discovery() -> CardDefinition {
    CardDefinition {
        key: "hob.fateful_discovery",
        scryfall_id: "a1142fa1-b861-4876-aa48-402af35aaa63",
        printed: PrintedCharacteristics {
            name: "Fateful Discovery".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::card_type(CardType::Artifact)),
                vec![Effect::draw_cards(1.into())],
            )],
            text_box: "Whenever an artifact you control enters, draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mirkwood_meditator() -> CardDefinition {
    let text_box = "Landfall — Whenever a land you control enters, you may have this creature's base power and toughness become 4/2 until end of turn.";
    hob_creature(
        "hob.mirkwood_meditator",
        "ad7ed4e6-3fe2-40f1-909b-a03b2a3c941a",
        "Mirkwood Meditator",
        "{2}{U}",
        &["Elf", "Druid"],
        (2, 4),
        PrintedCharacteristics {
            abilities: vec![landfall(vec![Effect::OptionalPayment {
                cost: PaymentCost::Mana(ManaCost::default()),
                if_paid: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::SetBasePt {
                        power: Some(4.into()),
                        toughness: Some(2.into()),
                    },
                )],
                if_declined: vec![],
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn ravenhill_flock() -> CardDefinition {
    hob_creature(
        "hob.ravenhill_flock",
        "acbb4d32-2771-469e-a6de-0df15155cc62",
        "Ravenhill Flock",
        "{3}{U}",
        &["Bird"],
        (1, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Draws {
                    who: Actor::You,
                    nth: None,
                },
                intervening_if: None,
                program: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )]
                .into(),
            }],
            text_box: "Flying\nWhenever you draw a card, put a +1/+1 counter on this creature."
                .into(),
            ..Default::default()
        },
    )
}

fn uneasy_partings() -> CardDefinition {
    let text_box = "This spell costs {1} less to cast if it targets an attacking nontoken creature.\nTarget creature's owner puts it on their choice of the top or bottom of their library.";
    let mut card = hob_instant(
        "hob.uneasy_partings",
        "e49866d4-966a-40f9-b08d-18e5af6d726b",
        "Uneasy Partings",
        "{3}{U}",
        text_box,
        vec![Effect::OwnerPutsIntoLibrary {
            if_top: Vec::new(),
            target: TargetSpec::creature(),
            top: true,
        }],
    );
    card.printed.targeting = vec![TargetRequirement::one(TargetSpec::creature())];
    card.printed.statics = vec![CostModification::reduce(CostSubject::This, 1)
        .if_targets(CostTarget::Matching {
            predicate: CardPredicate {
                attacking: true,
                card_type: Some(CardType::Creature),
                ..CardPredicate::nontoken()
            },
            per_counter: None,
        })
        .into()];
    card
}

fn bilbos_deadly_slice() -> CardDefinition {
    hob_instant(
        "hob.bilbos_deadly_slice",
        "17892c93-b9b2-4720-933b-998ed0200492",
        "Bilbo's Deadly Slice",
        "{1}{B}{B}",
        "Destroy target creature.",
        vec![Effect::destroy(ObjectSelector::Target(
            TargetSpec::creature(),
        ))],
    )
}

fn crude_bent_blade() -> CardDefinition {
    let text_box = "When this Equipment enters, target opponent sacrifices a creature of their choice.\nEquipped creature gets +2/+1.\nEquip {2} ({2}: Attach to target creature you control. Equip only as a sorcery.)";
    CardDefinition {
        key: "hob.crude_bent_blade",
        scryfall_id: "fa8fd3c4-bd00-485d-80b1-2b67f5786fce",
        printed: PrintedCharacteristics {
            name: "Crude Bent Blade".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            abilities: vec![Ability::enters(vec![Effect::ForPlayer {
                player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                effects: vec![Effect::sacrifice(CardPredicate::creature())],
            }])],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::pump(2, 1)],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn front_porch_sentries() -> CardDefinition {
    hob_creature(
        "hob.front_porch_sentries",
        "07bfc803-e11b-47ab-9f25-0ace7e174200",
        "Front Porch Sentries",
        "{1}{B}",
        &["Goblin", "Soldier"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: None,
                program: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature_opponent_controls()),
                    Modification::pump(-1, -1),
                )].into(),
            }],
            text_box: "When this creature dies, target creature an opponent controls gets -1/-1 until end of turn.".into(),
            ..Default::default()
        },
    )
}

fn reverent_howl() -> CardDefinition {
    let text_box = "Choose one —\n• Target player draws two cards and loses 2 life.\n• Target creature gets +2/+2 and gains lifelink until end of turn.";
    let player = PlayerSelector::Target(Box::new(TargetSpec::player()));
    hob_instant(
        "hob.reverent_howl",
        "16765eb2-d497-4cd6-b683-20eac2f10bbf",
        "Reverent Howl",
        "{2}{B}",
        text_box,
        vec![Effect::choose_one(vec![
            vec![
                Effect::DrawCards {
                    who: player.clone(),
                    count: 2.into(),
                },
                Effect::LoseLife {
                    player,
                    amount: 2.into(),
                },
            ],
            Effect::pump_and_grant_until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                2,
                2,
                Keyword::Lifelink,
            ),
        ])],
    )
}

fn stony_voiced_goblins() -> CardDefinition {
    hob_creature(
        "hob.stony_voiced_goblins",
        "6fcc3699-b475-4612-884d-81bd4f21e9c1",
        "Stony-Voiced Goblins",
        "{1}{B}",
        &["Goblin", "Bard"],
        (1, 1),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::ForPlayer {
                player: PlayerSelector::EachOpponent,
                effects: vec![Effect::discard()],
            }])],
            text_box: "When this creature enters, each opponent discards a card.".into(),
            ..Default::default()
        },
    )
}

fn burn_burn_tree_and_fern() -> CardDefinition {
    let text_box = "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after IV.)\nI — This Saga deals 6 damage to target creature an opponent controls.\nII — Destroy target artifact an opponent controls.\nIII, IV — Add {R}.";
    CardDefinition {
        key: "hob.burn_burn_tree_and_fern",
        scryfall_id: "fceb1a2d-121e-49ad-acf2-1bb5aebec116",
        printed: PrintedCharacteristics {
            name: "Burn, Burn, Tree and Fern".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(
                    1,
                    vec![Effect::deal_damage(
                        6,
                        ObjectSelector::Target(TargetSpec::creature_opponent_controls()),
                    )],
                ),
                Ability::chapter(
                    2,
                    vec![Effect::destroy(ObjectSelector::Target(
                        TargetSpec::permanent_opponent_controls(CardPredicate::card_type(
                            CardType::Artifact,
                        )),
                    ))],
                ),
                Ability::chapter(3, vec![Effect::add_mana(Mana::parse("R"))]),
                Ability::chapter(4, vec![Effect::add_mana(Mana::parse("R"))]),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dori_bearer_of_friends() -> CardDefinition {
    let text_box = "Trample\nWhen Dori enters, create a Treasure token. (It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")";
    hob_creature(
        "hob.dori_bearer_of_friends",
        "d2f60ad0-c887-4585-85f8-afcf72fb80d0",
        "Dori, Bearer of Friends",
        "{2}{R}",
        &["Dwarf", "Warrior"],
        (3, 2),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.treasure",
                1,
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn smaugs_fury() -> CardDefinition {
    let creature = || ObjectSelector::Target(TargetSpec::creature());
    hob_instant(
        "hob.smaugs_fury",
        "a16f203a-785e-4c78-9410-fb9f8a0ffa01",
        "Smaug's Fury",
        "{1}{R}",
        "Target creature gets +3/+0 and gains reach and first strike until end of turn.",
        vec![
            Effect::until_end_of_turn(creature(), Modification::pump(3, 0)),
            Effect::until_end_of_turn(
                creature(),
                Modification::AddKeywords(Keywords::of(&[Keyword::Reach, Keyword::FirstStrike])),
            ),
        ],
    )
}

/// A HOB artifact frame: name, cost, supertypes and subtypes, and its rules.
fn hob_artifact(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    (supertypes, subtypes): (&[&str], &[&str]),
    printed: PrintedCharacteristics,
) -> CardDefinition {
    let names = |words: &[&str]| words.iter().map(|word| (*word).into()).collect();
    hob_card(
        key,
        scryfall_id,
        name,
        cost,
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Artifact]),
            supertypes: names(supertypes),
            subtypes: names(subtypes),
            ..printed
        },
    )
}

fn plus_one_counter(on: ObjectSelector) -> Effect {
    Effect::put_counters(on, CounterKind::PlusOnePlusOne, 1)
}

fn attercop() -> CardDefinition {
    let text_box = "Reach, deathtouch\nLandfall — Whenever a land you control enters, this creature gets +1/+1 until end of turn.";
    hob_creature(
        "hob.attercop",
        "81263d5d-e402-4813-9458-161112da27ab",
        "Attercop",
        "{1}{G}",
        &["Spider"],
        (2, 1),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Deathtouch]),
            abilities: vec![landfall(vec![Effect::until_end_of_turn(
                ObjectSelector::This,
                Modification::pump(1, 1),
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn bejeweled_warg() -> CardDefinition {
    let text_box = "Trample\nWhenever this creature deals combat damage to a player, choose one —\n• Put a +1/+1 counter on target Wolf you control.\n• Create a Treasure token. (It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")";
    let wolf = TargetSpec::permanent_you_control(CardPredicate {
        card_type: Some(CardType::Creature),
        ..CardPredicate::subtype("Wolf")
    });
    hob_creature(
        "hob.bejeweled_warg",
        "e95eba5c-e0d6-46b4-a0be-8e373b2185ea",
        "Bejeweled Warg",
        "{1}{G}",
        &["Wolf"],
        (3, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::This,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Object,
                },
                intervening_if: None,
                program: TriggerProgram::Modes(Modes {
                    modes: vec![
                        vec![plus_one_counter(ObjectSelector::Target(wolf))],
                        vec![Effect::create_tokens("token.treasure", 1)],
                    ],
                    ..Default::default()
                }),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn cantankerous_keepers() -> CardDefinition {
    let text_box = "Affinity for Elves (This spell costs {1} less to cast for each Elf you control.)\nWhen this creature enters, mill four cards, then put all Elf cards from among them into your hand.";
    let elf = || CardPredicate::subtype("Elf");
    hob_creature(
        "hob.cantankerous_keepers",
        "fae46a70-a6d3-4584-859d-6c7425fb1508",
        "Cantankerous Keepers",
        "{5}{G}",
        &["Elf", "Soldier"],
        (4, 3),
        PrintedCharacteristics {
            statics: vec![CostModification::reduce(
                CostSubject::This,
                ObjectSelector::each_you_control(elf()).count(),
            )
            .into()],
            abilities: vec![Ability::enters(vec![
                Effect::MillCards {
                    count: EffectValue::Fixed(4),
                    target: None,
                    player: None,
                },
                Effect::return_to_hand(ObjectSelector::CardsThisWay.matching(elf())),
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn gigantic_big_bear() -> CardDefinition {
    hob_creature(
        "hob.gigantic_big_bear",
        "7d6ece3d-8e7a-41ad-974f-3c9748de4825",
        "Gigantic Big Bear",
        "{5}{G}{G}",
        &["Bear"],
        (10, 7),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Hexproof, Keyword::Haste]),
            statics: vec![StaticAbility::CantBeCountered],
            text_box: "This spell can't be countered.\nHexproof, haste".into(),
            ..Default::default()
        },
    )
}

fn guardian_of_the_halls() -> CardDefinition {
    hob_creature(
        "hob.guardian_of_the_halls",
        "4265caec-8c28-44cd-8e6b-90b5af926d3c",
        "Guardian of the Halls",
        "{1}{G}",
        &["Elf", "Soldier"],
        (2, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}{G}{G}"),
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    3,
                )],
                ..Default::default()
            }],
            text_box: "Trample\n{5}{G}{G}: Put three +1/+1 counters on this creature.".into(),
            ..Default::default()
        },
    )
}

fn little_bear() -> CardDefinition {
    let text_box = "Flash\nWhen this creature enters, untap another target creature you control. If that creature is a Bear, put a +1/+1 counter on it.";
    let target = || ObjectSelector::Target(TargetSpec::creature_you_control());
    hob_creature(
        "hob.little_bear",
        "8a50858a-33b5-4c45-9c31-5956ae5a33a6",
        "Little Bear",
        "{2}{G}",
        &["Bear"],
        (3, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::another(TargetSpec::creature_you_control()),
                effects: vec![
                    Effect::untap(target()),
                    Effect::If {
                        condition: Condition::target_matches(CardPredicate::subtype("Bear")),
                        then: vec![plus_one_counter(target())],
                        otherwise: vec![],
                    },
                ],
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn old_fat_spider() -> CardDefinition {
    let text_box = "Reach\nThis creature can't be blocked by creatures with power 2 or less.\nWhenever this creature becomes the target of a spell or ability an opponent controls, draw a card.";
    hob_creature(
        "hob.old_fat_spider",
        "e0c0f842-40fe-4776-a988-a35216bcfd47",
        "Old Fat Spider",
        "{4}{G}{G}",
        &["Spider"],
        (6, 7),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach]),
            statics: vec![StaticAbility::BlockRestriction(
                BlockRestriction::CantBeBlockedBy(CardPredicate {
                    max_power: Some(2),
                    ..CardPredicate::creature()
                }),
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::BecomesTargeted {
                    subject: TriggerSubject::This,
                    by: Actor::Opponent,
                    spell: None,
                    players: false,
                    abilities_only: false,
                },
                intervening_if: None,
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn ordinary_bear() -> CardDefinition {
    hob_creature(
        "hob.ordinary_bear",
        "0feb9817-56e1-465a-851c-b2fe202aa8ae",
        "Ordinary Bear",
        "{3}{G}",
        &["Bear"],
        (4, 5),
        PrintedCharacteristics::default(),
    )
}

fn quarrel() -> CardDefinition {
    let mut card = hob_instant(
        "hob.quarrel",
        "5900a0b4-aa89-4019-94c9-7e9ea3b4792e",
        "Quarrel",
        "{1}{G}",
        "Target creature you control deals damage equal to its power to target creature an opponent controls.",
        vec![Effect::DealDamage {
            amount: ObjectSelector::Affected.property(ObjectProperty::Power, Aggregate::Sum),
            what: ObjectSelector::ClauseTarget(1),
            by: Some(ObjectSelector::ClauseTarget(0)),
        }],
    );
    card.printed.targeting = vec![
        TargetRequirement::one(TargetSpec::creature_you_control()),
        TargetRequirement::one(TargetSpec::creature_opponent_controls()),
    ];
    card
}

fn troll_negotiations() -> CardDefinition {
    let text_box = "Put two +1/+1 counters on target creature you control. Then it fights target creature an opponent controls. (Each deals damage equal to its power to the other.)";
    CardDefinition {
        key: "hob.troll_negotiations",
        scryfall_id: "ca0f7bf4-b8a2-4ec4-ad7e-b639de9fa76a",
        printed: PrintedCharacteristics {
            name: "Troll Negotiations".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            // Each creature is its own clause: the counters land while the
            // opposing creature alone is illegal, and no fight happens
            // unless both are still legal (CR 701.14b).
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature_you_control()),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::Target(TargetSpec::creature_you_control()),
                        CounterKind::PlusOnePlusOne,
                        2,
                    )],
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature_opponent_controls()),
                    effects: vec![Effect::fight_last_target()],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn warg_tactics() -> CardDefinition {
    let text_box = "Choose one —\n• Destroy target creature with flying.\n• Put a +1/+1 counter on target creature you control. It gains trample and hexproof until end of turn. (It can't be the target of spells or abilities your opponents control.)";
    let own = || ObjectSelector::Target(TargetSpec::creature_you_control());
    hob_instant(
        "hob.warg_tactics",
        "b06d9cee-bb0f-4fe7-ab2a-b55d36461aec",
        "Warg Tactics",
        "{1}{G}",
        text_box,
        vec![Effect::choose_one(vec![
            vec![Effect::destroy(ObjectSelector::Target(
                TargetSpec::permanent(CardPredicate {
                    keyword: Some(Keyword::Flying),
                    ..CardPredicate::creature()
                }),
            ))],
            vec![
                plus_one_counter(own()),
                Effect::until_end_of_turn(
                    own(),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Trample, Keyword::Hexproof])),
                ),
            ],
        ])],
    )
}

fn duskwatch_hunter() -> CardDefinition {
    let text_box = "This creature can't be blocked by tokens.\nWhen this creature enters, put a +1/+1 counter on target creature.";
    hob_creature(
        "hob.duskwatch_hunter",
        "3685c783-d837-4466-a960-ab3098db64c3",
        "Duskwatch Hunter",
        "{2}{B/G}",
        &["Wolf"],
        (3, 1),
        PrintedCharacteristics {
            statics: vec![StaticAbility::BlockRestriction(
                BlockRestriction::CantBeBlockedBy(CardPredicate::token()),
            )],
            abilities: vec![Ability::enters(vec![plus_one_counter(
                ObjectSelector::Target(TargetSpec::creature()),
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn large_bear() -> CardDefinition {
    hob_creature(
        "hob.large_bear",
        "50202288-f433-4b56-8f60-349bda7b4f6b",
        "Large Bear",
        "{3}{B/G}{B/G}",
        &["Bear"],
        (5, 5),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Trample, Keyword::Haste]),
            text_box: "Reach, trample, haste".into(),
            ..Default::default()
        },
    )
}

fn nori_teller_of_tales() -> CardDefinition {
    let attacker = TargetSpec::permanent(CardPredicate {
        attacking: true,
        ..CardPredicate::creature()
    });
    hob_creature(
        "hob.nori_teller_of_tales",
        "b05adb48-980c-49a0-9ce6-7c7f3f20715d",
        "Nori, Teller of Tales",
        "{1}{R/W}",
        &["Dwarf", "Bard"],
        (2, 2),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(attacker),
                    Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike])),
                )].into(),
            }],
            text_box:
                "Whenever Nori attacks, target attacking creature gains first strike until end of turn."
                    .into(),
            ..Default::default()
        },
    )
}

fn giants_boulder() -> CardDefinition {
    let text_box = "When this artifact enters, scry 2. (Look at the top two cards of your library, then put any number of them on the bottom and the rest on top in any order.)\n{1}, {T}: Add one mana of any color.\n{7}, {T}, Sacrifice this artifact: Destroy target permanent.";
    hob_artifact(
        "hob.giants_boulder",
        "ce254758-c928-4b43-a952-13fac1845668",
        "Giant's Boulder",
        "{1}",
        (&[], &[]),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::Scry { count: 2 }])],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{1}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::any_color_mana()],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{7}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::destroy(ObjectSelector::Target(
                        TargetSpec::permanent(CardPredicate::default()),
                    ))],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn orcrist_goblin_cleaver() -> CardDefinition {
    let text_box = "Equipped creature gets +2/+2 and has trample.\nWhenever equipped creature deals combat damage to a player, choose a creature type. Create a Treasure token for each creature you control of that type.\nEquip {3}";
    let chosen = CardPredicate::creature().with_source(SourceRelation::ChosenSubtype);
    hob_artifact(
        "hob.orcrist_goblin_cleaver",
        "f54f1c1d-6a22-43e9-a842-0a1ae25b323c",
        "Orcrist, Goblin-cleaver",
        "{3}",
        (&["Legendary"], &["Equipment"]),
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::pump(2, 2),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                ],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::Attached,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::ChooseValue {
                    kind: EntryChoiceKind::CreatureType,
                    effects: vec![Effect::create_tokens(
                        "token.treasure",
                        ObjectSelector::each_you_control(chosen).count(),
                    )],
                }]
                .into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{3}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn thrors_map() -> CardDefinition {
    let text_box = "When Thrór's Map enters, search your library for a basic land card, reveal it, put it into your hand, then shuffle.\n{2}, {T}: Draw a card, then discard a card.";
    hob_artifact(
        "hob.thrors_map",
        "ad0dba36-d056-4bc1-987a-391da26ad267",
        "Thrór's Map",
        "{2}",
        (&["Legendary"], &[]),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::search_library(
                CardPredicate::basic_land(),
                1.into(),
                vec![
                    Effect::Reveal {
                        what: ObjectSelector::Selected,
                    },
                    Effect::return_to_hand(ObjectSelector::Selected),
                ],
            )])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::draw_cards(1.into()), Effect::discard()],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn well_worn_spatula() -> CardDefinition {
    let text_box = "When this Equipment enters, you gain 2 life.\nEquipped creature gets +1/+1.\nEquip {1} ({1}: Attach to target creature you control. Equip only as a sorcery.)";
    hob_artifact(
        "hob.well_worn_spatula",
        "659b687f-4068-496f-81b2-7b606bf07ec1",
        "Well-Worn Spatula",
        "{1}",
        (&[], &["Equipment"]),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::gain_life(2)])],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::pump(1, 1)],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{1}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn bard_king_of_dale() -> CardDefinition {
    let text_box = "Reach, vigilance\nIf you would draw a card except the first one you draw in each of your draw steps, draw two cards instead.\nIf one or more tokens would be created under your control, twice that many of those tokens are created instead.";
    hob_creature(
        "hob.bard_king_of_dale",
        "c05c2aa6-29c7-40f8-872e-91099b9225c4",
        "Bard, King of Dale",
        "{4}{W}{U}",
        &["Human", "Noble", "Archer"],
        (3, 5),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Vigilance]),
            replacement_effects: vec![
                ReplacementEffect::DrawInstead {
                    who: Actor::You,
                    except_first_in_draw_step: true,
                    effects: vec![Effect::draw_cards(2.into())],
                },
                ReplacementEffect::MultiplyTokens { multiplier: 2 },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

/// "Amass Goblins N" (CR 701.47).
fn amass_goblins(count: impl Into<EffectValue>) -> Effect {
    Effect::Amass {
        subtype: "Goblin".into(),
        token: "token.goblin_army".into(),
        count: count.into(),
    }
}

fn dies(effects: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::dies(TriggerSubject::This),
        intervening_if: None,
        program: effects.into(),
    }
}

fn this_power() -> EffectValue {
    ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum)
}

fn along_the_crooked_way() -> CardDefinition {
    let text_box = "When this enchantment enters, return target creature card from your graveyard to your hand.\nWhenever a creature card leaves your graveyard, amass Goblins 1.\n{1}{B}: Goblins and Orcs you control gain menace until end of turn.";
    let goblins_and_orcs = CardPredicate {
        subtypes_any: vec!["Goblin".into(), "Orc".into()],
        ..CardPredicate::default()
    };
    hob_card(
        "hob.along_the_crooked_way",
        "3696d65c-fffd-4685-bb2d-e8769bf476e3",
        "Along the Crooked Way",
        "{2}{B}",
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::enters(vec![Effect::return_to_hand(ObjectSelector::Target(
                    TargetSpec::graveyard_card_you_own(CardPredicate::creature()),
                ))]),
                Ability::Triggered {
                    condition: TriggerCondition::LeavesGraveyard {
                        whose: Actor::You,
                        predicate: CardPredicate::creature(),
                        per: Per::Object,
                    },
                    intervening_if: None,
                    program: vec![amass_goblins(1)].into(),
                },
            ],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{B}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(goblins_and_orcs),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Menace])),
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn azog_morias_ruin() -> CardDefinition {
    let text_box = "When Azog enters, destroy up to one other target creature. Its controller amasses Goblins X, where X is that creature's power. If you controlled that creature, draw a card. (To amass Goblins X, that player puts X +1/+1 counters on an Army they control. It's also a Goblin. If they don't control an Army, they create a 0/0 black Goblin Army creature token first.)";
    let other = TargetSpec::creature();
    hob_creature(
        "hob.azog_morias_ruin",
        "135da718-affc-46ba-be57-c12c23b54dad",
        "Azog, Moria's Ruin",
        "{2}{B}",
        &["Goblin", "Soldier"],
        (1, 3),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    min: 0,
                    ..TargetRequirement::another(other.clone())
                },
                effects: vec![
                    Effect::destroy(ObjectSelector::Target(other.clone())),
                    Effect::ForPlayer {
                        player: PlayerSelector::TargetController,
                        effects: vec![amass_goblins(
                            ObjectSelector::Target(other)
                                .property(ObjectProperty::Power, Aggregate::Sum),
                        )],
                    },
                    Effect::If {
                        condition: Condition::target_controlled_by(Actor::You),
                        then: vec![Effect::draw_cards(1.into())],
                        otherwise: Vec::new(),
                    },
                ],
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn down_down_to_goblin_town() -> CardDefinition {
    let text_box = "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after IV.)\nI — Target opponent reveals their hand. You choose a nonland card from it. That player discards that card.\nII — Amass Goblins 1. (Put a +1/+1 counter on an Army you control. It's also a Goblin. If you don't control an Army, create a 0/0 black Goblin Army creature token first.)\nIII, IV — Target opponent loses 1 life and you gain 1 life.";
    let drain = || {
        vec![Effect::TargetClause {
            requirement: TargetRequirement::one(TargetSpec::opponent()),
            effects: vec![
                Effect::LoseLife {
                    player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                    amount: 1.into(),
                },
                Effect::gain_life(1),
            ],
        }]
    };
    hob_card(
        "hob.down_down_to_goblin_town",
        "b72e193c-e030-4936-9b79-c636eff750e1",
        "Down, Down to Goblin-town",
        "{2}{B}",
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(
                    1,
                    vec![Effect::RevealHandDiscardChosen {
                        target: TargetSpec::opponent(),
                        predicate: CardPredicate::nonland(),
                        optional: false,
                    }],
                ),
                Ability::chapter(2, vec![amass_goblins(1)]),
                Ability::chapter(3, drain()),
                Ability::chapter(4, drain()),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn gathering_of_darkness() -> CardDefinition {
    let text_box = "Return up to one target creature card from your graveyard to your hand.\nAmass Goblins 3. (Put three +1/+1 counters on an Army you control. It's also a Goblin. If you don't control an Army, create a 0/0 black Goblin Army creature token first.)";
    let card = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    hob_card(
        "hob.gathering_of_darkness",
        "2ce066be-e5ad-4b93-8245-1b5018990d03",
        "Gathering of Darkness",
        "{3}{B}",
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, card.clone()),
                    effects: vec![Effect::return_to_hand(ObjectSelector::Target(card))],
                },
                amass_goblins(3),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn rage_into_the_valley() -> CardDefinition {
    let text_box = "You draw a card and lose 1 life.\nAmass Goblins 2. (Put two +1/+1 counters on an Army you control. It's also a Goblin. If you don't control an Army, create a 0/0 black Goblin Army creature token first.)";
    hob_card(
        "hob.rage_into_the_valley",
        "8651958c-3b94-47a9-a751-faf8f6236a42",
        "Rage into the Valley",
        "{2}{B}",
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::draw_cards(1.into()),
                Effect::LoseLife {
                    player: PlayerSelector::You,
                    amount: 1.into(),
                },
                amass_goblins(2),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn rhovanion_rampager() -> CardDefinition {
    let text_box = "Whenever this creature attacks, you may sacrifice another creature. If you do, put a number of +1/+1 counters on this creature equal to the sacrificed creature's power.\nWhen this creature dies, amass Goblins X, where X is this creature's power. (Put X +1/+1 counters on an Army you control. It's also a Goblin. If you don't control an Army, create a 0/0 black Goblin Army creature token first.)";
    hob_creature(
        "hob.rhovanion_rampager",
        "5ee45a5e-3650-47b3-8d31-6b1de9e27a14",
        "Rhovanion Rampager",
        "{2}{B}",
        &["Wolf"],
        (3, 2),
        PrintedCharacteristics {
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    program: vec![
                        Effect::may_sacrifice(CardPredicate::creature(), true),
                        Effect::if_you_do(vec![Effect::put_counters(
                            ObjectSelector::This,
                            CounterKind::PlusOnePlusOne,
                            ObjectSelector::Moved.property(ObjectProperty::Power, Aggregate::Sum),
                        )]),
                    ]
                    .into(),
                },
                dies(vec![amass_goblins(this_power())]),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn bothersome_noisemaker() -> CardDefinition {
    let text_box = "Whenever you cast a noncreature spell, amass Goblins 1. (Put a +1/+1 counter on an Army you control. It's also a Goblin. If you don't control an Army, create a 0/0 black Goblin Army creature token first.)";
    hob_creature(
        "hob.bothersome_noisemaker",
        "cb25b11a-6bf5-4a9a-b60f-d4dcac3816d6",
        "Bothersome Noisemaker",
        "{1}{R}",
        &["Goblin", "Bard"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                intervening_if: None,
                program: vec![amass_goblins(1)].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn goblin_town_flunkies() -> CardDefinition {
    let text_box = "Haste\nWhen this creature enters, amass Goblins 1. (Put a +1/+1 counter on an Army you control. It's also a Goblin. If you don't control an Army, create a 0/0 black Goblin Army creature token first.)";
    hob_creature(
        "hob.goblin_town_flunkies",
        "ccff7382-8609-494c-aeee-cd1436456dd0",
        "Goblin-town Flunkies",
        "{1}{R}",
        &["Goblin", "Soldier"],
        (1, 1),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Haste]),
            abilities: vec![Ability::enters(vec![amass_goblins(1)])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn misty_mountains_raider() -> CardDefinition {
    let text_box = "Whenever you attack, amass Goblins 2. (Put two +1/+1 counters on an Army you control. It's also a Goblin. If you don't control an Army, create a 0/0 black Goblin Army creature token first.)";
    hob_creature(
        "hob.misty_mountains_raider",
        "6dff14cd-b60b-48f4-9d9f-c9019b55df4c",
        "Misty Mountains Raider",
        "{4}{R}",
        &["Goblin", "Soldier"],
        (4, 4),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(
                    TriggerSubject::you_control(CardPredicate::creature()),
                    Per::Batch,
                ),
                intervening_if: None,
                program: vec![amass_goblins(2)].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn bolg_of_the_north() -> CardDefinition {
    let text_box = "When Bolg enters, you may sacrifice another creature. When you do, Bolg deals damage equal to that creature's power to another target creature. If excess damage was dealt this way, amass Goblins X, where X is that excess damage. (Put X +1/+1 counters on an Army you control. It's also a Goblin. If you don't control an Army, create a 0/0 black Goblin Army creature token first.)";
    let other = TargetSpec::creature();
    hob_creature(
        "hob.bolg_of_the_north",
        "7b2d2a7f-88e0-45a9-8579-a6736bcd66eb",
        "Bolg of the North",
        "{3}{B}{R}",
        &["Goblin", "Soldier"],
        (5, 5),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            abilities: vec![Ability::enters(vec![
                Effect::may_sacrifice(CardPredicate::creature(), true),
                Effect::if_you_do(vec![Effect::WhenYouDo {
                    x: Some(Box::new(
                        ObjectSelector::Moved.property(ObjectProperty::Power, Aggregate::Sum),
                    )),
                    program: vec![Effect::TargetClause {
                        requirement: TargetRequirement::another(other.clone()),
                        effects: vec![
                            Effect::deal_damage(EffectValue::X, ObjectSelector::Target(other)),
                            Effect::If {
                                condition: Condition::compare(
                                    EffectValue::ExcessDamage,
                                    CompareOp::Gt,
                                    0,
                                ),
                                then: vec![amass_goblins(EffectValue::ExcessDamage)],
                                otherwise: Vec::new(),
                            },
                        ],
                    }]
                    .into(),
                }]),
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn fearsome_goblin_pair() -> CardDefinition {
    let text_box = "When this creature dies, amass Goblins 4. (Put four +1/+1 counters on an Army you control. It's also a Goblin. If you don't control an Army, create a 0/0 black Goblin Army creature token first.)";
    hob_creature(
        "hob.fearsome_goblin_pair",
        "2efe2dc7-3eaa-47f6-b1ae-f974c4a8ae79",
        "Fearsome Goblin Pair",
        "{2}{B/R}",
        &["Goblin", "Soldier"],
        (1, 1),
        PrintedCharacteristics {
            abilities: vec![dies(vec![amass_goblins(4)])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn goblin_plate_mail() -> CardDefinition {
    let text_box = "When this Equipment enters, amass Goblins 1, then attach this Equipment to the amassed Army. (To amass Goblins 1, put a +1/+1 counter on an Army you control. It's also a Goblin. If you don't control an Army, create a 0/0 black Goblin Army creature token first.)\nEquipped creature gets +1/+0 and has menace.\nEquip {4}";
    hob_artifact(
        "hob.goblin_plate_mail",
        "cb982607-da37-4894-91a5-cf6307d4d703",
        "Goblin Plate Mail",
        "{1}{B/R}",
        (&[], &["Equipment"]),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![
                amass_goblins(1),
                Effect::attach(ObjectSelector::Amassed),
            ])],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::pump(1, 0),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Menace])),
                ],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{4}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn old_fat_spider_cant_see_me() -> CardDefinition {
    let text_box = "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after IV.)\nI — Target creature you control gains hexproof for as long as this Saga remains on the battlefield.\nII — Prevent all damage that would be dealt by up to one target creature for as long as this Saga remains on the battlefield.\nIII, IV — Draw a card.";
    let while_here = |requirement: TargetRequirement, modification: Modification<EffectValue>| {
        let spec = requirement.spec.clone();
        vec![Effect::TargetClause {
            requirement,
            effects: vec![Effect::ApplyContinuous {
                affected: ObjectSelector::Target(spec),
                modification,
                duration: EffectDuration::WhileSourceOnBattlefield,
            }],
        }]
    };
    CardDefinition {
        key: "hob.old_fat_spider_cant_see_me",
        scryfall_id: "4a865cea-f947-4736-8ace-ba478fceeb22",
        printed: PrintedCharacteristics {
            name: "Old Fat Spider Can't See Me".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            text_box: text_box.into(),
            abilities: vec![
                Ability::chapter(
                    1,
                    while_here(
                        TargetRequirement::one(TargetSpec::creature_you_control()),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
                    ),
                ),
                Ability::chapter(
                    2,
                    while_here(
                        TargetRequirement::up_to(1, TargetSpec::creature()),
                        Modification::replacement(ReplacementEffect::ModifyDamage {
                            source: DamageSource::This,
                            recipient: DamageRecipient::any(),
                            combat: None,
                            transform: DamageTransform::PreventAll,
                        }),
                    ),
                ),
                Ability::chapter(3, vec![Effect::draw_cards(EffectValue::Fixed(1))]),
                Ability::chapter(4, vec![Effect::draw_cards(EffectValue::Fixed(1))]),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dain_ironfoot() -> CardDefinition {
    let text_box = "When Dáin enters, create a colorless Equipment artifact token named Axe with \"Equipped creature gets +1/+0\" and equip {2}. When you do, attach it to target creature you control.\nWhenever Dáin attacks, each equipped attacking creature gains double strike until end of turn.";
    hob_creature(
        "hob.dain_ironfoot",
        "7112e460-9160-4535-ad94-93f1f4ac04cf",
        "Dáin Ironfoot",
        "{2}{R}",
        &["Dwarf", "Warrior"],
        (1, 4),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            abilities: vec![
                // CR 603.12: one reflexive trigger attaches every Axe created
                // this way, so a doubled creation still asks for one target.
                Ability::enters(vec![
                    Effect::create_tokens("token.axe", 1),
                    Effect::If {
                        condition: Condition::at_least(ObjectSelector::CreatedThisWay.count(), 1),
                        then: vec![
                            Effect::Remember {
                                what: ObjectSelector::CreatedThisWay,
                            },
                            Effect::WhenYouDo {
                                x: None,
                                program:
                                    vec![Effect::Attach {
                                        attachment: ObjectSelector::Remembered,
                                        what: ObjectSelector::Target(
                                            TargetSpec::creature_you_control(),
                                        ),
                                        optional: false,
                                    }]
                                    .into(),
                            },
                        ],
                        otherwise: vec![],
                    },
                ]),
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    program: vec![Effect::until_end_of_turn(
                        ObjectSelector::Each {
                            clause: ObjectClause::permanent(CardPredicate {
                                attacking: true,
                                equipped: true,
                                ..CardPredicate::creature()
                            }),
                            controller: None,
                            except: None,
                            max_mana_value: None,
                            exact_mana_value: None,
                        },
                        Modification::AddKeywords(Keywords::of(&[Keyword::DoubleStrike])),
                    )]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn the_eagles_are_coming() -> CardDefinition {
    let text_box = "Kicker {2}{W}{W} (You may pay an additional {2}{W}{W} as you cast this spell.)\nChoose target creature you own. If this spell was kicked, instead choose any number of target creatures you own. Return each chosen creature to your hand. At the beginning of the next upkeep, create a 4/4 white Bird Soldier creature token with flying for each creature returned to your hand this way.";
    let creature_you_own = TargetSpec::permanent_you_own(CardPredicate::creature());
    CardDefinition {
        key: "hob.the_eagles_are_coming",
        scryfall_id: "0bda1b62-47fc-42c2-a841-ccad8ea0db48",
        printed: PrintedCharacteristics {
            name: "The Eagles Are Coming!".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Instant]),
            additional_costs: vec![AdditionalCost::kicker(ManaCost::parse("{2}{W}{W}"))],
            targeting: vec![TargetRequirement {
                up_to_if_kicked: Some(TargetRequirement::ANY_NUMBER),
                ..TargetRequirement::one(creature_you_own.clone())
            }],
            spell_effects: vec![
                Effect::return_to_hand(ObjectSelector::Targets(creature_you_own)),
                // CR 603.7c: the count is fixed now; returned tokens count
                // even after they cease to exist.
                Effect::CreateDelayedTrigger {
                    intervening_if: None,
                    event: DelayedEvent::Upkeep,
                    frequency: DelayedFrequency::Once,
                    expiry: DelayedExpiry::Never,
                    remember: None,
                    x: Some(Box::new(EffectValue::Objects {
                        of: Box::new(ObjectSelector::Moved),
                        in_zone: Some(ZoneType::Hand),
                    })),
                    program: vec![Effect::create_tokens(
                        "token.bird_soldier_4_4_w_flying",
                        EffectValue::X,
                    )]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gandalf_wandering_wizard() -> CardDefinition {
    let text_box = "Ward {3} (Whenever this creature becomes the target of a spell or ability an opponent controls, counter it unless that player pays {3}.)\n{6}: Gandalf's owner shuffles him into their library and draws three cards.";
    hob_creature(
        "hob.gandalf_wandering_wizard",
        "1f8403a2-849c-4a59-b0ed-c8803995028d",
        "Gandalf, Wandering Wizard",
        "{4}{U}",
        &["Avatar", "Wizard"],
        (4, 5),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            statics: vec![StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse(
                "{3}",
            )))],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{6}"),
                effects: vec![
                    Effect::move_to(ObjectSelector::This, ZoneType::Library),
                    Effect::DrawCards {
                        who: PlayerSelector::SourceOwner,
                        count: 3.into(),
                    },
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn gandalf_spark_starter() -> CardDefinition {
    let text_box = "Reach\nWhen Gandalf enters, he deals 3 damage divided as you choose among one, two, or three targets.";
    let any_target = TargetSpec::any_target();
    hob_creature(
        "hob.gandalf_spark_starter",
        "7c5c6f1c-35cf-4172-b5a1-b73222b0723b",
        "Gandalf, Spark Starter",
        "{4}{R}{R}",
        &["Avatar", "Wizard"],
        (4, 3),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            keywords: Keywords::of(&[Keyword::Reach]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    min: 1,
                    max: 3,
                    division: Some(EffectValue::Fixed(3)),
                    ..TargetRequirement::one(any_target.clone())
                },
                effects: vec![Effect::deal_damage(
                    EffectValue::TargetDivision,
                    ObjectSelector::Targets(any_target),
                )],
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn head_of_the_hunt() -> CardDefinition {
    let text_box = "Flash\nIf a creature an opponent controls would die, exile it instead. When you do, create a 2/2 green Wolf creature token.";
    hob_creature(
        "hob.head_of_the_hunt",
        "3ffe34d4-72f4-4562-a948-8909b9321e59",
        "Head of the Hunt",
        "{2}{B}{B}",
        &["Wolf"],
        (4, 3),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash]),
            replacement_effects: vec![ReplacementEffect::ExileIfWouldDie {
                whose: Whose::controlled_by(Actor::Opponent),
                predicate: CardPredicate::creature(),
                then: vec![Effect::create_tokens("token.wolf_2_2_g", 1)],
                linked: false,
                gain_life: 0,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

/// Recruit: "Draw a card, then discard a card. If you discarded a nonland
/// card, create a 1/1 white Human Soldier creature token." The discard binds
/// the cards discarded this way, read as they last existed, so a discard
/// another effect exiles instead still counts.
fn recruit() -> Vec<Effect> {
    vec![
        Effect::draw_cards(1.into()),
        Effect::discard(),
        Effect::If {
            condition: Condition::CardsThisWayMatch(CardPredicate::nonland()),
            then: vec![Effect::create_tokens("token.human_soldier", 1)],
            otherwise: vec![],
        },
    ]
}

/// "Whenever this creature enters or attacks, [effects]."
fn enters_or_attacks(effects: Vec<Effect>) -> Vec<Ability> {
    vec![
        Ability::enters(effects.clone()),
        Ability::Triggered {
            condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
            intervening_if: None,
            program: effects.into(),
        },
    ]
}

/// "Target creature ... If that creature would die this turn, exile it instead."
fn exile_if_it_dies(creature: TargetSpec) -> Effect {
    Effect::until_end_of_turn(
        ObjectSelector::Target(creature),
        Modification::replacement(ReplacementEffect::exile_this_instead_of_dying()),
    )
}

fn hob_equipment(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    (supertypes, equip): (&[&str], &str),
    (abilities, modifications): (Vec<Ability>, Vec<Modification<EffectValue>>),
    text_box: &str,
) -> CardDefinition {
    hob_artifact(
        key,
        scryfall_id,
        name,
        cost,
        (supertypes, &["Equipment"]),
        PrintedCharacteristics {
            abilities,
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                modifications,
            )],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse(equip))],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn hob_saga(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    chapters: Vec<Vec<Effect>>,
    text_box: &str,
) -> CardDefinition {
    hob_card(
        key,
        scryfall_id,
        name,
        cost,
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: chapters
                .into_iter()
                .zip(1..)
                .map(|(effects, chapter)| Ability::chapter(chapter, effects))
                .collect(),
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn long_bodied_grey_dog() -> CardDefinition {
    let text_box = "Flash\nReach\nWhen this creature enters, create a tapped Treasure token. (It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")";
    hob_creature(
        "hob.long_bodied_grey_dog",
        "d1a1e520-1fe2-4529-8afb-c187bb80da3c",
        "Long-Bodied Grey Dog",
        "{3}",
        &["Dog"],
        (2, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash, Keyword::Reach]),
            abilities: vec![Ability::enters(vec![Effect::CreateToken {
                token: "token.treasure".into(),
                count: 1.into(),
                tapped_and_attacking: false,
                tapped: true,
                base_pt: None,
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn celebrate_the_mountain_king() -> CardDefinition {
    let text_box = "When this enchantment enters, for each opponent, exile up to one target nonland permanent that player controls until this enchantment leaves the battlefield.\nWhen this enchantment enters, recruit. (Draw a card, then discard a card. If you discarded a nonland card, create a 1/1 white Human Soldier creature token.)";
    // In a two-player game "for each opponent" names the one opponent.
    let permanent = TargetSpec::permanent_opponent_controls(CardPredicate::nonland());
    hob_card(
        "hob.celebrate_the_mountain_king",
        "42fbd61d-e1a6-465d-b1a3-f5ee0869d3af",
        "Celebrate the Mountain-king",
        "{3}{W}",
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::enters(vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, permanent.clone()),
                    effects: vec![Effect::exile_linked(
                        ObjectSelector::Target(permanent),
                        LinkedExile::UntilSourceLeaves,
                    )],
                }]),
                Ability::enters(recruit()),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn dwarven_shortsword() -> CardDefinition {
    let text_box = "When this Equipment enters, create a 2/2 red Dwarf creature token, then attach this Equipment to it.\nEquipped creature gets +1/+2.\nEquip {2} ({2}: Attach to target creature you control. Equip only as a sorcery.)";
    // A doubled creation makes two Dwarves; the Equipment attaches to one.
    let attach = Effect::select_cards(
        ObjectSelector::CreatedThisWay,
        CardPredicate::creature(),
        1,
        EffectValue::Fixed(1),
        vec![Effect::attach(ObjectSelector::Selected)],
        vec![],
    );
    hob_equipment(
        "hob.dwarven_shortsword",
        "f2341cf3-4d2c-4a4f-9aea-8834104a8910",
        "Dwarven Shortsword",
        "{3}{W}",
        (&[], "{2}"),
        (
            vec![Ability::enters(vec![
                Effect::create_tokens("token.dwarf_2_2_r", 1),
                attach,
            ])],
            vec![Modification::pump(1, 2)],
        ),
        text_box,
    )
}

fn esgaroth_garrison() -> CardDefinition {
    let text_box = "Esgaroth Garrison's power is equal to the number of creatures you control.\nWhen this creature enters, recruit. (Draw a card, then discard a card. If you discarded a nonland card, create a 1/1 white Human Soldier creature token.)";
    let mut card = hob_creature(
        "hob.esgaroth_garrison",
        "573f67b0-6ce8-4857-a703-4a5728640736",
        "Esgaroth Garrison",
        "{4}{W}",
        &["Human", "Soldier"],
        (0, 5),
        PrintedCharacteristics {
            statics: vec![StaticAbility::cda(vec![Modification::SetBasePt {
                power: Some(creatures_you_control().count()),
                toughness: None,
            }])],
            abilities: vec![Ability::enters(recruit())],
            text_box: text_box.into(),
            ..Default::default()
        },
    );
    // A characteristic-defining power prints as `*` (CR 208.2a).
    card.printed.power = None;
    card
}

fn iron_hills_blacksmith() -> CardDefinition {
    let text_box = "Double strike\nWhen this creature enters, create a colorless Equipment artifact token named Axe with \"Equipped creature gets +1/+0\" and equip {2}.";
    hob_creature(
        "hob.iron_hills_blacksmith",
        "370e09c2-36c5-4662-8350-1db798afad3e",
        "Iron Hills Blacksmith",
        "{1}{W}",
        &["Dwarf", "Artificer"],
        (1, 1),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::DoubleStrike]),
            abilities: vec![Ability::enters(vec![Effect::create_tokens("token.axe", 1)])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn lake_town_lookout() -> CardDefinition {
    let text_box = "When this creature dies, recruit. (Draw a card, then discard a card. If you discarded a nonland card, create a 1/1 white Human Soldier creature token.)";
    hob_creature(
        "hob.lake_town_lookout",
        "178c4cf6-6b11-40e4-9673-c560d6818a6b",
        "Lake-town Lookout",
        "{W}",
        &["Human", "Scout"],
        (1, 1),
        PrintedCharacteristics {
            abilities: vec![dies(recruit())],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn the_mountain_kings_return() -> CardDefinition {
    let text_box = "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after III.)\nI — Recruit. (Draw a card, then discard a card. If you discarded a nonland card, create a 1/1 white Human Soldier creature token.)\nII — Return target creature card with mana value 3 or less from your graveyard to the battlefield.\nIII — Put a +1/+1 counter on up to one target creature.";
    let small_creature = TargetSpec::graveyard_card_you_own(CardPredicate {
        max_mana_value: Some(3),
        ..CardPredicate::creature()
    });
    hob_saga(
        "hob.the_mountain_kings_return",
        "68f4893d-e9a5-4f89-ade3-9ab78a834ad5",
        "The Mountain-king's Return",
        "{2}{W}",
        vec![
            recruit(),
            vec![Effect::put_onto_battlefield(
                ObjectSelector::Target(small_creature),
                false,
            )],
            vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, TargetSpec::creature()),
                effects: vec![plus_one_counter(ObjectSelector::Target(
                    TargetSpec::creature(),
                ))],
            }],
        ],
        text_box,
    )
}

fn great_gilded_boat() -> CardDefinition {
    let text_box = "Whenever you attack, recruit. (Draw a card, then discard a card. If you discarded a nonland card, create a 1/1 white Human Soldier creature token.)\nCrew 2 (Tap any number of creatures you control with total power 2 or more: This Vehicle becomes an artifact creature until end of turn.)";
    hob_artifact(
        "hob.great_gilded_boat",
        "b2fb3995-5b43-4776-88b2-346d353edee0",
        "Great Gilded Boat",
        "{2}{U}",
        (&[], &["Vehicle"]),
        PrintedCharacteristics {
            power: Some(4),
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(
                    TriggerSubject::you_control(CardPredicate::creature()),
                    Per::Batch,
                ),
                intervening_if: None,
                program: recruit().into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::crew(2)],
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::BecomeCreature,
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn long_lake_nuisance() -> CardDefinition {
    let text_box = "Flying\nWhen this creature enters, recruit. (Draw a card, then discard a card. If you discarded a nonland card, create a 1/1 white Human Soldier creature token.)";
    hob_creature(
        "hob.long_lake_nuisance",
        "cd5af94d-6321-4834-8e5f-e5d0261b3ef3",
        "Long Lake Nuisance",
        "{3}{U}",
        &["Bird"],
        (3, 1),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(recruit())],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn roll_roll_roll_roll() -> CardDefinition {
    let text_box = "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after IV.)\nI, II, III, IV — Exile up to one target creature or land you control. If you do, return it to the battlefield under its owner's control at the beginning of the next end step.";
    let creature_or_land = TargetSpec::permanent_you_control(CardPredicate {
        card_types_any: vec![CardType::Creature, CardType::Land],
        ..CardPredicate::default()
    });
    let chapter = vec![Effect::TargetClause {
        requirement: TargetRequirement::up_to(1, creature_or_land.clone()),
        effects: vec![
            Effect::exile(ObjectSelector::Target(creature_or_land)),
            Effect::if_you_do(vec![Effect::at_next_end_step(
                ObjectSelector::Moved,
                vec![Effect::return_to_owner(
                    ObjectSelector::Remembered,
                    false,
                    None,
                )],
            )]),
        ],
    }];
    hob_saga(
        "hob.roll_roll_roll_roll",
        "a2e4099e-86bd-461f-87fa-7f7850ae7eec",
        "Roll-Roll-Roll-Roll",
        "{2}{U}",
        vec![chapter; 4],
        text_box,
    )
}

fn sound_the_trumpets() -> CardDefinition {
    let text_box = "Counter target spell. If that spell's mana value was 2 or less, recruit. (Draw a card, then discard a card. If you discarded a nonland card, create a 1/1 white Human Soldier creature token.)";
    let spell = || ObjectSelector::Target(TargetSpec::spell());
    hob_instant(
        "hob.sound_the_trumpets",
        "dd32a1dd-3541-4572-a717-1deabc14b827",
        "Sound the Trumpets",
        "{1}{U}{U}",
        text_box,
        vec![
            Effect::Counter {
                what: spell(),
                exile_if: None,
            },
            Effect::If {
                condition: Condition::compare(
                    spell().property(ObjectProperty::ManaValue, Aggregate::Sum),
                    CompareOp::Le,
                    2,
                ),
                then: recruit(),
                otherwise: vec![],
            },
        ],
    )
}

fn gnashing_of_teeth() -> CardDefinition {
    let text_box = "Choose one —\n• Target creature gets -5/-5 until end of turn. If that creature would die this turn, exile it instead.\n• Creatures target player controls get -1/-1 until end of turn.";
    let creature = TargetSpec::creature();
    hob_card(
        "hob.gnashing_of_teeth",
        "5d485d70-c7b9-40a4-9089-5e7f1c2b9213",
        "Gnashing of Teeth",
        "{1}{B}{B}",
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::Modal(Modes {
                modes: vec![
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(creature.clone()),
                        effects: vec![
                            Effect::until_end_of_turn(
                                ObjectSelector::Target(creature.clone()),
                                Modification::pump(-5, -5),
                            ),
                            exile_if_it_dies(creature),
                        ],
                    }],
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(TargetSpec::player()),
                        effects: vec![Effect::until_end_of_turn(
                            ObjectSelector::each_controlled_by(
                                BoundController::TargetPlayer,
                                CardPredicate::creature(),
                            ),
                            Modification::pump(-1, -1),
                        )],
                    }],
                ],
                ..Default::default()
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn the_sackville_bagginses() -> CardDefinition {
    let text_box = "When The Sackville-Bagginses enter, you may sacrifice another creature or artifact. If you do, draw a card and create a Treasure token.\nWhenever you sacrifice a token, target opponent loses 1 life.";
    let creature_or_artifact = CardPredicate {
        card_types_any: vec![CardType::Creature, CardType::Artifact],
        ..CardPredicate::default()
    };
    hob_creature(
        "hob.the_sackville_bagginses",
        "ed87b471-79f9-45ec-9188-69e970f6121e",
        "The Sackville-Bagginses",
        "{1}{B}",
        &["Halfling", "Citizen"],
        (2, 2),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            abilities: vec![
                Ability::enters(vec![
                    Effect::may_sacrifice(creature_or_artifact, true),
                    Effect::if_you_do(vec![
                        Effect::draw_cards(1.into()),
                        Effect::create_tokens("token.treasure", 1),
                    ]),
                ]),
                Ability::Triggered {
                    condition: TriggerCondition::Sacrificed {
                        subject: TriggerSubject::you_control(CardPredicate::token()),
                    },
                    intervening_if: None,
                    program: vec![Effect::LoseLife {
                        player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                        amount: 1.into(),
                    }]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn the_misty_mountains_cold() -> CardDefinition {
    let text_box = "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after IV.)\nI, II, III, IV — Create a Treasure token. Then if you control four or more Treasures, sacrifice this Saga. If you do, create a 6/6 red Dragon creature token with flying. (A Treasure token is an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")";
    let treasures = ObjectSelector::each_you_control(CardPredicate::subtype("Treasure")).count();
    let chapter = vec![
        Effect::create_tokens("token.treasure", 1),
        Effect::If {
            condition: Condition::at_least(treasures, 4),
            then: vec![
                Effect::sacrifice_this(),
                Effect::if_you_do(vec![Effect::create_tokens("token.dragon_6_6_r_flying", 1)]),
            ],
            otherwise: vec![],
        },
    ];
    hob_saga(
        "hob.the_misty_mountains_cold",
        "3d5f35ff-4146-4844-9da5-031461cc8c05",
        "The Misty Mountains Cold",
        "{2}{R}",
        vec![chapter; 4],
        text_box,
    )
}

fn pinecone_strike() -> CardDefinition {
    let text_box = "Choose one or both —\n• Pinecone Strike deals 3 damage to target creature. If that creature would die this turn, exile it instead.\n• Destroy target artifact token.";
    let creature = TargetSpec::creature();
    let artifact_token = TargetSpec::permanent(CardPredicate {
        token: true,
        ..CardPredicate::card_type(CardType::Artifact)
    });
    hob_instant(
        "hob.pinecone_strike",
        "ea174cea-40e5-424e-9734-e39aae6c6b17",
        "Pinecone Strike",
        "{1}{R}",
        text_box,
        vec![Effect::Modal(Modes {
            min: 1,
            up_to: Some(2.into()),
            unchosen: false,
            unchosen_this_turn: false,
            when_kicked: None,
            costs: Vec::new(),
            modes: vec![
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(creature.clone()),
                    effects: vec![
                        Effect::deal_damage(3, ObjectSelector::Target(creature.clone())),
                        exile_if_it_dies(creature),
                    ],
                }],
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(artifact_token.clone()),
                    effects: vec![Effect::destroy(ObjectSelector::Target(artifact_token))],
                }],
            ],
        })],
    )
}

fn ragged_short_spear() -> CardDefinition {
    let text_box = "When this Equipment enters, you may discard a card. If you do, draw two cards.\nEquipped creature gets +2/+0.\nEquip {3} ({3}: Attach to target creature you control. Equip only as a sorcery.)";
    hob_equipment(
        "hob.ragged_short_spear",
        "7bf81a8b-52ad-49f5-a3d4-22613cad3a3d",
        "Ragged Short Spear",
        "{1}{R}",
        (&[], "{3}"),
        (
            vec![Ability::enters(vec![Effect::may_discard(
                1,
                vec![Effect::draw_cards(2.into())],
            )])],
            vec![Modification::pump(2, 0)],
        ),
        text_box,
    )
}

fn stone_giant_of_high_pass() -> CardDefinition {
    let text_box = "Whenever this creature enters or attacks, create a 3/1 colorless Wall artifact creature token with defender named Stone Boulder.\n{2}{R}, Sacrifice an artifact: This creature deals 4 damage to any target.";
    hob_creature(
        "hob.stone_giant_of_high_pass",
        "5f4f4683-ffd2-447a-932b-276f7fa17cca",
        "Stone-Giant of High Pass",
        "{5}{R}{R}",
        &["Giant"],
        (7, 7),
        PrintedCharacteristics {
            abilities: enters_or_attacks(vec![Effect::create_tokens("token.stone_boulder", 1)]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{R}"),
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    count: 1,
                    predicate: CardPredicate::card_type(CardType::Artifact),
                    another: false,
                    attached_to_source: false,
                })],
                effects: vec![Effect::deal_damage(
                    4,
                    ObjectSelector::Target(TargetSpec::any_target()),
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn bards_company() -> CardDefinition {
    let text_box = "You may cast this spell as though it had flash if you control a Human.\nOther creatures you control get +1/+1.\nWhenever this creature enters or attacks, recruit. (Draw a card, then discard a card. If you discarded a nonland card, create a 1/1 white Human Soldier creature token.)";
    hob_creature(
        "hob.bards_company",
        "d14aa2ff-7bbd-47a6-8e36-481e56302a62",
        "Bard's Company",
        "{2}{W}{U}",
        &["Human", "Citizen"],
        (2, 3),
        PrintedCharacteristics {
            statics: vec![
                StaticAbility::FlashIf(Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate::subtype("Human")).count(),
                    1,
                )),
                StaticAbility::continuous(
                    StaticScope::other_you_control(CardPredicate::creature()),
                    None,
                    vec![Modification::pump(1, 1)],
                ),
            ],
            abilities: enters_or_attacks(recruit()),
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn mirkwood_nurturer() -> CardDefinition {
    let text_box = "When this creature enters, return up to one other target permanent you control to its owner's hand. If you do, put a +1/+1 counter on this creature.";
    let permanent = TargetSpec::permanent_you_control(CardPredicate::permanent());
    hob_creature(
        "hob.mirkwood_nurturer",
        "704b45e4-566e-40f6-a33a-9151018b44e5",
        "Mirkwood Nurturer",
        "{2}{G/U}",
        &["Elf", "Ranger"],
        (3, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    another: true,
                    ..TargetRequirement::up_to(1, permanent.clone())
                },
                effects: vec![
                    Effect::return_to_hand(ObjectSelector::Target(permanent)),
                    Effect::if_you_do(vec![plus_one_counter(ObjectSelector::This)]),
                ],
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn patient_instructor() -> CardDefinition {
    let text_box = "Vigilance\nWhen this creature enters, recruit. (Draw a card, then discard a card. If you discarded a nonland card, create a 1/1 white Human Soldier creature token.)";
    hob_creature(
        "hob.patient_instructor",
        "e4800508-8bb9-41bb-8712-b55fba7a80a5",
        "Patient Instructor",
        "{2}{W/U}",
        &["Human", "Citizen"],
        (2, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![Ability::enters(recruit())],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn silvan_reveler() -> CardDefinition {
    let text_box = "When this creature enters, draw a card, then discard a card. If you discard a land card this way, put it from your graveyard onto the battlefield tapped.\nLandfall — Whenever a land you control enters, you may pay {1}{G}{U}. If you do, return this card from your graveyard to your hand.";
    let land = CardPredicate::card_type(CardType::Land);
    // "From your graveyard": a discarded land another effect put elsewhere stays there.
    let discarded_land = || ObjectSelector::CardsThisWay.matching(land.clone());
    hob_creature(
        "hob.silvan_reveler",
        "c71b74fb-fb0c-4953-b536-7a3f283c6918",
        "Silvan Reveler",
        "{2}{G}{U}",
        &["Elf", "Citizen"],
        (3, 2),
        PrintedCharacteristics {
            abilities: vec![
                Ability::enters(vec![
                    Effect::draw_cards(1.into()),
                    Effect::discard(),
                    Effect::If {
                        condition: Condition::at_least(
                            EffectValue::Objects {
                                of: Box::new(discarded_land()),
                                in_zone: Some(ZoneType::Graveyard),
                            },
                            1,
                        ),
                        then: vec![Effect::put_onto_battlefield(discarded_land(), true)],
                        otherwise: vec![],
                    },
                ]),
                Ability::Triggered {
                    condition: TriggerCondition::InGraveyard {
                        condition: Box::new(TriggerCondition::EntersTheBattlefield {
                            subject: TriggerSubject::you_control(land.clone()),
                            per: managym_state::ability::Per::Object,
                        }),
                    },
                    intervening_if: None,
                    program: vec![Effect::OptionalPayment {
                        cost: PaymentCost::Mana(ManaCost::parse("{1}{G}{U}")),
                        if_paid: vec![Effect::return_to_hand(ObjectSelector::This)],
                        if_declined: vec![],
                    }]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn the_black_arrow() -> CardDefinition {
    let text_box = "Flash\nWhen The Black Arrow enters, it deals 1 damage to any target. If a Dragon is dealt damage this way, destroy it.\nEquipped creature gets +1/+1 and has reach.\nEquip {1} ({1}: Attach to target creature you control. Equip only as a sorcery.)";
    let mut card = hob_equipment(
        "hob.the_black_arrow",
        "ab181190-d53d-4972-8cd5-8e54b45f2276",
        "The Black Arrow",
        "{3}",
        (&["Legendary"], "{1}"),
        (
            vec![Ability::enters(vec![
                Effect::deal_damage(1, ObjectSelector::Target(TargetSpec::any_target())),
                Effect::destroy(
                    ObjectSelector::DamagedThisWay.matching(CardPredicate::subtype("Dragon")),
                ),
            ])],
            vec![
                Modification::pump(1, 1),
                Modification::AddKeywords(Keywords::of(&[Keyword::Reach])),
            ],
        ),
        text_box,
    );
    card.printed.keywords = Keywords::of(&[Keyword::Flash]);
    card
}

const STORIED: &str = "Storied (If you control three or more artifacts, legendaries, and/or Sagas, you have an enduring story for the rest of the game.)";

/// A legendary storied Dwarf (CR 702.195) with the rest of its printed text.
fn storied_dwarf(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    subtypes: &[&str],
    power_toughness: (i32, i32),
    mut printed: PrintedCharacteristics,
) -> CardDefinition {
    printed.keywords.insert(Keyword::Storied);
    hob_creature(
        key,
        scryfall_id,
        name,
        cost,
        subtypes,
        power_toughness,
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            ..printed
        },
    )
}

/// "As long as you have an enduring story, [this] gets/has [modifications]."
fn with_enduring_story(
    scope: StaticScope,
    modifications: Vec<Modification<EffectValue>>,
) -> StaticAbility {
    StaticAbility::continuous(scope, Some(Condition::HasEnduringStory), modifications)
}

fn dwarf() -> CardPredicate {
    CardPredicate::subtype("Dwarf")
}

fn dwarven_mauler() -> CardDefinition {
    hob_creature(
        "hob.dwarven_mauler",
        "bd0f0415-43af-4f5d-8999-853c5d42780d",
        "Dwarven Mauler",
        "{R}",
        &["Dwarf", "Warrior"],
        (2, 1),
        PrintedCharacteristics {
            statics: vec![CostModification::reduce(CostSubject::equip(), 2)
                .if_targets(CostTarget::This)
                .into()],
            text_box:
                "Equip abilities you activate that target this creature cost {2} less to activate."
                    .into(),
            ..Default::default()
        },
    )
}

fn kili_the_resourceful() -> CardDefinition {
    let text_box = format!(
        "{STORIED}\nAs long as you have an enduring story, you may pay {{0}} rather than pay the equip cost of the first equip ability you activate each turn.\nWhenever another Dwarf or Equipment you control enters, draw a card. This ability triggers only once each turn."
    );
    storied_dwarf(
        "hob.kili_the_resourceful",
        "1805532f-6d99-47d0-9529-5f5831a7fdc8",
        "Kíli the Resourceful",
        "{1}{W}",
        &["Dwarf", "Scout"],
        (1, 2),
        PrintedCharacteristics {
            text_box: text_box.into(),
            statics: vec![
                CostModification::alternative(CostSubject::equip(), ManaCost::default())
                    .when(Condition::AllOf(vec![
                        Condition::not(Condition::this_turn_at_least(
                            PlayerSelector::You,
                            TurnCount::EquipActivations,
                            1,
                        )),
                        Condition::HasEnduringStory,
                    ]))
                    .into(),
            ],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::another_you_control(CardPredicate {
                            subtypes_any: vec!["Dwarf".into(), "Equipment".into()],
                            ..Default::default()
                        }),
                        per: managym_state::ability::Per::Object,
                    }),
                },
                intervening_if: None,
                program: vec![Effect::draw_cards(EffectValue::Fixed(1))].into(),
            }],
            ..Default::default()
        },
    )
}

fn elrond_moon_reader() -> CardDefinition {
    let text_box = "Whenever you activate an ability of a creature, draw a card. This ability triggers only once each turn.\n{5}{U}{U}: Exile up to two other target nonland permanents you control. Return those cards to the battlefield under their owner's control at the beginning of the next end step.";
    let yours = TargetSpec::permanent_you_control(CardPredicate::nonland());
    hob_creature(
        "hob.elrond_moon_reader",
        "fbcb310c-be73-46f8-8e65-8632454ccc6e",
        "Elrond, Moon-Reader",
        "{2}{U}",
        &["Elf", "Noble"],
        (3, 3),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::ActivatesAbility {
                        who: Actor::You,
                        source: CardPredicate::creature(),
                    }),
                },
                intervening_if: None,
                program: vec![Effect::draw_cards(EffectValue::Fixed(1))].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}{U}{U}"),
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        another: true,
                        ..TargetRequirement::up_to(2, yours.clone())
                    },
                    effects: vec![
                        Effect::exile(ObjectSelector::Targets(yours)),
                        Effect::at_next_end_step(
                            ObjectSelector::Moved,
                            vec![Effect::return_to_owner(
                                ObjectSelector::Remembered,
                                false,
                                None,
                            )],
                        ),
                    ],
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn great_fierce_bee() -> CardDefinition {
    let text_box = "Flying\nWhenever one or more other creatures die, scry 1. (Look at the top card of your library. You may put that card on the bottom.)";
    hob_creature(
        "hob.great_fierce_bee",
        "9d9ef88f-d208-4788-9553-cd672b3be1fe",
        "Great Fierce Bee",
        "{2}{B}",
        &["Insect"],
        (2, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::another(CardPredicate::creature()),
                    per: Per::Batch,
                },
                intervening_if: None,
                program: vec![Effect::Scry { count: 1 }].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn desert_were_worm() -> CardDefinition {
    let text_box = "This creature gets +2/+0 for each Mountain you control.\nWhenever you attack with creatures with total power 12 or greater for the first time each turn, untap all attacking creatures. After this phase, there is an additional combat phase.";
    let mountains = ObjectSelector::each_you_control(CardPredicate::subtype("Mountain")).count();
    hob_creature(
        "hob.desert_were_worm",
        "fc12c22a-11ff-4fb0-bc42-dd8490b8efb7",
        "Desert Were-Worm",
        "{4}{R}{R}",
        &["Dragon", "Wurm"],
        (0, 5),
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                None,
                vec![Modification::ModifyPt {
                    power: mountains.times(2),
                    toughness: EffectValue::Fixed(0),
                }],
            )],
            abilities: vec![Ability::Triggered {
                // "For the first time each turn" counts the player's attacks
                // before this creature was on the battlefield too.
                condition: TriggerCondition::Attacks {
                    subject: TriggerSubject::you_control(CardPredicate::creature()),
                    per: Per::Batch,
                    attackers: AttackSize::TotalPowerAtLeast(12),
                    attacked: Actor::AnyPlayer,
                    attacked_kind: Default::default(),
                    nth: Some(1),
                },
                intervening_if: None,
                program: vec![
                    Effect::Untap {
                        what: ObjectSelector::each(ObjectClause::permanent(CardPredicate {
                            attacking: true,
                            ..CardPredicate::creature()
                        })),
                    },
                    Effect::AdditionalCombatPhase { attackers: None },
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

/// "a Goblin, Orc, or Army".
fn goblin_orc_or_army() -> CardPredicate {
    CardPredicate {
        subtypes_any: vec!["Goblin".into(), "Orc".into(), "Army".into()],
        ..Default::default()
    }
}

fn the_great_goblin() -> CardDefinition {
    let text_box = "Whenever you put one or more counters on a Goblin, Orc, or Army you control, The Great Goblin deals 2 damage to target opponent.\nWhenever another Goblin, Orc, or Army you control dies, exile the top card of your library. You may play it until the end of your next turn.";
    hob_creature(
        "hob.the_great_goblin",
        "78d8f53e-537d-4eaa-99e3-cac57fa53d22",
        "The Great Goblin",
        "{1}{B/R}{B/R}",
        &["Goblin", "Noble"],
        (3, 2),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::PutsCountersOn {
                        who: Actor::You,
                        kind: None,
                        subject: TriggerSubject::you_control(goblin_orc_or_army()),
                        per: managym_state::ability::Per::Object,
                    },
                    intervening_if: None,
                    program: vec![Effect::deal_damage(
                        2,
                        ObjectSelector::Target(TargetSpec::opponent()),
                    )]
                    .into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::another_you_control(
                        goblin_orc_or_army(),
                    )),
                    intervening_if: None,
                    program: Effect::exile_top_to_play(1, PlayDuration::ThroughYourNextTurn).into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn ori_keeper_of_songs() -> CardDefinition {
    let text_box = format!(
        "{STORIED}\nAs long as you have an enduring story, Ori gets +1/+0 and has vigilance."
    );
    storied_dwarf(
        "hob.ori_keeper_of_songs",
        "c5727af5-a487-4b16-8278-81c3c928c417",
        "Ori, Keeper of Songs",
        "{2}{W}",
        &["Dwarf", "Bard"],
        (3, 3),
        PrintedCharacteristics {
            text_box: text_box.into(),
            statics: vec![with_enduring_story(
                StaticScope::This,
                vec![
                    Modification::pump(1, 0),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Vigilance])),
                ],
            )],
            ..Default::default()
        },
    )
}

fn bombur_gentle_dreamer() -> CardDefinition {
    let text_box = format!(
        "{STORIED}\nBombur doesn't untap during your untap step unless you have an enduring story."
    );
    storied_dwarf(
        "hob.bombur_gentle_dreamer",
        "63c317e7-432c-4817-8db4-3670a1d84be3",
        "Bombur, Gentle Dreamer",
        "{2}{R}",
        &["Dwarf", "Bard"],
        (5, 3),
        PrintedCharacteristics {
            text_box: text_box.into(),
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::This,
                kind: Restriction::DoesntUntap,
                unless: Some(Condition::HasEnduringStory),
            })],
            ..Default::default()
        },
    )
}

fn oin_the_brave() -> CardDefinition {
    let text_box = format!("{STORIED}\nAs long as you have an enduring story, Óin gets +1/+0 and has haste.\n{{1}}, {{T}}, Discard a card: Draw a card.");
    storied_dwarf(
        "hob.oin_the_brave",
        "9984b9ef-e81c-48f4-aa33-0504171a2d3c",
        "Óin the Brave",
        "{1}{R}",
        &["Dwarf", "Warrior"],
        (1, 3),
        PrintedCharacteristics {
            text_box: text_box.into(),
            statics: vec![with_enduring_story(
                StaticScope::This,
                vec![
                    Modification::pump(1, 0),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                ],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}"),
                costs: vec![PaymentCost::source(How::Tapped), PaymentCost::Discard],
                effects: vec![Effect::draw_cards(1.into())],
                ..Default::default()
            }],
            ..Default::default()
        },
    )
}

fn fili_the_pathfinder() -> CardDefinition {
    let text_box = format!("{STORIED}\nAs long as you have an enduring story, creatures you control get +1/+1.\nWhenever Fíli or another nontoken Dwarf you control enters, create a 2/2 red Dwarf creature token.");
    storied_dwarf(
        "hob.fili_the_pathfinder",
        "b02142f3-5e55-40dc-a02c-9113fb7d763c",
        "Fíli the Pathfinder",
        "{3}{W}",
        &["Dwarf", "Scout"],
        (2, 2),
        PrintedCharacteristics {
            text_box: text_box.into(),
            statics: vec![with_enduring_story(
                StaticScope::you_control(CardPredicate::creature()),
                vec![Modification::pump(1, 1)],
            )],
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate {
                    subtype: Some("Dwarf".into()),
                    ..CardPredicate::nontoken()
                }),
                vec![Effect::create_tokens("token.dwarf_2_2_r", 1)],
            )],
            ..Default::default()
        },
    )
}

fn thorin_oakenshield() -> CardDefinition {
    let text_box = format!("Trample\n{STORIED}\nAs long as you have an enduring story, artifacts and creatures you control have ward {{1}}.");
    storied_dwarf(
        "hob.thorin_oakenshield",
        "c7e18609-d1ed-4829-be11-f2ce2cfcbc49",
        "Thorin Oakenshield",
        "{R}{W}",
        &["Dwarf", "Noble"],
        (3, 2),
        PrintedCharacteristics {
            text_box: text_box.into(),
            keywords: Keywords::of(&[Keyword::Trample]),
            statics: vec![with_enduring_story(
                StaticScope::you_control(CardPredicate {
                    card_types_any: vec![CardType::Artifact, CardType::Creature],
                    ..Default::default()
                }),
                vec![Modification::GrantStatic(Box::new(StaticAbility::Ward(
                    PaymentCost::Mana(ManaCost::parse("{1}")),
                )))],
            )],
            ..Default::default()
        },
    )
}

fn balin_loremaster() -> CardDefinition {
    let text_box = format!("{STORIED}\nWhenever Balin or another Dwarf you control enters, you may discard your hand. Draw X cards, where X is the number of cards discarded this way. If you have an enduring story, Balin deals X damage to each opponent.");
    let discarded = || EffectValue::Objects {
        of: Box::new(ObjectSelector::CardsThisWay),
        in_zone: None,
    };
    storied_dwarf(
        "hob.balin_loremaster",
        "42d7ca7b-c983-40fd-ad57-59f6972bb375",
        "Balin, Loremaster",
        "{3}{R}{R}",
        &["Dwarf", "Bard"],
        (4, 4),
        PrintedCharacteristics {
            text_box: text_box.into(),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(dwarf()),
                vec![Effect::choose_one(vec![
                    vec![
                        Effect::DiscardHand {
                            who: PlayerSelector::You,
                        },
                        Effect::draw_cards(discarded()),
                        Effect::If {
                            condition: Condition::HasEnduringStory,
                            then: vec![Effect::DealDamageToPlayer {
                                by: None,
                                player: PlayerSelector::EachOpponent,
                                amount: discarded(),
                            }],
                            otherwise: Vec::new(),
                        },
                    ],
                    vec![],
                ])],
            )],
            ..Default::default()
        },
    )
}

fn smaug_wicked_worm() -> CardDefinition {
    let text_box = "Flying\nWhen Smaug enters, create X tapped Treasure tokens, where X is the number of artifacts your opponents control.\nWhenever you cast a spell, if mana from a Treasure was spent to cast it, you draw a card and lose 1 life.";
    hob_creature(
        "hob.smaug_wicked_worm",
        "19cc91f0-e724-41ac-b6d8-9a293bd63b42",
        "Smaug, Wicked Worm",
        "{3}{B}{R}",
        &["Dragon"],
        (5, 5),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![
                Ability::enters(vec![Effect::CreateToken {
                    token: "token.treasure".into(),
                    count: ObjectSelector::each(ObjectClause::permanent_opponent_controls(
                        CardPredicate::card_type(CardType::Artifact),
                    ))
                    .count(),
                    tapped_and_attacking: false,
                    tapped: true,
                    base_pt: None,
                }]),
                Ability::Triggered {
                    condition: TriggerCondition::casts(Actor::You, CardPredicate::default()),
                    intervening_if: Some(Condition::TriggeringSpellManaFrom(
                        CardPredicate::subtype("Treasure"),
                    )),
                    program: vec![
                        Effect::draw_cards(1.into()),
                        Effect::LoseLife {
                            player: PlayerSelector::You,
                            amount: 1.into(),
                        },
                    ]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn woodland_weavemaster() -> CardDefinition {
    let text_box = "Vigilance\nWhenever another Elf you control enters, this creature gets +1/+1 until end of turn.\n{T}: Add X mana of any one color, where X is this creature's power. Spend this mana only to cast Elf spells and activate abilities of Elf sources.";
    hob_creature(
        "hob.woodland_weavemaster",
        "fe2b4bcf-56de-44d3-83af-aeb27f82c25e",
        "Woodland Weavemaster",
        "{1}{G}",
        &["Elf", "Druid"],
        (1, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(CardPredicate::subtype("Elf")),
                vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(1, 1),
                )],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::AddOneColorManaValue {
                    amount: ObjectSelector::This
                        .property(ObjectProperty::Power, Aggregate::Sum)
                        .non_negative(),
                    chosen_color: false,
                    creature_purposes: vec![],
                    restriction: Some(ManaRestriction::only(["Elf"], ["Elf"])),
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn bolgs_company() -> CardDefinition {
    let text_box = "This creature has haste as long as you control another Goblin.\n{T}, Sacrifice another Goblin: Add {B}{R}.";
    hob_creature(
        "hob.bolgs_company",
        "ea3f5644-f7e3-40de-ada5-cea2e9113cfb",
        "Bolg's Company",
        "{B}{R}",
        &["Goblin", "Soldier"],
        (2, 2),
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::at_least(
                    ObjectSelector::each_other_you_control(CardPredicate::subtype("Goblin"))
                        .count(),
                    1,
                )),
                vec![Modification::AddKeywords(Keywords::of(&[Keyword::Haste]))],
            )],
            // A mana ability: it sacrifices another Goblin and adds mana
            // without using the stack (CR 605.1a).
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::Sacrifice(SacrificeCost {
                        count: 1,
                        predicate: CardPredicate::subtype("Goblin"),
                        another: true,
                        attached_to_source: false,
                    }),
                ],
                effects: vec![Effect::add_mana(Mana::parse("BR"))],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn dain_lord_of_the_iron_hills() -> CardDefinition {
    let text_box = format!("Vigilance\n{STORIED}\nAs long as you have an enduring story, creatures can't attack you unless their controller pays {{1}} for each of those creatures.");
    storied_dwarf(
        "hob.dain_lord_of_the_iron_hills",
        "99d27749-d16c-45e9-accc-6a01351c17f9",
        "Dáin, Lord of the Iron Hills",
        "{1}{W}",
        &["Dwarf", "Noble"],
        (2, 2),
        PrintedCharacteristics {
            text_box: text_box.into(),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            statics: vec![StaticAbility::AttackTax {
                cost: ManaCost::parse("{1}"),
                condition: Some(Condition::HasEnduringStory),
            }],
            ..Default::default()
        },
    )
}

fn bifur_melodic_rider() -> CardDefinition {
    let text_box = format!("{STORIED}\nWhenever Bifur enters or attacks, put a +1/+1 counter on target creature.\nAs long as you have an enduring story, if a triggered ability of a Dwarf you control triggers, that ability triggers an additional time.");
    storied_dwarf(
        "hob.bifur_melodic_rider",
        "ee88cc80-8fbf-451c-b2b8-09158426c26a",
        "Bifur, Melodic Rider",
        "{4}{R/W}{R/W}",
        &["Dwarf", "Bard"],
        (4, 5),
        PrintedCharacteristics {
            text_box: text_box.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::AnyOf(vec![
                    TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                        per: managym_state::ability::Per::Object,
                    },
                    TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                ]),
                intervening_if: None,
                program: vec![Effect::put_counters(
                    ObjectSelector::Target(TargetSpec::creature()),
                    CounterKind::PlusOnePlusOne,
                    1,
                )]
                .into(),
            }],
            statics: vec![StaticAbility::TriggersAdditionalTime(AdditionalTriggers {
                condition: Some(Condition::HasEnduringStory),
                ..AdditionalTriggers::of(StaticScope::you_control(dwarf()))
            })],
            ..Default::default()
        },
    )
}

fn gollum_riddle_master() -> CardDefinition {
    let text_box = "As Gollum enters, choose odd or even. (Zero is even.)\nWhenever an opponent casts a spell with mana value of the chosen quality, choose one that hasn't been chosen —\n• Put a +1/+1 counter on Gollum.\n• Each opponent loses 2 life and you gain 2 life.\n• Draw a card.";
    hob_creature(
        "hob.gollum_riddle_master",
        "bbdc7e37-c65a-497a-92b7-a30a6e369c71",
        "Gollum, Riddle Master",
        "{1}{B}",
        &["Halfling", "Horror"],
        (3, 1),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            replacement_effects: vec![ReplacementEffect::AsEntersChoose {
                kind: EntryChoiceKind::Parity,
                look_at_opponent_hand: false,
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(
                    Actor::Opponent,
                    CardPredicate::default().with_source(SourceRelation::ChosenParity),
                ),
                intervening_if: None,
                program: TriggerProgram::Modes(Modes {
                    min: 0,
                    up_to: None,
                    unchosen: true,
                    unchosen_this_turn: false,
                    when_kicked: None,
                    costs: Vec::new(),
                    modes: vec![
                        vec![plus_one_counter(ObjectSelector::This)],
                        vec![
                            Effect::LoseLife {
                                player: PlayerSelector::EachOpponent,
                                amount: EffectValue::Fixed(2),
                            },
                            Effect::gain_life(2),
                        ],
                        vec![Effect::draw_cards(1.into())],
                    ],
                }),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn key_to_the_side_door() -> CardDefinition {
    let text_box = "{2}, {T}: Target creature can't be blocked this turn.\n{1}, {T}, Discard a legendary card with the same name as a legendary permanent you control: Draw two cards.";
    let namesake = CardPredicate {
        supertype: Some("Legendary".into()),
        ..CardPredicate::default().with_source(SourceRelation::NamesakeOfLegendaryYouControl)
    };
    hob_artifact(
        "hob.key_to_the_side_door",
        "898c14a2-d897-4341-83ed-eee666df9648",
        "Key to the Side-Door",
        "{1}",
        (&[], &[]),
        PrintedCharacteristics {
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{2}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::creature()),
                        Modification::Restriction(Restriction::CantBeBlocked),
                    )],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{1}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::DiscardMatching(Box::new(namesake)),
                    ],
                    effects: vec![Effect::draw_cards(2.into())],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

/// "for each graveyard with seven or more cards in it".
fn threshold_graveyards() -> EffectValue {
    EffectValue::GraveyardsAtLeast { cards: 7 }
}

fn masters_councillors() -> CardDefinition {
    let text_box = "Vigilance\nThis creature gets +2/+0 for each graveyard with seven or more cards in it.\nWhenever you draw your second card each turn, target player mills three cards. (They put the top three cards of their library into their graveyard.)";
    hob_creature(
        "hob.masters_councillors",
        "addcefdd-e012-4adf-9052-e60376a8d2d3",
        "Master's Councillors",
        "{1}{U}",
        &["Human", "Advisor"],
        (1, 3),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                None,
                vec![Modification::ModifyPt {
                    power: threshold_graveyards().times(2),
                    toughness: EffectValue::Fixed(0),
                }],
            )],
            abilities: vec![second_draw(vec![Effect::MillCards {
                count: 3.into(),
                target: Some(TargetSpec::player()),
                player: None,
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn the_master_of_laketown() -> CardDefinition {
    let text_box = "Deathtouch\nWhenever a player loses life, that player mills that many cards. (Damage causes loss of life.)\nWhen The Master of Lake-town dies, draw a card for each graveyard with seven or more cards in it.";
    hob_creature(
        "hob.the_master_of_laketown",
        "3788ada6-34a9-41af-a31c-2d090550e503",
        "The Master of Lake-town",
        "{1}{B}{B}",
        &["Human", "Advisor"],
        (3, 2),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::LosesLife {
                        who: Actor::AnyPlayer,
                    },
                    intervening_if: None,
                    program: vec![Effect::MillCards {
                        count: EffectValue::TriggeringAmount,
                        target: None,
                        player: Some(PlayerSelector::TriggeringPlayer),
                    }]
                    .into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::This),
                    intervening_if: None,
                    program: vec![Effect::draw_cards(threshold_graveyards())].into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn gleaming_splendor() -> CardDefinition {
    let text_box = "Whenever an opponent draws their second card each turn, you create a Treasure token.\n{2}{W}: Two target players each draw a card.";
    CardDefinition {
        key: "hob.gleaming_splendor",
        scryfall_id: "3b087bd4-bbb7-4963-bdb6-0a700ff19a04",
        printed: PrintedCharacteristics {
            name: "Gleaming Splendor".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Draws {
                    who: Actor::Opponent,
                    nth: Some(2),
                },
                intervening_if: None,
                program: vec![Effect::create_tokens("token.treasure", 1)].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{W}"),
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 2,
                        ..TargetRequirement::up_to(2, TargetSpec::player())
                    },
                    effects: vec![Effect::DrawCards {
                        who: PlayerSelector::TargetClause(0),
                        count: 1.into(),
                    }],
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Ferocious: "while you control a creature with power 4 or greater".
fn controls_power_four() -> Condition {
    Condition::at_least(
        ObjectSelector::each_you_control(CardPredicate {
            min_power: Some(4),
            ..CardPredicate::creature()
        })
        .count(),
        1,
    )
}

/// "Ferocious — Whenever this creature attacks while you control a creature
/// with power 4 or greater, [effects]." The "while" is checked only as the
/// creature attacks, never again on resolution.
fn ferocious_attack(effects: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::ActiveIf {
            active_if: controls_power_four(),
            condition: Box::new(TriggerCondition::attacks(TriggerSubject::This, Per::Object)),
        },
        intervening_if: None,
        program: effects.into(),
    }
}

/// "Whenever you draw your second card each turn, [effects]."
fn second_draw(effects: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::Draws {
            who: Actor::You,
            nth: Some(2),
        },
        intervening_if: None,
        program: effects.into(),
    }
}

fn hob_sorcery(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    text_box: &str,
    printed: PrintedCharacteristics,
) -> CardDefinition {
    hob_card(
        key,
        scryfall_id,
        name,
        cost,
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Sorcery]),
            text_box: text_box.into(),
            ..printed
        },
    )
}

fn hob_enchantment(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    text_box: &str,
    abilities: Vec<Ability>,
) -> CardDefinition {
    hob_card(
        key,
        scryfall_id,
        name,
        cost,
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Enchantment]),
            abilities,
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn belladonna_took() -> CardDefinition {
    let text_box = "Whenever a token you control enters, you gain 1 life if this is the first time this ability has resolved this turn. If it's the second time, draw a card. If it's the third time, put a +1/+1 counter on each creature you control.";
    let on_nth = |n, effect| Effect::OnNthResolutionThisTurn {
        n,
        effect: Box::new(effect),
    };
    hob_creature(
        "hob.belladonna_took",
        "88f0c189-c9ed-4ea3-ae62-3d8ac6c7fecf",
        "Belladonna Took",
        "{1}{W}",
        &["Halfling", "Citizen"],
        (2, 2),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::token()),
                vec![
                    on_nth(1, Effect::gain_life(1)),
                    on_nth(2, Effect::draw_cards(1.into())),
                    on_nth(3, plus_one_counter(creatures_you_control())),
                ],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn lake_town_toymaker() -> CardDefinition {
    let text_box = "At the beginning of combat on your turn, if you've drawn two or more cards this turn, another target creature you control gets +3/+0 and gains first strike until end of turn.";
    hob_creature(
        "hob.lake_town_toymaker",
        "67304269-c595-4cf0-8dbf-fcb2e9e01fe2",
        "Lake-town Toymaker",
        "{3}{W}",
        &["Human", "Artificer"],
        (3, 4),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: Some(Condition::this_turn_at_least(
                    PlayerSelector::You,
                    TurnCount::CardsDrawn,
                    2,
                )),
                program: vec![Effect::another_target(
                    TargetSpec::creature_you_control(),
                    |spec| {
                        vec![
                            Effect::until_end_of_turn(
                                ObjectSelector::Target(spec.clone()),
                                Modification::pump(3, 0),
                            ),
                            Effect::until_end_of_turn(
                                ObjectSelector::Target(spec),
                                Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike])),
                            ),
                        ]
                    },
                )]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn magnificent_end() -> CardDefinition {
    let text_box = "This spell costs {3} less to cast if it targets a tapped creature.\nMagnificent End deals 5 damage to target creature.";
    let mut card = hob_instant(
        "hob.magnificent_end",
        "430c8916-1167-400b-9cad-d301f59d5e5d",
        "Magnificent End",
        "{4}{W}",
        text_box,
        vec![Effect::deal_damage(
            5,
            ObjectSelector::Target(TargetSpec::creature()),
        )],
    );
    card.printed.targeting = vec![TargetRequirement::one(TargetSpec::creature())];
    card.printed.statics = vec![CostModification::reduce(CostSubject::This, 3)
        .if_targets(CostTarget::Matching {
            predicate: CardPredicate {
                tapped: true,
                ..CardPredicate::creature()
            },
            per_counter: None,
        })
        .into()];
    card
}

fn the_queen_of_dale() -> CardDefinition {
    let text_box = "Whenever an opponent casts their first noncreature spell each turn, you recruit. (Draw a card, then discard a card. If you discarded a nonland card, create a 1/1 white Human Soldier creature token.)";
    hob_creature(
        "hob.the_queen_of_dale",
        "c977fb5f-4436-41d0-af68-93b6d05897e5",
        "The Queen of Dale",
        "{1}{W}",
        &["Human", "Noble"],
        (2, 1),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Casts {
                    owner: Default::default(),
                    who: Actor::Opponent,
                    predicate: CardPredicate::noncreature(),
                    nth: Some(1),
                    targets: SpellTargetFilter::Any,
                    cast_from: None, cast_outside_hand: false,
                },
                intervening_if: None,
                program: recruit().into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn lakeshore_apothecary() -> CardDefinition {
    let text_box = "Vigilance\nWhenever you draw your second card each turn, put a +1/+1 counter on this creature.";
    hob_creature(
        "hob.lakeshore_apothecary",
        "abfbb255-a39b-4df5-bfb6-5298584e89f0",
        "Lakeshore Apothecary",
        "{1}{U}",
        &["Human", "Cleric"],
        (1, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![second_draw(vec![plus_one_counter(ObjectSelector::This)])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn the_lord_of_the_eagles() -> CardDefinition {
    let text_box = "Flash\nThis spell costs {X} less to cast, where X is the total power of creatures you control with flying.\nFlying";
    hob_creature(
        "hob.the_lord_of_the_eagles",
        "fa0554fc-9448-4ae2-8712-4f4f7af3c7b4",
        "The Lord of the Eagles",
        "{7}{U}{U}",
        &["Bird", "Noble"],
        (8, 8),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            keywords: Keywords::of(&[Keyword::Flash, Keyword::Flying]),
            statics: vec![CostModification::reduce(
                CostSubject::This,
                ObjectSelector::each_you_control(CardPredicate {
                    keyword: Some(Keyword::Flying),
                    ..CardPredicate::creature()
                })
                .property(ObjectProperty::Power, Aggregate::Sum),
            )
            .into()],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn uncover_the_moon_letters() -> CardDefinition {
    let text_box = "Whenever you cast a noncreature spell, you may draw X cards, where X is the amount of mana spent to cast that spell. If you do, discard two cards.";
    hob_enchantment(
        "hob.uncover_the_moon_letters",
        "79edf5f6-f6b6-4271-bd2a-14a980f30616",
        "Uncover the Moon-Letters",
        "{3}{U}",
        text_box,
        vec![Ability::Triggered {
            condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
            intervening_if: None,
            program: vec![Effect::choose_one(vec![
                vec![
                    Effect::draw_cards(
                        ObjectSelector::Triggering
                            .property(ObjectProperty::ManaSpent, Aggregate::Sum),
                    ),
                    Effect::Discard {
                        what: ObjectSelector::You,
                        count: 2.into(),
                    },
                ],
                vec![],
            ])]
            .into(),
        }],
    )
}

fn desolation_prowler() -> CardDefinition {
    let text_box =
        "Pay 2 life: This creature gets +2/+2 until end of turn. Activate only once each turn.";
    hob_creature(
        "hob.desolation_prowler",
        "63c87009-ff1b-44b9-88b1-e26219094c67",
        "Desolation Prowler",
        "{1}{B}",
        &["Wolf"],
        (2, 2),
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Life(2)],
                restrictions: ActivationRestrictions::once_each_turn(),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(2, 2),
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn dreaded_bat_cloud() -> CardDefinition {
    let text_box =
        "This spell costs {3} less to cast if a creature died this turn.\nFlying, deathtouch";
    hob_creature(
        "hob.dreaded_bat_cloud",
        "67d52db5-597e-46d5-af39-c3a2de107d30",
        "Dreaded Bat-Cloud",
        "{4}{B}",
        &["Bat"],
        (4, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Deathtouch]),
            statics: vec![CostModification::reduce(CostSubject::This, 3)
                .when(Condition::this_turn_at_least(
                    PlayerSelector::EachPlayer,
                    TurnCount::CreaturesDied,
                    1,
                ))
                .into()],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn nighthowl_pursuer() -> CardDefinition {
    let text_box = "Menace (This creature can't be blocked except by two or more creatures.)\nFerocious — Whenever this creature attacks while you control a creature with power 4 or greater, this creature gets +2/+2 until end of turn.";
    hob_creature(
        "hob.nighthowl_pursuer",
        "d3cbe830-7e95-4019-89c4-cfb36bcf00f8",
        "Nighthowl Pursuer",
        "{B}",
        &["Wolf"],
        (1, 1),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![ferocious_attack(vec![Effect::until_end_of_turn(
                ObjectSelector::This,
                Modification::pump(2, 2),
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn ravening_warg() -> CardDefinition {
    let text_box = "Deathtouch\nFerocious — Whenever this creature attacks while you control a creature with power 4 or greater, you gain 2 life.";
    hob_creature(
        "hob.ravening_warg",
        "ea7b5052-b343-466d-879e-2a211657ef0a",
        "Ravening Warg",
        "{1}{B}",
        &["Wolf"],
        (2, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![ferocious_attack(vec![Effect::gain_life(2)])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn stir_up_trouble() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, sacrifice an artifact or creature or pay {4}.\nDestroy target creature.";
    hob_sorcery(
        "hob.stir_up_trouble",
        "fd145e3a-c889-4390-accb-863dbcc845ce",
        "Stir Up Trouble",
        "{B}",
        text_box,
        PrintedCharacteristics {
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::AnyOf(vec![
                PaymentCost::Sacrifice(SacrificeCost {
                    count: 1,
                    predicate: CardPredicate {
                        card_types_any: vec![CardType::Artifact, CardType::Creature],
                        ..Default::default()
                    },
                    another: false,
                    attached_to_source: false,
                }),
                PaymentCost::Mana(ManaCost::parse("{4}")),
            ]))],
            spell_effects: vec![Effect::destroy(ObjectSelector::Target(
                TargetSpec::creature(),
            ))],
            ..Default::default()
        },
    )
}

fn desolation_of_smaug() -> CardDefinition {
    let text_box = "Desolation of Smaug deals 3 damage to each non-Dragon creature.\nAdd four mana in any combination of colors. Spend this mana only to cast Dragon spells.";
    hob_sorcery(
        "hob.desolation_of_smaug",
        "2462358b-52c8-49b2-8d97-d65a9188f8f7",
        "Desolation of Smaug",
        "{2}{R}{R}",
        text_box,
        PrintedCharacteristics {
            spell_effects: vec![
                Effect::deal_damage(
                    3,
                    ObjectSelector::each(ObjectClause::permanent(
                        CardPredicate::creature().and_not(CardPredicate::subtype("Dragon")),
                    )),
                ),
                // Four one-color picks reach every combination with five
                // offers each, instead of one 70-mode choice.
                Effect::Repeat {
                    count: 4.into(),
                    effect: Box::new(Effect::one_mana_of_any_color(Some(ManaRestriction::spell(
                        ["Dragon"],
                    )))),
                },
            ],
            ..Default::default()
        },
    )
}

fn smaug_the_magnificent() -> CardDefinition {
    let text_box = "Flying, haste\nWhenever Smaug attacks, he deals damage equal to the number of Treasures you control to any target.\nAt the beginning of your upkeep, create a Treasure token.";
    hob_creature(
        "hob.smaug_the_magnificent",
        "6a5d8fad-2ffd-4645-8c49-907999b6cecf",
        "Smaug the Magnificent",
        "{2}{R}{R}",
        &["Dragon"],
        (4, 3),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Haste]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    program: vec![Effect::deal_damage(
                        ObjectSelector::each_you_control(CardPredicate::subtype("Treasure"))
                            .count(),
                        ObjectSelector::Target(TargetSpec::any_target()),
                    )]
                    .into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                    intervening_if: None,
                    program: vec![Effect::create_tokens("token.treasure", 1)].into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn dancing_from_dark_to_dawn() -> CardDefinition {
    let text_box = "Whenever you cast a creature spell, put X +1/+1 counters on target creature you control, where X is that spell's mana value.\nLandfall — Whenever a land you control enters, create a 2/2 green Bear creature token.";
    hob_enchantment(
        "hob.dancing_from_dark_to_dawn",
        "550cd0b6-ca61-4db7-9d20-0b68c48066f9",
        "Dancing from Dark to Dawn",
        "{3}{G}{G}",
        text_box,
        vec![
            Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::creature()),
                intervening_if: None,
                program: vec![Effect::put_counters(
                    ObjectSelector::Target(TargetSpec::creature_you_control()),
                    CounterKind::PlusOnePlusOne,
                    ObjectSelector::Triggering.property(ObjectProperty::ManaValue, Aggregate::Sum),
                )]
                .into(),
            },
            landfall(vec![Effect::create_tokens("token.bear_2_2_g", 1)]),
        ],
    )
}

fn nasty_little_rabbit() -> CardDefinition {
    let text_box = "Ferocious — At the beginning of combat on your turn, if you control a creature with power 4 or greater, put a +1/+1 counter on this creature.";
    hob_creature(
        "hob.nasty_little_rabbit",
        "96bc7d25-2828-478a-8fe5-a1f4ede8c9c0",
        "Nasty Little Rabbit",
        "{G}",
        &["Rabbit"],
        (1, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: Some(controls_power_four()),
                program: vec![plus_one_counter(ObjectSelector::This)].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn wargling() -> CardDefinition {
    let text_box = "Ferocious — Whenever this creature attacks while you control a creature with power 4 or greater, until end of turn, this creature gets +1/+0 and creatures you control gain trample.";
    hob_creature(
        "hob.wargling",
        "1ccbf823-846f-4f09-9c67-1deebb5d1d92",
        "Wargling",
        "{1}{G}",
        &["Wolf"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![ferocious_attack(vec![
                Effect::until_end_of_turn(ObjectSelector::This, Modification::pump(1, 0)),
                Effect::until_end_of_turn(
                    creatures_you_control(),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                ),
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn wilderland_scrounger() -> CardDefinition {
    let text_box = "Ferocious — Whenever this creature attacks while you control a creature with power 4 or greater, put a +1/+1 counter on each creature you control.";
    hob_creature(
        "hob.wilderland_scrounger",
        "63078f42-f404-4c61-86be-45d934393b0a",
        "Wilderland Scrounger",
        "{4}{G}",
        &["Wolf"],
        (3, 6),
        PrintedCharacteristics {
            abilities: vec![ferocious_attack(vec![plus_one_counter(
                creatures_you_control(),
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn bard_the_bowman() -> CardDefinition {
    let text_box = "Reach\nWhenever you draw your second card each turn, put a +1/+1 counter on target creature. It gains lifelink until end of turn.";
    let creature = TargetSpec::creature();
    hob_creature(
        "hob.bard_the_bowman",
        "0b84e232-428c-424a-848c-ef95debc6e50",
        "Bard the Bowman",
        "{1}{W}{U}",
        &["Human", "Archer"],
        (1, 3),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            keywords: Keywords::of(&[Keyword::Reach]),
            abilities: vec![second_draw(vec![Effect::TargetClause {
                requirement: TargetRequirement::one(creature.clone()),
                effects: vec![
                    plus_one_counter(ObjectSelector::Target(creature.clone())),
                    Effect::until_end_of_turn(
                        ObjectSelector::Target(creature),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Lifelink])),
                    ),
                ],
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn the_chief_warg() -> CardDefinition {
    let text_box = "Menace (This creature can't be blocked except by two or more creatures.)\nFerocious — Whenever you attack while you control a creature with power 4 or greater, you draw a card and lose 1 life.";
    hob_creature(
        "hob.the_chief_warg",
        "c397a298-bf7f-49d7-a26a-206ccf9e8120",
        "The Chief Warg",
        "{2}{B}{G}",
        &["Wolf"],
        (3, 3),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::ActiveIf {
                    active_if: controls_power_four(),
                    condition: Box::new(TriggerCondition::attacks(
                        TriggerSubject::you_control(CardPredicate::creature()),
                        Per::Batch,
                    )),
                },
                intervening_if: None,
                program: vec![
                    Effect::draw_cards(1.into()),
                    Effect::LoseLife {
                        player: PlayerSelector::You,
                        amount: 1.into(),
                    },
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

/// The HOB tapped duals: "This land enters tapped. {T}: Add {C1} or {C2}.
/// {2}{C1}{C2}, {T}, Sacrifice this land: Put two +1/+1 counters on target
/// [kinds] you control. Activate only as a sorcery."
fn hob_tapped_dual(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    colors: [&str; 2],
    kinds: &[&str],
    text_box: &str,
) -> CardDefinition {
    let [first, second] = colors;
    let kin = TargetSpec::permanent_you_control(CardPredicate {
        subtypes_any: kinds.iter().map(|kind| (*kind).into()).collect(),
        ..Default::default()
    });
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            types: CardTypes::new([CardType::Land]),
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(colors.map(Mana::parse))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse(&format!("{{2}}{{{first}}}{{{second}}}")),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    restrictions: ActivationRestrictions::sorcery(),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::Target(kin),
                        CounterKind::PlusOnePlusOne,
                        2,
                    )],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn elvenkings_halls() -> CardDefinition {
    hob_tapped_dual(
        "hob.elvenkings_halls",
        "cd477096-41b1-4907-9cb3-852cb22c9ba2",
        "Elvenking's Halls",
        ["G", "U"],
        &["Elf"],
        "This land enters tapped.\n{T}: Add {G} or {U}.\n{2}{G}{U}, {T}, Sacrifice this land: Put two +1/+1 counters on target Elf you control. Activate only as a sorcery.",
    )
}

fn goblin_town() -> CardDefinition {
    hob_tapped_dual(
        "hob.goblin_town",
        "d76df9d0-56cf-4351-a5e8-e6ae6fc791d1",
        "Goblin-town",
        ["B", "R"],
        &["Goblin", "Orc"],
        "This land enters tapped.\n{T}: Add {B} or {R}.\n{2}{B}{R}, {T}, Sacrifice this land: Put two +1/+1 counters on target Goblin or Orc you control. Activate only as a sorcery.",
    )
}

fn iron_hills() -> CardDefinition {
    hob_tapped_dual(
        "hob.iron_hills",
        "78045c43-5cbe-48ff-837d-e7c6baac2937",
        "Iron Hills",
        ["R", "W"],
        &["Dwarf"],
        "This land enters tapped.\n{T}: Add {R} or {W}.\n{2}{R}{W}, {T}, Sacrifice this land: Put two +1/+1 counters on target Dwarf you control. Activate only as a sorcery.",
    )
}

fn lake_town() -> CardDefinition {
    hob_tapped_dual(
        "hob.lake_town",
        "2fbd0584-81a7-4c47-8af1-1c8635899a97",
        "Lake-town",
        ["W", "U"],
        &["Human"],
        "This land enters tapped.\n{T}: Add {W} or {U}.\n{2}{W}{U}, {T}, Sacrifice this land: Put two +1/+1 counters on target Human you control. Activate only as a sorcery.",
    )
}

fn mirkwood() -> CardDefinition {
    hob_tapped_dual(
        "hob.mirkwood",
        "612cf954-f86c-4629-99df-4874d56fded3",
        "Mirkwood",
        ["B", "G"],
        &["Bear", "Spider", "Wolf"],
        "This land enters tapped.\n{T}: Add {B} or {G}.\n{2}{B}{G}, {T}, Sacrifice this land: Put two +1/+1 counters on target Bear, Spider, or Wolf you control. Activate only as a sorcery.",
    )
}

fn the_lonely_mountain() -> CardDefinition {
    let text_box = "({T}: Add {R}.)\nThis land enters tapped unless you control an Equipment.\n{4}{R}, {T}: Create a 2/2 red Dwarf creature token. This ability costs {1} less to activate for each Equipment you control. Activate only as a sorcery.";
    let equipment = CardPredicate::subtype("Equipment");
    CardDefinition {
        key: "hob.the_lonely_mountain",
        scryfall_id: "b39ebc4d-a01a-4401-ab3a-bf6142c93b47",
        printed: PrintedCharacteristics {
            name: "The Lonely Mountain".into(),
            types: CardTypes::new([CardType::Land]),
            subtypes: vec!["Mountain".into()],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("R"),
            }],
            replacement_effects: vec![ReplacementEffect::EntersTappedUnless(
                EntryUnless::Condition(Condition::at_least(
                    ObjectSelector::each_you_control(equipment.clone()).count(),
                    1,
                )),
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}{R}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                cost_modifications: vec![CostModification::reduce(
                    CostSubject::This,
                    ObjectSelector::each_you_control(equipment).count(),
                )],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::create_tokens("token.dwarf_2_2_r", 1)],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn an_unexpected_party() -> CardDefinition {
    let text_box = "As this enchantment enters, choose a creature type.\nCreatures you control of the chosen type get +2/+2.";
    let inset = PrintedCharacteristics {
        name: "At the Door".into(),
        mana_cost: Some(ManaCost::parse("{X}{2}{W}")),
        types: CardTypes::new([CardType::Sorcery]),
        subtypes: vec!["Adventure".into()],
        spell_effects: vec![Effect::create_tokens("token.dwarf_2_2_r", EffectValue::X)],
        text_box: "Create X 2/2 red Dwarf creature tokens. (Then exile this card. You may cast the enchantment later from exile.)".into(),
        ..Default::default()
    };
    hob_card(
        "hob.an_unexpected_party",
        "3aa29fe8-1687-486f-b4df-c04977869ab1",
        "An Unexpected Party",
        "{2}{W}{W}",
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Enchantment]),
            replacement_effects: vec![ReplacementEffect::AsEntersChoose {
                kind: EntryChoiceKind::CreatureType,
                look_at_opponent_hand: false,
            }],
            statics: vec![StaticAbility::continuous(
                StaticScope::you_control(
                    CardPredicate::creature().with_source(SourceRelation::ChosenSubtype),
                ),
                None,
                vec![Modification::pump(2, 2)],
            )],
            inset: Some(InsetSpell::Adventure(inset.into())),
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

/// "[This]'s power and toughness are each equal to the number of lands you
/// control."
fn lands_you_control_pt() -> StaticAbility {
    let lands =
        || ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Land)).count();
    StaticAbility::cda(vec![Modification::SetBasePt {
        power: Some(lands()),
        toughness: Some(lands()),
    }])
}

fn beorns_hospitality() -> CardDefinition {
    let text_box = "Landfall — Whenever a land you control enters, put a +1/+1 counter on target creature you control.\n{5}{G}{G}: This enchantment becomes a Bear creature in addition to its other types and gains \"This creature's power and toughness are each equal to the number of lands you control.\" (This effect doesn't end.)";
    hob_card(
        "hob.beorns_hospitality",
        "153ca57e-30f0-4ad7-ae9d-c55cbf0fd4c9",
        "Beorn's Hospitality",
        "{1}{G}",
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![landfall(vec![plus_one_counter(ObjectSelector::Target(
                TargetSpec::creature_you_control(),
            ))])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}{G}{G}"),
                effects: vec![
                    Effect::indefinitely(ObjectSelector::This, Modification::BecomeCreature),
                    Effect::indefinitely(
                        ObjectSelector::This,
                        Modification::AddSubtypes(vec!["Bear".into()]),
                    ),
                    Effect::indefinitely(
                        ObjectSelector::This,
                        Modification::GrantStatic(Box::new(lands_you_control_pt())),
                    ),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn down_in_the_valley() -> CardDefinition {
    let text_box = "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after IV.)\nI — Search your library for a basic land card, reveal it, put it into your hand, then shuffle.\nII — This Saga gains \"Landfall — Whenever a land you control enters, create a 1/1 green Elf creature token.\"\nIII, IV — Elves you control get +1/+0 and gain vigilance until end of turn.";
    let elves = || {
        Effect::pump_and_grant_until_end_of_turn(
            ObjectSelector::each_you_control(CardPredicate {
                subtype: Some("Elf".into()),
                ..CardPredicate::creature()
            }),
            1,
            0,
            Keyword::Vigilance,
        )
    };
    hob_saga(
        "hob.down_in_the_valley",
        "c8aa5179-475b-4cc8-b21e-205b475eb4cf",
        "Down in the Valley",
        "{2}{G}",
        vec![
            vec![Effect::search_library(
                CardPredicate::basic_land(),
                EffectValue::Fixed(1),
                vec![Effect::return_to_hand(ObjectSelector::Selected)],
            )],
            vec![Effect::indefinitely(
                ObjectSelector::This,
                Modification::GrantTriggered(Box::new(landfall(vec![Effect::create_tokens(
                    "token.elf",
                    1,
                )]))),
            )],
            elves(),
            elves(),
        ],
        text_box,
    )
}

fn dwarven_mattock() -> CardDefinition {
    let text_box = "When this Equipment enters, attach it to target Dwarf you control.\nEquipped creature gets +2/+2 and has ward {1}. (Whenever equipped creature becomes the target of a spell or ability an opponent controls, counter it unless that player pays {1}.)\nEquip {3} ({3}: Attach to target creature you control. Equip only as a sorcery.)";
    hob_equipment(
        "hob.dwarven_mattock",
        "92c6f09d-b525-4e8c-a87c-a74df9dc3b1e",
        "Dwarven Mattock",
        "{2}",
        (&[], "{3}"),
        (
            vec![Ability::enters(vec![Effect::attach(
                ObjectSelector::Target(TargetSpec::permanent_you_control(CardPredicate {
                    subtype: Some("Dwarf".into()),
                    ..CardPredicate::creature()
                })),
            )])],
            vec![
                Modification::pump(2, 2),
                Modification::GrantStatic(Box::new(StaticAbility::Ward(PaymentCost::Mana(
                    ManaCost::parse("{1}"),
                )))),
            ],
        ),
        text_box,
    )
}

fn enchanted_rivers_grasp() -> CardDefinition {
    let text_box = "Enchant creature\nWhen this Aura enters, tap enchanted creature and remove all counters from it.\nEnchanted creature loses all abilities and doesn't untap during its controller's untap step.";
    hob_card(
        "hob.enchanted_rivers_grasp",
        "ad40a4b9-9fab-49c1-8e9f-6e0776966833",
        "Enchanted River's Grasp",
        "{2}{U}",
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            spell_effects: vec![Effect::enchant(TargetSpec::creature())],
            abilities: vec![Ability::enters(vec![
                Effect::tap(ObjectSelector::Attached),
                Effect::RemoveAllCounters {
                    from: ObjectSelector::Attached,
                    kind: None,
                },
            ])],
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::Attached,
                    None,
                    vec![Modification::LoseAllAbilities],
                ),
                StaticAbility::Restriction(StaticRestriction {
                    scope: StaticScope::Attached,
                    kind: Restriction::DoesntUntap,
                    unless: None,
                }),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn galion_elvenkings_butler() -> CardDefinition {
    let text_box = "Whenever Galion attacks, choose up to one other target creature you control. Its base power and toughness become equal to Galion's power and toughness until end of turn.";
    let other = TargetSpec::creature_you_control();
    hob_creature(
        "hob.galion_elvenkings_butler",
        "985bd676-58c4-42c7-a570-1b413e9aa94c",
        "Galion, Elvenking's Butler",
        "{2}{G}{G}",
        &["Elf", "Advisor"],
        (4, 4),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        another: true,
                        ..TargetRequirement::up_to(1, other.clone())
                    },
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(other),
                        Modification::SetBasePt {
                            power: Some(this_power()),
                            toughness: Some(
                                ObjectSelector::This
                                    .property(ObjectProperty::Toughness, Aggregate::Sum),
                            ),
                        },
                    )],
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn gollum_the_abandoned() -> CardDefinition {
    let text_box = "Gollum can't block.\nWhen Gollum enters, exile up to one target card from an opponent's graveyard. Each opponent loses 2 life.\n{2}, Sacrifice an artifact or creature: Return this card from your graveyard to your hand. Activate only as a sorcery.";
    let theirs = TargetSpec::graveyard_card_opponent_owns(CardPredicate::default());
    hob_creature(
        "hob.gollum_the_abandoned",
        "50d91ef3-6f5d-4255-8d47-be731b5dad30",
        "Gollum the Abandoned",
        "{1}{B}",
        &["Halfling", "Horror"],
        (2, 2),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            statics: vec![StaticAbility::restriction(
                StaticScope::This,
                Restriction::CantBlock,
            )],
            abilities: vec![Ability::enters(vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, theirs.clone()),
                    effects: vec![Effect::exile(ObjectSelector::Target(theirs))],
                },
                Effect::LoseLife {
                    player: PlayerSelector::EachOpponent,
                    amount: 2.into(),
                },
            ])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{2}"),
                restrictions: ActivationRestrictions::sorcery(),
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    count: 1,
                    predicate: artifact_or_creature(),
                    another: false,
                    attached_to_source: false,
                })],
                effects: vec![Effect::return_to_hand(ObjectSelector::This)],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn artifact_or_creature() -> CardPredicate {
    CardPredicate {
        card_types_any: vec![CardType::Artifact, CardType::Creature],
        ..CardPredicate::default()
    }
}

fn great_ugly_looking_goblin() -> CardDefinition {
    let text_box = "Each creature you control with a +1/+1 counter on it has menace. (It can't be blocked except by two or more creatures.)";
    let inset = PrintedCharacteristics {
        name: "Clap! Snap!".into(),
        mana_cost: Some(ManaCost::parse("{1}{B}")),
        types: CardTypes::new([CardType::Sorcery]),
        subtypes: vec!["Adventure".into()],
        spell_effects: vec![amass_goblins(2)],
        text_box:
            "Amass Goblins 2. (Then exile this card. You may cast the creature later from exile.)"
                .into(),
        ..Default::default()
    };
    hob_creature(
        "hob.great_ugly_looking_goblin",
        "c87f6004-e1cf-42b2-9647-322bc4939339",
        "Great Ugly-Looking Goblin",
        "{5}{B}",
        &["Goblin", "Soldier"],
        (4, 4),
        PrintedCharacteristics {
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::you_control(CardPredicate {
                    with_counter: Some(CounterKind::PlusOnePlusOne),
                    ..CardPredicate::creature()
                }),
                condition: None,
                keywords: Keywords::of(&[Keyword::Menace]),
            })],
            inset: Some(InsetSpell::Adventure(inset.into())),
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn gundabad_opportunist() -> CardDefinition {
    let text_box = "When this creature enters, exile the top card of your library. Until the end of your next turn, you may play that card.";
    hob_creature(
        "hob.gundabad_opportunist",
        "bc4a60b8-a5bb-4dbf-8d48-95caf757eac3",
        "Gundabad Opportunist",
        "{3}{R}",
        &["Goblin", "Rogue"],
        (4, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(Effect::exile_top_to_play(
                1,
                PlayDuration::ThroughYourNextTurn,
            ))],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn iron_hills_stalwart() -> CardDefinition {
    let text_box = "Reach, trample\nWhen this creature enters, attach target Equipment you control to up to one target creature you control.";
    hob_creature(
        "hob.iron_hills_stalwart",
        "46daa9ac-0ac7-4df9-b9d2-e03ab5b56c72",
        "Iron Hills Stalwart",
        "{4}{R}",
        &["Dwarf", "Warrior"],
        (4, 5),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Trample]),
            abilities: vec![Ability::enters(vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::permanent_you_control(
                        equipment(),
                    )),
                    effects: Vec::new(),
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, TargetSpec::creature_you_control()),
                    effects: vec![Effect::Attach {
                        attachment: ObjectSelector::ClauseTarget(0),
                        what: ObjectSelector::ClauseTarget(1),
                        optional: false,
                    }],
                },
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn mirkwood_pathmaker() -> CardDefinition {
    let text_box = "Mirkwood Pathmaker's power and toughness are each equal to the number of lands you control.";
    hob_card(
        "hob.mirkwood_pathmaker",
        "50fbedc0-bc66-4ffb-87f6-a2df69995091",
        "Mirkwood Pathmaker",
        "{2}{G}",
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Ranger".into()],
            statics: vec![lands_you_control_pt()],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

/// "If this spell was cast from a graveyard, [then]; otherwise [otherwise]."
fn if_cast_from_graveyard(then: Vec<Effect>, otherwise: Vec<Effect>) -> Effect {
    Effect::If {
        condition: Condition::CastFrom {
            zone: Some(ZoneType::Graveyard),
            owner: None,
        },
        then,
        otherwise,
    }
}

/// A HOB sorcery or instant with flashback.
fn hob_flashback_spell(
    (key, scryfall_id): (&'static str, &'static str),
    (name, cost, flashback): (&str, &str, &str),
    card_type: CardType,
    spell_effects: Vec<Effect>,
    text_box: &str,
) -> CardDefinition {
    hob_card(
        key,
        scryfall_id,
        name,
        cost,
        PrintedCharacteristics {
            types: CardTypes::new([card_type]),
            spell_effects,
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse(flashback),
                extra: Vec::new(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn moment_of_glory() -> CardDefinition {
    let text_box = "Put a +1/+1 counter on target creature you control. If this spell was cast from a graveyard, also put a +1/+1 counter on each other creature you control.\nFlashback {4}{W} (You may cast this card from your graveyard for its flashback cost. Then exile it.)";
    hob_flashback_spell(
        (
            "hob.moment_of_glory",
            "0a6a6ff0-b1cd-4b06-bd31-612690094e0e",
        ),
        ("Moment of Glory", "{W}", "{4}{W}"),
        CardType::Sorcery,
        vec![
            plus_one_counter(ObjectSelector::Target(TargetSpec::creature_you_control())),
            if_cast_from_graveyard(
                vec![plus_one_counter(ObjectSelector::Each {
                    clause: ObjectClause::creature_you_control(),
                    controller: None,
                    except: Some(Except::Target),
                    max_mana_value: None,
                    exact_mana_value: None,
                })],
                Vec::new(),
            ),
        ],
        text_box,
    )
}

fn plunder_the_trollshaws() -> CardDefinition {
    let text_box = "Draw a card. If this spell was cast from a graveyard, draw two cards instead.\nFlashback {3}{U} (You may cast this card from your graveyard for its flashback cost. Then exile it.)";
    hob_flashback_spell(
        (
            "hob.plunder_the_trollshaws",
            "afb73190-b9bd-4744-a011-a37cd9c0148d",
        ),
        ("Plunder the Trollshaws", "{1}{U}", "{3}{U}"),
        CardType::Instant,
        vec![if_cast_from_graveyard(
            vec![Effect::draw_cards(2.into())],
            vec![Effect::draw_cards(1.into())],
        )],
        text_box,
    )
}

fn tidings_of_war() -> CardDefinition {
    let text_box = "Amass Goblins 1. If this spell was cast from a graveyard, amass Goblins 3 instead. (To amass Goblins X, put X +1/+1 counters on an Army you control. It's also a Goblin. If you don't control an Army, create a 0/0 black Goblin Army creature token first.)\nFlashback {3}{R} (You may cast this card from your graveyard for its flashback cost. Then exile it.)";
    hob_flashback_spell(
        ("hob.tidings_of_war", "38c16a0a-375e-48cb-9720-dbbc08c603ae"),
        ("Tidings of War", "{R}", "{3}{R}"),
        CardType::Sorcery,
        vec![if_cast_from_graveyard(
            vec![amass_goblins(3)],
            vec![amass_goblins(1)],
        )],
        text_box,
    )
}

fn snowslope_hunter() -> CardDefinition {
    let text_box = "Sacrifice another creature or artifact: Exile the top card of your library. You may play it until the end of your next turn. Activate only during your turn and only once each turn.";
    hob_creature(
        "hob.snowslope_hunter",
        "47666099-ffb2-4d07-a801-70524dba0837",
        "Snowslope Hunter",
        "{2}{R}",
        &["Goblin", "Ranger"],
        (2, 3),
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    count: 1,
                    predicate: artifact_or_creature(),
                    another: true,
                    attached_to_source: false,
                })],
                restrictions: ActivationRestrictions {
                    own_turn_only: true,
                    once_each_turn: true,
                    ..ActivationRestrictions::default()
                },
                effects: Effect::exile_top_to_play(1, PlayDuration::ThroughYourNextTurn),
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn the_notary_hobbits() -> CardDefinition {
    let text_box = "When The Notary Hobbits enter, if they're not a token, create two tokens that are copies of them, except the tokens aren't legendary.\n{T}: Add {C} for each Halfling you control.";
    hob_creature(
        "hob.the_notary_hobbits",
        "d876315f-b269-4254-a517-905c6e927462",
        "The Notary Hobbits",
        "{3}{G}{G}",
        &["Halfling", "Advisor"],
        (1, 1),
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: managym_state::ability::Per::Object,
                },
                intervening_if: Some(Condition::SourceMatches(CardPredicate::nontoken())),
                program: vec![Effect::CreateTokenCopy {
                    count: 2.into(),
                    of: ObjectSelector::This,
                    exceptions: vec![CopyException::Nonlegendary],
                    tapped: false,
                    tapped_and_attacking: false,
                }]
                .into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::AddMana {
                    mana: Mana::parse("C"),
                    amount: ObjectSelector::each_you_control(CardPredicate::subtype("Halfling"))
                        .count(),
                    until_end_of_combat: false,
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}
