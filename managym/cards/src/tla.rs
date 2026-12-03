//! Current TLA cards.
//! Each card is one function returning its engine `CardDefinition`.
use managym_state::ability::{CastFrom, CastManaValue, CastWindow};
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, AttackSize, Condition, DelayedEvent, DelayedExpiry,
        DelayedFrequency, Effect, EffectValue, Except, KeywordAction, LinkedChooser, LinkedExile,
        LinkedGrant, ObjectProperty, ObjectSelector, PaymentCost, Per, PlayWindow, PlayerQuantity,
        PlayerSelector, Scope, SpellTargetFilter, TargetRequirement, TargetSpec, TriggerCondition,
        TriggerSubject, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, ActivationZone, AdditionalCost,
        BlockRestriction, CardDefinition, CardType, CardTypes, DamageRecipient, DamageSource,
        DamageTransform, EntryScope, Keyword, Keywords, ManaAbility, PrintedCharacteristics,
        ReplacementEffect, Restriction, SacrificeCost, SetCharacteristics, SpellCostReduction,
        StaticAbility, StaticKeywordGrant, StaticLandType, StaticRestriction, StaticScope,
        StaticTriggeredGrant, StaticTypeGrant, TargetCostReduction, TriggeredManaAbility,
        TriggeredManaOutput,
    },
    effect::{CopyException, EffectDuration, Modification},
    mana::{Color, Colors, Mana, ManaCost, ManaRestriction},
    payment::How,
    permanent::CounterKind,
    predicate::CardPredicate,
    subtype::SubtypeCategory,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        aang_at_the_crossroads(),
        aang_s_iceberg(),
        aang_s_journey(),
        aang_swift_savior(),
        aang_the_last_airbender(),
        abandon_attachments(),
        abandoned_air_temple(),
        accumulate_wisdom(),
        agna_qel_a(),
        air_nomad_legacy(),
        airbender_ascension(),
        airbender_s_reversal(),
        airbending_lesson(),
        airship_engine_room(),
        allies_at_last(),
        appa_loyal_sky_bison(),
        appa_steadfast_guardian(),
        avatar_aang(),
        avatar_destiny(),
        avatar_enthusiasts(),
        avatar_s_wrath(),
        azula_always_lies(),
        azula_cunning_usurper(),
        azula_on_the_hunt(),
        ba_sing_se(),
        badgermole(),
        badgermole_cub(),
        barrels_of_blasting_jelly(),
        beetle_headed_merchants(),
        beifong_s_bounty_hunters(),
        bender_s_waterskin(),
        benevolent_river_spirit(),
        bitter_work(),
        boar_q_pine(),
        boiling_rock_prison(),
        boiling_rock_rioter(),
        boomerang_basics(),
        bumi_bash(),
        bumi_king_of_three_trials(),
        bumi_unleashed(),
        buzzard_wasp_colony(),
        callous_inspector(),
        canyon_crawler(),
        cat_gator(),
        cat_owl(),
        combustion_man(),
        combustion_technique(),
        compassionate_healer(),
        crashing_wave(),
        crescent_island_temple(),
        cruel_administrator(),
        cunning_maneuver(),
        curious_farm_animals(),
        cycle_of_renewal(),
        dai_li_agents(),
        dai_li_indoctrination(),
        day_of_black_sun(),
        deadly_precision(),
        deserter_s_disciple(),
        destined_confrontation(),
        diligent_zookeeper(),
        dragonfly_swarm(),
        earth_kingdom_general(),
        earth_kingdom_jailer(),
        earth_kingdom_protectors(),
        earth_kingdom_soldier(),
        earth_kings_lieutenant(),
        earth_rumble(),
        earth_rumble_wrestlers(),
        earth_village_ruffians(),
        earthbender_ascension(),
        earthbending_lesson(),
        earthen_ally(),
        elemental_teachings(),
        ember_island_production(),
        energybending(),
        enter_the_avatar_state(),
        fancy_footwork(),
        fatal_fissure(),
        fated_firepower(),
        fire_lord_azula(),
        fire_lord_zuko(),
        fire_nation_attacks(),
        fire_nation_cadets(),
        fire_nation_engineer(),
        fire_nation_palace(),
        fire_nation_raider(),
        fire_nation_warship(),
        fire_navy_trebuchet(),
        fire_sages(),
        firebender_ascension(),
        firebending_lesson(),
        firebending_student(),
        first_time_flyer(),
        flexible_waterbender(),
        flopsie_bumi_s_buddy(),
        foggy_bottom_swamp(),
        foggy_swamp_hunters(),
        foggy_swamp_spirit_keeper(),
        foggy_swamp_vinebender(),
        foggy_swamp_visions(),
        forecasting_fortune_teller(),
        gather_the_white_lotus(),
        geyser_leaper(),
        giant_koi(),
        glider_kids(),
        glider_staff(),
        gran_gran(),
        great_divide_guide(),
        guru_pathik(),
        hakoda_selfless_commander(),
        hama_the_bloodbender(),
        haru_hidden_talent(),
        heartless_act(),
        hei_bai_spirit_of_balance(),
        hermitic_herbalist(),
        hog_monkey(),
        honest_work(),
        how_to_start_a_riot(),
        iguana_parrot(),
        invasion_reinforcements(),
        invasion_submersible(),
        invasion_tactics(),
        iroh_grand_lotus(),
        iroh_s_demonstration(),
        iroh_tea_master(),
        itll_quench_ya(),
        jasmine_dragon_tea_shop(),
        jeong_jeong_the_deserter(),
        jeong_jeongs_deserters(),
        jet_freedom_fighter(),
        jet_s_brainwashing(),
        joo_dee_one_of_many(),
        june_bounty_hunter(),
        katara_bending_prodigy(),
        katara_the_fearless(),
        katara_water_tribe_s_hope(),
        knowledge_seeker(),
        koh_the_face_stealer(),
        kyoshi_battle_fan(),
        kyoshi_island_plaza(),
        kyoshi_village(),
        kyoshi_warriors(),
        leaves_from_the_vine(),
        lo_and_li_twin_tutors(),
        long_feng_grand_secretariat(),
        lost_days(),
        mai_jaded_edge(),
        mai_scornful_striker(),
        master_pakku(),
        master_piandao(),
        meditation_pools(),
        merchant_of_many_hats(),
        messenger_hawk(),
        meteor_sword(),
        misty_palms_oasis(),
        momo_friendly_flier(),
        momo_playful_pet(),
        mongoose_lizard(),
        north_pole_gates(),
        north_pole_patrol(),
        northern_air_temple(),
        obsessive_pursuit(),
        octopus_form(),
        omashu_city(),
        origin_of_metalbending(),
        ostrich_horse(),
        otter_penguin(),
        ozai_s_cruelty(),
        ozai_the_phoenix_king(),
        path_to_redemption(),
        phoenix_fleet_airship(),
        pillar_launch(),
        pirate_peddlers(),
        planetarium_of_wan_shi_tong(),
        platypus_bear(),
        pretending_poxbearers(),
        price_of_freedom(),
        professor_zei_anthropologist(),
        rabaroo_troop(),
        ran_and_shaw(),
        raucous_audience(),
        raven_eagle(),
        razor_rings(),
        realm_of_koh(),
        rebellious_captives(),
        redirect_lightning(),
        rockalanche(),
        rocky_rebuke(),
        rough_rhino_cavalry(),
        rowdy_snowballers(),
        ruinous_waterbending(),
        rumble_arena(),
        saber_tooth_moose_lion(),
        sandbender_scavengers(),
        sandbenders_storm(),
        secret_of_bloodbending(),
        secret_tunnel(),
        seismic_sense(),
        serpent_of_the_pass(),
        serpents_pass(),
        shared_roots(),
        sokka_bold_boomeranger(),
        sokka_lateral_strategist(),
        sokka_s_haiku(),
        sokka_tenacious_tactician(),
        sold_out(),
        solstice_revelations(),
        south_pole_voyager(),
        southern_air_temple(),
        sozins_comet(),
        sparring_dummy(),
        spirit_water_revival(),
        suki_courageous_rescuer(),
        suki_kyoshi_warrior(),
        sun_blessed_peak(),
        sun_warriors(),
        swampsnare_trap(),
        team_avatar(),
        teo_spirited_glider(),
        the_boulder_ready_to_rumble(),
        the_cave_of_two_lovers(),
        the_earth_king(),
        the_fire_nation_drill(),
        the_last_agni_kai(),
        the_legend_of_kuruk(),
        the_legend_of_kyoshi(),
        the_legend_of_roku(),
        the_legend_of_yangchen(),
        the_lion_turtle(),
        the_mechanist_aerial_artisan(),
        the_rise_of_sozin(),
        the_spirit_oasis(),
        the_unagi_of_kyoshi_island(),
        the_walls_of_ba_sing_se(),
        tiger_dillo(),
        tiger_seal(),
        tolls_of_war(),
        toph_hardheaded_teacher(),
        toph_the_blind_bandit(),
        toph_the_first_metalbender(),
        treetop_freedom_fighters(),
        true_ancestry(),
        trusty_boomerang(),
        tundra_tank(),
        turtle_duck(),
        twin_blades(),
        ty_lee_artful_acrobat(),
        ty_lee_chi_blocker(),
        uncle_iroh(),
        united_front(),
        unlucky_cabbage_merchant(),
        vengeful_villagers(),
        vindictive_warden(),
        walltop_sentries(),
        wan_shi_tong_librarian(),
        wandering_musicians(),
        war_balloon(),
        wartime_protestors(),
        water_tribe_captain(),
        water_tribe_rallier(),
        waterbender_ascension(),
        waterbending_lesson(),
        waterbending_scroll(),
        watery_grasp(),
        white_lotus_hideout(),
        white_lotus_reinforcements(),
        white_lotus_tile(),
        wolfbat(),
        yip_yip(),
        yue_the_moon_spirit(),
        yuyan_archers(),
        zhao_ruthless_admiral(),
        zhao_the_moon_slayer(),
        zuko_conflicted(),
        zuko_exiled_prince(),
        zuko_s_conviction(),
        zuko_s_exile(),
    ]
}

fn aang_at_the_crossroads() -> CardDefinition {
    let text_box = "Flying\nWhen Aang enters, look at the top five cards of your library. You may put a creature card with mana value 4 or less from among them onto the battlefield. Put the rest on the bottom of your library in a random order.\nWhen another creature you control leaves the battlefield, transform Aang at the beginning of the next upkeep.";
    let back_text = "Flying\nLand creatures you control have vigilance.\nAt the beginning of combat on your turn, earthbend 2. (Target land you control becomes a 0/0 creature with haste that's still a land. Put two +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped.)";

    CardDefinition {
        key: "tla.aang_at_the_crossroads",
        scryfall_id: "fea89ca0-8070-4f28-9851-994314f9d248",
        printed: PrintedCharacteristics {
            name: "Aang, at the Crossroads".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}{W}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Avatar".into(), "Ally".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::LookAndSelect {
                        max_mana_value: None,
                        random_order: true,
                        reveal: false,
                        to_battlefield: true,
                        look: EffectValue::Fixed(5),
                        min_select: 0,
                        max_select: 1,
                        predicate: CardPredicate {
                            card_type: Some(CardType::Creature),
                            max_mana_value: Some(4),
                            ..Default::default()
                        },
                    }],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::LeavesTheBattlefield {
                        subject: TriggerSubject::another_you_control(CardPredicate::creature()),
                    },
                    effects: vec![Effect::CreateDelayedTrigger {
                        remember: None,
                        event: DelayedEvent::Upkeep,
                        frequency: DelayedFrequency::Once,
                        expiry: DelayedExpiry::Never,
                        effects: vec![Effect::TransformSource],
                    }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Aang, Destined Savior".into(),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Avatar".into(), "Ally".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::YouControl(CardPredicate {
                    card_type: Some(CardType::Land),
                    card_types_any: vec![CardType::Creature],
                    ..Default::default()
                }),
                condition: None,
                keywords: Keywords::of(&[Keyword::Vigilance]),
            })],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                effects: vec![Effect::Earthbend {
                    count: EffectValue::Fixed(2),
                    what: ObjectSelector::Target(TargetSpec::LandYouControl),
                }],
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn aang_s_iceberg() -> CardDefinition {
    let text_box = "Flash\nWhen this enchantment enters, exile up to one other target nonland permanent until this enchantment leaves the battlefield.\nWaterbend {3}: Sacrifice this enchantment. If you do, scry 2. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}.)";

    CardDefinition {
        key: "tla.aang_s_iceberg",
        scryfall_id: "720fbd87-b1c1-4b3b-97a1-46b943b115e3",
        printed: PrintedCharacteristics {
            name: "Aang's Iceberg".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 0,
                        another: true,
                        ..TargetRequirement::one(TargetSpec::Permanent {
                            predicate: CardPredicate::nonland(),
                        })
                    },
                    effects: vec![Effect::exile_linked(
                        ObjectSelector::Target(TargetSpec::Permanent {
                            predicate: CardPredicate::nonland(),
                        }),
                        LinkedExile::UntilSourceLeaves,
                    )],
                }],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}"),
                waterbend: true,
                effects: vec![
                    Effect::sacrifice_this(),
                    Effect::if_you_do(vec![Effect::Scry { count: 2 }]),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn aang_s_journey() -> CardDefinition {
    let text_box = "Kicker {2} (You may pay an additional {2} as you cast this spell.)\nSearch your library for a basic land card. If this spell was kicked, instead search your library for a basic land card and a Shrine card. Reveal those cards, put them into your hand, then shuffle.\nYou gain 2 life.";

    CardDefinition {
        key: "tla.aang_s_journey",
        scryfall_id: "5e51f727-5a9b-4bc7-83a9-dbcf1c933e15",
        printed: PrintedCharacteristics {
            name: "Aang's Journey".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Sorcery]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![
                Effect::If {
                    condition: Condition::Kicked,
                    then: vec![
                        Effect::search_library(
                            CardPredicate::basic_land(),
                            EffectValue::Fixed(1),
                            vec![Effect::return_to_hand(ObjectSelector::Selected)],
                        ),
                        Effect::search_library(
                            CardPredicate {
                                subtype: Some("Shrine".into()),
                                ..Default::default()
                            },
                            EffectValue::Fixed(1),
                            vec![Effect::return_to_hand(ObjectSelector::Selected)],
                        ),
                    ],
                    otherwise: vec![Effect::search_library(
                        CardPredicate::basic_land(),
                        EffectValue::Fixed(1),
                        vec![Effect::return_to_hand(ObjectSelector::Selected)],
                    )],
                },
                Effect::gain_life(2),
            ],
            additional_costs: vec![AdditionalCost::Kicker(ManaCost::parse("{2}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn aang_swift_savior() -> CardDefinition {
    let text_box = "Flash\nFlying\nWhen Aang enters, airbend up to one other target creature or spell. (Exile it. While it's exiled, its owner may cast it for {2} rather than its mana cost.)\nWaterbend {8}: Transform Aang.";
    let back_text = "Reach, trample\nWhenever Aang and La attack, put a +1/+1 counter on each tapped creature you control.";

    CardDefinition {
        key: "tla.aang_swift_savior",
        scryfall_id: "82866a0e-485a-4f7e-8c49-f7d9ff3f4ad4",
        printed: PrintedCharacteristics {
            name: "Aang, Swift Savior".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Avatar".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flash, Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 0,
                        another: true,
                        ..TargetRequirement::one(TargetSpec::CreatureOrSpell)
                    },
                    effects: vec![Effect::Airbend {
                        what: ObjectSelector::Target(TargetSpec::CreatureOrSpell),
                    }],
                }],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                waterbend: true,
                mana_cost: ManaCost::parse("{8}"),
                effects: vec![Effect::TransformSource],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Aang and La, Ocean's Fury".into(),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Avatar".into(), "Spirit".into(), "Ally".into()],
            power: Some(5),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Trample]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                effects: vec![Effect::put_counters(
                    ObjectSelector::each_you_control(CardPredicate {
                        card_type: Some(CardType::Creature),
                        tapped: true,
                        ..Default::default()
                    }),
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn aang_the_last_airbender() -> CardDefinition {
    let text_box = "Flying\nWhen Aang enters, airbend up to one other target nonland permanent. (Exile it. While it's exiled, its owner may cast it for {2} rather than its mana cost.)\nWhenever you cast a Lesson spell, Aang gains lifelink until end of turn.";

    CardDefinition {
        key: "tla.aang_the_last_airbender",
        scryfall_id: "245e008c-e073-443f-9592-6f628c0026ec",
        printed: PrintedCharacteristics {
            name: "Aang, the Last Airbender".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Avatar".into(), "Ally".into()],
            power: Some(3),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement {
                            min: 0,
                            another: true,
                            ..TargetRequirement::one(TargetSpec::Permanent {
                                predicate: CardPredicate::nonland(),
                            })
                        },
                        effects: vec![Effect::Airbend {
                            what: ObjectSelector::Target(TargetSpec::Permanent {
                                predicate: CardPredicate::nonland(),
                            }),
                        }],
                    }],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::casts(
                        Actor::You,
                        CardPredicate {
                            subtype: Some("Lesson".into()),
                            ..Default::default()
                        },
                    ),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Lifelink])),
                    )],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn abandon_attachments() -> CardDefinition {
    let text_box = "You may discard a card. If you do, draw two cards.";

    CardDefinition {
        key: "tla.abandon_attachments",
        scryfall_id: "74ca45a4-97ab-4255-9129-884e8b42b984",
        printed: PrintedCharacteristics {
            name: "Abandon Attachments".into(),
            mana_cost: Some(ManaCost::parse("{1}{U/R}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![Effect::discard_draw(1, 2)],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn abandoned_air_temple() -> CardDefinition {
    let text_box = "This land enters tapped unless you control a basic land.\n{T}: Add {W}.\n{3}{W}, {T}: Put a +1/+1 counter on each creature you control.";

    CardDefinition {
        key: "tla.abandoned_air_temple",
        scryfall_id: "9c0433f9-8f1e-4a19-a83f-a41925f1b1a9",
        printed: PrintedCharacteristics {
            name: "Abandoned Air Temple".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("W"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                mana_cost: ManaCost::parse("{3}{W}"),
                effects: vec![Effect::put_counters(
                    ObjectSelector::each_you_control(CardPredicate {
                        card_type: Some(CardType::Creature),
                        ..Default::default()
                    }),
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
                ..Default::default()
            }],
            replacement_effects: vec![ReplacementEffect::EntersTappedUnless(
                managym_state::card::EntryUnless::Condition(Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate {
                        supertype: Some("basic".into()),
                        card_type: Some(CardType::Land),
                        ..Default::default()
                    })
                    .count(),
                    1,
                )),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn accumulate_wisdom() -> CardDefinition {
    let text_box = "Look at the top three cards of your library. Put one of those cards into your hand and the rest on the bottom of your library in any order. Put each of those cards into your hand instead if there are three or more Lesson cards in your graveyard.";

    CardDefinition {
        key: "tla.accumulate_wisdom",
        scryfall_id: "a6335319-6c92-40d4-ab2d-c06c79049c30",
        printed: PrintedCharacteristics {
            name: "Accumulate Wisdom".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![Effect::If {
                condition: Condition::at_least(
                    ObjectSelector::zone_matching(
                        ZoneType::Graveyard,
                        Actor::You,
                        CardPredicate {
                            subtype: Some("Lesson".into()),
                            ..Default::default()
                        },
                    )
                    .count(),
                    3,
                ),
                then: vec![Effect::PutTopCardsInHand { count: 3 }],
                otherwise: vec![Effect::LookAndSelect {
                    max_mana_value: None,
                    to_battlefield: false,
                    random_order: false,
                    reveal: false,
                    look: EffectValue::Fixed(3),
                    min_select: 1,
                    max_select: 1,
                    predicate: CardPredicate::default(),
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn agna_qel_a() -> CardDefinition {
    let text_box = "This land enters tapped unless you control a basic land.\n{T}: Add {U}.\n{2}{U}, {T}: Draw a card, then discard a card.";

    CardDefinition {
        key: "tla.agna_qel_a",
        scryfall_id: "6b885829-a323-4f7d-87c9-aa4615dcbe5c",
        printed: PrintedCharacteristics {
            name: "Agna Qel'a".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("U"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                mana_cost: ManaCost::parse("{2}{U}"),
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1)), Effect::discard()],
                ..Default::default()
            }],
            replacement_effects: vec![ReplacementEffect::EntersTappedUnless(
                managym_state::card::EntryUnless::Condition(Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate {
                        supertype: Some("basic".into()),
                        card_type: Some(CardType::Land),
                        ..Default::default()
                    })
                    .count(),
                    1,
                )),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn air_nomad_legacy() -> CardDefinition {
    let text_box = "When this enchantment enters, create a Clue token. (It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")\nCreatures you control with flying get +1/+1.";

    CardDefinition {
        key: "tla.air_nomad_legacy",
        scryfall_id: "10874416-fa4c-4aa3-b885-4351d011d208",
        printed: PrintedCharacteristics {
            name: "Air Nomad Legacy".into(),
            mana_cost: Some(ManaCost::parse("{W}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::create_tokens("token.clue", 1)],
            }],
            statics: vec![StaticAbility::continuous(
                StaticScope::YouControl(CardPredicate {
                    keyword: Some(Keyword::Flying),
                    card_type: Some(CardType::Creature),
                    ..Default::default()
                }),
                None,
                vec![Modification::pump(1, 1)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn airbender_ascension() -> CardDefinition {
    let text_box = "When this enchantment enters, airbend up to one target creature.\nWhenever a creature you control enters, put a quest counter on this enchantment.\nAt the beginning of your end step, if this enchantment has four or more quest counters on it, exile up to one target creature you control, then return it to the battlefield under its owner's control.";

    CardDefinition {
        key: "tla.airbender_ascension",
        scryfall_id: "99a90d13-891c-45cc-b1d5-6080ebae5862",
        printed: PrintedCharacteristics {
            name: "Airbender Ascension".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement::up_to(1, TargetSpec::Creature),
                        effects: vec![Effect::Airbend {
                            what: ObjectSelector::Target(TargetSpec::Creature),
                        }],
                    }],
                },
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::you_control(CardPredicate::creature()),
                    },
                    intervening_if: None,
                    effects: vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::Quest,
                        1,
                    )],
                },
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                    intervening_if: Some(Condition::at_least(
                        ObjectSelector::This
                            .property(ObjectProperty::Counters(CounterKind::Quest), Aggregate::Sum),
                        4,
                    )),
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement::up_to(1, TargetSpec::CreatureYouControl),
                        effects: vec![
                            Effect::exile(ObjectSelector::Target(TargetSpec::CreatureYouControl)),
                            Effect::Move {
                                unrevealed: false,
                                face_down: false,
                                library_end: None,
                                what: ObjectSelector::Moved,
                                to: ZoneType::Battlefield,
                                tapped: false,
                                transformed: false,
                                under: Some(PlayerSelector::Owner),
                                with_counter: None,
                                linked: None,
                            },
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

fn airbender_s_reversal() -> CardDefinition {
    let text_box = "Choose one —\n• Destroy target attacking creature.\n• Airbend target creature you control. (Exile it. While it's exiled, its owner may cast it for {2} rather than its mana cost.)";

    CardDefinition {
        key: "tla.airbender_s_reversal",
        scryfall_id: "6b7078e4-2892-4b5f-83ab-90369e0d6dba",
        printed: PrintedCharacteristics {
            name: "Airbender's Reversal".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    vec![Effect::destroy(ObjectSelector::Target(
                        TargetSpec::Permanent {
                            predicate: CardPredicate {
                                attacking: true,
                                card_type: Some(CardType::Creature),
                                ..Default::default()
                            },
                        },
                    ))],
                    vec![Effect::Airbend {
                        what: ObjectSelector::Target(TargetSpec::CreatureYouControl),
                    }],
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn airbending_lesson() -> CardDefinition {
    let text_box = "Airbend target nonland permanent. (Exile it. While it's exiled, its owner may cast it for {2} rather than its mana cost.)\nDraw a card.";

    CardDefinition {
        key: "tla.airbending_lesson",
        scryfall_id: "e2bcd0a6-e94d-4a21-a334-a57459c1b8cc",
        printed: PrintedCharacteristics {
            name: "Airbending Lesson".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![
                Effect::Airbend {
                    what: ObjectSelector::Target(TargetSpec::Permanent {
                        predicate: CardPredicate::nonland(),
                    }),
                },
                Effect::draw_cards(EffectValue::Fixed(1)),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn airship_engine_room() -> CardDefinition {
    let text_box = "This land enters tapped.\n{T}: Add {U} or {R}.\n{4}, {T}, Sacrifice this land: Draw a card.";

    CardDefinition {
        key: "tla.airship_engine_room",
        scryfall_id: "0b98ba34-f251-4bd0-9d75-1d4445be5cfd",
        printed: PrintedCharacteristics {
            name: "Airship Engine Room".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(["U", "R"].map(Mana::parse))],
                    ..Default::default()
                },
            ],
            replacement_effects: vec![ReplacementEffect::EntersTapped],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn allies_at_last() -> CardDefinition {
    let text_box = "Affinity for Allies (This spell costs {1} less to cast for each Ally you control.)\nUp to two target creatures you control each deal damage equal to their power to target creature an opponent controls.";

    CardDefinition {
        key: "tla.allies_at_last",
        scryfall_id: "11a77897-2aba-4a9b-bbe6-1768ca9f12cb",
        printed: PrintedCharacteristics {
            name: "Allies at Last".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::TargetCreaturesDealPowerDamageToLastTarget],
            targeting: vec![
                TargetRequirement {
                    min: 0,
                    max: 2,
                    ..TargetRequirement::one(TargetSpec::CreatureYouControl)
                },
                TargetRequirement::one(TargetSpec::CreatureOpponentControls),
            ],
            statics: vec![StaticAbility::costs_less(
                ObjectSelector::each_you_control(CardPredicate {
                    subtype: Some("Ally".into()),
                    ..Default::default()
                })
                .count(),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn appa_loyal_sky_bison() -> CardDefinition {
    let text_box = "Flying\nWhenever Appa enters or attacks, choose one —\n• Target creature you control gains flying until end of turn.\n• Airbend another target nonland permanent you control. (Exile it. While it's exiled, its owner may cast it for {2} rather than its mana cost.)";
    let modes = || Effect::TriggerModes {
        min: 0,
        up_to: None,
        unchosen: false,
        modes: vec![
            vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::CreatureYouControl),
                Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
            )],
            vec![Effect::TargetClause {
                requirement: TargetRequirement::another(TargetSpec::PermanentYouControl {
                    predicate: CardPredicate::nonland(),
                }),
                effects: vec![Effect::Airbend {
                    what: ObjectSelector::Target(TargetSpec::PermanentYouControl {
                        predicate: CardPredicate::nonland(),
                    }),
                }],
            }],
        ],
    };

    CardDefinition {
        key: "tla.appa_loyal_sky_bison",
        scryfall_id: "a9b2a843-c6fe-4d19-801e-1538e4381ab0",
        printed: PrintedCharacteristics {
            name: "Appa, Loyal Sky Bison".into(),
            mana_cost: Some(ManaCost::parse("{4}{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Bison".into(), "Ally".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![modes()],
                },
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    effects: vec![modes()],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn appa_steadfast_guardian() -> CardDefinition {
    let text_box = "Flash\nFlying\nWhen Appa enters, airbend any number of other target nonland permanents you control. (Exile them. While each one is exiled, its owner may cast it for {2} rather than its mana cost.)\nWhenever you cast a spell from exile, create a 1/1 white Ally creature token.";
    let nonland_you_control = TargetSpec::PermanentYouControl {
        predicate: CardPredicate::nonland(),
    };

    CardDefinition {
        key: "tla.appa_steadfast_guardian",
        scryfall_id: "829d91e9-4878-4e55-a262-ac0d55b65d4e",
        printed: PrintedCharacteristics {
            name: "Appa, Steadfast Guardian".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Bison".into(), "Ally".into()],
            power: Some(3),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flash, Keyword::Flying]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement {
                            min: 0,
                            max: TargetRequirement::ANY_NUMBER,
                            another: true,
                            ..TargetRequirement::one(nonland_you_control.clone())
                        },
                        effects: vec![Effect::ForEachTarget {
                            effects: vec![Effect::Airbend {
                                what: ObjectSelector::Target(nonland_you_control),
                            }],
                        }],
                    }],
                },
                Ability::Triggered {
                    condition: TriggerCondition::FromZone {
                        zone: ZoneType::Exile,
                        condition: Box::new(TriggerCondition::casts(
                            Actor::You,
                            CardPredicate::default(),
                        )),
                    },
                    intervening_if: None,
                    effects: vec![Effect::create_tokens("token.ally", 1)],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn avatar_aang() -> CardDefinition {
    let text_box = "Flying, firebending 2 (Whenever this creature attacks, add {R}{R}. This mana lasts until end of combat.)\nWhenever you waterbend, earthbend, firebend, or airbend, draw a card. Then if you've done all four this turn, transform Avatar Aang.";
    let back_text = "Flying\nSpells you cast cost {W}{U}{B}{R}{G} less to cast. (This can reduce generic costs.)\nAt the beginning of each upkeep, you may transform Aang, Master of Elements. If you do, you gain 4 life, draw four cards, put four +1/+1 counters on him, and he deals 4 damage to each opponent.";

    CardDefinition {
        key: "tla.avatar_aang",
        scryfall_id: "fe29e909-50e9-4f04-b1a3-2cc5d7e3efe8",
        printed: PrintedCharacteristics {
            name: "Avatar Aang".into(),
            mana_cost: Some(ManaCost::parse("{R}{G}{W}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Avatar".into(), "Ally".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    effects: vec![Effect::AddMana {
                        mana: Mana::parse("RR"),
                        amount: EffectValue::Fixed(1),
                        until_end_of_combat: true,
                    }],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::Performs {
                        who: Actor::You,
                        any_of: KeywordAction::BENDING.to_vec(),
                    },
                    effects: vec![
                        Effect::draw_cards(EffectValue::Fixed(1)),
                        Effect::If {
                            condition: Condition::BentAllFourThisTurn,
                            then: vec![Effect::TransformSource],
                            otherwise: vec![],
                        },
                    ],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Aang, Master of Elements".into(),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Avatar".into(), "Ally".into()],
            power: Some(6),
            toughness: Some(6),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::SpellsCostLessMana(ManaCost::parse(
                "{W}{U}{B}{R}{G}",
            ))],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::AnyPlayer),
                effects: vec![Effect::Modal {
                    modes: vec![
                        vec![
                            Effect::TransformSource,
                            Effect::gain_life(4),
                            Effect::draw_cards(EffectValue::Fixed(4)),
                            Effect::put_counters(
                                ObjectSelector::This,
                                CounterKind::PlusOnePlusOne,
                                4,
                            ),
                            Effect::DealDamageToPlayer {
                                player: PlayerSelector::EachOpponent,
                                amount: EffectValue::Fixed(4),
                            },
                        ],
                        vec![],
                    ],
                }],
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn avatar_destiny() -> CardDefinition {
    let text_box = "Enchant creature you control\nEnchanted creature gets +1/+1 for each creature card in your graveyard and is an Avatar in addition to its other types.\nWhen enchanted creature dies, mill cards equal to its power. Return this card to its owner's hand and up to one creature card milled this way to the battlefield under your control.";
    let bonus = ObjectSelector::graveyard(Actor::You, CardPredicate::creature()).count();

    CardDefinition {
        key: "tla.avatar_destiny",
        scryfall_id: "4d74da72-8443-4fce-9d64-d2041f6a3292",
        printed: PrintedCharacteristics {
            name: "Avatar Destiny".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::Attached,
                    None,
                    vec![Modification::ModifyPt {
                        power: bonus.clone(),
                        toughness: bonus,
                    }],
                ),
                StaticAbility::TypeGrant(StaticTypeGrant {
                    scope: StaticScope::Attached,
                    types: Vec::new(),
                    subtypes: vec!["Avatar".into()],
                    condition: None,
                }),
            ],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::Attached,
                },
                intervening_if: None,
                effects: vec![
                    Effect::MillCards {
                        count: ObjectSelector::Triggering
                            .property(ObjectProperty::Power, Aggregate::Sum),
                        target: None,
                        player: None,
                    },
                    Effect::move_to(ObjectSelector::This, ZoneType::Hand),
                    Effect::SelectCards {
                        may: false,
                        distinct_names: false,
                        from: ObjectSelector::CardsThisWay,
                        predicate: CardPredicate::creature(),
                        max_mana_value: None,
                        min: 0,
                        max: EffectValue::Fixed(1),
                        effects: vec![Effect::Move {
                            unrevealed: false,
                            face_down: false,
                            library_end: None,
                            what: ObjectSelector::Selected,
                            to: ZoneType::Battlefield,
                            tapped: false,
                            transformed: false,
                            under: Some(PlayerSelector::You),
                            with_counter: None,
                            linked: None,
                        }],
                        if_declined: vec![],
                    },
                ],
            }],
            spell_effects: vec![Effect::enchant(TargetSpec::CreatureYouControl)],
            targeting: vec![TargetRequirement::one(TargetSpec::CreatureYouControl)],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn avatar_enthusiasts() -> CardDefinition {
    let text_box =
        "Whenever another Ally you control enters, put a +1/+1 counter on this creature.";

    CardDefinition {
        key: "tla.avatar_enthusiasts",
        scryfall_id: "7292e5f2-d5a1-4e39-8f75-eba471819f04",
        printed: PrintedCharacteristics {
            name: "Avatar Enthusiasts".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Peasant".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::another_you_control(CardPredicate {
                        subtype: Some("Ally".into()),
                        ..Default::default()
                    }),
                },
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn avatar_s_wrath() -> CardDefinition {
    let text_box = "Choose up to one target creature, then airbend all other creatures. (Exile them. While each one is exiled, its owner may cast it for {2} rather than its mana cost.)\nUntil your next turn, your opponents can't cast spells from anywhere other than their hands.\nExile Avatar's Wrath.";

    CardDefinition {
        key: "tla.avatar_s_wrath",
        scryfall_id: "4811072d-fac0-40dd-a5cf-9694d51b12cf",
        printed: PrintedCharacteristics {
            name: "Avatar's Wrath".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 0,
                        ..TargetRequirement::one(TargetSpec::Creature)
                    },
                    effects: vec![Effect::Airbend {
                        what: ObjectSelector::Each {
                            of: Scope::Battlefield,
                            predicate: CardPredicate {
                                card_type: Some(CardType::Creature),
                                ..Default::default()
                            },
                            except: Some(Except::Target),
                            max_mana_value: None,
                            exact_mana_value: None,
                        },
                    }],
                },
                Effect::OpponentsCastOnlyFromHand,
                Effect::exile(ObjectSelector::This),
            ],
            targeting: vec![TargetRequirement {
                min: 0,
                ..TargetRequirement::one(TargetSpec::Creature)
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn azula_always_lies() -> CardDefinition {
    let text_box = "Choose one or both —\n• Target creature gets -1/-1 until end of turn.\n• Put a +1/+1 counter on target creature.";

    CardDefinition {
        key: "tla.azula_always_lies",
        scryfall_id: "416b9207-a2af-44d1-9b87-4943f6e46d42",
        printed: PrintedCharacteristics {
            name: "Azula Always Lies".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(TargetSpec::Creature),
                        effects: vec![Effect::until_end_of_turn(
                            ObjectSelector::Target(TargetSpec::Creature),
                            Modification::pump(-1, -1),
                        )],
                    }],
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(TargetSpec::Creature),
                        effects: vec![Effect::put_counters(
                            ObjectSelector::Target(TargetSpec::Creature),
                            CounterKind::PlusOnePlusOne,
                            1,
                        )],
                    }],
                    vec![
                        Effect::TargetClause {
                            requirement: TargetRequirement::one(TargetSpec::Creature),
                            effects: vec![Effect::until_end_of_turn(
                                ObjectSelector::Target(TargetSpec::Creature),
                                Modification::pump(-1, -1),
                            )],
                        },
                        Effect::TargetClause {
                            requirement: TargetRequirement::one(TargetSpec::Creature),
                            effects: vec![Effect::put_counters(
                                ObjectSelector::Target(TargetSpec::Creature),
                                CounterKind::PlusOnePlusOne,
                                1,
                            )],
                        },
                    ],
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn azula_cunning_usurper() -> CardDefinition {
    let text_box = "Firebending 2 (Whenever this creature attacks, add {R}{R}. This mana lasts until end of combat.)\nWhen Azula enters, target opponent exiles a nontoken creature they control, then they exile a nonland card from their graveyard.\nDuring your turn, you may cast cards exiled with Azula and you may cast them as though they had flash. Mana of any type can be spent to cast those spells.";

    CardDefinition {
        key: "tla.azula_cunning_usurper",
        scryfall_id: "daf30e1c-436d-4f23-b1d2-570619a4b7f5",
        printed: PrintedCharacteristics {
            name: "Azula, Cunning Usurper".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{B}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Noble".into(), "Rogue".into()],
            power: Some(4),
            toughness: Some(4),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    effects: vec![Effect::AddMana {
                        mana: Mana::parse("RR"),
                        amount: EffectValue::Fixed(1),
                        until_end_of_combat: true,
                    }],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![
                        Effect::ExileLinked {
                            chooser: LinkedChooser::TargetPlayer,
                            zone: ZoneType::Battlefield,
                            predicate: CardPredicate {
                                card_type: Some(CardType::Creature),
                                ..Default::default()
                            },
                            up_to: false,
                            grant: LinkedGrant::FlashAnyMana,
                            target: TargetSpec::Opponent,
                        },
                        Effect::ExileLinked {
                            chooser: LinkedChooser::TargetPlayer,
                            zone: ZoneType::Graveyard,
                            predicate: CardPredicate::nonland(),
                            up_to: false,
                            grant: LinkedGrant::FlashAnyMana,
                            target: TargetSpec::Opponent,
                        },
                    ],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn azula_on_the_hunt() -> CardDefinition {
    let text_box = "Firebending 2 (Whenever this creature attacks, add {R}{R}. This mana lasts until end of combat.)\nWhenever Azula attacks, you lose 1 life and create a Clue token. (It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")";

    CardDefinition {
        key: "tla.azula_on_the_hunt",
        scryfall_id: "1335a145-248a-4f1e-8760-9a5d531e14e3",
        printed: PrintedCharacteristics {
            name: "Azula, On the Hunt".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Noble".into()],
            power: Some(4),
            toughness: Some(3),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    effects: vec![Effect::AddMana {
                        mana: Mana::parse("RR"),
                        amount: EffectValue::Fixed(1),
                        until_end_of_combat: true,
                    }],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    effects: vec![
                        Effect::LoseLife {
                            player: PlayerSelector::You,
                            amount: EffectValue::Fixed(1),
                        },
                        Effect::create_tokens("token.clue", 1),
                    ],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ba_sing_se() -> CardDefinition {
    let text_box = "This land enters tapped unless you control a basic land.\n{T}: Add {G}.\n{2}{G}, {T}: Earthbend 2. Activate only as a sorcery. (Target land you control becomes a 0/0 creature with haste that's still a land. Put two +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped.)";

    CardDefinition {
        key: "tla.ba_sing_se",
        scryfall_id: "bdf3b2be-d0cd-4a3c-a10e-82d32c12d3bd",
        printed: PrintedCharacteristics {
            name: "Ba Sing Se".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("G"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions::sorcery(),
                costs: vec![PaymentCost::source(How::Tapped)],
                mana_cost: ManaCost::parse("{2}{G}"),
                effects: vec![Effect::Earthbend {
                    count: EffectValue::Fixed(2),
                    what: ObjectSelector::Target(TargetSpec::LandYouControl),
                }],
                ..Default::default()
            }],
            replacement_effects: vec![ReplacementEffect::EntersTappedUnless(
                managym_state::card::EntryUnless::Condition(Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate {
                        supertype: Some("basic".into()),
                        card_type: Some(CardType::Land),
                        ..Default::default()
                    })
                    .count(),
                    1,
                )),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn badgermole() -> CardDefinition {
    let text_box = "When this creature enters, earthbend 2. (Target land you control becomes a 0/0 creature with haste that's still a land. Put two +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped.)\nCreatures you control with +1/+1 counters on them have trample.";

    CardDefinition {
        key: "tla.badgermole",
        scryfall_id: "aabbd420-b7fc-496f-9168-bad823d51d9e",
        printed: PrintedCharacteristics {
            name: "Badgermole".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Badger".into(), "Mole".into()],
            power: Some(4),
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::Earthbend {
                    count: EffectValue::Fixed(2),
                    what: ObjectSelector::Target(TargetSpec::LandYouControl),
                }],
            }],
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::YouControl(CardPredicate {
                    with_counter: true,
                    card_type: Some(CardType::Creature),
                    ..Default::default()
                }),
                condition: None,
                keywords: Keywords::of(&[Keyword::Trample]),
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn badgermole_cub() -> CardDefinition {
    let text_box = "When this creature enters, earthbend 1. (Target land you control becomes a 0/0 creature with haste that's still a land. Put a +1/+1 counter on it. When it dies or is exiled, return it to the battlefield tapped.)\nWhenever you tap a creature for mana, add an additional {G}.";

    CardDefinition {
        key: "tla.badgermole_cub",
        scryfall_id: "340c5799-4964-44dd-8c48-8f3f3aba5211",
        printed: PrintedCharacteristics {
            name: "Badgermole Cub".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Badger".into(), "Mole".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::Earthbend {
                    count: EffectValue::Fixed(1),
                    what: ObjectSelector::Target(TargetSpec::LandYouControl),
                }],
            }],
            triggered_mana_abilities: vec![TriggeredManaAbility {
                who: Actor::You,
                predicate: CardPredicate {
                    card_type: Some(CardType::Creature),
                    ..Default::default()
                },
                output: TriggeredManaOutput::Fixed(Mana::parse("G")),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn barrels_of_blasting_jelly() -> CardDefinition {
    let text_box = "{1}: Add one mana of any color. Activate only once each turn.\n{5}, {T}, Sacrifice this artifact: It deals 5 damage to target creature.";

    CardDefinition {
        key: "tla.barrels_of_blasting_jelly",
        scryfall_id: "4fd83083-3779-41f0-90a0-a00e3270e4e6",
        printed: PrintedCharacteristics {
            name: "Barrels of Blasting Jelly".into(),
            mana_cost: Some(ManaCost::parse("{1}")),
            types: CardTypes::new([CardType::Artifact]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    restrictions: ActivationRestrictions::once_each_turn(),
                    mana_cost: ManaCost::parse("{1}"),
                    effects: vec![one_mana_of_any_color(None)],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{5}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::deal_damage(
                        5,
                        ObjectSelector::Target(TargetSpec::Creature),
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

fn beetle_headed_merchants() -> CardDefinition {
    let text_box = "Whenever this creature attacks, you may sacrifice another creature or artifact. If you do, draw a card and put a +1/+1 counter on this creature.";

    CardDefinition {
        key: "tla.beetle_headed_merchants",
        scryfall_id: "c2eed79f-38c1-4aac-9525-d54cb114f17f",
        printed: PrintedCharacteristics {
            name: "Beetle-Headed Merchants".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Citizen".into()],
            power: Some(5),
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                effects: vec![
                    Effect::may_sacrifice(
                        CardPredicate {
                            card_types_any: vec![CardType::Creature, CardType::Artifact],
                            ..Default::default()
                        },
                        true,
                    ),
                    Effect::if_you_do(vec![
                        Effect::draw_cards(EffectValue::Fixed(1)),
                        Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                    ]),
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn beifong_s_bounty_hunters() -> CardDefinition {
    let text_box = "Whenever a nonland creature you control dies, earthbend X, where X is that creature's power. (Target land you control becomes a 0/0 creature with haste that's still a land. Put X +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped.)";

    CardDefinition {
        key: "tla.beifong_s_bounty_hunters",
        scryfall_id: "4f88ec3a-44a7-4ae5-a68c-24294dabaeed",
        printed: PrintedCharacteristics {
            name: "Beifong's Bounty Hunters".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Mercenary".into()],
            power: Some(4),
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::you_control(
                        CardPredicate::creature().and_not(CardPredicate::card_type(CardType::Land)),
                    ),
                },
                intervening_if: None,
                effects: vec![Effect::Earthbend {
                    count: ObjectSelector::Triggering
                        .property(ObjectProperty::Power, Aggregate::Sum),
                    what: ObjectSelector::Target(TargetSpec::LandYouControl),
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bender_s_waterskin() -> CardDefinition {
    let text_box = "Untap this artifact during each other player's untap step.\n{T}: Add one mana of any color.";

    CardDefinition {
        key: "tla.bender_s_waterskin",
        scryfall_id: "6d4a1712-d19e-4475-9614-a0b1af4da610",
        printed: PrintedCharacteristics {
            name: "Bender's Waterskin".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            statics: vec![StaticAbility::UntapsDuringOtherUntapSteps],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![one_mana_of_any_color(None)],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn benevolent_river_spirit() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, waterbend {5}. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}.)\nFlying, ward {2} (Whenever this creature becomes the target of a spell or ability an opponent controls, counter it unless that player pays {2}.)\nWhen this creature enters, scry 2.";

    CardDefinition {
        key: "tla.benevolent_river_spirit",
        scryfall_id: "7ffb79cd-d170-4047-89c8-6e85188f30da",
        printed: PrintedCharacteristics {
            name: "Benevolent River Spirit".into(),
            mana_cost: Some(ManaCost::parse("{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Spirit".into()],
            power: Some(4),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::Scry { count: 2 }],
            }],
            statics: vec![StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse(
                "{2}",
            )))],
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::waterbend(5))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bitter_work() -> CardDefinition {
    let text_box = "Whenever you attack a player with one or more creatures with power 4 or greater, draw a card.\nExhaust — {4}: Earthbend 4. Activate only during your turn. (Target land you control becomes a 0/0 creature with haste that's still a land. Put four +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped. Activate each exhaust ability only once.)";

    CardDefinition {
        key: "tla.bitter_work",
        scryfall_id: "3e8de6a9-9859-4ed2-8ece-ef80a7209be9",
        printed: PrintedCharacteristics {
            name: "Bitter Work".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(
                    TriggerSubject::you_control(CardPredicate {
                        card_type: Some(CardType::Creature),
                        min_power: Some(4),
                        ..Default::default()
                    }),
                    Per::Batch,
                ),
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions {
                    exhaust: true,
                    own_turn_only: true,
                    ..Default::default()
                },
                mana_cost: ManaCost::parse("{4}"),
                effects: vec![Effect::Earthbend {
                    count: EffectValue::Fixed(4),
                    what: ObjectSelector::Target(TargetSpec::LandYouControl),
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn boar_q_pine() -> CardDefinition {
    let text_box = "Whenever you cast a noncreature spell, put a +1/+1 counter on this creature.";

    CardDefinition {
        key: "tla.boar_q_pine",
        scryfall_id: "087a445c-5f63-45d6-83e8-20d22650db20",
        printed: PrintedCharacteristics {
            name: "Boar-q-pine".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Boar".into(), "Porcupine".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn boiling_rock_prison() -> CardDefinition {
    let text_box = "This land enters tapped.\n{T}: Add {B} or {R}.\n{4}, {T}, Sacrifice this land: Draw a card.";

    CardDefinition {
        key: "tla.boiling_rock_prison",
        scryfall_id: "1c2e2220-54d1-4180-93a0-964e3b0ba8b8",
        printed: PrintedCharacteristics {
            name: "Boiling Rock Prison".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(["B", "R"].map(Mana::parse))],
                    ..Default::default()
                },
            ],
            replacement_effects: vec![ReplacementEffect::EntersTapped],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn boiling_rock_rioter() -> CardDefinition {
    let text_box = "Firebending 1 (Whenever this creature attacks, add {R}. This mana lasts until end of combat.)\nTap an untapped Ally you control: Exile target card from a graveyard.\nWhenever this creature attacks, you may cast an Ally spell from among cards you own exiled with this creature.";

    CardDefinition {
        key: "tla.boiling_rock_rioter",
        scryfall_id: "739653cc-35c8-4a66-95d8-3e80fa6114f0",
        printed: PrintedCharacteristics {
            name: "Boiling Rock Rioter".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Rogue".into(), "Ally".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    effects: vec![Effect::AddMana {
                        mana: Mana::parse("R"),
                        amount: EffectValue::Fixed(1),
                        until_end_of_combat: true,
                    }],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    effects: vec![Effect::MayCast(CastWindow {
                        predicate: CardPredicate::subtype("Ally"),
                        ..CastWindow::new(CastFrom::ExiledWithSource)
                    })],
                },
            ],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::tap(CardPredicate::subtype("Ally"), 1)],
                effects: vec![Effect::exile_linked(
                    ObjectSelector::Target(TargetSpec::GraveyardCard {
                        predicate: CardPredicate::default(),
                    }),
                    LinkedExile::WithSource,
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn boomerang_basics() -> CardDefinition {
    let text_box = "Return target nonland permanent to its owner's hand. If you controlled that permanent, draw a card.";

    CardDefinition {
        key: "tla.boomerang_basics",
        scryfall_id: "17ab958a-abc6-472e-ad6a-97c731d89c74",
        printed: PrintedCharacteristics {
            name: "Boomerang Basics".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![
                Effect::return_to_hand(ObjectSelector::Target(TargetSpec::Permanent {
                    predicate: CardPredicate::nonland(),
                })),
                Effect::if_you_do(vec![Effect::If {
                    condition: Condition::TargetControlledByYou,
                    then: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    otherwise: vec![],
                }]),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bumi_bash() -> CardDefinition {
    let text_box = "Choose one —\n• Bumi Bash deals damage equal to the number of lands you control to target creature.\n• Destroy target land creature or nonbasic land.";

    CardDefinition {
        key: "tla.bumi_bash",
        scryfall_id: "e8895479-26cb-4ee8-98ca-6d46c43f0dbd",
        printed: PrintedCharacteristics {
            name: "Bumi Bash".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    vec![Effect::deal_damage(
                        ObjectSelector::each_you_control(CardPredicate {
                            card_type: Some(CardType::Land),
                            ..Default::default()
                        })
                        .count(),
                        ObjectSelector::Target(TargetSpec::Creature),
                    )],
                    vec![Effect::destroy(ObjectSelector::Target(
                        TargetSpec::Permanent {
                            predicate: CardPredicate {
                                card_type: Some(CardType::Land),
                                any_of: vec![
                                    CardPredicate {
                                        card_type: Some(CardType::Creature),
                                        ..Default::default()
                                    },
                                    CardPredicate::nonbasic(),
                                ],
                                ..Default::default()
                            },
                        },
                    ))],
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bumi_king_of_three_trials() -> CardDefinition {
    let text_box = "When Bumi enters, choose up to X, where X is the number of Lesson cards in your graveyard —\n• Put three +1/+1 counters on Bumi.\n• Target player scries 3.\n• Earthbend 3. (Target land you control becomes a 0/0 creature with haste that's still a land. Put three +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped.)";

    CardDefinition {
        key: "tla.bumi_king_of_three_trials",
        scryfall_id: "a268697b-22b0-4e1b-a5b6-d9be95025e57",
        printed: PrintedCharacteristics {
            name: "Bumi, King of Three Trials".into(),
            mana_cost: Some(ManaCost::parse("{5}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Noble".into(), "Ally".into()],
            power: Some(4),
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                intervening_if: None,
                effects: vec![Effect::TriggerModes {
                    min: 0,
                    up_to: Some(
                        ObjectSelector::ZoneMatching {
                            zone: ZoneType::Graveyard,
                            owner: Actor::You,
                            predicate: CardPredicate::subtype("Lesson"),
                            except: None,
                        }
                        .count(),
                    ),
                    unchosen: false,
                    modes: vec![
                        vec![Effect::put_counters(
                            ObjectSelector::This,
                            CounterKind::PlusOnePlusOne,
                            3,
                        )],
                        vec![Effect::TargetClause {
                            requirement: TargetRequirement::one(TargetSpec::Player),
                            effects: vec![Effect::ForPlayer {
                                player: PlayerSelector::Target(Box::new(TargetSpec::Player)),
                                effects: vec![Effect::Scry { count: 3 }],
                            }],
                        }],
                        vec![Effect::TargetClause {
                            requirement: TargetRequirement::one(TargetSpec::LandYouControl),
                            effects: vec![Effect::Earthbend {
                                count: EffectValue::Fixed(3),
                                what: ObjectSelector::Target(TargetSpec::LandYouControl),
                            }],
                        }],
                    ],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bumi_unleashed() -> CardDefinition {
    let text_box = "Trample\nWhen Bumi enters, earthbend 4. (Target land you control becomes a 0/0 creature with haste that's still a land. Put four +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped.)\nWhenever Bumi deals combat damage to a player, untap all lands you control. After this phase, there is an additional combat phase. Only land creatures can attack during that combat phase.";
    let lands = || CardPredicate {
        card_type: Some(CardType::Land),
        ..Default::default()
    };

    CardDefinition {
        key: "tla.bumi_unleashed",
        scryfall_id: "b20a5185-7e31-4fc9-be11-9423bfc389bf",
        printed: PrintedCharacteristics {
            name: "Bumi, Unleashed".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Noble".into(), "Ally".into()],
            power: Some(5),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::Earthbend {
                        count: EffectValue::Fixed(4),
                        what: ObjectSelector::Target(TargetSpec::LandYouControl),
                    }],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::DealsCombatDamage {
                        subject: TriggerSubject::This,
                        to: Some(Actor::AnyPlayer),
                        per: Per::Object,
                    },
                    effects: vec![
                        Effect::Untap {
                            what: ObjectSelector::each_you_control(lands()),
                        },
                        Effect::AdditionalCombatPhase {
                            attackers: Some(lands()),
                        },
                    ],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn buzzard_wasp_colony() -> CardDefinition {
    let text_box = "Flying\nWhen this creature enters, you may sacrifice an artifact or creature. If you do, draw a card.\nWhenever another creature you control dies, if it had counters on it, put its counters on this creature.";

    CardDefinition {
        key: "tla.buzzard_wasp_colony",
        scryfall_id: "42d83229-0555-4361-8964-4b525c825843",
        printed: PrintedCharacteristics {
            name: "Buzzard-Wasp Colony".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Bird".into(), "Insect".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![
                        Effect::may_sacrifice(
                            CardPredicate {
                                card_types_any: vec![CardType::Artifact, CardType::Creature],
                                ..Default::default()
                            },
                            false,
                        ),
                        Effect::if_you_do(vec![Effect::draw_cards(EffectValue::Fixed(1))]),
                    ],
                },
                Ability::Triggered {
                    condition: TriggerCondition::Dies {
                        subject: TriggerSubject::another_you_control(CardPredicate::creature()),
                    },
                    intervening_if: Some(Condition::TriggeringHadCounters),
                    effects: vec![Effect::PutCountersFrom {
                        from: ObjectSelector::Triggering,
                        on: ObjectSelector::This,
                    }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn callous_inspector() -> CardDefinition {
    let text_box = "Menace (This creature can't be blocked except by two or more creatures.)\nWhen this creature dies, it deals 1 damage to you. Create a Clue token. (It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")";

    CardDefinition {
        key: "tla.callous_inspector",
        scryfall_id: "f22610e9-6b14-4914-bb67-bd6723bec9aa",
        printed: PrintedCharacteristics {
            name: "Callous Inspector".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::This,
                },
                effects: vec![
                    Effect::DealDamageToPlayer {
                        player: PlayerSelector::You,
                        amount: EffectValue::Fixed(1),
                    },
                    Effect::create_tokens("token.clue", 1),
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn canyon_crawler() -> CardDefinition {
    let text_box = "Deathtouch\nWhen this creature enters, create a Food token. (It's an artifact with \"{2}, {T}, Sacrifice this token: You gain 3 life.\")\nSwampcycling {2} ({2}, Discard this card: Search your library for a Swamp card, reveal it, put it into your hand, then shuffle.)";

    CardDefinition {
        key: "tla.canyon_crawler",
        scryfall_id: "30a30bfb-f0f3-425b-b37d-20079ee27046",
        printed: PrintedCharacteristics {
            name: "Canyon Crawler".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Spider".into(), "Beast".into()],
            power: Some(6),
            toughness: Some(6),
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::create_tokens("token.food", 1)],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Hand,
                costs: vec![PaymentCost::source(How::Discarded)],
                cycling: true,
                mana_cost: ManaCost::parse("{2}"),
                effects: vec![Effect::search_library(
                    CardPredicate {
                        subtype: Some("Swamp".into()),
                        ..Default::default()
                    },
                    EffectValue::Fixed(1),
                    vec![Effect::return_to_hand(ObjectSelector::Selected)],
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cat_gator() -> CardDefinition {
    let text_box = "Lifelink\nWhen this creature enters, it deals damage equal to the number of Swamps you control to any target.";

    CardDefinition {
        key: "tla.cat_gator",
        scryfall_id: "ec83a825-79e6-42a4-919c-3bc498ff4433",
        printed: PrintedCharacteristics {
            name: "Cat-Gator".into(),
            mana_cost: Some(ManaCost::parse("{6}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Fish".into(), "Crocodile".into()],
            power: Some(3),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Lifelink]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::deal_damage(
                    ObjectSelector::each_you_control(CardPredicate {
                        subtype: Some("Swamp".into()),
                        ..Default::default()
                    })
                    .count(),
                    ObjectSelector::Target(TargetSpec::AnyTarget),
                )],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cat_owl() -> CardDefinition {
    let text_box = "Flying\nWhenever this creature attacks, untap target artifact or creature.";

    CardDefinition {
        key: "tla.cat_owl",
        scryfall_id: "d7df3391-dbe5-4eb4-85c1-037c5f3ea971",
        printed: PrintedCharacteristics {
            name: "Cat-Owl".into(),
            mana_cost: Some(ManaCost::parse("{3}{W/U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Cat".into(), "Bird".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                effects: vec![Effect::untap(ObjectSelector::Target(
                    TargetSpec::Permanent {
                        predicate: CardPredicate {
                            card_types_any: vec![CardType::Artifact, CardType::Creature],
                            ..Default::default()
                        },
                    },
                ))],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn combustion_man() -> CardDefinition {
    let text_box = "Whenever Combustion Man attacks, destroy target permanent unless its controller has Combustion Man deal damage to them equal to his power.";
    let permanent = || TargetSpec::Permanent {
        predicate: CardPredicate::default(),
    };

    CardDefinition {
        key: "tla.combustion_man",
        scryfall_id: "86f7399d-6876-4e85-ba34-ff1f97dc144a",
        printed: PrintedCharacteristics {
            name: "Combustion Man".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Assassin".into()],
            power: Some(4),
            toughness: Some(6),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(permanent()),
                    effects: vec![Effect::ForPlayer {
                        player: PlayerSelector::TargetController,
                        effects: vec![Effect::OptionalPayment {
                            cost: PaymentCost::Mana(ManaCost::default()),
                            if_paid: vec![Effect::DealDamageToPlayer {
                                player: PlayerSelector::You,
                                amount: ObjectSelector::This
                                    .property(ObjectProperty::Power, Aggregate::Sum),
                            }],
                            if_declined: vec![Effect::destroy(ObjectSelector::Target(permanent()))],
                        }],
                    }],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn combustion_technique() -> CardDefinition {
    let text_box = "Combustion Technique deals damage equal to 2 plus the number of Lesson cards in your graveyard to target creature. If that creature would die this turn, exile it instead.";

    CardDefinition {
        key: "tla.combustion_technique",
        scryfall_id: "fdcca576-2ef2-44cc-9944-a92bd146444a",
        printed: PrintedCharacteristics {
            name: "Combustion Technique".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![
                Effect::deal_damage(
                    ObjectSelector::ZoneMatching {
                        zone: ZoneType::Graveyard,
                        owner: Actor::You,
                        predicate: CardPredicate {
                            subtype: Some("Lesson".into()),
                            ..Default::default()
                        },
                        except: None,
                    }
                    .count()
                    .plus(2),
                    ObjectSelector::Target(TargetSpec::Creature),
                ),
                Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::Creature),
                    Modification::ExileIfWouldDie,
                ),
            ],
            targeting: vec![TargetRequirement::one(TargetSpec::Creature)],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn compassionate_healer() -> CardDefinition {
    let text_box = "Whenever this creature becomes tapped, you gain 1 life and scry 1. (Look at the top card of your library. You may put it on the bottom.)";

    CardDefinition {
        key: "tla.compassionate_healer",
        scryfall_id: "88d5f8fd-d4de-4e64-9b74-e53719ffbcdc",
        printed: PrintedCharacteristics {
            name: "Compassionate Healer".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Cleric".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::BecomesTapped {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::gain_life(1), Effect::Scry { count: 1 }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn crashing_wave() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, waterbend {X}. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}.)\nTap up to X target creatures, then distribute three stun counters among any number of tapped creatures your opponents control. (If a permanent with a stun counter would become untapped, remove one from it instead.)";

    CardDefinition {
        key: "tla.crashing_wave",
        scryfall_id: "9fd02eb4-1ef5-4a14-89a8-b25e720e8016",
        printed: PrintedCharacteristics {
            name: "Crashing Wave".into(),
            mana_cost: Some(ManaCost::parse("{U}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::ForEachTarget {
                    effects: vec![Effect::tap(ObjectSelector::Target(TargetSpec::Creature))],
                },
                Effect::DistributeCountersToTappedOpponentCreatures {
                    kind: CounterKind::Stun,
                    count: 3,
                },
            ],
            targeting: vec![TargetRequirement {
                min: 0,
                max: 0,
                max_x: true,
                ..TargetRequirement::one(TargetSpec::Creature)
            }],
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::Waterbend {
                generic: 0,
                x: 1,
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn crescent_island_temple() -> CardDefinition {
    let text_box = "When Crescent Island Temple enters, for each Shrine you control, create a 1/1 red Monk creature token with prowess. (Whenever you cast a noncreature spell, it gets +1/+1 until end of turn.)\nWhenever another Shrine you control enters, create a 1/1 red Monk creature token with prowess.";

    CardDefinition {
        key: "tla.crescent_island_temple",
        scryfall_id: "04c85150-269e-4158-a1b9-bd11bc6b7d79",
        printed: PrintedCharacteristics {
            name: "Crescent Island Temple".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Shrine".into()],
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::create_tokens(
                        "token.monk",
                        ObjectSelector::each_you_control(CardPredicate {
                            subtype: Some("Shrine".into()),
                            ..Default::default()
                        })
                        .count(),
                    )],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::another_you_control(CardPredicate {
                            subtype: Some("Shrine".into()),
                            ..Default::default()
                        }),
                    },
                    effects: vec![Effect::create_tokens("token.monk", 1)],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cruel_administrator() -> CardDefinition {
    let text_box = "Raid — This creature enters with a +1/+1 counter on it if you attacked this turn.\nWhenever this creature attacks, create a 2/2 red Soldier creature token with firebending 1. (Whenever it attacks, add {R}. This mana lasts until end of combat.)";

    CardDefinition {
        key: "tla.cruel_administrator",
        scryfall_id: "9d70707b-2e25-40b1-80a8-9a5492bca7e2",
        printed: PrintedCharacteristics {
            name: "Cruel Administrator".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(5),
            toughness: Some(4),
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                on: EntryScope::This,
                count: 1.into(),
                condition: Some(Condition::AttackedThisTurn),
                kind: CounterKind::PlusOnePlusOne,
            }],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                effects: vec![Effect::create_tokens("token.soldier", 1)],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cunning_maneuver() -> CardDefinition {
    let text_box = "Target creature gets +3/+1 until end of turn.\nCreate a Clue token. (It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")";

    CardDefinition {
        key: "tla.cunning_maneuver",
        scryfall_id: "0ff7c993-ba29-43b0-9639-7c4bc0292fa2",
        printed: PrintedCharacteristics {
            name: "Cunning Maneuver".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::Creature),
                    Modification::pump(3, 1),
                ),
                Effect::create_tokens("token.clue", 1),
            ],
            targeting: vec![TargetRequirement::one(TargetSpec::Creature)],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn curious_farm_animals() -> CardDefinition {
    let text_box = "When this creature dies, you gain 3 life.\n{2}, Sacrifice this creature: Destroy up to one target artifact or enchantment.";

    CardDefinition {
        key: "tla.curious_farm_animals",
        scryfall_id: "2402d759-84b6-41d2-ad78-9333974e9222",
        printed: PrintedCharacteristics {
            name: "Curious Farm Animals".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Boar".into(), "Elk".into(), "Bird".into(), "Ox".into()],
            power: Some(1),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::gain_life(3)],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![PaymentCost::source(How::Sacrificed)],
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 0,
                        ..TargetRequirement::one(TargetSpec::Permanent {
                            predicate: CardPredicate {
                                card_types_any: vec![CardType::Artifact, CardType::Enchantment],
                                ..Default::default()
                            },
                        })
                    },
                    effects: vec![Effect::destroy(ObjectSelector::Target(
                        TargetSpec::Permanent {
                            predicate: CardPredicate {
                                card_types_any: vec![CardType::Artifact, CardType::Enchantment],
                                ..Default::default()
                            },
                        },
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

fn cycle_of_renewal() -> CardDefinition {
    let text_box = "Sacrifice a land. Search your library for up to two basic land cards, put them onto the battlefield tapped, then shuffle.";

    CardDefinition {
        key: "tla.cycle_of_renewal",
        scryfall_id: "233f4a05-057b-48f4-8f56-8d4a060a40e4",
        printed: PrintedCharacteristics {
            name: "Cycle of Renewal".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![
                Effect::sacrifice(CardPredicate {
                    card_type: Some(CardType::Land),
                    ..Default::default()
                }),
                Effect::search_library(
                    CardPredicate::basic_land(),
                    EffectValue::Fixed(2),
                    vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dai_li_agents() -> CardDefinition {
    let text_box = "When this creature enters, earthbend 1, then earthbend 1. (To earthbend 1, target land you control becomes a 0/0 creature with haste that's still a land. Put a +1/+1 counter on it. When it dies or is exiled, return it to the battlefield tapped.)\nWhenever this creature attacks, each opponent loses X life and you gain X life, where X is the number of creatures you control with +1/+1 counters on them.";

    CardDefinition {
        key: "tla.dai_li_agents",
        scryfall_id: "9ddb8715-341b-400a-b6eb-f3f90518157c",
        printed: PrintedCharacteristics {
            name: "Dai Li Agents".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(3),
            toughness: Some(4),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![
                        Effect::TargetClause {
                            requirement: TargetRequirement::one(TargetSpec::LandYouControl),
                            effects: vec![Effect::Earthbend {
                                count: EffectValue::Fixed(1),
                                what: ObjectSelector::Target(TargetSpec::LandYouControl),
                            }],
                        },
                        Effect::TargetClause {
                            requirement: TargetRequirement::one(TargetSpec::LandYouControl),
                            effects: vec![Effect::Earthbend {
                                count: EffectValue::Fixed(1),
                                what: ObjectSelector::Target(TargetSpec::LandYouControl),
                            }],
                        },
                    ],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    effects: vec![Effect::DrainLife {
                        amount: ObjectSelector::each_you_control(CardPredicate {
                            with_counter: true,
                            ..CardPredicate::creature()
                        })
                        .count(),
                    }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dai_li_indoctrination() -> CardDefinition {
    let text_box = "Choose one —\n• Target opponent reveals their hand. You choose a nonland permanent card from it. That player discards that card.\n• Earthbend 2. (Target land you control becomes a 0/0 creature with haste that's still a land. Put two +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped.)";

    CardDefinition {
        key: "tla.dai_li_indoctrination",
        scryfall_id: "eca652b8-44f1-4bd9-b4bf-036eeead13aa",
        printed: PrintedCharacteristics {
            name: "Dai Li Indoctrination".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    vec![Effect::RevealHandDiscardChosen {
                        target: TargetSpec::Opponent,
                        predicate: CardPredicate {
                            none_of: vec![
                                CardPredicate::card_type(CardType::Land),
                                CardPredicate::card_type(CardType::Instant),
                                CardPredicate::card_type(CardType::Sorcery),
                            ],
                            ..Default::default()
                        },
                    }],
                    vec![Effect::Earthbend {
                        count: EffectValue::Fixed(2),
                        what: ObjectSelector::Target(TargetSpec::LandYouControl),
                    }],
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn day_of_black_sun() -> CardDefinition {
    let text_box = "Each creature with mana value X or less loses all abilities until end of turn. Destroy those creatures.";

    CardDefinition {
        key: "tla.day_of_black_sun",
        scryfall_id: "d0e24797-3e45-4c2b-b4b0-1ef44d42eaee",
        printed: PrintedCharacteristics {
            name: "Day of Black Sun".into(),
            mana_cost: Some(ManaCost::parse("{X}{B}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: {
                // "Those creatures": the same set, fixed as each instruction
                // resolves; nothing resolves between the two.
                let creatures = ObjectSelector::Each {
                    of: Scope::Battlefield,
                    predicate: CardPredicate::creature(),
                    except: None,
                    max_mana_value: Some(Box::new(EffectValue::X)),
                    exact_mana_value: None,
                };
                vec![
                    Effect::until_end_of_turn(creatures.clone(), Modification::LoseAllAbilities),
                    Effect::destroy(creatures),
                ]
            },
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn deadly_precision() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, pay {4} or sacrifice an artifact or creature.\nDestroy target creature.";

    CardDefinition {
        key: "tla.deadly_precision",
        scryfall_id: "4661daf6-d960-4278-8946-70948efaf99d",
        printed: PrintedCharacteristics {
            name: "Deadly Precision".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::AnyOf(vec![
                PaymentCost::Sacrifice(SacrificeCost {
                    count: 1,
                    predicate: CardPredicate {
                        card_types_any: vec![CardType::Artifact, CardType::Creature],
                        ..Default::default()
                    },
                    another: false,
                }),
                PaymentCost::Mana(ManaCost::parse("{4}")),
            ]))],
            spell_effects: vec![Effect::destroy(ObjectSelector::Target(
                TargetSpec::Creature,
            ))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn deserter_s_disciple() -> CardDefinition {
    let text_box =
        "{T}: Another target creature you control with power 2 or less can't be blocked this turn.";
    let target = TargetSpec::PermanentYouControl {
        predicate: CardPredicate {
            card_type: Some(CardType::Creature),
            max_power: Some(2),
            ..Default::default()
        },
    };

    CardDefinition {
        key: "tla.deserter_s_disciple",
        scryfall_id: "14f2ed5a-042b-4cce-82ad-cfb4bd511d98",
        printed: PrintedCharacteristics {
            name: "Deserter's Disciple".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Rebel".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(2),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::another(target.clone()),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(target),
                        Modification::CantBeBlocked,
                    )],
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn destined_confrontation() -> CardDefinition {
    let text_box = "Each player chooses any number of creatures they control with total power 4 or less, then sacrifices all other creatures they control.";

    CardDefinition {
        key: "tla.destined_confrontation",
        scryfall_id: "d4605cf7-03bc-4a7f-b50a-49b83b09b54d",
        printed: PrintedCharacteristics {
            name: "Destined Confrontation".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::EachPlayerChooses {
                from: ObjectSelector::each(Scope::Battlefield, CardPredicate::creature()),
                own: true,
                starting_with_you: false,
                min: 0,
                max: None,
                max_total_power: Some(4),
                effects: vec![Effect::Sacrifice {
                    who: PlayerSelector::EachPlayer,
                    what: ObjectSelector::Unselected,
                    optional: false,
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn diligent_zookeeper() -> CardDefinition {
    let text_box = "Each non-Human creature you control gets +1/+1 for each of its creature types, to a maximum of 10.";
    let bonus = ObjectSelector::Affected
        .property(
            ObjectProperty::Subtypes(SubtypeCategory::Creature),
            Aggregate::Distinct,
        )
        .at_most(10);

    CardDefinition {
        key: "tla.diligent_zookeeper",
        scryfall_id: "21f52564-9820-42dc-a08d-459d51afc397",
        printed: PrintedCharacteristics {
            name: "Diligent Zookeeper".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Citizen".into(), "Ally".into()],
            power: Some(4),
            toughness: Some(4),
            statics: vec![StaticAbility::continuous(
                StaticScope::YouControl(
                    CardPredicate::creature().and_not(CardPredicate::subtype("Human")),
                ),
                None,
                vec![Modification::ModifyPt {
                    power: bonus.clone(),
                    toughness: bonus,
                }],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dragonfly_swarm() -> CardDefinition {
    let text_box = "Flying, ward {1} (Whenever this creature becomes the target of a spell or ability an opponent controls, counter it unless that player pays {1}.)\nThis creature's power is equal to the number of noncreature, nonland cards in your graveyard.\nWhen this creature dies, if there's a Lesson card in your graveyard, draw a card.";

    CardDefinition {
        key: "tla.dragonfly_swarm",
        scryfall_id: "16be5cc4-b15a-4c5e-8a6e-05c87b519127",
        printed: PrintedCharacteristics {
            name: "Dragonfly Swarm".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Dragon".into(), "Insect".into()],
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::This,
                },
                intervening_if: Some(Condition::at_least(
                    ObjectSelector::zone_matching(
                        ZoneType::Graveyard,
                        Actor::You,
                        CardPredicate {
                            subtype: Some("Lesson".into()),
                            ..Default::default()
                        },
                    )
                    .count(),
                    1,
                )),
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
            }],
            statics: vec![
                StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse("{1}"))),
                StaticAbility::cda(vec![Modification::SetBasePt {
                    power: Some(
                        ObjectSelector::graveyard(
                            Actor::You,
                            CardPredicate {
                                none_of: vec![
                                    CardPredicate::card_type(CardType::Creature),
                                    CardPredicate::card_type(CardType::Land),
                                ],
                                ..Default::default()
                            },
                        )
                        .count(),
                    ),
                    toughness: None,
                }]),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn earth_kingdom_general() -> CardDefinition {
    let text_box = "When this creature enters, earthbend 2. (Target land you control becomes a 0/0 creature with haste that's still a land. Put two +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped.)\nWhenever you put one or more +1/+1 counters on a creature, you may gain that much life. Do this only once each turn.";

    CardDefinition {
        key: "tla.earth_kingdom_general",
        scryfall_id: "8688fce5-74b1-41e1-a59a-05a3878a75cb",
        printed: PrintedCharacteristics {
            name: "Earth Kingdom General".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![Effect::Earthbend {
                        count: EffectValue::Fixed(2),
                        what: ObjectSelector::Target(TargetSpec::LandYouControl),
                    }],
                },
                Ability::Triggered {
                    condition: TriggerCondition::PutsCounters {
                        who: Actor::You,
                        kind: CounterKind::PlusOnePlusOne,
                        on: CardPredicate::creature(),
                    },
                    intervening_if: None,
                    effects: vec![Effect::MayOnceEachTurn {
                        effects: vec![Effect::GainLife {
                            amount: EffectValue::X,
                        }],
                    }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn earth_kingdom_jailer() -> CardDefinition {
    let text_box = "When this creature enters, exile up to one target artifact, creature, or enchantment an opponent controls with mana value 3 or greater until this creature leaves the battlefield.";

    CardDefinition {
        key: "tla.earth_kingdom_jailer",
        scryfall_id: "9207362c-3605-4794-803f-ad1d0175fcca",
        printed: PrintedCharacteristics {
            name: "Earth Kingdom Jailer".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into(), "Ally".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::exile_until_source_leaves(
                    TargetSpec::PermanentOpponentControls {
                        predicate: CardPredicate {
                            card_types_any: vec![
                                CardType::Artifact,
                                CardType::Creature,
                                CardType::Enchantment,
                            ],
                            min_mana_value: Some(3),
                            ..Default::default()
                        },
                    },
                    0,
                )],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn earth_kingdom_protectors() -> CardDefinition {
    let text_box = "Vigilance\nSacrifice this creature: Another target Ally you control gains indestructible until end of turn. (Damage and effects that say \"destroy\" don't destroy it.)";
    let target = TargetSpec::PermanentYouControl {
        predicate: CardPredicate::subtype("Ally"),
    };

    CardDefinition {
        key: "tla.earth_kingdom_protectors",
        scryfall_id: "d263472e-1d75-4cb9-8f7b-986fa22bc841",
        printed: PrintedCharacteristics {
            name: "Earth Kingdom Protectors".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into(), "Ally".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Sacrificed)],
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::another(target.clone()),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(target),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
                    )],
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn earth_kingdom_soldier() -> CardDefinition {
    let text_box = "Vigilance\nWhen this creature enters, put a +1/+1 counter on each of up to two target creatures you control.";

    CardDefinition {
        key: "tla.earth_kingdom_soldier",
        scryfall_id: "2d543d35-945a-4ffa-beb7-7c5d4f894f79",
        printed: PrintedCharacteristics {
            name: "Earth Kingdom Soldier".into(),
            mana_cost: Some(ManaCost::parse("{4}{G/W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(3),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 0,
                        max: 2,
                        ..TargetRequirement::one(TargetSpec::CreatureYouControl)
                    },
                    effects: vec![Effect::ForEachTarget {
                        effects: vec![Effect::put_counters(
                            ObjectSelector::Target(TargetSpec::CreatureYouControl),
                            CounterKind::PlusOnePlusOne,
                            1,
                        )],
                    }],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn earth_kings_lieutenant() -> CardDefinition {
    let text_box = "Trample\nWhen this creature enters, put a +1/+1 counter on each other Ally creature you control.\nWhenever another Ally you control enters, put a +1/+1 counter on this creature.";

    CardDefinition {
        key: "tla.earth_kings_lieutenant",
        scryfall_id: "4533d155-5c56-41a5-9d76-2d1414ac47c9",
        printed: PrintedCharacteristics {
            name: "Earth King's Lieutenant".into(),
            mana_cost: Some(ManaCost::parse("{W}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into(), "Ally".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::another_you_control(CardPredicate {
                            subtype: Some("Ally".into()),
                            ..Default::default()
                        }),
                    },
                    effects: vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::put_counters(
                        ObjectSelector::each_other_you_control(CardPredicate {
                            card_type: Some(CardType::Creature),
                            subtype: Some("Ally".into()),
                            ..Default::default()
                        }),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn earth_rumble() -> CardDefinition {
    let text_box = "Earthbend 2. When you do, up to one target creature you control fights target creature an opponent controls. (To earthbend 2, target land you control becomes a 0/0 creature with haste that's still a land. Put two +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped. Creatures that fight each deal damage equal to their power to the other.)";

    CardDefinition {
        key: "tla.earth_rumble",
        scryfall_id: "62730505-56f1-4043-a8b9-4fb7bc508b47",
        printed: PrintedCharacteristics {
            name: "Earth Rumble".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::Earthbend {
                    count: EffectValue::Fixed(2),
                    what: ObjectSelector::Target(TargetSpec::LandYouControl),
                },
                Effect::WhenYouDo {
                    x: None,
                    effects: vec![
                        Effect::TargetClause {
                            requirement: TargetRequirement::up_to(
                                1,
                                TargetSpec::CreatureYouControl,
                            ),
                            effects: vec![],
                        },
                        Effect::TargetClause {
                            requirement: TargetRequirement::one(
                                TargetSpec::CreatureOpponentControls,
                            ),
                            effects: vec![Effect::fight_last_target()],
                        },
                    ],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn earth_rumble_wrestlers() -> CardDefinition {
    let text_box = "Reach\nThis creature gets +1/+0 and has trample as long as you control a land creature or a land entered the battlefield under your control this turn.";
    let condition = || {
        Some(Condition::AnyOf(vec![
            Condition::at_least(
                ObjectSelector::each_you_control(CardPredicate {
                    card_type: Some(CardType::Land),
                    card_types_any: vec![CardType::Creature],
                    ..Default::default()
                })
                .count(),
                1,
            ),
            Condition::LandEnteredThisTurn,
        ]))
    };

    CardDefinition {
        key: "tla.earth_rumble_wrestlers",
        scryfall_id: "74fca0b8-12e1-405f-b999-160d65fe0ade",
        printed: PrintedCharacteristics {
            name: "Earth Rumble Wrestlers".into(),
            mana_cost: Some(ManaCost::parse("{3}{R/G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Warrior".into(), "Performer".into()],
            power: Some(3),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Reach]),
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::This,
                    condition(),
                    vec![Modification::pump(1, 0)],
                ),
                StaticAbility::KeywordGrant(StaticKeywordGrant {
                    scope: StaticScope::This,
                    condition: condition(),
                    keywords: Keywords::of(&[Keyword::Trample]),
                }),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn earth_village_ruffians() -> CardDefinition {
    let text_box = "When this creature dies, earthbend 2. (Target land you control becomes a 0/0 creature with haste that's still a land. Put two +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped.)";

    CardDefinition {
        key: "tla.earth_village_ruffians",
        scryfall_id: "56d4e0b7-232f-4953-84a3-e6f17781aa45",
        printed: PrintedCharacteristics {
            name: "Earth Village Ruffians".into(),
            mana_cost: Some(ManaCost::parse("{2}{B/G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into(), "Rogue".into()],
            power: Some(3),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::Earthbend {
                    count: EffectValue::Fixed(2),
                    what: ObjectSelector::Target(TargetSpec::LandYouControl),
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn earthbender_ascension() -> CardDefinition {
    let text_box = "When this enchantment enters, earthbend 2. Then search your library for a basic land card, put it onto the battlefield tapped, then shuffle.\nLandfall — Whenever a land you control enters, put a quest counter on this enchantment. When you do, if it has four or more quest counters on it, put a +1/+1 counter on target creature you control. It gains trample until end of turn.";

    CardDefinition {
        key: "tla.earthbender_ascension",
        scryfall_id: "590a58ab-5e98-4031-8aa6-ce396dc1429f",
        printed: PrintedCharacteristics {
            name: "Earthbender Ascension".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![
                        Effect::Earthbend {
                            count: EffectValue::Fixed(2),
                            what: ObjectSelector::Target(TargetSpec::LandYouControl),
                        },
                        Effect::search_library(
                            CardPredicate::basic_land(),
                            EffectValue::Fixed(1),
                            vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                        ),
                    ],
                },
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::you_control(CardPredicate {
                            card_type: Some(CardType::Land),
                            ..Default::default()
                        }),
                    },
                    intervening_if: None,
                    // The reflexive trigger's "if" is asked as it would trigger.
                    effects: vec![
                        Effect::put_counters(ObjectSelector::This, CounterKind::Quest, 1),
                        Effect::If {
                            condition: Condition::at_least(
                                ObjectSelector::This.property(
                                    ObjectProperty::Counters(CounterKind::Quest),
                                    Aggregate::Sum,
                                ),
                                4,
                            ),
                            then: vec![Effect::WhenYouDo {
                                x: None,
                                effects: vec![
                                    Effect::put_counters(
                                        ObjectSelector::Target(TargetSpec::CreatureYouControl),
                                        CounterKind::PlusOnePlusOne,
                                        1,
                                    ),
                                    Effect::until_end_of_turn(
                                        ObjectSelector::Target(TargetSpec::CreatureYouControl),
                                        Modification::AddKeywords(Keywords::of(&[
                                            Keyword::Trample,
                                        ])),
                                    ),
                                ],
                            }],
                            otherwise: vec![],
                        },
                    ],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn earthbending_lesson() -> CardDefinition {
    let text_box = "Earthbend 4. (Target land you control becomes a 0/0 creature with haste that's still a land. Put four +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped.)";

    CardDefinition {
        key: "tla.earthbending_lesson",
        scryfall_id: "eccd63b3-3a3a-4661-9d6e-fb8152429bdb",
        printed: PrintedCharacteristics {
            name: "Earthbending Lesson".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![Effect::Earthbend {
                count: EffectValue::Fixed(4),
                what: ObjectSelector::Target(TargetSpec::LandYouControl),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn earthen_ally() -> CardDefinition {
    let text_box = "This creature gets +1/+0 for each color among Allies you control.\n{2}{W}{U}{B}{R}{G}: Earthbend 5. (Target land you control becomes a 0/0 creature with haste that's still a land. Put five +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped.)";

    CardDefinition {
        key: "tla.earthen_ally",
        scryfall_id: "d7a0f2d9-efa4-4a53-a24b-36694457bd1c",
        printed: PrintedCharacteristics {
            name: "Earthen Ally".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into(), "Ally".into()],
            power: Some(0),
            toughness: Some(2),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{W}{U}{B}{R}{G}"),
                effects: vec![Effect::Earthbend {
                    count: EffectValue::Fixed(5),
                    what: ObjectSelector::Target(TargetSpec::LandYouControl),
                }],
                ..Default::default()
            }],
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                None,
                vec![Modification::ModifyPt {
                    power: ObjectSelector::each_you_control(CardPredicate {
                        subtype: Some("Ally".into()),
                        ..Default::default()
                    })
                    .property(ObjectProperty::Colors, Aggregate::Distinct),
                    toughness: EffectValue::Fixed(0),
                }],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn elemental_teachings() -> CardDefinition {
    let text_box = "Search your library for up to four land cards with different names and reveal them. An opponent chooses two of those cards. Put the chosen cards into your graveyard and the rest onto the battlefield tapped, then shuffle.";

    CardDefinition {
        key: "tla.elemental_teachings",
        scryfall_id: "cac8ac35-6860-4839-ab85-93d409206c08",
        printed: PrintedCharacteristics {
            name: "Elemental Teachings".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![Effect::search_distinct_names(
                CardPredicate::card_type(CardType::Land),
                EffectValue::Fixed(4),
                vec![Effect::OpponentChoosesRevealed {
                    from: ObjectSelector::Selected,
                    count: 2,
                    effects: vec![
                        Effect::move_to(ObjectSelector::Selected, ZoneType::Graveyard),
                        Effect::put_onto_battlefield(ObjectSelector::Unselected, true),
                    ],
                }],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ember_island_production() -> CardDefinition {
    let text_box = "Choose one —\n• Create a token that's a copy of target creature you control, except it's not legendary and it's a 4/4 Hero in addition to its other types.\n• Create a token that's a copy of target creature an opponent controls, except it's not legendary and it's a 2/2 Coward in addition to its other types.";
    let production = |target: TargetSpec, size: i32, subtype: &str| {
        vec![Effect::CreateTokenCopy {
            count: 1.into(),
            of: ObjectSelector::Target(target),
            exceptions: vec![
                CopyException::Nonlegendary,
                CopyException::SetBasePt {
                    power: Some(size.into()),
                    toughness: Some(size.into()),
                },
                CopyException::AddSubtypes(vec![subtype.into()]),
            ],
        }]
    };

    CardDefinition {
        key: "tla.ember_island_production",
        scryfall_id: "0f79a7fc-36b1-4397-8e67-6638379d3a38",
        printed: PrintedCharacteristics {
            name: "Ember Island Production".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    production(TargetSpec::CreatureYouControl, 4, "Hero"),
                    production(TargetSpec::CreatureOpponentControls, 2, "Coward"),
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn energybending() -> CardDefinition {
    let text_box = "Lands you control gain all basic land types until end of turn.\nDraw a card.";

    CardDefinition {
        key: "tla.energybending",
        scryfall_id: "6c085441-e023-4032-89a0-d24ce5060ac3",
        printed: PrintedCharacteristics {
            name: "Energybending".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![
                Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate {
                        card_type: Some(CardType::Land),
                        ..Default::default()
                    }),
                    Modification::AddSubtypes(vec![
                        "Plains".into(),
                        "Island".into(),
                        "Swamp".into(),
                        "Mountain".into(),
                        "Forest".into(),
                    ]),
                ),
                Effect::draw_cards(EffectValue::Fixed(1)),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn enter_the_avatar_state() -> CardDefinition {
    let text_box = "Until end of turn, target creature you control becomes an Avatar in addition to its other types and gains flying, first strike, lifelink, and hexproof. (A creature with hexproof can't be the target of spells or abilities your opponents control.)";

    CardDefinition {
        key: "tla.enter_the_avatar_state",
        scryfall_id: "a8f3d2cb-d073-4df8-8769-49612628a377",
        printed: PrintedCharacteristics {
            name: "Enter the Avatar State".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![
                Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::CreatureYouControl),
                    Modification::AddSubtypes(vec!["Avatar".into()]),
                ),
                Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::CreatureYouControl),
                    Modification::AddKeywords(Keywords::of(&[
                        Keyword::Flying,
                        Keyword::FirstStrike,
                        Keyword::Lifelink,
                        Keyword::Hexproof,
                    ])),
                ),
            ],
            targeting: vec![TargetRequirement::one(TargetSpec::CreatureYouControl)],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fancy_footwork() -> CardDefinition {
    let text_box = "Untap one or two target creatures. They each get +2/+2 until end of turn.";

    CardDefinition {
        key: "tla.fancy_footwork",
        scryfall_id: "9c59f8c5-4063-4e5a-b684-fde175c4a981",
        printed: PrintedCharacteristics {
            name: "Fancy Footwork".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![Effect::ForEachTarget {
                effects: vec![
                    Effect::untap(ObjectSelector::Target(TargetSpec::Creature)),
                    Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::Creature),
                        Modification::pump(2, 2),
                    ),
                ],
            }],
            targeting: vec![TargetRequirement {
                max: 2,
                ..TargetRequirement::one(TargetSpec::Creature)
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fatal_fissure() -> CardDefinition {
    let text_box = "Choose target creature. When that creature dies this turn, you earthbend 4. (Target land you control becomes a 0/0 creature with haste that's still a land. Put four +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped.)";

    CardDefinition {
        key: "tla.fatal_fissure",
        scryfall_id: "3343933d-4425-4ede-8d92-876bd0c6df60",
        printed: PrintedCharacteristics {
            name: "Fatal Fissure".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Instant]),
            targeting: vec![TargetRequirement::one(TargetSpec::Creature)],
            spell_effects: vec![Effect::CreateDelayedTrigger {
                remember: Some(ObjectSelector::Target(TargetSpec::Creature)),
                event: DelayedEvent::Dies,
                frequency: DelayedFrequency::Once,
                expiry: DelayedExpiry::ThisTurn,
                effects: vec![Effect::Earthbend {
                    count: EffectValue::Fixed(4),
                    what: ObjectSelector::Target(TargetSpec::LandYouControl),
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fated_firepower() -> CardDefinition {
    let text_box = "Flash\nThis enchantment enters with X fire counters on it.\nIf a source you control would deal damage to an opponent or a permanent an opponent controls, it deals that much damage plus an amount of damage equal to the number of fire counters on this enchantment instead.";

    CardDefinition {
        key: "tla.fated_firepower",
        scryfall_id: "51352127-1f86-42e9-b4ca-2fd58b14e86b",
        printed: PrintedCharacteristics {
            name: "Fated Firepower".into(),
            mana_cost: Some(ManaCost::parse("{X}{R}{R}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            keywords: Keywords::of(&[Keyword::Flash]),
            replacement_effects: vec![
                ReplacementEffect::EntersWithCounters {
                    on: EntryScope::This,
                    kind: CounterKind::Fire,
                    count: EffectValue::X,
                    condition: None,
                },
                ReplacementEffect::ModifyDamage {
                    source: DamageSource::any(Actor::You),
                    recipient: DamageRecipient::any(Actor::Opponent),
                    combat: None,
                    transform: DamageTransform::add(EffectValue::Property {
                        of: Box::new(ObjectSelector::This),
                        property: ObjectProperty::Counters(CounterKind::Fire),
                        aggregate: Aggregate::Sum,
                    }),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fire_lord_azula() -> CardDefinition {
    let text_box = "Firebending 2 (Whenever this creature attacks, add {R}{R}. This mana lasts until end of combat.)\nWhenever you cast a spell while Fire Lord Azula is attacking, copy that spell. You may choose new targets for the copy. (A copy of a permanent spell becomes a token.)";

    CardDefinition {
        key: "tla.fire_lord_azula",
        scryfall_id: "bc6146bf-f0c6-4557-af6a-74c643d5fc01",
        printed: PrintedCharacteristics {
            name: "Fire Lord Azula".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{B}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Noble".into()],
            power: Some(4),
            toughness: Some(4),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    effects: vec![Effect::AddMana {
                        mana: Mana::parse("RR"),
                        amount: EffectValue::Fixed(1),
                        until_end_of_combat: true,
                    }],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::WhileSourceAttacking {
                        condition: Box::new(TriggerCondition::casts(
                            Actor::You,
                            CardPredicate::default(),
                        )),
                    },
                    effects: vec![Effect::CopyTriggeringObject],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fire_lord_zuko() -> CardDefinition {
    let text_box = "Firebending X, where X is Fire Lord Zuko's power. (Whenever this creature attacks, add X {R}. This mana lasts until end of combat.)\nWhenever you cast a spell from exile and whenever a permanent you control enters from exile, put a +1/+1 counter on each creature you control.";
    let counter_each_creature = || {
        vec![Effect::put_counters(
            ObjectSelector::each_you_control(CardPredicate::creature()),
            CounterKind::PlusOnePlusOne,
            1,
        )]
    };

    CardDefinition {
        key: "tla.fire_lord_zuko",
        scryfall_id: "e62d3bcc-7bb4-42be-90a9-caf3c1caa29d",
        printed: PrintedCharacteristics {
            name: "Fire Lord Zuko".into(),
            mana_cost: Some(ManaCost::parse("{R}{W}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Noble".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(4),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    effects: vec![Effect::AddMana {
                        mana: Mana::parse("R"),
                        amount: ObjectSelector::This
                            .property(ObjectProperty::Power, Aggregate::Sum),
                        until_end_of_combat: true,
                    }],
                },
                // One printed ability with two trigger events (CR 603.2): no
                // single event is both a cast and an entry from exile, so two
                // triggered abilities fire exactly when it does.
                Ability::Triggered {
                    condition: TriggerCondition::FromZone {
                        zone: ZoneType::Exile,
                        condition: Box::new(TriggerCondition::casts(
                            Actor::You,
                            CardPredicate::default(),
                        )),
                    },
                    intervening_if: None,
                    effects: counter_each_creature(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::FromZone {
                        zone: ZoneType::Exile,
                        condition: Box::new(TriggerCondition::EntersTheBattlefield {
                            subject: TriggerSubject::you_control(CardPredicate::default()),
                        }),
                    },
                    intervening_if: None,
                    effects: counter_each_creature(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fire_nation_attacks() -> CardDefinition {
    let text_box = "Create two 2/2 red Soldier creature tokens with firebending 1. (Whenever a creature with firebending 1 attacks, add {R}. This mana lasts until end of combat.)\nFlashback {8}{R} (You may cast this card from your graveyard for its flashback cost. Then exile it.)";

    CardDefinition {
        key: "tla.fire_nation_attacks",
        scryfall_id: "9cc10845-8989-46ca-a57a-fd728fca0729",
        printed: PrintedCharacteristics {
            name: "Fire Nation Attacks".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::create_tokens("token.soldier", 2)],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{8}{R}"),
                extra: Vec::new(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fire_nation_cadets() -> CardDefinition {
    let text_box = "This creature has firebending 2 as long as there's a Lesson card in your graveyard. (Whenever this creature attacks, add {R}{R}. This mana lasts until end of combat.)\n{2}: This creature gets +1/+0 until end of turn.";

    CardDefinition {
        key: "tla.fire_nation_cadets",
        scryfall_id: "1a3a862c-9c9a-41cd-94d1-2d0cff22a6cd",
        printed: PrintedCharacteristics {
            name: "Fire Nation Cadets".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(1),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::ActiveIf {
                    active_if: Condition::at_least(
                        ObjectSelector::zone_matching(
                            ZoneType::Graveyard,
                            Actor::You,
                            CardPredicate {
                                subtype: Some("Lesson".into()),
                                ..Default::default()
                            },
                        )
                        .count(),
                        1,
                    ),
                    condition: Box::new(TriggerCondition::attacks(
                        TriggerSubject::This,
                        Per::Object,
                    )),
                },
                effects: vec![Effect::AddMana {
                    mana: Mana::parse("RR"),
                    amount: EffectValue::Fixed(1),
                    until_end_of_combat: true,
                }],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(1, 0),
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fire_nation_engineer() -> CardDefinition {
    let text_box = "Raid — At the beginning of your end step, if you attacked this turn, put a +1/+1 counter on another target creature or Vehicle you control.";
    let creature_or_vehicle = CardPredicate {
        any_of: vec![CardPredicate::creature(), CardPredicate::subtype("Vehicle")],
        ..Default::default()
    };

    CardDefinition {
        key: "tla.fire_nation_engineer",
        scryfall_id: "5daba108-277d-46c8-ac35-7610f4786813",
        printed: PrintedCharacteristics {
            name: "Fire Nation Engineer".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Artificer".into()],
            power: Some(2),
            toughness: Some(3),
            // Attacking this turn cannot be undone, so the intervening-if
            // condition still holds as the ability resolves (CR 603.4).
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: Some(Condition::AttackedThisTurn),
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::another(TargetSpec::PermanentYouControl {
                        predicate: creature_or_vehicle.clone(),
                    }),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::Target(TargetSpec::PermanentYouControl {
                            predicate: creature_or_vehicle,
                        }),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fire_nation_raider() -> CardDefinition {
    let text_box = "Raid — When this creature enters, if you attacked this turn, create a Clue token. (It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")";

    CardDefinition {
        key: "tla.fire_nation_raider",
        scryfall_id: "ede1bbdb-c726-46e3-aaf1-b8cf2be2c341",
        printed: PrintedCharacteristics {
            name: "Fire Nation Raider".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(4),
            toughness: Some(2),
            // Attacking this turn cannot be undone, so the intervening-if
            // condition still holds as the ability resolves (CR 603.4).
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                intervening_if: Some(Condition::AttackedThisTurn),
                effects: vec![Effect::create_tokens("token.clue", 1)],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fire_nation_palace() -> CardDefinition {
    let text_box = "This land enters tapped unless you control a basic land.\n{T}: Add {R}.\n{1}{R}, {T}: Target creature you control gains firebending 4 until end of turn. (Whenever it attacks, add {R}{R}{R}{R}. This mana lasts until end of combat.)";

    CardDefinition {
        key: "tla.fire_nation_palace",
        scryfall_id: "c91ac3f2-9fcd-4b41-a168-ae7f70b67d3c",
        printed: PrintedCharacteristics {
            name: "Fire Nation Palace".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("R"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                mana_cost: ManaCost::parse("{1}{R}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::CreatureYouControl),
                    Modification::Firebending(4),
                )],
                ..Default::default()
            }],
            replacement_effects: vec![ReplacementEffect::EntersTappedUnless(
                managym_state::card::EntryUnless::Condition(Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate {
                        supertype: Some("basic".into()),
                        card_type: Some(CardType::Land),
                        ..Default::default()
                    })
                    .count(),
                    1,
                )),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fire_nation_warship() -> CardDefinition {
    let text_box = "Reach\nWhen this Vehicle dies, create a Clue token. (It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")\nCrew 2 (Tap any number of creatures you control with total power 2 or more: This Vehicle becomes an artifact creature until end of turn.)";

    CardDefinition {
        key: "tla.fire_nation_warship",
        scryfall_id: "41ecc1de-353e-4131-b735-d2ce18c9c2d5",
        printed: PrintedCharacteristics {
            name: "Fire Nation Warship".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Vehicle".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Reach]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::create_tokens("token.clue", 1)],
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
        ..Default::default()
    }
}

fn fire_navy_trebuchet() -> CardDefinition {
    let text_box = "Defender, reach\nWhenever you attack, create a 2/1 colorless Construct artifact creature token with flying named Ballistic Boulder that's tapped and attacking. Sacrifice that token at the beginning of the next end step.";

    CardDefinition {
        key: "tla.fire_navy_trebuchet",
        scryfall_id: "e58372cc-9a89-47a4-a0db-df5435e26cd3",
        printed: PrintedCharacteristics {
            name: "Fire Navy Trebuchet".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Wall".into()],
            power: Some(0),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Defender, Keyword::Reach]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(
                    TriggerSubject::you_control(CardPredicate::creature()),
                    Per::Batch,
                ),
                intervening_if: None,
                effects: vec![
                    Effect::CreateToken {
                        token: "token.ballistic_boulder".into(),
                        count: EffectValue::Fixed(1),
                        tapped_and_attacking: true,
                        tapped: false,
                    },
                    Effect::CreateDelayedTrigger {
                        remember: Some(ObjectSelector::CreatedThisWay),
                        event: DelayedEvent::EndStep { your_turn: false },
                        frequency: DelayedFrequency::Once,
                        expiry: DelayedExpiry::Never,
                        effects: vec![Effect::Sacrifice {
                            who: PlayerSelector::You,
                            what: ObjectSelector::Remembered,
                            optional: false,
                        }],
                    },
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fire_sages() -> CardDefinition {
    let text_box = "Firebending 1 (Whenever this creature attacks, add {R}. This mana lasts until end of combat.)\n{1}{R}{R}: Put a +1/+1 counter on this creature.";

    CardDefinition {
        key: "tla.fire_sages",
        scryfall_id: "71a9fa44-306f-417a-a9d9-991aff95025c",
        printed: PrintedCharacteristics {
            name: "Fire Sages".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Cleric".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                effects: vec![Effect::AddMana {
                    mana: Mana::parse("R"),
                    amount: EffectValue::Fixed(1),
                    until_end_of_combat: true,
                }],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{R}{R}"),
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn firebender_ascension() -> CardDefinition {
    let text_box = "When this enchantment enters, create a 2/2 red Soldier creature token with firebending 1.\nWhenever a creature you control attacking causes a triggered ability of that creature to trigger, put a quest counter on this enchantment. Then if it has four or more quest counters on it, you may copy that ability. You may choose new targets for the copy.";

    CardDefinition {
        key: "tla.firebender_ascension",
        scryfall_id: "2929b702-03c6-4cf0-a3f7-61b27f4803be",
        printed: PrintedCharacteristics {
            name: "Firebender Ascension".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![Effect::create_tokens("token.soldier", 1)],
                },
                Ability::Triggered {
                    condition: TriggerCondition::YourAttackingCreatureTriggers,
                    intervening_if: None,
                    effects: vec![
                        Effect::put_counters(ObjectSelector::This, CounterKind::Quest, 1),
                        Effect::If {
                            condition: Condition::at_least(
                                ObjectSelector::This.property(
                                    ObjectProperty::Counters(CounterKind::Quest),
                                    Aggregate::Sum,
                                ),
                                4,
                            ),
                            then: vec![Effect::OptionalPayment {
                                cost: PaymentCost::Mana(ManaCost::default()),
                                if_paid: vec![Effect::CopyTriggeringObject],
                                if_declined: vec![],
                            }],
                            otherwise: vec![],
                        },
                    ],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn firebending_lesson() -> CardDefinition {
    let text_box = "Kicker {4} (You may pay an additional {4} as you cast this spell.)\nFirebending Lesson deals 2 damage to target creature. If this spell was kicked, it deals 5 damage to that creature instead.";

    CardDefinition {
        key: "tla.firebending_lesson",
        scryfall_id: "fa940e68-010e-4b68-be8a-555d7068f7b4",
        printed: PrintedCharacteristics {
            name: "Firebending Lesson".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![Effect::If {
                condition: Condition::Kicked,
                then: vec![Effect::deal_damage(
                    5,
                    ObjectSelector::Target(TargetSpec::Creature),
                )],
                otherwise: vec![Effect::deal_damage(
                    2,
                    ObjectSelector::Target(TargetSpec::Creature),
                )],
            }],
            targeting: vec![TargetRequirement::one(TargetSpec::Creature)],
            additional_costs: vec![AdditionalCost::Kicker(ManaCost::parse("{4}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn firebending_student() -> CardDefinition {
    let text_box = "Prowess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn.)\nFirebending X, where X is this creature's power. (Whenever this creature attacks, add X {R}. This mana lasts until end of combat.)";

    CardDefinition {
        key: "tla.firebending_student",
        scryfall_id: "3b366f59-16fe-43cb-888d-1f93ef8fd332",
        printed: PrintedCharacteristics {
            name: "Firebending Student".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Monk".into()],
            power: Some(1),
            toughness: Some(2),
            abilities: vec![
                Ability::prowess(),
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    effects: vec![Effect::AddMana {
                        mana: Mana::parse("R"),
                        amount: ObjectSelector::This
                            .property(ObjectProperty::Power, Aggregate::Sum),
                        until_end_of_combat: true,
                    }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn first_time_flyer() -> CardDefinition {
    let text_box =
        "Flying\nThis creature gets +1/+1 as long as there's a Lesson card in your graveyard.";

    CardDefinition {
        key: "tla.first_time_flyer",
        scryfall_id: "ea22d29d-3a62-4ae2-91d5-21a678be9b48",
        printed: PrintedCharacteristics {
            name: "First-Time Flyer".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Pilot".into(), "Ally".into()],
            power: Some(1),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::at_least(
                    ObjectSelector::zone_matching(
                        ZoneType::Graveyard,
                        Actor::You,
                        CardPredicate {
                            subtype: Some("Lesson".into()),
                            ..Default::default()
                        },
                    )
                    .count(),
                    1,
                )),
                vec![Modification::pump(1, 1)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn flexible_waterbender() -> CardDefinition {
    let text_box = "Vigilance\nWaterbend {3}: This creature has base power and toughness 5/2 until end of turn. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}.)";

    CardDefinition {
        key: "tla.flexible_waterbender",
        scryfall_id: "1447ebce-7e48-4b21-a39c-740920538bdd",
        printed: PrintedCharacteristics {
            name: "Flexible Waterbender".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Warrior".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}"),
                waterbend: true,
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::SetBasePt {
                        power: Some(EffectValue::Fixed(5)),
                        toughness: Some(EffectValue::Fixed(2)),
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

fn flopsie_bumi_s_buddy() -> CardDefinition {
    let text_box = "When Flopsie enters, put a +1/+1 counter on each creature you control.\nEach creature you control with power 4 or greater can't be blocked by more than one creature.";

    CardDefinition {
        key: "tla.flopsie_bumi_s_buddy",
        scryfall_id: "082f4abc-c09f-42cf-977f-060875dfd411",
        printed: PrintedCharacteristics {
            name: "Flopsie, Bumi's Buddy".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Ape".into(), "Goat".into()],
            power: Some(4),
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::put_counters(
                    ObjectSelector::each_you_control(CardPredicate {
                        card_type: Some(CardType::Creature),
                        ..Default::default()
                    }),
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            }],
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::YouControl(CardPredicate {
                    min_power: Some(4),
                    card_type: Some(CardType::Creature),
                    ..Default::default()
                }),
                kind: Restriction::CantBeBlockedByMoreThanOne,
                unless: None,
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn foggy_bottom_swamp() -> CardDefinition {
    let text_box = "This land enters tapped.\n{T}: Add {B} or {G}.\n{4}, {T}, Sacrifice this land: Draw a card.";

    CardDefinition {
        key: "tla.foggy_bottom_swamp",
        scryfall_id: "226af626-873d-4bd2-b889-000f8316786f",
        printed: PrintedCharacteristics {
            name: "Foggy Bottom Swamp".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(["B", "G"].map(Mana::parse))],
                    ..Default::default()
                },
            ],
            replacement_effects: vec![ReplacementEffect::EntersTapped],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn foggy_swamp_hunters() -> CardDefinition {
    let text_box = "As long as you've drawn two or more cards this turn, this creature has lifelink and menace. (It can't be blocked except by two or more creatures.)";

    CardDefinition {
        key: "tla.foggy_swamp_hunters",
        scryfall_id: "3f6e5869-ca25-4b98-a844-8a498cb40aab",
        printed: PrintedCharacteristics {
            name: "Foggy Swamp Hunters".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Ranger".into(), "Ally".into()],
            power: Some(3),
            toughness: Some(4),
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::This,
                condition: Some(Condition::at_least(
                    EffectValue::player(PlayerSelector::You, PlayerQuantity::CardsDrawnThisTurn),
                    2,
                )),
                keywords: Keywords::of(&[Keyword::Lifelink, Keyword::Menace]),
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn foggy_swamp_spirit_keeper() -> CardDefinition {
    let text_box = "Lifelink\nWhenever you draw your second card each turn, create a 1/1 colorless Spirit creature token with \"This token can't block or be blocked by non-Spirit creatures.\"";

    CardDefinition {
        key: "tla.foggy_swamp_spirit_keeper",
        scryfall_id: "cd624be9-e960-4485-a8a9-2d5f2dd51777",
        printed: PrintedCharacteristics {
            name: "Foggy Swamp Spirit Keeper".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Druid".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Lifelink]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::Draws {
                    who: Actor::You,
                    nth: Some(2),
                },
                effects: vec![Effect::create_tokens("token.spirit", 1)],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn foggy_swamp_vinebender() -> CardDefinition {
    let text_box = "This creature can't be blocked by creatures with power 2 or less.\nWaterbend {5}: Put a +1/+1 counter on this creature. Activate only during your turn. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}.)";

    CardDefinition {
        key: "tla.foggy_swamp_vinebender",
        scryfall_id: "78a75317-94f7-47a4-b4da-5a027fa73248",
        printed: PrintedCharacteristics {
            name: "Foggy Swamp Vinebender".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Plant".into(), "Ally".into()],
            power: Some(4),
            toughness: Some(3),
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions {
                    own_turn_only: true,
                    ..Default::default()
                },
                mana_cost: ManaCost::parse("{5}"),
                waterbend: true,
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
                ..Default::default()
            }],
            statics: vec![StaticAbility::BlockRestriction(
                BlockRestriction::CantBeBlockedBy(CardPredicate {
                    max_power: Some(2),
                    ..Default::default()
                }),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn foggy_swamp_visions() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, waterbend {X}. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}.)\nExile X target creature cards from graveyards. For each creature card exiled this way, create a token that's a copy of it. At the beginning of your next end step, sacrifice those tokens.";
    let creature_card = || TargetSpec::GraveyardCard {
        predicate: CardPredicate::creature(),
    };

    CardDefinition {
        key: "tla.foggy_swamp_visions",
        scryfall_id: "3a46deaa-88f7-4eec-aa99-b85073847918",
        printed: PrintedCharacteristics {
            name: "Foggy Swamp Visions".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::Waterbend {
                generic: 0,
                x: 1,
            })],
            targeting: vec![TargetRequirement {
                max_x: true,
                ..TargetRequirement::one(creature_card())
            }],
            spell_effects: vec![Effect::ForEachTarget {
                effects: vec![
                    Effect::exile(ObjectSelector::Target(creature_card())),
                    Effect::create_token_copies(ObjectSelector::Target(creature_card()), 1),
                    Effect::CreateDelayedTrigger {
                        remember: Some(ObjectSelector::CreatedThisWay),
                        event: DelayedEvent::EndStep { your_turn: true },
                        frequency: DelayedFrequency::Once,
                        expiry: DelayedExpiry::Never,
                        effects: vec![Effect::Sacrifice {
                            who: PlayerSelector::You,
                            what: ObjectSelector::Remembered,
                            optional: false,
                        }],
                    },
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn forecasting_fortune_teller() -> CardDefinition {
    let text_box = "When this creature enters, create a Clue token. (It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")";

    CardDefinition {
        key: "tla.forecasting_fortune_teller",
        scryfall_id: "023e7ad4-6af0-4f29-a716-27a313974227",
        printed: PrintedCharacteristics {
            name: "Forecasting Fortune Teller".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Advisor".into(), "Ally".into()],
            power: Some(1),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::create_tokens("token.clue", 1)],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gather_the_white_lotus() -> CardDefinition {
    let text_box = "Create a 1/1 white Ally creature token for each Plains you control. Scry 2. (Look at the top two cards of your library, then put any number of them on the bottom and the rest on top in any order.)";

    CardDefinition {
        key: "tla.gather_the_white_lotus",
        scryfall_id: "96e2b3d0-f060-4f3c-9d12-a0444b202008",
        printed: PrintedCharacteristics {
            name: "Gather the White Lotus".into(),
            mana_cost: Some(ManaCost::parse("{4}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::create_tokens(
                    "token.ally",
                    ObjectSelector::each_you_control(CardPredicate {
                        subtype: Some("Plains".into()),
                        ..Default::default()
                    })
                    .count(),
                ),
                Effect::Scry { count: 2 },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn geyser_leaper() -> CardDefinition {
    let text_box = "Flying\nWaterbend {4}: Draw a card, then discard a card. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}.)";

    CardDefinition {
        key: "tla.geyser_leaper",
        scryfall_id: "4d25428d-e5a5-43c4-8544-43120ed1c4d5",
        printed: PrintedCharacteristics {
            name: "Geyser Leaper".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Warrior".into(), "Ally".into()],
            power: Some(4),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}"),
                waterbend: true,
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1)), Effect::discard()],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn giant_koi() -> CardDefinition {
    let text_box = "Waterbend {3}: This creature can't be blocked this turn. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}.)\nIslandcycling {2} ({2}, Discard this card: Search your library for an Island card, reveal it, put it into your hand, then shuffle.)";

    CardDefinition {
        key: "tla.giant_koi",
        scryfall_id: "3938ec1f-979c-48e5-bb13-bebace006a8f",
        printed: PrintedCharacteristics {
            name: "Giant Koi".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Fish".into()],
            power: Some(5),
            toughness: Some(7),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    zone: ActivationZone::Hand,
                    costs: vec![PaymentCost::source(How::Discarded)],
                    cycling: true,
                    mana_cost: ManaCost::parse("{2}"),
                    effects: vec![Effect::search_library(
                        CardPredicate {
                            subtype: Some("Island".into()),
                            ..Default::default()
                        },
                        EffectValue::Fixed(1),
                        vec![Effect::return_to_hand(ObjectSelector::Selected)],
                    )],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{3}"),
                    waterbend: true,
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::CantBeBlocked,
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

fn glider_kids() -> CardDefinition {
    let text_box = "Flying\nWhen this creature enters, scry 1. (Look at the top card of your library. You may put it on the bottom.)";

    CardDefinition {
        key: "tla.glider_kids",
        scryfall_id: "0613afb5-4cee-4132-8adf-404767ed8d07",
        printed: PrintedCharacteristics {
            name: "Glider Kids".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Pilot".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::Scry { count: 1 }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn glider_staff() -> CardDefinition {
    let text_box = "When this Equipment enters, airbend up to one target creature. (Exile it. While it's exiled, its owner may cast it for {2} rather than its mana cost.)\nEquipped creature gets +1/+1 and has flying.\nEquip {2}";

    CardDefinition {
        key: "tla.glider_staff",
        scryfall_id: "7517f2eb-a24d-49f6-82bf-08de55d3789a",
        printed: PrintedCharacteristics {
            name: "Glider Staff".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 0,
                        ..TargetRequirement::one(TargetSpec::Creature)
                    },
                    effects: vec![Effect::Airbend {
                        what: ObjectSelector::Target(TargetSpec::Creature),
                    }],
                }],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))],
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::Attached,
                    None,
                    vec![Modification::pump(1, 1)],
                ),
                StaticAbility::KeywordGrant(StaticKeywordGrant {
                    scope: StaticScope::Attached,
                    condition: None,
                    keywords: Keywords::of(&[Keyword::Flying]),
                }),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gran_gran() -> CardDefinition {
    let text_box = "Whenever Gran-Gran becomes tapped, draw a card, then discard a card.\nNoncreature spells you cast cost {1} less to cast as long as there are three or more Lesson cards in your graveyard.";

    CardDefinition {
        key: "tla.gran_gran",
        scryfall_id: "fa434b41-e5f7-4989-865a-95db67b05cb1",
        printed: PrintedCharacteristics {
            name: "Gran-Gran".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Peasant".into(), "Ally".into()],
            power: Some(1),
            toughness: Some(2),
            statics: vec![StaticAbility::SpellsCostLess(SpellCostReduction {
                first_on_own_turn: false,
                predicate: CardPredicate::noncreature(),
                condition: Condition::at_least(
                    ObjectSelector::zone_matching(
                        ZoneType::Graveyard,
                        Actor::You,
                        CardPredicate {
                            subtype: Some("Lesson".into()),
                            ..Default::default()
                        },
                    )
                    .count(),
                    3,
                ),
                generic: EffectValue::Fixed(1),
            })],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::BecomesTapped {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1)), Effect::discard()],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn great_divide_guide() -> CardDefinition {
    let text_box = "Each land and Ally you control has \"{T}: Add one mana of any color.\"";

    CardDefinition {
        key: "tla.great_divide_guide",
        scryfall_id: "cc3063ec-5ea6-46c1-8331-c740cbaf6c76",
        printed: PrintedCharacteristics {
            name: "Great Divide Guide".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Scout".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(3),
            statics: vec![
                StaticAbility::GrantsAnyColorManaAbility(CardPredicate {
                    card_type: Some(CardType::Land),
                    ..Default::default()
                }),
                StaticAbility::GrantsAnyColorManaAbility(CardPredicate {
                    subtype: Some("Ally".into()),
                    ..Default::default()
                }),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn guru_pathik() -> CardDefinition {
    let text_box = "When Guru Pathik enters, look at the top five cards of your library. You may reveal a Lesson, Saga, or Shrine card from among them and put it into your hand. Put the rest on the bottom of your library in a random order.\nWhenever you cast a Lesson, Saga, or Shrine spell, put a +1/+1 counter on another target creature you control.";
    let lesson_saga_or_shrine = CardPredicate {
        subtypes_any: vec!["Lesson".into(), "Saga".into(), "Shrine".into()],
        ..Default::default()
    };

    CardDefinition {
        key: "tla.guru_pathik",
        scryfall_id: "224a2241-0dce-4008-8d9c-86db40ec5f8b",
        printed: PrintedCharacteristics {
            name: "Guru Pathik".into(),
            mana_cost: Some(ManaCost::parse("{2}{G/U}{G/U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Monk".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(4),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![Effect::LookAndSelect {
                        max_mana_value: None,
                        to_battlefield: false,
                        random_order: true,
                        reveal: true,
                        look: EffectValue::Fixed(5),
                        min_select: 0,
                        max_select: 1,
                        predicate: lesson_saga_or_shrine.clone(),
                    }],
                },
                Ability::Triggered {
                    condition: TriggerCondition::casts(Actor::You, lesson_saga_or_shrine),
                    intervening_if: None,
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement::another(TargetSpec::CreatureYouControl),
                        effects: vec![Effect::put_counters(
                            ObjectSelector::Target(TargetSpec::CreatureYouControl),
                            CounterKind::PlusOnePlusOne,
                            1,
                        )],
                    }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn hakoda_selfless_commander() -> CardDefinition {
    let text_box = "Vigilance\nYou may look at the top card of your library any time.\nYou may cast Ally spells from the top of your library.\nSacrifice Hakoda: Creatures you control get +0/+5 and gain indestructible until end of turn.";

    CardDefinition {
        key: "tla.hakoda_selfless_commander",
        scryfall_id: "9aef3ddb-9bb7-42c8-975b-b1917955a416",
        printed: PrintedCharacteristics {
            name: "Hakoda, Selfless Commander".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Warrior".into(), "Ally".into()],
            power: Some(3),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            statics: vec![
                StaticAbility::LookAtLibraryTop,
                StaticAbility::CastFromLibraryTop(CardPredicate {
                    subtype: Some("Ally".into()),
                    ..Default::default()
                }),
            ],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Sacrificed)],
                effects: vec![
                    Effect::until_end_of_turn(
                        ObjectSelector::each_you_control(CardPredicate {
                            card_type: Some(CardType::Creature),
                            ..Default::default()
                        }),
                        Modification::pump(0, 5),
                    ),
                    Effect::until_end_of_turn(
                        ObjectSelector::each_you_control(CardPredicate {
                            card_type: Some(CardType::Creature),
                            ..Default::default()
                        }),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
                    ),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn hama_the_bloodbender() -> CardDefinition {
    let text_box = "When Hama enters, target opponent mills three cards. Exile up to one noncreature, nonland card from that player's graveyard. For as long as you control Hama, you may cast the exiled card during your turn by waterbending {X} rather than paying its mana cost, where X is its mana value. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}.)";

    CardDefinition {
        key: "tla.hama_the_bloodbender",
        scryfall_id: "6fa1197d-7b19-4d86-81e2-5c87de87757b",
        printed: PrintedCharacteristics {
            name: "Hama, the Bloodbender".into(),
            mana_cost: Some(ManaCost::parse("{2}{U/B}{U/B}{U/B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Warlock".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![
                    Effect::MillCards {
                        count: EffectValue::Fixed(3),
                        target: Some(TargetSpec::Opponent),
                        player: None,
                    },
                    Effect::ExileLinked {
                        chooser: LinkedChooser::Controller,
                        zone: ZoneType::Graveyard,
                        predicate: CardPredicate {
                            none_of: vec![
                                CardPredicate::card_type(CardType::Creature),
                                CardPredicate::card_type(CardType::Land),
                            ],
                            ..Default::default()
                        },
                        up_to: true,
                        grant: LinkedGrant::WaterbendManaValue,
                        target: TargetSpec::Opponent,
                    },
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn haru_hidden_talent() -> CardDefinition {
    let text_box = "Whenever another Ally you control enters, earthbend 1. (Target land you control becomes a 0/0 creature with haste that's still a land. Put a +1/+1 counter on it. When it dies or is exiled, return it to the battlefield tapped.)";

    CardDefinition {
        key: "tla.haru_hidden_talent",
        scryfall_id: "9657a0c0-2c26-4331-8e62-f032265a01af",
        printed: PrintedCharacteristics {
            name: "Haru, Hidden Talent".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["legendary".into()],
            subtypes: vec!["Human".into(), "Peasant".into(), "Ally".into()],
            power: Some(1),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::another_you_control(CardPredicate {
                        subtype: Some("Ally".into()),
                        ..Default::default()
                    }),
                },
                effects: vec![Effect::Earthbend {
                    count: EffectValue::Fixed(1),
                    what: ObjectSelector::Target(TargetSpec::LandYouControl),
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn heartless_act() -> CardDefinition {
    let text_box = "Choose one —\n• Destroy target creature with no counters on it.\n• Remove up to three counters from target creature.";

    CardDefinition {
        key: "tla.heartless_act",
        scryfall_id: "b57c57a8-d72b-4c6c-a2db-a7ef61190f42",
        printed: PrintedCharacteristics {
            name: "Heartless Act".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(TargetSpec::Permanent {
                            predicate: CardPredicate {
                                no_counters: true,
                                card_type: Some(CardType::Creature),
                                ..Default::default()
                            },
                        }),
                        effects: vec![Effect::destroy(ObjectSelector::Target(
                            TargetSpec::Permanent {
                                predicate: CardPredicate {
                                    no_counters: true,
                                    card_type: Some(CardType::Creature),
                                    ..Default::default()
                                },
                            },
                        ))],
                    }],
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(TargetSpec::Creature),
                        effects: vec![Effect::RemoveCounters {
                            from: ObjectSelector::Target(TargetSpec::Creature),
                            up_to: 3,
                            chosen: None,
                        }],
                    }],
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn hei_bai_spirit_of_balance() -> CardDefinition {
    let text_box = "Whenever Hei Bai enters or attacks, you may sacrifice another creature or artifact. If you do, put two +1/+1 counters on Hei Bai.\nWhen Hei Bai leaves the battlefield, put its counters on target creature you control.";
    let feed = || {
        vec![
            Effect::may_sacrifice(
                CardPredicate {
                    card_types_any: vec![CardType::Creature, CardType::Artifact],
                    ..Default::default()
                },
                true,
            ),
            Effect::if_you_do(vec![Effect::put_counters(
                ObjectSelector::This,
                CounterKind::PlusOnePlusOne,
                2,
            )]),
        ]
    };

    CardDefinition {
        key: "tla.hei_bai_spirit_of_balance",
        scryfall_id: "060d24e0-1567-41f1-ae8c-2d3b1834df3c",
        printed: PrintedCharacteristics {
            name: "Hei Bai, Spirit of Balance".into(),
            mana_cost: Some(ManaCost::parse("{2}{W/B}{W/B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Bear".into(), "Spirit".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: feed(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    effects: feed(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::LeavesTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![Effect::PutCountersFrom {
                        from: ObjectSelector::This,
                        on: ObjectSelector::Target(TargetSpec::CreatureYouControl),
                    }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn hermitic_herbalist() -> CardDefinition {
    let text_box = "{T}: Add one mana of any color.\n{T}: Add two mana in any combination of colors. Spend this mana only to cast Lesson spells.";

    CardDefinition {
        key: "tla.hermitic_herbalist",
        scryfall_id: "5d0ee441-a057-41b5-abb8-dc86864ac248",
        printed: PrintedCharacteristics {
            name: "Hermitic Herbalist".into(),
            mana_cost: Some(ManaCost::parse("{U}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Druid".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(3),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![one_mana_of_any_color(None)],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![two_mana_in_any_combination(ManaRestriction::spell([
                        "Lesson",
                    ]))],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn hog_monkey() -> CardDefinition {
    let text_box = "At the beginning of combat on your turn, target creature you control with a +1/+1 counter on it gains menace until end of turn. (It can't be blocked except by two or more creatures.)\nExhaust — {5}: Put two +1/+1 counters on this creature. (Activate each exhaust ability only once.)";

    CardDefinition {
        key: "tla.hog_monkey",
        scryfall_id: "4f442970-5355-4abf-8684-17daaa8e469b",
        printed: PrintedCharacteristics {
            name: "Hog-Monkey".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Boar".into(), "Monkey".into()],
            power: Some(3),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::PermanentYouControl {
                        predicate: CardPredicate {
                            with_counter: true,
                            card_type: Some(CardType::Creature),
                            ..Default::default()
                        },
                    }),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Menace])),
                )],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions {
                    exhaust: true,
                    ..Default::default()
                },
                mana_cost: ManaCost::parse("{5}"),
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    2,
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn honest_work() -> CardDefinition {
    let text_box = "Enchant creature an opponent controls\nWhen this Aura enters, tap enchanted creature and remove all counters from it.\nEnchanted creature loses all abilities and is a Citizen with base power and toughness 1/1 and \"{T}: Add {C}\" named Humble Merchant. (It loses all other creature types and names.)";

    CardDefinition {
        key: "tla.honest_work",
        scryfall_id: "57e0ccb0-22f0-4e4d-9a47-c4fec2c7f251",
        printed: PrintedCharacteristics {
            name: "Honest Work".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            statics: vec![
                StaticAbility::AttachedSetsCharacteristics(SetCharacteristics {
                    named: "Humble Merchant".into(),
                    creature_types: vec!["Citizen".into()],
                    power: 1,
                    toughness: 1,
                }),
                StaticAbility::AttachedHas(ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::add_mana(Mana::parse("1"))],
                    ..Default::default()
                }),
            ],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![
                    Effect::tap(ObjectSelector::Attached),
                    Effect::RemoveAllCounters {
                        from: ObjectSelector::Attached,
                    },
                ],
            }],
            spell_effects: vec![Effect::enchant(TargetSpec::CreatureOpponentControls)],
            targeting: vec![TargetRequirement::one(TargetSpec::CreatureOpponentControls)],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn how_to_start_a_riot() -> CardDefinition {
    let text_box = "Target creature gains menace until end of turn. (It can't be blocked except by two or more creatures.)\nCreatures target player controls get +2/+0 until end of turn.";

    CardDefinition {
        key: "tla.how_to_start_a_riot",
        scryfall_id: "23b3bf1e-ea85-47f5-8473-4d16615f68d7",
        printed: PrintedCharacteristics {
            name: "How to Start a Riot".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::Creature),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::Creature),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Menace])),
                    )],
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::Player),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::each(
                            Scope::TargetPlayerControls,
                            CardPredicate::creature(),
                        ),
                        Modification::pump(2, 0),
                    )],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn iguana_parrot() -> CardDefinition {
    let text_box = "Flying, vigilance\nProwess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn.)";

    CardDefinition {
        key: "tla.iguana_parrot",
        scryfall_id: "7faa3e3d-c08a-4908-85ef-1370d3f90815",
        printed: PrintedCharacteristics {
            name: "Iguana Parrot".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Lizard".into(), "Bird".into(), "Pirate".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            abilities: vec![Ability::prowess()],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn invasion_reinforcements() -> CardDefinition {
    let text_box = "Flash\nWhen this creature enters, create a 1/1 white Ally creature token.";

    CardDefinition {
        key: "tla.invasion_reinforcements",
        scryfall_id: "b8845bba-d116-43cd-8ae0-e553f3324d66",
        printed: PrintedCharacteristics {
            name: "Invasion Reinforcements".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Warrior".into(), "Ally".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::create_tokens("token.ally", 1)],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn invasion_submersible() -> CardDefinition {
    let text_box = "When this Vehicle enters, return up to one other target nonland permanent to its owner's hand.\nExhaust — Waterbend {3}: This Vehicle becomes an artifact creature. Put three +1/+1 counters on it. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}. Activate each exhaust ability only once.)";

    CardDefinition {
        key: "tla.invasion_submersible",
        scryfall_id: "af5299f5-1633-4c07-ade5-fd47e29ea4aa",
        printed: PrintedCharacteristics {
            name: "Invasion Submersible".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Vehicle".into()],
            power: Some(0),
            toughness: Some(0),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 0,
                        another: true,
                        ..TargetRequirement::one(TargetSpec::Permanent {
                            predicate: CardPredicate::nonland(),
                        })
                    },
                    effects: vec![Effect::return_to_hand(ObjectSelector::Target(
                        TargetSpec::Permanent {
                            predicate: CardPredicate::nonland(),
                        },
                    ))],
                }],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions {
                    exhaust: true,
                    ..Default::default()
                },
                mana_cost: ManaCost::parse("{3}"),
                waterbend: true,
                effects: vec![
                    Effect::indefinitely(ObjectSelector::This, Modification::BecomeCreature),
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 3),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn invasion_tactics() -> CardDefinition {
    let text_box = "When this enchantment enters, creatures you control get +2/+2 until end of turn.\nWhenever one or more Allies you control deal combat damage to a player, draw a card.";

    CardDefinition {
        key: "tla.invasion_tactics",
        scryfall_id: "27c6330d-49f6-4707-b4d4-d1411fa422eb",
        printed: PrintedCharacteristics {
            name: "Invasion Tactics".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::each_you_control(CardPredicate::creature()),
                        Modification::pump(2, 2),
                    )],
                },
                Ability::Triggered {
                    condition: TriggerCondition::DealsCombatDamage {
                        subject: TriggerSubject::you_control(CardPredicate {
                            subtype: Some("Ally".into()),
                            ..Default::default()
                        }),
                        to: Some(Actor::AnyPlayer),
                        per: Per::Batch,
                    },
                    intervening_if: None,
                    effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn iroh_grand_lotus() -> CardDefinition {
    let text_box = "Firebending 2\nDuring your turn, each non-Lesson instant and sorcery card in your graveyard has flashback. The flashback cost is equal to that card's mana cost. (You may cast a card from your graveyard for its flashback cost. Then exile it.)\nDuring your turn, each Lesson card in your graveyard has flashback {1}.";

    CardDefinition {
        key: "tla.iroh_grand_lotus",
        scryfall_id: "879b73d3-4552-4fdc-baee-c4d097ae9a4f",
        printed: PrintedCharacteristics {
            name: "Iroh, Grand Lotus".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}{R}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["legendary".into()],
            subtypes: vec!["Human".into(), "Noble".into(), "Ally".into()],
            power: Some(5),
            toughness: Some(5),
            statics: vec![StaticAbility::GraveyardSpellsHaveFlashback],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                effects: vec![Effect::AddMana {
                    mana: Mana::parse("RR"),
                    amount: EffectValue::Fixed(1),
                    until_end_of_combat: true,
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn iroh_s_demonstration() -> CardDefinition {
    let text_box = "Choose one —\n• Iroh's Demonstration deals 1 damage to each creature your opponents control.\n• Iroh's Demonstration deals 4 damage to target creature.";

    CardDefinition {
        key: "tla.iroh_s_demonstration",
        scryfall_id: "18d15fed-1f8f-4407-a221-a47ce75001a8",
        printed: PrintedCharacteristics {
            name: "Iroh's Demonstration".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    vec![Effect::deal_damage(
                        1,
                        ObjectSelector::each(Scope::OpponentsControl, CardPredicate::creature()),
                    )],
                    vec![Effect::deal_damage(
                        4,
                        ObjectSelector::Target(TargetSpec::Creature),
                    )],
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn iroh_tea_master() -> CardDefinition {
    let text_box = "When Iroh enters, create a Food token.\nAt the beginning of combat on your turn, you may have target opponent gain control of target permanent you control. When you do, create a 1/1 white Ally creature token. Put a +1/+1 counter on that token for each permanent you own that your opponents control.";
    let yours = || TargetSpec::PermanentYouControl {
        predicate: CardPredicate::default(),
    };

    CardDefinition {
        key: "tla.iroh_tea_master",
        scryfall_id: "d1f5e10d-0a89-4129-9717-a921f20d3616",
        printed: PrintedCharacteristics {
            name: "Iroh, Tea Master".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Citizen".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![Effect::create_tokens("token.food", 1)],
                },
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                    intervening_if: None,
                    // In a two-player game the target opponent is the opponent.
                    effects: vec![
                        Effect::TargetClause {
                            requirement: TargetRequirement::one(TargetSpec::Opponent),
                            effects: vec![],
                        },
                        Effect::TargetClause {
                            requirement: TargetRequirement::one(yours()),
                            effects: vec![Effect::OptionalPayment {
                                cost: PaymentCost::Mana(ManaCost::default()),
                                if_paid: vec![
                                    Effect::GainControl {
                                        player: PlayerSelector::EachOpponent,
                                        what: ObjectSelector::Target(yours()),
                                        duration: EffectDuration::Indefinite,
                                    },
                                    Effect::WhenYouDo {
                                        x: None,
                                        effects: vec![
                                            Effect::create_tokens("token.ally", 1),
                                            Effect::put_counters(
                                                ObjectSelector::CreatedThisWay,
                                                CounterKind::PlusOnePlusOne,
                                                ObjectSelector::each(
                                                    Scope::YouOwnOpponentsControl,
                                                    CardPredicate::default(),
                                                )
                                                .count(),
                                            ),
                                        ],
                                    },
                                ],
                                if_declined: vec![],
                            }],
                        },
                    ],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn itll_quench_ya() -> CardDefinition {
    let text_box = "Counter target spell unless its controller pays {2}.";

    CardDefinition {
        key: "tla.itll_quench_ya",
        scryfall_id: "47c25e41-f43c-4447-81b5-b9631448bd29",
        printed: PrintedCharacteristics {
            name: "It'll Quench Ya!".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![Effect::CounterUnlessPays {
                cost: PaymentCost::Mana(ManaCost::parse("{2}")),
            }],
            targeting: vec![TargetRequirement::one(TargetSpec::Spell)],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn jasmine_dragon_tea_shop() -> CardDefinition {
    let text_box = "{T}: Add {C}.\n{T}: Add one mana of any color. Spend this mana only to cast an Ally spell or activate an ability of an Ally source.\n{5}, {T}: Create a 1/1 white Ally creature token.";

    CardDefinition {
        key: "tla.jasmine_dragon_tea_shop",
        scryfall_id: "da2c83d4-a95f-47ff-a08f-694eb78d6b9b",
        printed: PrintedCharacteristics {
            name: "Jasmine Dragon Tea Shop".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("1"),
            }],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![one_mana_of_any_color(Some(ManaRestriction::only(
                        ["Ally"],
                        ["Ally"],
                    )))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    mana_cost: ManaCost::parse("{5}"),
                    effects: vec![Effect::create_tokens("token.ally", 1)],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn jeong_jeong_the_deserter() -> CardDefinition {
    let text_box = "Firebending 1 (Whenever this creature attacks, add {R}. This mana lasts until end of combat.)\nExhaust — {3}: Put a +1/+1 counter on Jeong Jeong. When you next cast a Lesson spell this turn, copy it and you may choose new targets for the copy. (Activate each exhaust ability only once.)";

    CardDefinition {
        key: "tla.jeong_jeong_the_deserter",
        scryfall_id: "a9f63d3b-bee5-48bc-8b04-d8b24b0bda6e",
        printed: PrintedCharacteristics {
            name: "Jeong Jeong, the Deserter".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Rebel".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                effects: vec![Effect::AddMana {
                    mana: Mana::parse("R"),
                    amount: EffectValue::Fixed(1),
                    until_end_of_combat: true,
                }],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions {
                    exhaust: true,
                    ..Default::default()
                },
                mana_cost: ManaCost::parse("{3}"),
                effects: vec![
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                    Effect::copy_next_spell_this_turn(CardPredicate::subtype("Lesson")),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn jeong_jeongs_deserters() -> CardDefinition {
    let text_box = "When this creature enters, put a +1/+1 counter on target creature.";

    CardDefinition {
        key: "tla.jeong_jeongs_deserters",
        scryfall_id: "060966f9-5e56-4512-9ef3-2b216daf093c",
        printed: PrintedCharacteristics {
            name: "Jeong Jeong's Deserters".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Rebel".into(), "Ally".into()],
            power: Some(1),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::put_counters(
                    ObjectSelector::Target(TargetSpec::Creature),
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn jet_freedom_fighter() -> CardDefinition {
    let text_box = "When Jet enters, he deals damage equal to the number of creatures you control to target creature an opponent controls.\nWhen Jet dies, put a +1/+1 counter on each of up to two target creatures.";

    CardDefinition {
        key: "tla.jet_freedom_fighter",
        scryfall_id: "9202c044-15e4-4218-a94d-16287ba19d69",
        printed: PrintedCharacteristics {
            name: "Jet, Freedom Fighter".into(),
            mana_cost: Some(ManaCost::parse("{2}{R/W}{R/W}{R/W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["legendary".into()],
            subtypes: vec!["Human".into(), "Rebel".into(), "Ally".into()],
            power: Some(3),
            toughness: Some(1),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::deal_damage(
                        ObjectSelector::each_you_control(CardPredicate {
                            card_type: Some(CardType::Creature),
                            ..Default::default()
                        })
                        .count(),
                        ObjectSelector::Target(TargetSpec::CreatureOpponentControls),
                    )],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::Dies {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement {
                            min: 0,
                            max: 2,
                            ..TargetRequirement::one(TargetSpec::Creature)
                        },
                        effects: vec![Effect::ForEachTarget {
                            effects: vec![Effect::put_counters(
                                ObjectSelector::Target(TargetSpec::Creature),
                                CounterKind::PlusOnePlusOne,
                                1,
                            )],
                        }],
                    }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn jet_s_brainwashing() -> CardDefinition {
    let text_box = "Kicker {3} (You may pay an additional {3} as you cast this spell.)\nTarget creature can't block this turn. If this spell was kicked, gain control of that creature until end of turn, untap it, and it gains haste until end of turn.\nCreate a Clue token. (It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")";

    CardDefinition {
        key: "tla.jet_s_brainwashing",
        scryfall_id: "b17e8bdb-4b91-4a9d-bfe1-8a55f0bd040b",
        printed: PrintedCharacteristics {
            name: "Jet's Brainwashing".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::Creature),
                    Modification::CantBlock,
                ),
                Effect::If {
                    condition: Condition::Kicked,
                    then: vec![
                        Effect::GainControl {
                            player: PlayerSelector::You,
                            what: ObjectSelector::Target(TargetSpec::Creature),
                            duration: EffectDuration::EndOfTurn,
                        },
                        Effect::untap(ObjectSelector::Target(TargetSpec::Creature)),
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(TargetSpec::Creature),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                        ),
                    ],
                    otherwise: vec![],
                },
                Effect::create_tokens("token.clue", 1),
            ],
            additional_costs: vec![AdditionalCost::Kicker(ManaCost::parse("{3}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn joo_dee_one_of_many() -> CardDefinition {
    let text_box = "{B}, {T}: Surveil 1. Create a token that's a copy of this creature, then sacrifice an artifact or creature. Activate only as a sorcery. (To surveil 1, look at the top card of your library. You may put it into your graveyard.)";

    CardDefinition {
        key: "tla.joo_dee_one_of_many",
        scryfall_id: "7ae1439f-a0c4-42c2-a4f3-8851defa981e",
        printed: PrintedCharacteristics {
            name: "Joo Dee, One of Many".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Advisor".into()],
            power: Some(2),
            toughness: Some(2),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{B}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![
                    Effect::Surveil { count: 1 },
                    Effect::create_token_copies(ObjectSelector::This, 1),
                    Effect::Sacrifice {
                        who: PlayerSelector::You,
                        what: ObjectSelector::chosen(CardPredicate {
                            card_types_any: vec![CardType::Artifact, CardType::Creature],
                            ..Default::default()
                        }),
                        optional: false,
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

fn june_bounty_hunter() -> CardDefinition {
    let text_box = "June can't be blocked as long as you've drawn two or more cards this turn.\n{1}, Sacrifice another creature: Create a Clue token. Activate only during your turn. (It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")";

    CardDefinition {
        key: "tla.june_bounty_hunter",
        scryfall_id: "148bbaab-bc7b-46ab-8e18-ade69d71d847",
        printed: PrintedCharacteristics {
            name: "June, Bounty Hunter".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Mercenary".into()],
            power: Some(2),
            toughness: Some(2),
            statics: vec![StaticAbility::CantBeBlockedIf(Condition::at_least(
                EffectValue::player(PlayerSelector::You, PlayerQuantity::CardsDrawnThisTurn),
                2,
            ))],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    count: 1,
                    predicate: CardPredicate {
                        card_type: Some(CardType::Creature),
                        ..Default::default()
                    },
                    another: true,
                })],
                restrictions: ActivationRestrictions {
                    own_turn_only: true,
                    ..Default::default()
                },
                mana_cost: ManaCost::parse("{1}"),
                effects: vec![Effect::create_tokens("token.clue", 1)],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn katara_bending_prodigy() -> CardDefinition {
    let text_box = "At the beginning of your end step, if Katara is tapped, put a +1/+1 counter on her.\nWaterbend {6}: Draw a card. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}.)";

    CardDefinition {
        key: "tla.katara_bending_prodigy",
        scryfall_id: "e8372167-383f-4302-a8ea-b6bf495c870c",
        printed: PrintedCharacteristics {
            name: "Katara, Bending Prodigy".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Warrior".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: Some(Condition::SourceTapped),
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{6}"),
                waterbend: true,
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn katara_the_fearless() -> CardDefinition {
    let text_box = "If a triggered ability of an Ally you control triggers, that ability triggers an additional time.";

    CardDefinition {
        key: "tla.katara_the_fearless",
        scryfall_id: "b0a18f8b-7364-4375-b2e1-e2f15978517f",
        printed: PrintedCharacteristics {
            name: "Katara, the Fearless".into(),
            mana_cost: Some(ManaCost::parse("{G}{W}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Warrior".into(), "Ally".into()],
            power: Some(3),
            toughness: Some(3),
            statics: vec![StaticAbility::TriggersAdditionalTime(
                CardPredicate::subtype("Ally"),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn katara_water_tribe_s_hope() -> CardDefinition {
    let text_box = "Vigilance\nWhen Katara enters, create a 1/1 white Ally creature token.\nWaterbend {X}: Creatures you control have base power and toughness X/X until end of turn. X can't be 0. Activate only during your turn. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}.)";

    CardDefinition {
        key: "tla.katara_water_tribe_s_hope",
        scryfall_id: "9ec03308-59a2-417a-938f-bdda75080e43",
        printed: PrintedCharacteristics {
            name: "Katara, Water Tribe's Hope".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Warrior".into(), "Ally".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::create_tokens("token.ally", 1)],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions {
                    own_turn_only: true,
                    ..Default::default()
                },
                mana_cost: ManaCost::parse("{X}"),
                waterbend: true,
                x_min: 1,
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate {
                        card_type: Some(CardType::Creature),
                        ..Default::default()
                    }),
                    Modification::SetBasePt {
                        power: Some(EffectValue::X),
                        toughness: Some(EffectValue::X),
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

fn knowledge_seeker() -> CardDefinition {
    let text_box = "Vigilance\nWhenever you draw your second card each turn, put a +1/+1 counter on this creature.\nWhen this creature dies, create a Clue token. (It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")";

    CardDefinition {
        key: "tla.knowledge_seeker",
        scryfall_id: "8554e862-f78a-42f5-b876-076aac6c9504",
        printed: PrintedCharacteristics {
            name: "Knowledge Seeker".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Fox".into(), "Spirit".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::Draws {
                        who: Actor::You,
                        nth: Some(2),
                    },
                    effects: vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::Dies {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::create_tokens("token.clue", 1)],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn koh_the_face_stealer() -> CardDefinition {
    let text_box = "When Koh enters, exile up to one other target creature.\nWhenever another nontoken creature dies, you may exile it.\nPay 1 life: Choose a creature card exiled with Koh.\nKoh has all activated and triggered abilities of the last chosen card.";

    CardDefinition {
        key: "tla.koh_the_face_stealer",
        scryfall_id: "28f6fa32-5058-4c29-9ba8-9d8f2057eb6d",
        printed: PrintedCharacteristics {
            name: "Koh, the Face Stealer".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Shapeshifter".into(), "Spirit".into()],
            power: Some(6),
            toughness: Some(6),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement {
                            min: 0,
                            another: true,
                            ..TargetRequirement::one(TargetSpec::Creature)
                        },
                        effects: vec![Effect::exile_linked(
                            ObjectSelector::Target(TargetSpec::Creature),
                            LinkedExile::WithSource,
                        )],
                    }],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::Dies {
                        subject: TriggerSubject::another(
                            CardPredicate::creature().and_not(CardPredicate::token()),
                        ),
                    },
                    effects: vec![Effect::MayExileTriggeringWithSource],
                },
            ],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Life(1)],
                effects: vec![Effect::ChooseExiledWithSource {
                    predicate: CardPredicate::creature(),
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn kyoshi_battle_fan() -> CardDefinition {
    let text_box = "When this Equipment enters, create a 1/1 white Ally creature token, then attach this Equipment to it.\nEquipped creature gets +1/+0.\nEquip {2} ({2}: Attach to target creature you control. Equip only as a sorcery.)";

    CardDefinition {
        key: "tla.kyoshi_battle_fan",
        scryfall_id: "257e6862-96fe-4312-aff2-509d0696843a",
        printed: PrintedCharacteristics {
            name: "Kyoshi Battle Fan".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![
                    Effect::create_tokens("token.ally", 1),
                    Effect::SelectCards {
                        may: false,
                        distinct_names: false,
                        from: ObjectSelector::CreatedThisWay,
                        predicate: CardPredicate::creature(),
                        max_mana_value: None,
                        min: 1,
                        max: EffectValue::Fixed(1),
                        effects: vec![Effect::AttachSourceTo {
                            what: ObjectSelector::Selected,
                        }],
                        if_declined: vec![],
                    },
                ],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::pump(1, 0)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn kyoshi_island_plaza() -> CardDefinition {
    let text_box = "When Kyoshi Island Plaza enters, search your library for up to X basic land cards, where X is the number of Shrines you control. Put those cards onto the battlefield tapped, then shuffle.\nWhenever another Shrine you control enters, search your library for a basic land card, put it onto the battlefield tapped, then shuffle.";

    CardDefinition {
        key: "tla.kyoshi_island_plaza",
        scryfall_id: "9c25ea98-9823-4487-bf6b-ee29ce5a4ed8",
        printed: PrintedCharacteristics {
            name: "Kyoshi Island Plaza".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Shrine".into()],
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::search_library(
                        CardPredicate::basic_land(),
                        ObjectSelector::each_you_control(CardPredicate {
                            subtype: Some("Shrine".into()),
                            ..Default::default()
                        })
                        .count(),
                        vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                    )],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::another_you_control(CardPredicate {
                            subtype: Some("Shrine".into()),
                            ..Default::default()
                        }),
                    },
                    effects: vec![Effect::search_library(
                        CardPredicate::basic_land(),
                        EffectValue::Fixed(1),
                        vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                    )],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn kyoshi_village() -> CardDefinition {
    let text_box = "This land enters tapped.\n{T}: Add {G} or {W}.\n{4}, {T}, Sacrifice this land: Draw a card.";

    CardDefinition {
        key: "tla.kyoshi_village",
        scryfall_id: "8d5f3008-2af8-4e81-8847-1c91f524e747",
        printed: PrintedCharacteristics {
            name: "Kyoshi Village".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(["G", "W"].map(Mana::parse))],
                    ..Default::default()
                },
            ],
            replacement_effects: vec![ReplacementEffect::EntersTapped],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn kyoshi_warriors() -> CardDefinition {
    let text_box = "When this creature enters, create a 1/1 white Ally creature token.";

    CardDefinition {
        key: "tla.kyoshi_warriors",
        scryfall_id: "211045e1-85c7-4088-b830-a2afa0fe520b",
        printed: PrintedCharacteristics {
            name: "Kyoshi Warriors".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Warrior".into(), "Ally".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::create_tokens("token.ally", 1)],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn leaves_from_the_vine() -> CardDefinition {
    let text_box = "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after III.)\nI — Mill three cards, then create a Food token. (It's an artifact with \"{2}, {T}, Sacrifice this token: You gain 3 life.\")\nII — Put a +1/+1 counter on each of up to two target creatures you control.\nIII — Draw a card if there's a creature or Lesson card in your graveyard.";

    CardDefinition {
        key: "tla.leaves_from_the_vine",
        scryfall_id: "b18995c2-efe3-46ca-8204-e2dc0e42f6e3",
        printed: PrintedCharacteristics {
            name: "Leaves from the Vine".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(
                    1,
                    vec![
                        Effect::MillCards {
                            count: EffectValue::Fixed(3),
                            target: None,
                            player: None,
                        },
                        Effect::create_tokens("token.food", 1),
                    ],
                ),
                Ability::chapter(
                    2,
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement {
                            min: 0,
                            max: 2,
                            ..TargetRequirement::one(TargetSpec::CreatureYouControl)
                        },
                        effects: vec![Effect::put_counters(
                            ObjectSelector::Targets(TargetSpec::CreatureYouControl),
                            CounterKind::PlusOnePlusOne,
                            1,
                        )],
                    }],
                ),
                Ability::chapter(
                    3,
                    vec![Effect::If {
                        condition: Condition::at_least(
                            ObjectSelector::zone_matching(
                                ZoneType::Graveyard,
                                Actor::You,
                                CardPredicate {
                                    any_of: vec![
                                        CardPredicate::creature(),
                                        CardPredicate::subtype("Lesson"),
                                    ],
                                    ..Default::default()
                                },
                            )
                            .count(),
                            1,
                        ),
                        then: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                        otherwise: vec![],
                    }],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn lo_and_li_twin_tutors() -> CardDefinition {
    let text_box = "When Lo and Li enter, search your library for a Lesson or Noble card, reveal it, put it into your hand, then shuffle.\nNoble creatures you control and Lesson spells you control have lifelink.";

    CardDefinition {
        key: "tla.lo_and_li_twin_tutors",
        scryfall_id: "cba9260d-ef07-4429-99f9-6004cc1fea0f",
        printed: PrintedCharacteristics {
            name: "Lo and Li, Twin Tutors".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Advisor".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::search_library(
                    CardPredicate {
                        subtypes_any: vec!["Lesson".into(), "Noble".into()],
                        ..Default::default()
                    },
                    1.into(),
                    vec![Effect::return_to_hand(ObjectSelector::Selected)],
                )],
            }],
            statics: vec![
                StaticAbility::KeywordGrant(StaticKeywordGrant {
                    scope: StaticScope::SpellsYouControl(CardPredicate {
                        subtype: Some("Lesson".into()),
                        ..Default::default()
                    }),
                    condition: None,
                    keywords: Keywords::of(&[Keyword::Lifelink]),
                }),
                StaticAbility::KeywordGrant(StaticKeywordGrant {
                    scope: StaticScope::YouControl(CardPredicate {
                        card_type: Some(CardType::Creature),
                        subtype: Some("Noble".into()),
                        ..Default::default()
                    }),
                    condition: None,
                    keywords: Keywords::of(&[Keyword::Lifelink]),
                }),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn long_feng_grand_secretariat() -> CardDefinition {
    let text_box = "Whenever another creature you control or a land you control is put into a graveyard from the battlefield, put a +1/+1 counter on target creature you control.";

    CardDefinition {
        key: "tla.long_feng_grand_secretariat",
        scryfall_id: "a3eb92fe-bc59-4472-9028-f368bd015609",
        printed: PrintedCharacteristics {
            name: "Long Feng, Grand Secretariat".into(),
            mana_cost: Some(ManaCost::parse("{1}{B/G}{B/G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Advisor".into()],
            power: Some(2),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                // Long Feng is no land, so "another" only ever excludes it as a
                // creature; a land creature matches once.
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::another_you_control(CardPredicate {
                        card_types_any: vec![CardType::Creature, CardType::Land],
                        ..Default::default()
                    }),
                },
                intervening_if: None,
                effects: vec![Effect::put_counters(
                    ObjectSelector::Target(TargetSpec::CreatureYouControl),
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn lost_days() -> CardDefinition {
    let text_box = "The owner of target creature or enchantment puts it into their library second from the top or on the bottom. You create a Clue token. (It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")";

    CardDefinition {
        key: "tla.lost_days",
        scryfall_id: "db8e88e3-0931-403f-90e7-3c22c0b61dac",
        printed: PrintedCharacteristics {
            name: "Lost Days".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![
                Effect::OwnerPutsIntoLibrary {
                    if_top: Vec::new(),
                    top: false,
                    target: TargetSpec::Permanent {
                        predicate: CardPredicate {
                            card_types_any: vec![CardType::Creature, CardType::Enchantment],
                            ..Default::default()
                        },
                    },
                },
                Effect::create_tokens("token.clue", 1),
            ],
            targeting: vec![TargetRequirement::one(TargetSpec::Permanent {
                predicate: CardPredicate {
                    card_types_any: vec![CardType::Creature, CardType::Enchantment],
                    ..Default::default()
                },
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mai_jaded_edge() -> CardDefinition {
    let text_box = "Prowess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn.)\nExhaust — {3}: Put a double strike counter on Mai. (Activate each exhaust ability only once.)";

    CardDefinition {
        key: "tla.mai_jaded_edge",
        scryfall_id: "732e6bc9-0798-4c00-aea0-5ef4298b45f5",
        printed: PrintedCharacteristics {
            name: "Mai, Jaded Edge".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["legendary".into()],
            subtypes: vec!["Human".into(), "Noble".into()],
            power: Some(1),
            toughness: Some(3),
            abilities: vec![Ability::prowess()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions {
                    exhaust: true,
                    ..Default::default()
                },
                mana_cost: ManaCost::parse("{3}"),
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::DoubleStrike,
                    1,
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mai_scornful_striker() -> CardDefinition {
    let text_box = "First strike\nWhenever a player casts a noncreature spell, they lose 2 life.";

    CardDefinition {
        key: "tla.mai_scornful_striker",
        scryfall_id: "74dd4c0e-27b8-4c47-b7a6-a281413cd6b4",
        printed: PrintedCharacteristics {
            name: "Mai, Scornful Striker".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Noble".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::FirstStrike]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::casts(Actor::AnyPlayer, CardPredicate::noncreature()),
                effects: vec![Effect::LoseLife {
                    player: PlayerSelector::TriggeringPlayer,
                    amount: EffectValue::Fixed(2),
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn master_pakku() -> CardDefinition {
    let text_box = "Prowess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn.)\nWhenever Master Pakku becomes tapped, target player mills X cards, where X is the number of Lesson cards in your graveyard. (They put the top X cards of their library into their graveyard.)";

    CardDefinition {
        key: "tla.master_pakku",
        scryfall_id: "91e30df5-63f7-4281-8d64-8d522d663652",
        printed: PrintedCharacteristics {
            name: "Master Pakku".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Advisor".into(), "Ally".into()],
            power: Some(1),
            toughness: Some(3),
            abilities: vec![
                Ability::prowess(),
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::BecomesTapped {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::MillCards {
                        count: ObjectSelector::ZoneMatching {
                            zone: ZoneType::Graveyard,
                            owner: Actor::You,
                            predicate: CardPredicate {
                                subtype: Some("Lesson".into()),
                                ..Default::default()
                            },
                            except: None,
                        }
                        .count(),
                        target: Some(TargetSpec::Player),
                        player: None,
                    }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn master_piandao() -> CardDefinition {
    let text_box = "First strike\nWhenever Master Piandao attacks, look at the top four cards of your library. You may reveal an Ally, Equipment, or Lesson card from among them and put it into your hand. Put the rest on the bottom of your library in a random order.";

    CardDefinition {
        key: "tla.master_piandao",
        scryfall_id: "3e4a042c-f2a6-45e7-9444-acd1ca838b87",
        printed: PrintedCharacteristics {
            name: "Master Piandao".into(),
            mana_cost: Some(ManaCost::parse("{4}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["legendary".into()],
            subtypes: vec!["Human".into(), "Warrior".into(), "Ally".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::FirstStrike]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                effects: vec![Effect::LookAndSelect {
                    max_mana_value: None,
                    to_battlefield: false,
                    random_order: true,
                    reveal: true,
                    look: EffectValue::Fixed(4),
                    min_select: 0,
                    max_select: 1,
                    predicate: CardPredicate {
                        subtypes_any: vec!["Ally".into(), "Equipment".into(), "Lesson".into()],
                        ..Default::default()
                    },
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn meditation_pools() -> CardDefinition {
    let text_box = "This land enters tapped.\n{T}: Add {G} or {U}.\n{4}, {T}, Sacrifice this land: Draw a card.";

    CardDefinition {
        key: "tla.meditation_pools",
        scryfall_id: "cc078fc6-4470-473f-9e24-d2c470e09141",
        printed: PrintedCharacteristics {
            name: "Meditation Pools".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(["G", "U"].map(Mana::parse))],
                    ..Default::default()
                },
            ],
            replacement_effects: vec![ReplacementEffect::EntersTapped],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn merchant_of_many_hats() -> CardDefinition {
    let text_box = "{2}{B}: Return this card from your graveyard to your hand.";

    CardDefinition {
        key: "tla.merchant_of_many_hats",
        scryfall_id: "752ffa24-93b6-4b33-bf10-7222357ac472",
        printed: PrintedCharacteristics {
            name: "Merchant of Many Hats".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Peasant".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(2),
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{2}{B}"),
                effects: vec![Effect::return_to_hand(ObjectSelector::This)],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn messenger_hawk() -> CardDefinition {
    let text_box = "Flying\nWhen this creature enters, create a Clue token. (It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")\nThis creature gets +2/+0 as long as you've drawn two or more cards this turn.";

    CardDefinition {
        key: "tla.messenger_hawk",
        scryfall_id: "6a2946c0-0a40-4cdb-92c8-af2bafecca09",
        printed: PrintedCharacteristics {
            name: "Messenger Hawk".into(),
            mana_cost: Some(ManaCost::parse("{2}{U/B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Bird".into(), "Scout".into()],
            power: Some(1),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::create_tokens("token.clue", 1)],
            }],
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::at_least(
                    EffectValue::player(PlayerSelector::You, PlayerQuantity::CardsDrawnThisTurn),
                    2,
                )),
                vec![Modification::pump(2, 0)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn meteor_sword() -> CardDefinition {
    let text_box = "When this Equipment enters, destroy target permanent.\nEquipped creature gets +3/+3.\nEquip {3} ({3}: Attach to target creature you control. Equip only as a sorcery.)";

    CardDefinition {
        key: "tla.meteor_sword",
        scryfall_id: "68b1c746-a4b8-4a45-9f0e-3962f0ae40e3",
        printed: PrintedCharacteristics {
            name: "Meteor Sword".into(),
            mana_cost: Some(ManaCost::parse("{7}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::destroy(ObjectSelector::Target(
                    TargetSpec::Permanent {
                        predicate: CardPredicate::default(),
                    },
                ))],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{3}"))],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::pump(3, 3)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn misty_palms_oasis() -> CardDefinition {
    let text_box = "This land enters tapped.\n{T}: Add {W} or {B}.\n{4}, {T}, Sacrifice this land: Draw a card.";

    CardDefinition {
        key: "tla.misty_palms_oasis",
        scryfall_id: "7cc29ddb-8f44-4493-985d-2fac35f9f34d",
        printed: PrintedCharacteristics {
            name: "Misty Palms Oasis".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(["W", "B"].map(Mana::parse))],
                    ..Default::default()
                },
            ],
            replacement_effects: vec![ReplacementEffect::EntersTapped],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn momo_friendly_flier() -> CardDefinition {
    let text_box = "Flying\nThe first non-Lemur creature spell with flying you cast during each of your turns costs {1} less to cast.\nWhenever another creature you control with flying enters, Momo gets +1/+1 until end of turn.";

    CardDefinition {
        key: "tla.momo_friendly_flier",
        scryfall_id: "c472ef84-a632-4ad7-853c-60588a7a4b12",
        printed: PrintedCharacteristics {
            name: "Momo, Friendly Flier".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["legendary".into()],
            subtypes: vec!["Lemur".into(), "Bat".into(), "Ally".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::SpellsCostLess(SpellCostReduction {
                first_on_own_turn: true,
                predicate: CardPredicate {
                    keyword: Some(Keyword::Flying),
                    none_of: vec![CardPredicate::subtype("Lemur")],
                    card_type: Some(CardType::Creature),
                    ..Default::default()
                },
                condition: Condition::Always,
                generic: EffectValue::Fixed(1),
            })],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::another_you_control(CardPredicate {
                        keyword: Some(Keyword::Flying),
                        card_type: Some(CardType::Creature),
                        ..Default::default()
                    }),
                },
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(1, 1),
                )],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn momo_playful_pet() -> CardDefinition {
    let text_box = "Flying, vigilance\nWhen Momo leaves the battlefield, choose one —\n• Create a Food token. (It's an artifact with \"{2}, {T}, Sacrifice this token: You gain 3 life.\")\n• Put a +1/+1 counter on target creature you control.\n• Scry 2.";

    CardDefinition {
        key: "tla.momo_playful_pet",
        scryfall_id: "9350bf4a-fa12-4867-b31f-1f1394d99571",
        printed: PrintedCharacteristics {
            name: "Momo, Playful Pet".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Lemur".into(), "Bat".into(), "Ally".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::LeavesTheBattlefield {
                    subject: TriggerSubject::This,
                },
                intervening_if: None,
                effects: vec![Effect::TriggerModes {
                    min: 0,
                    up_to: None,
                    unchosen: false,
                    modes: vec![
                        vec![Effect::create_tokens("token.food", 1)],
                        vec![Effect::put_counters(
                            ObjectSelector::Target(TargetSpec::CreatureYouControl),
                            CounterKind::PlusOnePlusOne,
                            1,
                        )],
                        vec![Effect::Scry { count: 2 }],
                    ],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mongoose_lizard() -> CardDefinition {
    let text_box = "Menace (This creature can't be blocked except by two or more creatures.)\nWhen this creature enters, it deals 1 damage to any target.\nMountaincycling {2} ({2}, Discard this card: Search your library for a Mountain card, reveal it, put it into your hand, then shuffle.)";

    CardDefinition {
        key: "tla.mongoose_lizard",
        scryfall_id: "7d40b9cb-82ef-44c5-8d3c-c8bb4ce9891c",
        printed: PrintedCharacteristics {
            name: "Mongoose Lizard".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Mongoose".into(), "Lizard".into()],
            power: Some(5),
            toughness: Some(6),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::deal_damage(
                    1,
                    ObjectSelector::Target(TargetSpec::AnyTarget),
                )],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Hand,
                costs: vec![PaymentCost::source(How::Discarded)],
                cycling: true,
                mana_cost: ManaCost::parse("{2}"),
                effects: vec![Effect::search_library(
                    CardPredicate {
                        subtype: Some("Mountain".into()),
                        ..Default::default()
                    },
                    EffectValue::Fixed(1),
                    vec![Effect::return_to_hand(ObjectSelector::Selected)],
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn north_pole_gates() -> CardDefinition {
    let text_box = "This land enters tapped.\n{T}: Add {W} or {U}.\n{4}, {T}, Sacrifice this land: Draw a card.";

    CardDefinition {
        key: "tla.north_pole_gates",
        scryfall_id: "bcf7b9da-d35d-4338-b4d9-83e47dc058ee",
        printed: PrintedCharacteristics {
            name: "North Pole Gates".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(["W", "U"].map(Mana::parse))],
                    ..Default::default()
                },
            ],
            replacement_effects: vec![ReplacementEffect::EntersTapped],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn north_pole_patrol() -> CardDefinition {
    let text_box = "{T}: Untap another target permanent you control.\nWaterbend {3}, {T}: Tap target creature an opponent controls. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}.)";
    let yours = TargetSpec::PermanentYouControl {
        predicate: CardPredicate::default(),
    };

    CardDefinition {
        key: "tla.north_pole_patrol",
        scryfall_id: "c2c0c138-5b61-4949-8431-4a6d458ead6a",
        printed: PrintedCharacteristics {
            name: "North Pole Patrol".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(3),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    mana_cost: ManaCost::parse("{3}"),
                    waterbend: true,
                    effects: vec![Effect::tap(ObjectSelector::Target(
                        TargetSpec::CreatureOpponentControls,
                    ))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement::another(yours.clone()),
                        effects: vec![Effect::untap(ObjectSelector::Target(yours))],
                    }],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn northern_air_temple() -> CardDefinition {
    let text_box = "When Northern Air Temple enters, each opponent loses X life and you gain X life, where X is the number of Shrines you control.\nWhenever another Shrine you control enters, each opponent loses 1 life and you gain 1 life.";

    CardDefinition {
        key: "tla.northern_air_temple",
        scryfall_id: "06b7675e-e665-49cb-a8d9-7092a654d464",
        printed: PrintedCharacteristics {
            name: "Northern Air Temple".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Shrine".into()],
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::DrainLife {
                        amount: ObjectSelector::each_you_control(CardPredicate {
                            subtype: Some("Shrine".into()),
                            ..Default::default()
                        })
                        .count(),
                    }],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::another_you_control(CardPredicate {
                            subtype: Some("Shrine".into()),
                            ..Default::default()
                        }),
                    },
                    effects: vec![Effect::DrainLife {
                        amount: EffectValue::Fixed(1),
                    }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn obsessive_pursuit() -> CardDefinition {
    let text_box = "When this enchantment enters and at the beginning of your upkeep, you lose 1 life and create a Clue token. (It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")\nWhenever you attack, put X +1/+1 counters on target attacking creature, where X is the number of permanents you've sacrificed this turn. If X is three or more, that creature gains lifelink until end of turn.";
    let clue = || {
        vec![
            Effect::LoseLife {
                player: PlayerSelector::You,
                amount: EffectValue::Fixed(1),
            },
            Effect::create_tokens("token.clue", 1),
        ]
    };
    let attacking_creature = || TargetSpec::Permanent {
        predicate: CardPredicate {
            attacking: true,
            card_type: Some(CardType::Creature),
            ..Default::default()
        },
    };

    CardDefinition {
        key: "tla.obsessive_pursuit",
        scryfall_id: "e837e29c-d241-43c8-8f45-05056e082b60",
        printed: PrintedCharacteristics {
            name: "Obsessive Pursuit".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: clue(),
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                    effects: clue(),
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::attacks(
                        TriggerSubject::you_control(CardPredicate::creature()),
                        Per::Batch,
                    ),
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(attacking_creature()),
                        effects: vec![
                            Effect::put_counters(
                                ObjectSelector::Target(attacking_creature()),
                                CounterKind::PlusOnePlusOne,
                                EffectValue::player(
                                    PlayerSelector::You,
                                    PlayerQuantity::PermanentsSacrificedThisTurn,
                                ),
                            ),
                            Effect::If {
                                condition: Condition::at_least(
                                    EffectValue::player(
                                        PlayerSelector::You,
                                        PlayerQuantity::PermanentsSacrificedThisTurn,
                                    ),
                                    3,
                                ),
                                then: vec![Effect::until_end_of_turn(
                                    ObjectSelector::Target(attacking_creature()),
                                    Modification::AddKeywords(Keywords::of(&[Keyword::Lifelink])),
                                )],
                                otherwise: vec![],
                            },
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

fn octopus_form() -> CardDefinition {
    let text_box = "Target creature you control gets +1/+1 and gains hexproof until end of turn. Untap it. (It can't be the target of spells or abilities your opponents control.)";

    CardDefinition {
        key: "tla.octopus_form",
        scryfall_id: "ce96a826-53a0-4029-bf34-46779d133b13",
        printed: PrintedCharacteristics {
            name: "Octopus Form".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![
                Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::CreatureYouControl),
                    Modification::pump(1, 1),
                ),
                Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::CreatureYouControl),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
                ),
                Effect::untap(ObjectSelector::Target(TargetSpec::CreatureYouControl)),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn omashu_city() -> CardDefinition {
    let text_box = "This land enters tapped.\n{T}: Add {R} or {G}.\n{4}, {T}, Sacrifice this land: Draw a card.";

    CardDefinition {
        key: "tla.omashu_city",
        scryfall_id: "c21e413b-96ed-4ded-b567-f1647074ce5f",
        printed: PrintedCharacteristics {
            name: "Omashu City".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(["R", "G"].map(Mana::parse))],
                    ..Default::default()
                },
            ],
            replacement_effects: vec![ReplacementEffect::EntersTapped],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn origin_of_metalbending() -> CardDefinition {
    let text_box = "Choose one —\n• Destroy target artifact or enchantment.\n• Put a +1/+1 counter on target creature you control. It gains indestructible until end of turn. (Damage and effects that say \"destroy\" don't destroy it.)";

    CardDefinition {
        key: "tla.origin_of_metalbending",
        scryfall_id: "25749f9a-260d-4bdc-bd28-429c12faa4a5",
        printed: PrintedCharacteristics {
            name: "Origin of Metalbending".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    vec![Effect::destroy(ObjectSelector::Target(
                        TargetSpec::Permanent {
                            predicate: CardPredicate {
                                card_types_any: vec![CardType::Artifact, CardType::Enchantment],
                                ..Default::default()
                            },
                        },
                    ))],
                    vec![
                        Effect::put_counters(
                            ObjectSelector::Target(TargetSpec::CreatureYouControl),
                            CounterKind::PlusOnePlusOne,
                            1,
                        ),
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(TargetSpec::CreatureYouControl),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
                        ),
                    ],
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ostrich_horse() -> CardDefinition {
    let text_box = "When this creature enters, mill three cards. You may put a land card from among them into your hand. If you don't, put a +1/+1 counter on this creature. (To mill three cards, put the top three cards of your library into your graveyard.)";

    CardDefinition {
        key: "tla.ostrich_horse",
        scryfall_id: "5ca3fd45-9301-44ef-afc0-4d7999d66d36",
        printed: PrintedCharacteristics {
            name: "Ostrich-Horse".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Bird".into(), "Horse".into()],
            power: Some(3),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![
                    Effect::MillCards {
                        count: EffectValue::Fixed(3),
                        target: None,
                        player: None,
                    },
                    Effect::SelectCards {
                        may: false,
                        distinct_names: false,
                        from: ObjectSelector::CardsThisWay,
                        max_mana_value: None,
                        min: 0,
                        max: EffectValue::Fixed(1),
                        effects: vec![Effect::return_to_hand(ObjectSelector::Selected)],
                        predicate: CardPredicate {
                            card_type: Some(CardType::Land),
                            ..Default::default()
                        },
                        if_declined: vec![Effect::put_counters(
                            ObjectSelector::This,
                            CounterKind::PlusOnePlusOne,
                            1,
                        )],
                    },
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn otter_penguin() -> CardDefinition {
    let text_box = "Whenever you draw your second card each turn, this creature gets +1/+2 until end of turn and can't be blocked this turn.";

    CardDefinition {
        key: "tla.otter_penguin",
        scryfall_id: "480b6279-bb34-4b3f-a639-868b52af92b9",
        printed: PrintedCharacteristics {
            name: "Otter-Penguin".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Otter".into(), "Bird".into()],
            power: Some(2),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::Draws {
                    who: Actor::You,
                    nth: Some(2),
                },
                effects: vec![
                    Effect::until_end_of_turn(ObjectSelector::This, Modification::pump(1, 2)),
                    Effect::until_end_of_turn(ObjectSelector::This, Modification::CantBeBlocked),
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ozai_s_cruelty() -> CardDefinition {
    let text_box =
        "Ozai's Cruelty deals 2 damage to target player. That player discards two cards.";

    CardDefinition {
        key: "tla.ozai_s_cruelty",
        scryfall_id: "22cad680-d46a-4589-a633-b6ee9a78d61e",
        printed: PrintedCharacteristics {
            name: "Ozai's Cruelty".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![
                Effect::deal_damage(2, ObjectSelector::Target(TargetSpec::Player)),
                Effect::Discard {
                    what: ObjectSelector::Target(TargetSpec::Player),
                    count: 2,
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ozai_the_phoenix_king() -> CardDefinition {
    let text_box = "Trample, firebending 4, haste\nIf you would lose unspent mana, that mana becomes red instead.\nOzai has flying and indestructible as long as you have six or more unspent mana.";

    CardDefinition {
        key: "tla.ozai_the_phoenix_king",
        scryfall_id: "a98b1550-4609-4a2f-9371-4afe1cdc613e",
        printed: PrintedCharacteristics {
            name: "Ozai, the Phoenix King".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Noble".into()],
            power: Some(7),
            toughness: Some(7),
            keywords: Keywords::of(&[Keyword::Haste, Keyword::Trample]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                effects: vec![Effect::AddMana {
                    mana: Mana::parse("RRRR"),
                    amount: EffectValue::Fixed(1),
                    until_end_of_combat: true,
                }],
            }],
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::This,
                condition: Some(Condition::UnspentManaAtLeast { count: 6 }),
                keywords: Keywords::of(&[Keyword::Flying, Keyword::Indestructible]),
            })],
            replacement_effects: vec![ReplacementEffect::UnspentManaBecomesRed],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn path_to_redemption() -> CardDefinition {
    let text_box = "Enchant creature\nEnchanted creature can't attack or block.\n{5}, Sacrifice this Aura: Exile enchanted creature. Create a 1/1 white Ally creature token. Activate only during your turn.";

    CardDefinition {
        key: "tla.path_to_redemption",
        scryfall_id: "f936d64a-0db4-49c1-8a57-6d99e012a555",
        printed: PrintedCharacteristics {
            name: "Path to Redemption".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions {
                    own_turn_only: true,
                    ..Default::default()
                },
                mana_cost: ManaCost::parse("{5}"),
                costs: vec![PaymentCost::source(How::Sacrificed)],
                effects: vec![
                    Effect::exile(ObjectSelector::Attached),
                    Effect::create_tokens("token.ally", 1),
                ],
                ..Default::default()
            }],
            spell_effects: vec![Effect::enchant(TargetSpec::Creature)],
            targeting: vec![TargetRequirement::one(TargetSpec::Creature)],
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::Attached,
                kind: Restriction::CantAttackOrBlock,
                unless: None,
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn phoenix_fleet_airship() -> CardDefinition {
    let text_box = "Flying\nAt the beginning of your end step, if you sacrificed a permanent this turn, create a token that's a copy of this Vehicle.\nAs long as you control eight or more permanents named Phoenix Fleet Airship, this Vehicle is an artifact creature.\nCrew 1 (Tap any number of creatures you control with total power 1 or more: This Vehicle becomes an artifact creature until end of turn.)";

    CardDefinition {
        key: "tla.phoenix_fleet_airship",
        scryfall_id: "b51d3259-c41c-4f64-9666-0a9e676c812f",
        printed: PrintedCharacteristics {
            name: "Phoenix Fleet Airship".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Vehicle".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: Some(Condition::at_least(
                    EffectValue::player(
                        PlayerSelector::You,
                        PlayerQuantity::PermanentsSacrificedThisTurn,
                    ),
                    1,
                )),
                effects: vec![Effect::create_token_copies(ObjectSelector::This, 1)],
            }],
            statics: vec![StaticAbility::TypeGrant(StaticTypeGrant {
                scope: StaticScope::This,
                types: vec![CardType::Creature],
                subtypes: Vec::new(),
                condition: Some(Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate::namesake()).count(),
                    8,
                )),
            })],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::crew(1)],
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::BecomeCreature,
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn pillar_launch() -> CardDefinition {
    let text_box = "Target creature gets +2/+2 and gains reach until end of turn. Untap it.";

    CardDefinition {
        key: "tla.pillar_launch",
        scryfall_id: "f177e9cc-0c41-417d-9215-5ff23a1a0657",
        printed: PrintedCharacteristics {
            name: "Pillar Launch".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::Creature),
                    Modification::pump(2, 2),
                ),
                Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::Creature),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Reach])),
                ),
                Effect::untap(ObjectSelector::Target(TargetSpec::Creature)),
            ],
            targeting: vec![TargetRequirement::one(TargetSpec::Creature)],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn pirate_peddlers() -> CardDefinition {
    let text_box = "Deathtouch\nWhenever you sacrifice another permanent, put a +1/+1 counter on this creature.";

    CardDefinition {
        key: "tla.pirate_peddlers",
        scryfall_id: "5c998994-6c3b-4f34-9b31-babba2b17266",
        printed: PrintedCharacteristics {
            name: "Pirate Peddlers".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Pirate".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::Sacrificed {
                    subject: TriggerSubject::another_you_control(CardPredicate::default()),
                },
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn planetarium_of_wan_shi_tong() -> CardDefinition {
    let text_box = "{1}, {T}: Scry 2.\nWhenever you scry or surveil, look at the top card of your library. You may cast that card without paying its mana cost. Do this only once each turn. (Look at the card after you scry or surveil.)";

    CardDefinition {
        key: "tla.planetarium_of_wan_shi_tong",
        scryfall_id: "0ebaf0bf-7aa2-469d-bdbb-0fbf6741eede",
        printed: PrintedCharacteristics {
            name: "Planetarium of Wan Shi Tong".into(),
            mana_cost: Some(ManaCost::parse("{6}")),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::Scry { count: 2 }],
                ..Default::default()
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Performs {
                    who: Actor::You,
                    any_of: vec![KeywordAction::Scry, KeywordAction::Surveil],
                },
                intervening_if: None,
                effects: vec![Effect::MayOnceEachTurn {
                    effects: vec![Effect::MayCast(
                        CastWindow::new(CastFrom::LibraryTop).free(),
                    )],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn platypus_bear() -> CardDefinition {
    let text_box = "Defender\nWhen this creature enters, mill two cards. (Put the top two cards of your library into your graveyard.)\nAs long as there is a Lesson card in your graveyard, this creature can attack as though it didn't have defender.";

    CardDefinition {
        key: "tla.platypus_bear",
        scryfall_id: "7ebf742a-3995-4b22-9dc7-b05f57889683",
        printed: PrintedCharacteristics {
            name: "Platypus-Bear".into(),
            mana_cost: Some(ManaCost::parse("{1}{G/U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Platypus".into(), "Bear".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Defender]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::MillCards {
                    count: EffectValue::Fixed(2),
                    target: None,
                    player: None,
                }],
            }],
            statics: vec![StaticAbility::CombatRule {
                scope: StaticScope::This,
                rule: managym_state::card::CombatRule::AttacksDespiteDefender,
                condition: Some(Condition::at_least(
                    ObjectSelector::zone_matching(
                        ZoneType::Graveyard,
                        Actor::You,
                        CardPredicate {
                            subtype: Some("Lesson".into()),
                            ..Default::default()
                        },
                    )
                    .count(),
                    1,
                )),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn pretending_poxbearers() -> CardDefinition {
    let text_box = "When this creature dies, create a 1/1 white Ally creature token.";

    CardDefinition {
        key: "tla.pretending_poxbearers",
        scryfall_id: "d1af91a5-8681-4a05-910d-96f7a819bfaa",
        printed: PrintedCharacteristics {
            name: "Pretending Poxbearers".into(),
            mana_cost: Some(ManaCost::parse("{1}{W/B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Citizen".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::create_tokens("token.ally", 1)],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn price_of_freedom() -> CardDefinition {
    let text_box = "Destroy target artifact or land an opponent controls. Its controller may search their library for a basic land card, put it onto the battlefield tapped, then shuffle.\nDraw a card.";
    let artifact_or_land = || TargetSpec::PermanentOpponentControls {
        predicate: CardPredicate {
            card_types_any: vec![CardType::Artifact, CardType::Land],
            ..Default::default()
        },
    };

    CardDefinition {
        key: "tla.price_of_freedom",
        scryfall_id: "9fbe94e9-a71d-4a31-9210-c599abe08e3f",
        printed: PrintedCharacteristics {
            name: "Price of Freedom".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![
                Effect::destroy(ObjectSelector::Target(artifact_or_land())),
                Effect::ForPlayer {
                    player: PlayerSelector::TargetController,
                    effects: vec![Effect::OptionalPayment {
                        cost: PaymentCost::Mana(ManaCost::default()),
                        if_paid: vec![Effect::search_library(
                            CardPredicate::basic_land(),
                            EffectValue::Fixed(1),
                            vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                        )],
                        if_declined: vec![],
                    }],
                },
                Effect::draw_cards(EffectValue::Fixed(1)),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn professor_zei_anthropologist() -> CardDefinition {
    let text_box = "{T}, Discard a card: Draw a card.\n{1}, {T}, Sacrifice Professor Zei: Return target instant or sorcery card from your graveyard to your hand. Activate only during your turn.";

    CardDefinition {
        key: "tla.professor_zei_anthropologist",
        scryfall_id: "27baccc0-7e25-4f39-be0d-31cd98ca0dc5",
        printed: PrintedCharacteristics {
            name: "Professor Zei, Anthropologist".into(),
            mana_cost: Some(ManaCost::parse("{U/R}{U/R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Advisor".into(), "Ally".into()],
            power: Some(0),
            toughness: Some(3),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped), PaymentCost::Discard],
                    effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    restrictions: ActivationRestrictions {
                        own_turn_only: true,
                        ..Default::default()
                    },
                    mana_cost: ManaCost::parse("{1}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::return_to_hand(ObjectSelector::Target(
                        TargetSpec::GraveyardCardYouOwn {
                            predicate: CardPredicate::instant_or_sorcery(),
                        },
                    ))],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rabaroo_troop() -> CardDefinition {
    let text_box = "Landfall — Whenever a land you control enters, this creature gains flying until end of turn and you gain 1 life.\nPlainscycling {2} ({2}, Discard this card: Search your library for a Plains card, reveal it, put it into your hand, then shuffle.)";

    CardDefinition {
        key: "tla.rabaroo_troop",
        scryfall_id: "62a983b4-ac73-4949-9317-05a75a8ce164",
        printed: PrintedCharacteristics {
            name: "Rabaroo Troop".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Rabbit".into(), "Kangaroo".into()],
            power: Some(3),
            toughness: Some(5),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::you_control(CardPredicate {
                        card_type: Some(CardType::Land),
                        ..Default::default()
                    }),
                },
                effects: vec![
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                    ),
                    Effect::gain_life(1),
                ],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Hand,
                costs: vec![PaymentCost::source(How::Discarded)],
                cycling: true,
                mana_cost: ManaCost::parse("{2}"),
                effects: vec![Effect::search_library(
                    CardPredicate {
                        subtype: Some("Plains".into()),
                        ..Default::default()
                    },
                    EffectValue::Fixed(1),
                    vec![Effect::return_to_hand(ObjectSelector::Selected)],
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ran_and_shaw() -> CardDefinition {
    let text_box = "Flying, firebending 2\nWhen Ran and Shaw enter, if you cast them and there are three or more Dragon and/or Lesson cards in your graveyard, create a token that's a copy of Ran and Shaw, except it's not legendary.\n{3}{R}: Dragons you control get +2/+0 until end of turn.";

    CardDefinition {
        key: "tla.ran_and_shaw",
        scryfall_id: "6436e2d0-989f-47e3-90bc-9cde82a2ddb4",
        printed: PrintedCharacteristics {
            name: "Ran and Shaw".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["legendary".into()],
            subtypes: vec!["Dragon".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    effects: vec![Effect::AddMana {
                        mana: Mana::parse("RR"),
                        amount: EffectValue::Fixed(1),
                        until_end_of_combat: true,
                    }],
                },
                Ability::Triggered {
                    condition: TriggerCondition::WasCast {
                        condition: Box::new(TriggerCondition::EntersTheBattlefield {
                            subject: TriggerSubject::This,
                        }),
                    },
                    intervening_if: Some(Condition::at_least(
                        ObjectSelector::zone_matching(
                            ZoneType::Graveyard,
                            Actor::You,
                            CardPredicate {
                                subtypes_any: vec!["Dragon".into(), "Lesson".into()],
                                ..Default::default()
                            },
                        )
                        .count(),
                        3,
                    )),
                    effects: vec![Effect::CreateTokenCopy {
                        count: 1.into(),
                        of: ObjectSelector::This,
                        exceptions: vec![CopyException::Nonlegendary],
                    }],
                },
            ],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{R}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate {
                        subtype: Some("Dragon".into()),
                        ..Default::default()
                    }),
                    Modification::pump(2, 0),
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn raucous_audience() -> CardDefinition {
    let text_box =
        "{T}: Add {G}. If you control a creature with power 4 or greater, add {G}{G} instead.";

    CardDefinition {
        key: "tla.raucous_audience",
        scryfall_id: "ccd03ec3-0fae-48b2-9f04-9c57d2f94267",
        printed: PrintedCharacteristics {
            name: "Raucous Audience".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Citizen".into()],
            power: Some(2),
            toughness: Some(1),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::If {
                    condition: Condition::at_least(
                        ObjectSelector::each_you_control(CardPredicate {
                            min_power: Some(4),
                            card_type: Some(CardType::Creature),
                            ..Default::default()
                        })
                        .count(),
                        1,
                    ),
                    then: vec![Effect::add_mana(Mana::parse("GG"))],
                    otherwise: vec![Effect::add_mana(Mana::parse("G"))],
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn raven_eagle() -> CardDefinition {
    let text_box = "Flying\nWhenever this creature enters or attacks, exile up to one target card from a graveyard. If a creature card is exiled this way, create a Clue token. (It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")\nWhenever you draw your second card each turn, each opponent loses 1 life and you gain 1 life.";
    let graveyard_card = || TargetSpec::GraveyardCard {
        predicate: CardPredicate::default(),
    };
    let exile = || {
        vec![Effect::TargetClause {
            requirement: TargetRequirement::up_to(1, graveyard_card()),
            effects: vec![
                Effect::exile(ObjectSelector::Target(graveyard_card())),
                Effect::If {
                    condition: Condition::TargetCardExiled(CardPredicate::creature()),
                    then: vec![Effect::create_tokens("token.clue", 1)],
                    otherwise: vec![],
                },
            ],
        }]
    };

    CardDefinition {
        key: "tla.raven_eagle",
        scryfall_id: "2262f24b-db6b-4f86-96d0-47a20fc015ab",
        printed: PrintedCharacteristics {
            name: "Raven Eagle".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Bird".into(), "Assassin".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: exile(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    effects: exile(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::Draws {
                        who: Actor::You,
                        nth: Some(2),
                    },
                    intervening_if: None,
                    effects: vec![Effect::DrainLife {
                        amount: EffectValue::Fixed(1),
                    }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn razor_rings() -> CardDefinition {
    let text_box = "Razor Rings deals 4 damage to target attacking or blocking creature. You gain life equal to the excess damage dealt this way.";

    CardDefinition {
        key: "tla.razor_rings",
        scryfall_id: "b05cfee5-ee59-4df6-a5f6-d9ef0fa7f98a",
        printed: PrintedCharacteristics {
            name: "Razor Rings".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::deal_damage(
                    4,
                    ObjectSelector::Target(TargetSpec::Permanent {
                        predicate: CardPredicate {
                            in_combat: true,
                            card_type: Some(CardType::Creature),
                            ..Default::default()
                        },
                    }),
                ),
                Effect::GainLife {
                    amount: EffectValue::ExcessDamage,
                },
            ],
            targeting: vec![TargetRequirement::one(TargetSpec::Permanent {
                predicate: CardPredicate {
                    in_combat: true,
                    card_type: Some(CardType::Creature),
                    ..Default::default()
                },
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn realm_of_koh() -> CardDefinition {
    let text_box = "This land enters tapped unless you control a basic land.\n{T}: Add {B}.\n{3}{B}, {T}: Create a 1/1 colorless Spirit creature token with \"This token can't block or be blocked by non-Spirit creatures.\"";

    CardDefinition {
        key: "tla.realm_of_koh",
        scryfall_id: "061ac694-610c-479f-b038-a4ef5270d5d7",
        printed: PrintedCharacteristics {
            name: "Realm of Koh".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("B"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                mana_cost: ManaCost::parse("{3}{B}"),
                effects: vec![Effect::create_tokens("token.spirit", 1)],
                ..Default::default()
            }],
            replacement_effects: vec![ReplacementEffect::EntersTappedUnless(
                managym_state::card::EntryUnless::Condition(Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate {
                        supertype: Some("basic".into()),
                        card_type: Some(CardType::Land),
                        ..Default::default()
                    })
                    .count(),
                    1,
                )),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rebellious_captives() -> CardDefinition {
    let text_box = "Exhaust — {6}: Put two +1/+1 counters on this creature, then earthbend 2. (Target land you control becomes a 0/0 creature with haste that's still a land. Put two +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped. Activate each exhaust ability only once.)";

    CardDefinition {
        key: "tla.rebellious_captives",
        scryfall_id: "e64a4a8b-323c-4c8b-92af-1a3295799e65",
        printed: PrintedCharacteristics {
            name: "Rebellious Captives".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Peasant".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(2),
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions {
                    exhaust: true,
                    ..Default::default()
                },
                mana_cost: ManaCost::parse("{6}"),
                effects: vec![
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 2),
                    Effect::Earthbend {
                        count: EffectValue::Fixed(2),
                        what: ObjectSelector::Target(TargetSpec::LandYouControl),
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

fn redirect_lightning() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, pay 5 life or pay {2}.\nChange the target of target spell or ability with a single target.";

    CardDefinition {
        key: "tla.redirect_lightning",
        scryfall_id: "2b5b14a7-1fdd-4efc-b197-cadfa7f7c860",
        printed: PrintedCharacteristics {
            name: "Redirect Lightning".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![Effect::ChangeTarget {
                may_keep: false,
                target: TargetSpec::SpellOrAbilityWithSingleTarget,
            }],
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::AnyOf(vec![
                PaymentCost::Life(5),
                PaymentCost::Mana(ManaCost::parse("{2}")),
            ]))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rockalanche() -> CardDefinition {
    let text_box = "Earthbend X, where X is the number of Forests you control. (Target land you control becomes a 0/0 creature with haste that's still a land. Put X +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped.)\nFlashback {5}{G} (You may cast this card from your graveyard for its flashback cost. Then exile it.)";

    CardDefinition {
        key: "tla.rockalanche",
        scryfall_id: "52b213d3-6f68-43e6-91e9-435d8fe1f34c",
        printed: PrintedCharacteristics {
            name: "Rockalanche".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![Effect::Earthbend {
                count: ObjectSelector::each_you_control(CardPredicate {
                    subtype: Some("Forest".into()),
                    ..Default::default()
                })
                .count(),
                what: ObjectSelector::Target(TargetSpec::LandYouControl),
            }],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{5}{G}"),
                extra: Vec::new(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rocky_rebuke() -> CardDefinition {
    let text_box = "Target creature you control deals damage equal to its power to target creature an opponent controls.";

    CardDefinition {
        key: "tla.rocky_rebuke",
        scryfall_id: "52fd910f-6d42-41f5-a4be-f375aa254ea2",
        printed: PrintedCharacteristics {
            name: "Rocky Rebuke".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::TargetCreaturesDealPowerDamageToLastTarget],
            targeting: vec![
                TargetRequirement::one(TargetSpec::CreatureYouControl),
                TargetRequirement::one(TargetSpec::CreatureOpponentControls),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rough_rhino_cavalry() -> CardDefinition {
    let text_box = "Firebending 2 (Whenever this creature attacks, add {R}{R}. This mana lasts until end of combat.)\nExhaust — {8}: Put two +1/+1 counters on this creature. It gains trample until end of turn. (Activate each exhaust ability only once.)";

    CardDefinition {
        key: "tla.rough_rhino_cavalry",
        scryfall_id: "a8bc29cf-f6f8-4bb8-b722-f016b58b6d2d",
        printed: PrintedCharacteristics {
            name: "Rough Rhino Cavalry".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Mercenary".into()],
            power: Some(5),
            toughness: Some(5),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                effects: vec![Effect::AddMana {
                    mana: Mana::parse("RR"),
                    amount: EffectValue::Fixed(1),
                    until_end_of_combat: true,
                }],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions {
                    exhaust: true,
                    ..Default::default()
                },
                mana_cost: ManaCost::parse("{8}"),
                effects: vec![
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 2),
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                    ),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rowdy_snowballers() -> CardDefinition {
    let text_box = "When this creature enters, tap target creature an opponent controls and put a stun counter on it. (If a permanent with a stun counter would become untapped, remove one from it instead.)";

    CardDefinition {
        key: "tla.rowdy_snowballers",
        scryfall_id: "17d71522-b133-4003-b787-0c742a2fd70e",
        printed: PrintedCharacteristics {
            name: "Rowdy Snowballers".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Peasant".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![
                    Effect::tap(ObjectSelector::Target(TargetSpec::CreatureOpponentControls)),
                    Effect::put_counters(
                        ObjectSelector::Target(TargetSpec::CreatureOpponentControls),
                        CounterKind::Stun,
                        1,
                    ),
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ruinous_waterbending() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, you may waterbend {4}. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}.)\nAll creatures get -2/-2 until end of turn. If this spell's additional cost was paid, whenever a creature dies this turn, you gain 1 life.";

    CardDefinition {
        key: "tla.ruinous_waterbending",
        scryfall_id: "53161747-c82b-41e8-90ea-7791ea262a85",
        printed: PrintedCharacteristics {
            name: "Ruinous Waterbending".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![
                Effect::until_end_of_turn(
                    ObjectSelector::each(Scope::Battlefield, CardPredicate::creature()),
                    Modification::pump(-2, -2),
                ),
                Effect::If {
                    condition: Condition::Kicked,
                    then: vec![Effect::CreateDelayedTrigger {
                        remember: None,
                        event: DelayedEvent::CreatureDies,
                        frequency: DelayedFrequency::EachMatch,
                        expiry: DelayedExpiry::ThisTurn,
                        effects: vec![Effect::gain_life(1)],
                    }],
                    otherwise: vec![],
                },
            ],
            additional_costs: vec![AdditionalCost::Waterbend(ManaCost::parse("{4}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rumble_arena() -> CardDefinition {
    let text_box = "Vigilance\nWhen this land enters, scry 1. (Look at the top card of your library. You may put it on the bottom.)\n{T}: Add {C}.\n{1}, {T}: Add one mana of any color.";

    CardDefinition {
        key: "tla.rumble_arena",
        scryfall_id: "3f5d2c38-663c-4f64-8cfc-c102462e82ef",
        printed: PrintedCharacteristics {
            name: "Rumble Arena".into(),
            types: CardTypes::new([CardType::Land]),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::Scry { count: 1 }],
            }],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("1"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                mana_cost: ManaCost::parse("{1}"),
                effects: vec![one_mana_of_any_color(None)],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn saber_tooth_moose_lion() -> CardDefinition {
    let text_box = "Reach\nForestcycling {2} ({2}, Discard this card: Search your library for a Forest card, reveal it, put it into your hand, then shuffle.)";

    CardDefinition {
        key: "tla.saber_tooth_moose_lion",
        scryfall_id: "b15f302d-c451-4e79-a5af-75ee3ba4cadf",
        printed: PrintedCharacteristics {
            name: "Saber-Tooth Moose-Lion".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elk".into(), "Cat".into()],
            power: Some(7),
            toughness: Some(7),
            keywords: Keywords::of(&[Keyword::Reach]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Hand,
                costs: vec![PaymentCost::source(How::Discarded)],
                cycling: true,
                mana_cost: ManaCost::parse("{2}"),
                effects: vec![Effect::search_library(
                    CardPredicate {
                        subtype: Some("Forest".into()),
                        ..Default::default()
                    },
                    EffectValue::Fixed(1),
                    vec![Effect::return_to_hand(ObjectSelector::Selected)],
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sandbender_scavengers() -> CardDefinition {
    let text_box = "Whenever you sacrifice another permanent, put a +1/+1 counter on this creature.\nWhen this creature dies, you may exile it. When you do, return target creature card with mana value less than or equal to this creature's power from your graveyard to the battlefield.";
    let within_power = || TargetSpec::GraveyardCardYouOwnWithinSourcePower {
        predicate: CardPredicate::creature(),
    };

    CardDefinition {
        key: "tla.sandbender_scavengers",
        scryfall_id: "9bfe0f7c-6dac-41d4-a013-109445158a5e",
        printed: PrintedCharacteristics {
            name: "Sandbender Scavengers".into(),
            mana_cost: Some(ManaCost::parse("{W}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Rogue".into()],
            power: Some(1),
            toughness: Some(1),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::Sacrificed {
                        subject: TriggerSubject::another_you_control(CardPredicate::default()),
                    },
                    intervening_if: None,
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
                    effects: vec![Effect::OptionalPayment {
                        cost: PaymentCost::Mana(ManaCost::default()),
                        if_paid: vec![
                            Effect::move_to(ObjectSelector::This, ZoneType::Exile),
                            Effect::if_you_do(vec![Effect::WhenYouDo {
                                x: None,
                                effects: vec![Effect::put_onto_battlefield(
                                    ObjectSelector::Target(within_power()),
                                    false,
                                )],
                            }]),
                        ],
                        if_declined: vec![],
                    }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sandbenders_storm() -> CardDefinition {
    let text_box = "Choose one —\n• Destroy target creature with power 4 or greater.\n• Earthbend 3. (Target land you control becomes a 0/0 creature with haste that's still a land. Put three +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped.)";

    CardDefinition {
        key: "tla.sandbenders_storm",
        scryfall_id: "b3bf4a25-4329-4318-870a-2b06aa620dc4",
        printed: PrintedCharacteristics {
            name: "Sandbenders' Storm".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    vec![Effect::destroy(ObjectSelector::Target(
                        TargetSpec::Permanent {
                            predicate: CardPredicate {
                                min_power: Some(4),
                                card_type: Some(CardType::Creature),
                                ..Default::default()
                            },
                        },
                    ))],
                    vec![Effect::Earthbend {
                        count: EffectValue::Fixed(3),
                        what: ObjectSelector::Target(TargetSpec::LandYouControl),
                    }],
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn secret_of_bloodbending() -> CardDefinition {
    use managym_state::ability::PlayerControlDuration;
    let text_box = "As an additional cost to cast this spell, you may waterbend {10}.\nYou control target opponent during their next combat phase. If this spell's additional cost was paid, you control that player during their next turn instead. (You see all cards that player could see and make all decisions for them.)\nExile Secret of Bloodbending.";
    CardDefinition {
        key: "tla.secret_of_bloodbending",
        scryfall_id: "9bb928ae-f636-4aee-9146-a7885e6a8976",
        printed: PrintedCharacteristics {
            name: "Secret of Bloodbending".into(),
            mana_cost: Some(ManaCost::parse("{U}{U}{U}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            subtypes: vec!["Lesson".into()],
            additional_costs: vec![AdditionalCost::Waterbend(ManaCost::parse("{10}"))],
            spell_effects: vec![
                Effect::If {
                    condition: Condition::Kicked,
                    then: vec![Effect::ControlPlayer {
                        what: ObjectSelector::Target(TargetSpec::Opponent),
                        duration: PlayerControlDuration::NextTurn,
                    }],
                    otherwise: vec![Effect::ControlPlayer {
                        what: ObjectSelector::Target(TargetSpec::Opponent),
                        duration: PlayerControlDuration::NextCombat,
                    }],
                },
                Effect::exile(ObjectSelector::This),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn secret_tunnel() -> CardDefinition {
    let text_box = "This land can't be blocked.\n{T}: Add {C}.\n{4}, {T}: Two target creatures you control that share a creature type can't be blocked this turn.";

    CardDefinition {
        key: "tla.secret_tunnel",
        scryfall_id: "2d39a0e1-6484-409c-ab05-5b276925a949",
        printed: PrintedCharacteristics {
            name: "Secret Tunnel".into(),
            types: CardTypes::new([CardType::Land]),
            subtypes: vec!["Cave".into()],
            statics: vec![StaticAbility::CantBeBlockedIf(Condition::Always)],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("1"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                mana_cost: ManaCost::parse("{4}"),
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        shares_creature_type: true,
                        min: 2,
                        max: 2,
                        ..TargetRequirement::one(TargetSpec::CreatureYouControl)
                    },
                    effects: vec![Effect::ForEachTarget {
                        effects: vec![Effect::until_end_of_turn(
                            ObjectSelector::Target(TargetSpec::CreatureYouControl),
                            Modification::CantBeBlocked,
                        )],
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

fn seismic_sense() -> CardDefinition {
    let text_box = "Look at the top X cards of your library, where X is the number of lands you control. You may reveal a creature or land card from among them and put it into your hand. Put the rest on the bottom of your library in a random order.";

    CardDefinition {
        key: "tla.seismic_sense",
        scryfall_id: "a7b93c2a-c478-4734-8aca-03f3e9c11b20",
        printed: PrintedCharacteristics {
            name: "Seismic Sense".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![Effect::LookAndSelect {
                max_mana_value: None,
                to_battlefield: false,
                random_order: true,
                reveal: true,
                look: ObjectSelector::each_you_control(CardPredicate {
                    card_type: Some(CardType::Land),
                    ..Default::default()
                })
                .count(),
                min_select: 0,
                max_select: 1,
                predicate: CardPredicate {
                    card_types_any: vec![CardType::Creature, CardType::Land],
                    ..Default::default()
                },
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn serpent_of_the_pass() -> CardDefinition {
    let text_box = "If there are three or more Lesson cards in your graveyard, you may cast this spell as though it had flash.\nThis spell costs {1} less to cast for each noncreature, nonland card in your graveyard.";

    CardDefinition {
        key: "tla.serpent_of_the_pass",
        scryfall_id: "87595843-15bc-48bb-8a81-3e6ad924ed44",
        printed: PrintedCharacteristics {
            name: "Serpent of the Pass".into(),
            mana_cost: Some(ManaCost::parse("{5}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Serpent".into()],
            power: Some(6),
            toughness: Some(5),
            statics: vec![
                StaticAbility::FlashIf(Condition::at_least(
                    ObjectSelector::zone_matching(
                        ZoneType::Graveyard,
                        Actor::You,
                        CardPredicate {
                            subtype: Some("Lesson".into()),
                            ..Default::default()
                        },
                    )
                    .count(),
                    3,
                )),
                StaticAbility::costs_less(
                    ObjectSelector::zone_matching(
                        ZoneType::Graveyard,
                        Actor::You,
                        CardPredicate {
                            none_of: vec![
                                CardPredicate::card_type(CardType::Creature),
                                CardPredicate::card_type(CardType::Land),
                            ],
                            ..Default::default()
                        },
                    )
                    .count(),
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn serpents_pass() -> CardDefinition {
    let text_box = "This land enters tapped.\n{T}: Add {U} or {B}.\n{4}, {T}, Sacrifice this land: Draw a card.";

    CardDefinition {
        key: "tla.serpents_pass",
        scryfall_id: "ad87bff5-9b8c-44e4-a6d3-8cc71be9640a",
        printed: PrintedCharacteristics {
            name: "Serpent's Pass".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(["U", "B"].map(Mana::parse))],
                    ..Default::default()
                },
            ],
            replacement_effects: vec![ReplacementEffect::EntersTapped],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn shared_roots() -> CardDefinition {
    let text_box = "Search your library for a basic land card, put it onto the battlefield tapped, then shuffle.";

    CardDefinition {
        key: "tla.shared_roots",
        scryfall_id: "e7847ba5-e85e-417f-96c0-aef2e6f83994",
        printed: PrintedCharacteristics {
            name: "Shared Roots".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![Effect::search_library(
                CardPredicate::basic_land(),
                EffectValue::Fixed(1),
                vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sokka_tenacious_tactician() -> CardDefinition {
    let text_box = "Menace, prowess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn.)\nOther Allies you control have menace and prowess.\nWhenever you cast a noncreature spell, create a 1/1 white Ally creature token.";
    let other_allies = || StaticScope::OtherYouControl(CardPredicate::subtype("Ally"));

    CardDefinition {
        key: "tla.sokka_tenacious_tactician",
        scryfall_id: "f0fa5897-1da7-488f-bb19-1632e969c050",
        printed: PrintedCharacteristics {
            name: "Sokka, Tenacious Tactician".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{R}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Warrior".into(), "Ally".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![
                Ability::prowess(),
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                    effects: vec![Effect::create_tokens("token.ally", 1)],
                },
            ],
            statics: vec![
                StaticAbility::KeywordGrant(StaticKeywordGrant {
                    scope: other_allies(),
                    condition: None,
                    keywords: Keywords::of(&[Keyword::Menace]),
                }),
                StaticAbility::TriggeredGrant(StaticTriggeredGrant {
                    scope: other_allies(),
                    ability: Box::new(Ability::prowess()),
                }),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sold_out() -> CardDefinition {
    let text_box = "Exile target creature. If it was dealt damage this turn, create a Clue token. (It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")";

    CardDefinition {
        key: "tla.sold_out",
        scryfall_id: "1affba6d-2cca-4cdf-8690-1e23ffbe8462",
        printed: PrintedCharacteristics {
            name: "Sold Out".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::exile(ObjectSelector::Target(TargetSpec::Creature)),
                Effect::If {
                    condition: Condition::TargetDealtDamageThisTurn,
                    then: vec![Effect::create_tokens("token.clue", 1)],
                    otherwise: vec![],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sokka_bold_boomeranger() -> CardDefinition {
    let text_box = "When Sokka enters, discard up to two cards, then draw that many cards.\nWhenever you cast an artifact or Lesson spell, put a +1/+1 counter on Sokka.";

    CardDefinition {
        key: "tla.sokka_bold_boomeranger",
        scryfall_id: "4a1f1472-55b4-450d-8e4d-7297130a0cf3",
        printed: PrintedCharacteristics {
            name: "Sokka, Bold Boomeranger".into(),
            mana_cost: Some(ManaCost::parse("{U}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Warrior".into(), "Ally".into()],
            power: Some(1),
            toughness: Some(1),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::discard_draw(2, 1)],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::casts(
                        Actor::You,
                        CardPredicate {
                            any_of: vec![
                                CardPredicate {
                                    card_type: Some(CardType::Artifact),
                                    ..Default::default()
                                },
                                CardPredicate {
                                    subtype: Some("Lesson".into()),
                                    ..Default::default()
                                },
                            ],
                            ..Default::default()
                        },
                    ),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sokka_lateral_strategist() -> CardDefinition {
    let text_box = "Vigilance\nWhenever Sokka and at least one other creature attack, draw a card.";

    CardDefinition {
        key: "tla.sokka_lateral_strategist",
        scryfall_id: "1326c5db-4615-495f-8e30-376243d91352",
        printed: PrintedCharacteristics {
            name: "Sokka, Lateral Strategist".into(),
            mana_cost: Some(ManaCost::parse("{1}{W/U}{W/U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Warrior".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::Attacks {
                    subject: TriggerSubject::This,
                    per: Per::Object,
                    attackers: AttackSize::AtLeast(2),
                    attacked: Actor::AnyPlayer,
                    attacked_kind: Default::default(),
                    nth: None,
                },
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sokka_s_haiku() -> CardDefinition {
    let text_box = "Counter target spell.\nDraw a card, then mill three cards.\nUntap target land.";

    CardDefinition {
        key: "tla.sokka_s_haiku",
        scryfall_id: "004be4bc-ac3c-4026-8d36-f4687ab18c70",
        printed: PrintedCharacteristics {
            name: "Sokka's Haiku".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}{U}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::Spell),
                    effects: vec![Effect::CounterSpell {
                        what: ObjectSelector::Target(TargetSpec::Spell),
                        exile: false,
                    }],
                },
                Effect::draw_cards(EffectValue::Fixed(1)),
                Effect::MillCards {
                    count: EffectValue::Fixed(3),
                    target: None,
                    player: None,
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::Permanent {
                        predicate: CardPredicate {
                            card_type: Some(CardType::Land),
                            ..Default::default()
                        },
                    }),
                    effects: vec![Effect::untap(ObjectSelector::Target(
                        TargetSpec::Permanent {
                            predicate: CardPredicate {
                                card_type: Some(CardType::Land),
                                ..Default::default()
                            },
                        },
                    ))],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn solstice_revelations() -> CardDefinition {
    let text_box = "Exile cards from the top of your library until you exile a nonland card. You may cast that card without paying its mana cost if the spell's mana value is less than the number of Mountains you control. If you don't cast that card this way, put it into your hand.\nFlashback {6}{R} (You may cast this card from your graveyard for its flashback cost. Then exile it.)";

    CardDefinition {
        key: "tla.solstice_revelations",
        scryfall_id: "f22ac19f-66fb-4d54-9f09-495a20a29577",
        printed: PrintedCharacteristics {
            name: "Solstice Revelations".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![Effect::MayCast(CastWindow {
                mana_value: Some(CastManaValue::Below(
                    ObjectSelector::each_you_control(CardPredicate::subtype("Mountain")).count(),
                )),
                ..CastWindow::new(CastFrom::UntilNonland).free()
            })],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{6}{R}"),
                extra: Vec::new(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn south_pole_voyager() -> CardDefinition {
    let text_box = "Whenever this creature or another Ally you control enters, you gain 1 life. If this is the second time this ability has resolved this turn, draw a card.";

    CardDefinition {
        key: "tla.south_pole_voyager",
        scryfall_id: "4b5ad895-be8d-476b-91ca-22fad7a3cc58",
        printed: PrintedCharacteristics {
            name: "South Pole Voyager".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Scout".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::you_control(CardPredicate {
                        subtype: Some("Ally".into()),
                        ..Default::default()
                    }),
                },
                effects: vec![
                    Effect::gain_life(1),
                    Effect::OnNthResolutionThisTurn {
                        n: 2,
                        effect: Box::new(Effect::draw_cards(EffectValue::Fixed(1))),
                    },
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn southern_air_temple() -> CardDefinition {
    let text_box = "When Southern Air Temple enters, put X +1/+1 counters on each creature you control, where X is the number of Shrines you control.\nWhenever another Shrine you control enters, put a +1/+1 counter on each creature you control.";

    CardDefinition {
        key: "tla.southern_air_temple",
        scryfall_id: "5c172f9b-2184-4736-9f90-74ce08596292",
        printed: PrintedCharacteristics {
            name: "Southern Air Temple".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Shrine".into()],
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::put_counters(
                        ObjectSelector::each_you_control(CardPredicate::creature()),
                        CounterKind::PlusOnePlusOne,
                        ObjectSelector::each_you_control(CardPredicate {
                            subtype: Some("Shrine".into()),
                            ..Default::default()
                        })
                        .count(),
                    )],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::another_you_control(CardPredicate {
                            subtype: Some("Shrine".into()),
                            ..Default::default()
                        }),
                    },
                    effects: vec![Effect::put_counters(
                        ObjectSelector::each_you_control(CardPredicate::creature()),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sozins_comet() -> CardDefinition {
    let text_box = "Each creature you control gains firebending 5 until end of turn. (Whenever it attacks, add {R}{R}{R}{R}{R}. This mana lasts until end of combat.)\nForetell {2}{R} (During your turn, you may pay {2} and exile this card from your hand face down. Cast it on a later turn for its foretell cost.)";

    CardDefinition {
        key: "tla.sozins_comet",
        scryfall_id: "649e50e5-299b-4191-87a8-36e9378795be",
        printed: PrintedCharacteristics {
            name: "Sozin's Comet".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::until_end_of_turn(
                ObjectSelector::each_you_control(CardPredicate::creature()),
                Modification::Firebending(5),
            )],
            statics: vec![StaticAbility::Foretell(ManaCost::parse("{2}{R}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sparring_dummy() -> CardDefinition {
    let text_box = "Defender\n{T}: Mill a card. You may put a land card milled this way into your hand. You gain 2 life if a Lesson card is milled this way. (To mill a card, put the top card of your library into your graveyard.)";

    CardDefinition {
        key: "tla.sparring_dummy",
        scryfall_id: "520f5a03-ff5a-43ed-8f15-cf24596d60cd",
        printed: PrintedCharacteristics {
            name: "Sparring Dummy".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature, CardType::Artifact]),
            subtypes: vec!["Scarecrow".into()],
            power: Some(1),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Defender]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![
                    Effect::MillCards {
                        count: EffectValue::Fixed(1),
                        target: None,
                        player: None,
                    },
                    Effect::SelectCards {
                        may: false,
                        distinct_names: false,
                        from: ObjectSelector::CardsThisWay,
                        predicate: CardPredicate {
                            card_type: Some(CardType::Land),
                            ..Default::default()
                        },
                        max_mana_value: None,
                        min: 0,
                        max: EffectValue::Fixed(1),
                        effects: vec![Effect::return_to_hand(ObjectSelector::Selected)],
                        if_declined: vec![],
                    },
                    Effect::If {
                        condition: Condition::CardsThisWayMatch(CardPredicate::subtype("Lesson")),
                        then: vec![Effect::gain_life(2)],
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

fn spirit_water_revival() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, you may waterbend {6}. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}.)\nDraw two cards. If this spell's additional cost was paid, instead shuffle your graveyard into your library, draw seven cards, and you have no maximum hand size for the rest of the game.\nExile Spirit Water Revival.";

    CardDefinition {
        key: "tla.spirit_water_revival",
        scryfall_id: "0c019e76-c88e-4d1b-a546-0f4e462ef44a",
        printed: PrintedCharacteristics {
            name: "Spirit Water Revival".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::If {
                    condition: Condition::Kicked,
                    then: vec![
                        Effect::ShuffleGraveyardIntoLibrary,
                        Effect::draw_cards(EffectValue::Fixed(7)),
                        Effect::indefinitely(ObjectSelector::You, Modification::NoMaximumHandSize),
                    ],
                    otherwise: vec![Effect::draw_cards(EffectValue::Fixed(2))],
                },
                Effect::exile(ObjectSelector::This),
            ],
            additional_costs: vec![AdditionalCost::Waterbend(ManaCost::parse("{6}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn suki_courageous_rescuer() -> CardDefinition {
    let text_box = "Other creatures you control get +1/+0.\nWhenever another permanent you control leaves the battlefield during your turn, create a 1/1 white Ally creature token. This ability triggers only once each turn.";

    CardDefinition {
        key: "tla.suki_courageous_rescuer",
        scryfall_id: "33b97433-e16c-422e-a0ca-f6b1e98d8681",
        printed: PrintedCharacteristics {
            name: "Suki, Courageous Rescuer".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Warrior".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(4),
            statics: vec![StaticAbility::continuous(
                StaticScope::OtherYouControl(CardPredicate::creature()),
                None,
                vec![Modification::pump(1, 0)],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::ActiveIf {
                        active_if: Condition::YourTurn,
                        condition: Box::new(TriggerCondition::LeavesTheBattlefield {
                            subject: TriggerSubject::another_you_control(CardPredicate::default()),
                        }),
                    }),
                },
                intervening_if: None,
                effects: vec![Effect::create_tokens("token.ally", 1)],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn suki_kyoshi_warrior() -> CardDefinition {
    let text_box = "Suki's power is equal to the number of creatures you control.\nWhenever Suki attacks, create a 1/1 white Ally creature token that's tapped and attacking.";

    CardDefinition {
        key: "tla.suki_kyoshi_warrior",
        scryfall_id: "3e311480-04f8-4b8f-938e-1cc6d06b9902",
        printed: PrintedCharacteristics {
            name: "Suki, Kyoshi Warrior".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["legendary".into()],
            subtypes: vec!["Human".into(), "Warrior".into(), "Ally".into()],
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                effects: vec![Effect::CreateToken {
                    token: "token.ally".into(),
                    count: EffectValue::Fixed(1),
                    tapped_and_attacking: true,
                    tapped: false,
                }],
            }],
            statics: vec![StaticAbility::cda(vec![Modification::SetBasePt {
                power: Some(ObjectSelector::each_you_control(CardPredicate::creature()).count()),
                toughness: None,
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sun_blessed_peak() -> CardDefinition {
    let text_box = "This land enters tapped.\n{T}: Add {R} or {W}.\n{4}, {T}, Sacrifice this land: Draw a card.";

    CardDefinition {
        key: "tla.sun_blessed_peak",
        scryfall_id: "ae04c862-095f-41d2-8aef-21036d5a0cdc",
        printed: PrintedCharacteristics {
            name: "Sun-Blessed Peak".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(["R", "W"].map(Mana::parse))],
                    ..Default::default()
                },
            ],
            replacement_effects: vec![ReplacementEffect::EntersTapped],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sun_warriors() -> CardDefinition {
    let text_box = "Firebending X, where X is the number of creatures you control. (Whenever this creature attacks, add X {R}. This mana lasts until end of combat.)\n{5}: Create a 1/1 white Ally creature token.";

    CardDefinition {
        key: "tla.sun_warriors",
        scryfall_id: "e477d750-42d2-48c8-bc1f-8148d15d5f53",
        printed: PrintedCharacteristics {
            name: "Sun Warriors".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Warrior".into(), "Ally".into()],
            power: Some(3),
            toughness: Some(5),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                effects: vec![Effect::AddMana {
                    mana: Mana::parse("R"),
                    amount: ObjectSelector::each_you_control(CardPredicate::creature()).count(),
                    until_end_of_combat: true,
                }],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}"),
                effects: vec![Effect::create_tokens("token.ally", 1)],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn swampsnare_trap() -> CardDefinition {
    let text_box = "This spell costs {1} less to cast if it targets a creature with flying.\nEnchant creature\nEnchanted creature gets -5/-3.";

    CardDefinition {
        key: "tla.swampsnare_trap",
        scryfall_id: "6348b6bf-08a7-45f0-8b2d-2827ab89f21c",
        printed: PrintedCharacteristics {
            name: "Swampsnare Trap".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(TargetSpec::Creature)],
            targeting: vec![TargetRequirement::one(TargetSpec::Creature)],
            statics: vec![
                StaticAbility::CostsLessIfTargets(TargetCostReduction {
                    per_counter: None,
                    predicate: CardPredicate {
                        keyword: Some(Keyword::Flying),
                        card_type: Some(CardType::Creature),
                        ..Default::default()
                    },
                    generic: 1,
                }),
                StaticAbility::continuous(
                    StaticScope::Attached,
                    None,
                    vec![Modification::pump(-5, -3)],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn team_avatar() -> CardDefinition {
    let text_box = "Whenever a creature you control attacks alone, it gets +X/+X until end of turn, where X is the number of creatures you control.\n{2}{W}, Discard this card: It deals damage equal to the number of creatures you control to target creature.";

    CardDefinition {
        key: "tla.team_avatar",
        scryfall_id: "a9a5f6f7-f04d-477f-b67f-fd01a5dcc0f5",
        printed: PrintedCharacteristics {
            name: "Team Avatar".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::Attacks {
                    subject: TriggerSubject::you_control(CardPredicate {
                        card_type: Some(CardType::Creature),
                        ..Default::default()
                    }),
                    per: Per::Object,
                    attackers: AttackSize::Alone,
                    attacked: Actor::AnyPlayer,
                    attacked_kind: Default::default(),
                    nth: None,
                },
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Triggering,
                    Modification::ModifyPt {
                        power: ObjectSelector::each_you_control(CardPredicate {
                            card_type: Some(CardType::Creature),
                            ..Default::default()
                        })
                        .count(),
                        toughness: ObjectSelector::each_you_control(CardPredicate {
                            card_type: Some(CardType::Creature),
                            ..Default::default()
                        })
                        .count(),
                    },
                )],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Hand,
                costs: vec![PaymentCost::source(How::Discarded)],
                mana_cost: ManaCost::parse("{2}{W}"),
                effects: vec![Effect::deal_damage(
                    ObjectSelector::each_you_control(CardPredicate {
                        card_type: Some(CardType::Creature),
                        ..Default::default()
                    })
                    .count(),
                    ObjectSelector::Target(TargetSpec::Creature),
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn teo_spirited_glider() -> CardDefinition {
    let text_box = "Flying\nWhenever one or more creatures you control with flying attack, draw a card, then discard a card. When you discard a nonland card this way, put a +1/+1 counter on target creature you control.";

    CardDefinition {
        key: "tla.teo_spirited_glider",
        scryfall_id: "66906ed4-baac-4be0-9359-34f453d1a04a",
        printed: PrintedCharacteristics {
            name: "Teo, Spirited Glider".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Pilot".into(), "Ally".into()],
            power: Some(1),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(
                    TriggerSubject::you_control(CardPredicate {
                        card_type: Some(CardType::Creature),
                        keyword: Some(Keyword::Flying),
                        ..Default::default()
                    }),
                    Per::Batch,
                ),
                intervening_if: None,
                effects: vec![
                    Effect::draw_cards(EffectValue::Fixed(1)),
                    Effect::discard(),
                    Effect::If {
                        condition: Condition::CardsThisWayMatch(CardPredicate::nonland()),
                        then: vec![Effect::WhenYouDo {
                            x: None,
                            effects: vec![Effect::put_counters(
                                ObjectSelector::Target(TargetSpec::CreatureYouControl),
                                CounterKind::PlusOnePlusOne,
                                1,
                            )],
                        }],
                        otherwise: vec![],
                    },
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_boulder_ready_to_rumble() -> CardDefinition {
    let text_box = "Whenever The Boulder attacks, earthbend X, where X is the number of creatures you control with power 4 or greater. (Target land you control becomes a 0/0 creature with haste that's still a land. Put X +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped.)";

    CardDefinition {
        key: "tla.the_boulder_ready_to_rumble",
        scryfall_id: "ec27a466-5457-44c6-a842-1de7d3788d66",
        printed: PrintedCharacteristics {
            name: "The Boulder, Ready to Rumble".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Warrior".into(), "Performer".into()],
            power: Some(4),
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                effects: vec![Effect::Earthbend {
                    count: ObjectSelector::each_you_control(CardPredicate {
                        min_power: Some(4),
                        card_type: Some(CardType::Creature),
                        ..Default::default()
                    })
                    .count(),
                    what: ObjectSelector::Target(TargetSpec::LandYouControl),
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_cave_of_two_lovers() -> CardDefinition {
    let text_box = "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after III.)\nI — Create two 1/1 white Ally creature tokens.\nII — Search your library for a Mountain or Cave card, reveal it, put it into your hand, then shuffle.\nIII — Earthbend 3. (Target land you control becomes a 0/0 creature with haste that's still a land. Put three +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped.)";

    CardDefinition {
        key: "tla.the_cave_of_two_lovers",
        scryfall_id: "50bf5c8b-f218-46b7-843c-8d8083f02fd2",
        printed: PrintedCharacteristics {
            name: "The Cave of Two Lovers".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(1, vec![Effect::create_tokens("token.ally", 2)]),
                Ability::chapter(
                    2,
                    vec![Effect::search_library(
                        CardPredicate {
                            subtypes_any: vec!["Mountain".into(), "Cave".into()],
                            ..Default::default()
                        },
                        1.into(),
                        vec![Effect::return_to_hand(ObjectSelector::Selected)],
                    )],
                ),
                Ability::chapter(
                    3,
                    vec![Effect::Earthbend {
                        count: EffectValue::Fixed(3),
                        what: ObjectSelector::Target(TargetSpec::LandYouControl),
                    }],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_earth_king() -> CardDefinition {
    let text_box = "When The Earth King enters, create a 4/4 green Bear creature token.\nWhenever one or more creatures you control with power 4 or greater attack, search your library for up to that many basic land cards, put them onto the battlefield tapped, then shuffle.";

    CardDefinition {
        key: "tla.the_earth_king",
        scryfall_id: "a8d5dca6-381a-4361-b265-27de8d04335c",
        printed: PrintedCharacteristics {
            name: "The Earth King".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Noble".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::create_tokens("token.bear", 1)],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::attacks(
                        TriggerSubject::you_control(CardPredicate {
                            card_type: Some(CardType::Creature),
                            min_power: Some(4),
                            ..Default::default()
                        }),
                        Per::Batch,
                    ),
                    effects: vec![Effect::search_library(
                        CardPredicate::basic_land(),
                        ObjectSelector::each_you_control(CardPredicate {
                            attacking: true,
                            ..CardPredicate {
                                card_type: Some(CardType::Creature),
                                min_power: Some(4),
                                ..Default::default()
                            }
                        })
                        .count(),
                        vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                    )],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_fire_nation_drill() -> CardDefinition {
    let text_box = "Trample\nWhen The Fire Nation Drill enters, you may tap it. When you do, destroy target creature with power 4 or less.\n{1}: Permanents your opponents control lose hexproof and indestructible until end of turn.\nCrew 2";

    CardDefinition {
        key: "tla.the_fire_nation_drill",
        scryfall_id: "54d762f6-e131-480f-b294-10f5a63d9c98",
        printed: PrintedCharacteristics {
            name: "The Fire Nation Drill".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}")),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Vehicle".into()],
            power: Some(6),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                intervening_if: None,
                effects: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::default()),
                    if_paid: vec![
                        Effect::tap(ObjectSelector::This),
                        Effect::WhenYouDo {
                            x: None,
                            effects: vec![Effect::destroy(ObjectSelector::Target(
                                TargetSpec::Permanent {
                                    predicate: CardPredicate {
                                        card_type: Some(CardType::Creature),
                                        max_power: Some(4),
                                        ..Default::default()
                                    },
                                },
                            ))],
                        },
                    ],
                    if_declined: vec![],
                }],
            }],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{1}"),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::each(Scope::OpponentsControl, CardPredicate::default()),
                        Modification::LoseKeywords(Keywords::of(&[
                            Keyword::Hexproof,
                            Keyword::Indestructible,
                        ])),
                    )],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::crew(2)],
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::BecomeCreature,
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

fn the_last_agni_kai() -> CardDefinition {
    let text_box = "Target creature you control fights target creature an opponent controls. If the creature the opponent controls is dealt excess damage this way, add that much {R}.\nUntil end of turn, you don't lose unspent red mana as steps and phases end.";

    CardDefinition {
        key: "tla.the_last_agni_kai",
        scryfall_id: "61eaebc6-7575-48ed-b212-ff8b0c7ae694",
        printed: PrintedCharacteristics {
            name: "The Last Agni Kai".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::fight_last_target(),
                Effect::AddMana {
                    mana: Mana::parse("R"),
                    amount: EffectValue::ExcessDamage,
                    until_end_of_combat: false,
                },
                Effect::until_end_of_turn(
                    ObjectSelector::You,
                    Modification::KeepUnspentMana(Color::Red),
                ),
            ],
            targeting: vec![
                TargetRequirement::one(TargetSpec::CreatureYouControl),
                TargetRequirement::one(TargetSpec::CreatureOpponentControls),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_legend_of_kuruk() -> CardDefinition {
    let text_box = "(As this Saga enters and after your draw step, add a lore counter.)\nI, II — Scry 2, then draw a card.\nIII — Exile this Saga, then return it to the battlefield transformed under your control.";
    let back_text = "Whenever you cast a spell, create a 1/1 colorless Spirit creature token with \"This token can't block or be blocked by non-Spirit creatures.\"\nExhaust — Waterbend {20}: Take an extra turn after this one. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}. Activate each exhaust ability only once.)";
    let scry_then_draw = || {
        vec![
            Effect::Scry { count: 2 },
            Effect::draw_cards(EffectValue::Fixed(1)),
        ]
    };

    CardDefinition {
        key: "tla.the_legend_of_kuruk",
        scryfall_id: "5e9a53d3-7f2f-4a9c-9516-0713da740478",
        printed: PrintedCharacteristics {
            name: "The Legend of Kuruk".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(1, scry_then_draw()),
                Ability::chapter(2, scry_then_draw()),
                Ability::chapter(3, Effect::exile_and_return_transformed(None, None)),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Avatar Kuruk".into(),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Avatar".into()],
            power: Some(4),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::casts(Actor::You, CardPredicate::default()),
                effects: vec![Effect::create_tokens("token.spirit", 1)],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions {
                    exhaust: true,
                    ..Default::default()
                },
                waterbend: true,
                mana_cost: ManaCost::parse("{20}"),
                effects: vec![Effect::TakeExtraTurn],
                ..Default::default()
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn the_legend_of_kyoshi() -> CardDefinition {
    let text_box = "(As this Saga enters and after your draw step, add a lore counter.)\nI — Draw cards equal to the greatest power among creatures you control.\nII — Earthbend X, where X is the number of cards in your hand. That land becomes an Island in addition to its other types.\nIII — Exile this Saga, then return it to the battlefield transformed under your control.";
    let back_text = "Lands you control have trample and hexproof.\n{T}: Add X mana of any one color, where X is the greatest power among creatures you control.";

    CardDefinition {
        key: "tla.the_legend_of_kyoshi",
        scryfall_id: "4887ce64-7c98-4bd7-95db-0c43ab71cc6e",
        printed: PrintedCharacteristics {
            name: "The Legend of Kyoshi".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(
                    1,
                    vec![Effect::draw_cards(
                        ObjectSelector::each_you_control(CardPredicate::creature())
                            .property(ObjectProperty::Power, Aggregate::Max)
                            .non_negative(),
                    )],
                ),
                Ability::chapter(
                    2,
                    vec![
                        Effect::Earthbend {
                            count: EffectValue::player(
                                PlayerSelector::You,
                                PlayerQuantity::CardsInHand,
                            ),
                            what: ObjectSelector::Target(TargetSpec::LandYouControl),
                        },
                        Effect::ApplyContinuous {
                            affected: ObjectSelector::Target(TargetSpec::LandYouControl),
                            modification: Modification::AddSubtypes(vec!["Island".into()]),
                            duration: EffectDuration::Indefinite,
                        },
                    ],
                ),
                Ability::chapter(3, Effect::exile_and_return_transformed(None, None)),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Avatar Kyoshi".into(),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Avatar".into()],
            power: Some(5),
            toughness: Some(4),
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::YouControl(CardPredicate {
                    card_type: Some(CardType::Land),
                    ..Default::default()
                }),
                condition: None,
                keywords: Keywords::of(&[Keyword::Trample, Keyword::Hexproof]),
            })],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::AddOneColorManaValue {
                    chosen_color: false,
                    creature_purposes: vec![],
                    amount: ObjectSelector::each_you_control(CardPredicate::creature())
                        .property(ObjectProperty::Power, Aggregate::Max)
                        .non_negative(),
                }],
                ..Default::default()
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn the_legend_of_roku() -> CardDefinition {
    let text_box = "(As this Saga enters and after your draw step, add a lore counter.)\nI — Exile the top three cards of your library. Until the end of your next turn, you may play those cards.\nII — Add one mana of any color.\nIII — Exile this Saga, then return it to the battlefield transformed under your control.";
    let back_text = "Firebending 4 (Whenever this creature attacks, add {R}{R}{R}{R}. This mana lasts until end of combat.)\n{8}: Create a 4/4 red Dragon creature token with flying and firebending 4.";

    CardDefinition {
        key: "tla.the_legend_of_roku",
        scryfall_id: "95f2f5af-d405-4534-8683-5a9001f997b4",
        printed: PrintedCharacteristics {
            name: "The Legend of Roku".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(
                    1,
                    Effect::exile_top_to_play(3, PlayWindow::ThroughYourNextTurn),
                ),
                Ability::chapter(2, vec![one_mana_of_any_color(None)]),
                Ability::chapter(3, Effect::exile_and_return_transformed(None, None)),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Avatar Roku".into(),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Avatar".into()],
            power: Some(4),
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                effects: vec![Effect::AddMana {
                    mana: Mana::parse("RRRR"),
                    amount: EffectValue::Fixed(1),
                    until_end_of_combat: true,
                }],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{8}"),
                effects: vec![Effect::create_tokens("token.dragon", 1)],
                ..Default::default()
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn the_legend_of_yangchen() -> CardDefinition {
    let text_box = "(As this Saga enters and after your draw step, add a lore counter.)\nI — Starting with you, each player chooses up to one permanent with mana value 3 or greater from among permanents your opponents control. Exile those permanents.\nII — You may have target opponent draw three cards. If you do, draw three cards.\nIII — Exile this Saga, then return it to the battlefield transformed under your control.";
    let back_text = "Flying\nWhenever you cast your second spell each turn, airbend up to one other target nonland permanent. (Exile it. While it's exiled, its owner may cast it for {2} rather than its mana cost.)";
    let draw_three = || Effect::draw_cards(EffectValue::Fixed(3));
    let nonland_permanent = || TargetSpec::Permanent {
        predicate: CardPredicate::nonland(),
    };

    CardDefinition {
        key: "tla.the_legend_of_yangchen",
        scryfall_id: "a60e8f23-90b2-4bc6-bd54-a95055556389",
        printed: PrintedCharacteristics {
            name: "The Legend of Yangchen".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(
                    1,
                    vec![Effect::EachPlayerChooses {
                        from: ObjectSelector::each(
                            Scope::OpponentsControl,
                            CardPredicate {
                                min_mana_value: Some(3),
                                ..Default::default()
                            },
                        ),
                        own: false,
                        starting_with_you: true,
                        min: 0,
                        max: Some(1),
                        max_total_power: None,
                        effects: vec![Effect::exile(ObjectSelector::Selected)],
                    }],
                ),
                Ability::chapter(
                    2,
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(TargetSpec::Opponent),
                        effects: vec![Effect::Modal {
                            modes: vec![
                                vec![
                                    Effect::ForPlayer {
                                        player: PlayerSelector::Target(Box::new(
                                            TargetSpec::Opponent,
                                        )),
                                        effects: vec![draw_three()],
                                    },
                                    draw_three(),
                                ],
                                vec![],
                            ],
                        }],
                    }],
                ),
                Ability::chapter(3, Effect::exile_and_return_transformed(None, None)),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Avatar Yangchen".into(),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Avatar".into()],
            power: Some(4),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::Casts {
                    who: Actor::You,
                    predicate: CardPredicate::default(),
                    nth: Some(2),
                    targets: SpellTargetFilter::Any,
                },
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 0,
                        another: true,
                        ..TargetRequirement::one(nonland_permanent())
                    },
                    effects: vec![Effect::Airbend {
                        what: ObjectSelector::Target(nonland_permanent()),
                    }],
                }],
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn the_lion_turtle() -> CardDefinition {
    let text_box = "Reach, vigilance\nWhen The Lion-Turtle enters, you gain 3 life.\nThe Lion-Turtle can't attack or block unless there are three or more Lesson cards in your graveyard.\n{T}: Add one mana of any color.";

    CardDefinition {
        key: "tla.the_lion_turtle",
        scryfall_id: "8491585c-81d0-48be-8ed0-832e42fad9c6",
        printed: PrintedCharacteristics {
            name: "The Lion-Turtle".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Elder".into(), "Cat".into(), "Turtle".into()],
            power: Some(3),
            toughness: Some(6),
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Vigilance]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::gain_life(3)],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::mana_choice(
                    ["W", "U", "B", "R", "G"].map(Mana::parse),
                )],
                ..Default::default()
            }],
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::This,
                kind: Restriction::CantAttackOrBlock,
                unless: Some(Condition::at_least(
                    ObjectSelector::zone_matching(
                        ZoneType::Graveyard,
                        Actor::You,
                        CardPredicate {
                            subtype: Some("Lesson".into()),
                            ..Default::default()
                        },
                    )
                    .count(),
                    3,
                )),
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_mechanist_aerial_artisan() -> CardDefinition {
    let text_box = "Whenever you cast a noncreature spell, create a Clue token. (It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")\n{T}: Until end of turn, target artifact token you control becomes a 3/1 Construct artifact creature with flying.";

    CardDefinition {
        key: "tla.the_mechanist_aerial_artisan",
        scryfall_id: "b910851e-9332-4c83-a790-d379667cabfc",
        printed: PrintedCharacteristics {
            name: "The Mechanist, Aerial Artisan".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Artificer".into(), "Ally".into()],
            power: Some(1),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                effects: vec![Effect::create_tokens("token.clue", 1)],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![
                    Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::PermanentYouControl {
                            predicate: CardPredicate {
                                token: true,
                                card_type: Some(CardType::Artifact),
                                ..Default::default()
                            },
                        }),
                        Modification::BecomeCreature,
                    ),
                    Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::PermanentYouControl {
                            predicate: CardPredicate {
                                token: true,
                                card_type: Some(CardType::Artifact),
                                ..Default::default()
                            },
                        }),
                        Modification::SetBasePt {
                            power: Some(EffectValue::Fixed(3)),
                            toughness: Some(EffectValue::Fixed(1)),
                        },
                    ),
                    Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::PermanentYouControl {
                            predicate: CardPredicate {
                                token: true,
                                card_type: Some(CardType::Artifact),
                                ..Default::default()
                            },
                        }),
                        Modification::AddSubtypes(vec!["Construct".into()]),
                    ),
                    Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::PermanentYouControl {
                            predicate: CardPredicate {
                                token: true,
                                card_type: Some(CardType::Artifact),
                                ..Default::default()
                            },
                        }),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                    ),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_rise_of_sozin() -> CardDefinition {
    let text_box = "(As this Saga enters and after your draw step, add a lore counter.)\nI — Destroy all creatures.\nII — Choose a card name. Search target opponent's graveyard, hand, and library for up to four cards with that name and exile them. Then that player shuffles.\nIII — Exile this Saga, then return it to the battlefield transformed under your control.";
    let back_text = "Menace, firebending 3 (Whenever this creature attacks, add {R}{R}{R}. This mana lasts until end of combat.)\nWhenever Fire Lord Sozin deals combat damage to a player, you may pay {X}. When you do, put any number of target creature cards with total mana value X or less from that player's graveyard onto the battlefield under your control.";
    let their_creature_card = || TargetSpec::GraveyardCardOpponentOwns {
        predicate: CardPredicate::creature(),
    };

    CardDefinition {
        key: "tla.the_rise_of_sozin",
        scryfall_id: "14eadf46-90c2-4376-8183-6a922a60174d",
        printed: PrintedCharacteristics {
            name: "The Rise of Sozin".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(
                    1,
                    vec![Effect::destroy(ObjectSelector::Each {
                        of: Scope::Battlefield,
                        predicate: CardPredicate::creature(),
                        except: None,
                        max_mana_value: None,
                        exact_mana_value: None,
                    })],
                ),
                Ability::chapter(
                    2,
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(TargetSpec::Opponent),
                        effects: vec![Effect::NameAndExileFromTargetPlayer { count: 4 }],
                    }],
                ),
                Ability::chapter(3, Effect::exile_and_return_transformed(None, None)),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Fire Lord Sozin".into(),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Noble".into()],
            color_override: Some(Colors::from_iter([Color::Black])),
            power: Some(5),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    effects: vec![Effect::AddMana {
                        mana: Mana::parse("RRR"),
                        amount: EffectValue::Fixed(1),
                        until_end_of_combat: true,
                    }],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::DealsCombatDamage {
                        subject: TriggerSubject::This,
                        to: Some(Actor::AnyPlayer),
                        per: Per::Object,
                    },
                    effects: vec![Effect::OptionalManaPaymentX {
                        if_paid: vec![Effect::WhenYouDo {
                            x: None,
                            effects: vec![Effect::TargetClause {
                                requirement: TargetRequirement {
                                    min: 0,
                                    max: TargetRequirement::ANY_NUMBER,
                                    total_mana_value_x: true,
                                    ..TargetRequirement::one(their_creature_card())
                                },
                                effects: vec![Effect::ForEachTarget {
                                    effects: vec![Effect::move_to(
                                        ObjectSelector::Target(their_creature_card()),
                                        ZoneType::Battlefield,
                                    )],
                                }],
                            }],
                        }],
                    }],
                },
            ],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn the_spirit_oasis() -> CardDefinition {
    let text_box = "When The Spirit Oasis enters, draw a card for each Shrine you control.\nWhenever another Shrine you control enters, draw a card.";

    CardDefinition {
        key: "tla.the_spirit_oasis",
        scryfall_id: "3a1b1329-531c-47ed-9802-c505501f8fd9",
        printed: PrintedCharacteristics {
            name: "The Spirit Oasis".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Shrine".into()],
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::draw_cards(
                        ObjectSelector::each_you_control(CardPredicate {
                            subtype: Some("Shrine".into()),
                            ..Default::default()
                        })
                        .count(),
                    )],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::another_you_control(CardPredicate {
                            subtype: Some("Shrine".into()),
                            ..Default::default()
                        }),
                    },
                    effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_unagi_of_kyoshi_island() -> CardDefinition {
    let text_box = "Flash\nWard—Waterbend {4}. (Whenever this creature becomes the target of a spell or ability an opponent controls, counter it unless that player pays {4}. They can tap their artifacts and creatures to help. Each one pays for {1}.)\nWhenever an opponent draws their second card each turn, you draw two cards.";

    CardDefinition {
        key: "tla.the_unagi_of_kyoshi_island",
        scryfall_id: "0ecd8b38-9ee5-41a5-9b93-21c33fc1a6ff",
        printed: PrintedCharacteristics {
            name: "The Unagi of Kyoshi Island".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Serpent".into()],
            power: Some(5),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Flash]),
            statics: vec![StaticAbility::Ward(PaymentCost::waterbend(4))],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Draws {
                    who: Actor::Opponent,
                    nth: Some(2),
                },
                intervening_if: None,
                effects: vec![Effect::draw_cards(EffectValue::Fixed(2))],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_walls_of_ba_sing_se() -> CardDefinition {
    let text_box = "Defender\nOther permanents you control have indestructible.";

    CardDefinition {
        key: "tla.the_walls_of_ba_sing_se",
        scryfall_id: "24a14ac5-0b7e-4441-9963-782a7cda3f4a",
        printed: PrintedCharacteristics {
            name: "The Walls of Ba Sing Se".into(),
            mana_cost: Some(ManaCost::parse("{8}")),
            types: CardTypes::new([CardType::Creature, CardType::Artifact]),
            supertypes: vec!["legendary".into()],
            subtypes: vec!["Wall".into()],
            power: Some(0),
            toughness: Some(30),
            keywords: Keywords::of(&[Keyword::Defender]),
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::OtherYouControl(CardPredicate::default()),
                condition: None,
                keywords: Keywords::of(&[Keyword::Indestructible]),
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tiger_dillo() -> CardDefinition {
    let text_box = "This creature can't attack or block unless you control another creature with power 4 or greater.";

    CardDefinition {
        key: "tla.tiger_dillo",
        scryfall_id: "067bd117-04e6-410e-89c4-6d431d627751",
        printed: PrintedCharacteristics {
            name: "Tiger-Dillo".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Cat".into(), "Armadillo".into()],
            power: Some(4),
            toughness: Some(3),
            statics: vec![StaticAbility::CantAttackOrBlockUnlessYouControlAnother(
                CardPredicate {
                    min_power: Some(4),
                    card_type: Some(CardType::Creature),
                    ..Default::default()
                },
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tiger_seal() -> CardDefinition {
    let text_box = "Vigilance\nAt the beginning of your upkeep, tap this creature.\nWhenever you draw your second card each turn, untap this creature.";

    CardDefinition {
        key: "tla.tiger_seal",
        scryfall_id: "7aef2891-1269-4a1a-acea-0aa37ef544c4",
        printed: PrintedCharacteristics {
            name: "Tiger-Seal".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Cat".into(), "Seal".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::Draws {
                        who: Actor::You,
                        nth: Some(2),
                    },
                    effects: vec![Effect::untap(ObjectSelector::This)],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                    effects: vec![Effect::tap(ObjectSelector::This)],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tolls_of_war() -> CardDefinition {
    let text_box = "When this enchantment enters, create a Clue token. (It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")\nWhenever you sacrifice a permanent during your turn, create a 1/1 white Ally creature token. This ability triggers only once each turn.";

    CardDefinition {
        key: "tla.tolls_of_war",
        scryfall_id: "d822b9ad-a787-4355-88c2-07ae2bd3a78e",
        printed: PrintedCharacteristics {
            name: "Tolls of War".into(),
            mana_cost: Some(ManaCost::parse("{W}{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::create_tokens("token.clue", 1)],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::OnceEachTurn {
                        condition: Box::new(TriggerCondition::ActiveIf {
                            active_if: Condition::YourTurn,
                            condition: Box::new(TriggerCondition::Sacrificed {
                                subject: TriggerSubject::you_control(CardPredicate::default()),
                            }),
                        }),
                    },
                    effects: vec![Effect::create_tokens("token.ally", 1)],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn toph_hardheaded_teacher() -> CardDefinition {
    let text_box = "When Toph enters, you may discard a card. If you do, return target instant or sorcery card from your graveyard to your hand.\nWhenever you cast a spell, earthbend 1. If that spell is a Lesson, put an additional +1/+1 counter on that land. (Target land you control becomes a 0/0 creature with haste that's still a land. Put a +1/+1 counter on it. When it dies or is exiled, return it to the battlefield tapped.)";
    let instant_or_sorcery = || TargetSpec::GraveyardCardYouOwn {
        predicate: CardPredicate::instant_or_sorcery(),
    };

    CardDefinition {
        key: "tla.toph_hardheaded_teacher",
        scryfall_id: "e3ba3395-39db-4330-9801-53def924f253",
        printed: PrintedCharacteristics {
            name: "Toph, Hardheaded Teacher".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Warrior".into(), "Ally".into()],
            power: Some(3),
            toughness: Some(4),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(instant_or_sorcery()),
                        effects: vec![Effect::may_discard(
                            1,
                            vec![Effect::return_to_hand(ObjectSelector::Target(
                                instant_or_sorcery(),
                            ))],
                        )],
                    }],
                },
                Ability::Triggered {
                    condition: TriggerCondition::casts(Actor::You, CardPredicate::default()),
                    intervening_if: None,
                    effects: vec![
                        Effect::Earthbend {
                            count: EffectValue::Fixed(1),
                            what: ObjectSelector::Target(TargetSpec::LandYouControl),
                        },
                        Effect::If {
                            condition: Condition::TriggeringSpellMatches(CardPredicate::subtype(
                                "Lesson",
                            )),
                            then: vec![Effect::put_counters(
                                ObjectSelector::Target(TargetSpec::LandYouControl),
                                CounterKind::PlusOnePlusOne,
                                1,
                            )],
                            otherwise: vec![],
                        },
                    ],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn toph_the_blind_bandit() -> CardDefinition {
    let text_box = "When Toph enters, earthbend 2. (Target land you control becomes a 0/0 creature with haste that's still a land. Put two +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped.)\nToph's power is equal to the number of +1/+1 counters on lands you control.";

    CardDefinition {
        key: "tla.toph_the_blind_bandit",
        scryfall_id: "ff68fa7b-8065-407b-a8b4-bfbb14f1c99c",
        printed: PrintedCharacteristics {
            name: "Toph, the Blind Bandit".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["legendary".into()],
            subtypes: vec!["Human".into(), "Warrior".into(), "Ally".into()],
            power: Some(0),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::Earthbend {
                    count: EffectValue::Fixed(2),
                    what: ObjectSelector::Target(TargetSpec::LandYouControl),
                }],
            }],
            statics: vec![StaticAbility::cda(vec![Modification::SetBasePt {
                power: Some(
                    ObjectSelector::each_you_control(CardPredicate {
                        card_type: Some(CardType::Land),
                        ..Default::default()
                    })
                    .property(
                        ObjectProperty::Counters(CounterKind::PlusOnePlusOne),
                        Aggregate::Sum,
                    ),
                ),
                toughness: None,
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn toph_the_first_metalbender() -> CardDefinition {
    let text_box = "Nontoken artifacts you control are lands in addition to their other types. (They don't gain the ability to {T} for mana.)\nAt the beginning of your end step, earthbend 2. (Target land you control becomes a 0/0 creature with haste that's still a land. Put two +1/+1 counters on it. When it dies or is exiled, return it to the battlefield tapped.)";

    CardDefinition {
        key: "tla.toph_the_first_metalbender",
        scryfall_id: "70b6670f-a9fa-4d75-b0a7-c01b5071a514",
        printed: PrintedCharacteristics {
            name: "Toph, the First Metalbender".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}{R}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Warrior".into(), "Ally".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                effects: vec![Effect::Earthbend {
                    count: EffectValue::Fixed(2),
                    what: ObjectSelector::Target(TargetSpec::LandYouControl),
                }],
            }],
            statics: vec![StaticAbility::TypeGrant(StaticTypeGrant {
                scope: StaticScope::YouControl(
                    CardPredicate::card_type(CardType::Artifact).and_not(CardPredicate::token()),
                ),
                types: vec![CardType::Land],
                subtypes: Vec::new(),
                condition: None,
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn treetop_freedom_fighters() -> CardDefinition {
    let text_box = "Haste\nWhen this creature enters, create a 1/1 white Ally creature token.";

    CardDefinition {
        key: "tla.treetop_freedom_fighters",
        scryfall_id: "a9394200-7ffc-440f-8b5f-c08b7930133c",
        printed: PrintedCharacteristics {
            name: "Treetop Freedom Fighters".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Rebel".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Haste]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::create_tokens("token.ally", 1)],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn true_ancestry() -> CardDefinition {
    let text_box = "Return up to one target permanent card from your graveyard to your hand.\nCreate a Clue token. (It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")";

    CardDefinition {
        key: "tla.true_ancestry",
        scryfall_id: "8c55b333-dc8b-4332-895b-eec5eb45543f",
        printed: PrintedCharacteristics {
            name: "True Ancestry".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 0,
                        ..TargetRequirement::one(TargetSpec::GraveyardCardYouOwn {
                            predicate: CardPredicate {
                                card_types_any: vec![
                                    CardType::Artifact,
                                    CardType::Creature,
                                    CardType::Enchantment,
                                    CardType::Land,
                                    CardType::Planeswalker,
                                    CardType::Battle,
                                ],
                                ..Default::default()
                            },
                        })
                    },
                    effects: vec![Effect::return_to_hand(ObjectSelector::Target(
                        TargetSpec::GraveyardCardYouOwn {
                            predicate: CardPredicate {
                                card_types_any: vec![
                                    CardType::Artifact,
                                    CardType::Creature,
                                    CardType::Enchantment,
                                    CardType::Land,
                                    CardType::Planeswalker,
                                    CardType::Battle,
                                ],
                                ..Default::default()
                            },
                        },
                    ))],
                },
                Effect::create_tokens("token.clue", 1),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn trusty_boomerang() -> CardDefinition {
    let text_box = "Equipped creature has \"{1}, {T}: Tap target creature. Return Trusty Boomerang to its owner's hand.\"\nEquip {1} ({1}: Attach to target creature you control. Equip only as a sorcery.)";

    CardDefinition {
        key: "tla.trusty_boomerang",
        scryfall_id: "df99a166-6d58-4d92-9037-2fdfbaf65629",
        printed: PrintedCharacteristics {
            name: "Trusty Boomerang".into(),
            mana_cost: Some(ManaCost::parse("{1}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            statics: vec![StaticAbility::AttachedHas(ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                mana_cost: ManaCost::parse("{1}"),
                effects: vec![
                    Effect::tap(ObjectSelector::Target(TargetSpec::Creature)),
                    Effect::return_to_hand(ObjectSelector::Grantor),
                ],
                ..Default::default()
            })],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{1}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tundra_tank() -> CardDefinition {
    let text_box = "Firebending 1 (Whenever this creature attacks, add {R}. This mana lasts until end of combat.)\nWhen this Vehicle enters, target creature you control gains indestructible until end of turn.\nCrew 1 (Tap any number of creatures you control with total power 1 or more: This Vehicle becomes an artifact creature until end of turn.)";

    CardDefinition {
        key: "tla.tundra_tank",
        scryfall_id: "13c66fce-8f8e-4a98-8413-9f05aebf6e13",
        printed: PrintedCharacteristics {
            name: "Tundra Tank".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Vehicle".into()],
            power: Some(4),
            toughness: Some(4),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    effects: vec![Effect::AddMana {
                        mana: Mana::parse("R"),
                        amount: EffectValue::Fixed(1),
                        until_end_of_combat: true,
                    }],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::CreatureYouControl),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
                    )],
                },
            ],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::crew(1)],
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::BecomeCreature,
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn turtle_duck() -> CardDefinition {
    let text_box = "{3}: Until end of turn, this creature has base power 4 and gains trample.";

    CardDefinition {
        key: "tla.turtle_duck",
        scryfall_id: "aefcd734-3916-4c77-9d98-3ea2c2795658",
        printed: PrintedCharacteristics {
            name: "Turtle-Duck".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Turtle".into(), "Bird".into()],
            power: Some(0),
            toughness: Some(4),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}"),
                effects: vec![
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::SetBasePt {
                            power: Some(EffectValue::Fixed(4)),
                            toughness: None,
                        },
                    ),
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                    ),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn twin_blades() -> CardDefinition {
    let text_box = "Flash\nWhen this Equipment enters, attach it to target creature you control. That creature gains double strike until end of turn.\nEquipped creature gets +1/+1.\nEquip {2} ({2}: Attach to target creature you control. Equip only as a sorcery.)";

    CardDefinition {
        key: "tla.twin_blades",
        scryfall_id: "dc399ae0-36b5-4c92-9fe2-138caf8d7a86",
        printed: PrintedCharacteristics {
            name: "Twin Blades".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![
                    Effect::AttachSourceTo {
                        what: ObjectSelector::Target(TargetSpec::CreatureYouControl),
                    },
                    Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::CreatureYouControl),
                        Modification::AddKeywords(Keywords::of(&[Keyword::DoubleStrike])),
                    ),
                ],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::pump(1, 1)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ty_lee_artful_acrobat() -> CardDefinition {
    let text_box = "Prowess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn.)\nWhenever Ty Lee attacks, you may pay {1}. When you do, target creature can't block this turn.";

    CardDefinition {
        key: "tla.ty_lee_artful_acrobat",
        scryfall_id: "dcd9df24-272b-4aa1-b05f-6ee6b3d3dfe7",
        printed: PrintedCharacteristics {
            name: "Ty Lee, Artful Acrobat".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Performer".into()],
            power: Some(3),
            toughness: Some(2),
            abilities: vec![
                Ability::prowess(),
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    effects: vec![Effect::OptionalPayment {
                        cost: PaymentCost::Mana(ManaCost::parse("{1}")),
                        if_paid: vec![Effect::WhenYouDo {
                            x: None,
                            effects: vec![Effect::until_end_of_turn(
                                ObjectSelector::Target(TargetSpec::Creature),
                                Modification::CantBlock,
                            )],
                        }],
                        if_declined: vec![],
                    }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ty_lee_chi_blocker() -> CardDefinition {
    let text_box = "Flash\nProwess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn.)\nWhen Ty Lee enters, tap up to one target creature. It doesn't untap during its controller's untap step for as long as you control Ty Lee.";

    CardDefinition {
        key: "tla.ty_lee_chi_blocker",
        scryfall_id: "308cc687-9cb2-4e3a-98db-c5ba2a7da115",
        printed: PrintedCharacteristics {
            name: "Ty Lee, Chi Blocker".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Performer".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![
                Ability::prowess(),
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement::up_to(1, TargetSpec::Creature),
                        effects: vec![
                            Effect::tap(ObjectSelector::Target(TargetSpec::Creature)),
                            Effect::ApplyContinuous {
                                affected: ObjectSelector::Target(TargetSpec::Creature),
                                modification: Modification::DoesntUntap,
                                duration: EffectDuration::WhileYouControlSource,
                            },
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

fn uncle_iroh() -> CardDefinition {
    let text_box = "Firebending 1 (Whenever this creature attacks, add {R}. This mana lasts until end of combat.)\nLesson spells you cast cost {1} less to cast.";

    CardDefinition {
        key: "tla.uncle_iroh",
        scryfall_id: "5c88672c-0eba-4e93-a0ec-30bbb1bb7661",
        printed: PrintedCharacteristics {
            name: "Uncle Iroh".into(),
            mana_cost: Some(ManaCost::parse("{1}{R/G}{R/G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["legendary".into()],
            subtypes: vec!["Human".into(), "Noble".into(), "Ally".into()],
            power: Some(4),
            toughness: Some(2),
            statics: vec![StaticAbility::SpellsCostLess(SpellCostReduction {
                first_on_own_turn: false,
                predicate: CardPredicate {
                    subtype: Some("Lesson".into()),
                    ..Default::default()
                },
                condition: Condition::Always,
                generic: EffectValue::Fixed(1),
            })],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                effects: vec![Effect::AddMana {
                    mana: Mana::parse("R"),
                    amount: EffectValue::Fixed(1),
                    until_end_of_combat: true,
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn united_front() -> CardDefinition {
    let text_box = "Create X 1/1 white Ally creature tokens, then put a +1/+1 counter on each creature you control.";

    CardDefinition {
        key: "tla.united_front",
        scryfall_id: "d347caf8-0c12-401f-9e33-9978cb347f89",
        printed: PrintedCharacteristics {
            name: "United Front".into(),
            mana_cost: Some(ManaCost::parse("{X}{W}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::create_tokens("token.ally", EffectValue::X),
                Effect::put_counters(
                    ObjectSelector::each_you_control(CardPredicate {
                        card_type: Some(CardType::Creature),
                        ..Default::default()
                    }),
                    CounterKind::PlusOnePlusOne,
                    1,
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn unlucky_cabbage_merchant() -> CardDefinition {
    let text_box = "When this creature enters, create a Food token. (It's an artifact with \"{2}, {T}, Sacrifice this token: You gain 3 life.\")\nWhenever you sacrifice a Food, you may search your library for a basic land card and put it onto the battlefield tapped. If you search your library this way, put this creature on the bottom of its owner's library, then shuffle.";

    CardDefinition {
        key: "tla.unlucky_cabbage_merchant",
        scryfall_id: "0a838009-b115-4497-b35d-682e41ead7db",
        printed: PrintedCharacteristics {
            name: "Unlucky Cabbage Merchant".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Citizen".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    effects: vec![Effect::create_tokens("token.food", 1)],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::Sacrificed {
                        subject: TriggerSubject::you_control(CardPredicate {
                            subtype: Some("Food".into()),
                            ..Default::default()
                        }),
                    },
                    effects: vec![Effect::Modal {
                        modes: vec![
                            vec![Effect::SelectCards {
                                may: false,
                                distinct_names: false,
                                from: ObjectSelector::Zone(ZoneType::Library),
                                predicate: CardPredicate::basic_land(),
                                max_mana_value: None,
                                min: 0,
                                max: EffectValue::Fixed(1),
                                effects: vec![
                                    Effect::put_onto_battlefield(ObjectSelector::Selected, true),
                                    Effect::put_in_library(
                                        ObjectSelector::This,
                                        managym_state::ability::LibraryEnd::Bottom,
                                    ),
                                    Effect::ShuffleLibrary,
                                ],
                                if_declined: vec![
                                    Effect::put_in_library(
                                        ObjectSelector::This,
                                        managym_state::ability::LibraryEnd::Bottom,
                                    ),
                                    Effect::ShuffleLibrary,
                                ],
                            }],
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

fn vengeful_villagers() -> CardDefinition {
    let text_box = "Whenever this creature attacks, choose target creature an opponent controls. Tap it, then you may sacrifice an artifact or creature. If you do, put a stun counter on the chosen creature. (If a permanent with a stun counter would become untapped, remove one from it instead.)";

    CardDefinition {
        key: "tla.vengeful_villagers",
        scryfall_id: "8cabb6ed-5c80-4dab-b96c-9d4d9fe72db7",
        printed: PrintedCharacteristics {
            name: "Vengeful Villagers".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Citizen".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                effects: vec![
                    Effect::tap(ObjectSelector::Target(TargetSpec::CreatureOpponentControls)),
                    Effect::may_sacrifice(
                        CardPredicate {
                            card_types_any: vec![CardType::Artifact, CardType::Creature],
                            ..Default::default()
                        },
                        false,
                    ),
                    Effect::if_you_do(vec![Effect::put_counters(
                        ObjectSelector::Target(TargetSpec::CreatureOpponentControls),
                        CounterKind::Stun,
                        1,
                    )]),
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn vindictive_warden() -> CardDefinition {
    let text_box = "Menace (This creature can't be blocked except by two or more creatures.)\nFirebending 1 (Whenever this creature attacks, add {R}. This mana lasts until end of combat.)\n{3}: This creature deals 1 damage to each opponent.";

    CardDefinition {
        key: "tla.vindictive_warden",
        scryfall_id: "0f34de05-39a9-425f-a3b4-3a9d46c917ac",
        printed: PrintedCharacteristics {
            name: "Vindictive Warden".into(),
            mana_cost: Some(ManaCost::parse("{2}{B/R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                effects: vec![Effect::AddMana {
                    mana: Mana::parse("R"),
                    amount: EffectValue::Fixed(1),
                    until_end_of_combat: true,
                }],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}"),
                effects: vec![Effect::DealDamageToPlayer {
                    player: PlayerSelector::EachOpponent,
                    amount: EffectValue::Fixed(1),
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn walltop_sentries() -> CardDefinition {
    let text_box = "Reach, deathtouch\nWhen this creature dies, if there's a Lesson card in your graveyard, you gain 2 life.";

    CardDefinition {
        key: "tla.walltop_sentries",
        scryfall_id: "e55f1c63-58f6-4e2b-aaeb-f2d5faca47a2",
        printed: PrintedCharacteristics {
            name: "Walltop Sentries".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Deathtouch]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::This,
                },
                intervening_if: Some(Condition::at_least(
                    ObjectSelector::zone_matching(
                        ZoneType::Graveyard,
                        Actor::You,
                        CardPredicate {
                            subtype: Some("Lesson".into()),
                            ..Default::default()
                        },
                    )
                    .count(),
                    1,
                )),
                effects: vec![Effect::gain_life(2)],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wan_shi_tong_librarian() -> CardDefinition {
    let text_box = "Flash\nFlying, vigilance\nWhen Wan Shi Tong enters, put X +1/+1 counters on him. Then draw half X cards, rounded down.\nWhenever an opponent searches their library, put a +1/+1 counter on Wan Shi Tong and draw a card.";

    CardDefinition {
        key: "tla.wan_shi_tong_librarian",
        scryfall_id: "e20da6b5-1057-4a28-9e85-07de714e262f",
        printed: PrintedCharacteristics {
            name: "Wan Shi Tong, Librarian".into(),
            mana_cost: Some(ManaCost::parse("{X}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Bird".into(), "Spirit".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flash, Keyword::Flying, Keyword::Vigilance]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![
                        Effect::put_counters(
                            ObjectSelector::This,
                            CounterKind::PlusOnePlusOne,
                            EffectValue::X,
                        ),
                        Effect::draw_cards(EffectValue::X.div_down(2)),
                    ],
                },
                Ability::Triggered {
                    condition: TriggerCondition::Performs {
                        who: Actor::Opponent,
                        any_of: vec![KeywordAction::Search],
                    },
                    intervening_if: None,
                    effects: vec![
                        Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                        Effect::draw_cards(EffectValue::Fixed(1)),
                    ],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wandering_musicians() -> CardDefinition {
    let text_box =
        "Whenever this creature attacks, creatures you control get +1/+0 until end of turn.";

    CardDefinition {
        key: "tla.wandering_musicians",
        scryfall_id: "3da81dbd-dc80-47ff-a33b-270d23a24e0a",
        printed: PrintedCharacteristics {
            name: "Wandering Musicians".into(),
            mana_cost: Some(ManaCost::parse("{3}{R/W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Bard".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(5),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate {
                        card_type: Some(CardType::Creature),
                        ..Default::default()
                    }),
                    Modification::pump(1, 0),
                )],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn war_balloon() -> CardDefinition {
    let text_box = "Flying\n{1}: Put a fire counter on this Vehicle.\nAs long as this Vehicle has three or more fire counters on it, it's an artifact creature.\nCrew 3 (Tap any number of creatures you control with total power 3 or more: This Vehicle becomes an artifact creature until end of turn.)";

    CardDefinition {
        key: "tla.war_balloon",
        scryfall_id: "6829b20d-c2fa-41a6-89ca-f21c522d8866",
        printed: PrintedCharacteristics {
            name: "War Balloon".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Vehicle".into()],
            power: Some(4),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::crew(3)],
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::BecomeCreature,
                    )],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{1}"),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::Fire,
                        1,
                    )],
                    ..Default::default()
                },
            ],
            statics: vec![StaticAbility::TypeGrant(StaticTypeGrant {
                scope: StaticScope::This,
                types: vec![CardType::Creature],
                subtypes: Vec::new(),
                condition: Some(Condition::at_least(
                    ObjectSelector::This
                        .property(ObjectProperty::Counters(CounterKind::Fire), Aggregate::Sum),
                    3,
                )),
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wartime_protestors() -> CardDefinition {
    let text_box = "Haste\nWhenever another Ally you control enters, put a +1/+1 counter on that creature and it gains haste until end of turn.";

    CardDefinition {
        key: "tla.wartime_protestors",
        scryfall_id: "bac81940-d717-49ff-83b2-16a22bb2c988",
        printed: PrintedCharacteristics {
            name: "Wartime Protestors".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Rebel".into(), "Ally".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Haste]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::another_you_control(CardPredicate {
                        subtype: Some("Ally".into()),
                        ..Default::default()
                    }),
                },
                effects: vec![
                    Effect::put_counters(
                        ObjectSelector::Triggering,
                        CounterKind::PlusOnePlusOne,
                        1,
                    ),
                    Effect::until_end_of_turn(
                        ObjectSelector::Triggering,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                    ),
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn water_tribe_captain() -> CardDefinition {
    let text_box = "{5}: Creatures you control get +1/+1 until end of turn.";

    CardDefinition {
        key: "tla.water_tribe_captain",
        scryfall_id: "0a0cdf97-1927-47c6-8ef1-29969e3567ee",
        printed: PrintedCharacteristics {
            name: "Water Tribe Captain".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into(), "Ally".into()],
            power: Some(3),
            toughness: Some(3),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate {
                        card_type: Some(CardType::Creature),
                        ..Default::default()
                    }),
                    Modification::pump(1, 1),
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn water_tribe_rallier() -> CardDefinition {
    let text_box = "Waterbend {5}: Look at the top four cards of your library. You may reveal a creature card with power 3 or less from among them and put it into your hand. Put the rest on the bottom of your library in a random order. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}.)";

    CardDefinition {
        key: "tla.water_tribe_rallier",
        scryfall_id: "4e744b6c-1c2f-451a-818a-5ee7785b5213",
        printed: PrintedCharacteristics {
            name: "Water Tribe Rallier".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(2),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}"),
                waterbend: true,
                effects: vec![Effect::LookAndSelect {
                    max_mana_value: None,
                    to_battlefield: false,
                    random_order: true,
                    reveal: true,
                    look: EffectValue::Fixed(4),
                    min_select: 0,
                    max_select: 1,
                    predicate: CardPredicate {
                        card_type: Some(CardType::Creature),
                        max_power: Some(3),
                        ..Default::default()
                    },
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn waterbender_ascension() -> CardDefinition {
    let text_box = "Whenever a creature you control deals combat damage to a player, put a quest counter on this enchantment. Then if it has four or more quest counters on it, draw a card.\nWaterbend {4}: Target creature can't be blocked this turn. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}.)";

    CardDefinition {
        key: "tla.waterbender_ascension",
        scryfall_id: "3f57e0f9-e232-489c-b991-d0d23f75d8dd",
        printed: PrintedCharacteristics {
            name: "Waterbender Ascension".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::you_control(CardPredicate::creature()),
                    to: Some(Actor::AnyPlayer),
                    per: Per::Object,
                },
                intervening_if: None,
                effects: vec![
                    Effect::put_counters(ObjectSelector::This, CounterKind::Quest, 1),
                    Effect::If {
                        condition: Condition::at_least(
                            ObjectSelector::This.property(
                                ObjectProperty::Counters(CounterKind::Quest),
                                Aggregate::Sum,
                            ),
                            4,
                        ),
                        then: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                        otherwise: vec![],
                    },
                ],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}"),
                waterbend: true,
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::Creature),
                    Modification::CantBeBlocked,
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn waterbending_lesson() -> CardDefinition {
    let text_box = "Draw three cards. Then discard a card unless you waterbend {2}. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}.)";

    CardDefinition {
        key: "tla.waterbending_lesson",
        scryfall_id: "4f81e3b5-a0a9-4764-8c2d-b499ce1740b4",
        printed: PrintedCharacteristics {
            name: "Waterbending Lesson".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![
                Effect::draw_cards(EffectValue::Fixed(3)),
                Effect::OptionalPayment {
                    cost: PaymentCost::waterbend(2),
                    if_paid: vec![],
                    if_declined: vec![Effect::discard()],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn waterbending_scroll() -> CardDefinition {
    let text_box = "{6}, {T}: Draw a card. This ability costs {1} less to activate for each Island you control.";

    CardDefinition {
        key: "tla.waterbending_scroll",
        scryfall_id: "50d0be73-a2c8-44a0-9178-9949f342f6f9",
        printed: PrintedCharacteristics {
            name: "Waterbending Scroll".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Artifact]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                cost_reduction_per: Some(CardPredicate {
                    subtype: Some("Island".into()),
                    ..Default::default()
                }),
                costs: vec![PaymentCost::source(How::Tapped)],
                mana_cost: ManaCost::parse("{6}"),
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn watery_grasp() -> CardDefinition {
    let text_box = "Enchant creature\nEnchanted creature doesn't untap during its controller's untap step.\nWaterbend {5}: Enchanted creature's owner shuffles it into their library. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}.)";

    CardDefinition {
        key: "tla.watery_grasp",
        scryfall_id: "26bcff57-428e-4f30-a153-a778fbfc437d",
        printed: PrintedCharacteristics {
            name: "Watery Grasp".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}"),
                waterbend: true,
                effects: vec![Effect::move_to(ObjectSelector::Attached, ZoneType::Library)],
                ..Default::default()
            }],
            spell_effects: vec![Effect::enchant(TargetSpec::Creature)],
            targeting: vec![TargetRequirement::one(TargetSpec::Creature)],
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::Attached,
                kind: Restriction::DoesntUntap,
                unless: None,
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn white_lotus_hideout() -> CardDefinition {
    let text_box = "{T}: Add {C}.\n{T}: Add one mana of any color. Spend this mana only to cast a Lesson or Shrine spell.\n{1}, {T}: Add one mana of any color.";

    CardDefinition {
        key: "tla.white_lotus_hideout",
        scryfall_id: "24d1e22c-0d99-4ed5-94f0-fd055fd8e2be",
        printed: PrintedCharacteristics {
            name: "White Lotus Hideout".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("1"),
            }],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![one_mana_of_any_color(Some(ManaRestriction::spell([
                        "Lesson", "Shrine",
                    ])))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    mana_cost: ManaCost::parse("{1}"),
                    effects: vec![one_mana_of_any_color(None)],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn white_lotus_reinforcements() -> CardDefinition {
    let text_box = "Vigilance\nOther Allies you control get +1/+1.";

    CardDefinition {
        key: "tla.white_lotus_reinforcements",
        scryfall_id: "4c7e3e2f-d7ac-4d40-ab84-cb7efe06a316",
        printed: PrintedCharacteristics {
            name: "White Lotus Reinforcements".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into(), "Ally".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            statics: vec![StaticAbility::continuous(
                StaticScope::OtherYouControl(CardPredicate {
                    subtype: Some("Ally".into()),
                    ..Default::default()
                }),
                None,
                vec![Modification::pump(1, 1)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn white_lotus_tile() -> CardDefinition {
    let text_box = "This artifact enters tapped.\n{T}: Add X mana of any one color, where X is the greatest number of creatures you control that have a creature type in common.";

    CardDefinition {
        key: "tla.white_lotus_tile",
        scryfall_id: "1d70f9ec-fdc1-4219-b89b-c030d712c1fc",
        printed: PrintedCharacteristics {
            name: "White Lotus Tile".into(),
            mana_cost: Some(ManaCost::parse("{4}")),
            types: CardTypes::new([CardType::Artifact]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::AddOneColorManaValue {
                    chosen_color: false,
                    creature_purposes: vec![],
                    amount: ObjectSelector::each_you_control(CardPredicate::default()).property(
                        ObjectProperty::Subtypes(SubtypeCategory::Creature),
                        Aggregate::MostCommon,
                    ),
                }],
                ..Default::default()
            }],
            replacement_effects: vec![ReplacementEffect::EntersTapped],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wolfbat() -> CardDefinition {
    let text_box = "Flying\nWhenever you draw your second card each turn, you may pay {B}. If you do, return this card from your graveyard to the battlefield with a finality counter on it. (If a creature with a finality counter on it would die, exile it instead.)";

    CardDefinition {
        key: "tla.wolfbat",
        scryfall_id: "2ae83b4e-e5a4-4c98-8d16-eef3c71b8ff2",
        printed: PrintedCharacteristics {
            name: "Wolfbat".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Wolf".into(), "Bat".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::InGraveyard {
                    condition: Box::new(TriggerCondition::Draws {
                        who: Actor::You,
                        nth: Some(2),
                    }),
                },
                intervening_if: None,
                effects: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::parse("{B}")),
                    if_paid: vec![Effect::Move {
                        unrevealed: false,
                        face_down: false,
                        library_end: None,
                        what: ObjectSelector::This,
                        to: ZoneType::Battlefield,
                        tapped: false,
                        transformed: false,
                        under: None,
                        with_counter: Some(CounterKind::Finality.into()),
                        linked: None,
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

fn yip_yip() -> CardDefinition {
    let text_box = "Target creature you control gets +2/+2 until end of turn. If that creature is an Ally, it also gains flying until end of turn.";

    CardDefinition {
        key: "tla.yip_yip",
        scryfall_id: "43f4b10e-165b-4100-82f3-728e1b0c78ed",
        printed: PrintedCharacteristics {
            name: "Yip Yip!".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![
                Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::CreatureYouControl),
                    Modification::pump(2, 2),
                ),
                Effect::If {
                    condition: Condition::TargetMatches(CardPredicate {
                        subtype: Some("Ally".into()),
                        ..Default::default()
                    }),
                    then: vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::CreatureYouControl),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                    )],
                    otherwise: vec![],
                },
            ],
            targeting: vec![TargetRequirement::one(TargetSpec::CreatureYouControl)],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn yue_the_moon_spirit() -> CardDefinition {
    let text_box = "Flying, vigilance\nWaterbend {5}, {T}: You may cast a noncreature spell from your hand without paying its mana cost. (While paying a waterbend cost, you can tap your artifacts and creatures to help. Each one pays for {1}.)";

    CardDefinition {
        key: "tla.yue_the_moon_spirit",
        scryfall_id: "ecdac50f-c639-43fc-a03e-d488fac96ae2",
        printed: PrintedCharacteristics {
            name: "Yue, the Moon Spirit".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Spirit".into(), "Ally".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                mana_cost: ManaCost::parse("{5}"),
                waterbend: true,
                effects: vec![Effect::MayCast(CastWindow {
                    predicate: CardPredicate {
                        none_of: vec![
                            CardPredicate::card_type(CardType::Creature),
                            CardPredicate::card_type(CardType::Land),
                        ],
                        ..Default::default()
                    },
                    ..CastWindow::new(CastFrom::Hand).free()
                })],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn yuyan_archers() -> CardDefinition {
    let text_box =
        "Reach\nWhen this creature enters, you may discard a card. If you do, draw a card.";

    CardDefinition {
        key: "tla.yuyan_archers",
        scryfall_id: "99244462-a996-4a5b-91fb-947045647d6d",
        printed: PrintedCharacteristics {
            name: "Yuyan Archers".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Archer".into()],
            power: Some(3),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Reach]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                effects: vec![Effect::discard_draw(1, 1)],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn zhao_ruthless_admiral() -> CardDefinition {
    let text_box = "Firebending 2 (Whenever this creature attacks, add {R}{R}. This mana lasts until end of combat.)\nWhenever you sacrifice another permanent, creatures you control get +1/+0 until end of turn.";

    CardDefinition {
        key: "tla.zhao_ruthless_admiral",
        scryfall_id: "3fd48a57-b0bb-4177-a0f3-bd317a179cbe",
        printed: PrintedCharacteristics {
            name: "Zhao, Ruthless Admiral".into(),
            mana_cost: Some(ManaCost::parse("{2}{B/R}{B/R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(3),
            toughness: Some(4),
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    effects: vec![Effect::AddMana {
                        mana: Mana::parse("RR"),
                        amount: EffectValue::Fixed(1),
                        until_end_of_combat: true,
                    }],
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::Sacrificed {
                        subject: TriggerSubject::another_you_control(CardPredicate::default()),
                    },
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::each_you_control(CardPredicate::creature()),
                        Modification::pump(1, 0),
                    )],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn zhao_the_moon_slayer() -> CardDefinition {
    let text_box = "Menace\nNonbasic lands enter tapped.\n{7}: Put a conqueror counter on Zhao.\nAs long as Zhao has a conqueror counter on him, nonbasic lands are Mountains. (They lose all other land types and abilities and have \"{T}: Add {R}.\")";
    let nonbasic_land = || CardPredicate::nonbasic_land();

    CardDefinition {
        key: "tla.zhao_the_moon_slayer",
        scryfall_id: "f1015bf5-de98-41f3-b6b1-ed95f7465944",
        printed: PrintedCharacteristics {
            name: "Zhao, the Moon Slayer".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Menace]),
            statics: vec![
                StaticAbility::EntersTapped(nonbasic_land()),
                StaticAbility::SetsLandType(StaticLandType {
                    predicate: nonbasic_land(),
                    subtype: "Mountain".into(),
                    condition: Condition::at_least(
                        ObjectSelector::This.property(
                            ObjectProperty::Counters(CounterKind::Conqueror),
                            Aggregate::Sum,
                        ),
                        1,
                    ),
                }),
            ],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{7}"),
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::Conqueror,
                    1,
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn zuko_conflicted() -> CardDefinition {
    let text_box = "At the beginning of your first main phase, choose one that hasn't been chosen and you lose 2 life —\n• Draw a card.\n• Put a +1/+1 counter on Zuko.\n• Add {R}.\n• Exile Zuko, then return him to the battlefield under an opponent's control.";
    let mode = |effects: Vec<Effect>| {
        let mut mode = vec![Effect::LoseLife {
            player: PlayerSelector::You,
            amount: EffectValue::Fixed(2),
        }];
        mode.extend(effects);
        mode
    };

    CardDefinition {
        key: "tla.zuko_conflicted",
        scryfall_id: "9d555cab-ec86-4f27-bca2-7d01f79c3f46",
        printed: PrintedCharacteristics {
            name: "Zuko, Conflicted".into(),
            mana_cost: Some(ManaCost::parse("{B}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Rogue".into()],
            power: Some(2),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::FirstMain, Actor::You),
                intervening_if: None,
                effects: vec![Effect::TriggerModes {
                    min: 0,
                    up_to: None,
                    unchosen: true,
                    modes: vec![
                        mode(vec![Effect::draw_cards(EffectValue::Fixed(1))]),
                        mode(vec![Effect::put_counters(
                            ObjectSelector::This,
                            CounterKind::PlusOnePlusOne,
                            1,
                        )]),
                        mode(vec![Effect::add_mana(Mana::parse("R"))]),
                        mode(vec![
                            Effect::exile(ObjectSelector::This),
                            Effect::Move {
                                unrevealed: false,
                                face_down: false,
                                library_end: None,
                                what: ObjectSelector::Moved,
                                to: ZoneType::Battlefield,
                                tapped: false,
                                transformed: false,
                                under: Some(PlayerSelector::EachOpponent),
                                with_counter: None,
                                linked: None,
                            },
                        ]),
                    ],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn zuko_exiled_prince() -> CardDefinition {
    let text_box = "Firebending 3 (Whenever this creature attacks, add {R}{R}{R}. This mana lasts until end of combat.)\n{3}: Exile the top card of your library. You may play that card this turn.";

    CardDefinition {
        key: "tla.zuko_exiled_prince",
        scryfall_id: "6a73b372-9c0e-4a85-89d2-440163330687",
        printed: PrintedCharacteristics {
            name: "Zuko, Exiled Prince".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Noble".into()],
            power: Some(4),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                effects: vec![Effect::AddMana {
                    mana: Mana::parse("RRR"),
                    amount: EffectValue::Fixed(1),
                    until_end_of_combat: true,
                }],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}"),
                effects: Effect::exile_top_to_play(1, PlayWindow::ThisTurn),
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn zuko_s_conviction() -> CardDefinition {
    let text_box = "Kicker {4} (You may pay an additional {4} as you cast this spell.)\nReturn target creature card from your graveyard to your hand. If this spell was kicked, instead put that card onto the battlefield tapped.";

    CardDefinition {
        key: "tla.zuko_s_conviction",
        scryfall_id: "ad8933d6-cdc7-4d60-a78e-b43ffecfb136",
        printed: PrintedCharacteristics {
            name: "Zuko's Conviction".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::If {
                condition: Condition::Kicked,
                then: vec![Effect::put_onto_battlefield(
                    ObjectSelector::Target(TargetSpec::GraveyardCardYouOwn {
                        predicate: CardPredicate {
                            card_type: Some(CardType::Creature),
                            ..Default::default()
                        },
                    }),
                    true,
                )],
                otherwise: vec![Effect::return_to_hand(ObjectSelector::Target(
                    TargetSpec::GraveyardCardYouOwn {
                        predicate: CardPredicate {
                            card_type: Some(CardType::Creature),
                            ..Default::default()
                        },
                    },
                ))],
            }],
            targeting: vec![TargetRequirement::one(TargetSpec::GraveyardCardYouOwn {
                predicate: CardPredicate {
                    card_type: Some(CardType::Creature),
                    ..Default::default()
                },
            })],
            additional_costs: vec![AdditionalCost::Kicker(ManaCost::parse("{4}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn zuko_s_exile() -> CardDefinition {
    let text_box = "Exile target artifact, creature, or enchantment. Its controller creates a Clue token. (It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")";

    CardDefinition {
        key: "tla.zuko_s_exile",
        scryfall_id: "9090b055-3406-4fed-a8c6-3f6353a9600e",
        printed: PrintedCharacteristics {
            name: "Zuko's Exile".into(),
            mana_cost: Some(ManaCost::parse("{5}")),
            types: CardTypes::new([CardType::Instant]),
            subtypes: vec!["Lesson".into()],
            spell_effects: vec![
                Effect::exile(ObjectSelector::Target(TargetSpec::Permanent {
                    predicate: CardPredicate {
                        card_types_any: vec![
                            CardType::Artifact,
                            CardType::Creature,
                            CardType::Enchantment,
                        ],
                        ..Default::default()
                    },
                })),
                Effect::ForPlayer {
                    player: PlayerSelector::TargetController,
                    effects: vec![Effect::create_tokens("token.clue", 1)],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

// ---- Mana constructors ----

/// The colored slots of `Mana::mana`, in WUBRG order; slot 5 is colorless.
const COLOR_SLOTS: std::ops::Range<usize> = 0..5;

/// Mana of `amounts` by slot, restricted to `spend` when set (CR 106.6).
fn mana_of(amounts: [u8; 6], spend: Option<&ManaRestriction>) -> Mana {
    match spend {
        Some(spend) => Mana::restricted_to(spend.clone(), amounts),
        None => Mana {
            mana: amounts,
            ..Mana::default()
        },
    }
}

/// "Add one mana of any color": one mode per color, W through G.
fn one_mana_of_any_color(spend: Option<ManaRestriction>) -> Effect {
    Effect::mana_choice(COLOR_SLOTS.map(|slot| {
        let mut amounts = [0; 6];
        amounts[slot] = 1;
        mana_of(amounts, spend.as_ref())
    }))
}

/// "Add two mana in any combination of colors": one mode per unordered pair
/// (WW, WU, ..., GG), each restricted to `spend`.
fn two_mana_in_any_combination(spend: ManaRestriction) -> Effect {
    Effect::mana_choice(COLOR_SLOTS.flat_map(|first| {
        let spend = spend.clone();
        (first..COLOR_SLOTS.end).map(move |second| {
            let mut amounts = [0; 6];
            amounts[first] += 1;
            amounts[second] += 1;
            mana_of(amounts, Some(&spend))
        })
    }))
}
