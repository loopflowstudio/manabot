//! Aetherdrift cards expressed in the shared execution and replacement rules.
use managym_state::ability::{AttackSize, AttackedKind, Except, ObjectClause, Whose};
use managym_state::card::Keyword as Kw;
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, CompareOp, Condition, DelayedEvent, DelayedExpiry,
        DelayedFrequency, Effect, EffectValue, ObjectProperty, ObjectSelector, PaymentCost, Per,
        PlayerQuantity, PlayerSelector, TargetRequirement, TargetSpec, TriggerCondition,
        TriggerSubject, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, ActivationZone, AdditionalCost,
        CardDefinition, CardType, CardTypes, CombatRule, EntryChoiceKind, EntryScope, EntryUnless,
        Keyword, Keywords, PrintedCharacteristics, ReplacementEffect, Restriction, SacrificeCost,
        StaticAbility, StaticRestriction, StaticScope,
    },
    cost_modification::{ActivatedKind, CastOrigin, CostModification, CostSubject, CostTarget},
    effect::{EffectDuration, Modification},
    mana::{Mana, ManaCost, ManaRestriction, SpendPredicate},
    payment::How,
    permanent::CounterKind,
    permission::{PlayDuration, PlayScope, PlayTerms, StaticPlay},
    predicate::{CardPredicate, CounterPresence},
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
        pit_automaton(),
        molt_tender(),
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
        aatchik_emerald_radian(),
        bestow_greatness(),
        bounce_off(),
        caelorna_coral_tyrant(),
        collision_course(),
        crash_and_burn(),
        daring_mechanic(),
        engine_rat(),
        fang_guardian(),
        fuel_the_flames(),
        haunt_the_network(),
        jibbirik_omnivore(),
        kalakscion_hunger_tyrant(),
        lightshield_parry(),
        locust_spray(),
        lotusguard_disciple(),
        maximum_overdrive(),
        migrating_ketradon(),
        nimble_thopterist(),
        pactdoll_terror(),
        pedal_to_the_metal(),
        plow_through(),
        risky_shortcut(),
        road_rage(),
        shefet_archfiend(),
        skycrash(),
        spectral_interference(),
        spin_out(),
        sundial_dawn_tyrant(),
        syphon_fuel(),
        terrian_world_tyrant(),
        ticket_tortoise(),
        tyrox_saurid_tyrant(),
        unstoppable_plan(),
        veteran_beastrider(),
        endrider_catalyzer(),
        glitch_ghost_surveyor(),
        goblin_surveyor(),
        loxodon_surveyor(),
        mutant_surveyor(),
        burnout_bashtronaut(),
        nesting_bot(),
        embalmed_ascendant(),
        swiftwing_assailant(),
        pride_of_the_road(),
        amonkhet_raceway(),
        avishkar_raceway(),
        aether_syphon(),
        gas_guzzler(),
        kickoff_celebrations(),
        hour_of_victory(),
        gastal_raider(),
        endrider_spikespitter(),
        hazoret_godseeker(),
        howlsquad_heavy(),
        momentum_breaker(),
        perilous_snare(),
        point_the_way(),
        zahur_glorys_past(),
        mendicant_core_guidelight(),
        outpace_oblivion(),
        samut_the_driving_force(),
        slick_imitator(),
        bleachbone_verge(),
        riverpyre_verge(),
        sunbillow_verge(),
        wastewood_verge(),
        willowrush_verge(),
        country_roads(),
        foul_roads(),
        reef_roads(),
        rocky_roads(),
        wild_roads(),
        night_market(),
        memory_guardian(),
        voyage_home(),
        voyager_quickwelder(),
        boommobile(),
        guidelight_optimizer(),
        redshift_rocketeer_chief(),
        veloheart_bike(),
        chitin_gravestalker(),
        rides_end(),
        roadside_blowout(),
        run_over(),
        stampeding_scurryfoot(),
        greasewrench_goblin(),
        draconautics_engineer(),
        autarch_mammoth(),
        deathless_pilot(),
        district_mascot(),
        hellish_sideswipe(),
        alacrian_armory(),
        cloudspire_skycycle(),
        kolodin_triumph_caster(),
        mu_yanling_wind_rider(),
        voyager_glidecar(),
        captain_howler_sea_scourge(),
        dune_drifter(),
        repurposing_bay(),
        spire_mechcycle(),
        broadside_barrage(),
        bulwark_ox(),
        lagorin_soul_of_alacria(),
        basri_tomorrows_champion(),
        radiant_lotus(),
        winter_cursed_rider(),
        back_on_track(),
        cloudspire_coordinator(),
        defend_the_rider(),
        dynamite_diver(),
        fearless_swashbuckler(),
        broodheart_engine(),
        wretched_doll(),
        aetherjacket(),
        greenbelt_guardian(),
        keen_buccaneer(),
        prowcatcher_specialist(),
        hazard_of_the_dunes(),
        pacesetter_paragon(),
        skystreak_engineer(),
        scrap_compactor(),
        marshals_pathcruiser(),
        rocketeer_boostbuggy(),
        mindspring_merfolk(),
        earthrumbler(),
        air_response_unit(),
        apocalypse_runner(),
        boosted_sloop(),
        broadcast_rambler(),
        burner_rocket(),
        clamorous_ironclad(),
        debris_beetle(),
        haunted_hellride(),
        hulldrifter(),
        ripclaw_wrangler(),
        roadside_assistance(),
        agonasaur_rex(),
        camera_launcher(),
        cryptcaller_chariot(),
        diversion_unit(),
        howlers_heavy(),
        rangers_aetherhive(),
        scrounging_skyray(),
        thunderhead_gunner(),
        adrenaline_jockey(),
        gastal_blockbuster(),
        riverchurn_monument(),
        sabotage_strategist(),
        sita_varma_masked_racer(),
        skybox_ferry(),
        skyseers_chariot(),
        spotcycle_scouter(),
        thopter_fabricator(),
        thundering_broodwagon(),
        brightfield_glider(),
        brightfield_mustang(),
        dracosaur_auxiliary(),
        gilded_ghoda(),
        gloryheath_lynx(),
        guardian_sunmare(),
        unswerving_sloth(),
        venomsac_lagac(),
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
            statics: vec![StaticAbility::controller_has(Modification::ReuseExhaustOnceEachTurn)],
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
    card(
        "dft.spikeshell_harrier",
        "8f1ece22-ca32-45bb-b5f4-480f9b366cb5",
        "Spikeshell Harrier",
        "{4}{U}",
        &[CardType::Artifact, CardType::Creature],
        &["Robot", "Turtle"],
        Some((4, 4)),
        "When this creature enters, return target creature or Vehicle an opponent controls to its owner's hand. If that opponent's speed is greater than each other player's speed, reduce that opponent's speed by 1. This effect can't reduce their speed below 1.",
        |printed| {
            printed.abilities = vec![Ability::enters(vec![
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
        },
    )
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
        nonmana_only: false,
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
                when_you_discard_cards(vec![Effect::deal_damage(
                    EffectValue::TriggeringAmount,
                    ObjectSelector::Players(PlayerSelector::EachOpponent),
                )]),
                when_you_cycle_this(vec![Effect::deal_damage(
                    1,
                    ObjectSelector::Players(PlayerSelector::EachOpponent),
                )]),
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

// ---------------------------------------------------------------------------
// Core composition: cards built entirely from shared mechanisms.
// ---------------------------------------------------------------------------

fn card(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    types: &[CardType],
    subtypes: &[&str],
    stats: Option<(i32, i32)>,
    text: &str,
    edit: impl FnOnce(&mut PrintedCharacteristics),
) -> CardDefinition {
    let mut printed = PrintedCharacteristics {
        name: name.into(),
        mana_cost: Some(ManaCost::parse(cost)),
        types: CardTypes::new(types.iter().copied()),
        subtypes: subtypes.iter().map(|s| s.to_string()).collect(),
        power: stats.map(|s| s.0),
        toughness: stats.map(|s| s.1),
        text_box: text.into(),
        ..Default::default()
    };
    edit(&mut printed);
    CardDefinition {
        key,
        scryfall_id,
        printed,
        ..Default::default()
    }
}

fn legend(mut card: CardDefinition) -> CardDefinition {
    card.printed.supertypes = vec!["Legendary".into()];
    card
}

fn creature_or_vehicle() -> CardPredicate {
    CardPredicate {
        any_of: vec![CardPredicate::creature(), CardPredicate::subtype("Vehicle")],
        ..Default::default()
    }
}

fn artifact() -> CardPredicate {
    CardPredicate::card_type(CardType::Artifact)
}

fn target_clause(spec: TargetSpec, effects: Vec<Effect>) -> Effect {
    Effect::TargetClause {
        requirement: TargetRequirement::one(spec),
        effects,
    }
}

fn keywords_until_end_of_turn(what: ObjectSelector, keywords: &[Kw]) -> Effect {
    Effect::until_end_of_turn(what, Modification::AddKeywords(Keywords::of(keywords)))
}

fn cycling(cost: &str) -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition::cycling(ManaCost::parse(cost))
}

fn vanilla(
    key: &'static str,
    id: &'static str,
    name: &str,
    cost: &str,
    types: &[CardType],
    subtypes: &[&str],
    stats: (i32, i32),
    legendary: bool,
) -> CardDefinition {
    let c = card(
        key,
        id,
        name,
        cost,
        types,
        subtypes,
        Some(stats),
        "",
        |_| {},
    );
    if legendary {
        legend(c)
    } else {
        c
    }
}

fn aatchik_emerald_radian() -> CardDefinition {
    let insect = || CardPredicate::subtype("Insect");
    legend(card(
        "dft.aatchik_emerald_radian",
        "fbdaa29b-85ff-4a06-b27e-fcdbdfd4a3fe",
        "Aatchik, Emerald Radian",
        "{3}{B}{B}{G}",
        &[CardType::Creature],
        &["Insect", "Druid"],
        Some((3, 3)),
        "When Aatchik enters, create a 1/1 green Insect creature token for each artifact and/or creature card in your graveyard.\nWhenever another Insect you control dies, put a +1/+1 counter on Aatchik. Each opponent loses 1 life.",
        |p| {
            p.abilities = vec![
                Ability::enters(vec![Effect::create_tokens(
                    "token.insect_1_1_g",
                    ObjectSelector::graveyard(
                        Actor::You,
                        CardPredicate {
                            any_of: vec![artifact(), CardPredicate::creature()],
                            ..Default::default()
                        },
                    )
                    .count(),
                )]),
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::dies(TriggerSubject::another_you_control(insect())),
                    program: vec![
                        Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                        Effect::LoseLife {
                            player: PlayerSelector::EachOpponent,
                            amount: 1.into(),
                        },
                    ]
                    .into(),
                },
            ];
        },
    ))
}

fn bestow_greatness() -> CardDefinition {
    card(
        "dft.bestow_greatness",
        "b6a5adee-3482-4c5b-9260-58efa8fec5ba",
        "Bestow Greatness",
        "{2}{G}",
        &[CardType::Instant],
        &[],
        None,
        "Target creature gets +4/+4 and gains trample until end of turn.",
        |p| {
            p.spell_effects = Effect::pump_and_grant_until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                4,
                4,
                Kw::Trample,
            );
        },
    )
}

fn bounce_off() -> CardDefinition {
    card(
        "dft.bounce_off",
        "7b3c8dda-2405-4879-8dd1-e790a833c42d",
        "Bounce Off",
        "{U}",
        &[CardType::Instant],
        &[],
        None,
        "Return target creature or Vehicle to its owner's hand.",
        |p| {
            p.spell_effects = vec![Effect::return_to_hand(ObjectSelector::Target(
                TargetSpec::permanent(creature_or_vehicle()),
            ))];
        },
    )
}

fn caelorna_coral_tyrant() -> CardDefinition {
    vanilla(
        "dft.caelorna_coral_tyrant",
        "e8654e38-4230-4094-b815-778bfb5d06f2",
        "Caelorna, Coral Tyrant",
        "{1}{U}",
        &[CardType::Creature],
        &["Octopus"],
        (0, 8),
        true,
    )
}

fn collision_course() -> CardDefinition {
    card(
        "dft.collision_course",
        "6b60da34-b622-42de-a249-79545bcbf30d",
        "Collision Course",
        "{1}{W}",
        &[CardType::Sorcery],
        &[],
        None,
        "Choose one —\n• Collision Course deals X damage to target creature, where X is the number of permanents you control that are creatures and/or Vehicles.\n• Destroy target artifact.",
        |p| {
            let creature = TargetSpec::creature();
            let artifact_spec = TargetSpec::permanent(artifact());
            p.spell_effects = vec![Effect::choose_one(vec![
                vec![target_clause(
                    creature.clone(),
                    vec![Effect::deal_damage(
                        ObjectSelector::each_you_control(creature_or_vehicle()).count(),
                        ObjectSelector::Target(creature),
                    )],
                )],
                vec![target_clause(
                    artifact_spec.clone(),
                    vec![Effect::destroy(ObjectSelector::Target(artifact_spec))],
                )],
            ])];
        },
    )
}

fn vehicle_spec() -> TargetSpec {
    TargetSpec::permanent(CardPredicate::subtype("Vehicle"))
}

fn crash_and_burn() -> CardDefinition {
    card(
        "dft.crash_and_burn",
        "339a41a1-b36f-4b81-b74c-220d279c0e26",
        "Crash and Burn",
        "{3}{R}",
        &[CardType::Instant],
        &[],
        None,
        "Choose one —\n• Destroy target Vehicle.\n• Crash and Burn deals 6 damage to target creature or planeswalker.",
        |p| {
            let victim = TargetSpec::permanent(CardPredicate::creature_or_planeswalker());
            p.spell_effects = vec![Effect::choose_one(vec![
                vec![target_clause(
                    vehicle_spec(),
                    vec![Effect::destroy(ObjectSelector::Target(vehicle_spec()))],
                )],
                vec![target_clause(
                    victim.clone(),
                    vec![Effect::deal_damage(6, ObjectSelector::Target(victim))],
                )],
            ])];
        },
    )
}

fn daring_mechanic() -> CardDefinition {
    card(
        "dft.daring_mechanic",
        "3382552c-2740-409a-83a1-80b60627beb8",
        "Daring Mechanic",
        "{2}{W}",
        &[CardType::Creature],
        &["Human", "Artificer"],
        Some((3, 3)),
        "{3}{W}: Put a +1/+1 counter on target Mount or Vehicle.",
        |p| {
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{W}"),
                effects: vec![Effect::put_counters(
                    ObjectSelector::Target(TargetSpec::permanent(mount_or_vehicle())),
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
                ..Default::default()
            }];
        },
    )
}

fn engine_rat() -> CardDefinition {
    card(
        "dft.engine_rat",
        "949d6137-98d3-4f46-ab1e-08d7492af307",
        "Engine Rat",
        "{B}",
        &[CardType::Creature],
        &["Zombie", "Rat"],
        Some((1, 1)),
        "Deathtouch\n{5}{B}: Each opponent loses 2 life.",
        |p| {
            p.keywords = Keywords::of(&[Kw::Deathtouch]);
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}{B}"),
                effects: vec![Effect::LoseLife {
                    player: PlayerSelector::EachOpponent,
                    amount: 2.into(),
                }],
                ..Default::default()
            }];
        },
    )
}

fn fang_guardian() -> CardDefinition {
    card(
        "dft.fang_guardian",
        "6db483a7-c9f0-449d-be97-77dbd6d3a27a",
        "Fang Guardian",
        "{3}{G}",
        &[CardType::Creature],
        &["Ape", "Druid"],
        Some((4, 2)),
        "Flash\nWhen this creature enters, another target creature or Vehicle you control gets +2/+2 until end of turn.",
        |p| {
            p.keywords = Keywords::of(&[Kw::Flash]);
            p.abilities = vec![Ability::enters(vec![Effect::another_target(
                TargetSpec::permanent_you_control(creature_or_vehicle()),
                |spec| {
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(spec),
                        Modification::pump(2, 2),
                    )]
                },
            )])];
        },
    )
}

fn fuel_the_flames() -> CardDefinition {
    card(
        "dft.fuel_the_flames",
        "624335fb-8a0b-4fa9-aefb-60ac641a7934",
        "Fuel the Flames",
        "{2}{R}",
        &[CardType::Instant],
        &[],
        None,
        "Fuel the Flames deals 2 damage to each creature.\nCycling {2} ({2}, Discard this card: Draw a card.)",
        |p| {
            p.spell_effects = vec![Effect::deal_damage(
                2,
                ObjectSelector::each(ObjectClause::creature()),
            )];
            p.activated_abilities = vec![cycling("{2}")];
        },
    )
}

fn haunt_the_network() -> CardDefinition {
    card(
        "dft.haunt_the_network",
        "478d236c-9778-435a-ac21-bd0017a17d5b",
        "Haunt the Network",
        "{3}{U}{B}",
        &[CardType::Sorcery],
        &[],
        None,
        "Choose target opponent. Create two 1/1 colorless Thopter artifact creature tokens with flying. Then the chosen player loses X life and you gain X life, where X is the number of artifacts you control.",
        |p| {
            let artifacts = || ObjectSelector::each_you_control(artifact()).count();
            let opponent = || PlayerSelector::Target(Box::new(TargetSpec::opponent()));
            p.spell_effects = vec![
                Effect::create_tokens("token.thopter_1_1_c_flying", 2),
                Effect::LoseLife {
                    player: opponent(),
                    amount: artifacts(),
                },
                Effect::gain_life(artifacts()),
            ];
        },
    )
}

fn jibbirik_omnivore() -> CardDefinition {
    vanilla(
        "dft.jibbirik_omnivore",
        "68a0569b-65c8-49ce-91ac-e639b8faf939",
        "Jibbirik Omnivore",
        "{1}{G}",
        &[CardType::Creature],
        &["Beast"],
        (3, 2),
        false,
    )
}

fn kalakscion_hunger_tyrant() -> CardDefinition {
    vanilla(
        "dft.kalakscion_hunger_tyrant",
        "1214fc6d-ae47-418d-88cc-58633ec2ac7a",
        "Kalakscion, Hunger Tyrant",
        "{1}{B}{B}",
        &[CardType::Creature],
        &["Crocodile"],
        (7, 2),
        true,
    )
}

fn lightshield_parry() -> CardDefinition {
    card(
        "dft.lightshield_parry",
        "dcf6a0e7-1fd4-425f-b634-c93236daea35",
        "Lightshield Parry",
        "{W}",
        &[CardType::Instant],
        &[],
        None,
        "Target creature gets +2/+2 until end of turn.\nCycling {2} ({2}, Discard this card: Draw a card.)",
        |p| {
            p.spell_effects = vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                Modification::pump(2, 2),
            )];
            p.activated_abilities = vec![cycling("{2}")];
        },
    )
}

fn locust_spray() -> CardDefinition {
    card(
        "dft.locust_spray",
        "54b3a547-6f74-4cb4-ad98-7e1b75f1a120",
        "Locust Spray",
        "{B}",
        &[CardType::Instant],
        &[],
        None,
        "Target creature gets -1/-1 until end of turn.\nCycling {B} ({B}, Discard this card: Draw a card.)",
        |p| {
            p.spell_effects = vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                Modification::pump(-1, -1),
            )];
            p.activated_abilities = vec![cycling("{B}")];
        },
    )
}

fn lotusguard_disciple() -> CardDefinition {
    card(
        "dft.lotusguard_disciple",
        "80645651-3804-481f-8f8f-ade762a011e1",
        "Lotusguard Disciple",
        "{2}{W}",
        &[CardType::Creature],
        &["Bird", "Cleric"],
        Some((2, 2)),
        "Flying\nWhen this creature enters, target creature or Vehicle gains lifelink and indestructible until end of turn.",
        |p| {
            p.keywords = Keywords::of(&[Kw::Flying]);
            p.abilities = vec![Ability::enters(vec![keywords_until_end_of_turn(
                ObjectSelector::Target(TargetSpec::permanent(creature_or_vehicle())),
                &[Kw::Lifelink, Kw::Indestructible],
            )])];
        },
    )
}

fn maximum_overdrive() -> CardDefinition {
    card(
        "dft.maximum_overdrive",
        "5f6e5bb2-cfe9-48e5-86f9-e21f3d328327",
        "Maximum Overdrive",
        "{1}{B}",
        &[CardType::Instant],
        &[],
        None,
        "Put a +1/+1 counter on target creature. It gains deathtouch and indestructible until end of turn.",
        |p| {
            let creature = || ObjectSelector::Target(TargetSpec::creature());
            p.spell_effects = vec![
                Effect::put_counters(creature(), CounterKind::PlusOnePlusOne, 1),
                keywords_until_end_of_turn(creature(), &[Kw::Deathtouch, Kw::Indestructible]),
            ];
        },
    )
}

fn migrating_ketradon() -> CardDefinition {
    card(
        "dft.migrating_ketradon",
        "a9ba2219-8184-4141-8708-845cb0957299",
        "Migrating Ketradon",
        "{4}{G}{G}",
        &[CardType::Creature],
        &["Dinosaur"],
        Some((6, 6)),
        "Reach\nWhen this creature enters, you gain 4 life.\nCycling {2} ({2}, Discard this card: Draw a card.)",
        |p| {
            p.keywords = Keywords::of(&[Kw::Reach]);
            p.abilities = vec![Ability::enters(vec![Effect::gain_life(4)])];
            p.activated_abilities = vec![cycling("{2}")];
        },
    )
}

fn nimble_thopterist() -> CardDefinition {
    card(
        "dft.nimble_thopterist",
        "47717312-f6c6-4e86-ba6a-a30698962430",
        "Nimble Thopterist",
        "{3}{U}",
        &[CardType::Creature],
        &["Vedalken", "Artificer"],
        Some((3, 2)),
        "When this creature enters, create a 1/1 colorless Thopter artifact creature token with flying.",
        |p| {
            p.abilities = vec![Ability::enters(vec![Effect::create_tokens(
                "token.thopter_1_1_c_flying",
                1,
            )])];
        },
    )
}

fn pactdoll_terror() -> CardDefinition {
    card(
        "dft.pactdoll_terror",
        "70226354-47b7-4f9d-a5a8-559d17f07720",
        "Pactdoll Terror",
        "{3}{B}",
        &[CardType::Artifact, CardType::Creature],
        &["Toy"],
        Some((3, 4)),
        "Whenever this creature or another artifact you control enters, each opponent loses 1 life and you gain 1 life.",
        |p| {
            p.abilities = vec![Ability::when_enters(
                TriggerSubject::ThisOr(Box::new(TriggerSubject::another_you_control(artifact()))),
                vec![Effect::DrainLife { amount: 1.into() }],
            )];
        },
    )
}

fn pedal_to_the_metal() -> CardDefinition {
    card(
        "dft.pedal_to_the_metal",
        "75d07295-78b7-4f90-82c7-e7a639db9993",
        "Pedal to the Metal",
        "{X}{R}",
        &[CardType::Instant],
        &[],
        None,
        "Target creature gets +X/+0 and gains first strike until end of turn.",
        |p| {
            let creature = || ObjectSelector::Target(TargetSpec::creature());
            p.spell_effects = vec![
                Effect::until_end_of_turn(
                    creature(),
                    Modification::ModifyPt {
                        power: EffectValue::X,
                        toughness: 0.into(),
                    },
                ),
                keywords_until_end_of_turn(creature(), &[Kw::FirstStrike]),
            ];
        },
    )
}

fn plow_through() -> CardDefinition {
    card(
        "dft.plow_through",
        "a311d4b3-ab2a-43c2-8480-6c5daac41178",
        "Plow Through",
        "{G}",
        &[CardType::Sorcery],
        &[],
        None,
        "Choose one —\n• Target creature you control fights target creature an opponent controls. (Each deals damage equal to its power to the other.)\n• Destroy target Vehicle.",
        |p| {
            p.spell_effects = vec![Effect::choose_one(vec![
                vec![
                    target_clause(TargetSpec::creature_you_control(), vec![]),
                    target_clause(
                        TargetSpec::creature_opponent_controls(),
                        vec![Effect::fight_last_target()],
                    ),
                ],
                vec![target_clause(
                    vehicle_spec(),
                    vec![Effect::destroy(ObjectSelector::Target(vehicle_spec()))],
                )],
            ])];
        },
    )
}

fn risky_shortcut() -> CardDefinition {
    card(
        "dft.risky_shortcut",
        "c80aa587-4445-43d7-abc0-654d94ff4cda",
        "Risky Shortcut",
        "{2}{B}",
        &[CardType::Sorcery],
        &[],
        None,
        "Draw two cards. Each player loses 2 life.",
        |p| {
            p.spell_effects = vec![
                Effect::draw_cards(2.into()),
                Effect::LoseLife {
                    player: PlayerSelector::EachPlayer,
                    amount: 2.into(),
                },
            ];
        },
    )
}

fn road_rage() -> CardDefinition {
    card(
        "dft.road_rage",
        "fca022de-0c7b-48ea-b3b5-af28987a5070",
        "Road Rage",
        "{R}",
        &[CardType::Instant],
        &[],
        None,
        "Road Rage deals X damage to target creature or planeswalker, where X is 2 plus the number of Mounts and Vehicles you control.",
        |p| {
            let victim = TargetSpec::permanent(CardPredicate::creature_or_planeswalker());
            p.spell_effects = vec![Effect::deal_damage(
                EffectValue::Fixed(2)
                    .plus(ObjectSelector::each_you_control(mount_or_vehicle()).count()),
                ObjectSelector::Target(victim),
            )];
        },
    )
}

fn shefet_archfiend() -> CardDefinition {
    card(
        "dft.shefet_archfiend",
        "079dc8d2-0de3-415e-8af8-b8dec669368a",
        "Shefet Archfiend",
        "{5}{B}{B}",
        &[CardType::Creature],
        &["Demon"],
        Some((5, 5)),
        "Flying\nWhen this creature enters, all other creatures get -2/-2 until end of turn.\nCycling {2} ({2}, Discard this card: Draw a card.)",
        |p| {
            p.keywords = Keywords::of(&[Kw::Flying]);
            p.abilities = vec![Ability::enters(vec![Effect::until_end_of_turn(
                ObjectSelector::Each {
                    clause: ObjectClause::creature(),
                    controller: None,
                    except: Some(Except::This),
                    max_mana_value: None,
                    exact_mana_value: None,
                },
                Modification::pump(-2, -2),
            )])];
            p.activated_abilities = vec![cycling("{2}")];
        },
    )
}

fn skycrash() -> CardDefinition {
    card(
        "dft.skycrash",
        "87e82be6-d2b4-4c95-8466-477e8c6832e9",
        "Skycrash",
        "{1}{R}",
        &[CardType::Instant],
        &[],
        None,
        "Destroy target artifact.\nCycling {R} ({R}, Discard this card: Draw a card.)",
        |p| {
            p.spell_effects = vec![Effect::destroy(ObjectSelector::Target(
                TargetSpec::permanent(artifact()),
            ))];
            p.activated_abilities = vec![cycling("{R}")];
        },
    )
}

fn spectral_interference() -> CardDefinition {
    card(
        "dft.spectral_interference",
        "860cb8af-a5f6-47e7-a34b-7b9f11ddc8c6",
        "Spectral Interference",
        "{1}{U}",
        &[CardType::Instant],
        &[],
        None,
        "Counter target artifact or creature spell unless its controller pays {4}.",
        |p| {
            p.spell_effects = vec![Effect::CounterUnlessPays {
                what: ObjectSelector::Target(TargetSpec::spell_matching(CardPredicate {
                    any_of: vec![artifact(), CardPredicate::creature()],
                    ..Default::default()
                })),
                x: None,
                cost: PaymentCost::Mana(ManaCost::parse("{4}")),
                exile_if: None,
            }];
        },
    )
}

fn spin_out() -> CardDefinition {
    card(
        "dft.spin_out",
        "be722ac5-e8c4-4180-aed0-7c28895afc0d",
        "Spin Out",
        "{1}{B}{B}",
        &[CardType::Instant],
        &[],
        None,
        "Destroy target creature or Vehicle.",
        |p| {
            p.spell_effects = vec![Effect::destroy(ObjectSelector::Target(
                TargetSpec::permanent(creature_or_vehicle()),
            ))];
        },
    )
}

fn sundial_dawn_tyrant() -> CardDefinition {
    vanilla(
        "dft.sundial_dawn_tyrant",
        "b2e5435c-52f3-42d7-bcee-5aa13afd6626",
        "Sundial, Dawn Tyrant",
        "{1}{W}",
        &[CardType::Artifact, CardType::Creature],
        &["Construct"],
        (3, 3),
        true,
    )
}

fn syphon_fuel() -> CardDefinition {
    card(
        "dft.syphon_fuel",
        "4af17ae0-1035-4cb2-8974-98b377bfaa48",
        "Syphon Fuel",
        "{4}{B}",
        &[CardType::Instant],
        &[],
        None,
        "Target creature gets -6/-6 until end of turn. You gain 2 life.",
        |p| {
            p.spell_effects = vec![
                Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature()),
                    Modification::pump(-6, -6),
                ),
                Effect::gain_life(2),
            ];
        },
    )
}

fn terrian_world_tyrant() -> CardDefinition {
    vanilla(
        "dft.terrian_world_tyrant",
        "b44255cf-5264-4ead-9de0-20cc0f7cac6f",
        "Terrian, World Tyrant",
        "{2}{G}{G}{G}",
        &[CardType::Creature],
        &["Dinosaur", "Ooze"],
        (9, 7),
        true,
    )
}

fn ticket_tortoise() -> CardDefinition {
    card(
        "dft.ticket_tortoise",
        "fa178ed7-8f3a-45f0-817d-5fbc7993b04a",
        "Ticket Tortoise",
        "{2}",
        &[CardType::Artifact, CardType::Creature],
        &["Turtle"],
        Some((3, 1)),
        "Defender\nWhen this creature enters, if an opponent controls more lands than you, you create a Treasure token. (It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")",
        |p| {
            p.keywords = Keywords::of(&[Kw::Defender]);
            p.abilities = vec![Ability::Triggered {
                intervening_if: Some(Condition::compare(
                    ObjectSelector::each(ObjectClause::permanent_opponent_controls(
                        CardPredicate::land(),
                    ))
                    .count(),
                    CompareOp::Gt,
                    ObjectSelector::each_you_control(CardPredicate::land()).count(),
                )),
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: Per::Object,
                },
                program: vec![Effect::create_tokens("token.treasure", 1)].into(),
            }];
        },
    )
}

fn tyrox_saurid_tyrant() -> CardDefinition {
    vanilla(
        "dft.tyrox_saurid_tyrant",
        "159dc5a8-5cba-4c20-8c07-28a3d86c8411",
        "Tyrox, Saurid Tyrant",
        "{1}{R}",
        &[CardType::Creature],
        &["Dinosaur", "Warrior"],
        (4, 1),
        true,
    )
}

fn unstoppable_plan() -> CardDefinition {
    card(
        "dft.unstoppable_plan",
        "aaeb5981-7e6a-4ffd-bb02-4757b2e92f08",
        "Unstoppable Plan",
        "{2}{U}",
        &[CardType::Enchantment],
        &[],
        None,
        "At the beginning of your end step, untap all nonland permanents you control.",
        |p| {
            p.abilities = vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                program: vec![Effect::untap(ObjectSelector::each_you_control(
                    CardPredicate::nonland(),
                ))]
                .into(),
            }];
        },
    )
}

fn veteran_beastrider() -> CardDefinition {
    card(
        "dft.veteran_beastrider",
        "cab38f35-b60c-464c-a0b5-9d5f2dc6de7f",
        "Veteran Beastrider",
        "{1}{G}{W}",
        &[CardType::Creature],
        &["Human", "Knight"],
        Some((3, 4)),
        "At the beginning of your end step, untap each creature you control.\n{2}{G}{W}: Creatures you control get +1/+1 until end of turn.",
        |p| {
            p.abilities = vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                program: vec![Effect::untap(ObjectSelector::each_you_control(
                    CardPredicate::creature(),
                ))]
                .into(),
            }];
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{G}{W}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate::creature()),
                    Modification::pump(1, 1),
                )],
                ..Default::default()
            }];
        },
    )
}

fn endrider_catalyzer() -> CardDefinition {
    with(
        engine_card(
            "dft.endrider_catalyzer",
            "55a5a67b-d969-4ba4-9dcc-32d0c2e5c04a",
            "Endrider Catalyzer",
            Some("{1}{R}"),
            &[CardType::Creature],
            &["Human", "Warrior"],
            Some((3, 1)),
            "{SYE}\nMax speed — {T}: Add {R}{R}.",
        ),
        |p| {
            p.statics = vec![max_speed(Modification::GrantActivated(Box::new(
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::add_mana(Mana::parse("RR"))],
                    ..Default::default()
                },
            )))];
        },
    )
}

/// "Max speed — {3}, Exile this card from your graveyard: Draw a card."
fn surveyor_graveyard_draw() -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        zone: ActivationZone::Graveyard,
        restrictions: ActivationRestrictions {
            condition: Some(Condition::HasMaxSpeed),
            ..Default::default()
        },
        costs: vec![PaymentCost::source(How::Exiled)],
        mana_cost: ManaCost::parse("{3}"),
        effects: vec![Effect::draw_cards(1.into())],
        ..Default::default()
    }
}

const SURVEYOR_DRAW: &str = "Max speed — {3}, Exile this card from your graveyard: Draw a card.";

fn surveyor(
    key: &'static str,
    id: &'static str,
    name: &str,
    cost: &str,
    subtypes: &[&str],
    stats: (i32, i32),
    keyword: Option<Keyword>,
    text: &str,
) -> CardDefinition {
    with(
        engine_card(
            key,
            id,
            name,
            Some(cost),
            &[CardType::Creature],
            subtypes,
            Some(stats),
            text,
        ),
        |p| {
            if let Some(k) = keyword {
                p.keywords = Keywords::of(&[k, Keyword::StartYourEngines]);
            }
            p.activated_abilities.push(surveyor_graveyard_draw());
        },
    )
}

fn glitch_ghost_surveyor() -> CardDefinition {
    surveyor(
        "dft.glitch_ghost_surveyor",
        "b9bb89b9-50dd-4b36-aa10-aba585e50246",
        "Glitch Ghost Surveyor",
        "{2}{U}",
        &["Spirit", "Scout"],
        (2, 2),
        Some(Keyword::Flying),
        &format!("Flying\n{{SYE}}\n{SURVEYOR_DRAW}"),
    )
}

fn goblin_surveyor() -> CardDefinition {
    surveyor(
        "dft.goblin_surveyor",
        "e1efffe9-00f8-4177-a9e6-4ad62887d32f",
        "Goblin Surveyor",
        "{2}{R}",
        &["Goblin", "Scout"],
        (3, 2),
        Some(Keyword::Trample),
        &format!("Trample\n{{SYE}}\n{SURVEYOR_DRAW}"),
    )
}

fn loxodon_surveyor() -> CardDefinition {
    surveyor(
        "dft.loxodon_surveyor",
        "cd1cecb1-6776-4495-be56-b7dde65453f1",
        "Loxodon Surveyor",
        "{2}{G}",
        &["Elephant", "Scout"],
        (3, 3),
        None,
        &format!("{{SYE}}\n{SURVEYOR_DRAW}"),
    )
}

fn mutant_surveyor() -> CardDefinition {
    let mut card = surveyor(
        "dft.mutant_surveyor",
        "7cec5105-3907-40d2-8e46-95acfaaaa0cc",
        "Mutant Surveyor",
        "{2}{B}",
        &["Mutant", "Scout"],
        (2, 3),
        None,
        &format!("{{SYE}}\n{{2}}: This creature gets +1/+1 until end of turn.\n{SURVEYOR_DRAW}"),
    );
    card.printed.activated_abilities.insert(
        0,
        ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("{2}"),
            effects: vec![Effect::until_end_of_turn(
                ObjectSelector::This,
                Modification::pump(1, 1),
            )],
            ..Default::default()
        },
    );
    card
}

fn burnout_bashtronaut() -> CardDefinition {
    with(
        engine_card(
            "dft.burnout_bashtronaut",
            "4db66e7b-cb7a-4d86-a563-d570946aeb0d",
            "Burnout Bashtronaut",
            Some("{R}"),
            &[CardType::Creature],
            &["Goblin", "Warrior"],
            Some((1, 1)),
            "Menace\n{SYE}\n{2}: This creature gets +1/+0 until end of turn.\nMax speed — This creature has double strike.",
        ),
        |p| {
            p.keywords = Keywords::of(&[Keyword::Menace, Keyword::StartYourEngines]);
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(1, 0),
                )],
                ..Default::default()
            }];
            p.statics = vec![max_speed(Modification::AddKeywords(Keywords::of(&[
                Keyword::DoubleStrike,
            ])))];
        },
    )
}

fn nesting_bot() -> CardDefinition {
    with(
        engine_card(
            "dft.nesting_bot",
            "7829c0ae-f72f-4195-ad43-775d7218565c",
            "Nesting Bot",
            Some("{W}"),
            &[CardType::Artifact, CardType::Creature],
            &["Robot"],
            Some((1, 1)),
            "{SYE}\nWhen this creature dies, create a 1/1 colorless Servo artifact creature token.\nMax speed — This creature gets +1/+0.",
        ),
        |p| {
            p.abilities = vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: None,
                program: vec![Effect::create_tokens("token.servo_1_1_c", 1)].into(),
            }];
            p.statics = vec![max_speed(Modification::pump(1, 0))];
        },
    )
}

fn embalmed_ascendant() -> CardDefinition {
    with(
        engine_card(
            "dft.embalmed_ascendant",
            "5cf181ae-daa7-42f9-b667-5e679d80cf34",
            "Embalmed Ascendant",
            Some("{1}{W}{B}"),
            &[CardType::Creature],
            &["Zombie"],
            Some((1, 2)),
            "{SYE}\nWhen this creature enters, create a 2/2 black Zombie creature token.\nMax speed — Whenever a creature you control dies, each opponent loses 1 life and you gain 1 life.",
        ),
        |p| {
            p.abilities = vec![Ability::enters(vec![Effect::create_tokens(
                "token.zombie_2_2_b",
                1,
            )])];
            p.statics = vec![max_speed(Modification::GrantTriggered(Box::new(
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::you_control(
                        CardPredicate::creature(),
                    )),
                    intervening_if: None,
                    program: vec![Effect::DrainLife { amount: 1.into() }].into(),
                },
            )))];
        },
    )
}

fn vehicle_or_creature() -> CardPredicate {
    CardPredicate {
        any_of: vec![CardPredicate::creature(), CardPredicate::subtype("Vehicle")],
        ..Default::default()
    }
}

fn swiftwing_assailant() -> CardDefinition {
    with(
        engine_card(
            "dft.swiftwing_assailant",
            "72db9bb9-d930-40e5-b144-01ebfd377996",
            "Swiftwing Assailant",
            Some("{3}{W}"),
            &[CardType::Creature],
            &["Bird", "Warrior"],
            Some((3, 3)),
            "Flying\n{SYE}\nMax speed — This creature gets +0/+1 and has vigilance.",
        ),
        |p| {
            p.keywords = Keywords::of(&[Keyword::Flying, Keyword::StartYourEngines]);
            p.statics = vec![
                max_speed(Modification::pump(0, 1)),
                max_speed(Modification::AddKeywords(Keywords::of(&[
                    Keyword::Vigilance,
                ]))),
            ];
        },
    )
}

fn pride_of_the_road() -> CardDefinition {
    with(
        engine_card(
            "dft.pride_of_the_road",
            "4172222f-d871-4354-9a02-7af0001d8956",
            "Pride of the Road",
            Some("{3}{W}"),
            &[CardType::Creature],
            &["Zombie", "Cat", "Warrior"],
            Some((2, 5)),
            "Vigilance\n{SYE}\nMax speed — At the beginning of combat on your turn, target creature or Vehicle you control gains double strike until end of turn.",
        ),
        |p| {
            p.keywords = Keywords::of(&[Keyword::Vigilance, Keyword::StartYourEngines]);
            p.statics = vec![max_speed(Modification::GrantTriggered(Box::new(
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                    intervening_if: None,
                    program: vec![keywords_until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::permanent_you_control(
                            vehicle_or_creature(),
                        )),
                        &[Kw::DoubleStrike],
                    )]
                    .into(),
                },
            )))];
        },
    )
}

fn raceway(
    key: &'static str,
    id: &'static str,
    name: &str,
    text: &str,
    grant: ActivatedAbilityDefinition,
) -> CardDefinition {
    with(
        engine_card(key, id, name, None, &[CardType::Land], &[], None, text),
        |p| {
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::add_mana(Mana::parse("C"))],
                ..Default::default()
            }];
            p.statics = vec![max_speed(Modification::GrantActivated(Box::new(grant)))];
        },
    )
}

fn amonkhet_raceway() -> CardDefinition {
    raceway(
        "dft.amonkhet_raceway",
        "4f312807-ea2a-4385-8774-4e23b4a5d4a6",
        "Amonkhet Raceway",
        "{SYE}\n{T}: Add {C}.\nMax speed — {T}: Target creature gains haste until end of turn.",
        ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Tapped)],
            effects: vec![keywords_until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                &[Kw::Haste],
            )],
            ..Default::default()
        },
    )
}

fn avishkar_raceway() -> CardDefinition {
    raceway(
        "dft.avishkar_raceway",
        "08a6b378-c7fa-4226-a310-4ee7e550b4d6",
        "Avishkar Raceway",
        "{SYE}\n{T}: Add {C}.\nMax speed — {3}, {T}, Discard a card: Draw a card.",
        ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Tapped), PaymentCost::Discard],
            mana_cost: ManaCost::parse("{3}"),
            effects: vec![Effect::draw_cards(1.into())],
            ..Default::default()
        },
    )
}

fn aether_syphon() -> CardDefinition {
    with(
        engine_card(
            "dft.aether_syphon",
            "d7033739-4cd8-4727-b9b5-099fb597006b",
            "Aether Syphon",
            Some("{1}{U}{U}"),
            &[CardType::Artifact],
            &[],
            None,
            "{SYE}\n{2}, {T}: Draw a card.\nMax speed — Whenever you draw a card, each opponent mills two cards.",
        ),
        |p| {
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                mana_cost: ManaCost::parse("{2}"),
                effects: vec![Effect::draw_cards(1.into())],
                ..Default::default()
            }];
            p.statics = vec![max_speed(Modification::GrantTriggered(Box::new(
                Ability::Triggered {
                    condition: TriggerCondition::Draws {
                        who: Actor::You,
                        nth: None,
                    },
                    intervening_if: None,
                    program: vec![Effect::MillCards {
                        player: PlayerSelector::EachOpponent,
                        count: 2.into(),
                    }]
                    .into(),
                },
            )))];
        },
    )
}

fn gas_guzzler() -> CardDefinition {
    with(
        engine_card(
            "dft.gas_guzzler",
            "4db3a28c-e4b4-4b18-8d56-e3842184d105",
            "Gas Guzzler",
            Some("{B}"),
            &[CardType::Creature],
            &["Vampire", "Rogue"],
            Some((2, 1)),
            "{SYE}\nThis creature enters tapped.\nMax speed — {B}, Sacrifice another creature or Vehicle: Draw a card.",
        ),
        |p| {
            p.replacement_effects = vec![ReplacementEffect::enters_tapped()];
            p.statics = vec![max_speed(Modification::GrantActivated(Box::new(
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{B}"),
                    costs: vec![PaymentCost::Sacrifice(managym_state::card::SacrificeCost {
                        predicate: vehicle_or_creature(),
                        another: true,
                        count: 1,
                        attached_to_source: false,
                    })],
                    effects: vec![Effect::draw_cards(1.into())],
                    ..Default::default()
                },
            )))];
        },
    )
}

fn kickoff_celebrations() -> CardDefinition {
    with(
        engine_card(
            "dft.kickoff_celebrations",
            "4e5590e1-0ac0-4bdd-815b-136bf24ced03",
            "Kickoff Celebrations",
            Some("{1}{R}"),
            &[CardType::Enchantment],
            &[],
            None,
            "{SYE}\nWhen this enchantment enters, you may discard a card. If you do, draw two cards.\nMax speed — Sacrifice this enchantment: Creatures and Vehicles you control gain haste until end of turn.",
        ),
        |p| {
            p.abilities = vec![Ability::enters(vec![Effect::may_discard(
                1,
                vec![Effect::draw_cards(2.into())],
            )])];
            p.statics = vec![max_speed(Modification::GrantActivated(Box::new(
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Sacrificed)],
                    effects: vec![keywords_until_end_of_turn(
                        ObjectSelector::each_you_control(vehicle_or_creature()),
                        &[Kw::Haste],
                    )],
                    ..Default::default()
                },
            )))];
        },
    )
}

fn hour_of_victory() -> CardDefinition {
    with(
        engine_card(
            "dft.hour_of_victory",
            "9192abc8-05a3-4e72-a634-fc5acbe97b26",
            "Hour of Victory",
            Some("{2}{B}"),
            &[CardType::Enchantment],
            &[],
            None,
            "{SYE}\nWhen this enchantment enters, create a 2/2 black Zombie creature token.\nMax speed — {1}{B}, Sacrifice this enchantment: Search your library for a card, put it into your hand, then shuffle. Activate only as a sorcery.",
        ),
        |p| {
            p.abilities = vec![Ability::enters(vec![Effect::create_tokens(
                "token.zombie_2_2_b",
                1,
            )])];
            p.statics = vec![max_speed(Modification::GrantActivated(Box::new(
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Sacrificed)],
                    mana_cost: ManaCost::parse("{1}{B}"),
                    restrictions: ActivationRestrictions {
                        sorcery_timing: true,
                        ..Default::default()
                    },
                    effects: vec![Effect::search_for_card(ZoneType::Hand)],
                    ..Default::default()
                },
            )))];
        },
    )
}

fn gastal_raider() -> CardDefinition {
    with(
        engine_card(
            "dft.gastal_raider",
            "6e4877b5-4ce5-466a-810f-6501f2a0f217",
            "Gastal Raider",
            Some("{2}{B}"),
            &[CardType::Creature],
            &["Vampire", "Rogue"],
            Some((2, 1)),
            "{SYE}\nWhen this creature enters, target opponent reveals their hand. You choose an instant or sorcery card from it. That player discards that card.\nMax speed — This creature gets +1/+1 and has menace.",
        ),
        |p| {
            p.abilities = vec![Ability::enters(vec![Effect::RevealHandDiscardChosen {
                player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                predicate: CardPredicate::instant_or_sorcery(),
                optional: false,
            }])];
            p.statics = vec![
                max_speed(Modification::pump(1, 1)),
                max_speed(Modification::AddKeywords(Keywords::of(&[Keyword::Menace]))),
            ];
        },
    )
}

fn endrider_spikespitter() -> CardDefinition {
    with(
        engine_card(
            "dft.endrider_spikespitter",
            "4e58cb18-f216-4248-8f0d-65b0263c5c28",
            "Endrider Spikespitter",
            Some("{3}{R}"),
            &[CardType::Creature],
            &["Human", "Mercenary"],
            Some((3, 4)),
            "Reach\n{SYE}\nMax speed — At the beginning of your upkeep, exile the top card of your library. You may play that card this turn.",
        ),
        |p| {
            p.keywords = Keywords::of(&[Keyword::Reach, Keyword::StartYourEngines]);
            p.statics = vec![max_speed(Modification::GrantTriggered(Box::new(
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                    intervening_if: None,
                    program: Effect::exile_top_to_play(1, PlayDuration::ThisTurn).into(),
                },
            )))];
        },
    )
}

fn hazoret_godseeker() -> CardDefinition {
    let small = || CardPredicate {
        max_power: Some(2),
        ..CardPredicate::creature()
    };
    with(
        engine_card(
            "dft.hazoret_godseeker",
            "e2f66043-0872-4334-a91f-0e9bbbdddf66",
            "Hazoret, Godseeker",
            Some("{1}{R}"),
            &[CardType::Creature],
            &["God"],
            Some((5, 3)),
            "Indestructible, haste\n{SYE}\n{1}, {T}: Target creature with power 2 or less can't be blocked this turn.\nHazoret can't attack or block unless you have max speed.",
        ),
        |p| {
            p.supertypes = vec!["Legendary".into()];
            p.keywords = Keywords::of(&[
                Keyword::Indestructible,
                Keyword::Haste,
                Keyword::StartYourEngines,
            ]);
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                mana_cost: ManaCost::parse("{1}"),
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::permanent(small())),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::permanent(small())),
                        Modification::Restriction(Restriction::CantBeBlocked),
                    )],
                }],
                ..Default::default()
            }];
            p.statics = vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::This,
                kind: Restriction::CantAttackOrBlock,
                unless: Some(Condition::HasMaxSpeed),
            })];
        },
    )
}

fn howlsquad_heavy() -> CardDefinition {
    let goblin = || CardPredicate::subtype("Goblin");
    with(
        engine_card(
            "dft.howlsquad_heavy",
            "df582f80-7b9a-4f71-95a9-70548ec7d2d7",
            "Howlsquad Heavy",
            Some("{2}{R}"),
            &[CardType::Creature],
            &["Goblin", "Mercenary"],
            Some((2, 3)),
            "{SYE}\nOther Goblins you control have haste.\nAt the beginning of combat on your turn, create a 1/1 red Goblin creature token. That token attacks this combat if able.\nMax speed — {T}: Add {R} for each Goblin you control.",
        ),
        |p| {
            p.keywords = Keywords::of(&[Keyword::StartYourEngines]);
            p.abilities = vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![
                    Effect::create_tokens("token.goblin_1_1_r", 1),
                    Effect::ApplyContinuous {
                        affected: ObjectSelector::CreatedThisWay,
                        modification: Modification::Restriction(Restriction::AttacksEachCombat),
                        duration: EffectDuration::EndOfCombat,
                    },
                ]
                .into(),
            }];
            p.statics = vec![
                StaticAbility::continuous(
                    StaticScope::other_you_control(goblin()),
                    None,
                    vec![Modification::AddKeywords(Keywords::of(&[Keyword::Haste]))],
                ),
                max_speed(Modification::GrantActivated(Box::new(
                    ActivatedAbilityDefinition {
                        costs: vec![PaymentCost::source(How::Tapped)],
                        effects: vec![Effect::AddMana {
                            mana: Mana::parse("R"),
                            amount: ObjectSelector::each_you_control(goblin()).count(),
                            until_end_of_combat: false,
                        }],
                        ..Default::default()
                    },
                ))),
            ];
        },
    )
}

fn momentum_breaker() -> CardDefinition {
    with(
        engine_card(
            "dft.momentum_breaker",
            "38513b53-384f-45e7-9905-80dd2c3c4918",
            "Momentum Breaker",
            Some("{1}{B}"),
            &[CardType::Enchantment],
            &[],
            None,
            "{SYE}\nWhen this enchantment enters, each opponent sacrifices a creature or Vehicle of their choice. Each opponent who can't discards a card.\n{2}, Sacrifice this enchantment: You gain life equal to your speed.",
        ),
        |p| {
            p.keywords = Keywords::of(&[Keyword::StartYourEngines]);
            p.abilities = vec![Ability::enters(vec![Effect::ForPlayer {
                player: PlayerSelector::EachOpponent,
                effects: vec![
                    Effect::sacrifice(vehicle_or_creature()),
                    Effect::If {
                        condition: Condition::Moved,
                        then: vec![],
                        otherwise: vec![Effect::discard()],
                    },
                ],
            }])];
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Sacrificed)],
                mana_cost: ManaCost::parse("{2}"),
                effects: vec![Effect::gain_life(EffectValue::player(
                    PlayerSelector::You,
                    PlayerQuantity::Speed,
                ))],
                ..Default::default()
            }];
        },
    )
}

fn perilous_snare() -> CardDefinition {
    let nonland = || TargetSpec::permanent_opponent_controls(CardPredicate::nonland());
    let mine = || TargetSpec::permanent_you_control(vehicle_or_creature());
    with(
        engine_card(
            "dft.perilous_snare",
            "47f7e468-2196-4960-a612-37ab326e2a17",
            "Perilous Snare",
            Some("{2}{W}"),
            &[CardType::Artifact],
            &[],
            None,
            "{SYE}\nWhen this artifact enters, exile target nonland permanent an opponent controls until this artifact leaves the battlefield.\nMax speed — {T}: Put a +1/+1 counter on target creature or Vehicle you control. Activate only as a sorcery.",
        ),
        |p| {
            p.keywords = Keywords::of(&[Keyword::StartYourEngines]);
            p.abilities = vec![Ability::enters(vec![Effect::exile_until_source_leaves(
                nonland(),
                1,
            )])];
            p.statics = vec![max_speed(Modification::GrantActivated(Box::new(
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    restrictions: ActivationRestrictions {
                        sorcery_timing: true,
                        ..Default::default()
                    },
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(mine()),
                        effects: vec![Effect::put_counters(
                            ObjectSelector::Target(mine()),
                            CounterKind::PlusOnePlusOne,
                            1,
                        )],
                    }],
                    ..Default::default()
                },
            )))];
        },
    )
}

fn point_the_way() -> CardDefinition {
    with(
        engine_card(
            "dft.point_the_way",
            "8fd4c73d-0e9a-4ffe-8062-f2f4d0e601fe",
            "Point the Way",
            Some("{G}"),
            &[CardType::Enchantment],
            &[],
            None,
            "{SYE}\n{3}{G}, Sacrifice this enchantment: Search your library for up to X basic land cards, where X is your speed. Put those cards onto the battlefield tapped, then shuffle.",
        ),
        |p| {
            p.keywords = Keywords::of(&[Keyword::StartYourEngines]);
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Sacrificed)],
                mana_cost: ManaCost::parse("{3}{G}"),
                effects: vec![Effect::search_library(
                    CardPredicate::basic_land(),
                    EffectValue::player(PlayerSelector::You, PlayerQuantity::Speed),
                    vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                )],
                ..Default::default()
            }];
        },
    )
}

fn zahur_glorys_past() -> CardDefinition {
    with(
        engine_card(
            "dft.zahur_glorys_past",
            "31944ea5-045d-481d-9aff-3c7ed663813a",
            "Zahur, Glory's Past",
            Some("{W}{B}"),
            &[CardType::Creature],
            &["Zombie", "Cat", "Warrior"],
            Some((3, 2)),
            "{SYE}\nSacrifice another creature: Surveil 1. Activate only once each turn.\nMax speed — Whenever a nontoken creature you control dies, create a tapped 2/2 black Zombie creature token.",
        ),
        |p| {
            p.supertypes = vec!["Legendary".into()];
            p.keywords = Keywords::of(&[Keyword::StartYourEngines]);
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Sacrifice(managym_state::card::SacrificeCost {
                    predicate: CardPredicate::creature(),
                    another: true,
                    count: 1,
                    attached_to_source: false,
                })],
                restrictions: ActivationRestrictions::once_each_turn(),
                effects: vec![Effect::surveil(1)],
                ..Default::default()
            }];
            p.statics = vec![max_speed(Modification::GrantTriggered(Box::new(
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::you_control(
                        CardPredicate {
                            card_type: CardPredicate::creature().card_type,
                            ..CardPredicate::nontoken()
                        },
                    )),
                    intervening_if: None,
                    program: vec![Effect::CreateToken {
                        token: "token.zombie_2_2_b".into(),
                        count: 1.into(),
                        tapped_and_attacking: false,
                        tapped: true,
                        base_pt: None,
                    }]
                    .into(),
                },
            )))];
        },
    )
}

fn mendicant_core_guidelight() -> CardDefinition {
    with(
        engine_card(
            "dft.mendicant_core_guidelight",
            "f434b103-490f-424e-a0a1-efb1b931c8e6",
            "Mendicant Core, Guidelight",
            Some("{W}{U}"),
            &[CardType::Artifact, CardType::Creature],
            &["Robot"],
            Some((0, 3)),
            "Mendicant Core's power is equal to the number of artifacts you control.\n{SYE}\nMax speed — Whenever you cast an artifact spell, you may pay {1}. If you do, copy it. (The copy becomes a token.)",
        ),
        |p| {
            p.supertypes = vec!["Legendary".into()];
            p.statics = vec![
                StaticAbility::cda(vec![Modification::SetBasePt {
                    power: Some(ObjectSelector::each_you_control(artifact()).count()),
                    toughness: None,
                }]),
                max_speed(Modification::GrantTriggered(Box::new(Ability::Triggered {
                    condition: TriggerCondition::casts(Actor::You, artifact()),
                    intervening_if: None,
                    program: vec![Effect::OptionalPayment {
                        cost: PaymentCost::Mana(ManaCost::parse("{1}")),
                        if_paid: vec![Effect::CopySpell {
                            what: ObjectSelector::Triggering,
                            exceptions: Vec::new(),
                            targets: managym_state::ability::CopyTargets::MayChooseNew,
                        }],
                        if_declined: vec![],
                    }]
                    .into(),
                }))),
            ];
        },
    )
}

fn outpace_oblivion() -> CardDefinition {
    let speed = |who| EffectValue::player(who, PlayerQuantity::Speed);
    // Damage to every player below max speed is one simultaneous event
    // (CR 120.4), so the speed checks nest around one `deal_damage` per set.
    let hurt = |who: PlayerSelector| vec![Effect::deal_damage(2, ObjectSelector::Players(who))];
    let without_max_speed = |who: PlayerSelector, then: Vec<Effect>, otherwise: Vec<Effect>| {
        vec![Effect::If {
            condition: Condition::compare(speed(who), CompareOp::Lt, 4),
            then,
            otherwise,
        }]
    };
    let sacrifice_damage = without_max_speed(
        PlayerSelector::You,
        without_max_speed(
            PlayerSelector::EachOpponent,
            hurt(PlayerSelector::EachPlayer),
            hurt(PlayerSelector::You),
        ),
        without_max_speed(
            PlayerSelector::EachOpponent,
            hurt(PlayerSelector::EachOpponent),
            vec![],
        ),
    );
    with(
        engine_card(
            "dft.outpace_oblivion",
            "c22e415f-636f-4394-9b21-600ab720ac98",
            "Outpace Oblivion",
            Some("{2}{R}"),
            &[CardType::Enchantment],
            &[],
            None,
            "{SYE}\nWhen this enchantment enters, it deals 5 damage to up to one target creature or planeswalker.\n{2}, Sacrifice this enchantment: It deals 2 damage to each player who doesn't have max speed.",
        ),
        |p| {
            let victim = || TargetSpec::permanent(CardPredicate::creature_or_planeswalker());
            p.abilities = vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, victim()),
                effects: vec![Effect::deal_damage(5, ObjectSelector::Target(victim()))],
            }])];
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Sacrificed)],
                mana_cost: ManaCost::parse("{2}"),
                effects: sacrifice_damage,
                ..Default::default()
            }];
        },
    )
}

fn samut_the_driving_force() -> CardDefinition {
    let speed = || EffectValue::player(PlayerSelector::You, PlayerQuantity::Speed);
    with(
        engine_card(
            "dft.samut_the_driving_force",
            "8efd8222-5c37-46d8-a2ec-1d7aae25320b",
            "Samut, the Driving Force",
            Some("{3}{R}{G}{W}"),
            &[CardType::Creature],
            &["Human", "Warrior", "Cleric"],
            Some((4, 5)),
            "First strike, vigilance, haste\n{SYE}\nOther creatures you control get +X/+0, where X is your speed.\nNoncreature spells you cast cost {X} less to cast, where X is your speed.",
        ),
        |p| {
            p.supertypes = vec!["Legendary".into()];
            p.keywords = Keywords::of(&[
                Keyword::FirstStrike,
                Keyword::Vigilance,
                Keyword::Haste,
                Keyword::StartYourEngines,
            ]);
            p.statics = vec![
                StaticAbility::continuous(
                    StaticScope::other_you_control(CardPredicate::creature()),
                    None,
                    vec![Modification::ModifyPt {
                        power: speed(),
                        toughness: 0.into(),
                    }],
                ),
                CostModification::reduce(CostSubject::spells(CardPredicate::noncreature()), speed())
                    .into(),
            ];
        },
    )
}

fn slick_imitator() -> CardDefinition {
    with(
        engine_card(
            "dft.slick_imitator",
            "3e86ef50-4939-4e7c-853d-438f0f3e0411",
            "Slick Imitator",
            Some("{1}{U}"),
            &[CardType::Creature],
            &["Ooze"],
            Some((1, 3)),
            "{SYE}\nMax speed — {1}, Sacrifice this creature: Copy target spell you control. You may choose new targets for the copy. (A copy of a permanent spell becomes a token.)",
        ),
        |p| {
            let mine = || {
                TargetSpec::from(ObjectClause {
                    whose: Whose::controlled_by(Actor::You),
                    ..ObjectClause::spell_matching(CardPredicate::default())
                })
            };
            p.statics = vec![max_speed(Modification::GrantActivated(Box::new(
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Sacrificed)],
                    mana_cost: ManaCost::parse("{1}"),
                    effects: vec![target_clause(
                        mine(),
                        vec![Effect::CopySpell {
                            what: ObjectSelector::Target(mine()),
                            exceptions: Vec::new(),
                            targets: managym_state::ability::CopyTargets::MayChooseNew,
                        }],
                    )],
                    ..Default::default()
                },
            )))];
        },
    )
}

fn verge_land(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    always: &str,
    conditional: &str,
    types: [&str; 2],
) -> CardDefinition {
    let tap_for = |mana: &str| ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::add_mana(Mana::parse(mana))],
        ..Default::default()
    };
    let controls_type = Condition::at_least(
        ObjectSelector::each_you_control(CardPredicate {
            any_of: types.iter().map(|t| CardPredicate::subtype(t)).collect(),
            ..Default::default()
        })
        .count(),
        1,
    );
    let mut conditional_ability = tap_for(conditional);
    conditional_ability.restrictions = ActivationRestrictions {
        condition: Some(controls_type),
        ..Default::default()
    };
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![tap_for(always), conditional_ability],
            text_box: format!(
                "{{T}}: Add {{{always}}}.\n{{T}}: Add {{{conditional}}}. Activate only if you control a{} {} or a{} {}.",
                if types[0].starts_with(['A', 'E', 'I', 'O', 'U']) { "n" } else { "" },
                types[0],
                if types[1].starts_with(['A', 'E', 'I', 'O', 'U']) { "n" } else { "" },
                types[1],
            )
            .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bleachbone_verge() -> CardDefinition {
    verge_land(
        "dft.bleachbone_verge",
        "52dcdabd-a186-45fe-9fee-6c0f1afeaf16",
        "Bleachbone Verge",
        "B",
        "W",
        ["Plains", "Swamp"],
    )
}

fn riverpyre_verge() -> CardDefinition {
    verge_land(
        "dft.riverpyre_verge",
        "57a93a71-d77c-417f-85d0-cd420f573331",
        "Riverpyre Verge",
        "R",
        "U",
        ["Island", "Mountain"],
    )
}

fn sunbillow_verge() -> CardDefinition {
    verge_land(
        "dft.sunbillow_verge",
        "94ed132f-b818-4dbf-9b4a-e5acb067e0a4",
        "Sunbillow Verge",
        "W",
        "R",
        ["Mountain", "Plains"],
    )
}

fn wastewood_verge() -> CardDefinition {
    verge_land(
        "dft.wastewood_verge",
        "5ceacc7d-d407-4f82-af58-9bdf8426924e",
        "Wastewood Verge",
        "G",
        "B",
        ["Swamp", "Forest"],
    )
}

fn willowrush_verge() -> CardDefinition {
    verge_land(
        "dft.willowrush_verge",
        "758d93d5-3f66-4395-a928-000485396c87",
        "Willowrush Verge",
        "U",
        "G",
        ["Forest", "Island"],
    )
}

fn roads_land(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    color: &str,
) -> CardDefinition {
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            types: CardTypes::new([CardType::Land]),
            replacement_effects: vec![ReplacementEffect::EntersTappedUnless(
                EntryUnless::Condition(Condition::at_least(
                    ObjectSelector::each_you_control(mount_or_vehicle()).count(),
                    1,
                )),
            )],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::add_mana(Mana::parse(color))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse(&format!("{{1}}{{{color}}}")),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    restrictions: ActivationRestrictions::sorcery(),
                    effects: vec![Effect::create_tokens("token.pilot_1_1_c_crew_saddle", 1)],
                    ..Default::default()
                },
            ],
            text_box: format!("This land enters tapped unless you control a Mount or Vehicle.\n{{T}}: Add {{{color}}}.\n{{1}}{{{color}}}, {{T}}, Sacrifice this land: Create a 1/1 colorless Pilot creature token with \"This token saddles Mounts and crews Vehicles as though its power were 2 greater.\" Activate only as a sorcery.").into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn country_roads() -> CardDefinition {
    roads_land(
        "dft.country_roads",
        "897acd91-12ba-4fa8-a26e-c09f009167a8",
        "Country Roads",
        "W",
    )
}

fn foul_roads() -> CardDefinition {
    roads_land(
        "dft.foul_roads",
        "a37c026a-c89f-41f3-8812-424124dd3760",
        "Foul Roads",
        "B",
    )
}

fn reef_roads() -> CardDefinition {
    roads_land(
        "dft.reef_roads",
        "73a8171a-2629-4356-ae86-b4d03aa14bd3",
        "Reef Roads",
        "U",
    )
}

fn rocky_roads() -> CardDefinition {
    roads_land(
        "dft.rocky_roads",
        "6f0d4e8a-aab5-458e-bc0e-2b6b0054646a",
        "Rocky Roads",
        "R",
    )
}

fn wild_roads() -> CardDefinition {
    roads_land(
        "dft.wild_roads",
        "4d3d48d1-a98e-40af-b04c-c40b9d52e9ee",
        "Wild Roads",
        "G",
    )
}

fn night_market() -> CardDefinition {
    CardDefinition {
        key: "dft.night_market",
        scryfall_id: "a8c1dce3-6136-4294-9d2b-5ef8527d733b",
        printed: PrintedCharacteristics {
            name: "Night Market".into(),
            types: CardTypes::new([CardType::Land]),
            replacement_effects: vec![
                ReplacementEffect::EntersTapped {
                    on: EntryScope::This,
                },
                ReplacementEffect::AsEntersChoose {
                    kind: EntryChoiceKind::Color,
                    look_at_opponent_hand: false,
                },
            ],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::AddOneColorManaValue {
                        amount: 1.into(),
                        chosen_color: true,
                        restriction: None,
                        creature_purposes: vec![],
                    }],
                    ..Default::default()
                },
                cycling("{3}"),
            ],
            text_box: "This land enters tapped. As it enters, choose a color.\n{T}: Add one mana of the chosen color.\nCycling {3} ({3}, Discard this card: Draw a card.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn artifacts_you_control_affinity() -> StaticAbility {
    CostModification::reduce(
        CostSubject::This,
        ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Artifact)).count(),
    )
    .into()
}

fn memory_guardian() -> CardDefinition {
    card(
        "dft.memory_guardian",
        "6b199ce2-0ea0-47e5-a36c-36373be53fec",
        "Memory Guardian",
        "{4}{U}",
        &[CardType::Artifact, CardType::Creature],
        &["Robot", "Artificer"],
        Some((3, 4)),
        "Affinity for artifacts (This spell costs {1} less to cast for each artifact you control.)\nFlying",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Flying]);
            p.statics = vec![artifacts_you_control_affinity()];
        },
    )
}

fn voyage_home() -> CardDefinition {
    card(
        "dft.voyage_home",
        "4ba835da-0247-4716-9079-1b605297f6d5",
        "Voyage Home",
        "{5}{W}{U}",
        &[CardType::Sorcery],
        &[],
        None,
        "Affinity for artifacts (This spell costs {1} less to cast for each artifact you control.)\nYou draw three cards and gain 3 life.",
        |p| {
            p.statics = vec![artifacts_you_control_affinity()];
            p.spell_effects = vec![Effect::draw_cards(3.into()), Effect::gain_life(3)];
        },
    )
}

fn voyager_quickwelder() -> CardDefinition {
    card(
        "dft.voyager_quickwelder",
        "f6dcdc8c-fba1-4ea1-bf93-65072d10f0da",
        "Voyager Quickwelder",
        "{2}{W}",
        &[CardType::Artifact, CardType::Creature],
        &["Robot", "Artificer"],
        Some((2, 4)),
        "Artifact spells you cast cost {1} less to cast.",
        |p| {
            p.statics = vec![CostModification::reduce(
                CostSubject::Spells {
                    predicate: CardPredicate::card_type(CardType::Artifact),
                    origin: CastOrigin::Any,
                },
                1,
            )
            .into()];
        },
    )
}

fn activated_only() -> ManaRestriction {
    ManaRestriction::only_predicates([SpendPredicate::activated(CardPredicate::default())].into())
}

fn boommobile() -> CardDefinition {
    card(
        "dft.boommobile",
        "930c8289-4043-401a-8a7f-22349b7148b4",
        "Boommobile",
        "{2}{R}{R}",
        &[CardType::Artifact],
        &["Vehicle"],
        Some((5, 5)),
        "When this Vehicle enters, add four mana of any one color. Spend this mana only to activate abilities.\nExhaust \u{2014} {X}{2}{R}: This Vehicle deals X damage to any target. Put a +1/+1 counter on this Vehicle. (Activate each exhaust ability only once.)\nCrew 2",
        |p| {
            p.abilities = vec![Ability::enters(vec![Effect::AddOneColorManaValue {
                amount: 4.into(),
                chosen_color: false,
                restriction: Some(activated_only()),
                creature_purposes: vec![],
            }])];
            p.activated_abilities = vec![
                exhaust_ability(
                    "{X}{2}{R}",
                    vec![
                        Effect::deal_damage(
                            EffectValue::X,
                            ObjectSelector::Target(TargetSpec::any_target()),
                        ),
                        Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                    ],
                ),
                ActivatedAbilityDefinition::crew(2),
            ];
        },
    )
}

fn guidelight_optimizer() -> CardDefinition {
    card(
        "dft.guidelight_optimizer",
        "e9fc07dd-05b1-49ed-a3ee-46c31b8e0a3d",
        "Guidelight Optimizer",
        "{1}{U}",
        &[CardType::Artifact, CardType::Creature],
        &["Robot"],
        Some((2, 1)),
        "{T}: Add {U}. Spend this mana only to cast an artifact spell or activate an ability.",
        |p| {
            let restriction = ManaRestriction::only_predicates(
                [
                    SpendPredicate::Spell(CardPredicate::card_type(CardType::Artifact)),
                    SpendPredicate::activated(CardPredicate::default()),
                ]
                .into(),
            );
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::add_mana(Mana::restricted_to(
                    restriction,
                    [0, 1, 0, 0, 0, 0],
                ))],
                ..Default::default()
            }];
        },
    )
}

fn redshift_rocketeer_chief() -> CardDefinition {
    card(
        "dft.redshift_rocketeer_chief",
        "5fba3820-32ba-47e9-9fa8-f985ff471b3f",
        "Redshift, Rocketeer Chief",
        "{R}{G}",
        &[CardType::Creature],
        &["Goblin", "Pilot"],
        Some((2, 3)),
        "Vigilance\n{T}: Add X mana of any one color, where X is Redshift's power. Spend this mana only to activate abilities.\nExhaust \u{2014} {10}{R}{G}: Put any number of permanent cards from your hand onto the battlefield. (Activate each exhaust ability only once.)",
        |p| {
            p.supertypes = vec!["Legendary".into()];
            p.keywords = Keywords::of(&[Keyword::Vigilance]);
            p.activated_abilities = vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::AddOneColorManaValue {
                        amount: ObjectSelector::This
                            .property(ObjectProperty::Power, Aggregate::Sum)
                            .non_negative(),
                        chosen_color: false,
                        restriction: Some(activated_only()),
                        creature_purposes: vec![],
                    }],
                    ..Default::default()
                },
                exhaust_ability(
                    "{10}{R}{G}",
                    vec![Effect::select_cards(
                        ObjectSelector::Zone(ZoneType::Hand),
                        CardPredicate::permanent(),
                        0,
                        ObjectSelector::Zone(ZoneType::Hand).count(),
                        vec![Effect::put_onto_battlefield(ObjectSelector::Selected, false)],
                        vec![],
                    )],
                ),
            ];
        },
    )
}

fn veloheart_bike() -> CardDefinition {
    card(
        "dft.veloheart_bike",
        "85edde1a-f05c-4ce8-bedd-88359647aa0d",
        "Veloheart Bike",
        "{2}{G}",
        &[CardType::Artifact],
        &["Vehicle"],
        Some((4, 2)),
        "When this Vehicle enters, you gain 2 life.\n{T}: Add one mana of any color.\nCrew 2 (Tap any number of creatures you control with total power 2 or more: This Vehicle becomes an artifact creature until end of turn.)",
        |p| {
            p.abilities = vec![Ability::enters(vec![Effect::gain_life(2)])];
            p.activated_abilities = vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::AddOneColorManaValue {
                        amount: 1.into(),
                        chosen_color: false,
                        restriction: None,
                        creature_purposes: vec![],
                    }],
                    ..Default::default()
                },
                ActivatedAbilityDefinition::crew(2),
            ];
        },
    )
}

fn chitin_gravestalker() -> CardDefinition {
    card(
        "dft.chitin_gravestalker",
        "903b4141-04a3-44c4-9d3e-aa2a773d9883",
        "Chitin Gravestalker",
        "{5}{B}",
        &[CardType::Creature],
        &["Insect", "Warrior"],
        Some((5, 4)),
        "This spell costs {1} less to cast for each artifact and/or creature card in your graveyard.\nCycling {2} ({2}, Discard this card: Draw a card.)",
        |p| {
            let artifact_or_creature = CardPredicate {
                any_of: vec![
                    CardPredicate::card_type(CardType::Artifact),
                    CardPredicate::creature(),
                ],
                ..Default::default()
            };
            p.statics = vec![CostModification::reduce(
                CostSubject::This,
                ObjectSelector::graveyard(Actor::You, artifact_or_creature).count(),
            )
            .into()];
            p.activated_abilities = vec![cycling("{2}")];
        },
    )
}

fn rides_end() -> CardDefinition {
    card(
        "dft.rides_end",
        "2f96b33b-c952-45ac-9626-40169b2bd4ef",
        "Ride's End",
        "{4}{W}",
        &[CardType::Instant],
        &[],
        None,
        "This spell costs {3} less to cast if it targets a tapped permanent.\nExile target creature or Vehicle.",
        |p| {
            let spec = || TargetSpec::permanent(vehicle_or_creature());
            p.targeting = vec![TargetRequirement::one(spec())];
            p.spell_effects = vec![Effect::exile(ObjectSelector::Target(spec()))];
            p.statics = vec![CostModification::reduce(CostSubject::This, 3)
                .if_targets(CostTarget::Matching {
                    whose: Default::default(),
                    predicate: CardPredicate {
                        tapped: true,
                        ..Default::default()
                    },
                    per_counter: None,
                })
                .into()];
        },
    )
}

fn roadside_blowout() -> CardDefinition {
    card(
        "dft.roadside_blowout",
        "d6153a76-56f7-46ee-bba5-b62c0143388a",
        "Roadside Blowout",
        "{2}{U}",
        &[CardType::Sorcery],
        &[],
        None,
        "This spell costs {2} less to cast if it targets a permanent with mana value 1.\nReturn target creature or Vehicle an opponent controls to its owner's hand.\nDraw a card.",
        |p| {
            let spec = || TargetSpec::permanent_opponent_controls(vehicle_or_creature());
            p.targeting = vec![TargetRequirement::one(spec())];
            p.spell_effects = vec![
                Effect::return_to_hand(ObjectSelector::Target(spec())),
                Effect::draw_cards(1.into()),
            ];
            p.statics = vec![CostModification::reduce(CostSubject::This, 2)
                .if_targets(CostTarget::Matching {
                    whose: Default::default(),
                    predicate: CardPredicate {
                        min_mana_value: Some(1),
                        max_mana_value: Some(1),
                        ..Default::default()
                    },
                    per_counter: None,
                })
                .into()];
        },
    )
}

fn run_over() -> CardDefinition {
    card(
        "dft.run_over",
        "642f8fdd-6c58-49a3-904c-27f717cae980",
        "Run Over",
        "{1}{G}",
        &[CardType::Instant],
        &[],
        None,
        "This spell costs {1} less to cast if it targets a Mount or Vehicle you control.\nTarget creature you control deals damage equal to its power to target creature an opponent controls.",
        |p| {
            p.targeting = vec![
                TargetRequirement::one(TargetSpec::creature_you_control()),
                TargetRequirement::one(TargetSpec::creature_opponent_controls()),
            ];
            p.spell_effects = vec![Effect::DealDamage {
                amount: ObjectSelector::Affected.property(ObjectProperty::Power, Aggregate::Sum),
                what: ObjectSelector::ClauseTarget(1),
                by: Some(ObjectSelector::ClauseTarget(0)),
            }];
            p.statics = vec![CostModification::reduce(CostSubject::This, 1)
                .if_targets(CostTarget::Matching {
                    whose: Whose::controlled_by(Actor::You),
                    predicate: mount_or_vehicle(),
                    per_counter: None,
                })
                .into()];
        },
    )
}

fn plus_one_counter(on: ObjectSelector) -> Effect {
    Effect::put_counters(on, CounterKind::PlusOnePlusOne, 1)
}

fn stampeding_scurryfoot() -> CardDefinition {
    card(
        "dft.stampeding_scurryfoot",
        "7fc713d7-4a7e-4f1f-b461-e89bb1457d7d",
        "Stampeding Scurryfoot",
        "{G}",
        &[CardType::Creature],
        &["Mouse"],
        Some((1, 1)),
        "Exhaust — {3}{G}: Put a +1/+1 counter on this creature. Create a 3/3 green Elephant creature token. (Activate each exhaust ability only once.)",
        |p| {
            p.activated_abilities = vec![exhaust_ability(
                "{3}{G}",
                vec![
                    plus_one_counter(ObjectSelector::This),
                    Effect::create_tokens("token.elephant_3_3_g", 1),
                ],
            )];
        },
    )
}

fn greasewrench_goblin() -> CardDefinition {
    card(
        "dft.greasewrench_goblin",
        "c8f0b123-fdb0-4f3e-ba78-fa155c227e20",
        "Greasewrench Goblin",
        "{R}",
        &[CardType::Creature],
        &["Goblin", "Artificer"],
        Some((2, 1)),
        "Exhaust — {2}{R}: Discard up to two cards, then draw that many cards. Put a +1/+1 counter on this creature. (Activate each exhaust ability only once.)",
        |p| {
            p.activated_abilities = vec![exhaust_ability(
                "{2}{R}",
                vec![
                    Effect::discard_draw(2, 1),
                    plus_one_counter(ObjectSelector::This),
                ],
            )];
        },
    )
}

fn draconautics_engineer() -> CardDefinition {
    card(
        "dft.draconautics_engineer",
        "c44440be-e611-4e70-9919-b08e2354b7ad",
        "Draconautics Engineer",
        "{1}{R}",
        &[CardType::Creature],
        &["Goblin", "Artificer"],
        Some((2, 2)),
        "Exhaust — {R}: Other creatures you control gain haste until end of turn. Put a +1/+1 counter on this creature. (Activate each exhaust ability only once.)\nExhaust — {3}{R}: Create a 4/4 red Dinosaur Dragon creature token with flying.",
        |p| {
            p.activated_abilities = vec![
                exhaust_ability(
                    "{R}",
                    vec![
                        Effect::until_end_of_turn(
                            ObjectSelector::each_other_you_control(CardPredicate::creature()),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                        ),
                        plus_one_counter(ObjectSelector::This),
                    ],
                ),
                exhaust_ability(
                    "{3}{R}",
                    vec![Effect::create_tokens("token.dinosaur_dragon_4_4_r_flying", 1)],
                ),
            ];
        },
    )
}

fn saddled_attack_trigger(program: Vec<Effect>) -> Ability {
    Ability::Triggered {
        intervening_if: None,
        condition: TriggerCondition::ActiveIf {
            active_if: Condition::SourceSaddled,
            condition: Box::new(TriggerCondition::attacks(TriggerSubject::This, Per::Object)),
        },
        program: program.into(),
    }
}

fn brightfield_glider() -> CardDefinition {
    card(
        "dft.brightfield_glider",
        "7eb819eb-ba5c-4449-87b5-3894380558bc",
        "Brightfield Glider",
        "{W}",
        &[CardType::Creature],
        &["Possum", "Mount"],
        Some((1, 1)),
        "Vigilance\nWhenever this creature attacks while saddled, it gets +1/+2 and gains flying until end of turn.\nSaddle 3 (Tap any number of other creatures you control with total power 3 or more: This Mount becomes saddled until end of turn. Saddle only as a sorcery.)",
        |p| {
            p.keywords = Keywords::of(&[Kw::Vigilance]);
            p.abilities = vec![saddled_attack_trigger(Effect::pump_and_grant_until_end_of_turn(ObjectSelector::This, 1, 2, Kw::Flying))];
            p.activated_abilities = vec![ActivatedAbilityDefinition::saddle(3)];
        },
    )
}

fn brightfield_mustang() -> CardDefinition {
    card(
        "dft.brightfield_mustang",
        "b2c7cacc-f15e-46c1-9c25-b567bb3e8680",
        "Brightfield Mustang",
        "{3}{W}",
        &[CardType::Creature],
        &["Horse", "Mount"],
        Some((3, 3)),
        "Whenever this creature attacks while saddled, untap it and put a +1/+1 counter on it.\nSaddle 1 (Tap any number of other creatures you control with total power 1 or more: This Mount becomes saddled until end of turn. Saddle only as a sorcery.)",
        |p| {
            p.abilities = vec![saddled_attack_trigger(vec![Effect::untap(ObjectSelector::This), plus_one_counter(ObjectSelector::This)])];
            p.activated_abilities = vec![ActivatedAbilityDefinition::saddle(1)];
        },
    )
}

fn dracosaur_auxiliary() -> CardDefinition {
    card(
        "dft.dracosaur_auxiliary",
        "cf800b8c-d08e-4644-8ed2-11b839153861",
        "Dracosaur Auxiliary",
        "{4}{R}{R}",
        &[CardType::Creature],
        &["Dinosaur", "Dragon", "Mount"],
        Some((4, 4)),
        "Flying, haste\nWhenever this creature attacks while saddled, it deals 2 damage to any target.\nSaddle 3 (Tap any number of other creatures you control with total power 3 or more: This Mount becomes saddled until end of turn. Saddle only as a sorcery.)",
        |p| {
            p.keywords = Keywords::of(&[Kw::Flying, Kw::Haste]);
            p.abilities = vec![saddled_attack_trigger(vec![Effect::deal_damage(2, ObjectSelector::Target(TargetSpec::any_target()))])];
            p.activated_abilities = vec![ActivatedAbilityDefinition::saddle(3)];
        },
    )
}

fn gilded_ghoda() -> CardDefinition {
    card(
        "dft.gilded_ghoda",
        "55685602-a18c-43a4-ac60-13b039672fa4",
        "Gilded Ghoda",
        "{1}{R}",
        &[CardType::Creature],
        &["Horse", "Mount"],
        Some((2, 2)),
        "Whenever this creature attacks while saddled, create a Treasure token. (It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")\nSaddle 1 (Tap any number of other creatures you control with total power 1 or more: This Mount becomes saddled until end of turn. Saddle only as a sorcery.)",
        |p| {
            p.abilities = vec![saddled_attack_trigger(vec![Effect::create_tokens("token.treasure", 1)])];
            p.activated_abilities = vec![ActivatedAbilityDefinition::saddle(1)];
        },
    )
}

fn gloryheath_lynx() -> CardDefinition {
    card(
        "dft.gloryheath_lynx",
        "ea3ac678-8b74-4865-a896-c42692c02341",
        "Gloryheath Lynx",
        "{1}{W}",
        &[CardType::Creature],
        &["Cat", "Mount"],
        Some((2, 3)),
        "Lifelink\nWhenever this creature attacks while saddled, search your library for a basic Plains card, reveal it, put it into your hand, then shuffle.\nSaddle 2 (Tap any number of other creatures you control with total power 2 or more: This Mount becomes saddled until end of turn. Saddle only as a sorcery.)",
        |p| {
            p.keywords = Keywords::of(&[Kw::Lifelink]);
            p.abilities = vec![saddled_attack_trigger(vec![Effect::search_library(CardPredicate { subtype: Some("Plains".into()), ..CardPredicate::basic_land() }, 1.into(), vec![Effect::return_to_hand(ObjectSelector::Selected)])])];
            p.activated_abilities = vec![ActivatedAbilityDefinition::saddle(2)];
        },
    )
}

fn guardian_sunmare() -> CardDefinition {
    card(
        "dft.guardian_sunmare",
        "7c274595-94e2-4587-9cef-b38639d6429a",
        "Guardian Sunmare",
        "{3}{W}{W}",
        &[CardType::Creature],
        &["Horse", "Mount"],
        Some((5, 5)),
        "Ward {2}\nWhenever this creature attacks while saddled, search your library for a nonland permanent card with mana value 3 or less, put it onto the battlefield, then shuffle.\nSaddle 4",
        |p| {
            p.statics = vec![StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse("{2}")))];
            p.abilities = vec![saddled_attack_trigger(vec![Effect::search_library(CardPredicate { max_mana_value: Some(3), ..CardPredicate::permanent().and_not(CardPredicate::land()) }, 1.into(), vec![Effect::put_onto_battlefield(ObjectSelector::Selected, false)])])];
            p.activated_abilities = vec![ActivatedAbilityDefinition::saddle(4)];
        },
    )
}

fn unswerving_sloth() -> CardDefinition {
    card(
        "dft.unswerving_sloth",
        "12296a74-5d60-4ee3-aa53-2289f84da776",
        "Unswerving Sloth",
        "{3}{W}{W}",
        &[CardType::Creature],
        &["Sloth", "Mount"],
        Some((5, 5)),
        "Whenever this creature attacks while saddled, it gains indestructible until end of turn. Untap all creatures you control.\nSaddle 4 (Tap any number of other creatures you control with total power 4 or more: This Mount becomes saddled until end of turn. Saddle only as a sorcery.)",
        |p| {
            p.abilities = vec![saddled_attack_trigger(vec![keywords_until_end_of_turn(ObjectSelector::This, &[Kw::Indestructible]), Effect::untap(ObjectSelector::each_you_control(CardPredicate::creature()))])];
            p.activated_abilities = vec![ActivatedAbilityDefinition::saddle(4)];
        },
    )
}

fn venomsac_lagac() -> CardDefinition {
    card(
        "dft.venomsac_lagac",
        "9142b1c9-09d7-42e4-8138-6c15d31f2470",
        "Venomsac Lagac",
        "{1}{G}",
        &[CardType::Creature],
        &["Lizard", "Mount"],
        Some((2, 1)),
        "Deathtouch\nWhenever this creature attacks while saddled, it gets +0/+3 until end of turn.\nSaddle 2 (Tap any number of other creatures you control with total power 2 or more: This Mount becomes saddled until end of turn. Saddle only as a sorcery.)",
        |p| {
            p.keywords = Keywords::of(&[Kw::Deathtouch]);
            p.abilities = vec![saddled_attack_trigger(vec![Effect::until_end_of_turn(ObjectSelector::This, Modification::pump(0, 3))])];
            p.activated_abilities = vec![ActivatedAbilityDefinition::saddle(2)];
        },
    )
}

const SADDLE_TEXT: &str = " (Tap any number of other creatures you control with total power 1 or more: This Mount becomes saddled until end of turn. Saddle only as a sorcery.)";
const PILOT_TOKEN_TEXT: &str = "1/1 colorless Pilot creature token with \"This token saddles Mounts and crews Vehicles as though its power were 2 greater.\"";

fn bulwark_ox() -> CardDefinition {
    card(
        "dft.bulwark_ox",
        "106944b2-f3ae-4350-be33-61b9f92fc92f",
        "Bulwark Ox",
        "{1}{W}",
        &[CardType::Creature],
        &["Ox", "Mount"],
        Some((2, 2)),
        &format!("Whenever this creature attacks while saddled, put a +1/+1 counter on target creature.\nSacrifice this creature: Creatures you control with counters on them gain hexproof and indestructible until end of turn.\nSaddle 1{SADDLE_TEXT}"),
        |p| {
            p.abilities = vec![saddled_attack_trigger(vec![plus_one_counter(ObjectSelector::Target(TargetSpec::creature()))])];
            p.activated_abilities = vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Sacrificed)],
                    effects: vec![keywords_until_end_of_turn(
                        ObjectSelector::each_you_control(CardPredicate {
                            counters: CounterPresence::Present,
                            ..CardPredicate::creature()
                        }),
                        &[Kw::Hexproof, Kw::Indestructible],
                    )],
                    ..Default::default()
                },
                ActivatedAbilityDefinition::saddle(1),
            ];
        },
    )
}

fn lagorin_soul_of_alacria() -> CardDefinition {
    card(
        "dft.lagorin_soul_of_alacria",
        "7b04e3f4-103b-4845-b3f0-5417971c7666",
        "Lagorin, Soul of Alacria",
        "{G}{W}",
        &[CardType::Creature],
        &["Beast", "Mount"],
        Some((1, 1)),
        &format!("Flying\nWhenever Lagorin attacks while saddled, put a +1/+1 counter on each of up to two target Mounts and/or Vehicles.\nSaddle 1{SADDLE_TEXT}"),
        |p| {
            let spec = TargetSpec::permanent(mount_or_vehicle());
            p.supertypes = vec!["Legendary".into()];
            p.keywords = Keywords::of(&[Kw::Flying]);
            p.abilities = vec![saddled_attack_trigger(vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(2, spec.clone()),
                effects: vec![plus_one_counter(ObjectSelector::Target(spec))],
            }])];
            p.activated_abilities = vec![ActivatedAbilityDefinition::saddle(1)];
        },
    )
}

fn back_on_track() -> CardDefinition {
    card(
        "dft.back_on_track",
        "884c0032-9c62-4028-a55f-6a3da2545654",
        "Back on Track",
        "{4}{B}",
        &[CardType::Sorcery],
        &[],
        None,
        &format!("Return target creature or Vehicle card from your graveyard to the battlefield. Create a {PILOT_TOKEN_TEXT}"),
        |p| {
            let spec = TargetSpec::graveyard_card_you_own(creature_or_vehicle());
            p.spell_effects = vec![
                target_clause(
                    spec.clone(),
                    vec![Effect::put_onto_battlefield(ObjectSelector::Target(spec), false)],
                ),
                Effect::create_tokens("token.pilot_1_1_c_crew_saddle", 1),
            ];
        },
    )
}

fn cloudspire_coordinator() -> CardDefinition {
    card(
        "dft.cloudspire_coordinator",
        "eef16cda-9150-4e7d-8490-d9f287b81b62",
        "Cloudspire Coordinator",
        "{R}{W}",
        &[CardType::Creature],
        &["Human", "Pilot"],
        Some((3, 1)),
        "When this creature enters, scry 2.\n{T}: Create X 1/1 colorless Pilot creature tokens, where X is the number of Mounts and/or Vehicles that entered the battlefield under your control this turn. The tokens have \"This token saddles Mounts and crews Vehicles as though its power were 2 greater.\"",
        |p| {
            p.abilities = vec![Ability::enters(vec![Effect::Scry { count: 2 }])];
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::create_tokens(
                    "token.pilot_1_1_c_crew_saddle",
                    EffectValue::PermanentsEnteredThisTurn(Box::new(mount_or_vehicle())),
                )],
                ..Default::default()
            }];
        },
    )
}

fn defend_the_rider() -> CardDefinition {
    card(
        "dft.defend_the_rider",
        "59ed23a2-6153-47b2-ab73-062195cafb74",
        "Defend the Rider",
        "{G}",
        &[CardType::Instant],
        &[],
        None,
        &format!("Choose one —\n• Target permanent you control gains hexproof and indestructible until end of turn.\n• Create a {PILOT_TOKEN_TEXT}"),
        |p| {
            let spec = TargetSpec::permanent_you_control(CardPredicate::default());
            p.spell_effects = vec![Effect::choose_one(vec![
                vec![target_clause(
                    spec.clone(),
                    vec![keywords_until_end_of_turn(
                        ObjectSelector::Target(spec),
                        &[Kw::Hexproof, Kw::Indestructible],
                    )],
                )],
                vec![Effect::create_tokens("token.pilot_1_1_c_crew_saddle", 1)],
            ])];
        },
    )
}

fn dynamite_diver() -> CardDefinition {
    card(
        "dft.dynamite_diver",
        "5a4f96f6-dd91-4357-ae19-1c35db2c2bcb",
        "Dynamite Diver",
        "{R}",
        &[CardType::Creature],
        &["Goblin", "Pilot"],
        Some((1, 1)),
        "This creature saddles Mounts and crews Vehicles as though its power were 2 greater.\nWhen this creature dies, it deals 1 damage to any target.",
        |p| {
            p.statics = vec![combat_rule(CombatRule::CrewSaddlePowerBonus(2))];
            p.abilities = vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: None,
                program: vec![Effect::deal_damage(1, ObjectSelector::Target(TargetSpec::any_target()))].into(),
            }];
        },
    )
}

fn fearless_swashbuckler() -> CardDefinition {
    card(
        "dft.fearless_swashbuckler",
        "0d86d66b-481f-44ec-86d8-6fc91b52ef38",
        "Fearless Swashbuckler",
        "{1}{U}{R}",
        &[CardType::Creature],
        &["Fish", "Pirate"],
        Some((3, 3)),
        "Haste\nVehicles you control have haste.\nWhenever you attack, if a Pirate and a Vehicle attacked this combat, draw three cards, then discard two cards.",
        |p| {
            p.keywords = Keywords::of(&[Kw::Haste]);
            p.statics = vec![StaticAbility::continuous(
                StaticScope::you_control(CardPredicate::subtype("Vehicle")),
                None,
                vec![Modification::AddKeywords(Keywords::of(&[Kw::Haste]))],
            )];
            p.abilities = vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::you_control(CardPredicate::creature()), Per::Batch),
                intervening_if: Some(Condition::AllOf(vec![
                    Condition::AttackedThisCombat(CardPredicate::subtype("Pirate")),
                    Condition::AttackedThisCombat(CardPredicate::subtype("Vehicle")),
                ])),
                program: vec![Effect::draw_cards(3.into()), Effect::Discard { what: ObjectSelector::you(), count: 2.into() }].into(),
            }];
        },
    )
}

fn autarch_mammoth() -> CardDefinition {
    card(
        "dft.autarch_mammoth",
        "4d313ea7-2456-48f3-8b12-97d8e8c2a5b3",
        "Autarch Mammoth",
        "{4}{G}{G}",
        &[CardType::Creature],
        &["Elephant", "Mount"],
        Some((5, 5)),
        "When this creature enters and whenever it attacks while saddled, create a 3/3 green Elephant creature token.\nSaddle 5 (Tap any number of other creatures you control with total power 5 or more: This Mount becomes saddled until end of turn. Saddle only as a sorcery.)",
        |p| {
            let make = || vec![Effect::create_tokens("token.elephant_3_3_g", 1)];
            p.abilities = vec![Ability::enters(make()), saddled_attack_trigger(make())];
            p.activated_abilities = vec![ActivatedAbilityDefinition::saddle(5)];
        },
    )
}

fn deathless_pilot() -> CardDefinition {
    card(
        "dft.deathless_pilot",
        "e704fb95-17b7-432a-831c-18abe7d9cc73",
        "Deathless Pilot",
        "{1}{B}",
        &[CardType::Creature],
        &["Zombie", "Pilot"],
        Some((2, 2)),
        "This creature saddles Mounts and crews Vehicles as though its power were 2 greater.\n{3}{B}: Return this card from your graveyard to your hand.",
        |p| {
            p.statics = vec![StaticAbility::CombatRule {
                scope: StaticScope::This,
                rule: CombatRule::CrewSaddlePowerBonus(2),
                condition: None,
            }];
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{3}{B}"),
                effects: vec![Effect::return_to_hand(ObjectSelector::This)],
                ..Default::default()
            }];
        },
    )
}

fn district_mascot() -> CardDefinition {
    card(
        "dft.district_mascot",
        "3171b16f-cd67-416d-be5e-5d9cccb8d0a0",
        "District Mascot",
        "{G}",
        &[CardType::Creature],
        &["Dog", "Mount"],
        Some((0, 0)),
        "This creature enters with a +1/+1 counter on it.\n{1}{G}, Remove two +1/+1 counters from this creature: Destroy target artifact.\nWhenever this creature attacks while saddled, put a +1/+1 counter on it.\nSaddle 1 (Tap any number of other creatures you control with total power 1 or more: This Mount becomes saddled until end of turn. Saddle only as a sorcery.)",
        |p| {
            p.replacement_effects = vec![ReplacementEffect::EntersWithCounters {
                on: EntryScope::This,
                kind: CounterKind::PlusOnePlusOne,
                count: 1.into(),
                condition: None,
            }];
            p.abilities = vec![saddled_attack_trigger(vec![plus_one_counter(
                ObjectSelector::This,
            )])];
            p.activated_abilities = vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{1}{G}"),
                    costs: vec![PaymentCost::RemoveCounters {
                        from: ObjectSelector::This,
                        kind: Some(CounterKind::PlusOnePlusOne),
                        count: 2,
                    }],
                    effects: vec![Effect::destroy(ObjectSelector::Target(
                        TargetSpec::permanent(CardPredicate::card_type(CardType::Artifact)),
                    ))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition::saddle(1),
            ];
        },
    )
}

fn hellish_sideswipe() -> CardDefinition {
    card(
        "dft.hellish_sideswipe",
        "7a9db650-47f9-46d7-ac17-8d19fef6d6b0",
        "Hellish Sideswipe",
        "{B}",
        &[CardType::Sorcery],
        &[],
        None,
        "As an additional cost to cast this spell, sacrifice an artifact or creature.\nDestroy target creature or Vehicle. If the sacrificed permanent was a Vehicle, draw a card.",
        |p| {
            let artifact_or_creature = CardPredicate {
                any_of: vec![CardPredicate::card_type(CardType::Artifact), CardPredicate::creature()],
                ..Default::default()
            };
            p.additional_costs = vec![AdditionalCost::Pay(PaymentCost::Sacrifice(SacrificeCost {
                count: 1,
                predicate: artifact_or_creature,
                another: false,
                attached_to_source: false,
            }))];
            p.targeting = vec![TargetRequirement::one(TargetSpec::permanent(CardPredicate {
                any_of: vec![CardPredicate::creature(), CardPredicate::subtype("Vehicle")],
                ..Default::default()
            }))];
            p.spell_effects = vec![
                Effect::destroy(ObjectSelector::ClauseTarget(0)),
                Effect::If {
                    condition: Condition::compare(
                        ObjectSelector::Paid(How::Sacrificed)
                            .matching(CardPredicate::subtype("Vehicle"))
                            .count(),
                        CompareOp::Gt,
                        EffectValue::from(0),
                    ),
                    then: vec![Effect::draw_cards(1.into())],
                    otherwise: vec![],
                },
            ];
        },
    )
}

fn creature_you_control() -> StaticScope {
    StaticScope::you_control(CardPredicate::creature())
}

fn alacrian_armory() -> CardDefinition {
    card(
        "dft.alacrian_armory",
        "d39f7f98-ad5e-4e5e-9f7b-abe0984ffe17",
        "Alacrian Armory",
        "{3}{W}",
        &[CardType::Artifact],
        &[],
        None,
        "Creatures you control get +0/+1 and have vigilance.\nAt the beginning of combat on your turn, choose up to one target Mount or Vehicle you control. Until end of turn, that permanent becomes saddled if it's a Mount and becomes an artifact creature if it's a Vehicle.",
        |p| {
            let spec = TargetSpec::permanent_you_control(mount_or_vehicle());
            p.statics = vec![StaticAbility::continuous(
                creature_you_control(),
                None,
                vec![
                    Modification::pump(0, 1),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Vigilance])),
                ],
            )];
            p.abilities = vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, spec.clone()),
                    effects: vec![
                        Effect::until_end_of_turn(
                            ObjectSelector::Targets(spec.clone())
                                .matching(CardPredicate::subtype("Mount")),
                            Modification::Saddled,
                        ),
                        Effect::until_end_of_turn(
                            ObjectSelector::Targets(spec)
                                .matching(CardPredicate::subtype("Vehicle")),
                            Modification::BecomeCreature,
                        ),
                    ],
                }]
                .into(),
            }];
        },
    )
}

fn cloudspire_skycycle() -> CardDefinition {
    card(
        "dft.cloudspire_skycycle",
        "881f01a4-a923-4d56-bacb-984a389296fa",
        "Cloudspire Skycycle",
        "{2}{R}{W}",
        &[CardType::Artifact],
        &["Vehicle"],
        Some((2, 3)),
        "Flying\nWhen this Vehicle enters, distribute two +1/+1 counters among one or two other target Vehicles and/or creatures you control.\nCrew 1",
        |p| {
            let spec = TargetSpec::permanent_you_control(vehicle_or_creature());
            p.keywords = Keywords::of(&[Keyword::Flying]);
            p.abilities = vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    min: 1,
                    max: 2,
                    another: true,
                    division: Some(EffectValue::Fixed(2)),
                    ..TargetRequirement::one(spec.clone())
                },
                effects: vec![Effect::put_counters(
                    ObjectSelector::Targets(spec),
                    CounterKind::PlusOnePlusOne,
                    EffectValue::TargetDivision,
                )],
            }])];
            p.activated_abilities = vec![ActivatedAbilityDefinition::crew(1)];
        },
    )
}

fn kolodin_triumph_caster() -> CardDefinition {
    legend(card(
        "dft.kolodin_triumph_caster",
        "36bcd476-a236-4434-b191-5c8b6fa7be7b",
        "Kolodin, Triumph Caster",
        "{R}{W}",
        &[CardType::Creature],
        &["Human", "Pilot"],
        Some((2, 3)),
        "Mounts and Vehicles you control have haste.\nWhenever a Mount you control enters, it becomes saddled until end of turn.\nWhenever a Vehicle you control enters, it becomes an artifact creature until end of turn.",
        |p| {
            p.statics = vec![StaticAbility::continuous(
                StaticScope::you_control(mount_or_vehicle()),
                None,
                vec![Modification::AddKeywords(Keywords::of(&[Keyword::Haste]))],
            )];
            p.abilities = vec![
                Ability::when_enters(
                    TriggerSubject::you_control(CardPredicate::subtype("Mount")),
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::Triggering,
                        Modification::Saddled,
                    )],
                ),
                Ability::when_enters(
                    TriggerSubject::you_control(CardPredicate::subtype("Vehicle")),
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::Triggering,
                        Modification::BecomeCreature,
                    )],
                ),
            ];
        },
    ))
}

fn mu_yanling_wind_rider() -> CardDefinition {
    legend(card(
        "dft.mu_yanling_wind_rider",
        "76423446-d62f-4cc5-a23a-3175be88bd73",
        "Mu Yanling, Wind Rider",
        "{2}{U}{U}",
        &[CardType::Creature],
        &["Human", "Wizard", "Pilot"],
        Some((2, 4)),
        "When Mu Yanling enters, create a 3/2 colorless Vehicle artifact token with crew 1.\nVehicles you control have flying.\nWhenever one or more creatures you control with flying deal combat damage to a player, draw a card.",
        |p| {
            p.statics = vec![StaticAbility::continuous(
                StaticScope::you_control(CardPredicate::subtype("Vehicle")),
                None,
                vec![Modification::AddKeywords(Keywords::of(&[Keyword::Flying]))],
            )];
            p.abilities = vec![
                Ability::enters(vec![Effect::create_tokens("token.vehicle_3_2_c_crew_1", 1)]),
                Ability::Triggered {
                    condition: TriggerCondition::DealsCombatDamage {
                        subject: TriggerSubject::you_control(CardPredicate {
                            keyword: Some(Keyword::Flying),
                            ..CardPredicate::creature()
                        }),
                        to: Some(Actor::AnyPlayer),
                        per: Per::Batch,
                    },
                    intervening_if: None,
                    program: vec![Effect::draw_cards(1.into())].into(),
                },
            ];
        },
    ))
}

fn voyager_glidecar() -> CardDefinition {
    card(
        "dft.voyager_glidecar",
        "13eb445a-dd41-4760-8299-9ba5d6de6aaf",
        "Voyager Glidecar",
        "{W}",
        &[CardType::Artifact],
        &["Vehicle"],
        Some((2, 3)),
        "When this Vehicle enters, scry 1.\nTap three other untapped creatures you control: Until end of turn, this Vehicle becomes an artifact creature and gains flying. Put a +1/+1 counter on it.\nCrew 1",
        |p| {
            p.abilities = vec![Ability::enters(vec![Effect::Scry { count: 1 }])];
            p.activated_abilities = vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::tap_other(CardPredicate::creature(), 3)],
                    effects: vec![
                        Effect::until_end_of_turn(ObjectSelector::This, Modification::BecomeCreature),
                        Effect::until_end_of_turn(
                            ObjectSelector::This,
                            Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                        ),
                        plus_one_counter(ObjectSelector::This),
                    ],
                    ..Default::default()
                },
                ActivatedAbilityDefinition::crew(1),
            ];
        },
    )
}

fn captain_howler_sea_scourge() -> CardDefinition {
    legend(card(
        "dft.captain_howler_sea_scourge",
        "0957c90f-e10d-40f8-a4be-9e9ef623dd43",
        "Captain Howler, Sea Scourge",
        "{2}{U}{R}",
        &[CardType::Creature],
        &["Shark", "Pirate"],
        Some((5, 4)),
        "Ward—{2}, Pay 2 life.\nWhenever you discard one or more cards, target creature gets +2/+0 until end of turn for each card discarded this way. Whenever that creature deals combat damage to a player this turn, you draw a card.",
        |p| {
            let spec = TargetSpec::permanent(CardPredicate::creature());
            p.statics = vec![StaticAbility::Ward(PaymentCost::All(vec![
                PaymentCost::Mana(ManaCost::parse("{2}")),
                PaymentCost::Life(2),
            ]))];
            p.abilities = vec![when_you_discard_cards(vec![Effect::TargetClause {
                requirement: TargetRequirement::one(spec.clone()),
                effects: vec![
                    Effect::until_end_of_turn(
                        ObjectSelector::Target(spec.clone()),
                        Modification::ModifyPt {
                            power: EffectValue::TriggeringAmount.times(2),
                            toughness: EffectValue::Fixed(0),
                        },
                    ),
                    Effect::CreateDelayedTrigger {
                        intervening_if: None,
                        x: None,
                        event: DelayedEvent::Whenever(Box::new(TriggerCondition::DealsCombatDamage {
                            subject: TriggerSubject::Remembered,
                            to: Some(Actor::AnyPlayer),
                            per: Per::Object,
                        })),
                        frequency: DelayedFrequency::EachMatch,
                        expiry: DelayedExpiry::ThisTurn,
                        remember: Some(ObjectSelector::Target(spec)),
                        program: vec![Effect::draw_cards(1.into())].into(),
                    },
                ],
            }])];
        },
    ))
}

fn dune_drifter() -> CardDefinition {
    card(
        "dft.dune_drifter",
        "36185de4-55c2-4e5d-9bcc-ea12b7052728",
        "Dune Drifter",
        "{X}{W}{B}",
        &[CardType::Artifact],
        &["Vehicle"],
        Some((3, 3)),
        "When this Vehicle enters, return target artifact or creature card with mana value X or less from your graveyard to the battlefield.\nCrew 2",
        |p| {
            let spec = TargetSpec::graveyard_card_you_own(CardPredicate {
                any_of: vec![
                    CardPredicate::card_type(CardType::Artifact),
                    CardPredicate::creature(),
                ],
                ..Default::default()
            });
            p.abilities = vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    max_mana_value: Some(Box::new(EffectValue::X)),
                    ..TargetRequirement::one(spec.clone())
                },
                effects: vec![Effect::put_onto_battlefield(ObjectSelector::Target(spec), false)],
            }])];
            p.activated_abilities = vec![ActivatedAbilityDefinition::crew(2)];
        },
    )
}

fn repurposing_bay() -> CardDefinition {
    card(
        "dft.repurposing_bay",
        "0cf1ace1-b7f5-4bd9-a494-ee7cb6c1f854",
        "Repurposing Bay",
        "{2}{U}",
        &[CardType::Artifact],
        &[],
        None,
        "{2}, {T}, Sacrifice another artifact: Search your library for an artifact card with mana value equal to 1 plus the sacrificed artifact's mana value, put that card onto the battlefield, then shuffle. Activate only as a sorcery.",
        |p| {
            let mut search = Effect::search_library(
                CardPredicate::card_type(CardType::Artifact),
                1.into(),
                vec![Effect::put_onto_battlefield(ObjectSelector::Selected, false)],
            );
            if let Effect::SelectCards { exact_mana_value, .. } = &mut search {
                *exact_mana_value = Some(Box::new(
                    ObjectSelector::Paid(How::Sacrificed)
                        .property(ObjectProperty::ManaValue, Aggregate::Sum)
                        .plus(1),
                ));
            }
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                restrictions: ActivationRestrictions::sorcery(),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::Sacrifice(SacrificeCost {
                        count: 1,
                        predicate: CardPredicate::card_type(CardType::Artifact),
                        another: true,
                        attached_to_source: false,
                    }),
                ],
                effects: vec![search],
                ..Default::default()
            }];
        },
    )
}

fn spire_mechcycle() -> CardDefinition {
    card(
        "dft.spire_mechcycle",
        "f483debe-9c54-4323-aec5-226587ece2c9",
        "Spire Mechcycle",
        "{4}{R}",
        &[CardType::Artifact],
        &["Vehicle"],
        Some((5, 4)),
        "Haste\nExhaust — Tap another untapped Mount or Vehicle you control: This Vehicle becomes an artifact creature. Put a +1/+1 counter on it for each Mount and/or Vehicle you control other than this Vehicle. (Activate each exhaust ability only once.)\nCrew 2",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Haste]);
            let mut exhaust = exhaust_ability(
                "",
                vec![
                    Effect::indefinitely(ObjectSelector::This, Modification::BecomeCreature),
                    Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::PlusOnePlusOne,
                        ObjectSelector::each_other_you_control(mount_or_vehicle()).count(),
                    ),
                ],
            );
            exhaust.costs = vec![PaymentCost::tap_other(mount_or_vehicle(), 1)];
            p.activated_abilities = vec![exhaust, ActivatedAbilityDefinition::crew(2)];
        },
    )
}

fn molt_tender() -> CardDefinition {
    card(
        "dft.molt_tender",
        "f800bf4e-4bfb-45b6-950b-c76952f52bb1",
        "Molt Tender",
        "{G}",
        &[CardType::Creature],
        &["Insect", "Druid"],
        Some((1, 1)),
        "{T}: Mill a card.\n{T}, Exile a card from your graveyard: Add one mana of any color.",
        |p| {
            p.activated_abilities = vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mill(1)],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::ExileFromGraveyard {
                            predicate: CardPredicate::default(),
                            count: 1,
                        },
                    ],
                    effects: vec![Effect::any_color_mana()],
                    ..Default::default()
                },
            ];
        },
    )
}

fn pit_automaton() -> CardDefinition {
    card(
        "dft.pit_automaton",
        "c72527ef-ac05-44c8-8c76-10532ce3da6e",
        "Pit Automaton",
        "{2}",
        &[CardType::Artifact, CardType::Creature],
        &["Construct"],
        Some((0, 4)),
        "Defender\n{T}: Add {C}{C}. Spend this mana only to activate abilities.\n{2}, {T}: When you next activate an exhaust ability that isn't a mana ability this turn, copy it. You may choose new targets for the copy.",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Defender]);
            p.activated_abilities = vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::add_mana(Mana::restricted_to(
                        activated_only(),
                        [0, 0, 0, 0, 0, 2],
                    ))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    mana_cost: ManaCost::parse("{2}"),
                    effects: vec![Effect::CreateDelayedTrigger {
                        intervening_if: None,
                        x: None,
                        remember: None,
                        event: DelayedEvent::Whenever(Box::new(TriggerCondition::ActivatesAbility {
                            who: Actor::You,
                            source: CardPredicate::default(),
                            exhaust_only: true,
                            nonmana_only: true,
                        })),
                        frequency: DelayedFrequency::Once,
                        expiry: DelayedExpiry::ThisTurn,
                        program: vec![Effect::CopyTriggeringObject].into(),
                    }],
                    ..Default::default()
                },
            ];
        },
    )
}

fn broadside_barrage() -> CardDefinition {
    card(
        "dft.broadside_barrage",
        "d086e4e5-98fa-437e-85aa-d8849c94ce94",
        "Broadside Barrage",
        "{1}{U}{R}",
        &[CardType::Instant],
        &[],
        None,
        "Broadside Barrage deals 5 damage to target creature or planeswalker. Draw a card, then discard a card.",
        |p| {
            let victim = TargetSpec::permanent(CardPredicate::creature_or_planeswalker());
            p.spell_effects = vec![target_clause(
                victim.clone(),
                vec![
                    Effect::deal_damage(5, ObjectSelector::Target(victim)),
                    Effect::draw_cards(1.into()),
                    Effect::discard(),
                ],
            )];
        },
    )
}

fn broodheart_engine() -> CardDefinition {
    card(
        "dft.broodheart_engine",
        "ed09139b-a66e-4cd1-b45a-23a4648d3401",
        "Broodheart Engine",
        "{B}{G}",
        &[CardType::Artifact],
        &[],
        None,
        "At the beginning of your upkeep, surveil 1.\n{2}{B}{G}, {T}, Sacrifice this artifact: Return target creature or Vehicle card from your graveyard to the battlefield. Activate only as a sorcery.",
        |p| {
            let spec = TargetSpec::graveyard_card_you_own(CardPredicate {
                any_of: vec![CardPredicate::creature(), CardPredicate::subtype("Vehicle")],
                ..Default::default()
            });
            p.abilities = vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                program: vec![Effect::surveil(1)].into(),
            }];
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{B}{G}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                ],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![target_clause(
                    spec.clone(),
                    vec![Effect::put_onto_battlefield(ObjectSelector::Target(spec), false)],
                )],
                ..Default::default()
            }];
        },
    )
}

fn wretched_doll() -> CardDefinition {
    card(
        "dft.wretched_doll",
        "4983177d-fbf4-47fa-997f-9d08294870f2",
        "Wretched Doll",
        "{1}{B}",
        &[CardType::Artifact, CardType::Creature],
        &["Toy"],
        Some((3, 1)),
        "{B}, {T}: Surveil 1. (Look at the top card of your library. You may put that card into your graveyard.)",
        |p| {
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{B}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::surveil(1)],
                ..Default::default()
            }];
        },
    )
}

fn put_counters_on_this(count: i32) -> Vec<Effect> {
    vec![Effect::put_counters(
        ObjectSelector::This,
        CounterKind::PlusOnePlusOne,
        count,
    )]
}

fn aetherjacket() -> CardDefinition {
    card(
        "dft.aetherjacket",
        "0a29c8a5-fd98-422c-9518-2db0993495e5",
        "Aetherjacket",
        "{3}",
        &[CardType::Artifact, CardType::Creature],
        &["Thopter"],
        Some((2, 1)),
        "Flying, vigilance\n{2}, {T}, Sacrifice this creature: Destroy another target artifact. Activate only as a sorcery.",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Flying, Keyword::Vigilance]);
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                ],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::another_target(
                    TargetSpec::permanent(artifact()),
                    |spec| vec![Effect::destroy(ObjectSelector::Target(spec))],
                )],
                ..Default::default()
            }];
        },
    )
}

fn greenbelt_guardian() -> CardDefinition {
    card(
        "dft.greenbelt_guardian",
        "2f6b0000-5fd3-483b-bac5-f9b888d8755b",
        "Greenbelt Guardian",
        "{1}{G}",
        &[CardType::Creature],
        &["Elf", "Ranger"],
        Some((2, 2)),
        "{G}: Target creature gains trample until end of turn.\nExhaust — {3}{G}: Put three +1/+1 counters on this creature. (Activate each exhaust ability only once.)",
        |p| {
            let creature = TargetSpec::creature();
            p.activated_abilities = vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{G}"),
                    effects: vec![target_clause(
                        creature.clone(),
                        vec![keywords_until_end_of_turn(
                            ObjectSelector::Target(creature),
                            &[Keyword::Trample],
                        )],
                    )],
                    ..Default::default()
                },
                exhaust_ability("{3}{G}", put_counters_on_this(3)),
            ];
        },
    )
}

fn keen_buccaneer() -> CardDefinition {
    card(
        "dft.keen_buccaneer",
        "0ed90a63-5aca-470a-8e1e-518d8aeb6d91",
        "Keen Buccaneer",
        "{2}{U}",
        &[CardType::Creature],
        &["Octopus", "Pirate"],
        Some((2, 3)),
        "Vigilance\nExhaust — {1}{U}: Draw a card, then discard a card. Put a +1/+1 counter on this creature. (Activate each exhaust ability only once.)",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Vigilance]);
            let mut effects = vec![Effect::draw_cards(1.into()), Effect::discard()];
            effects.extend(put_counters_on_this(1));
            p.activated_abilities = vec![exhaust_ability("{1}{U}", effects)];
        },
    )
}

fn prowcatcher_specialist() -> CardDefinition {
    card(
        "dft.prowcatcher_specialist",
        "affbc8db-4ff7-4a86-954a-910493e5a2ef",
        "Prowcatcher Specialist",
        "{1}{R}",
        &[CardType::Creature],
        &["Goblin", "Warrior"],
        Some((2, 1)),
        "Haste\nExhaust — {3}{R}: Put two +1/+1 counters on this creature. (Activate each exhaust ability only once.)",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Haste]);
            p.activated_abilities = vec![exhaust_ability("{3}{R}", put_counters_on_this(2))];
        },
    )
}

fn hazard_of_the_dunes() -> CardDefinition {
    card(
        "dft.hazard_of_the_dunes",
        "c3fbee7a-7e73-43cf-bc39-ccb1c63bf837",
        "Hazard of the Dunes",
        "{3}{G}",
        &[CardType::Creature],
        &["Wurm"],
        Some((4, 4)),
        "Reach, trample\nExhaust — {6}{G}: Put three +1/+1 counters on this creature. (Activate each exhaust ability only once.)",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Reach, Keyword::Trample]);
            p.activated_abilities = vec![exhaust_ability("{6}{G}", put_counters_on_this(3))];
        },
    )
}

fn pacesetter_paragon() -> CardDefinition {
    card(
        "dft.pacesetter_paragon",
        "7364b4dc-8cce-498d-a62e-eabc612b062a",
        "Pacesetter Paragon",
        "{2}{R}",
        &[CardType::Creature],
        &["Human", "Pilot"],
        Some((2, 3)),
        "Exhaust — {2}{R}: Put a +1/+1 counter on this creature. It gains double strike until end of turn. (Activate each exhaust ability only once.)",
        |p| {
            let mut effects = put_counters_on_this(1);
            effects.push(keywords_until_end_of_turn(ObjectSelector::This, &[Keyword::DoubleStrike]));
            p.activated_abilities = vec![exhaust_ability("{2}{R}", effects)];
        },
    )
}

fn skystreak_engineer() -> CardDefinition {
    card(
        "dft.skystreak_engineer",
        "5bc9c501-098d-4560-9826-329b05689e0f",
        "Skystreak Engineer",
        "{1}{U}",
        &[CardType::Creature],
        &["Human", "Pilot"],
        Some((1, 3)),
        "Flying\nExhaust — {4}{U}: Put two +1/+1 counters on this creature. (Activate each exhaust ability only once.)",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Flying]);
            p.activated_abilities = vec![exhaust_ability("{4}{U}", put_counters_on_this(2))];
        },
    )
}

fn scrap_compactor() -> CardDefinition {
    card(
        "dft.scrap_compactor",
        "12ccd555-60d4-49a1-b022-1e119344172a",
        "Scrap Compactor",
        "{1}",
        &[CardType::Artifact],
        &[],
        None,
        "{3}, {T}, Sacrifice this artifact: It deals 3 damage to target creature.\n{6}, {T}, Sacrifice this artifact: Destroy target creature or Vehicle.",
        |p| {
            let costs = || vec![PaymentCost::source(How::Tapped), PaymentCost::source(How::Sacrificed)];
            let creature = TargetSpec::creature();
            let creature_or_vehicle = TargetSpec::permanent(vehicle_or_creature());
            p.activated_abilities = vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{3}"),
                    costs: costs(),
                    effects: vec![target_clause(
                        creature.clone(),
                        vec![Effect::deal_damage(3, ObjectSelector::Target(creature))],
                    )],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{6}"),
                    costs: costs(),
                    effects: vec![target_clause(
                        creature_or_vehicle.clone(),
                        vec![Effect::destroy(ObjectSelector::Target(creature_or_vehicle))],
                    )],
                    ..Default::default()
                },
            ];
        },
    )
}

fn become_creature_with_counters(counters: i32) -> Vec<Effect> {
    let mut effects = vec![Effect::indefinitely(
        ObjectSelector::This,
        Modification::BecomeCreature,
    )];
    effects.extend(put_counters_on_this(counters));
    effects
}

fn marshals_pathcruiser() -> CardDefinition {
    card(
        "dft.marshals_pathcruiser",
        "8f920f83-6380-4e4f-be68-6bf9df3110d8",
        "Marshals' Pathcruiser",
        "{3}",
        &[CardType::Artifact],
        &["Vehicle"],
        Some((6, 5)),
        "When this Vehicle enters, search your library for a basic land card, reveal it, put it into your hand, then shuffle.\nExhaust \u{2014} {W}{U}{B}{R}{G}: This Vehicle becomes an artifact creature. Put two +1/+1 counters on it. (Activate each exhaust ability only once.)\nCrew 5",
        |p| {
            p.abilities = vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::search_library(
                    CardPredicate::basic_land(),
                    1.into(),
                    vec![Effect::return_to_hand(ObjectSelector::Selected)],
                )],
            )];
            p.activated_abilities = vec![
                exhaust_ability("{W}{U}{B}{R}{G}", become_creature_with_counters(2)),
                ActivatedAbilityDefinition::crew(5),
            ];
        },
    )
}

fn rocketeer_boostbuggy() -> CardDefinition {
    card(
        "dft.rocketeer_boostbuggy",
        "4c80c91e-dd3d-4c7b-89e4-bfb253eeaee2",
        "Rocketeer Boostbuggy",
        "{R}{G}",
        &[CardType::Artifact],
        &["Vehicle"],
        Some((3, 2)),
        "Whenever this Vehicle attacks, create a Treasure token. (It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")\nExhaust \u{2014} {3}: This Vehicle becomes an artifact creature. Put a +1/+1 counter on it. (Activate each exhaust ability only once.)\nCrew 1",
        |p| {
            p.abilities = vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                program: vec![Effect::create_tokens("token.treasure", 1)].into(),
            }];
            p.activated_abilities = vec![
                exhaust_ability("{3}", become_creature_with_counters(1)),
                ActivatedAbilityDefinition::crew(1),
            ];
        },
    )
}

fn mindspring_merfolk() -> CardDefinition {
    card(
        "dft.mindspring_merfolk",
        "b6250b8b-1943-445f-ada9-30b41eb6d29b",
        "Mindspring Merfolk",
        "{U}",
        &[CardType::Creature],
        &["Merfolk", "Wizard"],
        Some((1, 1)),
        "Exhaust \u{2014} {X}{U}{U}, {T}: Draw X cards. Put a +1/+1 counter on each Merfolk creature you control. (Activate each exhaust ability only once.)",
        |p| {
            let mut exhaust = exhaust_ability(
                "{X}{U}{U}",
                vec![
                    Effect::draw_cards(EffectValue::X),
                    Effect::put_counters(
                        ObjectSelector::each_you_control(CardPredicate {
                            card_type: Some(CardType::Creature),
                            ..CardPredicate::subtype("Merfolk")
                        }),
                        CounterKind::PlusOnePlusOne,
                        1,
                    ),
                ],
            );
            exhaust.costs = vec![PaymentCost::source(How::Tapped)];
            p.activated_abilities = vec![exhaust];
        },
    )
}

fn earthrumbler() -> CardDefinition {
    card(
        "dft.earthrumbler",
        "ee386cd0-934a-4b33-9db3-0a9033ab577e",
        "Earthrumbler",
        "{4}{G}",
        &[CardType::Artifact],
        &["Vehicle"],
        Some((7, 6)),
        "Vigilance, trample\nExile an artifact or creature card from your graveyard: This Vehicle becomes an artifact creature until end of turn.\nCrew 3 (Tap any number of creatures you control with total power 3 or more: This Vehicle becomes an artifact creature until end of turn.)",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Vigilance, Keyword::Trample]);
            p.activated_abilities = vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::ExileFromGraveyard {
                        predicate: CardPredicate {
                            any_of: vec![
                                CardPredicate::creature(),
                                CardPredicate::card_type(CardType::Artifact),
                            ],
                            ..Default::default()
                        },
                        count: 1,
                    }],
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::BecomeCreature,
                    )],
                    ..Default::default()
                },
                ActivatedAbilityDefinition::crew(3),
            ];
        },
    )
}

fn vehicle(
    key: &'static str,
    id: &'static str,
    name: &str,
    cost: &str,
    stats: (i32, i32),
    crew_n: i32,
    text: &str,
    edit: impl FnOnce(&mut PrintedCharacteristics),
) -> CardDefinition {
    card(
        key,
        id,
        name,
        cost,
        &[CardType::Artifact],
        &["Vehicle"],
        Some(stats),
        text,
        |p| {
            edit(p);
            p.activated_abilities
                .insert(0, ActivatedAbilityDefinition::crew(crew_n));
        },
    )
}

fn air_response_unit() -> CardDefinition {
    vehicle("dft.air_response_unit", "d77c8e29-de24-4664-baf8-959608dd99ca", "Air Response Unit", "{2}{W}", (3, 3), 1,
        "Flying, vigilance\nCrew 1 (Tap any number of creatures you control with total power 1 or more: This Vehicle becomes an artifact creature until end of turn.)",
        |p| p.keywords = Keywords::of(&[Keyword::Flying, Keyword::Vigilance]))
}

fn apocalypse_runner() -> CardDefinition {
    let small = || {
        TargetSpec::permanent_you_control(CardPredicate {
            max_power: Some(2),
            ..CardPredicate::creature()
        })
    };
    vehicle("dft.apocalypse_runner", "971286f5-77ea-4824-91de-f0ac88c46238", "Apocalypse Runner", "{2}{B}{R}", (6, 5), 3,
        "{T}: Target creature you control with power 2 or less gains lifelink until end of turn and can't be blocked this turn.\nCrew 3 (Tap any number of creatures you control with total power 3 or more: This Vehicle becomes an artifact creature until end of turn.)",
        |p| {
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![target_clause(small(), vec![
                    keywords_until_end_of_turn(ObjectSelector::Target(small()), &[Kw::Lifelink]),
                    Effect::until_end_of_turn(ObjectSelector::Target(small()), Modification::Restriction(Restriction::CantBeBlocked)),
                ])],
                ..Default::default()
            }];
        })
}

fn boosted_sloop() -> CardDefinition {
    vehicle("dft.boosted_sloop", "3563cb48-9dcb-4b92-af3a-4793adf03125", "Boosted Sloop", "{1}{U}{R}", (3, 3), 1,
        "Menace\nWhenever you attack, draw a card, then discard a card.\nCrew 1 (Tap any number of creatures you control with total power 1 or more: This Vehicle becomes an artifact creature until end of turn.)",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Menace]);
            p.abilities = vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::you_control(CardPredicate::creature()), Per::Batch),
                intervening_if: None,
                program: vec![Effect::draw_cards(1.into()), Effect::discard()].into(),
            }];
        })
}

fn broadcast_rambler() -> CardDefinition {
    vehicle("dft.broadcast_rambler", "89ce2385-e33d-47b3-96c8-5a4672d9df7c", "Broadcast Rambler", "{4}{W}", (5, 4), 1,
        "When this Vehicle enters, create a 1/1 colorless Thopter artifact creature token with flying.\nCrew 1 (Tap any number of creatures you control with total power 1 or more: This Vehicle becomes an artifact creature until end of turn.)",
        |p| p.abilities = vec![Ability::enters(vec![Effect::create_tokens("token.thopter_1_1_c_flying", 1)])])
}

fn burner_rocket() -> CardDefinition {
    let mine = TargetSpec::creature_you_control;
    vehicle("dft.burner_rocket", "ecee6509-1103-4ae5-a2e7-0441f5d4a872", "Burner Rocket", "{1}{R}", (3, 1), 1,
        "Flash\nWhen this Vehicle enters, target creature you control gets +2/+0 and gains trample until end of turn.\nCrew 1 (Tap any number of creatures you control with total power 1 or more: This Vehicle becomes an artifact creature until end of turn.)",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Flash]);
            p.abilities = vec![Ability::enters(vec![target_clause(mine(), vec![
                Effect::until_end_of_turn(ObjectSelector::Target(mine()), Modification::pump(2, 0)),
                keywords_until_end_of_turn(ObjectSelector::Target(mine()), &[Kw::Trample]),
            ])])];
        })
}

fn clamorous_ironclad() -> CardDefinition {
    vehicle("dft.clamorous_ironclad", "4701da52-b9c8-4ce9-9d57-53e10899f19d", "Clamorous Ironclad", "{3}{R}", (6, 3), 3,
        "Menace (This creature can't be blocked except by two or more creatures.)\nCrew 3 (Tap any number of creatures you control with total power 3 or more: This Vehicle becomes an artifact creature until end of turn.)\nCycling {R} ({R}, Discard this card: Draw a card.)",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Menace]);
            p.activated_abilities = vec![cycling("{R}")];
        })
}

fn debris_beetle() -> CardDefinition {
    vehicle("dft.debris_beetle", "405e7900-f6df-4033-b70b-b1d2a8b6d7c8", "Debris Beetle", "{2}{B}{G}", (6, 6), 2,
        "Trample\nWhen this Vehicle enters, each opponent loses 3 life and you gain 3 life.\nCrew 2",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Trample]);
            p.abilities = vec![Ability::enters(vec![
                Effect::LoseLife { player: PlayerSelector::EachOpponent, amount: 3.into() },
                Effect::gain_life(3),
            ])];
        })
}

fn haunted_hellride() -> CardDefinition {
    let mine = TargetSpec::creature_you_control;
    vehicle("dft.haunted_hellride", "e2ce0d37-d5d7-49dd-885e-9998bb8abede", "Haunted Hellride", "{1}{U}{B}", (3, 3), 1,
        "Whenever you attack, target creature you control gets +1/+0 and gains deathtouch until end of turn. Untap it.\nCrew 1 (Tap any number of creatures you control with total power 1 or more: This Vehicle becomes an artifact creature until end of turn.)",
        |p| {
            p.abilities = vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::you_control(CardPredicate::creature()), Per::Batch),
                intervening_if: None,
                program: vec![target_clause(mine(), vec![
                    Effect::until_end_of_turn(ObjectSelector::Target(mine()), Modification::pump(1, 0)),
                    keywords_until_end_of_turn(ObjectSelector::Target(mine()), &[Kw::Deathtouch]),
                    Effect::untap(ObjectSelector::Target(mine())),
                ])].into(),
            }];
        })
}

fn hulldrifter() -> CardDefinition {
    vehicle("dft.hulldrifter", "402666f8-c9cc-4e8f-abaa-6c38be90cdd2", "Hulldrifter", "{3}{U}{U}", (3, 2), 3,
        "Flying\nWhen this Vehicle enters, draw two cards.\nCrew 3 (Tap any number of creatures you control with total power 3 or more: This Vehicle becomes an artifact creature until end of turn.)",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Flying]);
            p.abilities = vec![Ability::enters(vec![Effect::draw_cards(2.into())])];
        })
}

fn ripclaw_wrangler() -> CardDefinition {
    vehicle("dft.ripclaw_wrangler", "d4981a4a-6eca-4f84-8715-8e2672507b59", "Ripclaw Wrangler", "{3}{B}", (4, 3), 2,
        "When this Vehicle enters, each opponent discards a card.\nCrew 2 (Tap any number of creatures you control with total power 2 or more: This Vehicle becomes an artifact creature until end of turn.)",
        |p| p.abilities = vec![Ability::enters(vec![Effect::Discard {
            what: ObjectSelector::Players(PlayerSelector::EachOpponent),
            count: 1.into(),
        }])])
}

fn skybox_ferry() -> CardDefinition {
    vehicle("dft.skybox_ferry", "75d9ef34-ae95-4465-a30c-372e231bd733", "Skybox Ferry", "{5}", (4, 4), 2,
        "Flying\nCrew 2 (Tap any number of creatures you control with total power 2 or more: This Vehicle becomes an artifact creature until end of turn.)\nCycling {2} ({2}, Discard this card: Draw a card.)",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Flying]);
            p.activated_abilities = vec![cycling("{2}")];
        })
}

fn skyseers_chariot() -> CardDefinition {
    vehicle("dft.skyseers_chariot", "96ed5b66-8e74-4a90-ad4e-c39d15993994", "Skyseer's Chariot", "{1}{W}", (3, 3), 2,
        "Flying\nAs this Vehicle enters, choose a nonland card name.\nActivated abilities of sources with the chosen name cost {2} more to activate.\nCrew 2 (Tap any number of creatures you control with total power 2 or more: This Vehicle becomes an artifact creature until end of turn.)",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Flying]);
            p.replacement_effects = vec![ReplacementEffect::AsEntersChoose {
                kind: EntryChoiceKind::NonlandCardName,
                look_at_opponent_hand: false,
            }];
            p.statics = vec![CostModification::increase(
                CostSubject::Activated {
                    source: CardPredicate {
                        source_relation: Some(managym_state::predicate::SourceRelation::ChosenName),
                        ..Default::default()
                    },
                    ability: None,
                    other: false,
                },
                2,
            )
            .who(Actor::AnyPlayer)
            .into()];
        })
}

fn spotcycle_scouter() -> CardDefinition {
    vehicle("dft.spotcycle_scouter", "f0489108-75b7-441c-888d-12987c0c1080", "Spotcycle Scouter", "{1}{W}", (3, 2), 1,
        "When this Vehicle enters, scry 2. (Look at the top two cards of your library, then put any number of them on the bottom and the rest on top in any order.)\nCrew 1 (Tap any number of creatures you control with total power 1 or more: This Vehicle becomes an artifact creature until end of turn.)",
        |p| p.abilities = vec![Ability::enters(vec![Effect::Scry { count: 2 }])])
}

fn thopter_fabricator() -> CardDefinition {
    vehicle("dft.thopter_fabricator", "8924b785-b140-4212-a1eb-a10340e09fea", "Thopter Fabricator", "{2}{U}", (4, 4), 2,
        "Flying\nWhenever you draw your second card each turn, create a 1/1 colorless Thopter artifact creature token with flying.\nCrew 2",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Flying]);
            p.abilities = vec![Ability::on_second_draw(vec![Effect::create_tokens("token.thopter_1_1_c_flying", 1)])];
        })
}

fn thundering_broodwagon() -> CardDefinition {
    let spec = || {
        TargetSpec::permanent_opponent_controls(CardPredicate {
            max_mana_value: Some(4),
            ..CardPredicate::nonland()
        })
    };
    vehicle("dft.thundering_broodwagon", "2d1576d4-15a3-4e91-84ef-e71e258185e7", "Thundering Broodwagon", "{2}{B}{B}{G}{G}", (6, 5), 3,
        "Reach, menace\nWhen this Vehicle enters, destroy target nonland permanent an opponent controls with mana value 4 or less.\nCrew 3\nCycling {2} ({2}, Discard this card: Draw a card.)",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Reach, Keyword::Menace]);
            p.abilities = vec![Ability::enters(vec![target_clause(spec(), vec![Effect::destroy(ObjectSelector::Target(spec()))])])];
            p.activated_abilities = vec![cycling("{2}")];
        })
}

fn roadside_assistance() -> CardDefinition {
    let spec = TargetSpec::permanent(creature_or_vehicle());
    card("dft.roadside_assistance", "8f2a9154-7b43-4b8d-9d81-d11cfda5d597", "Roadside Assistance", "{2}{W}",
        &[CardType::Enchantment], &["Aura"], None,
        "Enchant creature or Vehicle\nWhen this Aura enters, create a 1/1 colorless Pilot creature token with \"This token saddles Mounts and crews Vehicles as though its power were 2 greater.\"\nEnchanted permanent gets +1/+1 and has lifelink.",
        |p| {
            p.spell_effects = vec![Effect::enchant(spec)];
            p.abilities = vec![Ability::enters(vec![Effect::create_tokens("token.pilot_1_1_c_crew_saddle", 1)])];
            p.statics = vec![StaticAbility::continuous(StaticScope::Attached, None, vec![
                Modification::pump(1, 1),
                Modification::AddKeywords(Keywords::of(&[Keyword::Lifelink])),
            ])];
        })
}

fn agonasaur_rex() -> CardDefinition {
    let spec = || TargetSpec::permanent(creature_or_vehicle());
    card("dft.agonasaur_rex", "5b11ec26-9e07-45e1-bcaa-5d44d1231586", "Agonasaur Rex", "{3}{G}{G}",
        &[CardType::Creature], &["Dinosaur"], Some((8, 8)),
        "Trample\nCycling {2}{G} ({2}{G}, Discard this card: Draw a card.)\nWhen you cycle this card, put two +1/+1 counters on up to one target creature or Vehicle. It gains trample and indestructible until end of turn.",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Trample]);
            p.activated_abilities = vec![cycling("{2}{G}")];
            p.abilities = vec![when_you_cycle_this(vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, spec()),
                effects: vec![
                    Effect::put_counters(ObjectSelector::Target(spec()), CounterKind::PlusOnePlusOne, 2),
                    keywords_until_end_of_turn(ObjectSelector::Target(spec()), &[Kw::Trample, Kw::Indestructible]),
                ],
            }])];
        })
}

fn camera_launcher() -> CardDefinition {
    card("dft.camera_launcher", "968651db-92fb-46cd-acda-9e097668b7c9", "Camera Launcher", "{3}",
        &[CardType::Artifact, CardType::Creature], &["Construct"], Some((2, 2)),
        "Exhaust \u{2014} {3}: Put a +1/+1 counter on this creature. Create a 1/1 colorless Thopter artifact creature token with flying. (Activate each exhaust ability only once.)",
        |p| {
            let mut effects = put_counters_on_this(1);
            effects.push(Effect::create_tokens("token.thopter_1_1_c_flying", 1));
            p.activated_abilities = vec![exhaust_ability("{3}", effects)];
        })
}

fn cryptcaller_chariot() -> CardDefinition {
    vehicle("dft.cryptcaller_chariot", "a0c8259c-055e-4bff-b945-c0ecb057a8f0", "Cryptcaller Chariot", "{3}{B}", (5, 5), 2,
        "Menace\nWhenever you discard one or more cards, create that many tapped 2/2 black Zombie creature tokens.\nCrew 2",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Menace]);
            p.abilities = vec![when_you_discard_cards(vec![Effect::CreateToken {
                token: "token.zombie_2_2_b".into(),
                count: EffectValue::TriggeringAmount,
                tapped_and_attacking: false,
                tapped: true,
                base_pt: None,
            }])];
        })
}

fn diversion_unit() -> CardDefinition {
    card("dft.diversion_unit", "e04d4fa6-1fa3-4bfd-a462-47c23ccf9124", "Diversion Unit", "{1}{U}",
        &[CardType::Artifact, CardType::Creature], &["Robot"], Some((2, 1)),
        "Flying\n{U}, Sacrifice this creature: Counter target instant or sorcery spell unless its controller pays {3}.",
        |p| {
            let spec = || TargetSpec::spell_matching(CardPredicate {
                any_of: vec![CardPredicate::card_type(CardType::Instant), CardPredicate::card_type(CardType::Sorcery)],
                ..Default::default()
            });
            p.keywords = Keywords::of(&[Keyword::Flying]);
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{U}"),
                costs: vec![PaymentCost::source(How::Sacrificed)],
                effects: vec![Effect::CounterUnlessPays {
                    what: ObjectSelector::Target(spec()),
                    x: None,
                    cost: PaymentCost::Mana(ManaCost::parse("{3}")),
                    exile_if: None,
                }],
                ..Default::default()
            }];
        })
}

fn howlers_heavy() -> CardDefinition {
    let spec = || TargetSpec::permanent_opponent_controls(creature_or_vehicle());
    card("dft.howlers_heavy", "8bbd7758-59c7-4ae1-9af8-c3580f4aa958", "Howler's Heavy", "{3}{U}",
        &[CardType::Creature], &["Seal", "Pirate"], Some((3, 4)),
        "Cycling {1}{U} ({1}{U}, Discard this card: Draw a card.)\nWhen you cycle this card, target creature or Vehicle an opponent controls gets -3/-0 until end of turn.",
        |p| {
            p.activated_abilities = vec![cycling("{1}{U}")];
            p.abilities = vec![when_you_cycle_this(vec![target_clause(spec(), vec![
                Effect::until_end_of_turn(ObjectSelector::Target(spec()), Modification::pump(-3, 0)),
            ])])];
        })
}

fn rangers_aetherhive() -> CardDefinition {
    vehicle("dft.rangers_aetherhive", "1b238d2c-d10f-496d-aa34-5a1536e056b5", "Rangers' Aetherhive", "{1}{G}{U}", (3, 5), 1,
        "Vigilance\nWhenever you activate an exhaust ability, create a 1/1 colorless Thopter artifact creature token with flying.\nCrew 1 (Tap any number of creatures you control with total power 1 or more: This Vehicle becomes an artifact creature until end of turn.)",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Vigilance]);
            p.abilities = vec![Ability::Triggered {
                condition: activates_exhaust_ability(),
                intervening_if: None,
                program: vec![Effect::create_tokens("token.thopter_1_1_c_flying", 1)].into(),
            }];
        })
}

fn scrounging_skyray() -> CardDefinition {
    card("dft.scrounging_skyray", "d60bece3-6f63-4d9e-bca0-cef2d38f1472", "Scrounging Skyray", "{1}{U}",
        &[CardType::Creature], &["Fish", "Pirate"], Some((1, 2)),
        "Flying\nWhenever you discard one or more cards, put that many +1/+1 counters on this creature.\nCycling {2} ({2}, Discard this card: Draw a card.)",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Flying]);
            p.abilities = vec![when_you_discard_cards(vec![Effect::put_counters(
                ObjectSelector::This, CounterKind::PlusOnePlusOne, EffectValue::TriggeringAmount)])];
            p.activated_abilities = vec![cycling("{2}")];
        })
}

fn thunderhead_gunner() -> CardDefinition {
    card(
        "dft.thunderhead_gunner",
        "ef537868-b2cb-4bbd-a935-b7f73f19bd06",
        "Thunderhead Gunner",
        "{4}{R}",
        &[CardType::Creature],
        &["Shark", "Pirate"],
        Some((4, 5)),
        "Reach\nDiscard a card: Draw a card. Activate only as a sorcery and only once each turn.",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Reach]);
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Discard],
                restrictions: ActivationRestrictions {
                    once_each_turn: true,
                    ..ActivationRestrictions::sorcery()
                },
                effects: vec![Effect::draw_cards(1.into())],
                ..Default::default()
            }];
        },
    )
}

fn adrenaline_jockey() -> CardDefinition {
    // "if it's not their turn": the caster is the controller (not YourTurn) or an opponent (YourTurn).
    let hurt_caster = |who: Actor, intervening_if: Condition| Ability::Triggered {
        condition: TriggerCondition::casts(who, CardPredicate::default()),
        intervening_if: Some(intervening_if),
        program: vec![Effect::deal_damage(
            4,
            ObjectSelector::Players(PlayerSelector::TriggeringPlayer),
        )]
        .into(),
    };
    card("dft.adrenaline_jockey", "c8655373-320d-440d-b700-d03413f743fd", "Adrenaline Jockey", "{2}{R}",
        &[CardType::Creature], &["Minotaur", "Pilot"], Some((3, 3)),
        "Whenever a player casts a spell, if it's not their turn, this creature deals 4 damage to them.\nWhenever you activate an exhaust ability, put a +1/+1 counter on this creature.",
        |p| {
            p.abilities = vec![
                hurt_caster(Actor::You, Condition::Not(Box::new(Condition::YourTurn))),
                hurt_caster(Actor::Opponent, Condition::YourTurn),
                Ability::Triggered {
                    condition: activates_exhaust_ability(),
                    intervening_if: None,
                    program: put_counters_on_this(1).into(),
                },
            ];
        })
}

fn gastal_blockbuster() -> CardDefinition {
    card("dft.gastal_blockbuster", "dca41ec6-8f8f-42ef-abac-cc645c6440b7", "Gastal Blockbuster", "{2}{R}",
        &[CardType::Creature], &["Human", "Berserker"], Some((3, 2)),
        "When this creature enters, you may sacrifice a creature or Vehicle. When you do, destroy target artifact an opponent controls.",
        |p| {
            p.abilities = vec![Ability::enters(vec![
                Effect::may_sacrifice(creature_or_vehicle(), false),
                Effect::if_you_do(vec![Effect::WhenYouDo {
                    x: None,
                    program: vec![Effect::destroy(ObjectSelector::Target(
                        TargetSpec::permanent_opponent_controls(CardPredicate::card_type(CardType::Artifact)),
                    ))]
                    .into(),
                }]),
            ])];
        })
}

fn riverchurn_monument() -> CardDefinition {
    let players = || TargetRequirement {
        min: 0,
        max: TargetRequirement::ANY_NUMBER,
        ..TargetRequirement::one(TargetSpec::player())
    };
    let mill_each = |count: EffectValue| Effect::TargetClause {
        requirement: players(),
        effects: vec![Effect::ForEachTarget {
            effects: vec![Effect::MillCards {
                player: PlayerSelector::Target(Box::new(TargetSpec::player())),
                count,
            }],
        }],
    };
    card("dft.riverchurn_monument", "e66ff696-fd39-49ad-9ee5-c0868167df37", "Riverchurn Monument", "{1}{U}",
        &[CardType::Artifact], &[], None,
        "{1}, {T}: Any number of target players each mill two cards. (Each of them puts the top two cards of their library into their graveyard.)\nExhaust \u{2014} {2}{U}{U}, {T}: Any number of target players each mill cards equal to the number of cards in their graveyard. (Activate each exhaust ability only once.)",
        |p| {
            p.activated_abilities = vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{1}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![mill_each(2.into())],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    ..exhaust_ability("{2}{U}{U}", vec![mill_each(EffectValue::player(
                        PlayerSelector::Target(Box::new(TargetSpec::player())),
                        PlayerQuantity::CardsInGraveyard,
                    ))])
                },
            ];
        })
}

fn sabotage_strategist() -> CardDefinition {
    card("dft.sabotage_strategist", "c8bb15e2-e1ad-4645-aab0-df4a1a68563d", "Sabotage Strategist", "{2}{U}{U}",
        &[CardType::Creature], &["Vedalken", "Ranger"], Some((2, 2)),
        "Flying, vigilance\nWhenever one or more creatures attack you, those creatures get -1/-0 until end of turn.\nExhaust \u{2014} {5}{U}{U}: Put three +1/+1 counters on this creature. (Activate each exhaust ability only once.)",
        |p| {
            p.keywords = Keywords::of(&[Keyword::Flying, Keyword::Vigilance]);
            p.abilities = vec![Ability::Triggered {
                condition: TriggerCondition::Attacks {
                    subject: TriggerSubject::any(CardPredicate::creature()),
                    per: Per::Batch,
                    attackers: AttackSize::Any,
                    attacked: Actor::You,
                    attacked_kind: AttackedKind::Player,
                    nth: None,
                },
                intervening_if: None,
                program: vec![Effect::until_end_of_turn(ObjectSelector::Remembered, Modification::pump(-1, 0))].into(),
            }];
            p.activated_abilities = vec![exhaust_ability("{5}{U}{U}", put_counters_on_this(3))];
        })
}

fn sita_varma_masked_racer() -> CardDefinition {
    card("dft.sita_varma_masked_racer", "eb523c06-6f3e-4e19-b777-19aefc4a4e02", "Sita Varma, Masked Racer", "{G}{U}",
        &[CardType::Creature], &["Human", "Rogue"], Some((2, 3)),
        "Exhaust \u{2014} {X}{G}{G}{U}: Put X +1/+1 counters on Sita Varma. Then you may have the base power and toughness of each other creature you control become equal to Sita Varma's power until end of turn. (Activate each exhaust ability only once.)",
        |p| {
            p.supertypes = vec!["Legendary".into()];
            let power = || ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum);
            let mut effects = vec![Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, EffectValue::X)];
            effects.push(Effect::OptionalPayment {
                cost: PaymentCost::Mana(ManaCost::default()),
                if_paid: vec![Effect::until_end_of_turn(
                    ObjectSelector::each_other_you_control(CardPredicate::creature()),
                    Modification::SetBasePt { power: Some(power()), toughness: Some(power()) },
                )],
                if_declined: vec![],
            });
            p.activated_abilities = vec![exhaust_ability("{X}{G}{G}{U}", effects)];
        })
}

fn basri_tomorrows_champion() -> CardDefinition {
    card("dft.basri_tomorrows_champion", "991270fa-a391-4c2e-bd9a-19151386fb67", "Basri, Tomorrow's Champion", "{W}",
        &[CardType::Creature], &["Human", "Knight"], Some((2, 1)),
        "{W}, {T}, Exert Basri: Create a 1/1 white Cat creature token with lifelink. (An exerted creature won't untap during your next untap step.)\nCycling {2}{W} ({2}{W}, Discard this card: Draw a card.)\nWhen you cycle this card, Cats you control gain hexproof and indestructible until end of turn.",
        |p| {
            p.supertypes = vec!["Legendary".into()];
            p.activated_abilities = vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{W}"),
                    costs: vec![PaymentCost::source(How::Tapped), PaymentCost::source(How::Exerted)],
                    effects: vec![Effect::create_tokens("token.cat_1_1_w_lifelink", 1)],
                    ..Default::default()
                },
                cycling("{2}{W}"),
            ];
            p.abilities = vec![when_you_cycle_this(vec![keywords_until_end_of_turn(
                ObjectSelector::each_you_control(CardPredicate::subtype("Cat")),
                &[Kw::Hexproof, Kw::Indestructible],
            )])];
        })
}

fn radiant_lotus() -> CardDefinition {
    card(
        "dft.radiant_lotus",
        "be6dac83-39c2-40dc-a322-76a3ea4e7aee",
        "Radiant Lotus",
        "{6}",
        &[CardType::Artifact],
        &[],
        None,
        "{T}, Sacrifice one or more artifacts: Choose a color. Target player adds three mana of the chosen color for each artifact sacrificed this way. (Activate only as an instant.)",
        |p| {
            let player = TargetSpec::player();
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::SacrificeX(SacrificeCost {
                        count: 1,
                        predicate: CardPredicate::card_type(CardType::Artifact),
                        another: false,
                        attached_to_source: false,
                    }),
                ],
                x_min: 1,
                effects: vec![target_clause(
                    player.clone(),
                    vec![Effect::ChooseValue {
                        kind: EntryChoiceKind::Color,
                        effects: vec![Effect::ForPlayer {
                            player: PlayerSelector::Target(Box::new(player)),
                            effects: vec![Effect::AddOneColorManaValue {
                                amount: EffectValue::X.times(3),
                                chosen_color: true,
                                restriction: None,
                                creature_purposes: vec![],
                            }],
                        }],
                    }],
                )],
                ..Default::default()
            }];
        },
    )
}

fn winter_cursed_rider() -> CardDefinition {
    card(
        "dft.winter_cursed_rider",
        "02d46d0e-3161-45b5-a49e-5cd592c67ddd",
        "Winter, Cursed Rider",
        "{U}{B}",
        &[CardType::Creature],
        &["Human", "Warlock"],
        Some((3, 2)),
        "Ward\u{2014}Pay 2 life.\nArtifacts you control have \"Ward\u{2014}Pay 2 life.\"\nExhaust \u{2014} {2}{U}{B}, {T}, Exile X artifact cards from your graveyard: Each other nonartifact creature gets -X/-X until end of turn. (Activate each exhaust ability only once.)",
        |p| {
            p.supertypes = vec!["Legendary".into()];
            let artifact = || CardPredicate::card_type(CardType::Artifact);
            p.statics = vec![
                StaticAbility::Ward(PaymentCost::Life(2)),
                StaticAbility::Continuous(managym_state::card::StaticContinuous {
                    scope: StaticScope::you_control(artifact()),
                    condition: None,
                    characteristic_defining: false,
                    modifications: vec![Modification::GrantStatic(Box::new(StaticAbility::Ward(
                        PaymentCost::Life(2),
                    )))],
                }),
            ];
            p.activated_abilities = vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions {
                    exhaust: true,
                    ..Default::default()
                },
                mana_cost: ManaCost::parse("{2}{U}{B}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::ExileFromGraveyardX { predicate: artifact() },
                ],
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Each {
                        clause: ObjectClause::permanent(CardPredicate {
                            none_of: vec![artifact()],
                            ..CardPredicate::creature()
                        }),
                        controller: None,
                        except: Some(Except::This),
                        max_mana_value: None,
                        exact_mana_value: None,
                    },
                    Modification::ModifyPt {
                        power: EffectValue::X.negated(),
                        toughness: EffectValue::X.negated(),
                    },
                )],
                ..Default::default()
            }];
        },
    )
}
