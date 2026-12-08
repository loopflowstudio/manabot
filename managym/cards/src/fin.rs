//! Final Fantasy.
use managym_state::ability::AbilityTarget;
use managym_state::ability::{
    Aggregate, ArithmeticOp, CastFrom, CastManaValue, CastWindow, CompareOp, DamageKind,
    DamageRecipientFilter, EntryCounters, ExileViewer, HistoryTurn, KeywordAction, LinkedExile,
    Modes, ObjectProperty, PlayerQuantity, TargetsTogether, TriggerProgram, TurnCount,
};
use managym_state::card::{AdditionalCost, AdditionalTriggerEvent, AdditionalTriggers};
use managym_state::cost_modification::{ActivatedKind, CostModification, CostSubject, CostTarget};
use managym_state::payment::How;
use managym_state::{
    ability::{
        Ability, Actor, Condition, CopyTargets, DelayedEvent, DelayedExpiry, DelayedFrequency,
        Effect, EffectValue, Except, LibraryEnd, ObjectClause, ObjectSelector, PaymentCost, Per,
        PlayerSelector, SpellTargetFilter, TargetRelation, TargetRequirement, TargetSpec,
        TriggerCondition, TriggerSubject, TurnOccurrence, TurnStep, Whose,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, ActivationZone, CardDefinition,
        CardType, CardTypes, CombatRule, DamageRecipient, DamageSource, DamageTransform,
        EntryChoiceKind, EntryScope, EntryUnless, InsetSpell, Keyword, Keywords, ManaAbility,
        MeldResultDefinition, PrintedCharacteristics, ReplacementEffect, Restriction,
        SacrificeCost, StaticAbility, StaticContinuous, StaticKeywordGrant, StaticRestriction,
        StaticScope, TransformAction, TriggeredManaAbility, TriggeredManaOutput,
    },
    effect::{CopyException, EffectDuration, Modification},
    mana::{Color, Colors, Mana, ManaCost, ManaRestriction, SpendPredicate},
    permanent::CounterKind,
    permission::{PlayDuration, PlayScope, PlayTerms, StaticPlay},
    predicate::CardPredicate,
    zone::ZoneType,
};
use std::sync::Arc;

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        sephiroth_fabled_soldier(),
        zenos_yae_galvus(),
        gogo_master_of_mimicry(),
        kefka_court_mage(),
        summon_brynhildr(),
        summon_fenrir(),
        crystal_fragments(),
        clive_ifrits_dominant(),
        joshua_phoenixs_dominant(),
        firion_wild_rose_warrior(),
        sin_spiras_punishment(),
        summon_knights_of_round(),
        summon_choco_mog(),
        summon_primal_garuda(),
        summon_shiva(),
        summon_anima(),
        summon_gf_ifrit(),
        summon_esper_ramuh(),
        summon_fat_chocobo(),
        summon_bahamut(),
        dion_bahamuts_dominant(),
        jill_shivas_dominant(),
        summon_leviathan(),
        jecht_reluctant_guardian(),
        summon_primal_odin(),
        summon_gf_cerberus(),
        summon_titan(),
        terra_magical_adept(),
        exdeath_void_warlock(),
        vincent_valentine(),
        garland_knight_of_cornelia(),
        balamb_garden_seed_academy(),
        sidequest_catch_a_fish(),
        sidequest_card_collection(),
        sidequest_hunt_the_mark(),
        sidequest_raise_a_chocobo(),
        venat_heart_of_hydaelyn(),
        emet_selch_unsundered(),
        kuja_genome_sorcerer(),
        serah_farron(),
        ultimecia_time_sorceress(),
        ardyn_the_usurper(),
        circle_of_power(),
        choco_comet(),
        mysidian_elder(),
        chocobo_racetrack(),
        gysahl_greens(),
        rinoa_heartilly(),
        rufus_shinra(),
        sidequest_play_blitzball(),
        the_emperor_of_palamecia(),
        the_fire_crystal(),
        relms_sketching(),
        cecil(),
        esper_origins(),
        fang(),
        vanille(),
        sazh_s_chocobo(),
        vivi_ornitier(),
        yshtola_rhul(),
        genji_glove(),
        monks_fist(),
        warriors_sword(),
        bards_bow(),
        dragoons_lance(),
        paladins_arms(),
        machinists_arsenal(),
        samurais_katana(),
        ninjas_blades(),
        quina_qu_gourmet(),
        lion_heart(),
        coral_sword(),
        ultima_weapon(),
        aettir_and_priwen(),
        excalibur_ii(),
        buster_sword(),
        cloud_planets_champion(),
        beatrix_loyal_general(),
        evil_reawakened(),
        sleep_magic(),
        stuck_in_summoners_sanctum(),
        the_masamune(),
        absolute_virtue(),
        edgar_king_of_figaro(),
        ultima_origin_of_oblivion(),
        tonberry(),
        item_shopkeep(),
        diamond_weapon(),
        phantom_train(),
        magitek_armor(),
        adventurers_airship(),
        ishgard_the_holy_see(),
        jidoor_aristocratic_capital(),
        lindblum_industrial_regency(),
        midgar_city_of_mako(),
        zanarkand_ancient_metropolis(),
        the_earth_crystal(),
        the_wind_crystal(),
        the_water_crystal(),
        the_darkness_crystal(),
        the_wandering_minstrel(),
        stolen_uniform(),
        ancient_adamantoise(),
        lightning_army_of_one(),
        lightning_security_sergeant(),
        reno_and_rude(),
        the_lunar_whale(),
        noctis_prince_of_lucis(),
        vaan_street_thief(),
        quistis_trepe(),
        seifer_almasy(),
        triple_triad(),
        clives_hideaway(),
        zidane_tantalus_thief(),
        unexpected_request(),
        magitek_scythe(),
        zack_fair(),
        starting_town(),
        summoners_grimoire(),
        white_mages_staff(),
        sages_nouliths(),
        thiefs_knife(),
        black_mages_rod(),
        red_mages_rapier(),
        dark_knights_greatsword(),
        astrologians_planisphere(),
        balthier_and_fran(),
        cargo_ship(),
        freya_crescent(),
        blitzball(),
        coeurl(),
        the_crystals_chosen(),
        dwarven_castle_guard(),
        moogles_valor(),
        ultima(),
        dragoons_wyvern(),
        magic_damper(),
        hecteyes(),
        malboro(),
        overkill(),
        sephiroths_intervention(),
        shinra_reinforcements(),
        undercity_dire_rat(),
        hill_gigas(),
        sabotender(),
        balamb_t_rexaur(),
        blitzball_shot(),
        goobbue_gardener(),
        a_realm_reborn(),
        instant_ramen(),
        iron_giant(),
        pupu_ufo(),
        ring_of_the_lucii(),
        adventurers_inn(),
        capital_city(),
        crossroads_village(),
        baron_airship_kingdom(),
        gohn_town_of_ruin(),
        gongaga_reactor_town(),
        guadosalam_farplane_gateway(),
        insomnia_crown_city(),
        rabanastre_royal_city(),
        sharlayan_nation_of_scholars(),
        treno_dark_city(),
        vector_imperial_capital(),
        windurst_federation_center(),
        memories_returning(),
        choco_seeker_of_paradise(),
        delivery_moogle(),
        opera_love_song(),
        the_gold_saucer(),
        zodiark_umbral_god(),
        swallowed_by_leviathan(),
        garnet_princess_of_alexandria(),
        stiltzkin_moogle_merchant(),
        elixir(),
        qutrub_forayer(),
        light_of_judgment(),
        aerith_rescue_mission(),
        ambrosia_whiteheart(),
        ashe_princess_of_dalmasca(),
        battle_menu(),
        magitek_infantry(),
        phoenix_down(),
        combat_tutorial(),
        il_mheg_pixie(),
        rook_turret(),
        cornered_by_black_mages(),
        fight_on(),
        gaius_van_baelsar(),
        namazu_trader(),
        poison_the_waters(),
        resentful_revelation(),
        giott_king_of_the_dwarves(),
        locke_cole(),
        call_the_mountain_chocobo(),
        gilgamesh_master_at_arms(),
        random_encounter(),
        sandworm(),
        suplex(),
        clash_of_the_eikons(),
        restoration_magic(),
        ice_magic(),
        vincents_limit_break(),
        fire_magic(),
        thunder_magic(),
        vaynes_treachery(),
        chocobo_kick(),
        tifas_limit_break(),
        coliseum_behemoth(),
        commune_with_beavers(),
        prishes_wanderings(),
        reach_the_horizon(),
        rydias_return(),
        traveling_chocobo(),
        raubahn_bull_of_ala_mhigo(),
        relentless_x_atm092(),
        sorceresss_schemes(),
        rydia_summoner_of_mist(),
        travel_the_overworld(),
        airship_crash(),
        eject(),
        ice_flan(),
        cloudbound_moogle(),
        valkyrie_aerial_unit(),
        ahriman(),
        qiqirn_merchant(),
        retrieve_the_esper(),
        laughing_mad(),
        seymour_flux(),
        aurons_inspiration(),
        louisoixs_sacrifice(),
        the_final_days(),
        fate_of_the_sun_cryst(),
        from_father_to_son(),
        weapons_vendor(),
        white_auracite(),
        haste_magic(),
        zell_dincht(),
        squall_seed_mercenary(),
        yuna_hope_of_spira(),
        dreams_of_laguna(),
        sazh_katzroy(),
        town_greeter(),
        gladiolus_amicitia(),
        ignis_scientia(),
        lunatic_pandora(),
        the_regalia(),
        world_map(),
        eden_seat_of_the_sanctum(),
        ether(),
        torgal_a_fine_hound(),
        cloud_midgar_mercenary(),
        bartz_and_boko(),
        self_destruct(),
        nibelheim_aflame(),
        judgment_bolt(),
        slash_of_light(),
        the_prima_vista(),
        sahagin(),
        ultros_obnoxious_octopus(),
        blazing_bomb(),
        prompto_argentum(),
        shantotto_tactician_magician(),
        tellah_great_sage(),
        shambling_cieth(),
        black_waltz_no_3(),
        queen_brahne(),
        matoya_archon_elder(),
        aerith_gainsborough(),
        minwu_white_mage(),
        graha_tia(),
        al_bhed_salvagers(),
        judge_magister_gabranth(),
        sephiroth_planets_heir(),
        jenova_ancient_calamity(),
        galufs_final_act(),
        kain_traitorous_dragoon(),
        ultimecia_temporal_threat(),
        deadly_embrace(),
        hope_estheim(),
        magic_pot(),
        loporrit_scout(),
        adelbert_steiner(),
        gaelicat(),
        snow_villiers(),
        youre_not_alone(),
        scorpion_sentinel(),
        demon_wall(),
        barret_wallace(),
        cactuar(),
        gigantoad(),
        gran_pulse_ochu(),
        jumbo_cactuar(),
        ride_the_shoopuf(),
        tifa_lockhart(),
        cid_timeless_artificer(),
        cloud_of_darkness(),
        golbez_crystal_collector(),
        omega_heartless_evolution(),
        tidus_blitzball_star(),
        rosa_resolute_white_mage(),
        xande_dark_mage(),
    ]
}

fn blitzball() -> CardDefinition {
    let text_box = "{T}: Add one mana of any color.\nGOOOOAAAALLL! — {T}, Sacrifice this artifact: Draw two cards. Activate only if an opponent was dealt combat damage by a legendary creature this turn.";
    CardDefinition {
        key: "fin.blitzball",
        scryfall_id: "92f4ad73-42bf-45c0-8bb6-0b44043c81ef",
        printed: PrintedCharacteristics {
            name: "Blitzball".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::any_color_mana()],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::draw_cards(EffectValue::Fixed(2))],
                    restrictions: ActivationRestrictions {
                        condition: Some(Condition::DealtCombatDamageBy {
                            who: Actor::Opponent,
                            source: CardPredicate {
                                supertype: Some("legendary".into()),
                                ..CardPredicate::creature()
                            },
                        }),
                        ..Default::default()
                    },
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cargo_ship() -> CardDefinition {
    let text_box = "Flying, vigilance\n{T}: Add {C}. Spend this mana only to cast an artifact spell or activate an ability of an artifact source.\nCrew 1 (Tap any number of creatures you control with total power 1 or more: This Vehicle becomes an artifact creature until end of turn.)";
    let restriction = ManaRestriction::only_predicates(
        [
            SpendPredicate::Spell(CardPredicate::card_type(CardType::Artifact)),
            SpendPredicate::activated(CardPredicate::card_type(CardType::Artifact)),
        ]
        .into(),
    );
    CardDefinition {
        key: "fin.cargo_ship",
        scryfall_id: "932b865c-bfe7-4bb7-82e9-2403cf0e0522",
        printed: PrintedCharacteristics {
            name: "Cargo Ship".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Vehicle".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::add_mana(Mana::restricted_to(
                        restriction,
                        [0, 0, 0, 0, 0, 1],
                    ))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::crew(1)],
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

fn freya_crescent() -> CardDefinition {
    let text_box = "Jump — During your turn, Freya Crescent has flying.\n{T}: Add {R}. Spend this mana only to cast an Equipment spell or activate an equip ability.";
    let restriction = ManaRestriction::only_predicates(
        [
            SpendPredicate::Spell(CardPredicate::subtype("Equipment")),
            SpendPredicate::equip(),
        ]
        .into(),
    );
    CardDefinition {
        key: "fin.freya_crescent",
        scryfall_id: "9921f646-e893-44db-ac89-0633c1009788",
        printed: PrintedCharacteristics {
            name: "Freya Crescent".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Rat".into(), "Knight".into()],
            power: Some(1),
            toughness: Some(1),
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::YourTurn),
                vec![Modification::AddKeywords(Keywords::of(&[Keyword::Flying]))],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::add_mana(Mana::restricted_to(
                    restriction,
                    [0, 0, 0, 1, 0, 0],
                ))],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn balthier_and_fran() -> CardDefinition {
    let text_box = "Reach\nVehicles you control get +1/+1 and have reach and vigilance.\nWhenever a Vehicle crewed by Balthier and Fran this turn attacks, if it's the first combat phase of the turn, you may pay {1}{R}{G}. If you do, after this phase, there is an additional combat phase.";
    CardDefinition {
        key: "fin.balthier_and_fran",
        scryfall_id: "afcaed7d-7ea3-4f2a-a7f5-ee3315226369",
        printed: PrintedCharacteristics {
            name: "Balthier and Fran".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Rabbit".into()],
            power: Some(4),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Reach]),
            statics: vec![StaticAbility::continuous(
                StaticScope::you_control(CardPredicate::subtype("Vehicle")),
                None,
                vec![
                    Modification::ModifyPt {
                        power: EffectValue::Fixed(1),
                        toughness: EffectValue::Fixed(1),
                    },
                    Modification::AddKeywords(Keywords::of(&[Keyword::Reach, Keyword::Vigilance])),
                ],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(
                    TriggerSubject::CrewedByThis {
                        predicate: Box::new(CardPredicate::subtype("Vehicle")),
                    },
                    Per::Object,
                ),
                intervening_if: Some(Condition::FirstOfTurn(TurnOccurrence::CombatPhase)),
                program: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::parse("{1}{R}{G}")),
                    if_paid: vec![Effect::AdditionalCombatPhase { attackers: None }],
                    if_declined: Vec::new(),
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn yshtola_rhul() -> CardDefinition {
    let text_box = "At the beginning of your end step, exile target creature you control, then return it to the battlefield under its owner's control. Then if it's the first end step of the turn, there is an additional end step after this step.";
    CardDefinition {
        key: "fin.yshtola_rhul",
        scryfall_id: "aef218fa-13a4-4653-95d6-6b3ef1b33a92",
        printed: PrintedCharacteristics {
            name: "Y'shtola Rhul".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Cat".into(), "Druid".into()],
            power: Some(3),
            toughness: Some(5),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: None,
                program: vec![
                    Effect::exile(ObjectSelector::Target(TargetSpec::creature_you_control())),
                    Effect::return_to_owner(ObjectSelector::Moved, false, None),
                    Effect::If {
                        condition: Condition::FirstOfTurn(TurnOccurrence::EndStep),
                        then: vec![Effect::AdditionalEndStep],
                        otherwise: Vec::new(),
                    },
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn genji_glove() -> CardDefinition {
    let text_box = "Equipped creature has double strike.\nWhenever equipped creature attacks, if it's the first combat phase of the turn, untap it. After this phase, there is an additional combat phase.\nEquip {3}";
    CardDefinition {
        key: "fin.genji_glove",
        scryfall_id: "f724dde1-84b0-4e3b-a9b8-44cd22bb9f79",
        printed: PrintedCharacteristics {
            name: "Genji Glove".into(),
            mana_cost: Some(ManaCost::parse("{5}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::AddKeywords(Keywords::of(&[
                    Keyword::DoubleStrike,
                ]))],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::Attached, Per::Object),
                intervening_if: Some(Condition::FirstOfTurn(TurnOccurrence::CombatPhase)),
                program: vec![
                    Effect::untap(ObjectSelector::Triggering),
                    Effect::AdditionalCombatPhase { attackers: None },
                ]
                .into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{3}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Job select (CR 702.182a): create a 1/1 Hero, then attach this to it. The
/// attach is a choice over the tokens created this way, so a replacement that
/// makes several Heroes still attaches to exactly one.
fn job_select() -> Ability {
    Ability::enters(vec![
        Effect::create_tokens("token.hero", 1),
        Effect::select_cards(
            ObjectSelector::CreatedThisWay,
            CardPredicate::creature(),
            1,
            1.into(),
            vec![Effect::attach(ObjectSelector::Selected)],
            vec![],
        ),
    ])
}

fn equipment(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    equip: &str,
    legendary: bool,
    text_box: &str,
) -> CardDefinition {
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            mana_cost: Some(ManaCost::parse(cost)),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: if legendary {
                vec!["Legendary".into()]
            } else {
                vec![]
            },
            subtypes: vec!["Equipment".into()],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse(equip))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn with_job_select(
    mut card: CardDefinition,
    job: &str,
    mut grants: Vec<Modification<EffectValue>>,
) -> CardDefinition {
    grants.push(Modification::AddSubtypes(vec![job.into()]));
    card.printed.abilities.push(job_select());
    card.printed.statics.push(StaticAbility::continuous(
        StaticScope::Attached,
        None,
        grants,
    ));
    card
}

fn when_you_cast_noncreature(program: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
        intervening_if: None,
        program: program.into(),
    }
}

fn when_this_hits_a_player(program: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::DealsCombatDamage {
            subject: TriggerSubject::This,
            to: Some(Actor::AnyPlayer),
            per: Per::Object,
        },
        intervening_if: None,
        program: program.into(),
    }
}

fn monks_fist() -> CardDefinition {
    let card = equipment(
        "fin.monks_fist",
        "995033f0-873d-4e46-b0c9-98ec8ef270ff",
        "Monk's Fist",
        "{2}",
        "{2}",
        false,
        "Job select (When this Equipment enters, create a 1/1 colorless Hero creature token, then attach this to it.)\nEquipped creature gets +1/+0 and is a Monk in addition to its other types.\nEquip {2}",
    );
    with_job_select(card, "Monk", vec![Modification::pump(1, 0)])
}

fn warriors_sword() -> CardDefinition {
    let card = equipment(
        "fin.warriors_sword",
        "cb98a7dd-542e-4448-b3bb-ff5d67a36535",
        "Warrior's Sword",
        "{3}{R}",
        "{5}",
        false,
        "Job select (When this Equipment enters, create a 1/1 colorless Hero creature token, then attach this to it.)\nEquipped creature gets +3/+2 and is a Warrior in addition to its other types.\nEquip {5}",
    );
    with_job_select(card, "Warrior", vec![Modification::pump(3, 2)])
}

fn bards_bow() -> CardDefinition {
    let card = equipment(
        "fin.bards_bow",
        "2ac03e90-1e16-453f-88e4-a0448db73403",
        "Bard's Bow",
        "{2}{G}",
        "{6}",
        false,
        "Job select (When this Equipment enters, create a 1/1 colorless Hero creature token, then attach this to it.)\nEquipped creature gets +2/+2, has reach, and is a Bard in addition to its other types.\nPerseus's Bow \u{2014} Equip {6}",
    );
    with_job_select(
        card,
        "Bard",
        vec![
            Modification::pump(2, 2),
            Modification::AddKeywords(Keywords::of(&[Keyword::Reach])),
        ],
    )
}

fn dragoons_lance() -> CardDefinition {
    let card = equipment(
        "fin.dragoons_lance",
        "96630531-8eb7-4e3e-8d63-60c562a5571b",
        "Dragoon's Lance",
        "{1}{W}",
        "{4}",
        false,
        "Job select (When this Equipment enters, create a 1/1 colorless Hero creature token, then attach this to it.)\nEquipped creature gets +1/+0 and is a Knight in addition to its other types.\nDuring your turn, equipped creature has flying.\nGae Bolg \u{2014} Equip {4}",
    );
    let mut card = with_job_select(card, "Knight", vec![Modification::pump(1, 0)]);
    card.printed.statics.push(StaticAbility::continuous(
        StaticScope::Attached,
        Some(Condition::YourTurn),
        vec![Modification::AddKeywords(Keywords::of(&[Keyword::Flying]))],
    ));
    card
}

fn paladins_arms() -> CardDefinition {
    let card = equipment(
        "fin.paladins_arms",
        "446506c5-5e1d-4b42-aef3-ea247d7881ef",
        "Paladin's Arms",
        "{2}{W}",
        "{4}",
        false,
        "Job select (When this Equipment enters, create a 1/1 colorless Hero creature token, then attach this to it.)\nEquipped creature gets +2/+1, has ward {1}, and is a Knight in addition to its other types.\nLightbringer and Hero's Shield \u{2014} Equip {4}",
    );
    with_job_select(
        card,
        "Knight",
        vec![
            Modification::pump(2, 1),
            Modification::GrantStatic(Box::new(StaticAbility::Ward(PaymentCost::Mana(
                ManaCost::parse("{1}"),
            )))),
        ],
    )
}

fn machinists_arsenal() -> CardDefinition {
    let artifacts = ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Artifact))
        .count()
        .times(2);
    let card = equipment(
        "fin.machinists_arsenal",
        "ff976428-2145-4630-aab1-08870b90b2f0",
        "Machinist's Arsenal",
        "{4}{W}",
        "{4}",
        false,
        "Job select (When this Equipment enters, create a 1/1 colorless Hero creature token, then attach this to it.)\nEquipped creature gets +2/+2 for each artifact you control and is an Artificer in addition to its other types.\nMachina \u{2014} Equip {4}",
    );
    with_job_select(
        card,
        "Artificer",
        vec![Modification::ModifyPt {
            power: artifacts.clone(),
            toughness: artifacts,
        }],
    )
}

fn samurais_katana() -> CardDefinition {
    let card = equipment(
        "fin.samurais_katana",
        "11f1d378-c78c-402a-ac46-2d32598c23e7",
        "Samurai's Katana",
        "{2}{R}",
        "{5}",
        false,
        "Job select (When this Equipment enters, create a 1/1 colorless Hero creature token, then attach this to it.)\nEquipped creature gets +2/+2, has trample and haste, and is a Samurai in addition to its other types.\nMurasame \u{2014} Equip {5}",
    );
    with_job_select(
        card,
        "Samurai",
        vec![
            Modification::pump(2, 2),
            Modification::AddKeywords(Keywords::of(&[Keyword::Trample, Keyword::Haste])),
        ],
    )
}

fn ninjas_blades() -> CardDefinition {
    // "draw a card, then discard a card. That player loses life equal to the
    // discarded card's mana value": the discard binds `CardsThisWay`.
    let card = equipment(
        "fin.ninjas_blades",
        "a6b5af82-3646-44f9-ac12-1d7fa698f037",
        "Ninja's Blades",
        "{2}{B}",
        "{2}",
        false,
        "Job select (When this Equipment enters, create a 1/1 colorless Hero creature token, then attach this to it.)\nEquipped creature gets +1/+1, is a Ninja in addition to its other types, and has \"Whenever this creature deals combat damage to a player, draw a card, then discard a card. That player loses life equal to the discarded card's mana value.\"\nMutsunokami \u{2014} Equip {2}",
    );
    with_job_select(
        card,
        "Ninja",
        vec![
            Modification::pump(1, 1),
            Modification::GrantTriggered(Box::new(when_this_hits_a_player(vec![
                Effect::draw_cards(EffectValue::Fixed(1)),
                Effect::discard(),
                Effect::LoseLife {
                    player: PlayerSelector::TriggeringPlayer,
                    amount: ObjectSelector::CardsThisWay
                        .property(ObjectProperty::ManaValue, Aggregate::Sum),
                },
            ]))),
        ],
    )
}

fn summoners_grimoire() -> CardDefinition {
    let enchantment = CardPredicate::card_type(CardType::Enchantment);
    let enter = |tapped_and_attacking: bool| {
        let mut put = Effect::put_onto_battlefield(ObjectSelector::Selected, tapped_and_attacking);
        if let Effect::Move { attacking, .. } = &mut put {
            *attacking = tapped_and_attacking;
        }
        put
    };
    let mut card = equipment(
        "fin.summoners_grimoire",
        "d9fda3fc-569d-49f8-a2ed-e0b1d6668426",
        "Summoner's Grimoire",
        "{3}{G}",
        "{3}",
        false,
        "Job select (When this Equipment enters, create a 1/1 colorless Hero creature token, then attach this to it.)\nEquipped creature is a Shaman in addition to its other types and has \"Whenever this creature attacks, you may put a creature card from your hand onto the battlefield. If that card is an enchantment card, it enters tapped and attacking.\"\nAbraxas \u{2014} Equip {3}",
    );
    card.printed.subtypes = subtypes(&["Book", "Equipment"]);
    with_job_select(
        card,
        "Shaman",
        vec![Modification::GrantTriggered(Box::new(attack_trigger(
            vec![Effect::select_cards(
                ObjectSelector::Zone(ZoneType::Hand),
                CardPredicate::creature(),
                0,
                1.into(),
                vec![Effect::If {
                    condition: Condition::at_least(
                        ObjectSelector::Selected.matching(enchantment).count(),
                        1,
                    ),
                    then: vec![enter(true)],
                    otherwise: vec![enter(false)],
                }],
                vec![],
            )],
        )))],
    )
}

fn white_mages_staff() -> CardDefinition {
    let card = equipment(
        "fin.white_mages_staff",
        "30db372e-0b4c-4e16-9667-bf3fda666f72",
        "White Mage's Staff",
        "{1}{W}",
        "{3}",
        false,
        "Job select (When this Equipment enters, create a 1/1 colorless Hero creature token, then attach this to it.)\nEquipped creature gets +1/+1, has \"Whenever this creature attacks, you gain 1 life,\" and is a Cleric in addition to its other types.\nEquip {3}",
    );
    with_job_select(
        card,
        "Cleric",
        vec![
            Modification::pump(1, 1),
            Modification::GrantTriggered(Box::new(attack_trigger(vec![Effect::gain_life(1)]))),
        ],
    )
}

fn sages_nouliths() -> CardDefinition {
    let attacking = TargetSpec::permanent(CardPredicate {
        attacking: true,
        ..CardPredicate::creature()
    });
    let card = equipment(
        "fin.sages_nouliths",
        "a12ff7c3-6ae0-4098-9240-ff3fd16a5288",
        "Sage's Nouliths",
        "{1}{U}",
        "{3}",
        false,
        "Job select (When this Equipment enters, create a 1/1 colorless Hero creature token, then attach this to it.)\nEquipped creature gets +1/+0, has \"Whenever this creature attacks, untap target attacking creature,\" and is a Cleric in addition to its other types.\nHagneia \u{2014} Equip {3}",
    );
    with_job_select(
        card,
        "Cleric",
        vec![
            Modification::pump(1, 0),
            Modification::GrantTriggered(Box::new(attack_trigger(vec![Effect::untap(
                ObjectSelector::Target(attacking),
            )]))),
        ],
    )
}

fn thiefs_knife() -> CardDefinition {
    let card = equipment(
        "fin.thiefs_knife",
        "c2dcfd0a-3f52-4616-a09a-fd2db8b6b93e",
        "Thief's Knife",
        "{2}{U}",
        "{4}",
        false,
        "Job select (When this Equipment enters, create a 1/1 colorless Hero creature token, then attach this to it.)\nEquipped creature gets +1/+1, has \"Whenever this creature deals combat damage to a player, draw a card,\" and is a Rogue in addition to its other types.\nEquip {4}",
    );
    with_job_select(
        card,
        "Rogue",
        vec![
            Modification::pump(1, 1),
            Modification::GrantTriggered(Box::new(when_this_hits_a_player(vec![
                Effect::draw_cards(EffectValue::Fixed(1)),
            ]))),
        ],
    )
}

fn black_mages_rod() -> CardDefinition {
    let card = equipment(
        "fin.black_mages_rod",
        "35e8f140-055f-4fc7-a765-fb030d828214",
        "Black Mage's Rod",
        "{1}{B}",
        "{3}",
        false,
        "Job select (When this Equipment enters, create a 1/1 colorless Hero creature token, then attach this to it.)\nEquipped creature gets +1/+0, has \"Whenever you cast a noncreature spell, this creature deals 1 damage to each opponent,\" and is a Wizard in addition to its other types.\nEquip {3}",
    );
    with_job_select(
        card,
        "Wizard",
        vec![
            Modification::pump(1, 0),
            Modification::GrantTriggered(Box::new(when_you_cast_noncreature(vec![
                Effect::DealDamageToPlayer {
                    by: None,
                    player: PlayerSelector::EachOpponent,
                    amount: EffectValue::Fixed(1),
                },
            ]))),
        ],
    )
}

fn red_mages_rapier() -> CardDefinition {
    let card = equipment(
        "fin.red_mages_rapier",
        "e0579955-75f9-47a9-8b03-e287d120826a",
        "Red Mage's Rapier",
        "{1}{R}",
        "{3}",
        false,
        "Job select (When this Equipment enters, create a 1/1 colorless Hero creature token, then attach this to it.)\nEquipped creature has \"Whenever you cast a noncreature spell, this creature gets +2/+0 until end of turn\" and is a Wizard in addition to its other types.\nEquip {3}",
    );
    with_job_select(
        card,
        "Wizard",
        vec![Modification::GrantTriggered(Box::new(
            when_you_cast_noncreature(vec![Effect::until_end_of_turn(
                ObjectSelector::This,
                Modification::pump(2, 0),
            )]),
        ))],
    )
}

fn dark_knights_greatsword() -> CardDefinition {
    let mut card = equipment(
        "fin.dark_knights_greatsword",
        "b50dcc7c-260f-4d8c-9a9e-9244ec23a91e",
        "Dark Knight's Greatsword",
        "{2}{B}",
        "{0}",
        false,
        "Job select (When this Equipment enters, create a 1/1 colorless Hero creature token, then attach this to it.)\nEquipped creature gets +3/+0 and is a Knight in addition to its other types.\nChaosbringer \u{2014} Equip\u{2014}Pay 3 life. Activate only once each turn.",
    );
    let equip = &mut card.printed.activated_abilities[0];
    equip.costs = vec![PaymentCost::Life(3)];
    equip.restrictions.once_each_turn = true;
    with_job_select(card, "Knight", vec![Modification::pump(3, 0)])
}

fn astrologians_planisphere() -> CardDefinition {
    let counter = vec![Effect::put_counters(
        ObjectSelector::This,
        CounterKind::PlusOnePlusOne,
        1,
    )];
    let card = equipment(
        "fin.astrologians_planisphere",
        "bfa4e927-1d6f-4a64-9801-7d168a5ef3f6",
        "Astrologian's Planisphere",
        "{1}{U}",
        "{2}",
        false,
        "Job select (When this Equipment enters, create a 1/1 colorless Hero creature token, then attach this to it.)\nEquipped creature is a Wizard in addition to its other types and has \"Whenever you cast a noncreature spell and whenever you draw your third card each turn, put a +1/+1 counter on this creature.\"\nDiana \u{2014} Equip {2}",
    );
    with_job_select(
        card,
        "Wizard",
        vec![
            Modification::GrantTriggered(Box::new(when_you_cast_noncreature(counter.clone()))),
            Modification::GrantTriggered(Box::new(Ability::Triggered {
                condition: TriggerCondition::Draws {
                    who: Actor::You,
                    nth: Some(3),
                },
                intervening_if: None,
                program: counter.into(),
            })),
        ],
    )
}

fn vivi_ornitier() -> CardDefinition {
    let text_box = "{0}: Add X mana in any combination of {U} and/or {R}, where X is Vivi Ornitier's power. Activate only during your turn and only once each turn.\nWhenever you cast a noncreature spell, put a +1/+1 counter on Vivi Ornitier and it deals 1 damage to each opponent.";
    CardDefinition {
        key: "fin.vivi_ornitier",
        scryfall_id: "ecc1027a-8c07-44a0-bdde-fa2844cff694",
        printed: PrintedCharacteristics {
            name: "Vivi Ornitier".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Wizard".into()],
            power: Some(0),
            toughness: Some(3),
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions {
                    own_turn_only: true,
                    once_each_turn: true,
                    ..Default::default()
                },
                effects: vec![Effect::AddManaCombination {
                    amount: ObjectSelector::This
                        .property(ObjectProperty::Power, Aggregate::Sum)
                        .non_negative(),
                    colors: [Color::Blue, Color::Red].into(),
                    restriction: None,
                }],
                ..Default::default()
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                intervening_if: None,
                program: vec![
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                    Effect::DealDamageToPlayer {
                        by: None,
                        player: PlayerSelector::EachOpponent,
                        amount: EffectValue::Fixed(1),
                    },
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cecil() -> CardDefinition {
    let text_box = "Deathtouch\nDarkness — Whenever Cecil deals damage, you lose that much life. Then if your life total is less than or equal to half your starting life total, untap Cecil and transform it.";
    let back_text = "Lifelink\nProtect — Whenever Cecil attacks, other attacking creatures gain indestructible until end of turn.";
    let creature = PrintedCharacteristics {
        supertypes: vec!["Legendary".into()],
        types: CardTypes::new([CardType::Creature]),
        subtypes: vec!["Human".into(), "Knight".into()],
        ..Default::default()
    };
    CardDefinition {
        key: "fin.cecil_dark_knight",
        scryfall_id: "026e7167-d665-43d0-a51e-8df2d68cdb5e",
        printed: PrintedCharacteristics {
            name: "Cecil, Dark Knight".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::SourceDealsDamage,
                intervening_if: None,
                program: vec![
                    Effect::LoseLife {
                        player: PlayerSelector::You,
                        amount: EffectValue::TriggeringAmount,
                    },
                    Effect::If {
                        condition: Condition::compare(
                            EffectValue::player(PlayerSelector::You, PlayerQuantity::LifeTotal),
                            CompareOp::Le,
                            EffectValue::player(PlayerSelector::You, PlayerQuantity::StartingLife)
                                .div_down(2),
                        ),
                        then: vec![
                            Effect::Untap {
                                what: ObjectSelector::This,
                            },
                            Effect::transform_this(),
                        ],
                        otherwise: vec![],
                    },
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..creature.clone()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Cecil, Redeemed Paladin".into(),
            power: Some(4),
            toughness: Some(4),
            color_override: Some(Colors::from_iter([Color::White])),
            keywords: Keywords::of(&[Keyword::Lifelink]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::until_end_of_turn(
                    ObjectSelector::Each {
                        clause: ObjectClause::permanent(CardPredicate {
                            attacking: true,
                            ..CardPredicate::creature()
                        }),
                        controller: None,
                        except: Some(Except::This),
                        max_mana_value: None,
                        exact_mana_value: None,
                    },
                    Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
                )]
                .into(),
            }],
            text_box: back_text.into(),
            ..creature
        })),
    }
}

fn fang() -> CardDefinition {
    CardDefinition {
        key: "fin.fang_fearless_lcie",
        scryfall_id: "f73a5cbb-905f-4b99-8d23-9d1b6bd47ee8",
        printed: PrintedCharacteristics {
            name: FANG.into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Warrior".into()],
            power: Some(2),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn { condition: Box::new(TriggerCondition::LeavesGraveyard { whose: Actor::You, predicate: CardPredicate::default(), per: Per::Batch }) },
                intervening_if: None,
                program: vec![Effect::draw_cards(EffectValue::Fixed(1)), Effect::LoseLife { player: PlayerSelector::You, amount: EffectValue::Fixed(1) }].into(),
            }],
            text_box: "Whenever one or more cards leave your graveyard, you draw a card and you lose 1 life. This ability triggers only once each turn.\n(Melds with Vanille, Cheerful l'Cie.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

const VANILLE: &str = "Vanille, Cheerful l'Cie";
const FANG: &str = "Fang, Fearless l'Cie";
const RAGNAROK: &str = "Ragnarok, Divine Deliverance";

fn vanille() -> CardDefinition {
    let text_box = "When Vanille enters, mill two cards, then return a permanent card from your graveyard to your hand.\nAt the beginning of your first main phase, if you both own and control Vanille and a creature named Fang, Fearless l'Cie, you may pay {3}{B}{G}. If you do, exile them, then meld them into Ragnarok, Divine Deliverance.";
    CardDefinition {
        key: "fin.vanille_cheerful_lcie",
        scryfall_id: "91226c1a-63a0-494e-bcf0-77c2d6f49213",
        printed: PrintedCharacteristics {
            name: VANILLE.into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Cleric".into()],
            power: Some(3),
            toughness: Some(2),
            abilities: vec![
                Ability::enters(vec![
                    Effect::MillCards {
                        player: None,
                        count: 2.into(),
                        target: None,
                    },
                    Effect::select_cards(
                        ObjectSelector::Zone(ZoneType::Graveyard),
                        CardPredicate::permanent(),
                        1,
                        1.into(),
                        vec![Effect::return_to_hand(ObjectSelector::Selected)],
                        vec![],
                    ),
                ]),
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::FirstMain, Actor::You),
                    intervening_if: Some(Condition::OwnsMeldPair {
                        partner: FANG.into(),
                    }),
                    program: vec![Effect::OptionalPayment {
                        cost: PaymentCost::Mana(ManaCost::parse("{3}{B}{G}")),
                        if_paid: vec![
                            Effect::ExileMeldPair {
                                partner: FANG.into(),
                            },
                            Effect::MeldExiled {
                                fronts: [VANILLE.into(), FANG.into()],
                                result: RAGNAROK.into(),
                            },
                        ],
                        if_declined: vec![],
                    }]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// The meld result of Fang and Vanille (CR 713.2g, 713.5c).
pub fn ragnarok() -> MeldResultDefinition {
    let text_box = "Reach, vigilance, menace, trample, haste\nWhen Ragnarok dies, destroy target permanent and return target nonlegendary permanent card from your graveyard to the battlefield.";
    let destroy = TargetSpec::permanent(CardPredicate::default());
    let reanimate = TargetSpec::graveyard_card_you_own(
        CardPredicate::permanent().and_not(CardPredicate::supertype("legendary")),
    );
    let printed = PrintedCharacteristics {
        name: RAGNAROK.into(),
        supertypes: vec!["Legendary".into()],
        types: CardTypes::new([CardType::Creature]),
        subtypes: vec!["Beast".into(), "Avatar".into()],
        power: Some(7),
        toughness: Some(6),
        color_override: Some(Colors::from_iter([Color::Black, Color::Green])),
        keywords: Keywords::of(&[
            Keyword::Vigilance,
            Keyword::Menace,
            Keyword::Trample,
            Keyword::Reach,
            Keyword::Haste,
        ]),
        abilities: vec![Ability::Triggered {
            condition: TriggerCondition::dies(TriggerSubject::This),
            intervening_if: None,
            program: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(destroy.clone()),
                    effects: vec![Effect::Destroy {
                        what: ObjectSelector::Target(destroy),
                    }],
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::one(reanimate.clone()),
                    effects: vec![Effect::move_to(
                        ObjectSelector::Target(reanimate),
                        ZoneType::Battlefield,
                    )],
                },
            ]
            .into(),
        }],
        text_box: text_box.into(),
        ..Default::default()
    };
    MeldResultDefinition {
        key: "",
        scryfall_id: "a951cc35-bd29-467f-b28c-5d57340e7450",
        printed,
    }
}

fn esper_origins() -> CardDefinition {
    let text_box = "Surveil 2. You gain 2 life. If this spell was cast from a graveyard, exile it, then put it onto the battlefield transformed under its owner's control with a finality counter on it. (If a creature with a finality counter on it would die, exile it instead.)\nFlashback {3}{G} (You may cast this card from your graveyard for its flashback cost. Then exile it.)";
    let back_text = "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after III.)\nI — Reveal the top card of your library. If it's a permanent card, put it into your hand.\nII — Add {G}{G}.\nIII — Other creatures you control get +2/+2 and gain trample until end of turn.";
    let other_creatures = ObjectSelector::each_other_you_control(CardPredicate::creature());
    CardDefinition {
        key: "fin.esper_origins",
        scryfall_id: "0f503360-216a-4629-89b2-d32072850aef",
        printed: PrintedCharacteristics {
            name: "Esper Origins".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::surveil(2),
                Effect::gain_life(2),
                Effect::If {
                    condition: Condition::CastFrom {
                        zone: Some(ZoneType::Graveyard),
                        owner: None,
                    },
                    then: Effect::exile_and_return_transformed(
                        Some(PlayerSelector::Owner),
                        Some(CounterKind::Finality),
                    ),
                    otherwise: vec![],
                },
            ],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{3}{G}"),
                extra: Vec::new(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Summon: Esper Maduin".into(),
            types: CardTypes::new([CardType::Enchantment, CardType::Creature]),
            subtypes: vec!["Saga".into(), "Elemental".into()],
            color_override: Some(Colors::from_iter([Color::Green])),
            power: Some(4),
            toughness: Some(4),
            abilities: vec![
                Ability::chapter(
                    1,
                    vec![
                        Effect::RevealLibraryTop,
                        Effect::If {
                            condition: Condition::CardsThisWayMatch(CardPredicate::permanent()),
                            then: vec![Effect::PutTopCardsInHand { count: 1 }],
                            otherwise: vec![],
                        },
                    ],
                ),
                Ability::chapter(2, vec![Effect::add_mana(Mana::parse("GG"))]),
                Ability::chapter(
                    3,
                    vec![
                        Effect::until_end_of_turn(
                            other_creatures.clone(),
                            Modification::pump(2, 2),
                        ),
                        Effect::until_end_of_turn(
                            other_creatures,
                            Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                        ),
                    ],
                ),
            ],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn sazh_s_chocobo() -> CardDefinition {
    let text_box =
        "Landfall — Whenever a land you control enters, put a +1/+1 counter on this creature.";

    CardDefinition {
        key: "fin.sazh_s_chocobo",
        scryfall_id: "dda6b4d0-1b60-46b0-b321-b9ffe15afff4",
        printed: PrintedCharacteristics {
            name: "Sazh's Chocobo".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Bird".into()],
            power: Some(0),
            toughness: Some(1),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate {
                    card_type: Some(CardType::Land),
                    ..Default::default()
                }),
                vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gogo_master_of_mimicry() -> CardDefinition {
    let text_box = "{X}{X}, {T}: Copy target activated or triggered ability you control X times. You may choose new targets for the copies. This ability can't be copied and X can't be 0. (Mana abilities can't be targeted.)";
    let ability = TargetSpec {
        abilities: Some(AbilityTarget {
            controller: Actor::You,
            kind: None,
            ..AbilityTarget::default()
        }),
        ..TargetSpec::default()
    };
    CardDefinition {
        key: "fin.gogo_master_of_mimicry",
        scryfall_id: "cce4eb99-d960-4ab7-911a-bb4ea74d1775",
        printed: PrintedCharacteristics {
            name: "Gogo, Master of Mimicry".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Wizard".into()],
            power: Some(2),
            toughness: Some(4),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{X}{X}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                x_min: 1,
                cant_be_copied: true,
                effects: vec![Effect::Repeat {
                    count: EffectValue::X,
                    effect: Box::new(Effect::CopySpell {
                        what: ObjectSelector::Target(ability),
                        exceptions: Vec::new(),
                        targets: CopyTargets::MayChooseNew,
                    }),
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn kefka_court_mage() -> CardDefinition {
    let text_box = "Whenever Kefka enters or attacks, each player discards a card. Then you draw a card for each card type among cards discarded this way.\n{8}: Each opponent sacrifices a permanent of their choice. Transform Kefka. Activate only as a sorcery.";
    let back_text =
        "Flying\nWhenever an opponent loses life during your turn, you draw that many cards.";
    let discard = || {
        vec![Effect::EachPlayerChooses {
            from: ObjectSelector::Zone(ZoneType::Hand),
            own: true,
            starting_with_you: false,
            chooser: None,
            per_chooser: false,
            min: 1.into(),
            max: Some(1.into()),
            max_total_power: None,
            effects: vec![
                Effect::Discard {
                    what: ObjectSelector::Selected,
                    count: 1.into(),
                },
                Effect::draw_cards(
                    ObjectSelector::CardsThisWay
                        .property(ObjectProperty::CardTypes, Aggregate::Distinct),
                ),
            ],
        }]
    };
    let creature = PrintedCharacteristics {
        supertypes: vec!["Legendary".into()],
        types: CardTypes::new([CardType::Creature]),
        ..Default::default()
    };
    CardDefinition {
        key: "fin.kefka_court_mage",
        scryfall_id: "8fcf3fbb-1ddd-437e-81c1-f5a3133f5ee8",
        printed: PrintedCharacteristics {
            name: "Kefka, Court Mage".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{B}{R}")),
            subtypes: subtypes(&["Human", "Wizard"]),
            power: Some(4),
            toughness: Some(5),
            abilities: vec![Ability::enters(discard()), attack_trigger(discard())],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{8}"),
                restrictions: ActivationRestrictions {
                    sorcery_timing: true,
                    ..Default::default()
                },
                effects: vec![
                    Effect::ForPlayer {
                        player: PlayerSelector::EachOpponent,
                        effects: vec![Effect::sacrifice(CardPredicate::default())],
                    },
                    Effect::transform_this(),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..creature.clone()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Kefka, Ruler of Ruin".into(),
            subtypes: subtypes(&["Avatar", "Wizard"]),
            power: Some(5),
            toughness: Some(7),
            color_override: Some(Colors::from_iter([Color::Blue, Color::Black, Color::Red])),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::LosesLife {
                    who: Actor::Opponent,
                },
                intervening_if: Some(Condition::YourTurn),
                program: vec![Effect::draw_cards(EffectValue::TriggeringAmount)].into(),
            }],
            text_box: back_text.into(),
            ..creature
        })),
    }
}

/// "When you next cast a creature spell this turn, ..."
fn on_next_creature_spell(effects: Vec<Effect>) -> Effect {
    Effect::CreateDelayedTrigger {
        intervening_if: None,
        remember: None,
        x: None,
        event: DelayedEvent::YouCastSpell(Box::new(CardPredicate::creature())),
        frequency: DelayedFrequency::Once,
        expiry: DelayedExpiry::ThisTurn,
        program: effects.into(),
    }
}

const SAGA_ENTERS: &str = "(As this Saga enters and after your draw step, add a lore counter.";

/// Expand each printed chapter group in order, moving its program into the last chapter.
fn chapter_abilities<const N: usize>(chapters: [(&[u8], Vec<Effect>); N]) -> Vec<Ability> {
    let mut abilities = Vec::new();
    for (numbers, effects) in chapters {
        for (&number, effects) in numbers
            .iter()
            .zip(std::iter::repeat_n(effects, numbers.len()))
        {
            abilities.push(Ability::chapter(number, effects));
        }
    }
    abilities
}

#[allow(clippy::too_many_arguments)]
fn summon_saga<const N: usize>(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    mana: &str,
    creature_types: &[&str],
    (power, toughness): (i32, i32),
    keywords: &[Keyword],
    chapters: [(&[u8], Vec<Effect>); N],
    text_box: &str,
) -> CardDefinition {
    typed_card(
        key,
        scryfall_id,
        [CardType::Enchantment, CardType::Creature],
        PrintedCharacteristics {
            name: name.into(),
            mana_cost: Some(ManaCost::parse(mana)),
            subtypes: std::iter::once("Saga")
                .chain(creature_types.iter().copied())
                .map(String::from)
                .collect(),
            power: Some(power),
            toughness: Some(toughness),
            keywords: Keywords::of(keywords),
            abilities: chapter_abilities(chapters),
            text_box: format!("{SAGA_ENTERS} {text_box}").into(),
            ..Default::default()
        },
    )
}

fn summon_brynhildr() -> CardDefinition {
    let text_box = "Sacrifice after III.)\nI — Chain — Exile the top card of your library. During any turn you put a lore counter on this Saga, you may play that card.\nII, III — Gestalt Mode — When you next cast a creature spell this turn, it gains haste until end of turn.";
    let gestalt = vec![on_next_creature_spell(vec![Effect::until_end_of_turn(
        ObjectSelector::Triggering,
        Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
    )])];
    summon_saga(
        "fin.summon_brynhildr",
        "8ab5429a-1075-49aa-9608-0610080fbf7a",
        "Summon: Brynhildr",
        "{1}{R}",
        &["Knight"],
        (2, 1),
        &[],
        [
            (
                &[1],
                vec![
                    Effect::exile(ObjectSelector::LibraryTop(Box::new(1.into()))),
                    Effect::GrantPlay {
                        what: ObjectSelector::Moved,
                        until: PlayDuration::WhileInZone,
                        terms: Box::new(PlayTerms {
                            play_lands: true,
                            condition: Some(Condition::PutCounterOnSourceThisTurn {
                                kind: Some(CounterKind::Lore),
                            }),
                            ..PlayTerms::default()
                        }),
                    },
                ],
            ),
            (&[2, 3], gestalt),
        ],
        text_box,
    )
}

fn summon_fenrir() -> CardDefinition {
    let text_box = "Sacrifice after III.)\nI — Crescent Fang — Search your library for a basic land card, put it onto the battlefield tapped, then shuffle.\nII — Heavenward Howl — When you next cast a creature spell this turn, that creature enters with an additional +1/+1 counter on it.\nIII — Ecliptic Growl — Draw a card if you control the creature with the greatest power or tied for the greatest power.";
    let yours = || ObjectSelector::each_you_control(CardPredicate::creature());
    let greatest = |of: ObjectSelector| of.property(ObjectProperty::Power, Aggregate::Max);
    summon_saga(
        "fin.summon_fenrir",
        "93feb9d5-d004-4598-a448-b3488c869c05",
        "Summon: Fenrir",
        "{2}{G}",
        &["Wolf"],
        (3, 2),
        &[],
        [
            (
                &[1],
                vec![Effect::search_library(
                    CardPredicate::basic_land(),
                    1.into(),
                    vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                )],
            ),
            (
                &[2],
                vec![on_next_creature_spell(vec![Effect::until_end_of_turn(
                    ObjectSelector::Triggering,
                    Modification::replacement(ReplacementEffect::EntersWithCounters {
                        on: EntryScope::This,
                        kind: CounterKind::PlusOnePlusOne,
                        count: 1.into(),
                        condition: None,
                    }),
                )])],
            ),
            (
                &[3],
                vec![Effect::If {
                    condition: Condition::AllOf(vec![
                        Condition::at_least(yours().count(), 1),
                        Condition::compare(
                            greatest(yours()),
                            CompareOp::Ge,
                            greatest(ObjectSelector::each(ObjectClause::creature())),
                        ),
                    ]),
                    then: vec![Effect::draw_cards(1.into())],
                    otherwise: vec![],
                }],
            ),
        ],
        text_box,
    )
}

/// "{cost}, {T}: Exile this, then return it to the battlefield transformed
/// under its owner's control. Activate only as a sorcery."
fn dominant_awakening(mana: &str, tap: bool) -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse(mana),
        costs: tap
            .then(|| PaymentCost::source(How::Tapped))
            .into_iter()
            .collect(),
        restrictions: ActivationRestrictions::sorcery(),
        effects: Effect::exile_and_return_transformed(Some(PlayerSelector::Owner), None),
        ..Default::default()
    }
}

/// "Exile this, then return it to the battlefield (front face up)", for the
/// Saga that printed the chapter and no later appearance of its card.
fn exile_and_return_front_face_up() -> Vec<Effect> {
    vec![
        Effect::exile(ObjectSelector::This),
        Effect::move_to(ObjectSelector::Moved, ZoneType::Battlefield),
    ]
}

fn crystal_fragments() -> CardDefinition {
    let text_box = "Equipped creature gets +1/+1.\n{5}{W}{W}: Exile this Equipment, then return it to the battlefield transformed under its owner's control. Activate only as a sorcery.\nEquip {1}";
    let back_text = "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after III.)\nI, II \u{2014} Prevent all damage that would be dealt to creatures you control this turn.\nIII \u{2014} Tap all creatures your opponents control.\nFlying";
    let shelter = vec![Effect::until_end_of_turn(
        ObjectSelector::You,
        Modification::replacement(ReplacementEffect::ModifyDamage {
            source: DamageSource::any(),
            recipient: DamageRecipient::permanents(
                Whose::controlled_by(Actor::You),
                CardPredicate::creature(),
                false,
            ),
            combat: None,
            transform: DamageTransform::PreventAll,
        }),
    )];
    CardDefinition {
        key: "fin.crystal_fragments",
        scryfall_id: "5f51c853-949d-44e9-a3a2-02e1ce69a147",
        printed: PrintedCharacteristics {
            name: "Crystal Fragments".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: subtypes(&["Equipment"]),
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::pump(1, 1)],
            )],
            activated_abilities: vec![
                dominant_awakening("{5}{W}{W}", false),
                ActivatedAbilityDefinition::equip(ManaCost::parse("{1}")),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Summon: Alexander".into(),
            types: CardTypes::new([CardType::Enchantment, CardType::Creature]),
            subtypes: subtypes(&["Saga", "Construct"]),
            color_override: Some(Colors::from_iter([Color::White])),
            power: Some(4),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: chapter_abilities([
                (&[1, 2], shelter),
                (
                    &[3],
                    vec![Effect::tap(ObjectSelector::each(
                        ObjectClause::creature_opponent_controls(),
                    ))],
                ),
            ]),
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

/// A Dominant's legendary Saga face.
fn warden<const N: usize>(
    name: &str,
    subtype: &str,
    colors: &[Color],
    (power, toughness): (i32, i32),
    keywords: &[Keyword],
    chapters: [(&[u8], Vec<Effect>); N],
    text_box: &str,
) -> Box<PrintedCharacteristics> {
    Box::new(PrintedCharacteristics {
        name: name.into(),
        types: CardTypes::new([CardType::Enchantment, CardType::Creature]),
        supertypes: vec!["Legendary".into()],
        subtypes: subtypes(&["Saga", subtype]),
        color_override: Some(Colors::from_iter(colors.iter().copied())),
        power: Some(power),
        toughness: Some(toughness),
        keywords: Keywords::of(keywords),
        abilities: chapter_abilities(chapters),
        text_box: text_box.into(),
        ..Default::default()
    })
}

fn clive_ifrits_dominant() -> CardDefinition {
    let text_box = "When Clive enters, you may discard your hand, then draw cards equal to your devotion to red. (Each {R} in the mana costs of permanents you control counts toward your devotion to red.)\n{4}{R}{R}, {T}: Exile Clive, then return it to the battlefield transformed under its owner's control. Activate only as a sorcery.";
    let back_text = "(As this Saga enters and after your draw step, add a lore counter.)\nI \u{2014} Lunge \u{2014} Ifrit fights up to one other target creature.\nII, III \u{2014} Brimstone \u{2014} Add {R}{R}{R}{R}. If Ifrit has three or more lore counters on it, exile it, then return it to the battlefield (front face up).";
    let foe = TargetSpec::permanent(CardPredicate::creature());
    let brimstone = vec![
        Effect::add_mana(Mana::parse("RRRR")),
        Effect::If {
            condition: Condition::at_least(
                ObjectSelector::This
                    .property(ObjectProperty::Counters(CounterKind::Lore), Aggregate::Sum),
                3,
            ),
            then: exile_and_return_front_face_up(),
            otherwise: vec![],
        },
    ];
    CardDefinition {
        key: "fin.clive_ifrits_dominant",
        scryfall_id: "9a069e96-2786-493d-aca8-f70611435dbe",
        printed: legendary(PrintedCharacteristics {
            name: "Clive, Ifrit's Dominant".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes(&["Human", "Noble", "Warrior"]),
            power: Some(5),
            toughness: Some(5),
            abilities: vec![Ability::enters(vec![Effect::OptionalPayment {
                cost: PaymentCost::Mana(ManaCost::default()),
                if_paid: vec![
                    Effect::DiscardHand {
                        who: PlayerSelector::You,
                    },
                    Effect::draw_cards(EffectValue::Devotion {
                        who: PlayerSelector::You,
                        colors: Colors::from_iter([Color::Red]),
                    }),
                ],
                if_declined: vec![],
            }])],
            activated_abilities: vec![dominant_awakening("{4}{R}{R}", true)],
            text_box: text_box.into(),
            ..Default::default()
        }),
        back_face: Some(warden(
            "Ifrit, Warden of Inferno",
            "Demon",
            &[Color::Red],
            (9, 9),
            &[],
            [
                (
                    &[1],
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement {
                            min: 0,
                            ..TargetRequirement::another(foe.clone())
                        },
                        effects: vec![Effect::Fight {
                            first: ObjectSelector::This,
                            second: ObjectSelector::Target(foe),
                        }],
                    }],
                ),
                (&[2, 3], brimstone),
            ],
            back_text,
        )),
    }
}

fn joshua_phoenixs_dominant() -> CardDefinition {
    let text_box = "When Joshua enters, discard up to two cards, then draw that many cards.\n{3}{R}{W}, {T}: Exile Joshua, then return it to the battlefield transformed under its owner's control. Activate only as a sorcery.";
    let back_text = "(As this Saga enters and after your draw step, add a lore counter.)\nI, II \u{2014} Rising Flames \u{2014} Phoenix deals 2 damage to each opponent.\nIII \u{2014} Flames of Rebirth \u{2014} Return any number of target creature cards with total mana value 6 or less from your graveyard to the battlefield. Exile Phoenix, then return it to the battlefield (front face up).\nFlying, lifelink";
    let flames = vec![Effect::DealDamageToPlayer {
        by: None,
        player: PlayerSelector::EachOpponent,
        amount: 2.into(),
    }];
    let fallen = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    let mut rebirth = vec![Effect::TargetClause {
        requirement: TargetRequirement {
            min: 0,
            max: TargetRequirement::ANY_NUMBER,
            total_mana_value_at_most: Some(6.into()),
            ..TargetRequirement::one(fallen.clone())
        },
        effects: vec![Effect::move_to(
            ObjectSelector::Targets(fallen),
            ZoneType::Battlefield,
        )],
    }];
    rebirth.extend(exile_and_return_front_face_up());
    CardDefinition {
        key: "fin.joshua_phoenixs_dominant",
        scryfall_id: "457fdbb9-5439-460f-8e37-176f8919362c",
        printed: legendary(PrintedCharacteristics {
            name: "Joshua, Phoenix's Dominant".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes(&["Human", "Noble", "Wizard"]),
            power: Some(3),
            toughness: Some(4),
            abilities: vec![Ability::enters(vec![Effect::discard_draw(2, 1)])],
            activated_abilities: vec![dominant_awakening("{3}{R}{W}", true)],
            text_box: text_box.into(),
            ..Default::default()
        }),
        back_face: Some(warden(
            "Phoenix, Warden of Fire",
            "Phoenix",
            &[Color::Red, Color::White],
            (4, 4),
            &[Keyword::Flying, Keyword::Lifelink],
            [(&[1, 2], flames), (&[3], rebirth)],
            back_text,
        )),
    }
}

fn firion_wild_rose_warrior() -> CardDefinition {
    let text_box = "Equipped creatures you control have haste.\nWhenever a nontoken Equipment you control enters, create a token that's a copy of it, except it has \"This Equipment's equip abilities cost {2} less to activate.\" Sacrifice that token at the beginning of the next upkeep.";
    let equipment = CardPredicate {
        subtype: Some("Equipment".into()),
        ..CardPredicate::nontoken()
    };
    typed_card(
        "fin.firion_wild_rose_warrior",
        "98366937-d15b-4a66-b9f6-878d50b63871",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Firion, Wild Rose Warrior".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            subtypes: subtypes(&["Human", "Rebel", "Warrior"]),
            power: Some(3),
            toughness: Some(3),
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::you_control(CardPredicate {
                    equipped: true,
                    ..CardPredicate::creature()
                }),
                condition: None,
                keywords: Keywords::of(&[Keyword::Haste]),
            })],
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(equipment),
                vec![
                    Effect::CreateTokenCopy {
                        count: EffectValue::Fixed(1),
                        of: ObjectSelector::Triggering,
                        exceptions: vec![CopyException::GrantStatic(Box::new(
                            CostModification::reduce(
                                CostSubject::ThisActivated {
                                    ability: Some(ActivatedKind::Equip),
                                },
                                2,
                            )
                            .into(),
                        ))],
                        tapped: false,
                        tapped_and_attacking: false,
                    },
                    Effect::CreateDelayedTrigger {
                        intervening_if: None,
                        x: None,
                        remember: Some(ObjectSelector::CreatedThisWay),
                        event: DelayedEvent::Upkeep,
                        frequency: DelayedFrequency::Once,
                        expiry: DelayedExpiry::Never,
                        program: vec![Effect::Sacrifice {
                            who: PlayerSelector::You,
                            what: ObjectSelector::Remembered,
                            optional: false,
                            exploit: false,
                        }]
                        .into(),
                    },
                ],
            )],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn sin_spiras_punishment() -> CardDefinition {
    let text_box = "Flying\nWhenever Sin enters or attacks, exile a permanent card from your graveyard at random, then create a tapped token that's a copy of that card. If the exiled card is a land card, repeat this process.";
    let land = CardPredicate::card_type(CardType::Land);
    let process = || {
        vec![Effect::RepeatWhile {
            effects: vec![Effect::SelectCards {
                from: ObjectSelector::Zone(ZoneType::Graveyard),
                predicate: CardPredicate::permanent(),
                max_total_mana_value: None,
                slots: Vec::new(),
                max_mana_value: None,
                min: 1,
                max: 1.into(),
                may: false,
                distinct_names: false,
                random: true,
                effects: vec![
                    Effect::exile(ObjectSelector::Selected),
                    Effect::CreateTokenCopy {
                        count: EffectValue::Fixed(1),
                        of: ObjectSelector::Moved,
                        exceptions: vec![],
                        tapped: true,
                        tapped_and_attacking: false,
                    },
                ],
                if_declined: vec![],
            }],
            condition: Condition::at_least(ObjectSelector::Moved.matching(land.clone()).count(), 1),
        }]
    };
    typed_card(
        "fin.sin_spiras_punishment",
        "659be746-bd31-4a70-8cec-7798da78b0b5",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Sin, Spira's Punishment".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}{G}{U}")),
            subtypes: subtypes(&["Leviathan", "Avatar"]),
            power: Some(7),
            toughness: Some(7),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(process()), attack_trigger(process())],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn summon_knights_of_round() -> CardDefinition {
    let text_box = "Sacrifice after V.)\nI, II, III, IV \u{2014} Create three 2/2 white Knight creature tokens.\nV \u{2014} Ultimate End \u{2014} Other creatures you control get +2/+2 until end of turn. Put an indestructible counter on each of them.\nIndestructible";
    let others = || ObjectSelector::each_other_you_control(CardPredicate::creature());
    summon_saga(
        "fin.summon_knights_of_round",
        "44d23652-077e-4c1f-b640-b284685db911",
        "Summon: Knights of Round",
        "{6}{W}{W}",
        &["Knight"],
        (3, 3),
        &[Keyword::Indestructible],
        [
            (
                &[1, 2, 3, 4],
                vec![Effect::create_tokens("token.knight_2_2_w", 3)],
            ),
            (
                &[5],
                vec![
                    Effect::until_end_of_turn(others(), Modification::pump(2, 2)),
                    Effect::put_counters(others(), CounterKind::Indestructible, 1),
                ],
            ),
        ],
        text_box,
    )
}

fn sidequest_play_blitzball() -> CardDefinition {
    let text_box = "At the beginning of combat on your turn, target creature you control gets +2/+0 until end of turn.\nAt the end of combat on your turn, if a player was dealt 6 or more combat damage this turn, transform this enchantment, then attach it to a creature you control.";
    let back_text =
        "Double Overdrive \u{2014} Equipped creature gets +2/+0 and has double strike.\nEquip {3}";
    let creature = TargetSpec::creature_you_control();
    CardDefinition {
        key: "fin.sidequest_play_blitzball",
        scryfall_id: "31e2ad37-73cf-4858-8a3a-fc1165cd21a7",
        printed: PrintedCharacteristics {
            name: "Sidequest: Play Blitzball".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                    intervening_if: None,
                    program: vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(creature.clone()),
                        effects: vec![Effect::until_end_of_turn(
                            ObjectSelector::Target(creature),
                            Modification::pump(2, 0),
                        )],
                    }]
                    .into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::EndOfCombat, Actor::You),
                    intervening_if: Some(Condition::at_least(
                        EffectValue::TurnHistory {
                            who: PlayerSelector::EachPlayer,
                            count: TurnCount::CombatDamageTaken,
                            turn: HistoryTurn::ThisTurn,
                            aggregate: Aggregate::Max,
                        },
                        6,
                    )),
                    program: vec![
                        Effect::transform_this(),
                        Effect::Attach {
                            attachment: ObjectSelector::This,
                            what: ObjectSelector::chosen(CardPredicate::creature()),
                            optional: false,
                        },
                    ]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "World Champion, Celestial Weapon".into(),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Equipment"]),
            color_override: Some(Colors::from_iter([Color::Red])),
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::pump(2, 0),
                    Modification::AddKeywords(Keywords::of(&[Keyword::DoubleStrike])),
                ],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{3}"))],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn the_emperor_of_palamecia() -> CardDefinition {
    let text_box = "{T}: Add {U} or {R}. Spend this mana only to cast a noncreature spell.\nWhenever you cast a noncreature spell, if at least four mana was spent to cast it, put a +1/+1 counter on The Emperor of Palamecia. Then if it has three or more +1/+1 counters on it, transform it.";
    let back_text = "Starfall \u{2014} Whenever The Lord Master of Hell attacks, it deals X damage to each opponent, where X is the number of noncreature, nonland cards in your graveyard.";
    let restriction = ManaRestriction::only_predicates(
        [SpendPredicate::Spell(CardPredicate::noncreature())].into(),
    );
    let counters = || {
        ObjectSelector::This.property(
            ObjectProperty::Counters(CounterKind::PlusOnePlusOne),
            Aggregate::Sum,
        )
    };
    let legend = PrintedCharacteristics {
        supertypes: vec!["Legendary".into()],
        types: CardTypes::new([CardType::Creature]),
        ..Default::default()
    };
    CardDefinition {
        key: "fin.the_emperor_of_palamecia",
        scryfall_id: "3d75e8fd-6139-4b10-9ce3-195b47d72e0c",
        printed: PrintedCharacteristics {
            name: "The Emperor of Palamecia".into(),
            mana_cost: Some(ManaCost::parse("{U}{R}")),
            subtypes: subtypes(&["Human", "Noble", "Wizard"]),
            power: Some(2),
            toughness: Some(2),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::mana_choice([
                    Mana::restricted_to(restriction.clone(), [0, 1, 0, 0, 0, 0]),
                    Mana::restricted_to(restriction, [0, 0, 0, 1, 0, 0]),
                ])],
                ..Default::default()
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                intervening_if: Some(Condition::at_least(
                    ObjectSelector::Triggering.property(ObjectProperty::ManaSpent, Aggregate::Sum),
                    4,
                )),
                program: vec![
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                    Effect::If {
                        condition: Condition::at_least(counters(), 3),
                        then: vec![Effect::transform_this()],
                        otherwise: vec![],
                    },
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..legend.clone()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "The Lord Master of Hell".into(),
            subtypes: subtypes(&["Demon", "Noble", "Wizard"]),
            power: Some(3),
            toughness: Some(3),
            color_override: Some(Colors::from_iter([Color::Blue, Color::Red])),
            abilities: vec![attack_trigger(vec![Effect::DealDamageToPlayer {
                by: None,
                player: PlayerSelector::EachOpponent,
                amount: ObjectSelector::Zone(ZoneType::Graveyard)
                    .matching(
                        CardPredicate::noncreature()
                            .and_not(CardPredicate::card_type(CardType::Land)),
                    )
                    .count(),
            }])],
            text_box: back_text.into(),
            ..legend
        })),
    }
}

fn crystal_spell_discount(color: Color) -> StaticAbility {
    CostModification::reduce(
        CostSubject::spells(CardPredicate {
            colors_any: vec![color],
            ..Default::default()
        }),
        1,
    )
    .into()
}

fn the_fire_crystal() -> CardDefinition {
    let text_box = "Red spells you cast cost {1} less to cast.\nCreatures you control have haste.\n{4}{R}{R}, {T}: Create a token that's a copy of target creature you control. Sacrifice it at the beginning of the next end step.";
    CardDefinition {
        key: "fin.the_fire_crystal",
        scryfall_id: "ea430b17-2014-4b8e-b53f-43bcfc06f7cd",
        printed: PrintedCharacteristics {
            name: "The Fire Crystal".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{R}")),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            statics: vec![
                crystal_spell_discount(Color::Red),
                StaticAbility::KeywordGrant(StaticKeywordGrant {
                    scope: StaticScope::you_control(CardPredicate::creature()),
                    condition: None,
                    keywords: Keywords::of(&[Keyword::Haste]),
                }),
            ],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}{R}{R}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![
                    Effect::create_token_copies(
                        ObjectSelector::Target(TargetSpec::creature_you_control()),
                        1,
                    ),
                    Effect::CreateDelayedTrigger {
                        intervening_if: None,
                        x: None,
                        remember: Some(ObjectSelector::CreatedThisWay),
                        event: DelayedEvent::EndStep { your_turn: false },
                        frequency: DelayedFrequency::Once,
                        expiry: DelayedExpiry::Never,
                        program: vec![Effect::Sacrifice {
                            who: PlayerSelector::You,
                            what: ObjectSelector::Remembered,
                            optional: false,
                            exploit: false,
                        }]
                        .into(),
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

fn relms_sketching() -> CardDefinition {
    CardDefinition {
        key: "fin.relms_sketching",
        scryfall_id: "6aedac12-3714-4a81-bd4d-1d2555c66f78",
        printed: PrintedCharacteristics {
            name: "Relm's Sketching".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::create_token_copies(
                ObjectSelector::Target(TargetSpec::permanent(CardPredicate {
                    card_types_any: vec![CardType::Artifact, CardType::Creature, CardType::Land],
                    ..Default::default()
                })),
                1,
            )],
            text_box: "Create a token that's a copy of target artifact, creature, or land.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// A card of exactly these types.
fn typed_card<const N: usize>(
    key: &'static str,
    scryfall_id: &'static str,
    types: [CardType; N],
    printed: PrintedCharacteristics,
) -> CardDefinition {
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            types: CardTypes::new(types),
            ..printed
        },
        ..Default::default()
    }
}

fn subtypes(names: &[&str]) -> Vec<String> {
    names.iter().map(|&name| name.into()).collect()
}

fn dies_trigger(effects: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::dies(TriggerSubject::This),
        intervening_if: None,
        program: effects.into(),
    }
}

fn each_opponent(effects: Vec<Effect>) -> Effect {
    Effect::ForPlayer {
        player: PlayerSelector::EachOpponent,
        effects,
    }
}

fn coeurl() -> CardDefinition {
    typed_card(
        "fin.coeurl",
        "7604b534-5480-42fa-bc36-bbae730f8582",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Coeurl".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            subtypes: subtypes(&["Cat", "Beast"]),
            power: Some(2),
            toughness: Some(2),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                mana_cost: ManaCost::parse("{1}{W}"),
                effects: vec![Effect::tap(ObjectSelector::Target(TargetSpec::permanent(
                    CardPredicate::creature()
                        .and_not(CardPredicate::card_type(CardType::Enchantment)),
                )))],
                ..Default::default()
            }],
            text_box: "{1}{W}, {T}: Tap target nonenchantment creature.".into(),
            ..Default::default()
        },
    )
}

fn the_crystals_chosen() -> CardDefinition {
    let text_box = "Create four 1/1 colorless Hero creature tokens. Then put a +1/+1 counter on each creature you control.";
    typed_card(
        "fin.the_crystals_chosen",
        "d4df4373-0ee6-44e3-81c6-0881c070014c",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "The Crystal's Chosen".into(),
            mana_cost: Some(ManaCost::parse("{5}{W}{W}")),
            spell_effects: vec![
                Effect::create_tokens("token.hero", 4),
                Effect::put_counters(
                    ObjectSelector::each_you_control(CardPredicate::creature()),
                    CounterKind::PlusOnePlusOne,
                    1,
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn dwarven_castle_guard() -> CardDefinition {
    typed_card(
        "fin.dwarven_castle_guard",
        "e17c0d27-e88d-4ba9-acbb-3f916cee3d7e",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Dwarven Castle Guard".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            subtypes: subtypes(&["Dwarf", "Soldier"]),
            power: Some(2),
            toughness: Some(1),
            abilities: vec![dies_trigger(vec![Effect::create_tokens("token.hero", 1)])],
            text_box: "When this creature dies, create a 1/1 colorless Hero creature token.".into(),
            ..Default::default()
        },
    )
}

fn moogles_valor() -> CardDefinition {
    let text_box = "For each creature you control, create a 1/2 white Moogle creature token with lifelink. Then creatures you control gain indestructible until end of turn.";
    let yours = || ObjectSelector::each_you_control(CardPredicate::creature());
    typed_card(
        "fin.moogles_valor",
        "caa838a7-60a9-4791-af5b-194f7574c4c8",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Moogles' Valor".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}{W}")),
            spell_effects: vec![
                Effect::create_tokens("token.moogle", yours().count()),
                Effect::until_end_of_turn(
                    yours(),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn ultima() -> CardDefinition {
    let text_box = "Destroy all artifacts and creatures. End the turn. (Exile all spells and abilities from the stack, including this card. The player whose turn it is discards down to their maximum hand size. Damage wears off, and \"this turn\" and \"until end of turn\" effects end.)";
    typed_card(
        "fin.ultima",
        "39504a0e-f63f-4907-afd7-c4492f6b8a3b",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Ultima".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}{W}")),
            spell_effects: vec![
                Effect::destroy(ObjectSelector::each(ObjectClause::permanent(
                    CardPredicate {
                        card_types_any: vec![CardType::Artifact, CardType::Creature],
                        ..Default::default()
                    },
                ))),
                Effect::EndTheTurn,
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn dragoons_wyvern() -> CardDefinition {
    let text_box = "Flying\nWhen this creature enters, create a 1/1 colorless Hero creature token.";
    typed_card(
        "fin.dragoons_wyvern",
        "d92bce20-308e-4841-aaf8-8e20698292e7",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Dragoon's Wyvern".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            subtypes: subtypes(&["Drake"]),
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.hero",
                1,
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn magic_damper() -> CardDefinition {
    let text_box =
        "Target creature you control gets +1/+1 and gains hexproof until end of turn. Untap it.";
    let target = || ObjectSelector::Target(TargetSpec::creature_you_control());
    let mut spell_effects =
        Effect::pump_and_grant_until_end_of_turn(target(), 1, 1, Keyword::Hexproof);
    spell_effects.push(Effect::untap(target()));
    typed_card(
        "fin.magic_damper",
        "44921b2e-5938-4f63-92b9-0b719a2f8c68",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Magic Damper".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            spell_effects,
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn hecteyes() -> CardDefinition {
    typed_card(
        "fin.hecteyes",
        "8680d052-c07b-4d9b-bda9-b5f69f44f424",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Hecteyes".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            subtypes: subtypes(&["Ooze", "Horror"]),
            power: Some(1),
            toughness: Some(1),
            abilities: vec![Ability::enters(vec![each_opponent(
                vec![Effect::discard()],
            )])],
            text_box: "When this creature enters, each opponent discards a card.".into(),
            ..Default::default()
        },
    )
}

fn malboro() -> CardDefinition {
    let text_box = "Bad Breath — When this creature enters, each opponent discards a card, loses 2 life, and exiles the top three cards of their library.\nSwampcycling {2} ({2}, Discard this card: Search your library for a Swamp card, reveal it, put it into your hand, then shuffle.)";
    typed_card(
        "fin.malboro",
        "e46d8048-03ce-4e07-ba24-f41ba6140a4e",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Malboro".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}{B}")),
            subtypes: subtypes(&["Plant", "Horror"]),
            power: Some(4),
            toughness: Some(4),
            abilities: vec![Ability::enters(vec![
                each_opponent(vec![Effect::discard()]),
                Effect::LoseLife {
                    player: PlayerSelector::EachOpponent,
                    amount: 2.into(),
                },
                each_opponent(vec![Effect::exile(ObjectSelector::LibraryTop(Box::new(
                    EffectValue::Fixed(3),
                )))]),
            ])],
            activated_abilities: vec![ActivatedAbilityDefinition::typecycling(
                ManaCost::parse("{2}"),
                CardPredicate::subtype("Swamp"),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn overkill() -> CardDefinition {
    typed_card(
        "fin.overkill",
        "ae075e71-d33d-4d6c-b4a5-0b47dd6fd196",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Overkill".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            spell_effects: vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                Modification::pump(0, -9999),
            )],
            text_box: "Target creature gets -0/-9999 until end of turn.".into(),
            ..Default::default()
        },
    )
}

fn sephiroths_intervention() -> CardDefinition {
    typed_card(
        "fin.sephiroths_intervention",
        "cf7df82f-937a-443f-813f-2bcc6944c5c0",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Sephiroth's Intervention".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            spell_effects: vec![
                Effect::destroy(ObjectSelector::Target(TargetSpec::creature())),
                Effect::gain_life(2),
            ],
            text_box: "Destroy target creature. You gain 2 life.".into(),
            ..Default::default()
        },
    )
}

fn shinra_reinforcements() -> CardDefinition {
    let text_box = "When this creature enters, mill three cards and you gain 3 life. (To mill three cards, put the top three cards of your library into your graveyard.)";
    typed_card(
        "fin.shinra_reinforcements",
        "7367b257-1a8c-4593-a307-7116e36e0342",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Shinra Reinforcements".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            subtypes: subtypes(&["Human", "Soldier"]),
            power: Some(2),
            toughness: Some(3),
            abilities: vec![Ability::enters(vec![
                Effect::MillCards {
                    count: EffectValue::Fixed(3),
                    target: None,
                    player: None,
                },
                Effect::gain_life(3),
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn undercity_dire_rat() -> CardDefinition {
    let text_box = "Rat Tail — When this creature dies, create a Treasure token. (It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")";
    typed_card(
        "fin.undercity_dire_rat",
        "274788f4-fbf3-4a15-bdc0-f513a2fde30d",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Undercity Dire Rat".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            subtypes: subtypes(&["Rat"]),
            power: Some(2),
            toughness: Some(2),
            abilities: vec![dies_trigger(vec![Effect::create_tokens(
                "token.treasure",
                1,
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn hill_gigas() -> CardDefinition {
    let text_box = "Trample, haste\nMountaincycling {2} ({2}, Discard this card: Search your library for a Mountain card, reveal it, put it into your hand, then shuffle.)";
    typed_card(
        "fin.hill_gigas",
        "2a8b3e1e-5c10-4360-ac1c-83b2e026278c",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Hill Gigas".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}{R}")),
            subtypes: subtypes(&["Giant"]),
            power: Some(5),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Trample, Keyword::Haste]),
            activated_abilities: vec![ActivatedAbilityDefinition::typecycling(
                ManaCost::parse("{2}"),
                CardPredicate::subtype("Mountain"),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn sabotender() -> CardDefinition {
    let text_box = "Reach\nLandfall — Whenever a land you control enters, this creature deals 1 damage to each opponent.";
    typed_card(
        "fin.sabotender",
        "12df1295-8b08-4c8e-bac9-55b4f514c0be",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Sabotender".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            subtypes: subtypes(&["Plant"]),
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Reach]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::card_type(CardType::Land)),
                vec![Effect::DealDamageToPlayer {
                    player: PlayerSelector::EachOpponent,
                    amount: 1.into(),
                    by: None,
                }],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn balamb_t_rexaur() -> CardDefinition {
    let text_box = "Trample\nWhen this creature enters, you gain 3 life.\nForestcycling {2} ({2}, Discard this card: Search your library for a Forest card, reveal it, put it into your hand, then shuffle.)";
    typed_card(
        "fin.balamb_t_rexaur",
        "e5857b1b-73bc-458e-b26b-7ed8bef785f3",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Balamb T-Rexaur".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}{G}")),
            subtypes: subtypes(&["Dinosaur"]),
            power: Some(6),
            toughness: Some(6),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::enters(vec![Effect::gain_life(3)])],
            activated_abilities: vec![ActivatedAbilityDefinition::typecycling(
                ManaCost::parse("{2}"),
                CardPredicate::subtype("Forest"),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn blitzball_shot() -> CardDefinition {
    typed_card(
        "fin.blitzball_shot",
        "ec8ab637-3d7d-4712-9f83-8920f808f715",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Blitzball Shot".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            spell_effects: Effect::pump_and_grant_until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                3,
                3,
                Keyword::Trample,
            ),
            text_box: "Target creature gets +3/+3 and gains trample until end of turn.".into(),
            ..Default::default()
        },
    )
}

fn goobbue_gardener() -> CardDefinition {
    typed_card(
        "fin.goobbue_gardener",
        "b7c3544a-5dd5-423e-8a40-ac4803db8adc",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Goobbue Gardener".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            subtypes: subtypes(&["Plant", "Beast"]),
            power: Some(1),
            toughness: Some(3),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("G"),
            }],
            text_box: "{T}: Add {G}.".into(),
            ..Default::default()
        },
    )
}

fn a_realm_reborn() -> CardDefinition {
    let tap_any_color = ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::any_color_mana()],
        ..Default::default()
    };
    typed_card(
        "fin.a_realm_reborn",
        "d1af74e4-38d5-44b5-85e1-4d13f6970453",
        [CardType::Enchantment],
        PrintedCharacteristics {
            name: "A Realm Reborn".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}{G}")),
            statics: vec![StaticAbility::continuous(
                StaticScope::other_you_control(CardPredicate::permanent()),
                None,
                vec![Modification::GrantActivated(Box::new(tap_any_color))],
            )],
            text_box: "Other permanents you control have \"{T}: Add one mana of any color.\""
                .into(),
            ..Default::default()
        },
    )
}

fn tap_source() -> Vec<PaymentCost> {
    vec![PaymentCost::source(How::Tapped)]
}

fn instant_ramen() -> CardDefinition {
    let text_box = "Flash\nWhen this artifact enters, draw a card.\n{2}, {T}, Sacrifice this artifact: You gain 3 life.";
    typed_card(
        "fin.instant_ramen",
        "ef7011f4-fc08-4b15-973d-d15357cbe744",
        [CardType::Artifact],
        PrintedCharacteristics {
            name: "Instant Ramen".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            subtypes: subtypes(&["Food"]),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::enters(vec![Effect::draw_cards(1.into())])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                ],
                effects: vec![Effect::gain_life(3)],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn iron_giant() -> CardDefinition {
    typed_card(
        "fin.iron_giant",
        "e48cf6d5-4d32-4b66-80be-3495ecd3e906",
        [CardType::Artifact, CardType::Creature],
        PrintedCharacteristics {
            name: "Iron Giant".into(),
            mana_cost: Some(ManaCost::parse("{7}")),
            subtypes: subtypes(&["Demon"]),
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Vigilance, Keyword::Trample]),
            power: Some(6),
            toughness: Some(6),
            text_box: "Reach, vigilance, trample".into(),
            ..Default::default()
        },
    )
}

fn pupu_ufo() -> CardDefinition {
    let text_box = "Flying\n{T}: You may put a land card from your hand onto the battlefield.\n{3}: Until end of turn, this creature's base power becomes equal to the number of Towns you control.";
    typed_card(
        "fin.pupu_ufo",
        "989b52f7-d8a5-4488-9a5d-f14a1d48686d",
        [CardType::Artifact, CardType::Creature],
        PrintedCharacteristics {
            name: "PuPu UFO".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            subtypes: subtypes(&["Construct", "Alien"]),
            keywords: Keywords::of(&[Keyword::Flying]),
            power: Some(0),
            toughness: Some(4),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: tap_source(),
                    effects: vec![Effect::select_cards(
                        ObjectSelector::Zone(ZoneType::Hand),
                        CardPredicate::card_type(CardType::Land),
                        0,
                        1.into(),
                        vec![Effect::put_onto_battlefield(
                            ObjectSelector::Selected,
                            false,
                        )],
                        vec![],
                    )],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{3}"),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::SetBasePt {
                            power: Some(
                                ObjectSelector::each_you_control(CardPredicate::subtype("Town"))
                                    .count(),
                            ),
                            toughness: None,
                        },
                    )],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn ring_of_the_lucii() -> CardDefinition {
    let text_box = "{T}: Add {C}{C}.\n{2}, {T}, Pay 1 life: Tap target nonland permanent.";
    typed_card(
        "fin.ring_of_the_lucii",
        "75761f1e-9449-4c58-8265-8abac71dafc1",
        [CardType::Artifact],
        PrintedCharacteristics {
            name: "Ring of the Lucii".into(),
            mana_cost: Some(ManaCost::parse("{4}")),
            supertypes: vec!["legendary".into()],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("CC"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![PaymentCost::source(How::Tapped), PaymentCost::Life(1)],
                effects: vec![Effect::tap(ObjectSelector::Target(TargetSpec::permanent(
                    CardPredicate::nonland(),
                )))],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

/// A `Land — Town`.
fn town(
    key: &'static str,
    scryfall_id: &'static str,
    printed: PrintedCharacteristics,
) -> CardDefinition {
    let printed = PrintedCharacteristics {
        subtypes: subtypes(&["Town"]),
        ..printed
    };
    typed_card(key, scryfall_id, [CardType::Land], printed)
}

fn adventurers_inn() -> CardDefinition {
    town(
        "fin.adventurers_inn",
        "f0da2ee1-986e-4cbf-92eb-d96fdb572ca5",
        PrintedCharacteristics {
            name: "Adventurer's Inn".into(),
            abilities: vec![Ability::enters(vec![Effect::gain_life(2)])],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("C"),
            }],
            text_box: "When this land enters, you gain 2 life.\n{T}: Add {C}.".into(),
            ..Default::default()
        },
    )
}

fn capital_city() -> CardDefinition {
    let text_box = "{T}: Add {C}.\n{1}, {T}: Add one mana of any color.\nCycling {2} ({2}, Discard this card: Draw a card.)";
    town(
        "fin.capital_city",
        "f73ce8ec-c916-48eb-ae20-c0d6d03d7145",
        PrintedCharacteristics {
            name: "Capital City".into(),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("C"),
            }],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{1}"),
                    costs: tap_source(),
                    effects: vec![Effect::any_color_mana()],
                    ..Default::default()
                },
                ActivatedAbilityDefinition::cycling(ManaCost::parse("{2}")),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn crossroads_village() -> CardDefinition {
    let text_box = "This land enters tapped. As it enters, choose a color.\n{T}: Add one mana of the chosen color.";
    town(
        "fin.crossroads_village",
        "64db46d4-f91f-49cc-971c-b8e19f0c4ea9",
        PrintedCharacteristics {
            name: "Crossroads Village".into(),
            replacement_effects: vec![
                ReplacementEffect::enters_tapped(),
                ReplacementEffect::AsEntersChoose {
                    kind: EntryChoiceKind::Color,
                    look_at_opponent_hand: false,
                },
            ],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: tap_source(),
                effects: vec![Effect::AddOneColorManaValue {
                    amount: 1.into(),
                    chosen_color: true,
                    restriction: None,
                    creature_purposes: vec![],
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

/// The FIN tapped dual Towns: "This land enters tapped. {T}: Add {C1} or {C2}."
fn fin_tapped_dual_town(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    colors: [&str; 2],
) -> CardDefinition {
    let [first, second] = colors;
    town(
        key,
        scryfall_id,
        PrintedCharacteristics {
            name: name.into(),
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: tap_source(),
                effects: vec![Effect::mana_choice(colors.map(Mana::parse))],
                ..Default::default()
            }],
            text_box: format!("This land enters tapped.\n{{T}}: Add {{{first}}} or {{{second}}}.")
                .into(),
            ..Default::default()
        },
    )
}

fn baron_airship_kingdom() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.baron_airship_kingdom",
        "6e4bf840-802d-47d5-bffd-8ba495e19cf6",
        "Baron, Airship Kingdom",
        ["U", "R"],
    )
}

fn gohn_town_of_ruin() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.gohn_town_of_ruin",
        "99582781-613e-4a33-aec7-7569b4a961aa",
        "Gohn, Town of Ruin",
        ["B", "G"],
    )
}

fn gongaga_reactor_town() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.gongaga_reactor_town",
        "7beccfa6-3e4b-4460-954e-870cb39e462d",
        "Gongaga, Reactor Town",
        ["R", "G"],
    )
}

fn guadosalam_farplane_gateway() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.guadosalam_farplane_gateway",
        "dfcbc131-fd50-4908-b539-c8e52bb70c58",
        "Guadosalam, Farplane Gateway",
        ["G", "U"],
    )
}

fn insomnia_crown_city() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.insomnia_crown_city",
        "07fca511-a65c-4779-82c0-9215b0dcd068",
        "Insomnia, Crown City",
        ["W", "B"],
    )
}

fn rabanastre_royal_city() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.rabanastre_royal_city",
        "c44c9bbe-f4c6-41cf-b3c3-b943f4011bc1",
        "Rabanastre, Royal City",
        ["R", "W"],
    )
}

fn sharlayan_nation_of_scholars() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.sharlayan_nation_of_scholars",
        "7a745b5e-cdb8-4d05-ac5c-87be69536da6",
        "Sharlayan, Nation of Scholars",
        ["W", "U"],
    )
}

fn treno_dark_city() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.treno_dark_city",
        "f6285535-bc44-4274-a886-b14d7c7aaba8",
        "Treno, Dark City",
        ["U", "B"],
    )
}

fn vector_imperial_capital() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.vector_imperial_capital",
        "10e5648e-4884-41e3-95f8-c76f6bca01e2",
        "Vector, Imperial Capital",
        ["B", "R"],
    )
}

fn windurst_federation_center() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.windurst_federation_center",
        "c74024bd-b383-468d-9cf5-d112a29f6457",
        "Windurst, Federation Center",
        ["G", "W"],
    )
}

fn memories_returning() -> CardDefinition {
    let text_box = "Reveal the top five cards of your library. Put one of them into your hand. Then choose an opponent. They put one on the bottom of your library. Then you put one into your hand. Then they put one on the bottom of your library. Put the other into your hand.\nFlashback {7}{U}{U}";
    let to_hand = || Effect::move_to(ObjectSelector::Selected, ZoneType::Hand);
    let to_bottom = || Effect::put_in_library(ObjectSelector::Selected, LibraryEnd::Bottom);
    let opponent_buries = |then: Effect| Effect::OpponentChoosesRevealed {
        from: ObjectSelector::Unselected,
        count: 1,
        effects: vec![to_bottom(), then],
    };
    let take_one = |from: ObjectSelector, then: Effect| {
        Effect::select_cards(
            from,
            CardPredicate::default(),
            1,
            1.into(),
            vec![to_hand(), then],
            Vec::new(),
        )
    };
    let last = opponent_buries(Effect::move_to(ObjectSelector::Unselected, ZoneType::Hand));
    let second = opponent_buries(take_one(ObjectSelector::Unselected, last));
    CardDefinition {
        key: "fin.memories_returning",
        scryfall_id: "a753abfc-35d3-4faf-ab35-3b51aa778174",
        printed: PrintedCharacteristics {
            name: "Memories Returning".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::Reveal {
                    what: ObjectSelector::LibraryTop(Box::new(5.into())),
                },
                take_one(ObjectSelector::LibraryTop(Box::new(5.into())), second),
            ],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{7}{U}{U}"),
                extra: Vec::new(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn choco_seeker_of_paradise() -> CardDefinition {
    let text_box = "Whenever one or more Birds you control attack, look at that many cards from the top of your library. You may put one of them into your hand. Then put any number of land cards from among them onto the battlefield tapped and the rest into your graveyard.\nLandfall — Whenever a land you control enters, Choco gets +1/+0 until end of turn.";
    let rest = || Effect::move_to(ObjectSelector::Unselected, ZoneType::Graveyard);
    let lands = Effect::select_cards(
        ObjectSelector::Unselected,
        CardPredicate::card_type(CardType::Land),
        0,
        ObjectSelector::Unselected.count(),
        vec![
            Effect::put_onto_battlefield(ObjectSelector::Selected, true),
            rest(),
        ],
        vec![rest()],
    );
    CardDefinition {
        key: "fin.choco_seeker_of_paradise",
        scryfall_id: "409c305a-52dc-4538-8e72-efcd568eaf49",
        printed: PrintedCharacteristics {
            name: "Choco, Seeker of Paradise".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}{W}{U}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Bird".into()],
            power: Some(3),
            toughness: Some(5),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::attacks(
                        TriggerSubject::you_control(CardPredicate::subtype("Bird")),
                        Per::Batch,
                    ),
                    intervening_if: None,
                    program: vec![Effect::select_cards(
                        ObjectSelector::LibraryTop(Box::new(EffectValue::TriggeringAmount)),
                        CardPredicate::default(),
                        0,
                        1.into(),
                        vec![
                            Effect::put_in_hand_unrevealed(ObjectSelector::Selected),
                            lands.clone(),
                        ],
                        vec![lands],
                    )]
                    .into(),
                },
                Ability::when_enters(
                    TriggerSubject::you_control(CardPredicate::card_type(CardType::Land)),
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::pump(1, 0),
                    )],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn delivery_moogle() -> CardDefinition {
    let text_box = "Flying\nWhen this creature enters, search your library and/or graveyard for an artifact card with mana value 2 or less, reveal it, and put it into your hand. If you search your library this way, shuffle.";
    let small_artifact = CardPredicate {
        card_type: Some(CardType::Artifact),
        max_mana_value: Some(2),
        ..Default::default()
    };
    let take = || {
        vec![
            Effect::Reveal {
                what: ObjectSelector::Selected,
            },
            Effect::move_to(ObjectSelector::Selected, ZoneType::Hand),
        ]
    };
    let graveyard = |min| {
        Effect::select_cards(
            ObjectSelector::Zone(ZoneType::Graveyard),
            small_artifact.clone(),
            min,
            1.into(),
            take(),
            Vec::new(),
        )
    };
    // A library search may fail to find (CR 701.23b) and then also look
    // through the graveyard; searching only the public graveyard must find.
    let library_then_graveyard = Effect::select_cards(
        ObjectSelector::Zone(ZoneType::Library),
        small_artifact.clone(),
        0,
        1.into(),
        [take(), vec![Effect::ShuffleLibrary]].concat(),
        vec![graveyard(0), Effect::ShuffleLibrary],
    );
    CardDefinition {
        key: "fin.delivery_moogle",
        scryfall_id: "f58840dc-c641-4092-8b67-9c0d449af715",
        printed: PrintedCharacteristics {
            name: "Delivery Moogle".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Moogle".into()],
            power: Some(3),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![Effect::choose_one(vec![
                vec![graveyard(1)],
                vec![library_then_graveyard],
            ])])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn opera_love_song() -> CardDefinition {
    let text_box = "Choose one —\n• Exile the top two cards of your library. You may play those cards until your next end step.\n• One or two target creatures each get +2/+0 until end of turn.";
    let creature = TargetSpec::creature();
    CardDefinition {
        key: "fin.opera_love_song",
        scryfall_id: "0343916d-1b65-4e95-aef1-e72dbcebf0c4",
        printed: PrintedCharacteristics {
            name: "Opera Love Song".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::choose_one(vec![
                Effect::exile_top_to_play(2, PlayDuration::UntilYourNextEndStep),
                vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        max: 2,
                        ..TargetRequirement::one(creature.clone())
                    },
                    effects: vec![Effect::ForEachTarget {
                        effects: vec![Effect::until_end_of_turn(
                            ObjectSelector::Target(creature),
                            Modification::pump(2, 0),
                        )],
                    }],
                }],
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_gold_saucer() -> CardDefinition {
    let text_box = "{T}: Add {C}.\n{2}, {T}: Flip a coin. If you win the flip, create a Treasure token.\n{3}, {T}, Sacrifice two artifacts: Draw a card.";
    town(
        "fin.the_gold_saucer",
        "5363c881-443d-43df-afd8-f81e1a1741a2",
        PrintedCharacteristics {
            name: "The Gold Saucer".into(),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("C"),
            }],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{2}"),
                    costs: tap_source(),
                    effects: vec![
                        Effect::FlipCoin,
                        Effect::If {
                            condition: Condition::WonFlip,
                            then: vec![Effect::create_tokens("token.treasure", 1)],
                            otherwise: Vec::new(),
                        },
                    ],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{3}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::Sacrifice(SacrificeCost {
                            predicate: CardPredicate::card_type(CardType::Artifact),
                            another: false,
                            count: 2,
                            attached_to_source: false,
                        }),
                    ],
                    effects: vec![Effect::draw_cards(1.into())],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn zodiark_umbral_god() -> CardDefinition {
    let text_box = "Indestructible\nWhen Zodiark enters, each player sacrifices half the non-God creatures they control of their choice, rounded down.\nWhenever a player sacrifices another creature, put a +1/+1 counter on Zodiark.";
    let non_god = CardPredicate::creature().and_not(CardPredicate::subtype("God"));
    let half = ObjectSelector::each_you_control(non_god.clone())
        .count()
        .div_down(2);
    CardDefinition {
        key: "fin.zodiark_umbral_god",
        scryfall_id: "9ba292d5-5139-42ea-950d-0a638445277f",
        printed: PrintedCharacteristics {
            name: "Zodiark, Umbral God".into(),
            mana_cost: Some(ManaCost::parse("{B}{B}{B}{B}{B}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["God".into()],
            power: Some(5),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Indestructible]),
            abilities: vec![
                Ability::enters(vec![Effect::EachPlayerChooses {
                    from: ObjectSelector::each(ObjectClause::permanent(non_god)),
                    own: true,
                    starting_with_you: false,
                    chooser: None,
                    per_chooser: true,
                    min: half.clone(),
                    max: Some(half),
                    max_total_power: None,
                    effects: vec![Effect::Sacrifice {
                        who: PlayerSelector::EachPlayer,
                        what: ObjectSelector::Selected,
                        optional: false,
                        exploit: false,
                    }],
                }]),
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::Sacrificed {
                        subject: TriggerSubject::another(CardPredicate::creature()),
                    },
                    program: vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::PlusOnePlusOne,
                        1,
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

fn swallowed_by_leviathan() -> CardDefinition {
    let text_box = "Choose target spell. Surveil 2, then counter the chosen spell unless its controller pays {1} for each card in your graveyard. (To surveil 2, look at the top two cards of your library, then put any number of them into your graveyard and the rest on top of your library in any order.)";
    CardDefinition {
        key: "fin.swallowed_by_leviathan",
        scryfall_id: "2270642d-fe2a-4265-aff0-a24a43ebe0a1",
        printed: PrintedCharacteristics {
            name: "Swallowed by Leviathan".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::surveil(2),
                Effect::CounterUnlessPays {
                    cost: PaymentCost::Mana(ManaCost::parse("{X}")),
                    x: Some(Box::new(
                        ObjectSelector::graveyard(Actor::You, CardPredicate::default()).count(),
                    )),
                    exile_if: None,
                },
            ],
            targeting: vec![TargetRequirement::one(TargetSpec::spell())],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn garnet_princess_of_alexandria() -> CardDefinition {
    let text_box = "Lifelink\nWhenever Garnet attacks, you may remove a lore counter from each of any number of Sagas you control. Put a +1/+1 counter on Garnet for each lore counter removed this way.";
    let sagas = ObjectSelector::each_you_control(CardPredicate {
        with_counter: Some(CounterKind::Lore),
        ..CardPredicate::subtype("Saga")
    });
    CardDefinition {
        key: "fin.garnet_princess_of_alexandria",
        scryfall_id: "b883df14-8d7b-4f6a-9a6a-2f71f5b6ddda",
        printed: PrintedCharacteristics {
            name: "Garnet, Princess of Alexandria".into(),
            mana_cost: Some(ManaCost::parse("{G}{W}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Noble".into(), "Cleric".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Lifelink]),
            abilities: vec![attack_trigger(vec![Effect::select_cards(
                sagas.clone(),
                CardPredicate::default(),
                0,
                sagas.count(),
                vec![
                    Effect::remove_counter(ObjectSelector::Selected, CounterKind::Lore),
                    Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::PlusOnePlusOne,
                        EffectValue::CountersRemovedThisWay,
                    ),
                ],
                vec![],
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn stiltzkin_moogle_merchant() -> CardDefinition {
    let text_box = "Lifelink\n{2}, {T}: Target opponent gains control of another target permanent you control. If they do, you draw a card.";
    let permanent = TargetSpec::permanent_you_control(CardPredicate::default());
    CardDefinition {
        key: "fin.stiltzkin_moogle_merchant",
        scryfall_id: "06a972a4-0c1b-4f12-a5a5-fdea47c4cd35",
        printed: PrintedCharacteristics {
            name: "Stiltzkin, Moogle Merchant".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Moogle".into()],
            power: Some(1),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Lifelink]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: tap_source(),
                effects: vec![
                    Effect::TargetClause {
                        requirement: TargetRequirement::one(TargetSpec::opponent()),
                        effects: vec![],
                    },
                    Effect::TargetClause {
                        requirement: TargetRequirement::another(permanent.clone()),
                        effects: vec![
                            Effect::GainControl {
                                player: PlayerSelector::TargetClause(0),
                                what: ObjectSelector::Target(permanent),
                                duration: EffectDuration::Indefinite,
                            },
                            Effect::if_you_do(vec![Effect::draw_cards(1.into())]),
                        ],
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

fn elixir() -> CardDefinition {
    let text_box = "This artifact enters tapped.\n{5}, {T}, Exile this artifact: Shuffle all nonland cards from your graveyard into your library. You gain life equal to the number of cards shuffled into your library this way.";
    CardDefinition {
        key: "fin.elixir",
        scryfall_id: "a4b05d37-df62-475c-8371-735ed2fa1b05",
        printed: PrintedCharacteristics {
            name: "Elixir".into(),
            mana_cost: Some(ManaCost::parse("{1}")),
            types: CardTypes::new([CardType::Artifact]),
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Exiled),
                ],
                effects: vec![
                    Effect::ShuffleIntoLibrary {
                        player: PlayerSelector::You,
                        what: ObjectSelector::graveyard(Actor::You, CardPredicate::nonland()),
                    },
                    Effect::gain_life(EffectValue::Objects {
                        of: Box::new(ObjectSelector::Moved),
                        in_zone: Some(ZoneType::Library),
                    }),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn qutrub_forayer() -> CardDefinition {
    let text_box = "When this creature enters, choose one —\n• Destroy target creature that was dealt damage this turn.\n• Exile up to two target cards from a single graveyard.";
    let damaged = TargetSpec::permanent(CardPredicate {
        dealt_damage_this_turn: true,
        ..CardPredicate::creature()
    });
    let grave_card = TargetSpec::graveyard_card(CardPredicate::default());
    CardDefinition {
        key: "fin.qutrub_forayer",
        scryfall_id: "7475ecf6-23f5-45af-9ef0-ac7923bbc9cb",
        printed: PrintedCharacteristics {
            name: "Qutrub Forayer".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Zombie".into(), "Horror".into()],
            power: Some(3),
            toughness: Some(2),
            abilities: vec![Ability::enters(TriggerProgram::Modes(Modes {
                modes: vec![
                    vec![Effect::destroy(ObjectSelector::Target(damaged))],
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement {
                            together: Some(TargetsTogether::SameGraveyard),
                            ..TargetRequirement::up_to(2, grave_card.clone())
                        },
                        effects: vec![Effect::exile(ObjectSelector::Targets(grave_card))],
                    }],
                ],
                min: 1,
                up_to: Some(1.into()),
                unchosen: false,
                unchosen_this_turn: false,
                when_kicked: None,
                costs: Vec::new(),
            }))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn light_of_judgment() -> CardDefinition {
    let text_box = "Light of Judgment deals 6 damage to target creature. Destroy up to one Equipment attached to that creature.";
    let creature = ObjectSelector::Target(TargetSpec::creature());
    CardDefinition {
        key: "fin.light_of_judgment",
        scryfall_id: "98bb716d-ca66-445f-9cb3-0fc656c8ebff",
        printed: PrintedCharacteristics {
            name: "Light of Judgment".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::deal_damage(6, creature.clone()),
                Effect::select_cards(
                    ObjectSelector::AttachedTo(Box::new(creature)),
                    CardPredicate::subtype("Equipment"),
                    0,
                    1.into(),
                    vec![Effect::destroy(ObjectSelector::Selected)],
                    vec![],
                ),
            ],
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn legendary(mut printed: PrintedCharacteristics) -> PrintedCharacteristics {
    printed.supertypes = vec!["Legendary".into()];
    printed
}

fn aerith_rescue_mission() -> CardDefinition {
    let text_box = "Choose one —\n• Take the Elevator — Create three 1/1 colorless Hero creature tokens.\n• Take 59 Flights of Stairs — Tap up to three target creatures. Put a stun counter on one of them. (If a permanent with a stun counter would become untapped, remove one from it instead.)";
    let creature = TargetSpec::creature();
    typed_card(
        "fin.aerith_rescue_mission",
        "3123d16c-e1e6-4659-a7a3-2ec6efc6bf08",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Aerith Rescue Mission".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            spell_effects: vec![Effect::choose_one(vec![
                vec![Effect::create_tokens("token.hero", 3)],
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(3, creature.clone()),
                    effects: vec![
                        Effect::tap(ObjectSelector::Targets(creature)),
                        // "One of them": a choice among the clause's legal
                        // targets as the spell resolves (CR 608.2b).
                        Effect::select_cards(
                            ObjectSelector::ClauseTarget(0),
                            CardPredicate::default(),
                            1,
                            1.into(),
                            vec![Effect::put_counters(
                                ObjectSelector::Selected,
                                CounterKind::Stun,
                                1,
                            )],
                            vec![],
                        ),
                    ],
                }],
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn ambrosia_whiteheart() -> CardDefinition {
    let text_box = "Flash\nWhen Ambrosia Whiteheart enters, you may return another permanent you control to its owner's hand.\nLandfall — Whenever a land you control enters, Ambrosia Whiteheart gets +1/+0 until end of turn.";
    typed_card(
        "fin.ambrosia_whiteheart",
        "f2596767-7d19-4110-86ed-3cfc93ac7483",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Ambrosia Whiteheart".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            subtypes: subtypes(&["Bird"]),
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![
                Ability::enters(vec![Effect::select_cards(
                    ObjectSelector::each_other_you_control(CardPredicate::default()),
                    CardPredicate::default(),
                    0,
                    1.into(),
                    vec![Effect::return_to_hand(ObjectSelector::Selected)],
                    vec![],
                )]),
                Ability::when_enters(
                    TriggerSubject::you_control(CardPredicate::card_type(CardType::Land)),
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::pump(1, 0),
                    )],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn ashe_princess_of_dalmasca() -> CardDefinition {
    let text_box = "Whenever Ashe attacks, look at the top five cards of your library. You may reveal an artifact card from among them and put it into your hand. Put the rest on the bottom of your library in a random order.";
    typed_card(
        "fin.ashe_princess_of_dalmasca",
        "ffe0596f-ef99-4862-9386-0fe455259995",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Ashe, Princess of Dalmasca".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            subtypes: subtypes(&["Human", "Rebel", "Noble"]),
            power: Some(3),
            toughness: Some(2),
            abilities: vec![attack_trigger(vec![Effect::look_at_top(
                5,
                CardPredicate::card_type(CardType::Artifact),
                0,
                1,
                Effect::move_to(ObjectSelector::Selected, ZoneType::Hand),
                LibraryEnd::BottomRandom,
            )])],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn battle_menu() -> CardDefinition {
    let text_box = "Choose one —\n• Attack — Create a 2/2 white Knight creature token.\n• Ability — Target creature gets +0/+4 until end of turn.\n• Magic — Destroy target creature with power 4 or greater.\n• Item — You gain 4 life.";
    typed_card(
        "fin.battle_menu",
        "240e1466-bd02-423d-b829-234dcd2bfab2",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Battle Menu".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            spell_effects: vec![Effect::choose_one(vec![
                vec![Effect::create_tokens("token.knight_2_2_w", 1)],
                vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature()),
                    Modification::pump(0, 4),
                )],
                vec![Effect::destroy(ObjectSelector::Target(
                    TargetSpec::permanent(CardPredicate {
                        min_power: Some(4),
                        ..CardPredicate::creature()
                    }),
                ))],
                vec![Effect::gain_life(4)],
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn magitek_infantry() -> CardDefinition {
    let text_box = "This creature gets +1/+0 as long as you control another artifact.\n{2}{W}: Search your library for a card named Magitek Infantry, put it onto the battlefield tapped, then shuffle.";
    let named = CardPredicate {
        named: Some("Magitek Infantry".into()),
        ..Default::default()
    };
    typed_card(
        "fin.magitek_infantry",
        "b64dc6d7-dd01-4e66-9099-4c90865448df",
        [CardType::Artifact, CardType::Creature],
        PrintedCharacteristics {
            name: "Magitek Infantry".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            subtypes: subtypes(&["Robot", "Soldier"]),
            power: Some(1),
            toughness: Some(1),
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::at_least(
                    ObjectSelector::each_other_you_control(CardPredicate::card_type(
                        CardType::Artifact,
                    ))
                    .count(),
                    1,
                )),
                vec![Modification::pump(1, 0)],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{W}"),
                effects: vec![Effect::search_library(
                    named,
                    1.into(),
                    vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn phoenix_down() -> CardDefinition {
    let text_box = "{1}{W}, {T}, Exile this artifact: Choose one —\n• Return target creature card with mana value 4 or less from your graveyard to the battlefield tapped.\n• Exile target Skeleton, Spirit, or Zombie.";
    // "Choose one" of an activated ability is chosen as it is activated
    // (CR 700.2a), so each mode is its own ability with the shared cost.
    let mode = |effects: Vec<Effect>| ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{1}{W}"),
        costs: vec![
            PaymentCost::source(How::Tapped),
            PaymentCost::source(How::Exiled),
        ],
        effects,
        ..Default::default()
    };
    typed_card(
        "fin.phoenix_down",
        "62e299b0-9ef6-49d3-aa79-384325fed89e",
        [CardType::Artifact],
        PrintedCharacteristics {
            name: "Phoenix Down".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            activated_abilities: vec![
                mode(vec![Effect::put_onto_battlefield(
                    ObjectSelector::Target(TargetSpec::graveyard_card_you_own(CardPredicate {
                        max_mana_value: Some(4),
                        ..CardPredicate::creature()
                    })),
                    true,
                )]),
                mode(vec![Effect::exile(ObjectSelector::Target(
                    TargetSpec::permanent(CardPredicate {
                        subtypes_any: subtypes(&["Skeleton", "Spirit", "Zombie"]),
                        ..Default::default()
                    }),
                ))]),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn combat_tutorial() -> CardDefinition {
    let text_box = "Target player draws two cards. Put a +1/+1 counter on up to one target creature you control.";
    let yours = TargetSpec::creature_you_control();
    typed_card(
        "fin.combat_tutorial",
        "ec195607-ac30-4931-acfd-f9d8ac8b047f",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Combat Tutorial".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::player()),
                    effects: vec![Effect::DrawCards {
                        who: PlayerSelector::Target(Box::new(TargetSpec::player())),
                        count: 2.into(),
                    }],
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, yours.clone()),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::Targets(yours),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn il_mheg_pixie() -> CardDefinition {
    let text_box = "Flying\nWhenever this creature attacks, surveil 1. (Look at the top card of your library. You may put it into your graveyard.)";
    typed_card(
        "fin.il_mheg_pixie",
        "ae612312-3a8e-495f-8730-deaaf7505ca1",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Il Mheg Pixie".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            subtypes: subtypes(&["Faerie"]),
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![attack_trigger(vec![Effect::surveil(1)])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn rook_turret() -> CardDefinition {
    let text_box = "Flying\nWhenever another artifact you control enters, you may draw a card. If you do, discard a card.";
    typed_card(
        "fin.rook_turret",
        "4572884d-0c0e-41e7-b219-f76b95fdbd01",
        [CardType::Artifact, CardType::Creature],
        PrintedCharacteristics {
            name: "Rook Turret".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            subtypes: subtypes(&["Construct"]),
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(CardPredicate::card_type(CardType::Artifact)),
                vec![Effect::choose_one(vec![
                    vec![
                        Effect::draw_cards(1.into()),
                        // "If you do" reads the draw that happened, so a
                        // replaced draw discards nothing.
                        Effect::If {
                            condition: Condition::at_least(EffectValue::CardsDrawnThisWay, 1),
                            then: vec![Effect::discard()],
                            otherwise: vec![],
                        },
                    ],
                    vec![],
                ])],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn cornered_by_black_mages() -> CardDefinition {
    let text_box = "Target opponent sacrifices a creature of their choice.\nCreate a 0/1 black Wizard creature token with \"Whenever you cast a noncreature spell, this token deals 1 damage to each opponent.\"";
    typed_card(
        "fin.cornered_by_black_mages",
        "688fcf8a-0a44-416a-8086-83acf9a6fe69",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Cornered by Black Mages".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}{B}")),
            spell_effects: vec![
                Effect::ForPlayer {
                    player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                    effects: vec![Effect::sacrifice(CardPredicate::creature())],
                },
                Effect::create_tokens("token.wizard_0_1_b", 1),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn fight_on() -> CardDefinition {
    let text_box = "Return up to two target creature cards from your graveyard to your hand.";
    let card = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    typed_card(
        "fin.fight_on",
        "e1b0739a-dcc4-4034-96d7-69e551b2f36b",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Fight On!".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            spell_effects: vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(2, card.clone()),
                effects: vec![Effect::return_to_hand(ObjectSelector::Targets(card))],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn gaius_van_baelsar() -> CardDefinition {
    let text_box = "When Gaius van Baelsar enters, choose one —\n• Each player sacrifices a creature token of their choice.\n• Each player sacrifices a nontoken creature of their choice.\n• Each player sacrifices an enchantment of their choice.";
    let sacrifice = |predicate| vec![Effect::each_player_sacrifices(predicate, 1, vec![])];
    typed_card(
        "fin.gaius_van_baelsar",
        "a4ee8ba5-6a79-4652-b2a4-a3dae804bc28",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Gaius van Baelsar".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}")),
            subtypes: subtypes(&["Human", "Soldier"]),
            power: Some(3),
            toughness: Some(2),
            abilities: vec![Ability::enters(TriggerProgram::Modes(Modes {
                modes: vec![
                    sacrifice(CardPredicate {
                        token: true,
                        ..CardPredicate::creature()
                    }),
                    sacrifice(CardPredicate::creature().and_not(CardPredicate::token())),
                    sacrifice(CardPredicate::card_type(CardType::Enchantment)),
                ],
                min: 1,
                up_to: Some(1.into()),
                unchosen: false,
                unchosen_this_turn: false,
                when_kicked: None,
                costs: Vec::new(),
            }))],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn namazu_trader() -> CardDefinition {
    let text_box = "When this creature enters, you lose 1 life and create a Treasure token.\nWhenever this creature attacks, you may sacrifice another creature or artifact. If you do, surveil 2. (Look at the top two cards of your library, then put any number of them into your graveyard and the rest on top of your library in any order.)";
    typed_card(
        "fin.namazu_trader",
        "f9d25b34-990d-416c-aef7-1b5a73f19dd4",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Namazu Trader".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            subtypes: subtypes(&["Fish", "Citizen"]),
            power: Some(3),
            toughness: Some(4),
            abilities: vec![
                Ability::enters(vec![
                    Effect::LoseLife {
                        player: PlayerSelector::You,
                        amount: 1.into(),
                    },
                    Effect::create_tokens("token.treasure", 1),
                ]),
                attack_trigger(vec![
                    Effect::may_sacrifice(
                        CardPredicate {
                            card_types_any: vec![CardType::Creature, CardType::Artifact],
                            ..Default::default()
                        },
                        true,
                    ),
                    Effect::if_you_do(vec![Effect::surveil(2)]),
                ]),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn poison_the_waters() -> CardDefinition {
    let text_box = "Choose one —\n• All creatures get -1/-1 until end of turn.\n• Target player reveals their hand. You choose an artifact or creature card from it. That player discards that card.";
    typed_card(
        "fin.poison_the_waters",
        "ff2bafe7-4d0f-464d-b7ba-55a54366fc68",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Poison the Waters".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            spell_effects: vec![Effect::choose_one(vec![
                vec![Effect::until_end_of_turn(
                    ObjectSelector::each(ObjectClause::creature()),
                    Modification::pump(-1, -1),
                )],
                vec![Effect::RevealHandDiscardChosen {
                    target: TargetSpec::player(),
                    predicate: CardPredicate {
                        card_types_any: vec![CardType::Artifact, CardType::Creature],
                        ..Default::default()
                    },
                    optional: false,
                }],
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn resentful_revelation() -> CardDefinition {
    let text_box = "Look at the top three cards of your library. Put one of them into your hand and the rest into your graveyard.\nFlashback {6}{B} (You may cast this card from your graveyard for its flashback cost. Then exile it.)";
    let rest = Effect::move_to(ObjectSelector::Unselected, ZoneType::Graveyard);
    typed_card(
        "fin.resentful_revelation",
        "945006ea-c6a1-4ee5-abb2-387c2b6d3123",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Resentful Revelation".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            spell_effects: vec![Effect::select_cards(
                ObjectSelector::LibraryTop(Box::new(3.into())),
                CardPredicate::default(),
                1,
                1.into(),
                vec![
                    Effect::put_in_hand_unrevealed(ObjectSelector::Selected),
                    rest.clone(),
                ],
                vec![rest],
            )],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{6}{B}"),
                extra: Vec::new(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn giott_king_of_the_dwarves() -> CardDefinition {
    let text_box = "Double strike\nWhenever Giott or another Dwarf you control enters and whenever an Equipment you control enters, you may discard a card. If you do, draw a card.";
    // One trigger over the union, so a Dwarf Equipment triggers it once.
    let dwarf_or_equipment = CardPredicate {
        subtypes_any: subtypes(&["Dwarf", "Equipment"]),
        ..Default::default()
    };
    typed_card(
        "fin.giott_king_of_the_dwarves",
        "6a7784de-a10d-4ce6-98a5-aaf3e85773b6",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Giott, King of the Dwarves".into(),
            mana_cost: Some(ManaCost::parse("{R}{W}")),
            subtypes: subtypes(&["Dwarf", "Noble"]),
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::DoubleStrike]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::ThisOr(Box::new(TriggerSubject::another_you_control(
                    dwarf_or_equipment,
                ))),
                vec![Effect::may_discard(1, vec![Effect::draw_cards(1.into())])],
            )],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn locke_cole() -> CardDefinition {
    let text_box = "Deathtouch, lifelink\nWhenever Locke Cole deals combat damage to a player, draw a card, then discard a card.";
    typed_card(
        "fin.locke_cole",
        "572feb8c-6976-40a8-8a34-b4db836cca56",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Locke Cole".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{B}")),
            subtypes: subtypes(&["Human", "Rogue"]),
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Deathtouch, Keyword::Lifelink]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::This,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::draw_cards(1.into()), Effect::discard()].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn basic_land_or_town() -> CardPredicate {
    CardPredicate {
        any_of: vec![CardPredicate::basic_land(), CardPredicate::subtype("Town")],
        ..Default::default()
    }
}

fn attack_trigger(effects: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
        intervening_if: None,
        program: effects.into(),
    }
}

fn call_the_mountain_chocobo() -> CardDefinition {
    let text_box = "Search your library for a Mountain card, reveal it, put it into your hand, then shuffle. Create a 2/2 green Bird creature token with \"Whenever a land you control enters, this token gets +1/+0 until end of turn.\"\nFlashback {5}{R} (You may cast this card from your graveyard for its flashback cost. Then exile it.)";
    typed_card(
        "fin.call_the_mountain_chocobo",
        "b2e1986c-2852-4843-bdc4-eddb727ba3d4",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Call the Mountain Chocobo".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            spell_effects: vec![
                Effect::search_library(
                    CardPredicate::subtype("Mountain"),
                    1.into(),
                    vec![Effect::return_to_hand(ObjectSelector::Selected)],
                ),
                Effect::create_tokens("token.bird_2_2_g_landfall", 1),
            ],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{5}{R}"),
                extra: Vec::new(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn gilgamesh_master_at_arms() -> CardDefinition {
    let text_box = "Whenever Gilgamesh enters or attacks, look at the top six cards of your library. You may put any number of Equipment cards from among them onto the battlefield. Put the rest on the bottom of your library in a random order. When you put one or more Equipment onto the battlefield this way, you may attach one of them to a Samurai you control.";
    let equipment = CardPredicate::subtype("Equipment");
    let rest = Effect::put_in_library(ObjectSelector::Unselected, LibraryEnd::BottomRandom);
    let samurai = CardPredicate {
        card_type: Some(CardType::Creature),
        ..CardPredicate::subtype("Samurai")
    };
    let armory = || {
        vec![Effect::select_cards(
            ObjectSelector::LibraryTop(Box::new(6.into())),
            equipment.clone(),
            0,
            6.into(),
            vec![
                Effect::put_onto_battlefield(ObjectSelector::Selected, false),
                // CR 603.12: one reflexive trigger, only when an Equipment
                // actually arrived; "one of them" is chosen as it resolves.
                Effect::If {
                    condition: Condition::at_least(ObjectSelector::Moved.count(), 1),
                    then: vec![
                        Effect::Remember {
                            what: ObjectSelector::Moved,
                        },
                        Effect::WhenYouDo {
                            x: None,
                            program: vec![Effect::select_cards(
                                ObjectSelector::CanEquip {
                                    equipment: Box::new(ObjectSelector::Remembered),
                                    hosts: Box::new(ObjectSelector::each_you_control(
                                        samurai.clone(),
                                    )),
                                },
                                CardPredicate::default(),
                                0,
                                1.into(),
                                vec![Effect::Attach {
                                    attachment: ObjectSelector::Selected,
                                    what: ObjectSelector::chosen(samurai.clone()),
                                    optional: false,
                                }],
                                vec![],
                            )]
                            .into(),
                        },
                    ],
                    otherwise: vec![],
                },
                rest.clone(),
            ],
            vec![rest.clone()],
        )]
    };
    typed_card(
        "fin.gilgamesh_master_at_arms",
        "1eb81329-fb7a-4347-b96c-9960a5c48e87",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Gilgamesh, Master-at-Arms".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}{R}")),
            subtypes: subtypes(&["Human", "Samurai"]),
            power: Some(6),
            toughness: Some(6),
            abilities: vec![Ability::enters(armory()), attack_trigger(armory())],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn random_encounter() -> CardDefinition {
    let text_box = "Shuffle your library, then mill four cards. Put each creature card milled this way onto the battlefield. They gain haste. At the beginning of the next end step, return those creatures to their owner's hand.\nFlashback {6}{R}{R} (You may cast this card from your graveyard for its flashback cost. Then exile it.)";
    typed_card(
        "fin.random_encounter",
        "3618e283-2df9-4eb9-97b0-96b55ee31cc0",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Random Encounter".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}{R}")),
            spell_effects: vec![
                Effect::ShuffleLibrary,
                Effect::MillCards {
                    count: 4.into(),
                    target: None,
                    player: None,
                },
                Effect::put_onto_battlefield(
                    ObjectSelector::CardsThisWay.matching(CardPredicate::creature()),
                    false,
                ),
                Effect::indefinitely(
                    ObjectSelector::Moved,
                    Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                ),
                Effect::at_next_end_step(
                    ObjectSelector::Moved,
                    vec![Effect::return_to_hand(ObjectSelector::Remembered)],
                ),
            ],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{6}{R}{R}"),
                extra: Vec::new(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn sandworm() -> CardDefinition {
    let text_box = "Haste\nWhen this creature enters, destroy target land. Its controller may search their library for a basic land card, put it onto the battlefield tapped, then shuffle.";
    typed_card(
        "fin.sandworm",
        "a6e021da-2397-4ad3-a07b-65c701df531a",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Sandworm".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}")),
            subtypes: subtypes(&["Worm"]),
            power: Some(5),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Haste]),
            abilities: vec![Ability::enters(vec![
                Effect::destroy(ObjectSelector::Target(TargetSpec::permanent(
                    CardPredicate::card_type(CardType::Land),
                ))),
                // Declining skips the search and its shuffle entirely.
                Effect::ForPlayer {
                    player: PlayerSelector::TargetController,
                    effects: vec![Effect::OptionalPayment {
                        cost: PaymentCost::Mana(ManaCost::default()),
                        if_paid: vec![Effect::search_library(
                            CardPredicate::basic_land(),
                            1.into(),
                            vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                        )],
                        if_declined: vec![],
                    }],
                },
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn suplex() -> CardDefinition {
    let text_box = "Choose one —\n• Suplex deals 3 damage to target creature. If that creature would die this turn, exile it instead.\n• Exile target artifact.";
    let creature = || ObjectSelector::Target(TargetSpec::creature());
    typed_card(
        "fin.suplex",
        "f61693a2-7042-44e0-85ba-9bf12ab94e7e",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Suplex".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            spell_effects: vec![Effect::choose_one(vec![
                vec![
                    Effect::deal_damage(3, creature()),
                    Effect::until_end_of_turn(
                        creature(),
                        Modification::replacement(ReplacementEffect::exile_this_instead_of_dying()),
                    ),
                ],
                vec![Effect::exile(ObjectSelector::Target(
                    TargetSpec::permanent(CardPredicate::card_type(CardType::Artifact)),
                ))],
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn clash_of_the_eikons() -> CardDefinition {
    let text_box = "Choose one or more —\n• Target creature you control fights target creature an opponent controls.\n• Remove a lore counter from target Saga you control. (Removing lore counters doesn't cause chapter abilities to trigger.)\n• Put a lore counter on target Saga you control.";
    let saga = || TargetSpec::permanent_you_control(CardPredicate::subtype("Saga"));
    typed_card(
        "fin.clash_of_the_eikons",
        "75c18134-f517-4a68-8640-0426b3cd4f6c",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Clash of the Eikons".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            spell_effects: vec![Effect::Modal(Modes {
                modes: vec![
                    vec![
                        Effect::TargetClause {
                            requirement: TargetRequirement::one(TargetSpec::creature_you_control()),
                            effects: vec![],
                        },
                        Effect::TargetClause {
                            requirement: TargetRequirement::one(
                                TargetSpec::creature_opponent_controls(),
                            ),
                            effects: vec![Effect::fight_last_target()],
                        },
                    ],
                    // Each mode is its own "target", so both may name one
                    // Saga (CR 115.3).
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(saga()),
                        effects: vec![Effect::remove_counter(
                            ObjectSelector::Targets(saga()),
                            CounterKind::Lore,
                        )],
                    }],
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(saga()),
                        effects: vec![Effect::put_counters(
                            ObjectSelector::Targets(saga()),
                            CounterKind::Lore,
                            1,
                        )],
                    }],
                ],
                min: 1,
                up_to: Some(3.into()),
                unchosen: false,
                unchosen_this_turn: false,
                when_kicked: None,
                costs: Vec::new(),
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn coliseum_behemoth() -> CardDefinition {
    let text_box = "Trample\nWhen this creature enters, choose one —\n• Destroy target artifact or enchantment.\n• Draw a card.";
    typed_card(
        "fin.coliseum_behemoth",
        "900206f1-7dd6-4db9-a430-73e560fd196b",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Coliseum Behemoth".into(),
            mana_cost: Some(ManaCost::parse("{5}{G}{G}")),
            subtypes: subtypes(&["Beast"]),
            power: Some(7),
            toughness: Some(7),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::enters(TriggerProgram::Modes(Modes {
                modes: vec![
                    vec![Effect::destroy(ObjectSelector::Target(
                        TargetSpec::permanent(CardPredicate {
                            card_types_any: vec![CardType::Artifact, CardType::Enchantment],
                            ..Default::default()
                        }),
                    ))],
                    vec![Effect::draw_cards(1.into())],
                ],
                min: 1,
                up_to: Some(1.into()),
                unchosen: false,
                unchosen_this_turn: false,
                when_kicked: None,
                costs: Vec::new(),
            }))],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn commune_with_beavers() -> CardDefinition {
    let text_box = "Look at the top three cards of your library. You may reveal an artifact, creature, or land card from among them and put it into your hand. Put the rest on the bottom of your library in any order.";
    typed_card(
        "fin.commune_with_beavers",
        "784287c2-43c5-4210-93ae-cdd33b9acb1b",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Commune with Beavers".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            spell_effects: vec![Effect::look_at_top(
                3,
                CardPredicate {
                    card_types_any: vec![CardType::Artifact, CardType::Creature, CardType::Land],
                    ..Default::default()
                },
                0,
                1,
                Effect::return_to_hand(ObjectSelector::Selected),
                LibraryEnd::Bottom,
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn prishes_wanderings() -> CardDefinition {
    let text_box = "Search your library for a basic land card or Town card, put it onto the battlefield tapped, then shuffle. When you search your library this way, put a +1/+1 counter on target creature you control.";
    typed_card(
        "fin.prishes_wanderings",
        "d6e1dee0-e2cd-4899-a3ea-7d0df717c9ab",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Prishe's Wanderings".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            spell_effects: vec![
                Effect::search_library(
                    basic_land_or_town(),
                    1.into(),
                    vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                ),
                // The search itself happened, found or not (CR 701.23a).
                Effect::WhenYouDo {
                    x: None,
                    program: vec![Effect::put_counters(
                        ObjectSelector::Target(TargetSpec::creature_you_control()),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn reach_the_horizon() -> CardDefinition {
    let text_box = "Search your library for up to two basic land cards and/or Town cards with different names, put them onto the battlefield tapped, then shuffle.";
    typed_card(
        "fin.reach_the_horizon",
        "c25960e0-5779-4e20-89f3-03950ad9d91c",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Reach the Horizon".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            spell_effects: vec![Effect::search_distinct_names(
                basic_land_or_town(),
                2.into(),
                vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn rydias_return() -> CardDefinition {
    let text_box = "Choose one —\n• Creatures you control get +3/+3 until end of turn.\n• Return up to two target permanent cards from your graveyard to your hand.";
    let card = TargetSpec::graveyard_card_you_own(CardPredicate::permanent());
    typed_card(
        "fin.rydias_return",
        "40a06165-2835-4610-86a1-7f684992fcf2",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Rydia's Return".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}{G}")),
            spell_effects: vec![Effect::choose_one(vec![
                vec![Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate::creature()),
                    Modification::pump(3, 3),
                )],
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(2, card.clone()),
                    effects: vec![Effect::return_to_hand(ObjectSelector::Targets(card))],
                }],
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn sazh_katzroy() -> CardDefinition {
    let text_box = "When Sazh Katzroy enters, you may search your library for a Bird or basic land card, reveal it, put it into your hand, then shuffle.\nWhenever Sazh Katzroy attacks, put a +1/+1 counter on target creature, then double the number of +1/+1 counters on that creature.";
    let target = || ObjectSelector::Target(TargetSpec::creature());
    typed_card(
        "fin.sazh_katzroy",
        "1e2a3566-1390-457e-8077-d776a8671319",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Sazh Katzroy".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            subtypes: subtypes(&["Human", "Pilot"]),
            power: Some(3),
            toughness: Some(3),
            abilities: vec![
                Ability::enters(vec![Effect::choose_one(vec![
                    vec![Effect::search_library(
                        CardPredicate {
                            any_of: vec![
                                CardPredicate::subtype("Bird"),
                                CardPredicate::basic_land(),
                            ],
                            ..Default::default()
                        },
                        1.into(),
                        vec![Effect::return_to_hand(ObjectSelector::Selected)],
                    )],
                    vec![],
                ])]),
                attack_trigger(vec![
                    Effect::put_counters(target(), CounterKind::PlusOnePlusOne, 1),
                    // Doubling puts as many +1/+1 counters as it has now
                    // (CR 122.8), each placement replaced independently.
                    Effect::put_counters(
                        target(),
                        CounterKind::PlusOnePlusOne,
                        target().property(
                            ObjectProperty::Counters(CounterKind::PlusOnePlusOne),
                            Aggregate::Sum,
                        ),
                    ),
                ]),
            ],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn town_greeter() -> CardDefinition {
    let text_box = "When this creature enters, mill four cards. You may put a land card from among them into your hand. If you put a Town card into your hand this way, you gain 2 life. (To mill four cards, a player puts the top four cards of their library into their graveyard.)";
    typed_card(
        "fin.town_greeter",
        "49cd4efa-4df4-4257-9a42-60330f7781e2",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Town Greeter".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            subtypes: subtypes(&["Human", "Citizen"]),
            power: Some(1),
            toughness: Some(1),
            abilities: vec![Ability::enters(vec![
                Effect::MillCards {
                    count: 4.into(),
                    target: None,
                    player: None,
                },
                Effect::select_cards(
                    ObjectSelector::CardsThisWay,
                    CardPredicate::card_type(CardType::Land),
                    0,
                    1.into(),
                    vec![
                        Effect::return_to_hand(ObjectSelector::Selected),
                        Effect::If {
                            condition: Condition::at_least(
                                EffectValue::Objects {
                                    of: Box::new(
                                        ObjectSelector::Moved
                                            .matching(CardPredicate::subtype("Town")),
                                    ),
                                    in_zone: Some(ZoneType::Hand),
                                },
                                1,
                            ),
                            then: vec![Effect::gain_life(2)],
                            otherwise: vec![],
                        },
                    ],
                    vec![],
                ),
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn gladiolus_amicitia() -> CardDefinition {
    let text_box = "When Gladiolus Amicitia enters, search your library for a land card, put it onto the battlefield tapped, then shuffle.\nLandfall — Whenever a land you control enters, another target creature you control gets +2/+2 and gains trample until end of turn.";
    typed_card(
        "fin.gladiolus_amicitia",
        "442957fc-045d-4db6-b82a-445f172d23e4",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Gladiolus Amicitia".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}{G}")),
            subtypes: subtypes(&["Human", "Warrior"]),
            power: Some(6),
            toughness: Some(6),
            abilities: vec![
                Ability::enters(vec![Effect::search_library(
                    CardPredicate::card_type(CardType::Land),
                    1.into(),
                    vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                )]),
                Ability::when_enters(
                    TriggerSubject::you_control(CardPredicate::card_type(CardType::Land)),
                    vec![Effect::another_target(
                        TargetSpec::creature_you_control(),
                        |spec| {
                            Effect::pump_and_grant_until_end_of_turn(
                                ObjectSelector::Target(spec),
                                2,
                                2,
                                Keyword::Trample,
                            )
                        },
                    )],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn ignis_scientia() -> CardDefinition {
    let text_box = "When Ignis Scientia enters, look at the top six cards of your library. You may put a land card from among them onto the battlefield tapped. Put the rest on the bottom of your library in a random order.\nI've Come Up with a New Recipe! — {1}{G}{U}, {T}: Exile target card from a graveyard. If a creature card was exiled this way, create a Food token.";
    typed_card(
        "fin.ignis_scientia",
        "ab4f9721-5b2c-4371-98a5-3f6714265e57",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Ignis Scientia".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}{U}")),
            subtypes: subtypes(&["Human", "Advisor"]),
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::enters(vec![Effect::look_at_top(
                6,
                CardPredicate::card_type(CardType::Land),
                0,
                1,
                Effect::put_onto_battlefield(ObjectSelector::Selected, true),
                LibraryEnd::BottomRandom,
            )])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{G}{U}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![
                    Effect::exile(ObjectSelector::Target(TargetSpec::graveyard_card(
                        CardPredicate::default(),
                    ))),
                    Effect::If {
                        condition: Condition::TargetCardExiled(CardPredicate::creature()),
                        then: vec![Effect::create_tokens("token.food", 1)],
                        otherwise: vec![],
                    },
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn lunatic_pandora() -> CardDefinition {
    let text_box = "{2}, {T}: Surveil 1. (Look at the top card of your library. You may put it into your graveyard.)\n{6}, {T}, Sacrifice Lunatic Pandora: Destroy target nonland permanent.";
    typed_card(
        "fin.lunatic_pandora",
        "d6e1e3e7-20d4-42cb-ad22-60356b9e8fdc",
        [CardType::Artifact],
        legendary(PrintedCharacteristics {
            name: "Lunatic Pandora".into(),
            mana_cost: Some(ManaCost::parse("{1}")),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{2}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::surveil(1)],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{6}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::destroy(ObjectSelector::Target(
                        TargetSpec::permanent(CardPredicate::nonland()),
                    ))],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn the_regalia() -> CardDefinition {
    let text_box = "Haste\nWhenever The Regalia attacks, reveal cards from the top of your library until you reveal a land card. Put that card onto the battlefield tapped and the rest on the bottom of your library in a random order.\nCrew 1";
    typed_card(
        "fin.the_regalia",
        "dc420e79-c483-474f-97cd-e9c6a636c306",
        [CardType::Artifact],
        legendary(PrintedCharacteristics {
            name: "The Regalia".into(),
            mana_cost: Some(ManaCost::parse("{4}")),
            subtypes: subtypes(&["Vehicle"]),
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Haste]),
            abilities: vec![attack_trigger(vec![Effect::RevealUntil {
                predicate: CardPredicate::card_type(CardType::Land),
                effects: vec![
                    Effect::put_onto_battlefield(ObjectSelector::Selected, true),
                    Effect::put_in_library(ObjectSelector::Unselected, LibraryEnd::BottomRandom),
                ],
            }])],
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
        }),
    )
}

fn world_map() -> CardDefinition {
    let text_box = "{1}, {T}, Sacrifice this artifact: Search your library for a basic land card, reveal it, put it into your hand, then shuffle.\n{3}, {T}, Sacrifice this artifact: Search your library for a land card, reveal it, put it into your hand, then shuffle.";
    let search = |mana: &str, predicate: CardPredicate| ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse(mana),
        costs: vec![
            PaymentCost::source(How::Tapped),
            PaymentCost::source(How::Sacrificed),
        ],
        effects: vec![Effect::search_library(
            predicate,
            1.into(),
            vec![Effect::return_to_hand(ObjectSelector::Selected)],
        )],
        ..Default::default()
    };
    typed_card(
        "fin.world_map",
        "70d9ab99-ec8a-402e-ba1d-ffa6c4c84a3f",
        [CardType::Artifact],
        PrintedCharacteristics {
            name: "World Map".into(),
            mana_cost: Some(ManaCost::parse("{1}")),
            activated_abilities: vec![
                search("{1}", CardPredicate::basic_land()),
                search("{3}", CardPredicate::card_type(CardType::Land)),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn eden_seat_of_the_sanctum() -> CardDefinition {
    let text_box = "{T}: Add {C}.\n{5}, {T}: Mill two cards. Then you may sacrifice this land. When you do, return another target permanent card from your graveyard to your hand.";
    let card = TargetSpec::graveyard_card_you_own(CardPredicate::permanent());
    typed_card(
        "fin.eden_seat_of_the_sanctum",
        "e28eac1e-adc7-4f8d-b206-bef09ba07d38",
        [CardType::Land],
        PrintedCharacteristics {
            name: "Eden, Seat of the Sanctum".into(),
            subtypes: subtypes(&["Town"]),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("C"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![
                    Effect::MillCards {
                        count: 2.into(),
                        target: None,
                        player: None,
                    },
                    Effect::choose_one(vec![
                        vec![
                            Effect::sacrifice_this(),
                            Effect::if_you_do(vec![Effect::WhenYouDo {
                                x: None,
                                program: vec![Effect::TargetClause {
                                    requirement: TargetRequirement::another(card.clone()),
                                    effects: vec![Effect::return_to_hand(ObjectSelector::Targets(
                                        card,
                                    ))],
                                }]
                                .into(),
                            }]),
                        ],
                        vec![],
                    ]),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn sephiroth_fabled_soldier() -> CardDefinition {
    let text_box = "Whenever Sephiroth enters or attacks, you may sacrifice another creature. If you do, draw a card.\nWhenever another creature dies, target opponent loses 1 life and you gain 1 life. If this is the fourth time this ability has resolved this turn, transform Sephiroth.";
    let back_text = "Flying\nSuper Nova \u{2014} As this creature transforms into Sephiroth, One-Winged Angel, you get an emblem with \"Whenever a creature dies, target opponent loses 1 life and you gain 1 life.\"\nWhenever Sephiroth attacks, you may sacrifice any number of other creatures. If you do, draw that many cards.";
    let offering = || {
        vec![
            Effect::may_sacrifice(CardPredicate::creature(), true),
            Effect::if_you_do(vec![Effect::draw_cards(1.into())]),
        ]
    };
    let others = ObjectSelector::each_other_you_control(CardPredicate::creature());
    let creature = PrintedCharacteristics {
        supertypes: vec!["Legendary".into()],
        types: CardTypes::new([CardType::Creature]),
        ..Default::default()
    };
    CardDefinition {
        key: "fin.sephiroth_fabled_soldier",
        scryfall_id: "85eaf5e7-77dc-4842-a70c-ce4ac7f724df",
        printed: PrintedCharacteristics {
            name: "Sephiroth, Fabled SOLDIER".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            subtypes: subtypes(&["Human", "Avatar", "Soldier"]),
            power: Some(3),
            toughness: Some(3),
            abilities: vec![
                Ability::enters(offering()),
                attack_trigger(offering()),
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::another(
                        CardPredicate::creature(),
                    )),
                    intervening_if: None,
                    program: vec![
                        Effect::LoseLife {
                            player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                            amount: EffectValue::Fixed(1),
                        },
                        Effect::gain_life(1),
                        Effect::OnNthResolutionThisTurn {
                            n: 4,
                            effect: Box::new(Effect::transform_this()),
                        },
                    ]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..creature.clone()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Sephiroth, One-Winged Angel".into(),
            subtypes: subtypes(&["Angel", "Nightmare", "Avatar"]),
            power: Some(5),
            toughness: Some(5),
            color_override: Some(Colors::from_iter([Color::Black])),
            keywords: Keywords::of(&[Keyword::Flying]),
            replacement_effects: vec![ReplacementEffect::AsTransforms(
                TransformAction::CreateEmblem {
                    emblem: "emblem.sephiroth".into(),
                },
            )],
            abilities: vec![attack_trigger(vec![Effect::select_cards(
                others.clone(),
                CardPredicate::default(),
                0,
                others.count(),
                vec![
                    Effect::Sacrifice {
                        who: PlayerSelector::You,
                        what: ObjectSelector::Selected,
                        optional: false,
                        exploit: false,
                    },
                    Effect::draw_cards(ObjectSelector::Moved.count()),
                ],
                vec![],
            )])],
            text_box: back_text.into(),
            ..creature
        })),
    }
}

/// A Tiered spell (CR 702.183): each bullet's additional cost in `costs`.
fn tiered(costs: [&str; 3], modes: [Vec<Effect>; 3]) -> Effect {
    Effect::Modal(Modes {
        modes: modes.into(),
        costs: costs.map(ManaCost::parse).into(),
        ..Default::default()
    })
}

fn restoration_magic() -> CardDefinition {
    let text_box = "Tiered (Choose one additional cost.)\n\u{2022} Cure \u{2014} {0} \u{2014} Target permanent gains hexproof and indestructible until end of turn.\n\u{2022} Cura \u{2014} {1} \u{2014} Target permanent gains hexproof and indestructible until end of turn. You gain 3 life.\n\u{2022} Curaga \u{2014} {3}{W} \u{2014} Permanents you control gain hexproof and indestructible until end of turn. You gain 6 life.";
    let target = || ObjectSelector::Target(TargetSpec::permanent(CardPredicate::permanent()));
    let shield =
        Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof, Keyword::Indestructible]));
    typed_card(
        "fin.restoration_magic",
        "494e68e9-ecba-4482-82bc-207ad59144c1",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Restoration Magic".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            spell_effects: vec![tiered(
                ["{0}", "{1}", "{3}{W}"],
                [
                    vec![Effect::until_end_of_turn(target(), shield.clone())],
                    vec![
                        Effect::until_end_of_turn(target(), shield.clone()),
                        Effect::gain_life(3),
                    ],
                    vec![
                        Effect::until_end_of_turn(
                            ObjectSelector::each_you_control(CardPredicate::permanent()),
                            shield,
                        ),
                        Effect::gain_life(6),
                    ],
                ],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn vaynes_treachery() -> CardDefinition {
    let text_box = "Kicker\u{2014}Sacrifice an artifact or creature. (You may sacrifice an artifact or creature in addition to any other costs as you cast this spell.)\nTarget creature gets -2/-2 until end of turn. If this spell was kicked, that creature gets -6/-6 until end of turn instead.";
    let target = || ObjectSelector::Target(TargetSpec::creature());
    typed_card(
        "fin.vaynes_treachery",
        "6de6d23b-7d42-41c1-be1c-010fe43ee586",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Vayne's Treachery".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            spell_effects: vec![Effect::If {
                condition: Condition::Kicked,
                then: vec![Effect::until_end_of_turn(
                    target(),
                    Modification::pump(-6, -6),
                )],
                otherwise: vec![Effect::until_end_of_turn(
                    target(),
                    Modification::pump(-2, -2),
                )],
            }],
            additional_costs: vec![AdditionalCost::Kicker(PaymentCost::Sacrifice(
                SacrificeCost {
                    count: 1,
                    predicate: CardPredicate {
                        card_types_any: vec![CardType::Artifact, CardType::Creature],
                        ..Default::default()
                    },
                    another: false,
                    attached_to_source: false,
                },
            ))],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn chocobo_kick() -> CardDefinition {
    let text_box = "Kicker\u{2014}Return a land you control to its owner's hand. (You may return a land you control to its owner's hand in addition to any other costs as you cast this spell.)\nTarget creature you control deals damage equal to its power to target creature an opponent controls. If this spell was kicked, the creature you control deals twice that much damage instead.";
    let attacker = TargetSpec::creature_you_control();
    let victim = TargetSpec::permanent_opponent_controls(CardPredicate::creature());
    let power = || ObjectSelector::ClauseTarget(0).property(ObjectProperty::Power, Aggregate::Sum);
    let bite = |amount: EffectValue| Effect::DealDamage {
        amount,
        what: ObjectSelector::ClauseTarget(1),
        by: Some(ObjectSelector::ClauseTarget(0)),
    };
    typed_card(
        "fin.chocobo_kick",
        "ff8c8be0-8223-499c-8704-cb68e0a42ce2",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Chocobo Kick".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            targeting: vec![
                TargetRequirement::one(attacker.clone()),
                TargetRequirement::one(victim.clone()),
            ],
            spell_effects: vec![Effect::If {
                condition: Condition::Kicked,
                then: vec![bite(EffectValue::Arithmetic {
                    op: ArithmeticOp::Mul,
                    left: Box::new(EffectValue::Fixed(2)),
                    right: Box::new(power()),
                })],
                otherwise: vec![bite(power())],
            }],
            additional_costs: vec![AdditionalCost::Kicker(PaymentCost::ReturnToHand(
                SacrificeCost {
                    count: 1,
                    predicate: CardPredicate::card_type(CardType::Land),
                    another: false,
                    attached_to_source: false,
                },
            ))],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn ice_magic() -> CardDefinition {
    let text_box = "Tiered (Choose one additional cost.)\n\u{2022} Blizzard \u{2014} {0} \u{2014} Return target creature to its owner's hand.\n\u{2022} Blizzara \u{2014} {2} \u{2014} Target creature's owner puts it on their choice of the top or bottom of their library.\n\u{2022} Blizzaga \u{2014} {5}{U} \u{2014} Target creature's owner shuffles it into their library.";
    let creature = || TargetSpec::creature();
    typed_card(
        "fin.ice_magic",
        "9dabd626-7ec3-4913-babb-d5d3fd5e32d5",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Ice Magic".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            spell_effects: vec![tiered(
                ["{0}", "{2}", "{5}{U}"],
                [
                    vec![Effect::move_to(
                        ObjectSelector::Target(creature()),
                        ZoneType::Hand,
                    )],
                    vec![Effect::OwnerPutsIntoLibrary {
                        if_top: Vec::new(),
                        target: creature(),
                        top: true,
                    }],
                    vec![Effect::move_to(
                        ObjectSelector::Target(creature()),
                        ZoneType::Library,
                    )],
                ],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn vincents_limit_break() -> CardDefinition {
    let text_box = "Tiered (Choose one additional cost.)\nUntil end of turn, target creature you control gains \"When this creature dies, return it to the battlefield tapped under its owner's control\" and has the chosen base power and toughness.\n\u{2022} Galian Beast \u{2014} {0} \u{2014} 3/2.\n\u{2022} Death Gigas \u{2014} {1} \u{2014} 5/2.\n\u{2022} Hellmasker \u{2014} {3} \u{2014} 7/2.";
    let target = || ObjectSelector::Target(TargetSpec::creature_you_control());
    let mode = |power: i32| {
        vec![
            Effect::until_end_of_turn(
                target(),
                Modification::SetBasePt {
                    power: Some(power.into()),
                    toughness: Some(2.into()),
                },
            ),
            Effect::until_end_of_turn(
                target(),
                Modification::GrantTriggered(Box::new(Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::This),
                    intervening_if: None,
                    program: vec![Effect::return_to_owner(ObjectSelector::This, true, None)].into(),
                })),
            ),
        ]
    };
    typed_card(
        "fin.vincents_limit_break",
        "0502c426-5271-4989-8598-5bc159afe79c",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Vincent's Limit Break".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            spell_effects: vec![tiered(["{0}", "{1}", "{3}"], [mode(3), mode(5), mode(7)])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn fire_magic() -> CardDefinition {
    let text_box = "Tiered (Choose one additional cost.)\n\u{2022} Fire \u{2014} {0} \u{2014} Fire Magic deals 1 damage to each creature.\n\u{2022} Fira \u{2014} {2} \u{2014} Fire Magic deals 2 damage to each creature.\n\u{2022} Firaga \u{2014} {5} \u{2014} Fire Magic deals 3 damage to each creature.";
    let each = |amount| {
        vec![Effect::deal_damage(
            amount,
            ObjectSelector::each(ObjectClause::creature()),
        )]
    };
    typed_card(
        "fin.fire_magic",
        "415ff6a5-61ef-4b37-ae08-e44476300d4a",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Fire Magic".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            spell_effects: vec![tiered(["{0}", "{2}", "{5}"], [each(1), each(2), each(3)])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn thunder_magic() -> CardDefinition {
    let text_box = "Tiered (Choose one additional cost.)\n\u{2022} Thunder \u{2014} {0} \u{2014} Thunder Magic deals 2 damage to target creature.\n\u{2022} Thundara \u{2014} {3} \u{2014} Thunder Magic deals 4 damage to target creature.\n\u{2022} Thundaga \u{2014} {5}{R} \u{2014} Thunder Magic deals 8 damage to target creature.";
    let hit = |amount| {
        vec![Effect::deal_damage(
            amount,
            ObjectSelector::Target(TargetSpec::creature()),
        )]
    };
    typed_card(
        "fin.thunder_magic",
        "9f2b202c-91da-40ec-8324-6b6be7cb3bc8",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Thunder Magic".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            spell_effects: vec![tiered(["{0}", "{3}", "{5}{R}"], [hit(2), hit(4), hit(8)])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn tifas_limit_break() -> CardDefinition {
    let text_box = "Tiered (Choose one additional cost.)\n\u{2022} Somersault \u{2014} {0} \u{2014} Target creature gets +2/+2 until end of turn.\n\u{2022} Meteor Strikes \u{2014} {2} \u{2014} Double target creature's power and toughness until end of turn.\n\u{2022} Final Heaven \u{2014} {6}{G} \u{2014} Triple target creature's power and toughness until end of turn.";
    let target = || ObjectSelector::Target(TargetSpec::creature());
    // Each read is of the creature's current value (CR 701.10).
    let scaled = |factor: i32, property| EffectValue::Arithmetic {
        op: ArithmeticOp::Mul,
        left: Box::new(EffectValue::Fixed(factor)),
        right: Box::new(target().property(property, Aggregate::Sum)),
    };
    let multiply = |extra: i32| {
        vec![Effect::until_end_of_turn(
            target(),
            Modification::ModifyPt {
                power: scaled(extra, ObjectProperty::Power),
                toughness: scaled(extra, ObjectProperty::Toughness),
            },
        )]
    };
    typed_card(
        "fin.tifas_limit_break",
        "24d6eab7-22bd-494f-8cbe-204446f24be9",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Tifa's Limit Break".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            spell_effects: vec![tiered(
                ["{0}", "{2}", "{6}{G}"],
                [
                    vec![Effect::until_end_of_turn(
                        target(),
                        Modification::pump(2, 2),
                    )],
                    multiply(1),
                    multiply(2),
                ],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn zenos_yae_galvus() -> CardDefinition {
    let text_box = "My First Friend \u{2014} When Zenos yae Galvus enters, choose a creature an opponent controls. Until end of turn, creatures other than Zenos yae Galvus and the chosen creature get -2/-2.\nWhen the chosen creature leaves the battlefield, transform Zenos yae Galvus.";
    let back_text = "Flying\nAs this creature transforms into Shinryu, choose an opponent.\nBurning Chains \u{2014} When the chosen player loses the game, you win the game.";
    // Zenos and the chosen creature are remembered; everything else shrinks.
    let shrink = || {
        Effect::until_end_of_turn(
            ObjectSelector::Each {
                clause: ObjectClause::creature(),
                controller: None,
                except: Some(Except::Remembered),
                max_mana_value: None,
                exact_mana_value: None,
            },
            Modification::pump(-2, -2),
        )
    };
    let creature = PrintedCharacteristics {
        supertypes: vec!["Legendary".into()],
        types: CardTypes::new([CardType::Creature]),
        ..Default::default()
    };
    CardDefinition {
        key: "fin.zenos_yae_galvus",
        scryfall_id: "b65ffce4-bb58-418a-9bad-81533a5f2ba2",
        printed: PrintedCharacteristics {
            name: "Zenos yae Galvus".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}{B}")),
            subtypes: subtypes(&["Human", "Noble", "Warrior"]),
            power: Some(4),
            toughness: Some(4),
            abilities: vec![
                Ability::enters(vec![
                    Effect::Remember {
                        what: ObjectSelector::This,
                    },
                    Effect::select_cards(
                        ObjectSelector::each(ObjectClause::creature_opponent_controls()),
                        CardPredicate::default(),
                        1,
                        1.into(),
                        vec![
                            Effect::RecordSourceChoice {
                                what: ObjectSelector::Selected,
                            },
                            Effect::Remember {
                                what: ObjectSelector::Selected,
                            },
                            shrink(),
                        ],
                        vec![shrink()],
                    ),
                ]),
                Ability::Triggered {
                    condition: TriggerCondition::LeavesTheBattlefield {
                        subject: TriggerSubject::ChosenBySource,
                        to: None,
                    },
                    intervening_if: None,
                    program: vec![Effect::transform_this()].into(),
                },
            ],
            text_box: text_box.into(),
            ..creature.clone()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Shinryu, Transcendent Rival".into(),
            subtypes: subtypes(&["Dragon"]),
            power: Some(8),
            toughness: Some(8),
            color_override: Some(Colors::from_iter([Color::Black])),
            keywords: Keywords::of(&[Keyword::Flying]),
            replacement_effects: vec![ReplacementEffect::AsTransforms(
                TransformAction::ChooseOpponent,
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::ChosenPlayerLoses,
                intervening_if: None,
                program: vec![Effect::WinGame].into(),
            }],
            text_box: back_text.into(),
            ..creature
        })),
    }
}

fn summon_choco_mog() -> CardDefinition {
    summon_saga(
        "fin.summon_choco_mog",
        "00546117-018a-4286-bc20-b5446c5be56f",
        "Summon: Choco/Mog",
        "{2}{W}",
        &["Bird", "Moogle"],
        (3, 3),
        &[],
        [(
            &[1, 2, 3, 4],
            vec![Effect::until_end_of_turn(
                ObjectSelector::each_other_you_control(CardPredicate::creature()),
                Modification::pump(1, 0),
            )],
        )],
        "Sacrifice after IV.)\nI, II, III, IV \u{2014} Stampede! \u{2014} Other creatures you control get +1/+0 until end of turn.",
    )
}

fn summon_primal_garuda() -> CardDefinition {
    let tapped_foe = TargetSpec::permanent_opponent_controls(CardPredicate {
        tapped: true,
        ..CardPredicate::creature()
    });
    let ally = TargetSpec::creature_you_control();
    summon_saga(
        "fin.summon_primal_garuda",
        "e44497a8-067e-454e-a9c0-684f03df55ff",
        "Summon: Primal Garuda",
        "{3}{W}",
        &["Harpy"],
        (3, 3),
        &[Keyword::Flying],
        [
            (
                &[1],
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(tapped_foe.clone()),
                    effects: vec![Effect::deal_damage(4, ObjectSelector::Target(tapped_foe))],
                }],
            ),
            (
                &[2, 3],
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::another(ally.clone()),
                    effects: Effect::pump_and_grant_until_end_of_turn(
                        ObjectSelector::Target(ally),
                        1,
                        0,
                        Keyword::Flying,
                    ),
                }],
            ),
        ],
        "Sacrifice after III.)\nI \u{2014} Aerial Blast \u{2014} This creature deals 4 damage to target tapped creature an opponent controls.\nII, III \u{2014} Slipstream \u{2014} Another target creature you control gets +1/+0 and gains flying until end of turn.\nFlying",
    )
}

fn summon_shiva() -> CardDefinition {
    let foe = TargetSpec::creature_opponent_controls();
    let tapped_foes =
        ObjectSelector::each(ObjectClause::permanent_opponent_controls(CardPredicate {
            tapped: true,
            ..CardPredicate::creature()
        }));
    summon_saga(
        "fin.summon_shiva",
        "a80511f8-7cb1-4974-afde-8a5cebe13ad7",
        "Summon: Shiva",
        "{3}{U}{U}",
        &["Elemental"],
        (4, 5),
        &[],
        [
            (
                &[1, 2],
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(foe.clone()),
                    effects: vec![
                        Effect::tap(ObjectSelector::Target(foe.clone())),
                        Effect::put_counters(ObjectSelector::Target(foe), CounterKind::Stun, 1),
                    ],
                }],
            ),
            (&[3], vec![Effect::draw_cards(tapped_foes.count())]),
        ],
        "Sacrifice after III.)\nI, II \u{2014} Heavenly Strike \u{2014} Tap target creature an opponent controls. Put a stun counter on it. (If a permanent with a stun counter would become untapped, remove one from it instead.)\nIII \u{2014} Diamond Dust \u{2014} Draw a card for each tapped creature your opponents control.",
    )
}

fn summon_anima() -> CardDefinition {
    summon_saga(
        "fin.summon_anima",
        "aa4f6703-21f8-4c29-ad5a-5afb54188ade",
        "Summon: Anima",
        "{4}{B}{B}",
        &["Horror"],
        (4, 4),
        &[Keyword::Menace],
        [
            (
                &[1, 2, 3],
                vec![
                    Effect::draw_cards(1.into()),
                    Effect::LoseLife {
                        player: PlayerSelector::You,
                        amount: 1.into(),
                    },
                ],
            ),
            (
                &[4],
                vec![each_opponent(vec![
                    Effect::sacrifice(CardPredicate::creature()),
                    Effect::LoseLife {
                        player: PlayerSelector::You,
                        amount: 3.into(),
                    },
                ])],
            ),
        ],
        "Sacrifice after IV.)\nI, II, III \u{2014} Pain \u{2014} You draw a card and you lose 1 life.\nIV \u{2014} Oblivion \u{2014} Each opponent sacrifices a creature of their choice and loses 3 life.\nMenace",
    )
}

fn summon_gf_ifrit() -> CardDefinition {
    summon_saga(
        "fin.summon_gf_ifrit",
        "c6c73092-5195-4bdc-b039-a699f6e297b2",
        "Summon: G.F. Ifrit",
        "{2}{R}",
        &["Demon"],
        (3, 2),
        &[],
        [
            (&[1, 2], vec![Effect::discard_draw(1, 1)]),
            (&[3, 4], vec![Effect::add_mana(Mana::parse("R"))]),
        ],
        "Sacrifice after IV.)\nI, II \u{2014} You may discard a card. If you do, draw a card.\nIII, IV \u{2014} Add {R}.",
    )
}

fn summon_esper_ramuh() -> CardDefinition {
    let foe = TargetSpec::creature_opponent_controls();
    let spells = CardPredicate {
        none_of: vec![
            CardPredicate::creature(),
            CardPredicate::card_type(CardType::Land),
        ],
        ..Default::default()
    };
    summon_saga(
        "fin.summon_esper_ramuh",
        "840659ee-1493-4190-a514-c2c9ae14e331",
        "Summon: Esper Ramuh",
        "{2}{R}{R}",
        &["Wizard"],
        (3, 3),
        &[],
        [
            (
                &[1],
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(foe.clone()),
                    effects: vec![Effect::deal_damage(
                        ObjectSelector::Zone(ZoneType::Graveyard)
                            .matching(spells)
                            .count(),
                        ObjectSelector::Target(foe),
                    )],
                }],
            ),
            (
                &[2, 3],
                vec![Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate::subtype("Wizard")),
                    Modification::pump(1, 0),
                )],
            ),
        ],
        "Sacrifice after III.)\nI \u{2014} Judgment Bolt \u{2014} This creature deals damage equal to the number of noncreature, nonland cards in your graveyard to target creature an opponent controls.\nII, III \u{2014} Wizards you control get +1/+0 until end of turn.",
    )
}

fn summon_fat_chocobo() -> CardDefinition {
    summon_saga(
        "fin.summon_fat_chocobo",
        "32eb192b-de6b-4814-8077-628d343d014e",
        "Summon: Fat Chocobo",
        "{4}{G}",
        &["Bird"],
        (4, 4),
        &[],
        [
            (
                &[1],
                vec![Effect::create_tokens("token.bird_2_2_g_landfall", 1)],
            ),
            (
                &[2, 3, 4],
                vec![Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate::creature()),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                )],
            ),
        ],
        "Sacrifice after IV.)\nI \u{2014} Wark \u{2014} Create a 2/2 green Bird creature token with \"Whenever a land you control enters, this token gets +1/+0 until end of turn.\"\nII, III, IV \u{2014} Kerplunk \u{2014} Creatures you control gain trample until end of turn.",
    )
}

fn summon_bahamut() -> CardDefinition {
    let target = TargetSpec::permanent(CardPredicate::nonland());
    let destroy = || {
        vec![Effect::TargetClause {
            requirement: TargetRequirement::up_to(1, target.clone()),
            effects: vec![Effect::destroy(ObjectSelector::Target(target.clone()))],
        }]
    };
    summon_saga(
        "fin.summon_bahamut",
        "95318d85-4a08-47ac-a43d-ea83c0bea81c",
        "Summon: Bahamut",
        "{9}",
        &["Dragon"],
        (9, 9),
        &[Keyword::Flying],
        [
            (&[1, 2], destroy()),
            (&[3], vec![Effect::draw_cards(2.into())]),
            (
                &[4],
                vec![Effect::DealDamageToPlayer {
                    by: None,
                    player: PlayerSelector::EachOpponent,
                    amount: ObjectSelector::each_other_you_control(CardPredicate::permanent())
                        .property(ObjectProperty::ManaValue, Aggregate::Sum),
                }],
            ),
        ],
        "Sacrifice after IV.)\nI, II \u{2014} Destroy up to one target nonland permanent.\nIII \u{2014} Draw two cards.\nIV \u{2014} Mega Flare \u{2014} This creature deals damage equal to the total mana value of other permanents you control to each opponent.\nFlying",
    )
}

fn dion_bahamuts_dominant() -> CardDefinition {
    let text_box = "Dragonfire Dive \u{2014} During your turn, Dion and other Knights you control have flying.\nWhen Dion enters, create a 2/2 white Knight creature token.\n{4}{W}{W}, {T}: Exile Dion, then return it to the battlefield transformed under its owner's control. Activate only as a sorcery.";
    let back_text = "(As this Saga enters and after your draw step, add a lore counter.)\nI, II \u{2014} Wings of Light \u{2014} Put a +1/+1 counter on each other creature you control. Those creatures gain flying until end of turn.\nIII \u{2014} Gigaflare \u{2014} Destroy target permanent. Exile Bahamut, then return it to the battlefield (front face up).\nFlying";
    let others = || ObjectSelector::each_other_you_control(CardPredicate::creature());
    let wings = vec![
        Effect::put_counters(others(), CounterKind::PlusOnePlusOne, 1),
        Effect::until_end_of_turn(
            others(),
            Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
        ),
    ];
    let any = TargetSpec::permanent(CardPredicate::default());
    let mut gigaflare = vec![Effect::destroy(ObjectSelector::Target(any.clone()))];
    gigaflare.extend(exile_and_return_front_face_up());
    CardDefinition {
        key: "fin.dion_bahamuts_dominant",
        scryfall_id: "8c0f9306-2058-476d-a711-bd37a6e15e42",
        printed: legendary(PrintedCharacteristics {
            name: "Dion, Bahamut's Dominant".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes(&["Human", "Noble", "Knight"]),
            power: Some(3),
            toughness: Some(3),
            statics: [
                StaticScope::This,
                StaticScope::other_you_control(CardPredicate::subtype("Knight")),
            ]
            .map(|scope| {
                StaticAbility::continuous(
                    scope,
                    Some(Condition::YourTurn),
                    vec![Modification::AddKeywords(Keywords::of(&[Keyword::Flying]))],
                )
            })
            .into(),
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.knight_2_2_w",
                1,
            )])],
            activated_abilities: vec![dominant_awakening("{4}{W}{W}", true)],
            text_box: text_box.into(),
            ..Default::default()
        }),
        back_face: Some(warden(
            "Bahamut, Warden of Light",
            "Dragon",
            &[Color::White],
            (5, 5),
            &[Keyword::Flying],
            [
                (&[1, 2], wings),
                (
                    &[3],
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(any),
                        effects: gigaflare,
                    }],
                ),
            ],
            back_text,
        )),
    }
}

fn jill_shivas_dominant() -> CardDefinition {
    let text_box = "When Jill enters, return up to one other target nonland permanent to its owner's hand.\n{3}{U}{U}, {T}: Exile Jill, then return it to the battlefield transformed under its owner's control. Activate only as a sorcery.";
    let back_text = "(As this Saga enters and after your draw step, add a lore counter.)\nI, II \u{2014} Mesmerize \u{2014} Target creature can't be blocked this turn.\nIII \u{2014} Cold Snap \u{2014} Tap all lands your opponents control. Exile Shiva, then return it to the battlefield (front face up).";
    let other = TargetSpec::permanent(CardPredicate::nonland());
    let creature = TargetSpec::creature();
    let mesmerize = vec![Effect::TargetClause {
        requirement: TargetRequirement::one(creature.clone()),
        effects: vec![Effect::until_end_of_turn(
            ObjectSelector::Target(creature),
            Modification::Restriction(Restriction::CantBeBlocked),
        )],
    }];
    let mut cold_snap = vec![Effect::tap(ObjectSelector::each(
        ObjectClause::permanent_opponent_controls(CardPredicate::card_type(CardType::Land)),
    ))];
    cold_snap.extend(exile_and_return_front_face_up());
    CardDefinition {
        key: "fin.jill_shivas_dominant",
        scryfall_id: "1f163763-4802-4a96-a5bc-f3c381db7b5c",
        printed: legendary(PrintedCharacteristics {
            name: "Jill, Shiva's Dominant".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes(&["Human", "Noble", "Warrior"]),
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    min: 0,
                    ..TargetRequirement::another(other.clone())
                },
                effects: vec![Effect::return_to_hand(ObjectSelector::Target(other))],
            }])],
            activated_abilities: vec![dominant_awakening("{3}{U}{U}", true)],
            text_box: text_box.into(),
            ..Default::default()
        }),
        back_face: Some(warden(
            "Shiva, Warden of Ice",
            "Elemental",
            &[Color::Blue],
            (4, 5),
            &[],
            [(&[1, 2], mesmerize), (&[3], cold_snap)],
            back_text,
        )),
    }
}

fn summon_leviathan() -> CardDefinition {
    let sea = || CardPredicate {
        subtypes_any: ["Kraken", "Leviathan", "Merfolk", "Octopus", "Serpent"]
            .map(String::from)
            .to_vec(),
        ..Default::default()
    };
    let watch = || {
        vec![Effect::CreateDelayedTrigger {
            intervening_if: None,
            x: None,
            remember: None,
            event: DelayedEvent::Whenever(Box::new(TriggerCondition::attacks(
                TriggerSubject::any(sea()),
                Per::Object,
            ))),
            frequency: DelayedFrequency::EachMatch,
            expiry: DelayedExpiry::ThisTurn,
            program: vec![Effect::draw_cards(1.into())].into(),
        }]
    };
    let mut card = summon_saga(
        "fin.summon_leviathan",
        "ea7f26a9-b203-4ee7-88f1-3d9c77a25bcb",
        "Summon: Leviathan",
        "{4}{U}{U}",
        &["Leviathan"],
        (6, 6),
        &[],
        [
            (
                &[1],
                vec![Effect::return_to_hand(ObjectSelector::each(ObjectClause::permanent(CardPredicate::creature().and_not(sea()))))],
            ),
            (&[2, 3], watch()),
        ],
        "Sacrifice after III.)\nI \u{2014} Return each creature that isn't a Kraken, Leviathan, Merfolk, Octopus, or Serpent to its owner's hand.\nII, III \u{2014} Until end of turn, whenever a Kraken, Leviathan, Merfolk, Octopus, or Serpent attacks, draw a card.\nWard {2}",
    );
    card.printed
        .statics
        .push(StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse(
            "{2}",
        ))));
    card
}

fn jecht_reluctant_guardian() -> CardDefinition {
    let text_box = "Menace\nWhenever Jecht deals combat damage to a player, you may exile it, then return it to the battlefield transformed under its owner's control.";
    let back_text = "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after III.)\nI, II \u{2014} Jecht Beam \u{2014} Each opponent discards a card and you draw a card.\nIII \u{2014} Ultimate Jecht Shot \u{2014} Each opponent sacrifices two creatures of their choice.\nMenace";
    let beam = vec![
        each_opponent(vec![Effect::discard()]),
        Effect::draw_cards(1.into()),
    ];
    CardDefinition {
        key: "fin.jecht_reluctant_guardian",
        scryfall_id: "4ec91fe8-b3da-47fa-b45e-94b62a260aba",
        printed: legendary(PrintedCharacteristics {
            name: "Jecht, Reluctant Guardian".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes(&["Human", "Warrior"]),
            power: Some(4),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::This,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::default()),
                    if_paid: Effect::exile_and_return_transformed(
                        Some(PlayerSelector::Owner),
                        None,
                    ),
                    if_declined: vec![],
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        }),
        back_face: Some(warden(
            "Braska's Final Aeon",
            "Nightmare",
            &[Color::Black],
            (7, 7),
            &[Keyword::Menace],
            [
                (&[1, 2], beam),
                (
                    &[3],
                    vec![each_opponent(vec![Effect::select_cards(
                        ObjectSelector::each_you_control(CardPredicate::creature()),
                        CardPredicate::creature(),
                        2,
                        2.into(),
                        vec![Effect::Sacrifice {
                            who: PlayerSelector::You,
                            what: ObjectSelector::Selected,
                            optional: false,
                            exploit: false,
                        }],
                        vec![],
                    )])],
                ),
            ],
            back_text,
        )),
    }
}

fn summon_primal_odin() -> CardDefinition {
    let foe = TargetSpec::creature_opponent_controls();
    let zantetsuken = Modification::GrantTriggered(Box::new(Ability::Triggered {
        condition: TriggerCondition::DealsCombatDamage {
            subject: TriggerSubject::This,
            to: Some(Actor::AnyPlayer),
            per: Per::Object,
        },
        intervening_if: None,
        program: vec![Effect::ForPlayer {
            player: PlayerSelector::TriggeringPlayer,
            effects: vec![Effect::LoseGame],
        }]
        .into(),
    }));
    summon_saga(
        "fin.summon_primal_odin",
        "8b1b5f06-e34d-44a3-976e-5157c4b7a0f4",
        "Summon: Primal Odin",
        "{4}{B}{B}",
        &["Knight"],
        (5, 3),
        &[],
        [
            (
                &[1],
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(foe.clone()),
                    effects: vec![Effect::destroy(ObjectSelector::Target(foe))],
                }],
            ),
            (&[2], vec![Effect::indefinitely(ObjectSelector::This, zantetsuken)]),
            (
                &[3],
                vec![
                    Effect::draw_cards(2.into()),
                    Effect::LoseLife {
                        player: PlayerSelector::EachPlayer,
                        amount: 2.into(),
                    },
                ],
            ),
        ],
        "Sacrifice after III.)\nI \u{2014} Gungnir \u{2014} Destroy target creature an opponent controls.\nII \u{2014} Zantetsuken \u{2014} This creature gains \"Whenever this creature deals combat damage to a player, that player loses the game.\"\nIII \u{2014} Hall of Sorrow \u{2014} Draw two cards. Each player loses 2 life.",
    )
}

fn ether() -> CardDefinition {
    CardDefinition {
        key: "fin.ether",
        scryfall_id: "896ee6e9-15a9-4974-b576-50f4759fac38",
        printed: PrintedCharacteristics {
            name: "Ether".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Artifact]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Exiled),
                ],
                effects: vec![
                    Effect::add_mana(Mana::parse("U")),
                    Effect::CreateDelayedTrigger {
                        x: None,
                        remember: None,
                        intervening_if: None,
                        event: DelayedEvent::YouCastSpell(Box::new(
                            CardPredicate::instant_or_sorcery(),
                        )),
                        frequency: DelayedFrequency::Once,
                        expiry: DelayedExpiry::ThisTurn,
                        program: vec![Effect::CopyTriggeringObject].into(),
                    },
                ],
                ..Default::default()
            }],
            text_box: "{T}, Exile this artifact: Add {U}. When you next cast an instant or sorcery spell this turn, copy that spell. You may choose new targets for the copy.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn summon_gf_cerberus() -> CardDefinition {
    let copies = |n: usize| {
        vec![Effect::CreateDelayedTrigger {
            intervening_if: None,
            x: None,
            remember: None,
            event: DelayedEvent::YouCastSpell(Box::new(CardPredicate::instant_or_sorcery())),
            frequency: DelayedFrequency::Once,
            expiry: DelayedExpiry::ThisTurn,
            program: vec![Effect::CopyTriggeringObject; n].into(),
        }]
    };
    summon_saga(
        "fin.summon_gf_cerberus",
        "d0e5cbd4-401b-4456-80bf-d90beadfd1f8",
        "Summon: G.F. Cerberus",
        "{2}{R}{R}",
        &["Dog"],
        (3, 3),
        &[],
        [
            (&[1], vec![Effect::surveil(1)]),
            (&[2], copies(1)),
            (&[3], copies(2)),
        ],
        "Sacrifice after III.)\nI \u{2014} Surveil 1. (Look at the top card of your library. You may put it into your graveyard.)\nII \u{2014} Double \u{2014} When you next cast an instant or sorcery spell this turn, copy it. You may choose new targets for the copy.\nIII \u{2014} Triple \u{2014} When you next cast an instant or sorcery spell this turn, copy it twice. You may choose new targets for the copies.",
    )
}

fn summon_titan() -> CardDefinition {
    let text_box = "Sacrifice after III.)\nI \u{2014} Mill five cards.\nII \u{2014} Return all land cards from your graveyard to the battlefield tapped.\nIII \u{2014} Until end of turn, another target creature you control gains trample and gets +X/+X, where X is the number of lands you control.\nReach, trample";
    let ally = TargetSpec::creature_you_control();
    let lands = ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Land)).count();
    let land_cards = CardPredicate::card_type(CardType::Land);
    summon_saga(
        "fin.summon_titan",
        "5ce6ea96-7293-496d-b9c8-8ed6d6109a4d",
        "Summon: Titan",
        "{3}{G}{G}",
        &["Giant"],
        (7, 7),
        &[Keyword::Reach, Keyword::Trample],
        [
            (
                &[1],
                vec![Effect::MillCards {
                    count: EffectValue::Fixed(5),
                    target: None,
                    player: None,
                }],
            ),
            (
                &[2],
                vec![Effect::put_onto_battlefield(
                    ObjectSelector::Zone(ZoneType::Graveyard).matching(land_cards),
                    true,
                )],
            ),
            (
                &[3],
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::another(ally.clone()),
                    effects: vec![
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(ally.clone()),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                        ),
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(ally),
                            Modification::ModifyPt {
                                power: lands.clone(),
                                toughness: lands,
                            },
                        ),
                    ],
                }],
            ),
        ],
        text_box,
    )
}

fn terra_magical_adept() -> CardDefinition {
    let text_box = "When Terra enters, mill five cards. Put up to one enchantment card milled this way into your hand.\nTrance \u{2014} {4}{R}{G}, {T}: Exile Terra, then return it to the battlefield transformed under its owner's control. Activate only as a sorcery.";
    let back_text = "(As this Saga enters and after your draw step, add a lore counter.)\nI, II, III \u{2014} Create a token that's a copy of target nonlegendary enchantment you control. It gains haste. If it's a Saga, put up to three lore counters on it. Sacrifice it at the beginning of your next end step.\nIV \u{2014} Add {W}{W}, {U}{U}, {B}{B}, {R}{R}, and {G}{G}. Exile Esper Terra, then return it to the battlefield (front face up).\nFlying";
    let enchantment = TargetSpec::permanent_you_control(
        CardPredicate::card_type(CardType::Enchantment)
            .and_not(CardPredicate::supertype("legendary")),
    );
    let copy = vec![Effect::TargetClause {
        requirement: TargetRequirement::one(enchantment.clone()),
        effects: vec![
            Effect::create_token_copies(ObjectSelector::Target(enchantment), 1),
            Effect::indefinitely(
                ObjectSelector::CreatedThisWay,
                Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
            ),
            Effect::CreateDelayedTrigger {
                intervening_if: None,
                x: None,
                remember: Some(ObjectSelector::CreatedThisWay),
                event: DelayedEvent::EndStep { your_turn: true },
                frequency: DelayedFrequency::Once,
                expiry: DelayedExpiry::Never,
                program: vec![Effect::Sacrifice {
                    who: PlayerSelector::You,
                    what: ObjectSelector::Remembered,
                    optional: false,
                    exploit: false,
                }]
                .into(),
            },
            Effect::If {
                condition: Condition::at_least(
                    ObjectSelector::CreatedThisWay
                        .matching(CardPredicate::subtype("Saga"))
                        .count(),
                    1,
                ),
                then: vec![Effect::ChooseValue {
                    kind: EntryChoiceKind::Number { min: 0, max: 3 },
                    effects: vec![Effect::put_counters(
                        ObjectSelector::CreatedThisWay,
                        CounterKind::Lore,
                        EffectValue::ChosenNumber,
                    )],
                }],
                otherwise: vec![],
            },
        ],
    }];
    let mut trance = vec![Effect::add_mana(Mana::parse("WWUUBBRRGG"))];
    trance.extend(exile_and_return_front_face_up());
    CardDefinition {
        key: "fin.terra_magical_adept",
        scryfall_id: "fbd447aa-588d-4c4d-925e-a7d3bdf6a65c",
        printed: legendary(PrintedCharacteristics {
            name: "Terra, Magical Adept".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes(&["Human", "Wizard", "Warrior"]),
            power: Some(4),
            toughness: Some(2),
            abilities: vec![Ability::enters(vec![
                Effect::MillCards {
                    count: EffectValue::Fixed(5),
                    target: None,
                    player: None,
                },
                Effect::select_cards(
                    ObjectSelector::CardsThisWay,
                    CardPredicate::card_type(CardType::Enchantment),
                    0,
                    EffectValue::Fixed(1),
                    vec![Effect::return_to_hand(ObjectSelector::Selected)],
                    vec![],
                ),
            ])],
            activated_abilities: vec![dominant_awakening("{4}{R}{G}", true)],
            text_box: text_box.into(),
            ..Default::default()
        }),
        back_face: Some(warden(
            "Esper Terra",
            "Wizard",
            &[Color::Red, Color::Green],
            (6, 6),
            &[Keyword::Flying],
            [(&[1, 2, 3], copy), (&[4], trance)],
            back_text,
        )),
    }
}

fn exdeath_void_warlock() -> CardDefinition {
    let text_box = "When Exdeath enters, you gain 3 life.\nAt the beginning of your end step, if there are six or more permanent cards in your graveyard, transform Exdeath.";
    let back_text =
        "Trample\nNeo Exdeath's power is equal to the number of permanent cards in your graveyard.";
    let permanent_cards =
        || ObjectSelector::graveyard(Actor::You, CardPredicate::permanent()).count();
    let creature = PrintedCharacteristics {
        supertypes: vec!["Legendary".into()],
        types: CardTypes::new([CardType::Creature]),
        ..Default::default()
    };
    CardDefinition {
        key: "fin.exdeath_void_warlock",
        scryfall_id: "1b4bab87-4000-461d-8b58-d34928fee305",
        printed: PrintedCharacteristics {
            name: "Exdeath, Void Warlock".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}{G}")),
            subtypes: subtypes(&["Spirit", "Warlock"]),
            power: Some(3),
            toughness: Some(3),
            abilities: vec![
                Ability::enters(vec![Effect::gain_life(3)]),
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                    intervening_if: Some(Condition::at_least(permanent_cards(), 6)),
                    program: vec![Effect::transform_this()].into(),
                },
            ],
            text_box: text_box.into(),
            ..creature.clone()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Neo Exdeath, Dimension's End".into(),
            subtypes: subtypes(&["Spirit", "Avatar"]),
            toughness: Some(3),
            color_override: Some(Colors::from_iter([Color::Black, Color::Green])),
            keywords: Keywords::of(&[Keyword::Trample]),
            statics: vec![StaticAbility::cda(vec![Modification::SetBasePt {
                power: Some(permanent_cards()),
                toughness: None,
            }])],
            text_box: back_text.into(),
            ..creature
        })),
    }
}

fn vincent_valentine() -> CardDefinition {
    let text_box = "Whenever a creature an opponent controls dies, put a number of +1/+1 counters on Vincent Valentine equal to that creature's power.\nWhenever Vincent Valentine attacks, you may transform it.";
    let back_text = "Trample, lifelink\nWhen Galian Beast dies, return it to the battlefield tapped (front face up).";
    let creature = PrintedCharacteristics {
        supertypes: vec!["Legendary".into()],
        types: CardTypes::new([CardType::Creature]),
        ..Default::default()
    };
    CardDefinition {
        key: "fin.vincent_valentine",
        scryfall_id: "028ef608-acfe-4e9d-90db-eca4411ba78a",
        printed: PrintedCharacteristics {
            name: "Vincent Valentine".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}")),
            subtypes: subtypes(&["Assassin"]),
            power: Some(2),
            toughness: Some(2),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::matching(
                        Actor::Opponent,
                        CardPredicate::creature(),
                        false,
                    )),
                    intervening_if: None,
                    program: vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::PlusOnePlusOne,
                        ObjectSelector::Triggering.property(ObjectProperty::Power, Aggregate::Sum),
                    )]
                    .into(),
                },
                attack_trigger(vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::default()),
                    if_paid: vec![Effect::transform_this()],
                    if_declined: Vec::new(),
                }]),
            ],
            text_box: text_box.into(),
            ..creature.clone()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Galian Beast".into(),
            subtypes: subtypes(&["Werewolf", "Beast"]),
            power: Some(3),
            toughness: Some(2),
            color_override: Some(Colors::from_iter([Color::Black])),
            keywords: Keywords::of(&[Keyword::Trample, Keyword::Lifelink]),
            abilities: vec![dies_trigger(vec![Effect::put_onto_battlefield(
                ObjectSelector::This,
                true,
            )])],
            text_box: back_text.into(),
            ..creature
        })),
    }
}

fn garland_knight_of_cornelia() -> CardDefinition {
    let text_box = "Whenever you cast a noncreature spell, surveil 1. (Look at the top card of your library. You may put it into your graveyard.)\n{3}{B}{B}{R}{R}: Return this card from your graveyard to the battlefield transformed. Activate only as a sorcery.";
    let back_text = "Flying\nWhen Chaos dies, put it on the bottom of its owner's library.";
    let creature = PrintedCharacteristics {
        supertypes: vec!["Legendary".into()],
        types: CardTypes::new([CardType::Creature]),
        ..Default::default()
    };
    CardDefinition {
        key: "fin.garland_knight_of_cornelia",
        scryfall_id: "dd463dbe-5f2c-4d4f-86f8-ad8ff407af62",
        printed: PrintedCharacteristics {
            name: "Garland, Knight of Cornelia".into(),
            mana_cost: Some(ManaCost::parse("{B}{R}")),
            subtypes: subtypes(&["Human", "Knight"]),
            power: Some(3),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                intervening_if: None,
                program: vec![Effect::surveil(1)].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{B}{B}{R}{R}"),
                zone: ActivationZone::Graveyard,
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::Move {
                    unrevealed: false,
                    face_down: false,
                    library_end: None,
                    what: ObjectSelector::This,
                    to: ZoneType::Battlefield,
                    tapped: false,
                    transformed: true,
                    attacking: false,
                    under: None,
                    with_counter: None,
                    entry_modifications: Vec::new(),
                    linked: None,
                    attacking_player: None,
                    attach_to: None,
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..creature.clone()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Chaos, the Endless".into(),
            subtypes: subtypes(&["Demon"]),
            power: Some(5),
            toughness: Some(5),
            color_override: Some(Colors::from_iter([Color::Black, Color::Red])),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![dies_trigger(vec![Effect::put_in_library(
                ObjectSelector::This,
                LibraryEnd::Bottom,
            )])],
            text_box: back_text.into(),
            ..creature
        })),
    }
}

fn balamb_garden_seed_academy() -> CardDefinition {
    let text_box = "This land enters tapped.\n{T}: Add {G} or {U}.\n{5}{G}{U}, {T}: Transform this land. This ability costs {1} less to activate for each other Town you control.";
    let back_text = "Flying\nWhenever Balamb Garden attacks, draw a card.\nCrew 1 (Tap any number of creatures you control with total power 1 or more: This Vehicle becomes an artifact creature until end of turn.)";
    CardDefinition {
        key: "fin.balamb_garden_seed_academy",
        scryfall_id: "001e9f20-5b15-41cb-bf82-46172decc235",
        printed: PrintedCharacteristics {
            name: "Balamb Garden, SeeD Academy".into(),
            types: CardTypes::new([CardType::Land]),
            subtypes: subtypes(&["Town"]),
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: tap_source(),
                    effects: vec![Effect::mana_choice(["G", "U"].map(Mana::parse))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{5}{G}{U}"),
                    cost_modifications: vec![CostModification::reduce(
                        CostSubject::This,
                        ObjectSelector::each_other_you_control(CardPredicate {
                            subtype: Some("Town".into()),
                            ..Default::default()
                        })
                        .count(),
                    )],
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::transform_this()],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Balamb Garden, Airborne".into(),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Vehicle"]),
            power: Some(5),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![attack_trigger(vec![Effect::draw_cards(1.into())])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::crew(1)],
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::BecomeCreature,
                )],
                ..Default::default()
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn sidequest_catch_a_fish() -> CardDefinition {
    let text_box = "At the beginning of your upkeep, look at the top card of your library. If it's an artifact or creature card, you may reveal it and put it into your hand. If you put a card into your hand this way, create a Food token and transform this enchantment.";
    let back_text = "{T}: Add {W}.\n{3}, {T}, Sacrifice an artifact: Put a +1/+1 counter on each creature you control. Activate only as a sorcery.";
    let eligible = CardPredicate {
        card_types_any: vec![CardType::Artifact, CardType::Creature],
        ..Default::default()
    };
    CardDefinition {
        key: "fin.sidequest_catch_a_fish",
        scryfall_id: "bdb5452e-d97f-409b-91d0-2664f39b09b8",
        printed: PrintedCharacteristics {
            name: "Sidequest: Catch a Fish".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                program: vec![Effect::select_cards(
                    ObjectSelector::LibraryTop(Box::new(1.into())),
                    eligible,
                    0,
                    1.into(),
                    vec![
                        Effect::Reveal {
                            what: ObjectSelector::Selected,
                        },
                        Effect::move_to(ObjectSelector::Selected, ZoneType::Hand),
                        Effect::if_you_do(vec![
                            Effect::create_tokens("token.food", 1),
                            Effect::transform_this(),
                        ]),
                    ],
                    vec![],
                )]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Cooking Campsite".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: tap_source(),
                    effects: vec![Effect::add_mana(Mana::parse("W"))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{3}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::Sacrifice(SacrificeCost {
                            predicate: CardPredicate::card_type(CardType::Artifact),
                            another: false,
                            count: 1,
                            attached_to_source: false,
                        }),
                    ],
                    restrictions: ActivationRestrictions::sorcery(),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::each_you_control(CardPredicate::creature()),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                    ..Default::default()
                },
            ],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn sidequest_card_collection() -> CardDefinition {
    let text_box = "When this enchantment enters, draw three cards, then discard two cards.\nAt the beginning of your end step, if eight or more cards are in your graveyard, transform this enchantment.";
    let back_text = "Flying\nCrew 1 (Tap any number of creatures you control with total power 1 or more: This Vehicle becomes an artifact creature until end of turn.)";
    CardDefinition {
        key: "fin.sidequest_card_collection",
        scryfall_id: "8ac3d2c9-5978-4cfb-a746-c901decff093",
        printed: PrintedCharacteristics {
            name: "Sidequest: Card Collection".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::enters(vec![
                    Effect::draw_cards(3.into()),
                    Effect::Discard {
                        what: ObjectSelector::You,
                        count: 2.into(),
                    },
                ]),
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                    intervening_if: Some(Condition::at_least(
                        ObjectSelector::graveyard(Actor::You, CardPredicate::default()).count(),
                        8,
                    )),
                    program: vec![Effect::transform_this()].into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Magicked Card".into(),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: subtypes(&["Vehicle"]),
            power: Some(4),
            toughness: Some(4),
            color_override: Some(Colors::from_iter([Color::Blue])),
            keywords: Keywords::of(&[Keyword::Flying]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::crew(1)],
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::BecomeCreature,
                )],
                ..Default::default()
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn sidequest_hunt_the_mark() -> CardDefinition {
    let text_box = "When this enchantment enters, destroy up to one target creature.\nAt the beginning of your end step, if a creature died under an opponent's control this turn, create a Treasure token. Then if you control three or more Treasures, transform this enchantment.";
    let back_text = "{1}{B}, Sacrifice another creature or artifact: Yiazmat gains indestructible until end of turn. Tap it.";
    let target = TargetSpec::creature();
    CardDefinition {
        key: "fin.sidequest_hunt_the_mark",
        scryfall_id: "c3eb2ae5-10de-4c3d-91c8-8734befc80b2",
        printed: PrintedCharacteristics {
            name: "Sidequest: Hunt the Mark".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::enters(vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, target.clone()),
                    effects: vec![Effect::destroy(ObjectSelector::Targets(target))],
                }]),
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                    intervening_if: Some(Condition::at_least(
                        EffectValue::TurnHistory {
                            who: PlayerSelector::EachOpponent,
                            count: TurnCount::CreaturesDied,
                            turn: HistoryTurn::ThisTurn,
                            aggregate: Aggregate::Sum,
                        },
                        1,
                    )),
                    program: vec![
                        Effect::create_tokens("token.treasure", 1),
                        Effect::If {
                            condition: Condition::at_least(
                                ObjectSelector::each_you_control(CardPredicate::subtype(
                                    "Treasure",
                                ))
                                .count(),
                                3,
                            ),
                            then: vec![Effect::transform_this()],
                            otherwise: Vec::new(),
                        },
                    ]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Yiazmat, Ultimate Mark".into(),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Dragon"]),
            power: Some(5),
            toughness: Some(6),
            color_override: Some(Colors::from_iter([Color::Black])),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{B}"),
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    predicate: CardPredicate {
                        card_types_any: vec![CardType::Creature, CardType::Artifact],
                        ..Default::default()
                    },
                    another: true,
                    count: 1,
                    attached_to_source: false,
                })],
                effects: vec![
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
                    ),
                    Effect::tap(ObjectSelector::This),
                ],
                ..Default::default()
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn sidequest_raise_a_chocobo() -> CardDefinition {
    let text_box = "When this enchantment enters, create a 2/2 green Bird creature token with \"Whenever a land you control enters, this token gets +1/+0 until end of turn.\"\nAt the beginning of your first main phase, if you control four or more Birds, transform this enchantment.";
    let back_text = "When this permanent transforms into Black Chocobo, search your library for a land card, put it onto the battlefield tapped, then shuffle.\nLandfall \u{2014} Whenever a land you control enters, Birds you control get +1/+0 until end of turn.";
    let birds = || ObjectSelector::each_you_control(CardPredicate::subtype("Bird"));
    CardDefinition {
        key: "fin.sidequest_raise_a_chocobo",
        scryfall_id: "0cbf911c-a721-4b84-8645-d83a0966be18",
        printed: PrintedCharacteristics {
            name: "Sidequest: Raise a Chocobo".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::enters(vec![Effect::create_tokens("token.bird_2_2_g_landfall", 1)]),
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::FirstMain, Actor::You),
                    intervening_if: Some(Condition::at_least(birds().count(), 4)),
                    program: vec![Effect::transform_this()].into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Black Chocobo".into(),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes(&["Bird"]),
            power: Some(2),
            toughness: Some(2),
            color_override: Some(Colors::from_iter([Color::Green])),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::Transforms {
                        subject: TriggerSubject::This,
                        into: Some(CardPredicate {
                            named: Some("Black Chocobo".into()),
                            ..Default::default()
                        }),
                        or_enters: false,
                    },
                    intervening_if: None,
                    program: vec![Effect::search_library(
                        CardPredicate::card_type(CardType::Land),
                        1.into(),
                        vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                    )]
                    .into(),
                },
                Ability::when_enters(
                    TriggerSubject::you_control(CardPredicate::card_type(CardType::Land)),
                    vec![Effect::until_end_of_turn(birds(), Modification::pump(1, 0))],
                ),
            ],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn legendary_creature() -> CardPredicate {
    CardPredicate {
        supertype: Some("legendary".into()),
        ..CardPredicate::creature()
    }
}

fn enters_or_attacks() -> TriggerCondition {
    TriggerCondition::AnyOf(vec![
        TriggerCondition::EntersTheBattlefield {
            subject: TriggerSubject::This,
            per: managym_state::ability::Per::Object,
        },
        TriggerCondition::attacks(TriggerSubject::This, Per::Object),
    ])
}

fn may_transform() -> Effect {
    Effect::OptionalPayment {
        cost: PaymentCost::Mana(ManaCost::default()),
        if_paid: vec![Effect::transform_this()],
        if_declined: Vec::new(),
    }
}

fn venat_heart_of_hydaelyn() -> CardDefinition {
    let nonland = TargetSpec::permanent(CardPredicate::nonland());
    let text_box = "Whenever you cast a legendary spell, draw a card. This ability triggers only once each turn.\nHero's Sundering \u{2014} {7}, {T}: Exile target nonland permanent. Transform Venat. Activate only as a sorcery.";
    let back_text = "Indestructible\nBlessing of Light \u{2014} At the beginning of combat on your turn, put a +1/+1 counter on another target creature you control. Until your next turn, it gains indestructible. If that creature is legendary, draw a card.";
    let creature = PrintedCharacteristics {
        supertypes: vec!["Legendary".into()],
        types: CardTypes::new([CardType::Creature]),
        ..Default::default()
    };
    let mine = TargetSpec::creature_you_control();
    CardDefinition {
        key: "fin.venat_heart_of_hydaelyn",
        scryfall_id: "2625c00d-0a51-4481-bf36-cf13a2546242",
        printed: PrintedCharacteristics {
            name: "Venat, Heart of Hydaelyn".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}{W}")),
            subtypes: subtypes(&["Elder", "Wizard"]),
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::casts(
                        Actor::You,
                        CardPredicate::supertype("legendary"),
                    )),
                },
                intervening_if: None,
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{7}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![
                    Effect::TargetClause {
                        requirement: TargetRequirement::one(nonland.clone()),
                        effects: vec![Effect::exile(ObjectSelector::Target(nonland))],
                    },
                    Effect::transform_this(),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..creature.clone()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Hydaelyn, the Mothercrystal".into(),
            subtypes: subtypes(&["God"]),
            power: Some(4),
            toughness: Some(4),
            color_override: Some(Colors::from_iter([Color::White])),
            keywords: Keywords::of(&[Keyword::Indestructible]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![Effect::another_target(mine.clone(), |spec| {
                    let it = ObjectSelector::Target(spec);
                    vec![
                        Effect::put_counters(it.clone(), CounterKind::PlusOnePlusOne, 1),
                        Effect::ApplyContinuous {
                            affected: it,
                            modification: Modification::AddKeywords(Keywords::of(&[
                                Keyword::Indestructible,
                            ])),
                            duration: EffectDuration::UntilYourNextTurn,
                        },
                        Effect::If {
                            condition: Condition::target_matches(CardPredicate::supertype(
                                "legendary",
                            )),
                            then: vec![Effect::draw_cards(1.into())],
                            otherwise: Vec::new(),
                        },
                    ]
                })]
                .into(),
            }],
            text_box: back_text.into(),
            ..creature
        })),
    }
}

fn emet_selch_unsundered() -> CardDefinition {
    let text_box = "Vigilance\nWhenever Emet-Selch enters or attacks, draw a card, then discard a card.\nAt the beginning of your upkeep, if there are fourteen or more cards in your graveyard, you may transform Emet-Selch.";
    let back_text = "Vigilance\nEcho of the Lost \u{2014} During your turn, you may play cards from your graveyard.\nIf a card or token would be put into your graveyard from anywhere, exile it instead.";
    let creature = PrintedCharacteristics {
        supertypes: vec!["Legendary".into()],
        types: CardTypes::new([CardType::Creature]),
        keywords: Keywords::of(&[Keyword::Vigilance]),
        ..Default::default()
    };
    CardDefinition {
        key: "fin.emet_selch_unsundered",
        scryfall_id: "75cf4eb8-33e7-4dfc-b890-a7e3b5c1b9d5",
        printed: PrintedCharacteristics {
            name: "Emet-Selch, Unsundered".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{B}")),
            subtypes: subtypes(&["Elder", "Wizard"]),
            power: Some(2),
            toughness: Some(4),
            abilities: vec![
                Ability::Triggered {
                    condition: enters_or_attacks(),
                    intervening_if: None,
                    program: vec![Effect::draw_cards(1.into()), Effect::discard()].into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                    intervening_if: Some(Condition::at_least(
                        ObjectSelector::graveyard(Actor::You, CardPredicate::default()).count(),
                        14,
                    )),
                    program: vec![may_transform()].into(),
                },
            ],
            text_box: text_box.into(),
            ..creature.clone()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Hades, Sorcerer of Eld".into(),
            subtypes: subtypes(&["Avatar"]),
            power: Some(6),
            toughness: Some(6),
            color_override: Some(Colors::from_iter([Color::Blue, Color::Black])),
            statics: vec![StaticAbility::PlayPermission(Arc::new(StaticPlay::new(
                PlayScope::Zone {
                    zone: ZoneType::Graveyard,
                    owner: Actor::You,
                },
                PlayTerms {
                    play_lands: true,
                    own_turn_only: true,
                    ..PlayTerms::default()
                },
            )))],
            replacement_effects: vec![ReplacementEffect::GraveyardInstead {
                what: managym_state::card::GraveyardMover::cards_or_tokens_owned_by(Actor::You),
                to: managym_state::card::Redirect::Exile,
            }],
            text_box: back_text.into(),
            ..creature
        })),
    }
}

fn kuja_genome_sorcerer() -> CardDefinition {
    let text_box = "At the beginning of your end step, create a tapped 0/1 black Wizard creature token with \"Whenever you cast a noncreature spell, this token deals 1 damage to each opponent.\" Then if you control four or more Wizards, transform Kuja.";
    let back_text = "Flare Star \u{2014} If a Wizard you control would deal damage to a permanent or player, it deals double that damage instead.";
    let creature = PrintedCharacteristics {
        supertypes: vec!["Legendary".into()],
        types: CardTypes::new([CardType::Creature]),
        ..Default::default()
    };
    let wizards = ObjectSelector::each_you_control(CardPredicate::subtype("Wizard"));
    CardDefinition {
        key: "fin.kuja_genome_sorcerer",
        scryfall_id: "008782d2-72b0-4554-b1ce-2db99969a4d8",
        printed: PrintedCharacteristics {
            name: "Kuja, Genome Sorcerer".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{R}")),
            subtypes: subtypes(&["Human", "Mutant", "Wizard"]),
            power: Some(3),
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: None,
                program: vec![
                    Effect::CreateToken {
                        token: "token.wizard_0_1_b".into(),
                        count: 1.into(),
                        tapped_and_attacking: false,
                        tapped: true,
                        base_pt: None,
                    },
                    Effect::If {
                        condition: Condition::at_least(wizards.count(), 4),
                        then: vec![Effect::transform_this()],
                        otherwise: Vec::new(),
                    },
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..creature.clone()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Trance Kuja, Fate Defied".into(),
            subtypes: subtypes(&["Avatar", "Wizard"]),
            power: Some(4),
            toughness: Some(6),
            color_override: Some(Colors::from_iter([Color::Black, Color::Red])),
            replacement_effects: vec![ReplacementEffect::ModifyDamage {
                source: DamageSource::matching(
                    Whose::controlled_by(Actor::You),
                    CardPredicate::subtype("Wizard"),
                ),
                recipient: DamageRecipient::any(),
                combat: None,
                transform: DamageTransform::Double,
            }],
            text_box: back_text.into(),
            ..creature
        })),
    }
}

fn serah_farron() -> CardDefinition {
    let discount = || {
        CostModification::reduce(CostSubject::spells(legendary_creature()), 2).when(Condition::not(
            Condition::CastThisTurn(legendary_creature()),
        ))
    };
    let text_box = "The first legendary creature spell you cast each turn costs {2} less to cast.\nAt the beginning of combat on your turn, if you control two or more other legendary creatures, you may transform Serah Farron.";
    let back_text = "The first legendary creature spell you cast each turn costs {2} less to cast.\nLegendary creatures you control get +2/+2.";
    let legendary_types = |types: CardTypes| PrintedCharacteristics {
        supertypes: vec!["Legendary".into()],
        types,
        ..Default::default()
    };
    CardDefinition {
        key: "fin.serah_farron",
        scryfall_id: "62fa74c0-43ae-445c-8039-ca9d00e9709a",
        printed: PrintedCharacteristics {
            name: "Serah Farron".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}{W}")),
            subtypes: subtypes(&["Human", "Citizen"]),
            power: Some(2),
            toughness: Some(2),
            statics: vec![discount().into()],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: Some(Condition::at_least(
                    ObjectSelector::each_other_you_control(legendary_creature()).count(),
                    2,
                )),
                program: vec![may_transform()].into(),
            }],
            text_box: text_box.into(),
            ..legendary_types(CardTypes::new([CardType::Creature]))
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Crystallized Serah".into(),
            color_override: Some(Colors::from_iter([Color::Green, Color::White])),
            statics: vec![
                discount().into(),
                StaticAbility::Continuous(StaticContinuous {
                    scope: StaticScope::you_control(legendary_creature()),
                    condition: None,
                    characteristic_defining: false,
                    modifications: vec![Modification::pump(2, 2)],
                }),
            ],
            text_box: back_text.into(),
            ..legendary_types(CardTypes::new([CardType::Artifact]))
        })),
    }
}

fn ultimecia_time_sorceress() -> CardDefinition {
    let text_box = "Whenever Ultimecia enters or attacks, surveil 2. (Look at the top two cards of your library, then put any number of them into your graveyard and the rest on top of your library in any order.)\nAt the beginning of your end step, you may pay {4}{U}{U}{B}{B} and exile eight cards from your graveyard. If you do, transform Ultimecia.";
    let back_text = "Menace (This creature can't be blocked except by two or more creatures.)\nTime Compression \u{2014} When this creature transforms into Ultimecia, Omnipotent, take an extra turn after this one.";
    let creature = PrintedCharacteristics {
        supertypes: vec!["Legendary".into()],
        types: CardTypes::new([CardType::Creature]),
        ..Default::default()
    };
    CardDefinition {
        key: "fin.ultimecia_time_sorceress",
        scryfall_id: "2d6a2b68-5407-464e-a335-7866fd969c30",
        printed: PrintedCharacteristics {
            name: "Ultimecia, Time Sorceress".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}{B}")),
            subtypes: subtypes(&["Human", "Warlock"]),
            power: Some(4),
            toughness: Some(5),
            abilities: vec![
                Ability::Triggered {
                    condition: enters_or_attacks(),
                    intervening_if: None,
                    program: vec![Effect::surveil(2)].into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                    intervening_if: None,
                    program: vec![Effect::OptionalPayment {
                        cost: PaymentCost::All(vec![
                            PaymentCost::Mana(ManaCost::parse("{4}{U}{U}{B}{B}")),
                            PaymentCost::ExileFromGraveyard {
                                predicate: CardPredicate::default(),
                                count: 8,
                            },
                        ]),
                        if_paid: vec![Effect::transform_this()],
                        if_declined: Vec::new(),
                    }]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..creature.clone()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Ultimecia, Omnipotent".into(),
            subtypes: subtypes(&["Nightmare", "Warlock"]),
            power: Some(7),
            toughness: Some(7),
            color_override: Some(Colors::from_iter([Color::Blue, Color::Black])),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Transforms {
                    subject: TriggerSubject::This,
                    into: Some(CardPredicate {
                        named: Some("Ultimecia, Omnipotent".into()),
                        ..Default::default()
                    }),
                    or_enters: false,
                },
                intervening_if: None,
                program: vec![Effect::take_extra_turn()].into(),
            }],
            text_box: back_text.into(),
            ..creature
        })),
    }
}

fn ardyn_the_usurper() -> CardDefinition {
    let text_box = "Demons you control have menace, lifelink, and haste.\nStarscourge \u{2014} At the beginning of combat on your turn, exile up to one target creature card from a graveyard. If you exiled a card this way, create a token that's a copy of that card, except it's a 5/5 black Demon.";
    let card = TargetSpec::graveyard_card(CardPredicate::creature());
    typed_card(
        "fin.ardyn_the_usurper",
        "4627072e-9c72-4084-8021-690777342548",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Ardyn, the Usurper".into(),
            mana_cost: Some(ManaCost::parse("{5}{B}{B}{B}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Elder", "Human", "Noble"]),
            power: Some(4),
            toughness: Some(4),
            statics: vec![StaticAbility::continuous(
                StaticScope::you_control(CardPredicate::subtype("Demon")),
                None,
                vec![Modification::AddKeywords(Keywords::of(&[
                    Keyword::Menace,
                    Keyword::Lifelink,
                    Keyword::Haste,
                ]))],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 0,
                        ..TargetRequirement::one(card.clone())
                    },
                    effects: vec![
                        Effect::exile(ObjectSelector::Target(card)),
                        Effect::CreateTokenCopy {
                            count: 1.into(),
                            of: ObjectSelector::Moved,
                            exceptions: vec![
                                CopyException::SetBasePt {
                                    power: Some(5.into()),
                                    toughness: Some(5.into()),
                                },
                                CopyException::SetColors(Colors::from_iter([Color::Black])),
                                CopyException::SetTypes {
                                    types: vec![CardType::Creature],
                                    subtypes: subtypes(&["Demon"]),
                                },
                            ],
                            tapped: false,
                            tapped_and_attacking: false,
                        },
                    ],
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn circle_of_power() -> CardDefinition {
    let text_box = "You draw two cards and you lose 2 life. Create a 0/1 black Wizard creature token with \"Whenever you cast a noncreature spell, this token deals 1 damage to each opponent.\"\nWizards you control get +1/+0 and gain lifelink until end of turn.";
    let wizards = || ObjectSelector::each_you_control(CardPredicate::subtype("Wizard"));
    typed_card(
        "fin.circle_of_power",
        "c969bd0f-f174-4e2f-b95c-c9ccd5d0b8ba",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Circle of Power".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            spell_effects: vec![
                Effect::draw_cards(EffectValue::Fixed(2)),
                Effect::LoseLife {
                    player: PlayerSelector::You,
                    amount: EffectValue::Fixed(2),
                },
                Effect::create_tokens("token.wizard_0_1_b", 1),
                Effect::until_end_of_turn(wizards(), Modification::pump(1, 0)),
                Effect::until_end_of_turn(
                    wizards(),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Lifelink])),
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn choco_comet() -> CardDefinition {
    let text_box = "Choco-Comet deals X damage to any target.\nCreate a 2/2 green Bird creature token with \"Whenever a land you control enters, this token gets +1/+0 until end of turn.\"";
    let target = TargetSpec::any_target();
    typed_card(
        "fin.choco_comet",
        "8d8d3903-a7f4-4cd8-8d29-b4a173e4fbb2",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Choco-Comet".into(),
            mana_cost: Some(ManaCost::parse("{X}{R}{R}")),
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(target.clone()),
                    effects: vec![Effect::deal_damage(
                        EffectValue::X,
                        ObjectSelector::Target(target),
                    )],
                },
                Effect::create_tokens("token.bird_2_2_g_landfall", 1),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn mysidian_elder() -> CardDefinition {
    let text_box = "When this creature enters, create a 0/1 black Wizard creature token with \"Whenever you cast a noncreature spell, this token deals 1 damage to each opponent.\"";
    typed_card(
        "fin.mysidian_elder",
        "6bc39af4-be19-4889-b930-df7ebf7b9481",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Mysidian Elder".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            subtypes: subtypes(&["Human", "Wizard"]),
            power: Some(1),
            toughness: Some(3),
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.wizard_0_1_b",
                1,
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn chocobo_racetrack() -> CardDefinition {
    let text_box = "Landfall \u{2014} Whenever a land you control enters, create a 2/2 green Bird creature token with \"Whenever a land you control enters, this token gets +1/+0 until end of turn.\"";
    typed_card(
        "fin.chocobo_racetrack",
        "1565813b-6912-42f4-bae0-22136a2d6a92",
        [CardType::Artifact],
        PrintedCharacteristics {
            name: "Chocobo Racetrack".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}{G}")),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::card_type(CardType::Land)),
                vec![Effect::create_tokens("token.bird_2_2_g_landfall", 1)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn gysahl_greens() -> CardDefinition {
    let text_box = "Create a 2/2 green Bird creature token with \"Whenever a land you control enters, this token gets +1/+0 until end of turn.\"\nFlashback {6}{G} (You may cast this card from your graveyard for its flashback cost. Then exile it.)";
    typed_card(
        "fin.gysahl_greens",
        "020dee17-d85b-44c4-9faa-b1ef977956f4",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Gysahl Greens".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            spell_effects: vec![Effect::create_tokens("token.bird_2_2_g_landfall", 1)],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{6}{G}"),
                extra: Vec::new(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn rinoa_heartilly() -> CardDefinition {
    let text_box = "When Rinoa Heartilly enters, create Angelo, a legendary 1/1 green and white Dog creature token.\nAngelo Cannon \u{2014} Whenever Rinoa Heartilly attacks, another target creature you control gets +1/+1 until end of turn for each creature you control.";
    let other = TargetSpec::creature_you_control();
    let creatures = ObjectSelector::each_you_control(CardPredicate::creature()).count();
    typed_card(
        "fin.rinoa_heartilly",
        "ba79d293-bf42-48b6-a868-5249f4beeb76",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Rinoa Heartilly".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}{W}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Human", "Rebel", "Warlock"]),
            power: Some(4),
            toughness: Some(4),
            abilities: vec![
                Ability::enters(vec![Effect::create_tokens("token.angelo", 1)]),
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    program: vec![Effect::TargetClause {
                        requirement: TargetRequirement::another(other.clone()),
                        effects: vec![Effect::until_end_of_turn(
                            ObjectSelector::Target(other),
                            Modification::ModifyPt {
                                power: creatures.clone(),
                                toughness: creatures,
                            },
                        )],
                    }]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn torgal_a_fine_hound() -> CardDefinition {
    let text_box = "Whenever you cast your first Human creature spell each turn, that creature enters with an additional +1/+1 counter on it for each Dog and/or Wolf you control.\n{T}: Add one mana of any color.";
    let human_creature = CardPredicate {
        subtype: Some("Human".into()),
        ..CardPredicate::creature()
    };
    let dogs_and_wolves = ObjectSelector::each_you_control(CardPredicate {
        subtypes_any: subtypes(&["Dog", "Wolf"]),
        ..Default::default()
    });
    CardDefinition {
        key: "fin.torgal_a_fine_hound",
        scryfall_id: "0f5725aa-42bb-4dfd-9c15-135b38b33da3",
        printed: legendary(PrintedCharacteristics {
            name: "Torgal, A Fine Hound".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes(&["Wolf"]),
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Casts {
                    who: Actor::You,
                    predicate: human_creature,
                    nth: Some(1),
                    targets: SpellTargetFilter::Any,
                    owner: Actor::AnyPlayer,
                    cast_from: None, cast_outside_hand: false,
                },
                intervening_if: None,
                program: vec![Effect::until_end_of_turn(
                    ObjectSelector::Triggering,
                    Modification::replacement(ReplacementEffect::EntersWithCounters {
                        on: EntryScope::This,
                        kind: CounterKind::PlusOnePlusOne,
                        count: dogs_and_wolves.count(),
                        condition: None,
                    }),
                )]
                .into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::any_color_mana()],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn cloud_midgar_mercenary() -> CardDefinition {
    let text_box = "When Cloud enters, search your library for an Equipment card, reveal it, put it into your hand, then shuffle.\nAs long as Cloud is equipped, if a triggered ability of Cloud or an Equipment attached to it triggers, that ability triggers an additional time.";
    let is_equipped = Condition::SourceMatches(CardPredicate {
        equipped: true,
        ..Default::default()
    });
    CardDefinition {
        key: "fin.cloud_midgar_mercenary",
        scryfall_id: "2cf7e8a3-fad7-413d-b17c-7519a9cf5fb5",
        printed: legendary(PrintedCharacteristics {
            name: "Cloud, Midgar Mercenary".into(),
            mana_cost: Some(ManaCost::parse("{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes(&["Human", "Soldier", "Mercenary"]),
            power: Some(2),
            toughness: Some(1),
            abilities: vec![Ability::enters(vec![Effect::search_library(
                CardPredicate::subtype("Equipment"),
                1.into(),
                vec![Effect::return_to_hand(ObjectSelector::Selected)],
            )])],
            statics: vec![
                StaticAbility::TriggersAdditionalTime(AdditionalTriggers {
                    scope: StaticScope::This,
                    condition: Some(is_equipped.clone()),
                    on: None,
                    include_own_emblems: false,
                }),
                StaticAbility::TriggersAdditionalTime(AdditionalTriggers {
                    scope: StaticScope::AttachedToThis(Box::new(CardPredicate::subtype(
                        "Equipment",
                    ))),
                    condition: Some(is_equipped),
                    on: None,
                    include_own_emblems: false,
                }),
            ],
            text_box: text_box.into(),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn bartz_and_boko() -> CardDefinition {
    let text_box = "Affinity for Birds (This spell costs {1} less to cast for each Bird you control.)\nWhen Bartz and Boko enters, each other Bird you control deals damage equal to its power to target creature an opponent controls.";
    CardDefinition {
        key: "fin.bartz_and_boko",
        scryfall_id: "d818d574-2832-4a7a-a13b-aa6e695fdaa5",
        printed: legendary(PrintedCharacteristics {
            name: "Bartz and Boko".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes(&["Human", "Bird"]),
            power: Some(4),
            toughness: Some(3),
            statics: vec![CostModification::reduce(
                CostSubject::This,
                ObjectSelector::each_you_control(CardPredicate::subtype("Bird")).count(),
            )
            .into()],
            abilities: vec![Ability::enters(vec![Effect::DealDamage {
                amount: ObjectSelector::Affected.property(ObjectProperty::Power, Aggregate::Sum),
                what: ObjectSelector::Target(TargetSpec::creature_opponent_controls()),
                by: Some(ObjectSelector::each_other_you_control(
                    CardPredicate::subtype("Bird"),
                )),
            }])],
            text_box: text_box.into(),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn self_destruct() -> CardDefinition {
    let text_box = "Target creature you control deals X damage to any other target and X damage to itself, where X is its power.";
    typed_card(
        "fin.self_destruct",
        "7661003c-bf83-46bb-bcc0-8fbf5819ffa8",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Self-Destruct".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            targeting: vec![
                TargetRequirement::one(TargetSpec::creature_you_control()),
                TargetRequirement {
                    relation: Some(TargetRelation::DistinctFromEarlier),
                    ..TargetRequirement::one(TargetSpec::any_target())
                },
            ],
            spell_effects: vec![Effect::DealDamage {
                amount: ObjectSelector::Affected.property(ObjectProperty::Power, Aggregate::Sum),
                what: ObjectSelector::AllTargets,
                by: Some(ObjectSelector::ClauseTarget(0)),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn nibelheim_aflame() -> CardDefinition {
    let text_box = "Choose target creature you control. It deals damage equal to its power to each other creature. If this spell was cast from a graveyard, discard your hand and draw four cards.\nFlashback {5}{R}{R} (You may cast this card from your graveyard for its flashback cost. Then exile it.)";
    typed_card(
        "fin.nibelheim_aflame",
        "3d3e926a-74af-4996-849f-d31e0fdedeae",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Nibelheim Aflame".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{R}")),
            targeting: vec![TargetRequirement::one(TargetSpec::creature_you_control())],
            spell_effects: vec![
                Effect::DealDamage {
                    amount: ObjectSelector::Affected
                        .property(ObjectProperty::Power, Aggregate::Sum),
                    what: ObjectSelector::Each {
                        clause: ObjectClause::creature(),
                        controller: None,
                        except: Some(Except::Target),
                        max_mana_value: None,
                        exact_mana_value: None,
                    },
                    by: Some(ObjectSelector::ClauseTarget(0)),
                },
                Effect::If {
                    condition: Condition::CastFrom {
                        zone: Some(ZoneType::Graveyard),
                        owner: None,
                    },
                    then: vec![
                        Effect::DiscardHand {
                            who: PlayerSelector::You,
                        },
                        Effect::draw_cards(4.into()),
                    ],
                    otherwise: vec![],
                },
            ],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{5}{R}{R}"),
                extra: Vec::new(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn judgment_bolt() -> CardDefinition {
    let text_box = "Judgment Bolt deals 5 damage to target creature and X damage to that creature's controller, where X is the number of Equipment you control.";
    typed_card(
        "fin.judgment_bolt",
        "05b04b06-9271-4a28-a60e-287df0d1a4d1",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Judgment Bolt".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            // One damage event to the creature and its controller (CR 120.2).
            spell_effects: vec![Effect::Simultaneously {
                effects: vec![
                    Effect::deal_damage(5, ObjectSelector::ClauseTarget(0)),
                    Effect::DealDamageToPlayer {
                        player: PlayerSelector::TargetController,
                        amount: ObjectSelector::each_you_control(CardPredicate::subtype(
                            "Equipment",
                        ))
                        .count(),
                        by: None,
                    },
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn slash_of_light() -> CardDefinition {
    let text_box = "Slash of Light deals damage equal to the number of creatures you control plus the number of Equipment you control to target creature.";
    typed_card(
        "fin.slash_of_light",
        "da6d9529-3cb0-4adc-8209-b9b02db3bf54",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Slash of Light".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            spell_effects: vec![Effect::deal_damage(
                ObjectSelector::each_you_control(CardPredicate::creature())
                    .count()
                    .plus(
                        ObjectSelector::each_you_control(CardPredicate::subtype("Equipment"))
                            .count(),
                    ),
                ObjectSelector::Target(TargetSpec::creature()),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn rufus_shinra() -> CardDefinition {
    let text_box = "Whenever Rufus Shinra attacks, if you don't control a creature named Darkstar, create Darkstar, a legendary 2/2 white and black Dog creature token.";
    let darkstar = CardPredicate {
        named: Some("Darkstar".into()),
        ..CardPredicate::creature()
    };
    typed_card(
        "fin.rufus_shinra",
        "f5fff00b-c9a0-4e90-abc0-349f8716c885",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Rufus Shinra".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}{B}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Human", "Noble"]),
            power: Some(2),
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: Some(Condition::not(Condition::at_least(
                    ObjectSelector::each_you_control(darkstar).count(),
                    1,
                ))),
                program: vec![Effect::create_tokens("token.darkstar", 1)].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn cast_noncreature_spent(min_mana: i32, effects: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
        intervening_if: Some(Condition::at_least(
            ObjectSelector::Triggering.property(ObjectProperty::ManaSpent, Aggregate::Sum),
            min_mana,
        )),
        program: effects.into(),
    }
}

fn the_prima_vista() -> CardDefinition {
    let text_box = "Flying\nWhenever you cast a noncreature spell, if at least four mana was spent to cast it, The Prima Vista becomes an artifact creature until end of turn.\nCrew 2 (Tap any number of creatures you control with total power 2 or more: This Vehicle becomes an artifact creature until end of turn.)";
    typed_card(
        "fin.the_prima_vista",
        "e3998132-5746-4dde-9529-97d3ad7d7361",
        [CardType::Artifact],
        legendary(PrintedCharacteristics {
            name: "The Prima Vista".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}")),
            subtypes: subtypes(&["Vehicle"]),
            power: Some(5),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![cast_noncreature_spent(
                4,
                vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::BecomeCreature,
                )],
            )],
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
        }),
    )
}

fn sahagin() -> CardDefinition {
    let text_box = "Whenever you cast a noncreature spell, if at least four mana was spent to cast it, put a +1/+1 counter on this creature and it can't be blocked this turn.";
    typed_card(
        "fin.sahagin",
        "516940c7-c271-4f64-af75-c7ba98548382",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Sahagin".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            subtypes: subtypes(&["Merfolk", "Warrior"]),
            power: Some(1),
            toughness: Some(3),
            abilities: vec![cast_noncreature_spent(
                4,
                vec![
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::Restriction(Restriction::CantBeBlocked),
                    ),
                ],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn ultros_obnoxious_octopus() -> CardDefinition {
    let text_box = "Whenever you cast a noncreature spell, if at least four mana was spent to cast it, tap target creature an opponent controls and put a stun counter on it. (If a permanent with a stun counter would become untapped, remove one from it instead.)\nWhenever you cast a noncreature spell, if at least eight mana was spent to cast it, put eight +1/+1 counters on Ultros.";
    let foe = TargetSpec::creature_opponent_controls();
    typed_card(
        "fin.ultros_obnoxious_octopus",
        "14379198-9a0a-4853-9d51-fb074a24b1c0",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Ultros, Obnoxious Octopus".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            subtypes: subtypes(&["Octopus"]),
            power: Some(2),
            toughness: Some(1),
            abilities: vec![
                cast_noncreature_spent(
                    4,
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(foe.clone()),
                        effects: vec![
                            Effect::tap(ObjectSelector::Target(foe.clone())),
                            Effect::put_counters(ObjectSelector::Target(foe), CounterKind::Stun, 1),
                        ],
                    }],
                ),
                cast_noncreature_spent(
                    8,
                    vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::PlusOnePlusOne,
                        8,
                    )],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn blazing_bomb() -> CardDefinition {
    let text_box = "Whenever you cast a noncreature spell, if at least four mana was spent to cast it, put a +1/+1 counter on this creature.\nBlow Up \u{2014} {T}, Sacrifice this creature: It deals damage equal to its power to target creature. Activate only as a sorcery.";
    typed_card(
        "fin.blazing_bomb",
        "70f47277-ca47-428a-808f-0fb32e820a71",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Blazing Bomb".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            subtypes: subtypes(&["Elemental"]),
            power: Some(1),
            toughness: Some(1),
            abilities: vec![cast_noncreature_spent(
                4,
                vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                ],
                effects: vec![Effect::deal_damage(
                    ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
                    ObjectSelector::Target(TargetSpec::creature()),
                )],
                restrictions: ActivationRestrictions {
                    sorcery_timing: true,
                    ..Default::default()
                },
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn prompto_argentum() -> CardDefinition {
    let text_box = "Haste\nSelfie Shot \u{2014} Whenever you cast a noncreature spell, if at least four mana was spent to cast it, create a Treasure token.";
    typed_card(
        "fin.prompto_argentum",
        "4c617bcd-05f8-40c2-bb38-489bc863ce6b",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Prompto Argentum".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            subtypes: subtypes(&["Human", "Scout"]),
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Haste]),
            abilities: vec![cast_noncreature_spent(
                4,
                vec![Effect::create_tokens("token.treasure", 1)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn shantotto_tactician_magician() -> CardDefinition {
    let text_box = "Whenever you cast a noncreature spell, Shantotto gets +X/+0 until end of turn, where X is the amount of mana spent to cast that spell. If X is 4 or more, draw a card.";
    let mana_spent = ObjectSelector::Triggering.property(ObjectProperty::ManaSpent, Aggregate::Sum);
    typed_card(
        "fin.shantotto_tactician_magician",
        "eff984b2-6ea9-4471-91c5-99c47f87f10b",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Shantotto, Tactician Magician".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{R}")),
            subtypes: subtypes(&["Dwarf", "Wizard"]),
            power: Some(0),
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                intervening_if: None,
                program: vec![
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::ModifyPt {
                            power: mana_spent.clone(),
                            toughness: 0.into(),
                        },
                    ),
                    Effect::If {
                        condition: Condition::at_least(mana_spent, 4),
                        then: vec![Effect::draw_cards(1.into())],
                        otherwise: vec![],
                    },
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn tellah_great_sage() -> CardDefinition {
    let text_box = "Whenever you cast a noncreature spell, create a 1/1 colorless Hero creature token. If four or more mana was spent to cast that spell, draw two cards. If eight or more mana was spent to cast that spell, sacrifice Tellah and it deals that much damage to each opponent.";
    let mana_spent = ObjectSelector::Triggering.property(ObjectProperty::ManaSpent, Aggregate::Sum);
    typed_card(
        "fin.tellah_great_sage",
        "a67793ef-ef80-4434-9c54-e3fd8a270bbe",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Tellah, Great Sage".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}{R}")),
            subtypes: subtypes(&["Human", "Wizard"]),
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                intervening_if: None,
                program: vec![
                    Effect::create_tokens("token.hero", 1),
                    Effect::If {
                        condition: Condition::at_least(mana_spent.clone(), 4),
                        then: vec![Effect::draw_cards(2.into())],
                        otherwise: vec![],
                    },
                    Effect::If {
                        condition: Condition::at_least(mana_spent.clone(), 8),
                        then: vec![
                            Effect::sacrifice_this(),
                            Effect::DealDamageToPlayer {
                                by: None,
                                player: PlayerSelector::EachOpponent,
                                amount: mana_spent,
                            },
                        ],
                        otherwise: vec![],
                    },
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn shambling_cieth() -> CardDefinition {
    let text_box = "This creature enters tapped.\nWhenever you cast a noncreature spell, you may pay {B}. If you do, return this card from your graveyard to your hand.";
    typed_card(
        "fin.shambling_cieth",
        "f02ce338-4fe2-44b0-a896-3ed7e6c874a3",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Shambling Cie'th".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            subtypes: subtypes(&["Mutant", "Horror"]),
            power: Some(3),
            toughness: Some(3),
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::InGraveyard {
                    condition: Box::new(TriggerCondition::casts(
                        Actor::You,
                        CardPredicate::noncreature(),
                    )),
                },
                intervening_if: None,
                program: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::parse("{B}")),
                    if_paid: vec![Effect::return_to_hand(ObjectSelector::This)],
                    if_declined: vec![],
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn black_waltz_no_3() -> CardDefinition {
    let text_box = "Flying, deathtouch\nWhenever you cast a noncreature spell, Black Waltz No. 3 deals 2 damage to each opponent.";
    typed_card(
        "fin.black_waltz_no_3",
        "fe86e41b-b0f6-4aa1-8827-c095c721f304",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Black Waltz No. 3".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{R}")),
            subtypes: subtypes(&["Wizard"]),
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Deathtouch]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                intervening_if: None,
                program: vec![Effect::DealDamageToPlayer {
                    by: None,
                    player: PlayerSelector::EachOpponent,
                    amount: 2.into(),
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn queen_brahne() -> CardDefinition {
    let text_box = "Prowess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn.)\nWhenever Queen Brahne attacks, create a 0/1 black Wizard creature token with \"Whenever you cast a noncreature spell, this token deals 1 damage to each opponent.\"";
    typed_card(
        "fin.queen_brahne",
        "c38c98bb-74c9-460f-9997-ea5c5f922347",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Queen Brahne".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            subtypes: subtypes(&["Human", "Noble"]),
            power: Some(2),
            toughness: Some(1),
            abilities: vec![
                Ability::prowess(),
                attack_trigger(vec![Effect::create_tokens("token.wizard_0_1_b", 1)]),
            ],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn matoya_archon_elder() -> CardDefinition {
    let text_box = "Whenever you scry or surveil, draw a card. (Draw after you scry or surveil.)";
    typed_card(
        "fin.matoya_archon_elder",
        "1dd61cf6-2fb5-4cff-ab00-7677ac85774c",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Matoya, Archon Elder".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            subtypes: subtypes(&["Human", "Warlock"]),
            power: Some(1),
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Performs {
                    who: Actor::You,
                    any_of: vec![KeywordAction::Scry, KeywordAction::Surveil],
                },
                intervening_if: None,
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn creature_or_artifact() -> CardPredicate {
    CardPredicate {
        card_types_any: vec![CardType::Creature, CardType::Artifact],
        ..Default::default()
    }
}

fn aerith_gainsborough() -> CardDefinition {
    let text_box = "Lifelink\nWhenever you gain life, put a +1/+1 counter on Aerith Gainsborough.\nWhen Aerith Gainsborough dies, put X +1/+1 counters on each legendary creature you control, where X is the number of +1/+1 counters on Aerith Gainsborough.";
    let legendary_creature = CardPredicate {
        supertype: Some("legendary".into()),
        ..CardPredicate::creature()
    };
    typed_card(
        "fin.aerith_gainsborough",
        "e86328b6-ded2-41df-8b6e-4a770e7b171e",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Aerith Gainsborough".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            subtypes: subtypes(&["Human", "Cleric"]),
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Lifelink]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::GainsLife {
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
                },
                dies_trigger(vec![Effect::put_counters(
                    ObjectSelector::each_you_control(legendary_creature),
                    CounterKind::PlusOnePlusOne,
                    ObjectSelector::This.property(
                        ObjectProperty::Counters(CounterKind::PlusOnePlusOne),
                        Aggregate::Sum,
                    ),
                )]),
            ],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn minwu_white_mage() -> CardDefinition {
    let text_box = "Vigilance, lifelink\nWhenever you gain life, put a +1/+1 counter on each Cleric you control.";
    typed_card(
        "fin.minwu_white_mage",
        "6822144f-f0eb-4e10-a217-52cad36d2973",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Minwu, White Mage".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}{W}")),
            subtypes: subtypes(&["Human", "Cleric"]),
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Vigilance, Keyword::Lifelink]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::GainsLife {
                    who: Actor::You,
                    nth: None,
                },
                intervening_if: None,
                program: vec![Effect::put_counters(
                    ObjectSelector::each_you_control(CardPredicate::subtype("Cleric")),
                    CounterKind::PlusOnePlusOne,
                    1,
                )]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn graha_tia() -> CardDefinition {
    let text_box = "Reach\nThe Allagan Eye \u{2014} Whenever one or more other creatures and/or artifacts you control die, draw a card. This ability triggers only once each turn.";
    typed_card(
        "fin.graha_tia",
        "076a8eca-ed73-4ee9-aab4-d9d43d394ee6",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "G'raha Tia".into(),
            mana_cost: Some(ManaCost::parse("{4}{W}")),
            subtypes: subtypes(&["Cat", "Archer"]),
            power: Some(3),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Reach]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::Dies {
                        subject: TriggerSubject::another_you_control(creature_or_artifact()),
                        per: Per::Batch,
                    }),
                },
                intervening_if: None,
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn al_bhed_salvagers() -> CardDefinition {
    let text_box = "Whenever this creature or another creature or artifact you control dies, target opponent loses 1 life and you gain 1 life.";
    typed_card(
        "fin.al_bhed_salvagers",
        "58ccdcfc-a669-480f-bded-4273cfaf2045",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Al Bhed Salvagers".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            subtypes: subtypes(&["Human", "Artificer", "Warrior"]),
            power: Some(2),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::ThisOr(Box::new(
                    TriggerSubject::another_you_control(creature_or_artifact()),
                ))),
                intervening_if: None,
                program: vec![
                    Effect::LoseLife {
                        player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                        amount: 1.into(),
                    },
                    Effect::gain_life(1),
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn judge_magister_gabranth() -> CardDefinition {
    let text_box = "Menace (This creature can't be blocked except by two or more creatures.)\nWhenever another creature or artifact you control dies, put a +1/+1 counter on Judge Magister Gabranth.";
    typed_card(
        "fin.judge_magister_gabranth",
        "f9e64cb6-48f7-41d3-99e7-4b0bc3b33fd7",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Judge Magister Gabranth".into(),
            mana_cost: Some(ManaCost::parse("{W}{B}")),
            subtypes: subtypes(&["Human", "Advisor", "Knight"]),
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::another_you_control(
                    creature_or_artifact(),
                )),
                intervening_if: None,
                program: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn sephiroth_planets_heir() -> CardDefinition {
    let text_box = "Vigilance (Attacking doesn't cause this creature to tap.)\nWhen Sephiroth enters, creatures your opponents control get -2/-2 until end of turn.\nWhenever a creature an opponent controls dies, put a +1/+1 counter on Sephiroth.";
    typed_card(
        "fin.sephiroth_planets_heir",
        "abd73e52-62f0-4e89-9dc6-90ff0bc2a9b7",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Sephiroth, Planet's Heir".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}{B}")),
            subtypes: subtypes(&["Human", "Avatar", "Soldier"]),
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![
                Ability::enters(vec![Effect::until_end_of_turn(
                    ObjectSelector::each(ObjectClause::creature_opponent_controls()),
                    Modification::pump(-2, -2),
                )]),
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::matching(
                        Actor::Opponent,
                        CardPredicate::creature(),
                        false,
                    )),
                    intervening_if: None,
                    program: vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::PlusOnePlusOne,
                        1,
                    )]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn jenova_ancient_calamity() -> CardDefinition {
    let text_box = "At the beginning of combat on your turn, put a number of +1/+1 counters equal to Jenova's power on up to one other target creature. That creature becomes a Mutant in addition to its other types.\nWhenever a Mutant you control dies during your turn, you draw cards equal to its power.";
    let creature = TargetSpec::creature();
    typed_card(
        "fin.jenova_ancient_calamity",
        "534f98ee-7bc2-44d6-b49f-f57c051807d5",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Jenova, Ancient Calamity".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{G}")),
            subtypes: subtypes(&["Alien"]),
            power: Some(1),
            toughness: Some(5),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                    intervening_if: None,
                    program: vec![Effect::TargetClause {
                        requirement: TargetRequirement {
                            another: true,
                            ..TargetRequirement::up_to(1, creature.clone())
                        },
                        effects: vec![
                            Effect::put_counters(
                                ObjectSelector::Target(creature.clone()),
                                CounterKind::PlusOnePlusOne,
                                ObjectSelector::This
                                    .property(ObjectProperty::Power, Aggregate::Sum),
                            ),
                            Effect::ApplyContinuous {
                                affected: ObjectSelector::Target(creature),
                                modification: Modification::AddSubtypes(vec!["Mutant".into()]),
                                duration: EffectDuration::Indefinite,
                            },
                        ],
                    }]
                    .into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::ActiveIf {
                        active_if: Condition::YourTurn,
                        condition: Box::new(TriggerCondition::dies(TriggerSubject::you_control(
                            CardPredicate::subtype("Mutant"),
                        ))),
                    },
                    intervening_if: None,
                    program: vec![Effect::draw_cards(
                        ObjectSelector::Triggering.property(ObjectProperty::Power, Aggregate::Sum),
                    )]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn galufs_final_act() -> CardDefinition {
    let text_box = "Until end of turn, target creature gets +1/+0 and gains \"When this creature dies, put a number of +1/+1 counters equal to its power on up to one target creature.\"";
    let creature = TargetSpec::creature();
    let granted = dies_trigger(vec![Effect::TargetClause {
        requirement: TargetRequirement::up_to(1, creature.clone()),
        effects: vec![Effect::put_counters(
            ObjectSelector::Target(creature),
            CounterKind::PlusOnePlusOne,
            ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
        )],
    }]);
    typed_card(
        "fin.galufs_final_act",
        "0ce05634-6c01-4941-a135-904cb4e33ac4",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Galuf's Final Act".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            spell_effects: vec![
                Effect::until_end_of_turn(
                    ObjectSelector::ClauseTarget(0),
                    Modification::pump(1, 0),
                ),
                Effect::until_end_of_turn(
                    ObjectSelector::ClauseTarget(0),
                    Modification::GrantTriggered(Box::new(granted)),
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn kain_traitorous_dragoon() -> CardDefinition {
    let text_box = "Jump \u{2014} During your turn, Kain has flying.\nWhenever Kain deals combat damage to a player, that player gains control of Kain. If they do, you draw that many cards, create that many tapped Treasure tokens, then lose that much life.";
    typed_card(
        "fin.kain_traitorous_dragoon",
        "f8c86be0-e1b3-4a78-9254-238dd936914b",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Kain, Traitorous Dragoon".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            subtypes: subtypes(&["Human", "Knight"]),
            power: Some(2),
            toughness: Some(4),
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::This,
                keywords: Keywords::of(&[Keyword::Flying]),
                condition: Some(Condition::YourTurn),
            })],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::This,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![
                    Effect::GainControl {
                        player: PlayerSelector::TriggeringPlayer,
                        what: ObjectSelector::This,
                        duration: EffectDuration::Indefinite,
                    },
                    Effect::if_you_do(vec![
                        Effect::draw_cards(EffectValue::TriggeringAmount),
                        Effect::CreateToken {
                            token: "token.treasure".into(),
                            count: EffectValue::TriggeringAmount,
                            tapped_and_attacking: false,
                            tapped: true,
                            base_pt: None,
                        },
                        Effect::LoseLife {
                            player: PlayerSelector::You,
                            amount: EffectValue::TriggeringAmount,
                        },
                    ]),
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn ultimecia_temporal_threat() -> CardDefinition {
    let text_box = "When Ultimecia enters, tap all creatures your opponents control.\nWhenever a creature you control deals combat damage to a player, draw a card.";
    typed_card(
        "fin.ultimecia_temporal_threat",
        "b64e4475-f1c6-4d85-b42f-6d84d06855bb",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Ultimecia, Temporal Threat".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}{U}")),
            subtypes: subtypes(&["Human", "Warlock"]),
            power: Some(4),
            toughness: Some(4),
            abilities: vec![
                Ability::enters(vec![Effect::tap(ObjectSelector::each(
                    ObjectClause::creature_opponent_controls(),
                ))]),
                Ability::Triggered {
                    condition: TriggerCondition::DealsCombatDamage {
                        subject: TriggerSubject::you_control(CardPredicate::creature()),
                        to: Some(Actor::AnyPlayer),
                        per: Per::Object,
                    },
                    intervening_if: None,
                    program: vec![Effect::draw_cards(1.into())].into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn deadly_embrace() -> CardDefinition {
    let text_box = "Destroy target creature an opponent controls. Then draw a card for each creature that died this turn.";
    typed_card(
        "fin.deadly_embrace",
        "a11cb85c-85dd-435c-8303-4d0d18bdb1e9",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Deadly Embrace".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}{B}")),
            spell_effects: vec![
                Effect::destroy(ObjectSelector::Target(
                    TargetSpec::creature_opponent_controls(),
                )),
                Effect::draw_cards(EffectValue::TurnHistory {
                    who: PlayerSelector::EachPlayer,
                    count: TurnCount::CreaturesDied,
                    turn: HistoryTurn::ThisTurn,
                    aggregate: Aggregate::Sum,
                }),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn hope_estheim() -> CardDefinition {
    let text_box = "Lifelink\nAt the beginning of your end step, each opponent mills X cards, where X is the amount of life you gained this turn.";
    typed_card(
        "fin.hope_estheim",
        "fbdb68cc-5516-481a-94c5-59f6c69b8a17",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Hope Estheim".into(),
            mana_cost: Some(ManaCost::parse("{W}{U}")),
            subtypes: subtypes(&["Human", "Wizard"]),
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Lifelink]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: None,
                program: vec![Effect::MillCards {
                    count: EffectValue::TurnHistory {
                        who: PlayerSelector::You,
                        count: TurnCount::LifeGained,
                        turn: HistoryTurn::ThisTurn,
                        aggregate: Aggregate::Sum,
                    },
                    target: None,
                    player: Some(PlayerSelector::EachOpponent),
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn magic_pot() -> CardDefinition {
    let text_box = "When this creature dies, create a Treasure token. (It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")\n{2}, {T}: Exile target card from a graveyard.";
    typed_card(
        "fin.magic_pot",
        "57d07ca0-5618-4a90-a605-ca14a193ce3b",
        [CardType::Artifact, CardType::Creature],
        PrintedCharacteristics {
            name: "Magic Pot".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            subtypes: subtypes(&["Goblin", "Construct"]),
            power: Some(1),
            toughness: Some(4),
            abilities: vec![dies_trigger(vec![Effect::create_tokens(
                "token.treasure",
                1,
            )])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::exile(ObjectSelector::Target(
                    TargetSpec::graveyard_card(CardPredicate::default()),
                ))],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn loporrit_scout() -> CardDefinition {
    let text_box =
        "Whenever another creature you control enters, this creature gets +1/+1 until end of turn.";
    typed_card(
        "fin.loporrit_scout",
        "a182bc66-bfda-4bf5-bd12-3de5dba60945",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Loporrit Scout".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            subtypes: subtypes(&["Rabbit", "Scout"]),
            power: Some(3),
            toughness: Some(2),
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(CardPredicate::creature()),
                vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(1, 1),
                )],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn adelbert_steiner() -> CardDefinition {
    let text_box = "Lifelink\nAdelbert Steiner gets +1/+1 for each Equipment you control.";
    let equipment = ObjectSelector::each_you_control(CardPredicate::subtype("Equipment")).count();
    typed_card(
        "fin.adelbert_steiner",
        "1a67a991-1e52-4676-a2e3-2bc7aa943ab3",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Adelbert Steiner".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            subtypes: subtypes(&["Human", "Knight"]),
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Lifelink]),
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                None,
                vec![Modification::ModifyPt {
                    power: equipment.clone(),
                    toughness: equipment,
                }],
            )],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn gaelicat() -> CardDefinition {
    let text_box = "Flying, vigilance\nAs long as you control two or more artifacts, this creature gets +2/+0.";
    typed_card(
        "fin.gaelicat",
        "29606c49-e1a4-49c3-883b-9122c08bbbc7",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Gaelicat".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            subtypes: subtypes(&["Cat"]),
            power: Some(1),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Artifact))
                        .count(),
                    2,
                )),
                vec![Modification::pump(2, 0)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn snow_villiers() -> CardDefinition {
    let text_box =
        "Vigilance\nSnow Villiers's power is equal to the number of creatures you control.";
    typed_card(
        "fin.snow_villiers",
        "399bb699-e61d-4b41-b6e9-e594cbad6194",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Snow Villiers".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            subtypes: subtypes(&["Human", "Rebel", "Monk"]),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            statics: vec![StaticAbility::cda(vec![Modification::SetBasePt {
                power: Some(ObjectSelector::each_you_control(CardPredicate::creature()).count()),
                toughness: None,
            }])],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn youre_not_alone() -> CardDefinition {
    let text_box = "Target creature gets +2/+2 until end of turn. If you control three or more creatures, it gets +4/+4 until end of turn instead.";
    typed_card(
        "fin.youre_not_alone",
        "1867b5cb-2bb0-4f49-b302-036fdffa2344",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "You're Not Alone".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            spell_effects: vec![Effect::If {
                condition: Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate::creature()).count(),
                    3,
                ),
                then: vec![Effect::until_end_of_turn(
                    ObjectSelector::ClauseTarget(0),
                    Modification::pump(4, 4),
                )],
                otherwise: vec![Effect::until_end_of_turn(
                    ObjectSelector::ClauseTarget(0),
                    Modification::pump(2, 2),
                )],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn scorpion_sentinel() -> CardDefinition {
    let text_box = "As long as you control seven or more lands, this creature gets +3/+0.";
    typed_card(
        "fin.scorpion_sentinel",
        "08ab5220-e5c1-472e-8217-97fd60e1773c",
        [CardType::Artifact, CardType::Creature],
        PrintedCharacteristics {
            name: "Scorpion Sentinel".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            subtypes: subtypes(&["Robot", "Scorpion"]),
            power: Some(1),
            toughness: Some(4),
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Land))
                        .count(),
                    7,
                )),
                vec![Modification::pump(3, 0)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn demon_wall() -> CardDefinition {
    let text_box = "Defender\nMenace (This creature can't be blocked except by two or more creatures.)\nAs long as this creature has a counter on it, it can attack as though it didn't have defender.\n{5}{B}: Put two +1/+1 counters on this creature.";
    typed_card(
        "fin.demon_wall",
        "13abd96c-d1af-43d0-b3a4-ac3db20e3b51",
        [CardType::Artifact, CardType::Creature],
        PrintedCharacteristics {
            name: "Demon Wall".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            subtypes: subtypes(&["Demon", "Wall"]),
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Defender, Keyword::Menace]),
            statics: vec![StaticAbility::CombatRule {
                scope: StaticScope::This,
                rule: CombatRule::AttacksDespiteDefender,
                condition: Some(Condition::not(Condition::SourceMatches(CardPredicate {
                    no_counters: true,
                    ..Default::default()
                }))),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}{B}"),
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
    )
}

fn barret_wallace() -> CardDefinition {
    let text_box = "Reach\nWhenever Barret Wallace attacks, it deals damage equal to the number of equipped creatures you control to defending player.";
    let equipped_creatures = ObjectSelector::each_you_control(CardPredicate {
        equipped: true,
        ..CardPredicate::creature()
    })
    .count();
    typed_card(
        "fin.barret_wallace",
        "1a504dff-5857-4a61-ab99-616d5df7cf5a",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Barret Wallace".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            subtypes: subtypes(&["Human", "Rebel"]),
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Reach]),
            abilities: vec![attack_trigger(vec![Effect::DealDamageToPlayer {
                by: None,
                player: PlayerSelector::EachOpponent,
                amount: equipped_creatures,
            }])],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn cactuar() -> CardDefinition {
    let text_box = "Trample\nAt the beginning of your end step, if this creature didn't enter the battlefield this turn, return it to its owner's hand.";
    typed_card(
        "fin.cactuar",
        "d5273db4-6214-41e4-825a-612fca8bbe03",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Cactuar".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            subtypes: subtypes(&["Plant"]),
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: Some(Condition::not(Condition::SourceMatches(CardPredicate {
                    entered_this_turn: true,
                    ..Default::default()
                }))),
                program: vec![Effect::return_to_hand(ObjectSelector::This)].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn gigantoad() -> CardDefinition {
    let text_box = "As long as you control seven or more lands, this creature gets +2/+2.";
    typed_card(
        "fin.gigantoad",
        "bc10d648-4053-460f-bc52-9c20477bf6de",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Gigantoad".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            subtypes: subtypes(&["Frog"]),
            power: Some(4),
            toughness: Some(4),
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Land))
                        .count(),
                    7,
                )),
                vec![Modification::pump(2, 2)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn gran_pulse_ochu() -> CardDefinition {
    let text_box = "Deathtouch\n{8}: Until end of turn, this creature gets +1/+1 for each permanent card in your graveyard.";
    let perms = ObjectSelector::graveyard(Actor::You, CardPredicate::permanent()).count();
    typed_card(
        "fin.gran_pulse_ochu",
        "4dced21f-478c-4500-9484-af5864dea5cc",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Gran Pulse Ochu".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            subtypes: subtypes(&["Plant", "Beast"]),
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{8}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::ModifyPt {
                        power: perms.clone(),
                        toughness: perms,
                    },
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn jumbo_cactuar() -> CardDefinition {
    let text_box = "10,000 Needles \u{2014} Whenever this creature attacks, it gets +9999/+0 until end of turn.";
    typed_card(
        "fin.jumbo_cactuar",
        "db01c222-8795-47e9-a789-e7f749a3ee7d",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Jumbo Cactuar".into(),
            mana_cost: Some(ManaCost::parse("{5}{G}{G}")),
            subtypes: subtypes(&["Plant"]),
            power: Some(1),
            toughness: Some(7),
            abilities: vec![attack_trigger(vec![Effect::until_end_of_turn(
                ObjectSelector::This,
                Modification::pump(9999, 0),
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn ride_the_shoopuf() -> CardDefinition {
    let text_box = "Landfall \u{2014} Whenever a land you control enters, put a +1/+1 counter on target creature you control.\n{5}{G}{G}: This enchantment becomes a 7/7 Beast creature in addition to its other types.";
    typed_card(
        "fin.ride_the_shoopuf",
        "19ad36d6-8bf4-490c-9980-b98a470af892",
        [CardType::Enchantment],
        PrintedCharacteristics {
            name: "Ride the Shoopuf".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::card_type(CardType::Land)),
                vec![Effect::put_counters(
                    ObjectSelector::Target(TargetSpec::creature_you_control()),
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}{G}{G}"),
                effects: vec![
                    Effect::ApplyContinuous {
                        affected: ObjectSelector::This,
                        modification: Modification::BecomeCreature,
                        duration: EffectDuration::Indefinite,
                    },
                    Effect::ApplyContinuous {
                        affected: ObjectSelector::This,
                        modification: Modification::AddSubtypes(vec!["Beast".into()]),
                        duration: EffectDuration::Indefinite,
                    },
                    Effect::ApplyContinuous {
                        affected: ObjectSelector::This,
                        modification: Modification::SetBasePt {
                            power: Some(7.into()),
                            toughness: Some(7.into()),
                        },
                        duration: EffectDuration::Indefinite,
                    },
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn tifa_lockhart() -> CardDefinition {
    let text_box = "Trample\nLandfall \u{2014} Whenever a land you control enters, double Tifa Lockhart's power until end of turn.";
    typed_card(
        "fin.tifa_lockhart",
        "fb781323-2746-405d-a9b2-e778c037a6e9",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Tifa Lockhart".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            subtypes: subtypes(&["Human", "Monk"]),
            power: Some(1),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::card_type(CardType::Land)),
                vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::ModifyPt {
                        power: ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
                        toughness: 0.into(),
                    },
                )],
            )],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn cid_timeless_artificer() -> CardDefinition {
    let text_box = "Artifact creatures and Heroes you control get +1/+1 for each Artificer you control and each Artificer card in your graveyard.\nA deck can have any number of cards named Cid, Timeless Artificer.\nCycling {W}{U} ({W}{U}, Discard this card: Draw a card.)";
    let artifact_creature = CardPredicate {
        card_type: Some(CardType::Creature),
        card_types_any: vec![CardType::Artifact],
        ..Default::default()
    };
    let scope = StaticScope::you_control(CardPredicate {
        any_of: vec![artifact_creature, CardPredicate::subtype("Hero")],
        ..Default::default()
    });
    let artificers = ObjectSelector::each_you_control(CardPredicate::subtype("Artificer"))
        .count()
        .plus(ObjectSelector::graveyard(Actor::You, CardPredicate::subtype("Artificer")).count());
    typed_card(
        "fin.cid_timeless_artificer",
        "7fb99393-d2b6-40a6-8de7-317efdc4c50b",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Cid, Timeless Artificer".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{U}")),
            subtypes: subtypes(&["Human", "Artificer"]),
            power: Some(4),
            toughness: Some(4),
            statics: vec![
                StaticAbility::continuous(
                    scope,
                    None,
                    vec![Modification::ModifyPt {
                        power: artificers.clone(),
                        toughness: artificers,
                    }],
                ),
                StaticAbility::AnyNumberInDeck,
            ],
            activated_abilities: vec![ActivatedAbilityDefinition::cycling(ManaCost::parse(
                "{W}{U}",
            ))],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn cloud_of_darkness() -> CardDefinition {
    let text_box = "Flying\nParticle Beam \u{2014} When Cloud of Darkness enters, target creature an opponent controls gets -X/-X until end of turn, where X is the number of permanent cards in your graveyard.";
    let neg_perms = ObjectSelector::graveyard(Actor::You, CardPredicate::permanent())
        .count()
        .negated();
    typed_card(
        "fin.cloud_of_darkness",
        "a292094a-674a-401f-8776-ba5ebe57c946",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Cloud of Darkness".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{G}{G}")),
            subtypes: subtypes(&["Avatar"]),
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature_opponent_controls()),
                Modification::ModifyPt {
                    power: neg_perms.clone(),
                    toughness: neg_perms,
                },
            )])],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn golbez_crystal_collector() -> CardDefinition {
    let text_box = "Whenever an artifact you control enters, surveil 1.\nAt the beginning of your end step, if you control four or more artifacts, return target creature card from your graveyard to your hand. Then if you control eight or more artifacts, each opponent loses life equal to that card's power.";
    let artifacts =
        ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Artifact)).count();
    typed_card(
        "fin.golbez_crystal_collector",
        "849f5716-7211-4e93-a220-f88d49f937f4",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Golbez, Crystal Collector".into(),
            mana_cost: Some(ManaCost::parse("{U}{B}")),
            subtypes: subtypes(&["Human", "Wizard"]),
            power: Some(1),
            toughness: Some(4),
            abilities: vec![
                Ability::when_enters(
                    TriggerSubject::you_control(CardPredicate::card_type(CardType::Artifact)),
                    vec![Effect::surveil(1)],
                ),
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                    intervening_if: Some(Condition::at_least(artifacts.clone(), 4)),
                    program: vec![
                        Effect::return_to_hand(ObjectSelector::Target(
                            TargetSpec::graveyard_card_you_own(CardPredicate::creature()),
                        )),
                        Effect::If {
                            condition: Condition::at_least(artifacts, 8),
                            then: vec![Effect::LoseLife {
                                player: PlayerSelector::EachOpponent,
                                amount: ObjectSelector::Moved
                                    .property(ObjectProperty::Power, Aggregate::Sum),
                            }],
                            otherwise: vec![],
                        },
                    ]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn omega_heartless_evolution() -> CardDefinition {
    let text_box = "Wave Cannon \u{2014} When Omega enters, for each opponent, tap up to one target nonland permanent that opponent controls. Put X stun counters on each of those permanents and you gain X life, where X is the number of nonbasic lands you control. (If a permanent with a stun counter would become untapped, remove one from it instead.)";
    let opp_nonland = TargetSpec::permanent_opponent_controls(CardPredicate::nonland());
    let nonbasics = ObjectSelector::each_you_control(CardPredicate::nonbasic_land()).count();
    typed_card(
        "fin.omega_heartless_evolution",
        "9a8eb7e6-0c0b-42d0-aa90-2d3d29bc15aa",
        [CardType::Artifact, CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Omega, Heartless Evolution".into(),
            mana_cost: Some(ManaCost::parse("{5}{G}{U}")),
            subtypes: subtypes(&["Robot"]),
            power: Some(8),
            toughness: Some(8),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, opp_nonland.clone()),
                effects: vec![
                    Effect::tap(ObjectSelector::Target(opp_nonland.clone())),
                    Effect::put_counters(
                        ObjectSelector::Target(opp_nonland),
                        CounterKind::Stun,
                        nonbasics.clone(),
                    ),
                    Effect::gain_life(nonbasics),
                ],
            }])],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn tidus_blitzball_star() -> CardDefinition {
    let text_box = "Whenever an artifact you control enters, put a +1/+1 counter on Tidus.\nWhenever Tidus attacks, tap target creature an opponent controls.";
    typed_card(
        "fin.tidus_blitzball_star",
        "aa851d68-a7a4-48c0-9cd7-d3d2e079f3a1",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Tidus, Blitzball Star".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}{U}")),
            subtypes: subtypes(&["Human", "Warrior"]),
            power: Some(2),
            toughness: Some(1),
            abilities: vec![
                Ability::when_enters(
                    TriggerSubject::you_control(CardPredicate::card_type(CardType::Artifact)),
                    vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                ),
                attack_trigger(vec![Effect::tap(ObjectSelector::Target(
                    TargetSpec::creature_opponent_controls(),
                ))]),
            ],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn rosa_resolute_white_mage() -> CardDefinition {
    let text_box = "Reach (This creature can block creatures with flying.)\nAt the beginning of combat on your turn, put a +1/+1 counter on target creature you control. It gains lifelink until end of turn. (Damage dealt by the creature also causes you to gain that much life.)";
    let ally = TargetSpec::creature_you_control();
    typed_card(
        "fin.rosa_resolute_white_mage",
        "c44e0ad6-9f44-4e4c-8c3b-3ee99409a740",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Rosa, Resolute White Mage".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            subtypes: subtypes(&["Human", "Noble", "Cleric"]),
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Reach]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(ally.clone()),
                    effects: vec![
                        Effect::put_counters(
                            ObjectSelector::Target(ally.clone()),
                            CounterKind::PlusOnePlusOne,
                            1,
                        ),
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(ally),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Lifelink])),
                        ),
                    ],
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn xande_dark_mage() -> CardDefinition {
    let text_box = "Menace (This creature can't be blocked except by two or more creatures.)\nXande gets +1/+1 for each noncreature, nonland card in your graveyard.";
    let noncreature_nonland = ObjectSelector::graveyard(
        Actor::You,
        CardPredicate {
            none_of: vec![
                CardPredicate::card_type(CardType::Creature),
                CardPredicate::card_type(CardType::Land),
            ],
            ..Default::default()
        },
    )
    .count();
    typed_card(
        "fin.xande_dark_mage",
        "1caed9a8-b73b-470e-b9d8-8c3b7cac3eee",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Xande, Dark Mage".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{B}")),
            subtypes: subtypes(&["Human", "Wizard"]),
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Menace]),
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                None,
                vec![Modification::ModifyPt {
                    power: noncreature_nonland.clone(),
                    toughness: noncreature_nonland,
                }],
            )],
            text_box: text_box.into(),
            ..Default::default()
        }),
    )
}

fn quina_qu_gourmet() -> CardDefinition {
    let text_box = "If one or more tokens would be created under your control, those tokens plus a 1/1 green Frog creature token are created instead.\n{2}, Sacrifice a Frog: Put a +1/+1 counter on Quina.";
    typed_card(
        "fin.quina_qu_gourmet",
        "4f352b5e-9731-4a8e-b872-db5d3bf32211",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Quina, Qu Gourmet".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Qu"]),
            power: Some(2),
            toughness: Some(3),
            replacement_effects: vec![ReplacementEffect::AddTokens {
                predicate: CardPredicate::token(),
                token: "token.frog".into(),
                count: 1,
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    predicate: CardPredicate::subtype("Frog"),
                    another: false,
                    count: 1,
                    attached_to_source: false,
                })],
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
    )
}

fn attached_pump(power: i32, toughness: i32) -> StaticAbility {
    StaticAbility::continuous(
        StaticScope::Attached,
        None,
        vec![Modification::pump(power, toughness)],
    )
}

fn lion_heart() -> CardDefinition {
    let mut card = equipment(
        "fin.lion_heart",
        "04d327a3-1699-4556-b681-a957671ad142",
        "Lion Heart",
        "{4}",
        "{2}",
        false,
        "When this Equipment enters, it deals 2 damage to any target.\nEquipped creature gets +2/+1.\nEquip {2}",
    );
    card.printed.abilities = vec![Ability::enters(vec![Effect::deal_damage(
        2,
        ObjectSelector::Target(TargetSpec::any_target()),
    )])];
    card.printed.statics = vec![attached_pump(2, 1)];
    card
}

fn coral_sword() -> CardDefinition {
    let mut card = equipment(
        "fin.coral_sword",
        "13e81e32-7246-46b9-872e-cde77cedd197",
        "Coral Sword",
        "{R}",
        "{1}",
        false,
        "Flash\nWhen this Equipment enters, attach it to target creature you control. That creature gains first strike until end of turn.\nEquipped creature gets +1/+0.\nEquip {1}",
    );
    card.printed.keywords = Keywords::of(&[Keyword::Flash]);
    let creature = TargetSpec::creature_you_control();
    card.printed.abilities = vec![Ability::enters(vec![Effect::TargetClause {
        requirement: TargetRequirement::one(creature.clone()),
        effects: vec![
            Effect::attach(ObjectSelector::Target(creature)),
            Effect::until_end_of_turn(
                ObjectSelector::ClauseTarget(0),
                Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike])),
            ),
        ],
    }])];
    card.printed.statics = vec![attached_pump(1, 0)];
    card
}

fn ultima_weapon() -> CardDefinition {
    let mut card = equipment(
        "fin.ultima_weapon",
        "b9162d08-a6ba-4e6e-b82c-9b092bd781dd",
        "Ultima Weapon",
        "{7}",
        "{7}",
        true,
        "Whenever equipped creature attacks, destroy target creature an opponent controls.\nEquipped creature gets +7/+7.\nEquip {7}",
    );
    card.printed.abilities = vec![Ability::Triggered {
        condition: TriggerCondition::attacks(TriggerSubject::Attached, Per::Object),
        intervening_if: None,
        program: vec![Effect::destroy(ObjectSelector::Target(
            TargetSpec::creature_opponent_controls(),
        ))]
        .into(),
    }];
    card.printed.statics = vec![attached_pump(7, 7)];
    card
}

fn aettir_and_priwen() -> CardDefinition {
    let mut card = equipment(
        "fin.aettir_and_priwen",
        "038710ca-c756-4e66-a9de-278e676c9f5b",
        "Aettir and Priwen",
        "{6}",
        "{5}",
        true,
        "Equipped creature has base power and toughness X/X, where X is your life total.\nEquip {5}",
    );
    let life = || EffectValue::player(PlayerSelector::You, PlayerQuantity::LifeTotal);
    card.printed.statics = vec![StaticAbility::continuous(
        StaticScope::Attached,
        None,
        vec![Modification::SetBasePt {
            power: Some(life()),
            toughness: Some(life()),
        }],
    )];
    card
}

fn excalibur_ii() -> CardDefinition {
    let mut card = equipment(
        "fin.excalibur_ii",
        "d42e5fed-67ac-46d7-a5d4-78f661f3e8b4",
        "Excalibur II",
        "{1}",
        "{3}",
        true,
        "Whenever you gain life, put a charge counter on Excalibur II.\nEquipped creature gets +1/+1 for each charge counter on Excalibur II.\nEquip {3}",
    );
    card.printed.abilities = vec![Ability::Triggered {
        condition: TriggerCondition::GainsLife {
            who: Actor::You,
            nth: None,
        },
        intervening_if: None,
        program: vec![Effect::put_counters(
            ObjectSelector::This,
            CounterKind::Charge,
            1,
        )]
        .into(),
    }];
    let charges = || {
        ObjectSelector::This.property(
            ObjectProperty::Counters(CounterKind::Charge),
            Aggregate::Sum,
        )
    };
    card.printed.statics = vec![StaticAbility::continuous(
        StaticScope::Attached,
        None,
        vec![Modification::ModifyPt {
            power: charges(),
            toughness: charges(),
        }],
    )];
    card
}

fn buster_sword() -> CardDefinition {
    let mut card = equipment(
        "fin.buster_sword",
        "374d7383-a1a7-4eea-91f7-290180e14cc9",
        "Buster Sword",
        "{3}",
        "{2}",
        false,
        "Equipped creature gets +3/+2.\nWhenever equipped creature deals combat damage to a player, draw a card, then you may cast a spell from your hand with mana value less than or equal to that damage without paying its mana cost.\nEquip {2}",
    );
    card.printed.abilities = vec![Ability::Triggered {
        condition: TriggerCondition::DealsCombatDamage {
            subject: TriggerSubject::Attached,
            to: Some(Actor::AnyPlayer),
            per: Per::Object,
        },
        intervening_if: None,
        program: vec![
            Effect::draw_cards(EffectValue::Fixed(1)),
            Effect::MayCast(CastWindow {
                mana_value: Some(CastManaValue::Below(EffectValue::TriggeringAmount.plus(1))),
                ..CastWindow::new(CastFrom::Hand).free()
            }),
        ]
        .into(),
    }];
    card.printed.statics = vec![attached_pump(3, 2)];
    card
}

fn cloud_planets_champion() -> CardDefinition {
    let text_box = "During your turn, as long as Cloud is equipped, it has double strike and indestructible.\nEquip abilities you activate that target Cloud cost {2} less to activate.";
    typed_card(
        "fin.cloud_planets_champion",
        "a6d58067-337d-43dc-b4a3-c6acc701d450",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Cloud, Planet's Champion".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{W}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Human", "Soldier", "Mercenary"]),
            power: Some(4),
            toughness: Some(4),
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::This,
                    Some(Condition::AllOf(vec![
                        Condition::YourTurn,
                        Condition::SourceMatches(CardPredicate {
                            equipped: true,
                            ..Default::default()
                        }),
                    ])),
                    vec![Modification::AddKeywords(Keywords::of(&[
                        Keyword::DoubleStrike,
                        Keyword::Indestructible,
                    ]))],
                ),
                CostModification::reduce(CostSubject::equip(), 2)
                    .if_targets(CostTarget::This)
                    .into(),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn beatrix_loyal_general() -> CardDefinition {
    let text_box = "Vigilance\nAt the beginning of combat on your turn, you may attach any number of Equipment you control to target creature you control.";
    let equipment = CardPredicate::subtype("Equipment");
    typed_card(
        "fin.beatrix_loyal_general",
        "9da83b07-4978-4af7-be51-8aa8f35ec0bb",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Beatrix, Loyal General".into(),
            mana_cost: Some(ManaCost::parse("{4}{W}{W}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Human", "Soldier"]),
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature_you_control()),
                    effects: vec![Effect::SelectCards {
                        from: ObjectSelector::CanEquip {
                            equipment: Box::new(ObjectSelector::each_you_control(
                                equipment.clone(),
                            )),
                            hosts: Box::new(ObjectSelector::ClauseTarget(0)),
                        },
                        predicate: equipment,
                        max_total_mana_value: None,
                        slots: Vec::new(),
                        max_mana_value: None,
                        min: 0,
                        max: EffectValue::Fixed(100),
                        may: true,
                        distinct_names: false,
                        random: false,
                        effects: vec![Effect::Attach {
                            attachment: ObjectSelector::Selected,
                            what: ObjectSelector::ClauseTarget(0),
                            optional: false,
                        }],
                        if_declined: vec![],
                    }],
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn evil_reawakened() -> CardDefinition {
    let fallen = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    CardDefinition {
        key: "fin.evil_reawakened",
        scryfall_id: "eb98cbc3-749c-44f4-974c-00be1286d69e",
        printed: PrintedCharacteristics {
            name: "Evil Reawakened".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::TargetClause {
                requirement: TargetRequirement::one(fallen.clone()),
                effects: vec![Effect::Move {
                    unrevealed: false,
                    face_down: false,
                    library_end: None,
                    what: ObjectSelector::Targets(fallen),
                    to: ZoneType::Battlefield,
                    tapped: false,
                    transformed: false,
                    attacking: false,
                    under: None,
                    with_counter: Some(EntryCounters {
                        kind: CounterKind::PlusOnePlusOne,
                        count: 2.into(),
                    }),
                    entry_modifications: Vec::new(),
                    linked: None,
                    attacking_player: None,
                    attach_to: None,
                }],
            }],
            text_box: "Return target creature card from your graveyard to the battlefield with two additional +1/+1 counters on it.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sleep_magic() -> CardDefinition {
    CardDefinition {
        key: "fin.sleep_magic",
        scryfall_id: "c96cae63-7625-48e3-aaba-5b1632a8642d",
        printed: PrintedCharacteristics {
            name: "Sleep Magic".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(TargetSpec::creature())],
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::Attached,
                kind: Restriction::DoesntUntap,
                unless: None,
            })],
            abilities: vec![
                Ability::when_enters(TriggerSubject::This, vec![Effect::tap(ObjectSelector::Attached)]),
                Ability::Triggered {
                    condition: TriggerCondition::IsDealtDamage {
                        subject: TriggerSubject::Attached,
                        kind: DamageKind::Any,
                    },
                    intervening_if: None,
                    program: vec![Effect::sacrifice_this()].into(),
                },
            ],
            text_box: "Enchant creature\nWhen this Aura enters, tap enchanted creature.\nEnchanted creature doesn't untap during its controller's untap step.\nWhen enchanted creature is dealt damage, sacrifice this Aura.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_masamune() -> CardDefinition {
    let attacking = || {
        Condition::attached_matches(CardPredicate {
            attacking: true,
            ..Default::default()
        })
    };
    let mut card = equipment(
        "fin.the_masamune",
        "fc408575-8ef7-4043-b6b7-b38cef7c97d1",
        "The Masamune",
        "{3}",
        "{2}",
        true,
        "As long as equipped creature is attacking, it has first strike and must be blocked if able.\nEquipped creature has \"If a creature dying causes a triggered ability of this creature or an emblem you own to trigger, that ability triggers an additional time.\"\nEquip {2}",
    );
    card.printed.statics = vec![
        StaticAbility::continuous(
            StaticScope::Attached,
            Some(attacking()),
            vec![Modification::AddKeywords(Keywords::of(&[
                Keyword::FirstStrike,
            ]))],
        ),
        StaticAbility::Restriction(StaticRestriction {
            scope: StaticScope::Attached,
            kind: Restriction::MustBeBlocked,
            unless: Some(Condition::Not(Box::new(attacking()))),
        }),
        StaticAbility::continuous(
            StaticScope::Attached,
            None,
            vec![Modification::GrantStatic(Box::new(
                StaticAbility::TriggersAdditionalTime(AdditionalTriggers {
                    on: Some(AdditionalTriggerEvent::CreatureDies),
                    include_own_emblems: true,
                    ..AdditionalTriggers::of(StaticScope::This)
                }),
            ))],
        ),
    ];
    card
}

fn stuck_in_summoners_sanctum() -> CardDefinition {
    let target = TargetSpec::permanent(CardPredicate {
        card_types_any: vec![CardType::Artifact, CardType::Creature],
        ..Default::default()
    });
    CardDefinition {
        key: "fin.stuck_in_summoners_sanctum",
        scryfall_id: "6678501e-6349-4e37-ab4c-a31a3d408d52",
        printed: PrintedCharacteristics {
            name: "Stuck in Summoner's Sanctum".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            keywords: Keywords::of(&[Keyword::Flash]),
            spell_effects: vec![Effect::enchant(target)],
            statics: vec![
                StaticAbility::Restriction(StaticRestriction {
                    scope: StaticScope::Attached,
                    kind: Restriction::DoesntUntap,
                    unless: None,
                }),
                StaticAbility::Restriction(StaticRestriction {
                    scope: StaticScope::Attached,
                    kind: Restriction::CantActivateAbilities,
                    unless: None,
                }),
            ],
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::tap(ObjectSelector::Attached)],
            )],
            text_box: "Flash\nEnchant artifact or creature\nWhen this Aura enters, tap enchanted permanent.\nEnchanted permanent doesn't untap during its controller's untap step and its activated abilities can't be activated.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn absolute_virtue() -> CardDefinition {
    typed_card(
        "fin.absolute_virtue",
        "aa192912-c9ee-403f-8a46-a338c9edb4b9",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Absolute Virtue".into(),
            mana_cost: Some(ManaCost::parse("{6}{W}{U}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Avatar", "Warrior"]),
            power: Some(8),
            toughness: Some(8),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![
                StaticAbility::CantBeCountered,
                StaticAbility::controller_has(Modification::ProtectionFromOpponents),
            ],
            text_box: "This spell can't be countered.\nFlying\nYou have protection from each of your opponents. (You can't be dealt damage, enchanted, or targeted by anything controlled by your opponents.)".into(),
            ..Default::default()
        },
    )
}

fn edgar_king_of_figaro() -> CardDefinition {
    typed_card(
        "fin.edgar_king_of_figaro",
        "950ee302-5512-43c5-ac7c-b2b06f4177bf",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Edgar, King of Figaro".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}{U}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Human", "Artificer", "Noble"]),
            power: Some(4),
            toughness: Some(5),
            abilities: vec![Ability::enters(vec![Effect::draw_cards(
                ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Artifact))
                    .count(),
            )])],
            statics: vec![StaticAbility::FirstCoinFlipWins],
            text_box: "When Edgar enters, draw a card for each artifact you control.\nTwo-Headed Coin \u{2014} The first time you flip one or more coins each turn, those coins come up heads and you win those flips.".into(),
            ..Default::default()
        },
    )
}

fn ultima_origin_of_oblivion() -> CardDefinition {
    let land = ObjectSelector::ClauseTarget(0);
    let while_blighted = EffectDuration::WhileAffectedHasCounter(CounterKind::Blight);
    let blighted = |modification| Effect::ApplyContinuous {
        affected: land.clone(),
        modification,
        duration: while_blighted,
    };
    typed_card(
        "fin.ultima_origin_of_oblivion",
        "d55a4c02-1aa4-454c-9041-84937377a53b",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Ultima, Origin of Oblivion".into(),
            mana_cost: Some(ManaCost::parse("{5}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["God"]),
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::permanent(
                        CardPredicate::card_type(CardType::Land),
                    )),
                    effects: vec![
                        Effect::put_counters(land.clone(), CounterKind::Blight, 1),
                        blighted(Modification::LoseLandTypes),
                        blighted(Modification::LoseAllAbilities),
                        blighted(Modification::GrantActivated(Box::new(
                            ActivatedAbilityDefinition {
                                costs: vec![PaymentCost::source(How::Tapped)],
                                effects: vec![Effect::add_mana(Mana::parse("C"))],
                                ..Default::default()
                            },
                        ))),
                    ],
                }]
                .into(),
            }],
            triggered_mana_abilities: vec![TriggeredManaAbility {
                who: Actor::You,
                predicate: CardPredicate::card_type(CardType::Land),
                output: TriggeredManaOutput::FixedIfProduced {
                    produced: Color::Colorless,
                    mana: Mana::parse("C"),
                },
            }],
            text_box: "Flying\nWhenever Ultima attacks, put a blight counter on target land. For as long as that land has a blight counter on it, it loses all land types and abilities and has \"{T}: Add {C}.\"\nWhenever you tap a land for {C}, add an additional {C}.".into(),
            ..Default::default()
        },
    )
}

fn tonberry() -> CardDefinition {
    CardDefinition {
        key: "fin.tonberry",
        scryfall_id: "1a9b8723-4383-4c14-b24d-52863af8703d",
        printed: PrintedCharacteristics {
            name: "Tonberry".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes(&["Salamander", "Horror"]),
            power: Some(2),
            toughness: Some(1),
            replacement_effects: vec![
                ReplacementEffect::enters_tapped(),
                ReplacementEffect::EntersWithCounters {
                    on: EntryScope::This,
                    condition: None,
                    kind: CounterKind::Stun,
                    count: 1.into(),
                },
            ],
            statics: vec![StaticAbility::continuous(StaticScope::This, Some(Condition::YourTurn), vec![Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike, Keyword::Deathtouch]))])],
            text_box: "This creature enters tapped with a stun counter on it. (If it would become untapped, remove a stun counter from it instead.)\nChef's Knife \u{2014} During your turn, this creature has first strike and deathtouch.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn item_shopkeep() -> CardDefinition {
    let target = TargetSpec::permanent(CardPredicate {
        attacking: true,
        equipped: true,
        ..CardPredicate::creature()
    });
    CardDefinition {
        key: "fin.item_shopkeep",
        scryfall_id: "bd2db3f5-fd0d-4817-af90-6bea1f07e16b",
        printed: PrintedCharacteristics {
            name: "Item Shopkeep".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes(&["Human", "Citizen"]),
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(
                    TriggerSubject::you_control(CardPredicate::creature()),
                    Per::Batch,
                ),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(target.clone()),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(target),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Menace])),
                    )],
                }]
                .into(),
            }],
            text_box: "Whenever you attack, target attacking equipped creature gains menace until end of turn. (It can't be blocked except by two or more creatures.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn diamond_weapon() -> CardDefinition {
    CardDefinition {
        key: "fin.diamond_weapon",
        scryfall_id: "6ce7f494-2a19-4b11-94d4-fc5e5a7068bd",
        printed: legendary(PrintedCharacteristics {
            name: "Diamond Weapon".into(),
            mana_cost: Some(ManaCost::parse("{7}{G}{G}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: subtypes(&["Elemental"]),
            power: Some(8),
            toughness: Some(8),
            keywords: Keywords::of(&[Keyword::Reach]),
            statics: vec![CostModification::reduce(
                CostSubject::This,
                ObjectSelector::graveyard(Actor::You, CardPredicate::permanent()).count(),
            )
            .into()],
            replacement_effects: vec![ReplacementEffect::ModifyDamage {
                source: DamageSource::any(),
                recipient: DamageRecipient::This,
                combat: Some(true),
                transform: DamageTransform::PreventAll,
            }],
            text_box: "This spell costs {1} less to cast for each permanent card in your graveyard.\nReach\nImmune \u{2014} Prevent all combat damage that would be dealt to Diamond Weapon.".into(),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn phantom_train() -> CardDefinition {
    CardDefinition {
        key: "fin.phantom_train",
        scryfall_id: "7a50d2ac-101d-41e1-b400-18fa7d2d7125",
        printed: PrintedCharacteristics {
            name: "Phantom Train".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Vehicle".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Trample]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    count: 1,
                    predicate: CardPredicate {
                        any_of: vec![
                            CardPredicate::creature(),
                            CardPredicate::card_type(CardType::Artifact),
                        ],
                        ..Default::default()
                    },
                    another: true, attached_to_source: false, })],
                effects: vec![
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                    Effect::until_end_of_turn(ObjectSelector::This, Modification::BecomeCreature),
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::AddSubtypes(vec!["Spirit".into()]),
                    ),
                ],
                ..Default::default()
            }],
            text_box: "Trample\nSacrifice another artifact or creature: Put a +1/+1 counter on this Vehicle. It becomes a Spirit artifact creature in addition to its other types until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn crew_vehicle(power: i32) -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        costs: vec![PaymentCost::crew(power)],
        effects: vec![Effect::until_end_of_turn(
            ObjectSelector::This,
            Modification::BecomeCreature,
        )],
        ..Default::default()
    }
}

fn magitek_armor() -> CardDefinition {
    CardDefinition {
        key: "fin.magitek_armor",
        scryfall_id: "59c4a1a2-623c-43b2-8005-ecb5c6436c10",
        printed: PrintedCharacteristics {
            name: "Magitek Armor".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Vehicle".into()],
            power: Some(4),
            toughness: Some(4),
            abilities: vec![Ability::enters(vec![Effect::create_tokens("token.hero", 1)])],
            activated_abilities: vec![crew_vehicle(1)],
            text_box: "When this Vehicle enters, create a 1/1 colorless Hero creature token.\nCrew 1 (Tap any number of creatures you control with total power 1 or more: This Vehicle becomes an artifact creature until end of turn.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// A tapped `Land — Town` whose Adventure is printed beneath it (CR 716).
fn town_adventure(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    color: &str,
    inset: PrintedCharacteristics,
) -> CardDefinition {
    let mut definition = town(
        key,
        scryfall_id,
        PrintedCharacteristics {
            name: name.into(),
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse(color),
            }],
            text_box: format!("This land enters tapped.\n{{T}}: Add {{{color}}}.").into(),
            ..Default::default()
        },
    );
    definition.printed.inset = Some(InsetSpell::Adventure(inset.into()));
    definition
}

fn adventure_spell(
    name: &str,
    cost: &str,
    ty: CardType,
    text_box: &str,
    spell_effects: Vec<Effect>,
) -> PrintedCharacteristics {
    PrintedCharacteristics {
        name: name.into(),
        mana_cost: Some(ManaCost::parse(cost)),
        types: CardTypes::new([ty]),
        subtypes: subtypes(&["Adventure"]),
        spell_effects,
        text_box: text_box.into(),
        ..Default::default()
    }
}

fn ishgard_the_holy_see() -> CardDefinition {
    let cards = TargetSpec::graveyard_card_you_own(CardPredicate {
        card_types_any: vec![CardType::Artifact, CardType::Enchantment],
        ..Default::default()
    });
    town_adventure(
        "fin.ishgard_the_holy_see",
        "068bc755-9d3d-430b-abc5-c775a5415bf9",
        "Ishgard, the Holy See",
        "W",
        adventure_spell(
            "Faith & Grief",
            "{3}{W}{W}",
            CardType::Sorcery,
            "Return up to two target artifact and/or enchantment cards from your graveyard to your hand. (Then exile this card. You may play the land later from exile.)",
            vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(2, cards.clone()),
                effects: vec![Effect::return_to_hand(ObjectSelector::Targets(cards))],
            }],
        ),
    )
}

fn jidoor_aristocratic_capital() -> CardDefinition {
    let opponent = TargetSpec::opponent();
    town_adventure(
        "fin.jidoor_aristocratic_capital",
        "98b2d5b5-f85b-4c42-a0f5-a76f6af304ba",
        "Jidoor, Aristocratic Capital",
        "U",
        adventure_spell(
            "Overture",
            "{4}{U}{U}",
            CardType::Sorcery,
            "Target opponent mills half their library, rounded down. (Then exile this card. You may play the land later from exile.)",
            vec![Effect::MillCards {
                count: EffectValue::player(
                    PlayerSelector::Target(Box::new(opponent.clone())),
                    PlayerQuantity::CardsInLibrary,
                )
                .div_down(2),
                target: Some(opponent),
                player: None,
            }],
        ),
    )
}

fn lindblum_industrial_regency() -> CardDefinition {
    town_adventure(
        "fin.lindblum_industrial_regency",
        "548dd152-f0b6-4e8f-9afc-a4ec1671b648",
        "Lindblum, Industrial Regency",
        "R",
        adventure_spell(
            "Mage Siege",
            "{2}{R}",
            CardType::Instant,
            "Create a 0/1 black Wizard creature token with \"Whenever you cast a noncreature spell, this token deals 1 damage to each opponent.\" (Then exile this card. You may play the land later from exile.)",
            vec![Effect::create_tokens("token.wizard_0_1_b", 1)],
        ),
    )
}

fn midgar_city_of_mako() -> CardDefinition {
    town_adventure(
        "fin.midgar_city_of_mako",
        "8a837256-6bb4-4a60-962d-d2793548d26c",
        "Midgar, City of Mako",
        "B",
        adventure_spell(
            "Reactor Raid",
            "{2}{B}",
            CardType::Sorcery,
            "You may sacrifice an artifact or creature. If you do, draw two cards. (Then exile this card. You may play the land later from exile.)",
            vec![
                Effect::may_sacrifice(
                    CardPredicate {
                        card_types_any: vec![CardType::Artifact, CardType::Creature],
                        ..Default::default()
                    },
                    false,
                ),
                Effect::if_you_do(vec![Effect::draw_cards(2.into())]),
            ],
        ),
    )
}

fn zanarkand_ancient_metropolis() -> CardDefinition {
    town_adventure(
        "fin.zanarkand_ancient_metropolis",
        "881e4c00-3b9a-47a1-bf66-1badda994c88",
        "Zanarkand, Ancient Metropolis",
        "G",
        adventure_spell(
            "Lasting Fayth",
            "{4}{G}{G}",
            CardType::Sorcery,
            "Create a 1/1 colorless Hero creature token. Put a +1/+1 counter on it for each land you control. (Then exile this card. You may play the land later from exile.)",
            vec![
                Effect::create_tokens("token.hero", 1),
                Effect::put_counters(
                    ObjectSelector::CreatedThisWay,
                    CounterKind::PlusOnePlusOne,
                    ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Land))
                        .count(),
                ),
            ],
        ),
    )
}

fn adventurers_airship() -> CardDefinition {
    CardDefinition {
        key: "fin.adventurers_airship",
        scryfall_id: "0a1d6dcd-bd41-4f57-a35b-6613811fe4d4",
        printed: PrintedCharacteristics {
            name: "Adventurer's Airship".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Vehicle".into()],
            power: Some(3),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![attack_trigger(vec![
                Effect::draw_cards(EffectValue::Fixed(1)),
                Effect::discard(),
            ])],
            activated_abilities: vec![crew_vehicle(2)],
            text_box: "Flying\nWhenever this Vehicle attacks, draw a card, then discard a card.\nCrew 2 (Tap any number of creatures you control with total power 2 or more: This Vehicle becomes an artifact creature until end of turn.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_earth_crystal() -> CardDefinition {
    let creature_you_control = TargetSpec::creature_you_control();
    CardDefinition {
        key: "fin.the_earth_crystal",
        scryfall_id: "d585e218-3dc8-4fbd-8ad2-795fbc9b2155",
        printed: PrintedCharacteristics {
            name: "The Earth Crystal".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}{G}")),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            statics: vec![crystal_spell_discount(Color::Green)],
            replacement_effects: vec![ReplacementEffect::ModifyCounters {
                effects_only: false,
                kind: Some(CounterKind::PlusOnePlusOne),
                predicate: CardPredicate::creature(),
                multiplier: 2,
                additional: 0, who: Actor::AnyPlayer
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}{G}{G}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 1,
                        max: 2,
                        division: Some(EffectValue::Fixed(2)),
                        ..TargetRequirement::one(creature_you_control.clone())
                    },
                    effects: vec![Effect::put_counters(
                        ObjectSelector::Targets(creature_you_control),
                        CounterKind::PlusOnePlusOne,
                        EffectValue::TargetDivision,
                    )],
                }],
                ..Default::default()
            }],
            text_box: "Green spells you cast cost {1} less to cast.\nIf one or more +1/+1 counters would be put on a creature you control, twice that many +1/+1 counters are put on that creature instead.\n{4}{G}{G}, {T}: Distribute two +1/+1 counters among one or two target creatures you control.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_wind_crystal() -> CardDefinition {
    CardDefinition {
        key: "fin.the_wind_crystal",
        scryfall_id: "19bd0885-baaa-40f2-9c59-b1ea53807540",
        printed: PrintedCharacteristics {
            name: "The Wind Crystal".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{W}")),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            statics: vec![crystal_spell_discount(Color::White)],
            replacement_effects: vec![ReplacementEffect::ModifyLifeGain {
                who: Actor::You,
                multiplier: 2,
                additional: 0,
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}{W}{W}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate::creature()),
                    Modification::AddKeywords(Keywords::of(&[
                        Keyword::Flying,
                        Keyword::Lifelink,
                    ])),
                )],
                ..Default::default()
            }],
            text_box: "White spells you cast cost {1} less to cast.\nIf you would gain life, you gain twice that much life instead.\n{4}{W}{W}, {T}: Creatures you control gain flying and lifelink until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_water_crystal() -> CardDefinition {
    CardDefinition {
        key: "fin.the_water_crystal",
        scryfall_id: "e0af8436-797b-4e1f-b21a-d8e93701c3c9",
        printed: PrintedCharacteristics {
            name: "The Water Crystal".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{U}")),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            statics: vec![crystal_spell_discount(Color::Blue)],
            replacement_effects: vec![ReplacementEffect::ModifyMill {
                who: Actor::Opponent,
                multiplier: 1,
                additional: 4,
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}{U}{U}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::MillCards {
                    count: EffectValue::player(PlayerSelector::You, PlayerQuantity::CardsInHand),
                    target: None,
                    player: Some(PlayerSelector::EachOpponent),
                }],
                ..Default::default()
            }],
            text_box: "Blue spells you cast cost {1} less to cast.\nIf an opponent would mill one or more cards, they mill that many cards plus four instead.\n{4}{U}{U}, {T}: Each opponent mills cards equal to the number of cards in your hand.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_darkness_crystal() -> CardDefinition {
    CardDefinition {
        key: "fin.the_darkness_crystal",
        scryfall_id: "0f93b6ac-54ce-45d0-8549-19307406e6e5",
        printed: PrintedCharacteristics {
            name: "The Darkness Crystal".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}")),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            statics: vec![crystal_spell_discount(Color::Black)],
            replacement_effects: vec![ReplacementEffect::ExileIfWouldDie {
                whose: Whose::controlled_by(Actor::Opponent),
                predicate: CardPredicate {
                    card_type: Some(CardType::Creature),
                    ..CardPredicate::nontoken()
                },
                then: Vec::new(),
                linked: true,
                gain_life: 2,
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}{B}{B}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::Move {
                    unrevealed: false,
                    face_down: false,
                    library_end: None,
                    what: ObjectSelector::Target(TargetSpec::exiled_with_source(
                        CardPredicate::creature(),
                    )),
                    to: ZoneType::Battlefield,
                    tapped: true,
                    transformed: false,
                    attacking: false,
                    under: None,
                    with_counter: Some(EntryCounters {
                        kind: CounterKind::PlusOnePlusOne,
                        count: EffectValue::Fixed(2),
                    }),
                    entry_modifications: Vec::new(),
                    linked: None,
                    attacking_player: None,
                    attach_to: None,
                }],
                ..Default::default()
            }],
            text_box: "Black spells you cast cost {1} less to cast.\nIf a nontoken creature an opponent controls would die, instead exile it and you gain 2 life.\n{4}{B}{B}, {T}: Put target creature card exiled with The Darkness Crystal onto the battlefield tapped under your control with two additional +1/+1 counters on it.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn starting_town() -> CardDefinition {
    typed_card(
        "fin.starting_town",
        "fc7d1912-7e27-49ef-bd98-375d975a42b0",
        [CardType::Land],
        PrintedCharacteristics {
            name: "Starting Town".into(),
            subtypes: subtypes(&["Town"]),
            replacement_effects: vec![ReplacementEffect::EntersTappedUnless(
                EntryUnless::Condition(Condition::AllOf(vec![
                    Condition::YourTurn,
                    Condition::at_least(
                        3,
                        EffectValue::player(PlayerSelector::You, PlayerQuantity::TurnsTaken),
                    ),
                ])),
            )],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("C"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped), PaymentCost::Life(1)],
                effects: vec![Effect::any_color_mana()],
                ..Default::default()
            }],
            text_box: "This land enters tapped unless it's your first, second, or third turn of the game.\n{T}: Add {C}.\n{T}, Pay 1 life: Add one mana of any color.".into(),
            ..Default::default()
        },
    )
}

fn the_wandering_minstrel() -> CardDefinition {
    let towns = ObjectSelector::each_you_control(CardPredicate::subtype("Town")).count();
    typed_card(
        "fin.the_wandering_minstrel",
        "77bc419d-ff69-4e7c-afe6-faca383a5ed7",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "The Wandering Minstrel".into(),
            mana_cost: Some(ManaCost::parse("{G}{U}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Human", "Bard"]),
            power: Some(1),
            toughness: Some(3),
            replacement_effects: vec![ReplacementEffect::EntersUntapped {
                on: EntryScope::other_you_control(CardPredicate::card_type(CardType::Land)),
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: Some(Condition::at_least(towns.clone(), 5)),
                program: vec![Effect::create_tokens("token.all_colors_elemental", 1)].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{W}{U}{B}{R}{G}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::each_other_you_control(CardPredicate::creature()),
                    Modification::ModifyPt {
                        power: towns.clone(),
                        toughness: towns,
                    },
                )],
                ..Default::default()
            }],
            text_box: "Lands you control enter untapped.\nThe Minstrel's Ballad \u{2014} At the beginning of combat on your turn, if you control five or more Towns, create a 2/2 Elemental creature token that's all colors.\n{3}{W}{U}{B}{R}{G}: Other creatures you control get +X/+X until end of turn, where X is the number of Towns you control.".into(),
            ..Default::default()
        },
    )
}

fn stolen_uniform() -> CardDefinition {
    let equipment = TargetSpec::permanent(CardPredicate::subtype("Equipment"));
    let uniform = || ObjectSelector::ClauseTarget(1);
    typed_card(
        "fin.stolen_uniform",
        "0d80c511-2f4d-4f77-8143-7b49b2b19fae",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Stolen Uniform".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature_you_control()),
                    effects: vec![],
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::one(equipment),
                    effects: vec![
                        Effect::GainControl {
                            player: PlayerSelector::You,
                            what: uniform(),
                            duration: EffectDuration::EndOfTurn,
                        },
                        Effect::Attach {
                            attachment: uniform(),
                            what: ObjectSelector::ClauseTarget(0),
                            optional: false,
                        },
                        Effect::CreateDelayedTrigger {
                            intervening_if: Some(Box::new(Condition::AttachedTo {
                                attachment: Box::new(ObjectSelector::Remembered),
                                host: Whose::controlled_by(Actor::You),
                                predicate: CardPredicate::creature(),
                            })),
                            x: None,
                            remember: Some(uniform()),
                            event: DelayedEvent::Whenever(Box::new(
                                TriggerCondition::ControlChanged {
                                    subject: TriggerSubject::Remembered,
                                    from: Actor::You,
                                    to: Actor::AnyPlayer,
                                },
                            )),
                            frequency: DelayedFrequency::Once,
                            expiry: DelayedExpiry::ThisTurn,
                            program: vec![Effect::unattach(ObjectSelector::Remembered)].into(),
                        },
                    ],
                },
            ],
            text_box: "Choose target creature you control and target Equipment. Gain control of that Equipment until end of turn. Attach it to the chosen creature. When you lose control of that Equipment this turn, if it's attached to a creature you control, unattach it.".into(),
            ..Default::default()
        },
    )
}

fn zidane_tantalus_thief() -> CardDefinition {
    let stolen = ObjectSelector::Target(TargetSpec::creature_opponent_controls());
    typed_card(
        "fin.zidane_tantalus_thief",
        "e42c7d9d-8685-415b-8c5d-6ab2165863b9",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Zidane, Tantalus Thief".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{W}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Human", "Mutant", "Scout"]),
            power: Some(3),
            toughness: Some(3),
            abilities: vec![
                Ability::enters(vec![
                    Effect::GainControl {
                        player: PlayerSelector::You,
                        what: stolen.clone(),
                        duration: EffectDuration::EndOfTurn,
                    },
                    Effect::untap(stolen.clone()),
                    Effect::until_end_of_turn(
                        stolen,
                        Modification::AddKeywords(Keywords::of(&[
                            Keyword::Lifelink,
                            Keyword::Haste,
                        ])),
                    ),
                ]),
                Ability::Triggered {
                    condition: TriggerCondition::ControlChanged {
                        subject: TriggerSubject::any(CardPredicate::default()),
                        from: Actor::You,
                        to: Actor::Opponent,
                    },
                    intervening_if: None,
                    program: vec![Effect::create_tokens("token.treasure", 1)].into(),
                },
            ],
            text_box: "When Zidane enters, gain control of target creature an opponent controls until end of turn. Untap it. It gains lifelink and haste until end of turn.\nWhenever an opponent gains control of a permanent from you, you create a Treasure token.".into(),
            ..Default::default()
        },
    )
}

fn unexpected_request() -> CardDefinition {
    let equipment = CardPredicate::subtype("Equipment");
    let creature = ObjectSelector::Target(TargetSpec::creature());
    let mut effects = Effect::gain_control_untap_and_grant_haste();
    effects.push(Effect::SelectCards {
        from: ObjectSelector::each_you_control(equipment.clone()),
        predicate: equipment,
        max_total_mana_value: None,
        slots: Vec::new(),
        max_mana_value: None,
        min: 0,
        max: EffectValue::Fixed(1),
        may: true,
        distinct_names: false,
        random: false,
        effects: vec![
            Effect::Attach {
                attachment: ObjectSelector::Selected,
                what: creature,
                optional: false,
            },
            Effect::if_you_do(vec![Effect::CreateDelayedTrigger {
                intervening_if: None,
                x: None,
                remember: Some(ObjectSelector::Moved),
                event: DelayedEvent::EndStep { your_turn: false },
                frequency: DelayedFrequency::Once,
                expiry: DelayedExpiry::Never,
                program: vec![Effect::unattach(ObjectSelector::Remembered)].into(),
            }]),
        ],
        if_declined: vec![],
    });
    typed_card(
        "fin.unexpected_request",
        "0265fd20-a85d-49ce-b338-4c40843a5b18",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Unexpected Request".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            spell_effects: effects,
            text_box: "Gain control of target creature until end of turn. Untap that creature. It gains haste until end of turn. You may attach an Equipment you control to that creature. If you do, unattach it at the beginning of the next end step.".into(),
            ..Default::default()
        },
    )
}

fn magitek_scythe() -> CardDefinition {
    let mut card = equipment(
        "fin.magitek_scythe",
        "8b691d42-3498-4d47-9a46-f7c376df8886",
        "Magitek Scythe",
        "{4}",
        "{2}",
        false,
        "A Test of Your Reflexes! \u{2014} When this Equipment enters, you may attach it to target creature you control. If you do, that creature gains first strike until end of turn and must be blocked this turn if able.\nEquipped creature gets +2/+1.\nEquip {2}",
    );
    let bearer = ObjectSelector::ClauseTarget(0);
    card.printed.abilities = vec![Ability::enters(vec![Effect::TargetClause {
        requirement: TargetRequirement::one(TargetSpec::creature_you_control()),
        effects: vec![Effect::SelectCards {
            from: ObjectSelector::This,
            predicate: CardPredicate::default(),
            max_total_mana_value: None,
            slots: Vec::new(),
            max_mana_value: None,
            min: 0,
            max: EffectValue::Fixed(1),
            may: true,
            distinct_names: false,
            random: false,
            effects: vec![
                Effect::Attach {
                    attachment: ObjectSelector::Selected,
                    what: bearer.clone(),
                    optional: false,
                },
                Effect::if_you_do(vec![
                    Effect::until_end_of_turn(
                        bearer.clone(),
                        Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike])),
                    ),
                    Effect::until_end_of_turn(
                        bearer,
                        Modification::Restriction(Restriction::MustBeBlocked),
                    ),
                ]),
            ],
            if_declined: vec![],
        }],
    }])];
    card.printed.statics = vec![attached_pump(2, 1)];
    card
}

fn ancient_adamantoise() -> CardDefinition {
    let text_box = "Vigilance, ward {3}\nDamage isn't removed from this creature during cleanup steps.\nAll damage that would be dealt to you and other permanents you control is dealt to this creature instead.\nWhen this creature dies, exile it and create ten tapped Treasure tokens.";
    typed_card(
        "fin.ancient_adamantoise",
        "4c139f30-5ecd-48fd-ae7c-ec2cc98889ff",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Ancient Adamantoise".into(),
            mana_cost: Some(ManaCost::parse("{5}{G}{G}{G}")),
            subtypes: subtypes(&["Turtle"]),
            power: Some(8),
            toughness: Some(20),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            statics: vec![
                StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse("{3}"))),
                StaticAbility::KeepMarkedDamage,
            ],
            replacement_effects: vec![ReplacementEffect::ModifyDamage {
                source: DamageSource::any(),
                recipient: DamageRecipient::player_or_permanents(
                    Actor::You,
                    Whose::controlled_by(Actor::You),
                    CardPredicate::default(),
                    true,
                ),
                combat: None,
                transform: DamageTransform::RedirectToSource,
            }],
            abilities: vec![dies_trigger(vec![
                Effect::exile(ObjectSelector::This),
                Effect::CreateToken {
                    token: "token.treasure".into(),
                    count: 10.into(),
                    tapped_and_attacking: false,
                    tapped: true,
                    base_pt: None,
                },
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn lightning_army_of_one() -> CardDefinition {
    let text_box = "First strike, trample, lifelink\nStagger \u{2014} Whenever Lightning deals combat damage to a player, until your next turn, if a source would deal damage to that player or a permanent that player controls, it deals double that damage instead.";
    typed_card(
        "fin.lightning_army_of_one",
        "1103da9c-300c-406b-997d-9e5bb7cd02d6",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Lightning, Army of One".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{W}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Human", "Soldier"]),
            power: Some(3),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::FirstStrike, Keyword::Trample, Keyword::Lifelink]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsDamage {
                    kind: DamageKind::Combat,
                    source: TriggerSubject::This,
                    to: DamageRecipientFilter::Player(Actor::AnyPlayer),
                    per: Per::Object,
                    min_amount: None,
                },
                intervening_if: None,
                program: vec![Effect::ApplyContinuous {
                    affected: ObjectSelector::TriggeringPlayer,
                    modification: Modification::replacement(ReplacementEffect::ModifyDamage {
                        source: DamageSource::any(),
                        recipient: DamageRecipient::player_or_their_permanents(Actor::You),
                        combat: None,
                        transform: DamageTransform::Double,
                    }),
                    duration: EffectDuration::UntilYourNextTurn,
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn zack_fair() -> CardDefinition {
    let target = ObjectSelector::ClauseTarget(0);
    let equipment = CardPredicate::subtype("Equipment");
    typed_card(
        "fin.zack_fair",
        "f21f9161-5945-40da-8da0-446f6a4a1c23",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Zack Fair".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Human", "Soldier"]),
            power: Some(0),
            toughness: Some(1),
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                on: EntryScope::This,
                kind: CounterKind::PlusOnePlusOne,
                count: EffectValue::Fixed(1),
                condition: None,
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}"),
                costs: vec![PaymentCost::source(How::Sacrificed)],
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature_you_control()),
                    effects: vec![
                        Effect::until_end_of_turn(
                            target.clone(),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
                        ),
                        Effect::PutCountersFrom {
                            from: ObjectSelector::This,
                            on: target.clone(),
                        },
                        Effect::select_cards(
                            ObjectSelector::CanEquip {
                                equipment: Box::new(ObjectSelector::AttachedTo(Box::new(
                                    ObjectSelector::This,
                                ))),
                                hosts: Box::new(target.clone()),
                            },
                            equipment,
                            1,
                            EffectValue::Fixed(1),
                            vec![Effect::Attach {
                                attachment: ObjectSelector::Selected,
                                what: target,
                                optional: false,
                            }],
                            vec![],
                        ),
                    ],
                }],
                ..Default::default()
            }],
            text_box: "Zack Fair enters with a +1/+1 counter on it.\n{1}, Sacrifice Zack Fair: Target creature you control gains indestructible until end of turn. Put Zack Fair's counters on that creature and attach an Equipment that was attached to Zack Fair to that creature.".into(),
            ..Default::default()
        },
    )
}

fn combat_damage_to_player(effects: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::DealsDamage {
            kind: DamageKind::Combat,
            source: TriggerSubject::This,
            to: DamageRecipientFilter::Player(Actor::AnyPlayer),
            per: Per::Object,
            min_amount: None,
        },
        intervening_if: None,
        program: effects.into(),
    }
}

fn lightning_security_sergeant() -> CardDefinition {
    typed_card(
        "fin.lightning_security_sergeant",
        "4ad4dce3-6e43-4528-b570-85547d03164e",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Lightning, Security Sergeant".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Human", "Soldier"]),
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![combat_damage_to_player(vec![
                Effect::exile(ObjectSelector::LibraryTop(Box::new(1.into()))),
                Effect::GrantPlay {
                    what: ObjectSelector::Moved,
                    until: PlayDuration::WhileControllingSource,
                    terms: Box::new(PlayTerms {
                        play_lands: true,
                        ..PlayTerms::default()
                    }),
                },
            ])],
            text_box: "Menace (This creature can't be blocked except by two or more creatures.)\nWhenever Lightning deals combat damage to a player, exile the top card of your library. You may play that card for as long as you control Lightning.".into(),
            ..Default::default()
        },
    )
}

fn reno_and_rude() -> CardDefinition {
    typed_card(
        "fin.reno_and_rude",
        "b5eb0064-c7c4-4e3e-add2-b86269de3fb9",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Reno and Rude".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Human", "Assassin"]),
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![combat_damage_to_player(vec![
                Effect::ForPlayer {
                    player: PlayerSelector::TriggeringPlayer,
                    effects: vec![Effect::exile(ObjectSelector::LibraryTop(Box::new(1.into())))],
                },
                Effect::Remember {
                    what: ObjectSelector::Moved,
                },
                Effect::may_sacrifice(
                    CardPredicate {
                        card_types_any: vec![CardType::Creature, CardType::Artifact],
                        ..Default::default()
                    },
                    true,
                ),
                Effect::if_you_do(vec![Effect::GrantPlay {
                    what: ObjectSelector::Remembered,
                    until: PlayDuration::ThisTurn,
                    terms: Box::new(PlayTerms {
                        play_lands: true,
                        spending: Some(managym_state::mana::ManaSpending::AnyType),
                        ..PlayTerms::default()
                    }),
                }]),
            ])],
            text_box: "Menace\nWhenever Reno and Rude deals combat damage to a player, exile the top card of that player's library. Then you may sacrifice another creature or artifact. If you do, you may play the exiled card this turn, and mana of any type can be spent to cast it.".into(),
            ..Default::default()
        },
    )
}

fn the_lunar_whale() -> CardDefinition {
    typed_card(
        "fin.the_lunar_whale",
        "ae875471-346c-4a76-b26f-b7205dad5b80",
        [CardType::Artifact],
        PrintedCharacteristics {
            name: "The Lunar Whale".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Vehicle"]),
            power: Some(3),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![
                StaticAbility::LookAtLibraryTop,
                StaticAbility::PlayPermission(Arc::new(StaticPlay::new(
                    PlayScope::LibraryTop { owner: Actor::You },
                    PlayTerms {
                        play_lands: true,
                        condition: Some(Condition::SourceMatches(CardPredicate {
                            attacked_this_turn: true,
                            ..Default::default()
                        })),
                        ..PlayTerms::default()
                    },
                ))),
            ],
            activated_abilities: vec![crew_vehicle(1)],
            text_box: "Flying\nYou may look at the top card of your library any time.\nAs long as The Lunar Whale attacked this turn, you may play the top card of your library.\nCrew 1".into(),
            ..Default::default()
        },
    )
}

fn noctis_prince_of_lucis() -> CardDefinition {
    typed_card(
        "fin.noctis_prince_of_lucis",
        "1881a66b-956d-4bab-b578-5b2d3407c972",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Noctis, Prince of Lucis".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}{U}{B}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Human", "Noble"]),
            power: Some(4),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Lifelink]),
            statics: vec![StaticAbility::PlayPermission(Arc::new(StaticPlay::new(
                PlayScope::Zone {
                    zone: ZoneType::Graveyard,
                    owner: Actor::You,
                },
                PlayTerms {
                    predicate: CardPredicate::card_type(CardType::Artifact),
                    additional_costs: vec![PaymentCost::Life(3)],
                    enters_with: Some(CounterKind::Finality),
                    ..PlayTerms::default()
                },
            )))],
            text_box: "Lifelink\nYou may cast artifact spells from your graveyard by paying 3 life in addition to paying their other costs. If you cast a spell this way, that artifact enters with a finality counter on it.".into(),
            ..Default::default()
        },
    )
}

fn vaan_street_thief() -> CardDefinition {
    let thieves = || CardPredicate {
        subtypes_any: vec!["Scout".into(), "Pirate".into(), "Rogue".into()],
        ..Default::default()
    };
    typed_card(
        "fin.vaan_street_thief",
        "50e1ec29-9de3-4f1b-b818-057e030d475b",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Vaan, Street Thief".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Human", "Scout"]),
            power: Some(2),
            toughness: Some(2),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::DealsCombatDamage {
                        subject: TriggerSubject::you_control(thieves()),
                        to: Some(Actor::AnyPlayer),
                        per: Per::Batch,
                    },
                    intervening_if: None,
                    program: vec![
                        Effect::ForPlayer {
                            player: PlayerSelector::TriggeringPlayer,
                            effects: vec![Effect::exile(ObjectSelector::LibraryTop(Box::new(1.into())))],
                        },
                        Effect::Remember {
                            what: ObjectSelector::Moved,
                        },
                        Effect::MayCast(CastWindow {
                            if_none_cast: vec![Effect::create_tokens("token.treasure", 1)],
                            ..CastWindow::new(CastFrom::Objects(ObjectSelector::Remembered))
                        }),
                    ]
                    .into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::Casts {
                        who: Actor::You,
                        predicate: CardPredicate::default(),
                        nth: None,
                        targets: managym_state::ability::SpellTargetFilter::Any,
                        owner: Actor::Opponent, cast_from: None, cast_outside_hand: false, },
                    intervening_if: None,
                    program: vec![Effect::PutCounters {
                        on: ObjectSelector::each_you_control(thieves()),
                        kind: CounterKind::PlusOnePlusOne,
                        amount: 1.into(),
                    }]
                    .into(),
                },
            ],
            text_box: "Whenever one or more Scouts, Pirates, and/or Rogues you control deal combat damage to a player, exile the top card of that player's library. You may cast it. If you don't, create a Treasure token.\nWhenever you cast a spell you don't own, put a +1/+1 counter on each Scout, Pirate, and Rogue you control.".into(),
            ..Default::default()
        },
    )
}

fn cast_graveyard_target(
    target: TargetSpec,
    price: impl FnOnce(CastWindow) -> CastWindow,
) -> Vec<Effect> {
    let requirement = TargetRequirement::one(target.clone());
    let window = CastWindow::new(CastFrom::Objects(ObjectSelector::Target(target)));
    vec![Effect::TargetClause {
        requirement,
        effects: vec![Effect::MayCast(CastWindow {
            leave_stack: managym_state::permission::LeaveStack::ExileInsteadOfGraveyard,
            ..price(window)
        })],
    }]
}

fn quistis_trepe() -> CardDefinition {
    typed_card(
        "fin.quistis_trepe",
        "61784cbd-92e9-43c7-a1a8-4004b1bf4dae",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Quistis Trepe".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Human", "Wizard"]),
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::enters(cast_graveyard_target(
                TargetSpec::graveyard_card(CardPredicate::instant_or_sorcery()),
                |window| CastWindow {
                    spending: Some(managym_state::mana::ManaSpending::AnyType),
                    ..window
                },
            ))],
            text_box: "Blue Magic \u{2014} When Quistis Trepe enters, you may cast target instant or sorcery card from a graveyard, and mana of any type can be spent to cast that spell. If that spell would be put into a graveyard, exile it instead.".into(),
            ..Default::default()
        },
    )
}

fn lone_attacker_gains_double_strike() -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::Attacks {
            subject: TriggerSubject::you_control(CardPredicate::creature()),
            per: Per::Object,
            attackers: managym_state::ability::AttackSize::Alone,
            attacked: Actor::AnyPlayer,
            attacked_kind: Default::default(),
            nth: None,
        },
        intervening_if: None,
        program: vec![Effect::until_end_of_turn(
            ObjectSelector::Triggering,
            Modification::AddKeywords(Keywords::of(&[Keyword::DoubleStrike])),
        )]
        .into(),
    }
}

fn seifer_almasy() -> CardDefinition {
    typed_card(
        "fin.seifer_almasy",
        "9c776984-99ea-4181-ac95-78c41ba9d54f",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Seifer Almasy".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            supertypes: vec!["Legendary".into()],
            subtypes: subtypes(&["Human", "Knight"]),
            power: Some(3),
            toughness: Some(4),
            abilities: vec![
                lone_attacker_gains_double_strike(),
                combat_damage_to_player(cast_graveyard_target(
                    TargetSpec::graveyard_card_you_own(CardPredicate {
                        max_mana_value: Some(3),
                        ..CardPredicate::instant_or_sorcery()
                    }),
                    CastWindow::free,
                )),
            ],
            text_box: "Whenever a creature you control attacks alone, it gains double strike until end of turn.\nFire Cross \u{2014} Whenever Seifer Almasy deals combat damage to a player, you may cast target instant or sorcery card with mana value 3 or less from your graveyard without paying its mana cost. If that spell would be put into your graveyard, exile it instead.".into(),
            ..Default::default()
        },
    )
}

fn triple_triad() -> CardDefinition {
    let free_play = || {
        Box::new(PlayTerms {
            play_lands: true,
            cost: managym_state::permission::PlayCost::WithoutPayingManaCost,
            ..PlayTerms::default()
        })
    };
    let mana_value = |of: ObjectSelector| of.property(ObjectProperty::ManaValue, Aggregate::Max);
    typed_card(
        "fin.triple_triad",
        "d9a1de36-7f47-4b28-bb56-38d7e5bed82f",
        [CardType::Enchantment],
        PrintedCharacteristics {
            name: "Triple Triad".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{R}{R}")),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                program: vec![
                    each_opponent(vec![Effect::exile(ObjectSelector::LibraryTop(Box::new(
                        1.into(),
                    )))]),
                    Effect::Remember {
                        what: ObjectSelector::Moved,
                    },
                    Effect::ForPlayer {
                        player: PlayerSelector::You,
                        effects: vec![
                            Effect::exile(ObjectSelector::LibraryTop(Box::new(1.into()))),
                            Effect::GrantPlay {
                                what: ObjectSelector::Moved,
                                until: PlayDuration::ThisTurn,
                                terms: free_play(),
                            },
                            Effect::If {
                                condition: Condition::compare(
                                    mana_value(ObjectSelector::Remembered),
                                    CompareOp::Lt,
                                    mana_value(ObjectSelector::Moved),
                                ),
                                then: vec![Effect::GrantPlay {
                                    what: ObjectSelector::Remembered,
                                    until: PlayDuration::ThisTurn,
                                    terms: free_play(),
                                }],
                                otherwise: vec![],
                            },
                        ],
                    },
                ]
                .into(),
            }],
            text_box: "At the beginning of your upkeep, each player exiles the top card of their library. Until end of turn, you may play the card you own exiled this way and each other card exiled this way with lesser mana value than it without paying their mana costs.".into(),
            ..Default::default()
        },
    )
}

fn clives_hideaway() -> CardDefinition {
    let mut hideaway =
        Effect::exile_face_down_to_look_at(ObjectSelector::Selected, ExileViewer::SourceController);
    hideaway.push(Effect::put_in_library(
        ObjectSelector::Unselected,
        LibraryEnd::BottomRandom,
    ));
    let legendary_creatures = ObjectSelector::each_you_control(CardPredicate {
        supertype: Some("Legendary".into()),
        ..CardPredicate::creature()
    });
    town(
        "fin.clives_hideaway",
        "5e43c36f-b8a2-4b2b-b2ea-57e6fa97521c",
        PrintedCharacteristics {
            name: "Clive's Hideaway".into(),
            abilities: vec![Ability::enters(vec![Effect::select_cards(
                ObjectSelector::LibraryTop(Box::new(4.into())),
                CardPredicate::default(),
                1,
                1.into(),
                hideaway,
                vec![],
            )])],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("C"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::If {
                    condition: Condition::at_least(legendary_creatures.count(), 4),
                    then: vec![Effect::MayCast(CastWindow {
                        play_lands: true,
                        any_number: true,
                        ..CastWindow::new(CastFrom::ExiledWithSource {
                            owner: Actor::AnyPlayer,
                        })
                        .free()
                    })],
                    otherwise: vec![],
                }],
                ..Default::default()
            }],
            text_box: "Hideaway 4 (When this land enters, look at the top four cards of your library, exile one face down, then put the rest on the bottom in a random order.)\n{T}: Add {C}.\n{2}, {T}: You may play the exiled card without paying its mana cost if you control four or more legendary creatures.".into(),
            ..Default::default()
        },
    )
}

fn traveling_chocobo() -> CardDefinition {
    let land_or_bird = CardPredicate {
        any_of: vec![
            CardPredicate::card_type(CardType::Land),
            CardPredicate::subtype("Bird"),
        ],
        ..Default::default()
    };
    typed_card(
        "fin.traveling_chocobo",
        "2462df62-fc35-47ed-9571-40452074dc6d",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Traveling Chocobo".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            subtypes: subtypes(&["Bird"]),
            power: Some(3),
            toughness: Some(2),
            statics: vec![
                StaticAbility::LookAtLibraryTop,
                StaticAbility::PlayPermission(Arc::new(StaticPlay::new(
                    PlayScope::LibraryTop { owner: Actor::You },
                    PlayTerms {
                        play_lands: true,
                        predicate: land_or_bird.clone(),
                        ..PlayTerms::default()
                    },
                ))),
                StaticAbility::TriggersAdditionalTime(AdditionalTriggers {
                    on: Some(AdditionalTriggerEvent::Enters(Box::new(
                        StaticScope::you_control(land_or_bird),
                    ))),
                    ..AdditionalTriggers::of(StaticScope::you_control(CardPredicate::default()))
                }),
            ],
            text_box: "You may look at the top card of your library any time.\nYou may play lands and cast Bird spells from the top of your library.\nIf a land or Bird you control entering the battlefield causes a triggered ability of a permanent you control to trigger, that ability triggers an additional time.".into(),
            ..Default::default()
        },
    )
}

fn raubahn_bull_of_ala_mhigo() -> CardDefinition {
    let equipment = TargetSpec::permanent_you_control(CardPredicate::subtype("Equipment"));
    let attacker = TargetSpec::permanent(CardPredicate {
        attacking: true,
        ..CardPredicate::creature()
    });
    typed_card(
        "fin.raubahn_bull_of_ala_mhigo",
        "7035d11b-525f-4120-8dcb-610095196681",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Raubahn, Bull of Ala Mhigo".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            subtypes: subtypes(&["Human", "Warrior"]),
            power: Some(2),
            toughness: Some(2),
            statics: vec![StaticAbility::Ward(PaymentCost::LifeValue(Box::new(
                ObjectSelector::This
                    .property(ObjectProperty::Power, Aggregate::Sum)
                    .non_negative(),
            )))],
            abilities: vec![attack_trigger(vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, equipment),
                    effects: vec![],
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::one(attacker),
                    effects: vec![Effect::Attach {
                        attachment: ObjectSelector::ClauseTarget(0),
                        what: ObjectSelector::ClauseTarget(1),
                        optional: false,
                    }],
                },
            ])],
            text_box: "Ward\u{2014}Pay life equal to Raubahn's power.\nWhenever Raubahn attacks, attach up to one target Equipment you control to target attacking creature.".into(),
            ..Default::default()
        }),
    )
}

fn return_with_finality(what: ObjectSelector, tapped: bool) -> Effect {
    Effect::Move {
        what,
        to: ZoneType::Battlefield,
        tapped,
        with_counter: Some(CounterKind::Finality.into()),
        unrevealed: false,
        face_down: false,
        library_end: None,
        transformed: false,
        attacking: false,
        under: None,
        entry_modifications: Vec::new(),
        linked: None,
        attacking_player: None,
        attach_to: None,
    }
}

fn relentless_x_atm092() -> CardDefinition {
    typed_card(
        "fin.relentless_x_atm092",
        "e09ee4c9-85ef-4d1e-864b-d659b8e8f51d",
        [CardType::Artifact, CardType::Creature],
        PrintedCharacteristics {
            name: "Relentless X-ATM092".into(),
            mana_cost: Some(ManaCost::parse("{6}")),
            subtypes: subtypes(&["Robot", "Spider"]),
            power: Some(6),
            toughness: Some(5),
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::This,
                kind: Restriction::MinBlockers(3),
                unless: None,
            })],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{8}"),
                zone: ActivationZone::Graveyard,
                effects: vec![return_with_finality(ObjectSelector::This, true)],
                ..Default::default()
            }],
            text_box: "This creature can't be blocked except by three or more creatures.\n{8}: Return this card from your graveyard to the battlefield tapped with a finality counter on it. (If a creature with a finality counter on it would die, exile it instead.)".into(),
            ..Default::default()
        },
    )
}

fn sorceresss_schemes() -> CardDefinition {
    let spec = TargetSpec::from(ObjectClause::any_of(vec![
        ObjectClause::graveyard_card_you_own(CardPredicate::instant_or_sorcery()),
        ObjectClause {
            whose: Whose::owned_by(Actor::You),
            ..ObjectClause::new(
                managym_state::zone::ZoneSet::single(ZoneType::Exile),
                CardPredicate {
                    has_flashback: true,
                    ..Default::default()
                },
            )
        },
    ]));
    typed_card(
        "fin.sorceresss_schemes",
        "7efd7627-0754-4685-9d04-8f5f82f45632",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Sorceress's Schemes".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(spec.clone()),
                    effects: vec![Effect::return_to_hand(ObjectSelector::Targets(spec))],
                },
                Effect::add_mana(Mana::parse("R")),
            ],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{4}{R}"),
                extra: Vec::new(),
            }],
            text_box: "Return target instant or sorcery card from your graveyard or exiled card with flashback you own to your hand. Add {R}.\nFlashback {4}{R} (You may cast this card from your graveyard for its flashback cost. Then exile it.)".into(),
            ..Default::default()
        },
    )
}

fn rydia_summoner_of_mist() -> CardDefinition {
    let saga = TargetSpec::graveyard_card_you_own(CardPredicate::subtype("Saga"));
    typed_card(
        "fin.rydia_summoner_of_mist",
        "99450143-6ab5-463d-9e04-e8e6703a8b92",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Rydia, Summoner of Mist".into(),
            mana_cost: Some(ManaCost::parse("{R}{G}")),
            subtypes: subtypes(&["Human", "Shaman"]),
            power: Some(1),
            toughness: Some(2),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::card_type(CardType::Land)),
                vec![Effect::may_discard(1, vec![Effect::draw_cards(1.into())])],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{X}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        exact_mana_value: Some(Box::new(EffectValue::X)),
                        ..TargetRequirement::one(saga.clone())
                    },
                    effects: vec![
                        return_with_finality(ObjectSelector::Targets(saga), false),
                        Effect::until_end_of_turn(
                            ObjectSelector::Moved,
                            Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                        ),
                    ],
                }],
                ..Default::default()
            }],
            text_box: "Landfall \u{2014} Whenever a land you control enters, you may discard a card. If you do, draw a card.\nSummon \u{2014} {X}, {T}: Return target Saga card with mana value X from your graveyard to the battlefield with a finality counter on it. It gains haste until end of turn. Activate only as a sorcery.".into(),
            ..Default::default()
        }),
    )
}

fn travel_the_overworld() -> CardDefinition {
    typed_card(
        "fin.travel_the_overworld",
        "aa5086e0-e2f2-498f-9035-1b31e1d21e0a",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Travel the Overworld".into(),
            mana_cost: Some(ManaCost::parse("{5}{U}{U}")),
            spell_effects: vec![Effect::draw_cards(EffectValue::Fixed(4))],
            statics: vec![CostModification::reduce(
                CostSubject::This,
                ObjectSelector::each_you_control(CardPredicate::subtype("Town")).count(),
            )
            .into()],
            text_box: "Affinity for Towns (This spell costs {1} less to cast for each Town you control.)\nDraw four cards.".into(),
            ..Default::default()
        },
    )
}

fn airship_crash() -> CardDefinition {
    let spec = TargetSpec::permanent(CardPredicate {
        any_of: vec![
            CardPredicate {
                card_types_any: vec![CardType::Artifact, CardType::Enchantment],
                ..Default::default()
            },
            CardPredicate {
                keyword: Some(Keyword::Flying),
                ..CardPredicate::creature()
            },
        ],
        ..Default::default()
    });
    typed_card(
        "fin.airship_crash",
        "ec91c4e4-711f-464d-bc83-e6813f4fdcdb",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Airship Crash".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            spell_effects: vec![Effect::destroy(ObjectSelector::Target(spec))],
            activated_abilities: vec![ActivatedAbilityDefinition::cycling(ManaCost::parse("{2}"))],
            text_box: "Destroy target artifact, enchantment, or creature with flying.\nCycling {2} ({2}, Discard this card: Draw a card.)".into(),
            ..Default::default()
        },
    )
}

fn dreams_of_laguna() -> CardDefinition {
    typed_card(
        "fin.dreams_of_laguna",
        "ba752243-2727-4b8a-8e21-e70becfd4ff3",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Dreams of Laguna".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            spell_effects: vec![
                Effect::surveil(1),
                Effect::draw_cards(EffectValue::Fixed(1)),
            ],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{3}{U}"),
                extra: Vec::new(),
            }],
            text_box: "Surveil 1, then draw a card. (To surveil 1, look at the top card of your library. You may put it into your graveyard.)\nFlashback {3}{U} (You may cast this card from your graveyard for its flashback cost. Then exile it.)".into(),
            ..Default::default()
        },
    )
}

fn eject() -> CardDefinition {
    typed_card(
        "fin.eject",
        "aec83c9a-8ec4-4a5a-b27f-0e74a2b3d21e",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Eject".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            statics: vec![StaticAbility::CantBeCountered],
            spell_effects: vec![
                Effect::return_to_hand(ObjectSelector::Target(TargetSpec::permanent(
                    CardPredicate::default().and_not(CardPredicate::card_type(CardType::Land)),
                ))),
                Effect::draw_cards(EffectValue::Fixed(1)),
            ],
            text_box: "This spell can't be countered.\nReturn target nonland permanent to its owner's hand.\nDraw a card.".into(),
            ..Default::default()
        },
    )
}

fn ice_flan() -> CardDefinition {
    let target = ObjectSelector::Target(TargetSpec::permanent_opponent_controls(CardPredicate {
        card_types_any: vec![CardType::Artifact, CardType::Creature],
        ..Default::default()
    }));
    CardDefinition {
        key: "fin.ice_flan",
        scryfall_id: "ad304c9c-943f-442f-bb82-ff378ad7d7ba",
        printed: PrintedCharacteristics {
            name: "Ice Flan".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes(&["Elemental", "Ooze"]),
            power: Some(5),
            toughness: Some(4),
            abilities: vec![Ability::enters(vec![
                Effect::tap(target.clone()),
                Effect::put_counters(target, CounterKind::Stun, 1),
            ])],
            activated_abilities: vec![ActivatedAbilityDefinition::typecycling(
                ManaCost::parse("{2}"),
                CardPredicate::subtype("Island"),
            )],
            text_box: "When this creature enters, tap target artifact or creature an opponent controls. Put a stun counter on it. (If a permanent with a stun counter would become untapped, remove one from it instead.)\nIslandcycling {2} ({2}, Discard this card: Search your library for an Island card, reveal it, put it into your hand, then shuffle.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cloudbound_moogle() -> CardDefinition {
    CardDefinition {
        key: "fin.cloudbound_moogle",
        scryfall_id: "7387bca7-f496-45da-a0ac-6be049303a8f",
        printed: PrintedCharacteristics {
            name: "Cloudbound Moogle".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes(&["Moogle"]),
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![Effect::put_counters(
                ObjectSelector::Target(TargetSpec::creature()),
                CounterKind::PlusOnePlusOne,
                1,
            )])],
            activated_abilities: vec![ActivatedAbilityDefinition::typecycling(
                ManaCost::parse("{2}"),
                CardPredicate::subtype("Plains"),
            )],
            text_box: "Flying\nWhen this creature enters, put a +1/+1 counter on target creature.\nPlainscycling {2} ({2}, Discard this card: Search your library for a Plains card, reveal it, put it into your hand, then shuffle.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn valkyrie_aerial_unit() -> CardDefinition {
    CardDefinition {
        key: "fin.valkyrie_aerial_unit",
        scryfall_id: "b40a055f-ea66-44d4-b058-a328a3d10994",
        printed: PrintedCharacteristics {
            name: "Valkyrie Aerial Unit".into(),
            mana_cost: Some(ManaCost::parse("{5}{U}{U}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: subtypes(&["Construct"]),
            power: Some(5),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![CostModification::reduce(
                CostSubject::This,
                ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Artifact))
                    .count(),
            )
            .into()],
            abilities: vec![Ability::enters(vec![Effect::surveil(2)])],
            text_box: "Affinity for artifacts (This spell costs {1} less to cast for each artifact you control.)\nFlying\nWhen this creature enters, surveil 2. (Look at the top two cards of your library, then put any number of them into your graveyard and the rest on top of your library in any order.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ahriman() -> CardDefinition {
    CardDefinition {
        key: "fin.ahriman",
        scryfall_id: "162a415c-5465-497e-8f4e-c6f09681641d",
        printed: PrintedCharacteristics {
            name: "Ahriman".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes(&["Eye", "Horror"]),
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Deathtouch]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}"),
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    predicate: CardPredicate {
                        card_types_any: vec![CardType::Artifact, CardType::Creature],
                        ..Default::default()
                    },
                    another: true,
                    count: 1,
                    attached_to_source: false,
                })],
                effects: vec![Effect::draw_cards(1.into())],
                ..Default::default()
            }],
            text_box:
                "Flying, deathtouch\n{3}, Sacrifice another creature or artifact: Draw a card."
                    .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn qiqirn_merchant() -> CardDefinition {
    CardDefinition {
        key: "fin.qiqirn_merchant",
        scryfall_id: "a75a6ecc-a6a5-462c-bd92-ae57dde9b965",
        printed: PrintedCharacteristics {
            name: "Qiqirn Merchant".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes(&["Beast", "Citizen"]),
            power: Some(1),
            toughness: Some(4),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{1}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::draw_cards(1.into()), Effect::discard()],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{7}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    cost_modifications: vec![CostModification::reduce(
                        CostSubject::This,
                        ObjectSelector::each_you_control(CardPredicate::subtype("Town")).count(),
                    )],
                    effects: vec![Effect::draw_cards(3.into())],
                    ..Default::default()
                },
            ],
            text_box: "{1}, {T}: Draw a card, then discard a card.\n{7}, {T}, Sacrifice this creature: Draw three cards. This ability costs {1} less to activate for each Town you control.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn retrieve_the_esper() -> CardDefinition {
    typed_card(
        "fin.retrieve_the_esper",
        "ebd733f0-8883-434a-b36c-ef76b091fe8e",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Retrieve the Esper".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            spell_effects: vec![
                Effect::create_tokens("token.robot_warrior_3_3_u", 1),
                Effect::If {
                    condition: Condition::CastFrom {
                        zone: Some(ZoneType::Graveyard),
                        owner: None,
                    },
                    then: vec![Effect::put_counters(
                        ObjectSelector::CreatedThisWay,
                        CounterKind::PlusOnePlusOne,
                        2,
                    )],
                    otherwise: vec![],
                },
            ],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{5}{U}"),
                extra: Vec::new(),
            }],
            text_box: "Create a 3/3 blue Robot Warrior artifact creature token. Then if this spell was cast from a graveyard, put two +1/+1 counters on that token.\nFlashback {5}{U} (You may cast this card from your graveyard for its flashback cost. Then exile it.)".into(),
            ..Default::default()
        },
    )
}

fn laughing_mad() -> CardDefinition {
    typed_card(
        "fin.laughing_mad",
        "cd5b9daf-6325-4eb4-a069-4a8cc7807884",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Laughing Mad".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::Discard)],
            spell_effects: vec![Effect::draw_cards(EffectValue::Fixed(2))],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{3}{R}"),
                extra: Vec::new(),
            }],
            text_box: "As an additional cost to cast this spell, discard a card.\nDraw two cards.\nFlashback {3}{R} (You may cast this card from your graveyard for its flashback cost and any additional costs. Then exile it.)".into(),
            ..Default::default()
        },
    )
}

fn seymour_flux() -> CardDefinition {
    CardDefinition {
        key: "fin.seymour_flux",
        scryfall_id: "c5fdc78e-0815-443c-8c26-35387b6f4f37",
        printed: legendary(PrintedCharacteristics {
            name: "Seymour Flux".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes(&["Spirit", "Avatar"]),
            power: Some(5),
            toughness: Some(5),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                program: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Life(1),
                    if_paid: vec![
                        Effect::draw_cards(1.into()),
                        Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                    ],
                    if_declined: Vec::new(),
                }]
                .into(),
            }],
            text_box: "At the beginning of your upkeep, you may pay 1 life. If you do, draw a card and put a +1/+1 counter on Seymour Flux.".into(),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn aurons_inspiration() -> CardDefinition {
    typed_card(
        "fin.aurons_inspiration",
        "77d82764-563c-4bc2-b568-625ec7215e0d",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Auron's Inspiration".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            spell_effects: vec![Effect::until_end_of_turn(
                ObjectSelector::each(ObjectClause::permanent(CardPredicate {
                    attacking: true,
                    ..CardPredicate::creature()
                })),
                Modification::ModifyPt {
                    power: EffectValue::Fixed(2),
                    toughness: EffectValue::Fixed(0),
                },
            )],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{2}{W}{W}"),
                extra: Vec::new(),
            }],
            text_box: "Attacking creatures get +2/+0 until end of turn.\nFlashback {2}{W}{W} (You may cast this card from your graveyard for its flashback cost. Then exile it.)".into(),
            ..Default::default()
        },
    )
}

fn louisoixs_sacrifice() -> CardDefinition {
    let noncreature_spell =
        CardPredicate::default().and_not(CardPredicate::card_type(CardType::Creature));
    typed_card(
        "fin.louisoixs_sacrifice",
        "4a6976f2-0bd5-449a-8fcf-f5a732ce22c1",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Louisoix's Sacrifice".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::AnyOf(vec![
                PaymentCost::Sacrifice(SacrificeCost {
                    predicate: legendary_creature(),
                    another: false,
                    count: 1, attached_to_source: false, }),
                PaymentCost::Mana(ManaCost::parse("{2}")),
            ]))],
            spell_effects: vec![Effect::Counter {
                what: ObjectSelector::Target(TargetSpec {
                    abilities: Some(AbilityTarget::default()),
                    ..TargetSpec::spell_matching(noncreature_spell)
                }),
                exile_if: None,
            }],
            text_box: "As an additional cost to cast this spell, sacrifice a legendary creature or pay {2}.\nCounter target activated ability, triggered ability, or noncreature spell.".into(),
            ..Default::default()
        },
    )
}

fn the_final_days() -> CardDefinition {
    typed_card(
        "fin.the_final_days",
        "bbf01770-6d0f-4015-b4b4-a74a53cb767a",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "The Final Days".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}")),
            spell_effects: vec![Effect::If {
                condition: Condition::CastFrom {
                    zone: Some(ZoneType::Graveyard),
                    owner: None,
                },
                then: vec![Effect::CreateToken {
                    token: "token.horror_2_2_b".into(),
                    count: ObjectSelector::Zone(ZoneType::Graveyard)
                        .matching(CardPredicate::creature())
                        .count(),
                    tapped_and_attacking: false,
                    tapped: true,
                    base_pt: None,
                }],
                otherwise: vec![Effect::CreateToken {
                    token: "token.horror_2_2_b".into(),
                    count: 2.into(),
                    tapped_and_attacking: false,
                    tapped: true,
                    base_pt: None,
                }],
            }],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{4}{B}{B}"),
                extra: Vec::new(),
            }],
            text_box: "Create two tapped 2/2 black Horror creature tokens. If this spell was cast from a graveyard, instead create X of those tokens, where X is the number of creature cards in your graveyard.\nFlashback {4}{B}{B} (You may cast this card from your graveyard for its flashback cost. Then exile it.)".into(),
            ..Default::default()
        },
    )
}

fn fate_of_the_sun_cryst() -> CardDefinition {
    let target = TargetSpec::permanent(CardPredicate::nonland());
    typed_card(
        "fin.fate_of_the_sun_cryst",
        "900cdf11-b42e-4dcc-97c3-2e4d8e406a70",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Fate of the Sun-Cryst".into(),
            mana_cost: Some(ManaCost::parse("{4}{W}")),
            spell_effects: vec![Effect::destroy(ObjectSelector::Target(target.clone()))],
            targeting: vec![TargetRequirement::one(target)],
            statics: vec![CostModification::reduce(CostSubject::This, 2)
                .if_targets(CostTarget::Matching {
                    predicate: CardPredicate {
                        tapped: true,
                        card_type: Some(CardType::Creature),
                        ..Default::default()
                    },
                    per_counter: None,
                })
                .into()],
            text_box: "This spell costs {2} less to cast if it targets a tapped creature.\nDestroy target nonland permanent.".into(),
            ..Default::default()
        },
    )
}

fn from_father_to_son() -> CardDefinition {
    typed_card(
        "fin.from_father_to_son",
        "0c730a3b-334e-466b-bb9b-4b41fce2af6d",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "From Father to Son".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            spell_effects: vec![Effect::search_library(
                CardPredicate::subtype("Vehicle"),
                1.into(),
                vec![Effect::If {
                    condition: Condition::CastFrom {
                        zone: Some(ZoneType::Graveyard),
                        owner: None,
                    },
                    then: vec![Effect::put_onto_battlefield(ObjectSelector::Selected, false)],
                    otherwise: vec![Effect::return_to_hand(ObjectSelector::Selected)],
                }],
            )],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{4}{W}{W}{W}"),
                extra: Vec::new(),
            }],
            text_box: "Search your library for a Vehicle card, reveal it, and put it into your hand. If this spell was cast from a graveyard, put that card onto the battlefield instead. Then shuffle.\nFlashback {4}{W}{W}{W} (You may cast this card from your graveyard for its flashback cost. Then exile it.)".into(),
            ..Default::default()
        },
    )
}

fn weapons_vendor() -> CardDefinition {
    let equipment = CardPredicate::subtype("Equipment");
    let gear = TargetSpec::permanent_you_control(equipment.clone());
    let wearer = TargetSpec::creature_you_control();
    typed_card(
        "fin.weapons_vendor",
        "c9e6b374-3e44-4df7-b0a3-4ef98dc08267",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Weapons Vendor".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            subtypes: subtypes(&["Human", "Artificer"]),
            power: Some(2),
            toughness: Some(2),
            abilities: vec![
                Ability::enters(vec![Effect::draw_cards(1.into())]),
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                    intervening_if: Some(Condition::at_least(
                        ObjectSelector::each_you_control(equipment).count(),
                        1,
                    )),
                    program: vec![Effect::OptionalPayment {
                        cost: PaymentCost::Mana(ManaCost::parse("{1}")),
                        if_paid: vec![Effect::WhenYouDo {
                            x: None,
                            program: vec![
                                Effect::TargetClause {
                                    requirement: TargetRequirement::one(gear),
                                    effects: Vec::new(),
                                },
                                Effect::TargetClause {
                                    requirement: TargetRequirement::one(wearer),
                                    effects: vec![Effect::Attach {
                                        attachment: ObjectSelector::ClauseTarget(0),
                                        what: ObjectSelector::ClauseTarget(1),
                                        optional: false,
                                    }],
                                },
                            ]
                            .into(),
                        }],
                        if_declined: Vec::new(),
                    }]
                    .into(),
                },
            ],
            text_box: "When this creature enters, draw a card.\nAt the beginning of combat on your turn, if you control an Equipment, you may pay {1}. When you do, attach target Equipment you control to target creature you control.".into(),
            ..Default::default()
        },
    )
}

fn white_auracite() -> CardDefinition {
    let target = TargetSpec::permanent_opponent_controls(CardPredicate::nonland());
    typed_card(
        "fin.white_auracite",
        "2df6f515-9d21-4769-b1c4-c219611bccbb",
        [CardType::Artifact],
        PrintedCharacteristics {
            name: "White Auracite".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{W}")),
            abilities: vec![Ability::enters(vec![Effect::exile_linked(
                ObjectSelector::Target(target),
                LinkedExile::UntilSourceLeaves,
            )])],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("W"),
            }],
            text_box: "When this artifact enters, exile target nonland permanent an opponent controls until this artifact leaves the battlefield.\n{T}: Add {W}.".into(),
            ..Default::default()
        },
    )
}

fn haste_magic() -> CardDefinition {
    let target = TargetSpec::creature();
    let mut effects = vec![
        Effect::until_end_of_turn(
            ObjectSelector::Target(target.clone()),
            Modification::pump(3, 1),
        ),
        Effect::until_end_of_turn(
            ObjectSelector::Target(target.clone()),
            Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
        ),
    ];
    effects.extend(Effect::exile_top_to_play(
        1,
        PlayDuration::UntilYourNextEndStep,
    ));
    typed_card(
        "fin.haste_magic",
        "3af9d100-70ee-4c6c-a762-11a0c4f3ef6f",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Haste Magic".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            spell_effects: effects,
            targeting: vec![TargetRequirement::one(target)],
            text_box: "Target creature gets +3/+1 and gains haste until end of turn. Exile the top card of your library. You may play it until your next end step.".into(),
            ..Default::default()
        },
    )
}

fn zell_dincht() -> CardDefinition {
    typed_card(
        "fin.zell_dincht",
        "135d6b27-9168-4513-9d7d-56edae048857",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Zell Dincht".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            subtypes: subtypes(&["Human", "Monk"]),
            power: Some(0),
            toughness: Some(3),
            statics: vec![
                StaticAbility::controller_has(Modification::AdditionalLandPlay),
                StaticAbility::continuous(
                    StaticScope::This,
                    None,
                    vec![Modification::ModifyPt {
                        power: ObjectSelector::each_you_control(CardPredicate::card_type(
                            CardType::Land,
                        ))
                        .count(),
                        toughness: EffectValue::Fixed(0),
                    }],
                ),
            ],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: None,
                program: vec![Effect::select_cards(
                    ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Land)),
                    CardPredicate::default(),
                    1,
                    1.into(),
                    vec![Effect::return_to_hand(ObjectSelector::Selected)],
                    vec![],
                )]
                .into(),
            }],
            text_box: "You may play an additional land on each of your turns.\nZell Dincht gets +1/+0 for each land you control.\nAt the beginning of your end step, return a land you control to its owner's hand.".into(),
            ..Default::default()
        }),
    )
}

fn squall_seed_mercenary() -> CardDefinition {
    typed_card(
        "fin.squall_seed_mercenary",
        "cc4e5234-fb41-48f7-91f4-039710542bc3",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Squall, SeeD Mercenary".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{B}")),
            subtypes: subtypes(&["Human", "Knight", "Mercenary"]),
            power: Some(3),
            toughness: Some(4),
            abilities: vec![
                lone_attacker_gains_double_strike(),
                combat_damage_to_player({
                    let target = TargetSpec::graveyard_card_you_own(CardPredicate {
                        max_mana_value: Some(3),
                        ..CardPredicate::permanent()
                    });
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(target.clone()),
                        effects: vec![Effect::put_onto_battlefield(
                            ObjectSelector::Target(target),
                            false,
                        )],
                    }]
                }),
            ],
            text_box: "Rough Divide \u{2014} Whenever a creature you control attacks alone, it gains double strike until end of turn.\nWhenever Squall deals combat damage to a player, return target permanent card with mana value 3 or less from your graveyard to the battlefield.".into(),
            ..Default::default()
        }),
    )
}

fn yuna_hope_of_spira() -> CardDefinition {
    let enchantment = CardPredicate {
        card_type: Some(CardType::Creature),
        card_types_any: vec![CardType::Enchantment],
        ..CardPredicate::default()
    };
    let grants = || {
        vec![
            Modification::AddKeywords(Keywords::of(&[Keyword::Trample, Keyword::Lifelink])),
            Modification::GrantStatic(Box::new(StaticAbility::Ward(PaymentCost::Mana(
                ManaCost::parse("{2}"),
            )))),
        ]
    };
    let card = TargetSpec::graveyard_card_you_own(CardPredicate::card_type(CardType::Enchantment));
    typed_card(
        "fin.yuna_hope_of_spira",
        "35b613ad-86f0-431b-af93-147d21041fde",
        [CardType::Creature],
        legendary(PrintedCharacteristics {
            name: "Yuna, Hope of Spira".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}{W}")),
            subtypes: subtypes(&["Human", "Cleric"]),
            power: Some(3),
            toughness: Some(5),
            statics: vec![
                StaticAbility::continuous(StaticScope::This, Some(Condition::YourTurn), grants()),
                StaticAbility::continuous(
                    StaticScope::matching(Whose::controlled_by(Actor::You), enchantment, true),
                    Some(Condition::YourTurn),
                    grants(),
                ),
            ],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, card.clone()),
                    effects: vec![return_with_finality(ObjectSelector::Targets(card), false)],
                }]
                .into(),
            }],
            text_box: "During your turn, Yuna and enchantment creatures you control have trample, lifelink, and ward {2}.\nAt the beginning of your end step, return up to one target enchantment card from your graveyard to the battlefield with a finality counter on it. (If a permanent with a finality counter on it would be put into a graveyard from the battlefield, exile it instead.)".into(),
            ..Default::default()
        }),
    )
}
