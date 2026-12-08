//! Teenage Mutant Ninja Turtles.
use std::sync::Arc;

use managym_cards_shared::{food_ability, gain_land};
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, AttackSize, AttackedKind, CastFrom, CastWindow, CompareOp,
        Condition, DamageKind, DelayedEvent, DelayedExpiry, DelayedFrequency, Effect, EffectValue,
        LibraryEnd, LinkedExile, Modes, ObjectClause, ObjectProperty, ObjectSelector, PaymentCost,
        Per, PlayerQuantity, PlayerSelector, TargetRelation, TargetRequirement, TargetSpec,
        TriggerCondition, TriggerProgram, TriggerSubject, TurnStep, Whose,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, ActivationZone, AdditionalCost,
        BlockRestriction, CardDefinition, CardType, CardTypes, EntryScope, Keyword, Keywords,
        ManaAbility, PrintedCharacteristics, ReplacementEffect, Restriction, SacrificeCost,
        SourceQuality, StaticAbility, StaticKeywordGrant, StaticRestriction, StaticScope,
        TriggeredManaAbility, TriggeredManaOutput,
    },
    cost_modification::{CostModification, CostSubject, CostTarget},
    effect::{CopyException, Modification},
    mana::{Color, Mana, ManaCost, ManaExpiry, ManaRestriction, SpendPredicate},
    payment::How,
    permanent::CounterKind,
    permission::{PlayCost, PlayDuration, PlayKeyword, PlayScope, PlayTerms, StaticPlay},
    predicate::{CardPredicate, SourceRelation},
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        michelangelo_game_master(),
        turtle_blimp(),
        turtle_van(),
        krang_and_shredder(),
        april_reporter_of_the_weird(),
        super_shredder(),
        savanti_romero_times_exile(),
        mikey_and_don_party_planners(),
        mikey_and_leo_chaos_and_order(),
        raph_and_mikey_troublemakers(),
        raph_and_leo_sibling_rivals(),
        venus_torn_between_worlds(),
        splinter_radical_rat(),
        donatello_mutant_mechanic(),
        brilliance_unleashed(),
        the_last_ronin(),
        the_cloning_of_shredder(),
        april_oneil_hacktivist(),
        mondo_gecko(),
        tokka_and_rahzar_terrible_twos(),
        pizza_face_gastromancer(),
        the_neutrinos(),
        wingnut_bat_on_the_belfry(),
        renet_temporal_apprentice(),
        cool_but_rude(),
        leaders_talent(),
        party_dude(),
        does_machines(),
        ninja_teen(),
        leonardo_big_brother(),
        leonardo_cutting_edge(),
        splinter_hamato_yoshi(),
        oroku_saki_shredder_rising(),
        shredder_unrelenting(),
        raphael_the_nightwatcher(),
        raphael_most_attitude(),
        foot_ninjas(),
        donatellos_technique(),
        jennikas_technique(),
        kitsunes_technique(),
        splinters_technique(),
        new_generations_technique(),
        the_last_ronins_technique(),
        leonardos_technique(),
        raphaels_technique(),
        michelangelos_technique(),
        karais_technique(),
        shredders_technique(),
        leonardo_leader_in_blue(),
        turncoat_kunoichi(),
        karai_future_of_the_foot(),
        donatello_gadget_master(),
        michelangelo_improviser(),
        shark_shredder_killer_clone(),
        leonardo_sewer_samurai(),
        dark_leo_and_shredder(),
        foot_mystic(),
        insectoid_exterminator(),
        lord_dregg_insect_invader(),
        west_wind_avatar(),
        putrid_pals(),
        crustacean_commando(),
        slithering_cryptid(),
        zoo_escapees(),
        genghis_frog(),
        ooze_spill(),
        ray_fillet_man_ray(),
        return_to_the_sewers(),
        mutant_chain_reaction(),
        michelangelo_mutant_bff(),
        michelangelo_weirdness_to_11(),
        mutagen_man_living_ooze(),
        the_ooze(),
        dimension_x(),
        foot_headquarters(),
        illegitimate_business(),
        mutant_town(),
        tcri_building(),
        anchovy_and_banana_pizza(),
        spicy_oatmeal_pizza(),
        guac_and_marshmallow_pizza(),
        agent_bishop_man_in_black(),
        east_wind_avatar(),
        hamato_guardian_stance(),
        mighty_mutanimals(),
        buzz_bots(),
        donatello_turtle_techie(),
        donatello_way_with_machines(),
        utrom_scientists(),
        armaggon_future_shark(),
        death_in_the_family(),
        dream_beavers(),
        squirrelanoids(),
        mutant_town_musicians(),
        april_oneil_kunoichi_trainee(),
        mouser_mark_iii(),
        fugitive_droid(),
        technodrome(),
        rocksteady_crash_courser(),
        raphael_ninja_destroyer(),
        madame_null_power_broker(),
        prehistoric_pet(),
        don_and_raph_hard_science(),
        hard_won_jitte(),
        skateboard(),
        bespoke_bo(),
        jennika_bad_apple_big_sister(),
        stockman_mad_fly_entist(),
        bebop_warthog_warrior(),
        zog_triceraton_castaway(),
        dimensional_exile(),
        retro_mutation(),
        uneasy_alliance(),
        improvised_arsenal(),
        quintessential_katana(),
        novel_nunchaku(),
        shredders_armor(),
        action_news_crew(),
        bebop_and_rocksteady(),
        general_traag_heart_of_stone(),
        grounded_for_life(),
        high_flying_ace(),
        ice_cream_kitty(),
        krang_master_mind(),
        leatherhead_swamp_stalker(),
        metalhead(),
        rat_king_verminister(),
        saved_by_the_shell(),
        stomped_by_the_foot(),
        triceraton_commander(),
        baxter_stockman(),
        epf_point_squad(),
        foot_elite(),
        mechanized_ninja_cavalry(),
        primordial_pachyderm(),
        punk_frogs(),
        raphael_tough_turtle(),
        ravenous_robots(),
        rock_soldiers(),
        slash_reptile_rampager(),
        tenderize(),
        frog_butler(),
        groundchuck_and_dirtbag(),
        mona_lisa_science_geek(),
        omni_cheese_pizza(),
        purple_dragon_punks(),
        transdimensional_bovine(),
        turtle_lair(),
        weather_maker(),
        krang_utrom_warlord(),
        null_group_biological_assets(),
        turtle_power(),
        mind_transfer_protocol(),
        pain_101(),
        bot_bashing_time(),
        cowabunga(),
        henchbots(),
        tunnel_rats(),
        nobody(),
        ragamuffin_raptor(),
        mouser_attack(),
        lessons_from_life(),
        sally_pride_lioness_leader(),
        featherbrained_filcher(),
        shredders_revenge(),
        south_wind_avatar(),
        north_wind_avatar(),
        turtles_forever(),
        mouser_foundry(),
        sewer_veillance_cam(),
        manhole_missile(),
        tainted_treats(),
        paramecia_coloniex(),
        courier_of_comestibles(),
        everything_pizza(),
        go_ninja_go(),
        casey_jones_jury_rig_justiciar(),
        casey_jones_vigilante(),
        old_hob_alleycat_blues(),
        don_and_leo_problem_solvers(),
        broadcast_takeover(),
        lita_little_orphan_amphibian(),
        northampton_farm(),
        turtles_in_time(),
        kitsune_dragons_daughter(),
        koya_death_from_above(),
        chrome_dome(),
    ]
}

fn michelangelo_game_master() -> CardDefinition {
    let text_box = "Disappear — At the beginning of your end step, if a permanent left the battlefield under your control this turn, put a +1/+1 counter on Michelangelo.";
    legendary(creature_card(
        "tmt.michelangelo_game_master",
        "2e914c3d-2eed-48bf-af9a-a8998fd5111d",
        "Michelangelo, Game Master",
        "{2}{G}",
        &["Mutant", "Ninja", "Turtle"],
        (3, 3),
        text_box,
        PrintedCharacteristics {
            abilities: vec![disappear_end_step(vec![Effect::put_counters(
                ObjectSelector::This,
                CounterKind::PlusOnePlusOne,
                1,
            )])],
            ..Default::default()
        },
    ))
}

/// A spell with Sneak: `sneak` is its alternative cost (CR 702.190a).
fn technique(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    sneak: &str,
    card_type: CardType,
    rules: &str,
    spell_effects: Vec<Effect>,
) -> CardDefinition {
    let rules = format!(
        "Sneak {sneak} (You may cast this spell for {sneak} if you also return an unblocked attacker you control to hand during the declare blockers step.)\n{rules}"
    );
    let mut spell = spell_card(
        key,
        scryfall_id,
        name,
        cost,
        card_type,
        &rules,
        spell_effects,
    );
    spell
        .printed
        .additional_costs
        .push(AdditionalCost::Sneak(ManaCost::parse(sneak)));
    spell
}

fn foot_ninjas() -> CardDefinition {
    CardDefinition {
        key: "tmt.foot_ninjas",
        scryfall_id: "abb1ab9c-b067-4b75-8e5b-a893b7948df1",
        printed: PrintedCharacteristics {
            name: "Foot Ninjas".into(),
            mana_cost: Some(ManaCost::parse("{4}{W/B}{W/B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Ninja".into()],
            power: Some(5),
            toughness: Some(5),
            additional_costs: vec![AdditionalCost::Sneak(ManaCost::parse("{3}{W/B}"))],
            abilities: vec![Ability::enters(vec![Effect::gain_life(3)])],
            text_box: "Sneak {3}{W/B} (You may cast this spell for {3}{W/B} if you also return an unblocked attacker you control to hand during the declare blockers step. It enters tapped and attacking.)\nWhen this creature enters, you gain 3 life.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn donatellos_technique() -> CardDefinition {
    technique(
        "tmt.donatellos_technique",
        "e570082f-8129-44d2-b471-ec7f46a98dbd",
        "Donatello's Technique",
        "{2}{U}",
        "{U}",
        CardType::Sorcery,
        "Draw two cards.",
        vec![Effect::draw_cards(2.into())],
    )
}

fn jennikas_technique() -> CardDefinition {
    technique(
        "tmt.jennikas_technique",
        "df559199-c8b9-455b-aa07-0a042348de96",
        "Jennika's Technique",
        "{2}{R}",
        "{R}",
        CardType::Instant,
        "Jennika's Technique deals 2 damage to each creature.",
        vec![Effect::deal_damage(
            2,
            ObjectSelector::each(ObjectClause::creature()),
        )],
    )
}

fn kitsunes_technique() -> CardDefinition {
    let opponent = TargetSpec::opponent();
    technique(
        "tmt.kitsunes_technique",
        "9ca5327e-df90-483c-875f-73a23781f56d",
        "Kitsune's Technique",
        "{4}{U}{U}",
        "{1}{U}",
        CardType::Instant,
        "Target opponent mills half their library, rounded up.",
        vec![Effect::MillCards {
            count: EffectValue::player(
                PlayerSelector::Target(Box::new(opponent.clone())),
                PlayerQuantity::CardsInLibrary,
            )
            .div_up(2),
            target: Some(opponent),
            player: None,
        }],
    )
}

fn splinters_technique() -> CardDefinition {
    technique(
        "tmt.splinters_technique",
        "fd3a5465-074a-4688-b79b-68e232076581",
        "Splinter's Technique",
        "{3}{B}",
        "{1}{B}",
        CardType::Sorcery,
        "Search your library for a card, put that card into your hand, then shuffle.",
        vec![Effect::search_for_card(ZoneType::Hand)],
    )
}

fn new_generations_technique() -> CardDefinition {
    technique(
        "tmt.new_generations_technique",
        "f1616a07-e4a1-4574-b341-d6b31d76b3c5",
        "New Generation's Technique",
        "{3}{G}",
        "{2}{G}",
        CardType::Sorcery,
        "Search your library for up to two basic land cards, put them onto the battlefield tapped, then shuffle.",
        vec![Effect::search_library(
            CardPredicate::basic_land(),
            2.into(),
            vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
        )],
    )
}

/// A legendary creature with Sneak (CR 702.190a); `rules` is the text after the
/// Sneak reminder and the keyword lines it follows.
fn sneak_creature(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    sneak: &str,
    pronoun: &str,
    subtypes: &[&str],
    pt: (i32, i32),
    rules: &str,
    mut printed: PrintedCharacteristics,
) -> CardDefinition {
    printed
        .additional_costs
        .push(AdditionalCost::Sneak(ManaCost::parse(sneak)));
    let rules = format!(
        "Sneak {sneak} (You may cast this spell for {sneak} if you also return an unblocked attacker you control to hand during the declare blockers step. {pronoun} enters tapped and attacking.)\n{rules}"
    );
    legendary(creature_card(
        key,
        scryfall_id,
        name,
        cost,
        subtypes,
        pt,
        &rules,
        printed,
    ))
}

fn leonardo_big_brother() -> CardDefinition {
    let others = ObjectSelector::each_other_you_control(CardPredicate::creature()).count();
    sneak_creature(
        "tmt.leonardo_big_brother",
        "e802838f-cc8c-4313-8c3b-32a6a7248e64",
        "Leonardo, Big Brother",
        "{2}{W}",
        "{W}",
        "He",
        &["Mutant", "Ninja", "Turtle"],
        (1, 3),
        "Leonardo gets +1/+0 for each other creature you control.",
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                None,
                vec![Modification::ModifyPt {
                    power: others,
                    toughness: 0.into(),
                }],
            )],
            ..Default::default()
        },
    )
}

fn leonardo_cutting_edge() -> CardDefinition {
    sneak_creature(
        "tmt.leonardo_cutting_edge",
        "74c11ee3-19d1-4ad5-a727-1d74c565d6a5",
        "Leonardo, Cutting Edge",
        "{1}{W}",
        "{W}",
        "He",
        &["Mutant", "Ninja", "Turtle"],
        (1, 1),
        "Lifelink\nWhenever you gain life, put a +1/+1 counter on Leonardo.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Lifelink]),
            abilities: vec![Ability::when_you_gain_life(Effect::put_counters(
                ObjectSelector::This,
                CounterKind::PlusOnePlusOne,
                1,
            ))],
            ..Default::default()
        },
    )
}

fn splinter_hamato_yoshi() -> CardDefinition {
    sneak_creature(
        "tmt.splinter_hamato_yoshi",
        "9ea9d072-aa98-405e-a475-26f93cc37e53",
        "Splinter, Hamato Yoshi",
        "{1}{B}",
        "{B}",
        "He",
        &["Mutant", "Ninja", "Rat"],
        (1, 3),
        "Menace (This creature can't be blocked except by two or more creatures.)\nOther Ninjas you control get +1/+1.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            statics: vec![StaticAbility::continuous(
                StaticScope::other_you_control(CardPredicate::subtype("Ninja")),
                None,
                vec![Modification::pump(1, 1)],
            )],
            ..Default::default()
        },
    )
}

fn oroku_saki_shredder_rising() -> CardDefinition {
    sneak_creature(
        "tmt.oroku_saki_shredder_rising",
        "e65ff1f4-a061-4c31-a78e-92af6e7bc56f",
        "Oroku Saki, Shredder Rising",
        "{2}{B}",
        "{1}{B}",
        "He",
        &["Human", "Ninja"],
        (3, 1),
        "Whenever Oroku Saki deals combat damage to a player, you draw a card and lose 1 life.",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::This,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Object,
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
            ..Default::default()
        },
    )
}

fn shredder_unrelenting() -> CardDefinition {
    let grant = || {
        Effect::another_target(
            TargetSpec::permanent_you_control(CardPredicate::creature()),
            |spec| {
                vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(spec),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Deathtouch])),
                )]
            },
        )
    };
    sneak_creature(
        "tmt.shredder_unrelenting",
        "88a48867-5c65-483c-92b0-f70c53ea2a9e",
        "Shredder, Unrelenting",
        "{4}{B}",
        "{3}{B}",
        "He",
        &["Human", "Ninja"],
        (6, 4),
        "Deathtouch\nWhenever Shredder enters or attacks, another target creature you control gains deathtouch until end of turn.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![
                Ability::enters(vec![grant()]),
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    program: vec![grant()].into(),
                },
            ],
            ..Default::default()
        },
    )
}

fn raphael_most_attitude() -> CardDefinition {
    legendary(creature_card(
        "tmt.raphael_most_attitude",
        "88385a87-f931-409f-8a21-250f0866d63d",
        "Raphael, Most Attitude",
        "{3}{R}",
        &["Mutant", "Ninja", "Turtle"],
        (4, 3),
        "Menace (This creature can't be blocked except by two or more creatures.)\nAlliance — Whenever another creature you control enters, you may exile the top card of your library.\nWhenever Raphael attacks, until end of turn, you may play a card exiled with Raphael.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![
                alliance(vec![Effect::choose_one(vec![
                    vec![Effect::exile_linked(
                        ObjectSelector::LibraryTop(Box::new(1.into())),
                        LinkedExile::WithSource,
                    )],
                    vec![],
                ])]),
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    program: vec![Effect::GrantPlay {
                        what: ObjectSelector::ExiledWithSource,
                        until: PlayDuration::ThisTurn,
                        terms: Box::new(PlayTerms {
                            play_lands: true,
                            one_of: true,
                            ..PlayTerms::default()
                        }),
                    }]
                    .into(),
                },
            ],
            ..Default::default()
        },
    ))
}

fn raphael_the_nightwatcher() -> CardDefinition {
    sneak_creature(
        "tmt.raphael_the_nightwatcher",
        "6af50b50-3776-4383-b493-7c5dd732c965",
        "Raphael, the Nightwatcher",
        "{2}{R}{R}",
        "{1}{R}{R}",
        "He",
        &["Mutant", "Ninja", "Turtle"],
        (2, 3),
        "Attacking creatures you control have double strike.",
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::you_control(CardPredicate {
                    attacking: true,
                    ..CardPredicate::creature()
                }),
                None,
                vec![Modification::AddKeywords(Keywords::of(&[
                    Keyword::DoubleStrike,
                ]))],
            )],
            ..Default::default()
        },
    )
}

fn the_last_ronins_technique() -> CardDefinition {
    let token = |tapped_and_attacking| Effect::CreateToken {
        token: "token.ninja_turtle_spirit_1_1_w".into(),
        count: 3.into(),
        tapped_and_attacking,
        tapped: false,
        base_pt: None,
    };
    technique(
        "tmt.the_last_ronins_technique",
        "dfb18239-d373-4795-8598-c82abae2cb62",
        "The Last Ronin's Technique",
        "{3}{W}",
        "{1}{W}",
        CardType::Instant,
        "Create three 1/1 white Ninja Turtle Spirit creature tokens. If this spell's sneak cost was paid, they enter tapped and attacking.",
        vec![Effect::If {
            condition: Condition::Kicked,
            then: vec![token(true)],
            otherwise: vec![token(false)],
        }],
    )
}

fn michelangelos_technique() -> CardDefinition {
    technique(
        "tmt.michelangelos_technique",
        "3a63c06a-7c59-4b72-b916-e5b6ad78c684",
        "Michelangelo's Technique",
        "{4}{G}",
        "{3}{G}",
        CardType::Sorcery,
        "Look at the top eight cards of your library. Put up to two creature cards with total mana value 6 or less from among them onto the battlefield and the rest on the bottom of your library in a random order.",
        vec![Effect::SelectCards {
            from: ObjectSelector::LibraryTop(Box::new(8.into())),
            predicate: CardPredicate::creature(),
            max_mana_value: None,
            max_total_mana_value: Some(Box::new(6.into())),
            slots: Vec::new(),
            min: 0,
            max: 2.into(),
            may: false,
            distinct_names: false,
            random: false,
            effects: vec![
                Effect::put_onto_battlefield(ObjectSelector::Selected, false),
                Effect::put_in_library(ObjectSelector::Unselected, LibraryEnd::BottomRandom),
            ],
            if_declined: vec![Effect::put_in_library(
                ObjectSelector::Unselected,
                LibraryEnd::BottomRandom,
            )],
        }],
    )
}

fn raphaels_technique() -> CardDefinition {
    technique(
        "tmt.raphaels_technique",
        "7ce8b00f-5a4f-4206-8eb3-e79308e91f47",
        "Raphael's Technique",
        "{4}{R}{R}",
        "{2}{R}",
        CardType::Instant,
        "Each player may discard their hand and draw seven cards.",
        vec![Effect::EachPlayerMay {
            effects: vec![
                Effect::DiscardHand {
                    who: PlayerSelector::Accepting,
                },
                Effect::DrawCards {
                    who: PlayerSelector::Accepting,
                    count: 7.into(),
                },
            ],
        }],
    )
}

fn leonardos_technique() -> CardDefinition {
    let spec = TargetSpec::graveyard_card_you_own(CardPredicate {
        max_mana_value: Some(3),
        ..CardPredicate::creature()
    });
    technique(
        "tmt.leonardos_technique",
        "405e4057-e26c-4882-89a9-706868548c37",
        "Leonardo's Technique",
        "{3}{W}",
        "{1}{W}",
        CardType::Sorcery,
        "Return one or two target creature cards each with mana value 3 or less from your graveyard to the battlefield.",
        vec![Effect::TargetClause {
            requirement: TargetRequirement {
                min: 1,
                max: 2,
                ..TargetRequirement::one(spec.clone())
            },
            effects: vec![Effect::put_onto_battlefield(
                ObjectSelector::Target(spec),
                false,
            )],
        }],
    )
}

fn karais_technique() -> CardDefinition {
    let creature = TargetSpec::creature();
    let mode = |power: i32| {
        vec![Effect::TargetClause {
            requirement: TargetRequirement::one(creature.clone()),
            effects: vec![Effect::until_end_of_turn(
                ObjectSelector::Target(creature.clone()),
                Modification::pump(power, power),
            )],
        }]
    };
    technique(
        "tmt.karais_technique",
        "037fe188-3355-4724-b2eb-e2448fc55607",
        "Karai's Technique",
        "{1}{W}{B}",
        "{W}{B}",
        CardType::Sorcery,
        "Choose one or both \u{2014}\n\u{2022} Target creature gets +3/+3 until end of turn.\n\u{2022} Target creature gets -3/-3 until end of turn.",
        vec![Effect::Modal(Modes {
            min: 1,
            up_to: Some(2.into()),
            modes: vec![mode(3), mode(-3)],
            ..Default::default()
        })],
    )
}

fn shredders_technique() -> CardDefinition {
    let spec = TargetSpec::permanent(CardPredicate {
        card_types_any: vec![CardType::Creature, CardType::Enchantment],
        ..Default::default()
    });
    technique(
        "tmt.shredders_technique",
        "99a24349-7d11-421b-a161-c1edbb8f53b1",
        "Shredder's Technique",
        "{2}{B}",
        "{B}",
        CardType::Sorcery,
        "Destroy target creature or enchantment. If an enchantment was destroyed this way, you lose 2 life.",
        vec![Effect::TargetClause {
            requirement: TargetRequirement::one(spec.clone()),
            effects: vec![
                Effect::destroy(ObjectSelector::Target(spec)),
                Effect::If {
                    condition: Condition::AllOf(vec![
                        Condition::Moved,
                        Condition::TargetMatches {
                            whose: Whose::ANY,
                            another: false,
                            predicate: CardPredicate::card_type(CardType::Enchantment),
                        },
                    ]),
                    then: vec![Effect::LoseLife {
                        player: PlayerSelector::You,
                        amount: 2.into(),
                    }],
                    otherwise: vec![],
                },
            ],
        }],
    )
}

fn leonardo_leader_in_blue() -> CardDefinition {
    CardDefinition {
        key: "tmt.leonardo_leader_in_blue",
        scryfall_id: "d6eaae35-d513-43d8-be2d-b97c15e25937",
        printed: PrintedCharacteristics {
            name: "Leonardo, Leader in Blue".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Mutant".into(), "Ninja".into(), "Turtle".into()],
            power: Some(2),
            toughness: Some(1),
            additional_costs: vec![AdditionalCost::Sneak(ManaCost::parse("{3}{W}{W}"))],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: Per::Object,
                },
                intervening_if: Some(Condition::Kicked),
                program: vec![Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate::creature()),
                    Modification::pump(2, 0),
                )]
                .into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{W}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike])),
                )],
                ..Default::default()
            }],
            text_box: "Sneak {3}{W}{W} (You may cast this spell for {3}{W}{W} if you also return an unblocked attacker you control to hand during the declare blockers step. He enters tapped and attacking.)\nWhen Leonardo enters, if his sneak cost was paid, creatures you control get +2/+0 until end of turn.\n{1}{W}: Leonardo gains first strike until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn turncoat_kunoichi() -> CardDefinition {
    let spec = TargetSpec::creature_opponent_controls();
    CardDefinition {
        key: "tmt.turncoat_kunoichi",
        scryfall_id: "3ae61336-a4ee-40cd-9a18-392d96b873a4",
        printed: PrintedCharacteristics {
            name: "Turncoat Kunoichi".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Mutant".into(), "Ninja".into(), "Fox".into()],
            power: Some(3),
            toughness: Some(2),
            additional_costs: vec![AdditionalCost::Sneak(ManaCost::parse("{2}{W}{B}"))],
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::one(spec.clone()),
                effects: vec![Effect::If {
                    condition: Condition::Kicked,
                    then: vec![Effect::exile(ObjectSelector::Target(spec.clone()))],
                    otherwise: vec![Effect::exile_linked(
                        ObjectSelector::Target(spec),
                        LinkedExile::UntilSourceLeaves,
                    )],
                }],
            }])],
            text_box: "Sneak {2}{W}{B} (You may cast this spell for {2}{W}{B} if you also return an unblocked attacker you control to hand during the declare blockers step. It enters tapped and attacking.)\nWhen this creature enters, choose target creature an opponent controls. Exile that creature until this creature leaves the battlefield. If this creature's sneak cost was paid, instead exile the chosen creature.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn combat_damage_to_player(program: Vec<Effect>) -> Ability {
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

fn karai_future_of_the_foot() -> CardDefinition {
    let spec = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    sneak_creature(
        "tmt.karai_future_of_the_foot",
        "0dded2d4-1640-4431-809e-403b51b27db6",
        "Karai, Future of the Foot",
        "{1}{W}{B}",
        "{2}{W}{B}",
        "She",
        &["Human", "Ninja"],
        (3, 3),
        "Whenever Karai deals combat damage to a player, return target creature card from your graveyard to your hand. If her sneak cost was paid this turn, instead return that card to the battlefield.",
        PrintedCharacteristics {
            abilities: vec![combat_damage_to_player(vec![Effect::TargetClause {
                requirement: TargetRequirement::one(spec.clone()),
                effects: vec![Effect::If {
                    condition: Condition::AllOf(vec![
                        Condition::Kicked,
                        Condition::SourceMatches(CardPredicate {
                            entered_this_turn: true,
                            ..Default::default()
                        }),
                    ]),
                    then: vec![Effect::put_onto_battlefield(
                        ObjectSelector::Target(spec.clone()),
                        false,
                    )],
                    otherwise: vec![Effect::return_to_hand(ObjectSelector::Target(spec))],
                }],
            }])],
            ..Default::default()
        },
    )
}

fn donatello_gadget_master() -> CardDefinition {
    let spec = TargetSpec::permanent_you_control(CardPredicate::card_type(CardType::Artifact));
    sneak_creature(
        "tmt.donatello_gadget_master",
        "8b5dd830-dab8-4628-845f-3d17973f9ffa",
        "Donatello, Gadget Master",
        "{2}{U}",
        "{1}{U}",
        "He",
        &["Mutant", "Ninja", "Turtle"],
        (3, 2),
        "Whenever Donatello deals combat damage to a player, create a token that's a copy of target artifact you control.",
        PrintedCharacteristics {
            abilities: vec![combat_damage_to_player(vec![Effect::TargetClause {
                requirement: TargetRequirement::one(spec.clone()),
                effects: vec![Effect::create_token_copies(
                    ObjectSelector::Target(spec),
                    1,
                )],
            }])],
            ..Default::default()
        },
    )
}

fn michelangelo_improviser() -> CardDefinition {
    sneak_creature(
        "tmt.michelangelo_improviser",
        "955848c0-5092-4e13-97c9-5978d44d5586",
        "Michelangelo, Improviser",
        "{3}{G}",
        "{2}{G}{G}",
        "He",
        &["Mutant", "Ninja", "Turtle"],
        (4, 4),
        "Whenever Michelangelo deals combat damage to a player, you may put a creature card and/or a land card from your hand onto the battlefield.",
        PrintedCharacteristics {
            abilities: vec![combat_damage_to_player(vec![Effect::SelectCards {
                from: ObjectSelector::Zone(ZoneType::Hand),
                predicate: CardPredicate::default(),
                max_mana_value: None,
                max_total_mana_value: None,
                slots: vec![CardPredicate::creature(), CardPredicate::land()],
                min: 0,
                max: 2.into(),
                may: false,
                distinct_names: false,
                random: false,
                effects: vec![Effect::put_onto_battlefield(ObjectSelector::Selected, false)],
                if_declined: Vec::new(),
            }])],
            ..Default::default()
        },
    )
}

fn shark_shredder_killer_clone() -> CardDefinition {
    sneak_creature(
        "tmt.shark_shredder_killer_clone",
        "8f946b3d-7d2a-4210-a909-d16078757e3b",
        "Shark Shredder, Killer Clone",
        "{2}{B}{B}",
        "{3}{B}{B}",
        "It",
        &["Shark", "Octopus", "Ninja"],
        (4, 4),
        "First strike\nWhenever Shark Shredder deals combat damage to a player, put up to one target creature card from that player's graveyard onto the battlefield under your control. It enters tapped and attacking that player.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::FirstStrike]),
            abilities: vec![combat_damage_to_player(vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(
                    1,
                    TargetSpec::graveyard_card_opponent_owns(CardPredicate::creature()),
                ),
                effects: vec![{
                    let mut enter =
                        Effect::put_onto_battlefield(ObjectSelector::ClauseTarget(0), true);
                    if let Effect::Move {
                        attacking,
                        attacking_player,
                        ..
                    } = &mut enter
                    {
                        *attacking = true;
                        *attacking_player = Some(PlayerSelector::TriggeringPlayer);
                    }
                    enter
                }],
            }])],
            ..Default::default()
        },
    )
}

fn leonardo_sewer_samurai() -> CardDefinition {
    let small = CardPredicate {
        any_of: vec![
            CardPredicate {
                max_power: Some(1),
                ..CardPredicate::default()
            },
            CardPredicate {
                max_toughness: Some(1),
                ..CardPredicate::default()
            },
        ],
        ..CardPredicate::creature()
    };
    sneak_creature(
        "tmt.leonardo_sewer_samurai",
        "0e3a0a26-c163-4f31-bed8-1be52a35feea",
        "Leonardo, Sewer Samurai",
        "{3}{W}",
        "{2}{W}{W}",
        "He",
        &["Mutant", "Ninja", "Turtle", "Samurai"],
        (3, 3),
        "Double strike\nDuring your turn, you may cast creature spells with power or toughness 1 or less from your graveyard. If you cast a spell this way, that creature enters with a finality counter on it. (If a creature with a finality counter on it would die, exile it instead.)",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::DoubleStrike]),
            statics: vec![StaticAbility::PlayPermission(Arc::new(StaticPlay::new(
                PlayScope::Zone {
                    zone: ZoneType::Graveyard,
                    owner: Actor::You,
                },
                PlayTerms {
                    predicate: small,
                    own_turn_only: true,
                    enters_with: Some(CounterKind::Finality),
                    ..PlayTerms::default()
                },
            )))],
            ..Default::default()
        },
    )
}

fn dark_leo_and_shredder() -> CardDefinition {
    let ninjas = CardPredicate::subtype("Ninja");
    let damaged = PlayerSelector::TriggeringPlayer;
    CardDefinition {
        key: "tmt.dark_leo_and_shredder",
        scryfall_id: "bab93474-2f98-49a1-874f-b794bf81bd0c",
        printed: PrintedCharacteristics {
            name: "Dark Leo & Shredder".into(),
            mana_cost: Some(ManaCost::parse("{W}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Mutant".into(), "Ninja".into(), "Turtle".into(), "Human".into()],
            power: Some(1),
            toughness: Some(3),
            additional_costs: vec![AdditionalCost::Sneak(ManaCost::parse("{W}{B}"))],
            statics: vec![StaticAbility::continuous(
                StaticScope::you_control(CardPredicate {
                    attacking: true,
                    ..ninjas.clone()
                }),
                None,
                vec![Modification::AddKeywords(Keywords::of(&[Keyword::Deathtouch]))],
            )],
            abilities: vec![combat_damage_to_player(vec![
                Effect::create_tokens("token.ninja_1_1_b", 1),
                Effect::If {
                    condition: Condition::compare(
                        ObjectSelector::each_you_control(ninjas).count(),
                        CompareOp::Ge,
                        5,
                    ),
                    then: vec![Effect::LoseLife {
                        player: damaged.clone(),
                        amount: EffectValue::player(damaged, PlayerQuantity::LifeTotal).div_up(2),
                    }],
                    otherwise: vec![],
                },
            ])],
            text_box: "Sneak {W}{B}\nAttacking Ninjas you control have deathtouch.\nWhenever Dark Leo & Shredder deal combat damage to a player, create a 1/1 black Ninja creature token. Then if you control five or more Ninjas, that player loses half their life, rounded up.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// A creature card with `rules` as its text box.
fn creature_card(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    subtypes: &[&str],
    pt: (i32, i32),
    rules: &str,
    mut printed: PrintedCharacteristics,
) -> CardDefinition {
    printed.name = name.into();
    printed.mana_cost = Some(ManaCost::parse(cost));
    printed.types = CardTypes::new([CardType::Creature]);
    printed.subtypes = subtypes.iter().map(|s| s.to_string()).collect();
    printed.power = Some(pt.0);
    printed.toughness = Some(pt.1);
    printed.text_box = rules.into();
    CardDefinition {
        key,
        scryfall_id,
        printed,
        ..Default::default()
    }
}

/// Disappear (an ability word): "if a permanent left the battlefield under
/// your control this turn", checked on trigger and on resolution (CR 603.4).
fn disappear() -> Condition {
    Condition::PermanentLeftThisTurn {
        who: Actor::You,
        nonland: false,
    }
}

fn disappear_end_step(effects: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
        intervening_if: Some(disappear()),
        program: effects.into(),
    }
}

fn foot_mystic() -> CardDefinition {
    creature_card(
        "tmt.foot_mystic",
        "61e40a18-6cc8-436d-826b-1cf8cd037df3",
        "Foot Mystic",
        "{3}{B}",
        &["Human", "Ninja", "Warlock"],
        (2, 4),
        "Lifelink\nDisappear — When this creature enters, if a permanent left the battlefield under your control this turn, create a 1/1 black Ninja creature token.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Lifelink]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: Per::Object,
                },
                intervening_if: Some(disappear()),
                program: vec![Effect::create_tokens("token.ninja_1_1_b", 1)].into(),
            }],
            ..Default::default()
        },
    )
}

fn insectoid_exterminator() -> CardDefinition {
    creature_card(
        "tmt.insectoid_exterminator",
        "ff26f7ff-7f70-4204-9b48-de9e21dc89ec",
        "Insectoid Exterminator",
        "{2}{B}",
        &["Insect", "Mutant"],
        (2, 2),
        "Flying\nDisappear — At the beginning of your end step, if a permanent left the battlefield under your control this turn, scry 1.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![disappear_end_step(vec![Effect::Scry { count: 1 }])],
            ..Default::default()
        },
    )
}

fn lord_dregg_insect_invader() -> CardDefinition {
    let mut card = creature_card(
        "tmt.lord_dregg_insect_invader",
        "8d1a9c8a-d0b6-4d83-a168-8078de4b14c7",
        "Lord Dregg, Insect Invader",
        "{3}{B}",
        &["Insect", "Warrior"],
        (3, 2),
        "Flying\nDisappear — At the beginning of your end step, if a permanent left the battlefield under your control this turn, create a 1/1 black Insect Warrior creature token with flying.\n{3}{G}, Sacrifice a token: Draw a card.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![disappear_end_step(vec![Effect::create_tokens(
                "token.insect_warrior_1_1_b_flying",
                1,
            )])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{G}"),
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    count: 1,
                    predicate: CardPredicate::token(),
                    another: false,
                    attached_to_source: false,
                })],
                effects: vec![Effect::draw_cards(1.into())],
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    card.printed.supertypes = vec!["Legendary".into()];
    card
}

fn west_wind_avatar() -> CardDefinition {
    let token_or_land = CardPredicate {
        any_of: vec![
            CardPredicate::token(),
            CardPredicate::card_type(CardType::Land),
        ],
        ..Default::default()
    };
    let may_sacrifice_for_life = vec![
        Effect::may_sacrifice(token_or_land, false),
        Effect::if_you_do(vec![Effect::gain_life(3)]),
    ];
    creature_card(
        "tmt.west_wind_avatar",
        "f4b8f7e6-9bff-430b-b2f5-4308d57d1194",
        "West Wind Avatar",
        "{5}{G}{G}",
        &["Cat", "Spirit", "Avatar"],
        (7, 7),
        "Trample\nWhenever this creature enters or attacks, you may sacrifice a token or a land. If you do, you gain 3 life.\nDisappear — At the beginning of your end step, if a permanent left the battlefield under your control this turn, draw a card.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::AnyOf(vec![
                        TriggerCondition::EntersTheBattlefield {
                            subject: TriggerSubject::This,
                            per: Per::Object,
                        },
                        TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    ]),
                    intervening_if: None,
                    program: may_sacrifice_for_life.into(),
                },
                disappear_end_step(vec![Effect::draw_cards(1.into())]),
            ],
            ..Default::default()
        },
    )
}

fn putrid_pals() -> CardDefinition {
    creature_card(
        "tmt.putrid_pals",
        "42cdb88d-675a-43bb-b85c-51c4cc526315",
        "Putrid Pals",
        "{2}{B/G}{B/G}",
        &["Human", "Ooze", "Mutant"],
        (3, 3),
        "Deathtouch\nDisappear — This creature enters with two +1/+1 counters on it if a permanent left the battlefield under your control this turn.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                on: EntryScope::This,
                kind: CounterKind::PlusOnePlusOne,
                count: 2.into(),
                condition: Some(disappear()),
            }],
            ..Default::default()
        },
    )
}

fn create_mutagen() -> Effect {
    Effect::create_tokens("token.mutagen", 1)
}

fn crustacean_commando() -> CardDefinition {
    creature_card(
        "tmt.crustacean_commando",
        "9528cc07-df4b-417f-ad65-c2fae6fc2d49",
        "Crustacean Commando",
        "{1}{U}",
        &["Crab", "Mutant", "Soldier"],
        (0, 3),
        "When this creature enters, create a Mutagen token. (It's an artifact with \"{1}, {T}, Sacrifice this token: Put a +1/+1 counter on target creature. Activate only as a sorcery.\")",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![create_mutagen()])],
            ..Default::default()
        },
    )
}

fn slithering_cryptid() -> CardDefinition {
    creature_card(
        "tmt.slithering_cryptid",
        "6d35cb39-8832-4cf1-be73-8de49fbea529",
        "Slithering Cryptid",
        "{2}{G/U}",
        &["Fish", "Mutant"],
        (2, 3),
        "When this creature enters, create a Mutagen token. (It's an artifact with \"{1}, {T}, Sacrifice this token: Put a +1/+1 counter on target creature. Activate only as a sorcery.\")",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![create_mutagen()])],
            ..Default::default()
        },
    )
}

fn zoo_escapees() -> CardDefinition {
    creature_card(
        "tmt.zoo_escapees",
        "f57ba8ff-2f8c-4ca1-9b13-42a7cc213e99",
        "Zoo Escapees",
        "{1}{G}",
        &["Boar", "Rhino"],
        (2, 2),
        "When this creature leaves the battlefield, create a Mutagen token. (It's an artifact with \"{1}, {T}, Sacrifice this token: Put a +1/+1 counter on target creature. Activate only as a sorcery.\")",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::LeavesTheBattlefield {
                    subject: TriggerSubject::This,
                    to: None,
                },
                intervening_if: None,
                program: vec![create_mutagen()].into(),
            }],
            ..Default::default()
        },
    )
}

fn genghis_frog() -> CardDefinition {
    let mut card = creature_card(
        "tmt.genghis_frog",
        "7df26085-eedb-4bdd-a60a-aabfbe9c3157",
        "Genghis Frog",
        "{G}{U}",
        &["Frog", "Mutant", "Rogue"],
        (1, 3),
        "Trample\nWhenever Genghis Frog or another Mutant you control enters, create a Mutagen token. (It's an artifact with \"{1}, {T}, Sacrifice this token: Put a +1/+1 counter on target creature. Activate only as a sorcery.\")",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::subtype("Mutant")),
                vec![create_mutagen()],
            )],
            ..Default::default()
        },
    );
    card.printed.supertypes = vec!["Legendary".into()];
    card
}

fn spell_card(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    card_type: CardType,
    rules: &str,
    spell_effects: Vec<Effect>,
) -> CardDefinition {
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            mana_cost: Some(ManaCost::parse(cost)),
            types: CardTypes::new([card_type]),
            spell_effects,
            text_box: rules.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ooze_spill() -> CardDefinition {
    spell_card(
        "tmt.ooze_spill",
        "beef76b7-856e-48ab-bc73-e4f456c3a100",
        "Ooze Spill",
        "{1}{U}{U}",
        CardType::Instant,
        "Counter target spell. Create a Mutagen token. (It's an artifact with \"{1}, {T}, Sacrifice this token: Put a +1/+1 counter on target creature. Activate only as a sorcery.\")",
        vec![
            Effect::Counter {
                what: ObjectSelector::Target(TargetSpec::spell()),
                exile_if: None,
            },
            create_mutagen(),
        ],
    )
}

fn return_to_the_sewers() -> CardDefinition {
    spell_card(
        "tmt.return_to_the_sewers",
        "52e99505-17dc-4051-99f6-e23559fc6c95",
        "Return to the Sewers",
        "{3}{U}",
        CardType::Instant,
        "Target creature's owner puts it on their choice of the top or bottom of their library. You create a Mutagen token. (It's an artifact with \"{1}, {T}, Sacrifice this token: Put a +1/+1 counter on target creature. Activate only as a sorcery.\")",
        vec![
            Effect::OwnerPutsIntoLibrary {
                if_top: Vec::new(),
                target: TargetSpec::creature(),
                top: true,
            },
            create_mutagen(),
        ],
    )
}

fn mutant_chain_reaction() -> CardDefinition {
    let target = TargetSpec::permanent(CardPredicate {
        any_of: vec![
            CardPredicate::card_type(CardType::Artifact),
            CardPredicate::card_type(CardType::Enchantment),
            CardPredicate {
                keyword: Some(Keyword::Flying),
                ..CardPredicate::creature()
            },
        ],
        ..Default::default()
    });
    spell_card(
        "tmt.mutant_chain_reaction",
        "8763e0ee-a48e-424f-8bce-132582d5944b",
        "Mutant Chain Reaction",
        "{2}{G}",
        CardType::Sorcery,
        "Destroy up to one target artifact, enchantment, or creature with flying. Create a Mutagen token. (It's an artifact with \"{1}, {T}, Sacrifice this token: Put a +1/+1 counter on target creature. Activate only as a sorcery.\")",
        vec![
            Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, target.clone()),
                effects: vec![Effect::destroy(ObjectSelector::Target(target))],
            },
            create_mutagen(),
        ],
    )
}

fn ray_fillet_man_ray() -> CardDefinition {
    let mut card = creature_card(
        "tmt.ray_fillet_man_ray",
        "14e0892c-a556-43c3-974f-6be44188da2e",
        "Ray Fillet, Man Ray",
        "{3}{U}",
        &["Fish", "Mutant"],
        (3, 3),
        "Flying\nWhen Ray Fillet enters, create a Mutagen token. (It's an artifact with \"{1}, {T}, Sacrifice this token: Put a +1/+1 counter on target creature. Activate only as a sorcery.\")\n{2}, Remove a +1/+1 counter from a creature you control: Draw a card.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![create_mutagen()])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![PaymentCost::RemoveCounters {
                    from: ObjectSelector::each_you_control(CardPredicate::creature()),
                    kind: Some(CounterKind::PlusOnePlusOne),
                    count: 1,
                }],
                effects: vec![Effect::draw_cards(1.into())],
                ..Default::default()
            }],
            ..Default::default()
        },
    );
    card.printed.supertypes = vec!["Legendary".into()];
    card
}

/// "{cost}: Level `level`" (CR 716.2a): sorcery-speed, only from the previous level.
fn class_level_up(cost: &str, level: u8) -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse(cost),
        restrictions: ActivationRestrictions {
            sorcery_timing: true,
            condition: Some(Condition::SourceClassLevel(level - 1)),
            ..Default::default()
        },
        effects: vec![Effect::SetClassLevel(level)],
        ..Default::default()
    }
}

/// A triggered level ability's condition: it functions once the Class
/// reaches `level` (CR 716.2b).
fn at_class_level(level: u8, condition: TriggerCondition) -> TriggerCondition {
    TriggerCondition::ActiveIf {
        active_if: Condition::SourceClassLevelAtLeast(level),
        condition: Box::new(condition),
    }
}

fn legendary(mut card: CardDefinition) -> CardDefinition {
    card.printed.supertypes = vec!["Legendary".into()];
    card
}

fn michelangelo_mutant_bff() -> CardDefinition {
    legendary(creature_card(
        "tmt.michelangelo_mutant_bff",
        "02f7281f-b50c-4a1c-a2fc-3caeb6ab7d41",
        "Michelangelo, Mutant BFF",
        "{2}{G}{G}",
        &["Mutant", "Ninja", "Turtle"],
        (4, 4),
        "Each creature you control with a counter on it can't be blocked by more than one creature.\nWhenever Michelangelo enters or attacks, create a Mutagen token. (It's an artifact with \"{1}, {T}, Sacrifice this token: Put a +1/+1 counter on target creature. Activate only as a sorcery.\")",
        PrintedCharacteristics {
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::you_control(
                    CardPredicate::creature().and_not(CardPredicate {
                        no_counters: true,
                        ..Default::default()
                    }),
                ),
                kind: Restriction::CantBeBlockedByMoreThanOne,
                unless: None,
            })],
            abilities: vec![
                Ability::enters(vec![create_mutagen()]),
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    program: vec![create_mutagen()].into(),
                },
            ],
            ..Default::default()
        },
    ))
}

fn michelangelo_weirdness_to_11() -> CardDefinition {
    legendary(creature_card(
        "tmt.michelangelo_weirdness_to_11",
        "18477047-218d-4b2a-a086-37431b6a3025",
        "Michelangelo, Weirdness to 11",
        "{1}{G}",
        &["Mutant", "Ninja", "Turtle"],
        (1, 1),
        "When Michelangelo enters, create a Mutagen token. (It's an artifact with \"{1}, {T}, Sacrifice this token: Put a +1/+1 counter on target creature. Activate only as a sorcery.\")\nIf one or more +1/+1 counters would be put on a creature you control, that many plus one +1/+1 counters are put on it instead.",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![create_mutagen()])],
            replacement_effects: vec![ReplacementEffect::ModifyCounters {
                effects_only: false,
                kind: Some(CounterKind::PlusOnePlusOne),
                predicate: CardPredicate::creature(),
                multiplier: 1,
                additional: 1,
                who: Actor::You,
            }],
            ..Default::default()
        },
    ))
}

fn mutagen_man_living_ooze() -> CardDefinition {
    legendary(creature_card(
        "tmt.mutagen_man_living_ooze",
        "9f9085f0-3702-462c-8c81-b4576236792d",
        "Mutagen Man, Living Ooze",
        "{X}{G}{G}",
        &["Ooze", "Mutant"],
        (2, 3),
        "Trample\nActivated abilities of artifact tokens you control cost {1} less to activate.\nWhen Mutagen Man enters, create X Mutagen tokens. (They're artifacts with \"{1}, {T}, Sacrifice this token: Put a +1/+1 counter on target creature. Activate only as a sorcery.\")",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            statics: vec![CostModification::reduce(
                CostSubject::activated(CardPredicate {
                    token: true,
                    ..CardPredicate::card_type(CardType::Artifact)
                }),
                ManaCost::parse("{1}"),
            )
            .into()],
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.mutagen",
                EffectValue::X,
            )])],
            ..Default::default()
        },
    ))
}

fn the_ooze() -> CardDefinition {
    let counted = CardPredicate {
        with_counter: Some(CounterKind::PlusOnePlusOne),
        ..CardPredicate::creature()
    };
    let mut card = spell_card(
        "tmt.the_ooze",
        "1f9bd4da-4626-40ba-95f4-14e3de36f989",
        "The Ooze",
        "{2}",
        CardType::Artifact,
        "Whenever a creature you control with a +1/+1 counter on it leaves the battlefield, create a Mutagen token for each +1/+1 counter on it. (A Mutagen token is an artifact with \"{1}, {T}, Sacrifice this token: Put a +1/+1 counter on target creature. Activate only as a sorcery.\")\n{T}: Exile target card from a graveyard. Create a Mutagen token.",
        Vec::new(),
    );
    card.printed.abilities = vec![Ability::Triggered {
        condition: TriggerCondition::LeavesTheBattlefield {
            subject: TriggerSubject::you_control(counted),
            to: None,
        },
        intervening_if: None,
        program: vec![Effect::create_tokens(
            "token.mutagen",
            EffectValue::Property {
                of: Box::new(ObjectSelector::Triggering),
                property: ObjectProperty::Counters(CounterKind::PlusOnePlusOne),
                aggregate: Aggregate::Sum,
            },
        )]
        .into(),
    }];
    card.printed.activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![
            Effect::exile(ObjectSelector::Target(TargetSpec::graveyard_card(
                CardPredicate::default(),
            ))),
            create_mutagen(),
        ],
        ..Default::default()
    }];
    legendary(card)
}

fn dimension_x() -> CardDefinition {
    gain_land(
        "tmt.dimension_x",
        "1c244fc2-70f0-4149-b0d2-d49fc6bac2b0",
        "Dimension X",
        ["R", "W"],
    )
}

fn foot_headquarters() -> CardDefinition {
    gain_land(
        "tmt.foot_headquarters",
        "45e68113-3f05-4547-947d-4cb9ebfa73c7",
        "Foot Headquarters",
        ["W", "B"],
    )
}

fn illegitimate_business() -> CardDefinition {
    gain_land(
        "tmt.illegitimate_business",
        "71597acf-1ce6-46a8-b6c0-88755c8a377c",
        "Illegitimate Business",
        ["B", "G"],
    )
}

fn mutant_town() -> CardDefinition {
    gain_land(
        "tmt.mutant_town",
        "c6eac43d-08b6-45a4-803b-10a321a241d7",
        "Mutant Town",
        ["G", "U"],
    )
}

fn tcri_building() -> CardDefinition {
    gain_land(
        "tmt.tcri_building",
        "8817a1d6-ef39-4e7c-8277-74aea012803b",
        "TCRI Building",
        ["U", "R"],
    )
}

/// A Food artifact whose enter trigger is `enters` (the Food ability is
/// shared with the Food token).
fn pizza(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    flash: bool,
    rules: &str,
    enters: Vec<Effect>,
) -> CardDefinition {
    let mut card = spell_card(
        key,
        scryfall_id,
        name,
        cost,
        CardType::Artifact,
        &format!("{rules}\n{{2}}, {{T}}, Sacrifice this artifact: You gain 3 life."),
        Vec::new(),
    );
    card.printed.subtypes = vec!["Food".into()];
    if flash {
        card.printed.keywords = Keywords::of(&[Keyword::Flash]);
    }
    card.printed.abilities = vec![Ability::enters(enters)];
    card.printed.activated_abilities = vec![food_ability()];
    card
}

fn anchovy_and_banana_pizza() -> CardDefinition {
    let spec = TargetSpec::creature();
    pizza(
        "tmt.anchovy_and_banana_pizza",
        "44443ad2-ef8c-4106-ba1b-ee3fb6fd8b17",
        "Anchovy & Banana Pizza",
        "{2}{B}{B}",
        false,
        "When this artifact enters, destroy target creature.",
        vec![Effect::TargetClause {
            requirement: TargetRequirement::one(spec.clone()),
            effects: vec![Effect::destroy(ObjectSelector::Target(spec))],
        }],
    )
}

fn spicy_oatmeal_pizza() -> CardDefinition {
    let spec = TargetSpec::any_target();
    pizza(
        "tmt.spicy_oatmeal_pizza",
        "c4aeb45b-13ed-43ad-a366-7be10dec6222",
        "Spicy Oatmeal Pizza",
        "{2}{R}",
        false,
        "When this artifact enters, it deals 4 damage to any target and 3 damage to you.",
        vec![Effect::TargetClause {
            requirement: TargetRequirement::one(spec.clone()),
            effects: vec![
                Effect::deal_damage(4, ObjectSelector::Target(spec)),
                Effect::DealDamageToPlayer {
                    by: None,
                    player: PlayerSelector::You,
                    amount: 3.into(),
                },
            ],
        }],
    )
}

fn guac_and_marshmallow_pizza() -> CardDefinition {
    let spec = TargetSpec::creature();
    let target = ObjectSelector::Target(spec.clone());
    pizza(
        "tmt.guac_and_marshmallow_pizza",
        "a5405de0-16c9-4e5a-8ceb-00508e212f12",
        "Guac & Marshmallow Pizza",
        "{G}",
        true,
        "Flash\nWhen this artifact enters, target creature gets +2/+2 until end of turn. Untap it.",
        vec![Effect::TargetClause {
            requirement: TargetRequirement::one(spec),
            effects: vec![
                Effect::until_end_of_turn(target.clone(), Modification::pump(2, 2)),
                Effect::untap(target),
            ],
        }],
    )
}

/// "Alliance — Whenever another creature you control enters, ..."
fn alliance(effects: Vec<Effect>) -> Ability {
    Ability::when_enters(
        TriggerSubject::another_you_control(CardPredicate::creature()),
        effects,
    )
}

fn alliance_pump_self() -> Ability {
    alliance(vec![Effect::until_end_of_turn(
        ObjectSelector::This,
        Modification::pump(1, 0),
    )])
}

fn agent_bishop_man_in_black() -> CardDefinition {
    let spec = TargetSpec::creature();
    legendary(creature_card(
        "tmt.agent_bishop_man_in_black",
        "9c769202-178c-442a-a9e2-aa08b5ae5c9a",
        "Agent Bishop, Man in Black",
        "{2}{W}",
        &["Human", "Soldier"],
        (1, 2),
        "At the beginning of combat on your turn, put a +1/+1 counter on each of up to two target creatures.",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(2, spec.clone()),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::Target(spec),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                }]
                .into(),
            }],
            ..Default::default()
        },
    ))
}

fn east_wind_avatar() -> CardDefinition {
    creature_card(
        "tmt.east_wind_avatar",
        "c9d5b56c-ad2a-4958-8783-4eceb8733610",
        "East Wind Avatar",
        "{3}{W}",
        &["Bird", "Spirit", "Avatar"],
        (2, 4),
        "Flying, vigilance\nAlliance — Whenever another creature you control enters, this creature gets +1/+0 until end of turn.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            abilities: vec![alliance_pump_self()],
            ..Default::default()
        },
    )
}

fn hamato_guardian_stance() -> CardDefinition {
    let spec = TargetSpec::creature();
    let mut effects = Effect::pump_and_grant_until_end_of_turn(
        ObjectSelector::Target(spec.clone()),
        1,
        3,
        Keyword::Flying,
    );
    effects.push(Effect::Scry { count: 1 });
    spell_card(
        "tmt.hamato_guardian_stance",
        "735b540b-b472-46fa-a232-d444cabf6c4c",
        "Hamato Guardian Stance",
        "{W}",
        CardType::Instant,
        "Target creature gets +1/+3 and gains flying until end of turn. Scry 1. (Look at the top card of your library. You may put that card on the bottom.)",
        vec![Effect::TargetClause {
            requirement: TargetRequirement::one(spec),
            effects,
        }],
    )
}

fn mighty_mutanimals() -> CardDefinition {
    let spec = TargetSpec::creature_you_control();
    creature_card(
        "tmt.mighty_mutanimals",
        "5dd5369c-174c-450b-b776-553866787f8f",
        "Mighty Mutanimals",
        "{2}{W}{W}",
        &["Mutant", "Rebel"],
        (2, 1),
        "When this creature enters, create a 2/2 red Mutant creature token.\nAlliance — Whenever another creature you control enters, put a +1/+1 counter on target creature you control.",
        PrintedCharacteristics {
            abilities: vec![
                Ability::enters(vec![Effect::create_tokens("token.mutant_2_2_r", 1)]),
                alliance(vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(spec.clone()),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::Target(spec),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                }]),
            ],
            ..Default::default()
        },
    )
}

fn buzz_bots() -> CardDefinition {
    let mut card = creature_card(
        "tmt.buzz_bots",
        "7c375190-f81b-4ab1-a1b6-fe432796821f",
        "Buzz Bots",
        "{1}{U}",
        &["Robot", "Insect"],
        (1, 1),
        "Flying, vigilance\nWhen this creature dies, draw a card.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: None,
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            ..Default::default()
        },
    );
    card.printed.types = CardTypes::new([CardType::Artifact, CardType::Creature]);
    card
}

fn donatello_turtle_techie() -> CardDefinition {
    legendary(creature_card(
        "tmt.donatello_turtle_techie",
        "683cfef0-f164-4db8-b83f-79eb804e50ae",
        "Donatello, Turtle Techie",
        "{3}{U}",
        &["Mutant", "Ninja", "Turtle"],
        (3, 4),
        "When Donatello enters, if you control an artifact, draw a card.",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: Per::Object,
                },
                intervening_if: Some(Condition::compare(
                    ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Artifact))
                        .count(),
                    CompareOp::Ge,
                    1,
                )),
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            ..Default::default()
        },
    ))
}

fn donatello_way_with_machines() -> CardDefinition {
    legendary(creature_card(
        "tmt.donatello_way_with_machines",
        "14ff6944-fc47-4c90-b577-cad3a1355165",
        "Donatello, Way with Machines",
        "{2}{U}",
        &["Mutant", "Ninja", "Turtle"],
        (1, 2),
        "Flying\nWhenever an artifact you control enters, put a +1/+1 counter on Donatello.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::card_type(CardType::Artifact)),
                vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            )],
            ..Default::default()
        },
    ))
}

fn utrom_scientists() -> CardDefinition {
    let spec = TargetSpec::creature();
    let target = ObjectSelector::Target(spec.clone());
    let mut card = creature_card(
        "tmt.utrom_scientists",
        "6da89625-5278-49d4-813b-a1a631f114f5",
        "Utrom Scientists",
        "{2}{U}",
        &["Utrom", "Robot", "Scientist"],
        (2, 2),
        "When this creature enters, tap up to one target creature and put a stun counter on it. (If a permanent with a stun counter would become untapped, remove one from it instead.)",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, spec),
                effects: vec![
                    Effect::tap(target.clone()),
                    Effect::put_counters(target, CounterKind::Stun, 1),
                ],
            }])],
            ..Default::default()
        },
    );
    card.printed.types = CardTypes::new([CardType::Artifact, CardType::Creature]);
    card
}

fn armaggon_future_shark() -> CardDefinition {
    let spec = TargetSpec::creature();
    legendary(creature_card(
        "tmt.armaggon_future_shark",
        "00436b30-d342-4c1d-81af-8f305bf53c86",
        "Armaggon, Future Shark",
        "{6}{B}{B}",
        &["Shark", "Horror", "Mutant"],
        (9, 6),
        "Flash\nWhen Armaggon enters, destroy up to three target creatures.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(3, spec.clone()),
                effects: vec![Effect::destroy(ObjectSelector::Target(spec))],
            }])],
            ..Default::default()
        },
    ))
}

fn death_in_the_family() -> CardDefinition {
    let spec = TargetSpec::permanent(CardPredicate {
        max_mana_value: Some(3),
        ..CardPredicate::creature()
    });
    spell_card(
        "tmt.death_in_the_family",
        "2e4f2148-d398-4f3d-9c59-81c87b6a4588",
        "Death in the Family",
        "{1}{B}",
        CardType::Instant,
        "Exile target creature with mana value 3 or less.",
        vec![Effect::TargetClause {
            requirement: TargetRequirement::one(spec.clone()),
            effects: vec![Effect::exile(ObjectSelector::Target(spec))],
        }],
    )
}

fn dream_beavers() -> CardDefinition {
    creature_card(
        "tmt.dream_beavers",
        "600e3bc1-9777-4057-a11e-4f61582636c6",
        "Dream Beavers",
        "{B}",
        &["Beaver", "Nightmare"],
        (1, 1),
        "Flying\nWhen this creature enters, each opponent loses 1 life and you gain 1 life. Scry 1. (Look at the top card of your library. You may put that card on the bottom.)",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![
                Effect::LoseLife {
                    player: PlayerSelector::EachOpponent,
                    amount: 1.into(),
                },
                Effect::gain_life(1),
                Effect::Scry { count: 1 },
            ])],
            ..Default::default()
        },
    )
}

fn squirrelanoids() -> CardDefinition {
    creature_card(
        "tmt.squirrelanoids",
        "be08d2b0-375b-434f-9e6d-060809e0ed34",
        "Squirrelanoids",
        "{B}",
        &["Squirrel", "Mutant"],
        (1, 1),
        "Deathtouch",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            ..Default::default()
        },
    )
}

fn mutant_town_musicians() -> CardDefinition {
    creature_card(
        "tmt.mutant_town_musicians",
        "2dbe9207-06e8-4837-8227-0f960490771b",
        "Mutant Town Musicians",
        "{2}{R}",
        &["Mutant", "Bard", "Performer"],
        (2, 4),
        "Trample\nAlliance — Whenever another creature you control enters, this creature gets +1/+0 until end of turn.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![alliance_pump_self()],
            ..Default::default()
        },
    )
}

fn april_oneil_kunoichi_trainee() -> CardDefinition {
    legendary(creature_card(
        "tmt.april_oneil_kunoichi_trainee",
        "8b1982ea-686b-4acd-b677-47571430efb0",
        "April O'Neil, Kunoichi Trainee",
        "{1}{W}",
        &["Human", "Ninja"],
        (2, 2),
        "When April O'Neil enters, scry 2. (Look at the top two cards of your library, then put any number of them on the bottom and the rest on top in any order.)\nApril O'Neil can't be blocked by creatures with power 3 or greater.",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::Scry { count: 2 }])],
            statics: vec![StaticAbility::BlockRestriction(
                BlockRestriction::CantBeBlockedBy(CardPredicate {
                    min_power: Some(3),
                    ..Default::default()
                }),
            )],
            ..Default::default()
        },
    ))
}

fn artifact_creature(mut card: CardDefinition) -> CardDefinition {
    card.printed.types = CardTypes::new([CardType::Artifact, CardType::Creature]);
    card
}

fn fugitive_droid() -> CardDefinition {
    let aimed = TargetSpec {
        objects: ObjectClause::spell_matching(CardPredicate::default()),
        targets_permanent: Some(Box::new(ObjectClause::any_of(vec![
            ObjectClause::permanent_you_control(CardPredicate::card_type(CardType::Artifact)),
            ObjectClause::permanent_you_control(CardPredicate::creature()),
        ]))),
        ..Default::default()
    };
    artifact_creature(creature_card(
        "tmt.fugitive_droid",
        "50c4e65f-00dc-4fc5-bd5c-8482c2848f4c",
        "Fugitive Droid",
        "{U}",
        &["Robot", "Scientist"],
        (1, 1),
        "This creature can't be blocked if an artifact entered the battlefield under your control this turn.\n{U}, Sacrifice this creature: Counter target spell that targets an artifact or creature you control.",
        PrintedCharacteristics {
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::This,
                kind: Restriction::CantBeBlocked,
                unless: Some(Condition::not(Condition::PermanentEnteredThisTurn(
                    CardPredicate::card_type(CardType::Artifact),
                ))),
            })],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{U}"),
                costs: vec![PaymentCost::source(How::Sacrificed)],
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(aimed.clone()),
                    effects: vec![Effect::Counter {
                        what: ObjectSelector::Target(aimed),
                        exile_if: None,
                    }],
                }],
                ..Default::default()
            }],
            ..Default::default()
        },
    ))
}

fn mouser_mark_iii() -> CardDefinition {
    artifact_creature(creature_card(
        "tmt.mouser_mark_iii",
        "608a13b4-0b94-4be5-ac4b-e939901e8419",
        "Mouser Mark III",
        "{1}{U/R}",
        &["Robot"],
        (2, 3),
        "This creature can't attack unless you control another artifact.",
        PrintedCharacteristics {
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::This,
                kind: Restriction::CantAttack,
                unless: Some(Condition::at_least(
                    ObjectSelector::each_other_you_control(CardPredicate::card_type(
                        CardType::Artifact,
                    ))
                    .count(),
                    1,
                )),
            })],
            ..Default::default()
        },
    ))
}

fn prehistoric_pet() -> CardDefinition {
    creature_card(
        "tmt.prehistoric_pet",
        "148e6acd-a96a-4bea-8cfe-a129cd8d1003",
        "Prehistoric Pet",
        "{W}",
        &["Dinosaur", "Ninja"],
        (1, 2),
        "This creature can't be blocked by creatures with greater power.\n{1}{W}, {T}: Return another target creature you control to its owner's hand. Activate only during your turn.",
        PrintedCharacteristics {
            statics: vec![StaticAbility::BlockRestriction(
                BlockRestriction::CantBeBlockedBy(
                    CardPredicate::default().with_source(SourceRelation::PowerGreaterThanSource),
                ),
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                mana_cost: ManaCost::parse("{1}{W}"),
                restrictions: ActivationRestrictions {
                    own_turn_only: true,
                    ..Default::default()
                },
                effects: vec![Effect::another_target(
                    TargetSpec::permanent_you_control(CardPredicate::creature()),
                    |spec| vec![Effect::return_to_hand(ObjectSelector::Target(spec))],
                )],
                ..Default::default()
            }],
            ..Default::default()
        },
    )
}

fn don_and_raph_hard_science() -> CardDefinition {
    legendary(creature_card(
        "tmt.don_and_raph_hard_science",
        "3a74a878-7fc4-44a6-ac4a-0eb964a56e77",
        "Don & Raph, Hard Science",
        "{1}{U/R}{U/R}",
        &["Mutant", "Ninja", "Turtle"],
        (2, 4),
        "Menace (This creature can't be blocked except by two or more creatures.)\nWhenever Don & Raph attack, the next noncreature spell you cast this turn has affinity for artifacts. (It costs {1} less to cast for each artifact you control.)",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::until_end_of_turn(
                    ObjectSelector::You,
                    Modification::NextSpellCost(Arc::new(CostModification::reduce(
                        CostSubject::spells(CardPredicate::noncreature()),
                        ObjectSelector::each_you_control(CardPredicate::card_type(
                            CardType::Artifact,
                        ))
                        .count(),
                    ))),
                )]
                .into(),
            }],
            ..Default::default()
        },
    ))
}

fn technodrome() -> CardDefinition {
    artifact_creature(creature_card(
        "tmt.technodrome",
        "287f5ab0-b15b-4507-8a24-585f9a9841ad",
        "Technodrome",
        "{2}",
        &["Construct"],
        (3, 3),
        "Reach, trample\nThis creature can't attack or block unless its power is 6 or greater.\n{T}, Sacrifice another artifact: Draw a card. Put a +1/+1 counter on this creature.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Trample]),
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::This,
                kind: Restriction::CantAttackOrBlock,
                unless: Some(Condition::compare(
                    ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
                    CompareOp::Ge,
                    6,
                )),
            })],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::Sacrifice(SacrificeCost {
                        count: 1,
                        predicate: CardPredicate::card_type(CardType::Artifact),
                        another: true,
                        attached_to_source: false,
                    }),
                ],
                effects: vec![
                    Effect::draw_cards(1.into()),
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                ],
                ..Default::default()
            }],
            ..Default::default()
        },
    ))
}

fn landcycling(subtype: &str) -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition::typecycling(ManaCost::parse("{2}"), CardPredicate::subtype(subtype))
}

fn rocksteady_crash_courser() -> CardDefinition {
    let one_blocker = |scope| {
        StaticAbility::Restriction(StaticRestriction {
            scope,
            kind: Restriction::CantBeBlockedByMoreThanOne,
            unless: None,
        })
    };
    legendary(creature_card(
        "tmt.rocksteady_crash_courser",
        "ebbb5756-80fa-406f-8daa-be1f5a6c3c80",
        "Rocksteady, Crash Courser",
        "{4}{G}{G}",
        &["Rhino", "Mutant"],
        (7, 7),
        "Rocksteady can't be blocked by more than one creature.\nBoars you control can't be blocked by more than one creature.\nForestcycling {2} ({2}, Discard this card: Search your library for a Forest card, reveal it, put it into your hand, then shuffle.)",
        PrintedCharacteristics {
            statics: vec![
                one_blocker(StaticScope::This),
                one_blocker(StaticScope::you_control(CardPredicate::subtype("Boar"))),
            ],
            activated_abilities: vec![landcycling("Forest")],
            ..Default::default()
        },
    ))
}

fn raphael_ninja_destroyer() -> CardDefinition {
    legendary(creature_card(
        "tmt.raphael_ninja_destroyer",
        "183c6c8d-3e5c-4a7b-bd5a-cbaa0a781a58",
        "Raphael, Ninja Destroyer",
        "{2}{R}{R}",
        &["Mutant", "Ninja", "Turtle"],
        (4, 4),
        "Raphael must be blocked if able.\nEnrage — Whenever Raphael is dealt damage, add that much {R}. Until end of turn, you don't lose this mana as steps and phases end.",
        PrintedCharacteristics {
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::This,
                kind: Restriction::MustBeBlocked,
                unless: None,
            })],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::IsDealtDamage {
                    subject: TriggerSubject::This,
                    kind: DamageKind::Any,
                },
                intervening_if: None,
                program: vec![Effect::AddMana {
                    mana: Mana::parse("R").with_expiry(ManaExpiry::EndOfTurn),
                    amount: EffectValue::TriggeringAmount,
                    until_end_of_combat: false,
                }]
                .into(),
            }],
            ..Default::default()
        },
    ))
}

fn madame_null_power_broker() -> CardDefinition {
    let power = || ObjectSelector::Triggering.property(ObjectProperty::Power, Aggregate::Sum);
    legendary(creature_card(
        "tmt.madame_null_power_broker",
        "4e712d5c-d6fe-40bb-b8e5-5f50c6ea8d4f",
        "Madame Null, Power Broker",
        "{2}{B}",
        &["Demon", "Advisor"],
        (1, 3),
        "Deathtouch\nWhenever another creature you control enters, you may pay life equal to its power. If you do, put that many +1/+1 counters on it.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(CardPredicate::creature()),
                vec![Effect::OptionalPayment {
                    cost: PaymentCost::LifeValue(Box::new(power())),
                    if_paid: vec![Effect::put_counters(
                        ObjectSelector::Triggering,
                        CounterKind::PlusOnePlusOne,
                        power(),
                    )],
                    if_declined: vec![],
                }],
            )],
            ..Default::default()
        },
    ))
}

/// A noncreature artifact or enchantment card with `rules` as its text box.
fn noncreature_card(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    types: &[CardType],
    subtypes: &[&str],
    rules: &str,
    mut printed: PrintedCharacteristics,
) -> CardDefinition {
    printed.name = name.into();
    printed.mana_cost = Some(ManaCost::parse(cost));
    printed.types = CardTypes::new(types.iter().copied());
    printed.subtypes = subtypes.iter().map(|s| s.to_string()).collect();
    printed.text_box = rules.into();
    CardDefinition {
        key,
        scryfall_id,
        printed,
        ..Default::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn equipment(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    rules: &str,
    mut printed: PrintedCharacteristics,
    equip: ActivatedAbilityDefinition,
) -> CardDefinition {
    printed.activated_abilities.push(equip);
    noncreature_card(
        key,
        scryfall_id,
        name,
        cost,
        &[CardType::Artifact],
        &["Equipment"],
        rules,
        printed,
    )
}

fn equipped_keywords(keywords: &[Keyword]) -> StaticAbility {
    StaticAbility::KeywordGrant(StaticKeywordGrant {
        scope: StaticScope::Attached,
        condition: None,
        keywords: Keywords::of(keywords),
    })
}

fn hard_won_jitte() -> CardDefinition {
    equipment(
        "tmt.hard_won_jitte",
        "5d3dc219-f024-49de-b88d-dc1e9e84184c",
        "Hard-Won Jitte",
        "{1}{R}",
        "Equipped creature has double strike.\nEquip {2} ({2}: Attach to target creature you control. Equip only as a sorcery.)",
        PrintedCharacteristics {
            statics: vec![equipped_keywords(&[Keyword::DoubleStrike])],
            ..Default::default()
        },
        ActivatedAbilityDefinition::equip(ManaCost::parse("{2}")),
    )
}

fn skateboard() -> CardDefinition {
    equipment(
        "tmt.skateboard",
        "deadb6d8-3eea-4261-a07c-8536df89e85c",
        "Skateboard",
        "{1}",
        "When this Equipment enters, tap target permanent.\nEquipped creature gets +1/+0 and has haste.\nEquip {1} ({1}: Attach to target creature you control. Equip only as a sorcery.)",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::one(TargetSpec::permanent(CardPredicate::permanent())),
                effects: vec![Effect::tap(ObjectSelector::Target(TargetSpec::permanent(
                    CardPredicate::permanent(),
                )))],
            }])],
            statics: vec![
                StaticAbility::continuous(StaticScope::Attached, None, vec![Modification::pump(1, 0)]),
                equipped_keywords(&[Keyword::Haste]),
            ],
            ..Default::default()
        },
        ActivatedAbilityDefinition::equip(ManaCost::parse("{1}")),
    )
}

fn bespoke_bo() -> CardDefinition {
    let other = TargetSpec::permanent(CardPredicate::nonland());
    equipment(
        "tmt.bespoke_bo",
        "6c517308-831b-4e41-a82c-02ddf6383a0c",
        "Bespoke Bō",
        "{2}{U}",
        "When this Equipment enters, return up to one other target nonland permanent to its owner's hand.\nEquipped creature gets +2/+1 and has vigilance.\nEquip {3} ({3}: Attach to target creature you control. Equip only as a sorcery.)",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    another: true,
                    ..TargetRequirement::up_to(1, other.clone())
                },
                effects: vec![Effect::return_to_hand(ObjectSelector::Target(other))],
            }])],
            statics: vec![
                StaticAbility::continuous(StaticScope::Attached, None, vec![Modification::pump(2, 1)]),
                equipped_keywords(&[Keyword::Vigilance]),
            ],
            ..Default::default()
        },
        ActivatedAbilityDefinition::equip(ManaCost::parse("{3}")),
    )
}

fn jennika_bad_apple_big_sister() -> CardDefinition {
    legendary(creature_card(
        "tmt.jennika_bad_apple_big_sister",
        "64c6cf57-bc43-4b36-a01c-f4b2fadc8ce2",
        "Jennika, Bad Apple Big Sister",
        "{4}{W}",
        &["Mutant", "Ninja", "Turtle"],
        (3, 3),
        "When Jennika enters, create a 2/2 red Mutant creature token.\nPlainscycling {2} ({2}, Discard this card: Search your library for a Plains card, reveal it, put it into your hand, then shuffle.)",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::create_tokens("token.mutant_2_2_r", 1)])],
            activated_abilities: vec![landcycling("Plains")],
            ..Default::default()
        },
    ))
}

fn stockman_mad_fly_entist() -> CardDefinition {
    legendary(creature_card(
        "tmt.stockman_mad_fly_entist",
        "01ca65e2-898e-4150-a6bf-e61b183fd98a",
        "Stockman, Mad Fly-entist",
        "{4}{U}",
        &["Insect", "Mutant", "Scientist"],
        (3, 4),
        "Flying\nWhen Stockman enters, draw a card, then discard a card.\nIslandcycling {2} ({2}, Discard this card: Search your library for an Island card, reveal it, put it into your hand, then shuffle.)",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![
                Effect::draw_cards(1.into()),
                Effect::discard(),
            ])],
            activated_abilities: vec![landcycling("Island")],
            ..Default::default()
        },
    ))
}

fn bebop_warthog_warrior() -> CardDefinition {
    legendary(creature_card(
        "tmt.bebop_warthog_warrior",
        "371ba16d-73f7-450c-8b1f-c05012a4ca93",
        "Bebop, Warthog Warrior",
        "{4}{B}",
        &["Boar", "Mutant", "Warrior"],
        (5, 4),
        "Menace (This creature can't be blocked except by two or more creatures.)\nRhinos you control have menace.\nSwampcycling {2} ({2}, Discard this card: Search your library for a Swamp card, reveal it, put it into your hand, then shuffle.)",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::you_control(CardPredicate::subtype("Rhino")),
                condition: None,
                keywords: Keywords::of(&[Keyword::Menace]),
            })],
            activated_abilities: vec![landcycling("Swamp")],
            ..Default::default()
        },
    ))
}

fn zog_triceraton_castaway() -> CardDefinition {
    let creature = TargetSpec::creature();
    legendary(creature_card(
        "tmt.zog_triceraton_castaway",
        "a83a70ba-448e-45f3-b23b-6f38af54811f",
        "Zog, Triceraton Castaway",
        "{4}{R}",
        &["Dinosaur", "Soldier"],
        (5, 4),
        "Reach, trample\nWhen Zog enters, target creature can't block this turn.\nMountaincycling {2} ({2}, Discard this card: Search your library for a Mountain card, reveal it, put it into your hand, then shuffle.)",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Trample]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::one(creature.clone()),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(creature),
                    Modification::Restriction(Restriction::CantBlock),
                )],
            }])],
            activated_abilities: vec![landcycling("Mountain")],
            ..Default::default()
        },
    ))
}

/// An Aura card: it enters attached to a target matching `spec` (CR 303.4).
fn aura_card(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    spec: TargetSpec,
    rules: &str,
    mut printed: PrintedCharacteristics,
) -> CardDefinition {
    printed.spell_effects = vec![Effect::enchant(spec.clone())];
    printed.targeting = vec![TargetRequirement::one(spec)];
    noncreature_card(
        key,
        scryfall_id,
        name,
        cost,
        &[CardType::Enchantment],
        &["Aura"],
        rules,
        printed,
    )
}

fn dimensional_exile() -> CardDefinition {
    aura_card(
        "tmt.dimensional_exile",
        "be8d96fb-a1be-4fff-b844-e38d185884e1",
        "Dimensional Exile",
        "{1}{W}",
        TargetSpec::permanent_you_control(CardPredicate::basic_land()),
        "Enchant basic land you control\nWhen this Aura enters, exile target creature an opponent controls until this Aura leaves the battlefield.",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::exile_until_source_leaves(
                TargetSpec::creature_opponent_controls(),
                1,
            )])],
            ..Default::default()
        },
    )
}

fn retro_mutation() -> CardDefinition {
    aura_card(
        "tmt.retro_mutation",
        "4af284ba-fa54-43c5-8c76-3e1128957452",
        "Retro-Mutation",
        "{2}{U}",
        TargetSpec::creature(),
        "Flash\nEnchant creature\nEnchanted creature is a Turtle with base power and toughness 0/1. It can't attack and loses all abilities. (It also loses all other creature types.)",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash]),
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::Attached,
                    None,
                    vec![
                        Modification::SetCreatureTypes(vec!["Turtle".into()]),
                        Modification::LoseAllAbilities,
                        Modification::SetBasePt {
                            power: Some(0.into()),
                            toughness: Some(1.into()),
                        },
                    ],
                ),
                StaticAbility::Restriction(StaticRestriction {
                    scope: StaticScope::Attached,
                    kind: Restriction::CantAttack,
                    unless: None,
                }),
            ],
            ..Default::default()
        },
    )
}

fn uneasy_alliance() -> CardDefinition {
    aura_card(
        "tmt.uneasy_alliance",
        "5d9a4f9a-1e3a-4de8-a7c0-7158c6703b4e",
        "Uneasy Alliance",
        "{1}{W}",
        TargetSpec::creature(),
        "Enchant creature\nEnchanted creature can't attack or block.\n{5}, Sacrifice this Aura: Exile enchanted creature. You create a 1/1 black Ninja creature token. Activate only as a sorcery.",
        PrintedCharacteristics {
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::Attached,
                kind: Restriction::CantAttackOrBlock,
                unless: None,
            })],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}"),
                costs: vec![PaymentCost::source(How::Sacrificed)],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![
                    Effect::exile(ObjectSelector::Attached),
                    Effect::create_tokens("token.ninja_1_1_b", 1),
                ],
                ..Default::default()
            }],
            ..Default::default()
        },
    )
}

fn improvised_arsenal() -> CardDefinition {
    equipment(
        "tmt.improvised_arsenal",
        "003265d9-b2fc-4916-afc8-53ed2d6aa053",
        "Improvised Arsenal",
        "{1}{R}",
        "Equipped creature gets +1/+0 for each artifact you control.\n{4}{R}: Create a token that's a copy of this Equipment.\nEquip {R}",
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::ModifyPt {
                    power: ObjectSelector::each_you_control(CardPredicate::card_type(
                        CardType::Artifact,
                    ))
                    .count(),
                    toughness: 0.into(),
                }],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}{R}"),
                effects: vec![Effect::create_token_copies(ObjectSelector::This, 1)],
                ..Default::default()
            }],
            ..Default::default()
        },
        ActivatedAbilityDefinition::equip(ManaCost::parse("{R}")),
    )
}

fn quintessential_katana() -> CardDefinition {
    equipment(
        "tmt.quintessential_katana",
        "ef9e227e-c581-479c-a962-2f191352b07f",
        "Quintessential Katana",
        "{W}",
        "Equipped creature gets +1/+1 and has \"Whenever this creature deals combat damage, untap it and you gain 2 life.\"\nWhenever a Ninja you control enters, you may attach this Equipment to it.\nEquip {2} ({2}: Attach to target creature you control. Equip only as a sorcery.)",
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::pump(1, 1),
                    Modification::GrantTriggered(Box::new(Ability::Triggered {
                        condition: TriggerCondition::DealsCombatDamage {
                            subject: TriggerSubject::This,
                            to: None,
                            per: Per::Object,
                        },
                        intervening_if: None,
                        program: vec![
                            Effect::untap(ObjectSelector::This),
                            Effect::gain_life(2),
                        ]
                        .into(),
                    })),
                ],
            )],
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(CardPredicate::subtype("Ninja")),
                vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::default()),
                    if_paid: vec![Effect::attach(ObjectSelector::Triggering)],
                    if_declined: vec![],
                }],
            )],
            ..Default::default()
        },
        ActivatedAbilityDefinition::equip(ManaCost::parse("{2}")),
    )
}

fn novel_nunchaku() -> CardDefinition {
    let mine = TargetSpec::creature_you_control();
    let theirs = TargetSpec::creature_opponent_controls();
    equipment(
        "tmt.novel_nunchaku",
        "f37ef012-c566-4d16-acf8-6079244907be",
        "Novel Nunchaku",
        "{2}{G}",
        "When this Equipment enters, attach it to target creature you control. When you do, equipped creature fights up to one target creature an opponent controls. (Each deals damage equal to its power to the other.)\nEquipped creature gets +1/+1 and has trample.\nEquip {3} ({3}: Attach to target creature you control. Equip only as a sorcery.)",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::one(mine.clone()),
                effects: vec![
                    Effect::attach(ObjectSelector::Target(mine)),
                    Effect::if_you_do(vec![Effect::WhenYouDo {
                        x: None,
                        program: vec![Effect::TargetClause {
                            requirement: TargetRequirement::up_to(1, theirs.clone()),
                            effects: vec![Effect::Fight {
                                first: ObjectSelector::Attached,
                                second: ObjectSelector::Target(theirs),
                            }],
                        }]
                        .into(),
                    }]),
                ],
            }])],
            statics: vec![
                StaticAbility::continuous(StaticScope::Attached, None, vec![Modification::pump(1, 1)]),
                equipped_keywords(&[Keyword::Trample]),
            ],
            ..Default::default()
        },
        ActivatedAbilityDefinition::equip(ManaCost::parse("{3}")),
    )
}

fn shredders_armor() -> CardDefinition {
    let mut equip = ActivatedAbilityDefinition::equip(ManaCost::default());
    equip.costs = vec![PaymentCost::Sacrifice(SacrificeCost {
        count: 1,
        predicate: CardPredicate::nonland(),
        another: true,
        attached_to_source: false,
    })];
    equip.restrictions = ActivationRestrictions {
        sorcery_timing: true,
        once_each_turn: true,
        ..Default::default()
    };
    equipment(
        "tmt.shredders_armor",
        "d2cbe512-725f-4884-ac49-a98a78e7d14e",
        "Shredder's Armor",
        "{1}{B}",
        "Equipped creature gets +2/+1.\nWhen this Equipment enters, attach it to target creature you control.\nEquip—Sacrifice another nonland permanent. Activate only once each turn.",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::attach(ObjectSelector::Target(
                TargetSpec::creature_you_control(),
            ))])],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::pump(2, 1)],
            )],
            ..Default::default()
        },
        equip,
    )
}

fn action_news_crew() -> CardDefinition {
    creature_card(
        "tmt.action_news_crew",
        "bc0f5ca8-47bd-4451-8fd1-a312ff7d31ec",
        "Action News Crew",
        "{1}{W}",
        &["Human", "Citizen"],
        (2, 2),
        "Vigilance\nChannel \u{2014} {6}, Discard this card: Put a +1/+1 counter on each creature you control. Draw a card.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Hand,
                costs: vec![PaymentCost::source(How::Discarded)],
                mana_cost: ManaCost::parse("{6}"),
                effects: vec![
                    Effect::put_counters(
                        ObjectSelector::each_you_control(CardPredicate::creature()),
                        CounterKind::PlusOnePlusOne,
                        1,
                    ),
                    Effect::draw_cards(1.into()),
                ],
                ..Default::default()
            }],
            ..Default::default()
        },
    )
}

fn bebop_and_rocksteady() -> CardDefinition {
    let attacks_or_blocks = |condition| Ability::Triggered {
        condition,
        intervening_if: None,
        program: vec![Effect::OptionalPayment {
            cost: PaymentCost::Discard,
            if_paid: vec![],
            if_declined: vec![Effect::sacrifice(CardPredicate::permanent())],
        }]
        .into(),
    };
    legendary(creature_card(
        "tmt.bebop_and_rocksteady",
        "535461bd-f763-408b-816f-64b7bfb9210d",
        "Bebop & Rocksteady",
        "{1}{B/G}{B/G}",
        &["Boar", "Rhino", "Mutant"],
        (7, 5),
        "Whenever Bebop & Rocksteady attack or block, sacrifice a permanent unless you discard a card.",
        PrintedCharacteristics {
            abilities: vec![
                attacks_or_blocks(TriggerCondition::attacks(TriggerSubject::This, Per::Object)),
                attacks_or_blocks(TriggerCondition::Blocks {
                    subject: TriggerSubject::This,
                    attacker: None,
                }),
            ],
            ..Default::default()
        },
    ))
}

fn general_traag_heart_of_stone() -> CardDefinition {
    let victim = TargetSpec::creature();
    let mut card = legendary(creature_card(
        "tmt.general_traag_heart_of_stone",
        "e02e971f-6008-4c82-acd2-2aed13009ccb",
        "General Traag, Heart of Stone",
        "{3}{R}{R}",
        &["Elemental", "Soldier"],
        (4, 3),
        "Trample\nWhen General Traag enters, you may sacrifice another artifact. When you do, General Traag deals 4 damage to target creature.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::enters(vec![
                Effect::may_sacrifice(CardPredicate::card_type(CardType::Artifact), true),
                Effect::if_you_do(vec![Effect::WhenYouDo {
                    x: None,
                    program: vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(victim.clone()),
                        effects: vec![Effect::deal_damage(4, ObjectSelector::Target(victim))],
                    }]
                    .into(),
                }]),
            ])],
            ..Default::default()
        },
    ));
    card.printed.types = CardTypes::new([CardType::Artifact, CardType::Creature]);
    card
}

fn grounded_for_life() -> CardDefinition {
    let mut card = spell_card(
        "tmt.grounded_for_life",
        "72388199-85fa-4eba-9a9c-c2904e6da9ed",
        "Grounded for Life",
        "{4}{W}",
        CardType::Instant,
        "This spell costs {3} less to cast if it targets a tapped creature.\nDestroy target creature.",
        vec![Effect::destroy(ObjectSelector::Target(TargetSpec::creature()))],
    );
    card.printed.targeting = vec![TargetRequirement::one(TargetSpec::creature())];
    card.printed.statics = vec![CostModification::reduce(CostSubject::This, 3)
        .if_targets(CostTarget::Matching {
            predicate: CardPredicate {
                tapped: true,
                card_type: Some(CardType::Creature),
                ..Default::default()
            },
            per_counter: None,
        })
        .into()];
    card
}

fn high_flying_ace() -> CardDefinition {
    let grounded = || {
        TargetSpec::permanent(
            CardPredicate::creature().and_not(CardPredicate::keyword(Keyword::Flying)),
        )
    };
    creature_card(
        "tmt.high_flying_ace",
        "e927eb0b-1c69-421a-8acd-01e92f729ffb",
        "High-Flying Ace",
        "{2}{W}",
        &["Bird", "Mutant"],
        (2, 3),
        "Flying\n{3}{W}: Target creature without flying gains flying until end of turn. Activate only as a sorcery.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{W}"),
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(grounded()),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(grounded()),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                    )],
                }],
                ..Default::default()
            }],
            ..Default::default()
        },
    )
}

fn ice_cream_kitty() -> CardDefinition {
    let mut card = creature_card(
        "tmt.ice_cream_kitty",
        "66081fd3-2457-4602-96c4-3075ddfec1c2",
        "Ice Cream Kitty",
        "{1}{B/G}",
        &["Food", "Cat", "Mutant"],
        (1, 3),
        "{2}, Sacrifice another creature or token: Draw a card. Activate only as a sorcery.\n{2}, {T}, Sacrifice this creature: You gain 3 life.",
        PrintedCharacteristics {
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{2}"),
                    costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                        count: 1,
                        predicate: CardPredicate {
                            any_of: vec![
                                CardPredicate::creature(),
                                CardPredicate {
                                    token: true,
                                    ..Default::default()
                                },
                            ],
                            ..Default::default()
                        },
                        another: true,
                        attached_to_source: false,
                    })],
                    restrictions: ActivationRestrictions::sorcery(),
                    effects: vec![Effect::draw_cards(1.into())],
                    ..Default::default()
                },
                food_ability(),
            ],
            ..Default::default()
        },
    );
    card.printed.types = CardTypes::new([CardType::Artifact, CardType::Creature]);
    card
}

fn krang_master_mind() -> CardDefinition {
    let artifacts =
        || ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Artifact));
    let hand = || EffectValue::player(PlayerSelector::You, PlayerQuantity::CardsInHand);
    let mut card = legendary(creature_card(
        "tmt.krang_master_mind",
        "d27fa497-e842-4812-80fe-28517544e1c5",
        "Krang, Master Mind",
        "{6}{U}{U}",
        &["Utrom", "Warrior"],
        (1, 4),
        "Affinity for artifacts (This spell costs {1} less to cast for each artifact you control.)\nWhen Krang enters, if you have fewer than four cards in hand, draw cards equal to the difference.\nKrang gets +1/+0 for each other artifact you control.",
        PrintedCharacteristics {
            statics: vec![
                CostModification::reduce(CostSubject::This, artifacts().count()).into(),
                StaticAbility::continuous(
                    StaticScope::This,
                    None,
                    vec![Modification::ModifyPt {
                        power: ObjectSelector::each_other_you_control(CardPredicate::card_type(
                            CardType::Artifact,
                        ))
                        .count(),
                        toughness: EffectValue::Fixed(0),
                    }],
                ),
            ],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: Per::Object,
                },
                intervening_if: Some(Condition::compare(hand(), CompareOp::Lt, 4)),
                program: vec![Effect::draw_cards(EffectValue::Fixed(4).minus(hand()))].into(),
            }],
            ..Default::default()
        },
    ));
    card.printed.types = CardTypes::new([CardType::Artifact, CardType::Creature]);
    card
}

fn metalhead() -> CardDefinition {
    let bounce = TargetSpec::permanent(CardPredicate {
        any_of: vec![
            CardPredicate::card_type(CardType::Artifact),
            CardPredicate::creature(),
        ],
        ..Default::default()
    });
    let mut card = legendary(creature_card(
        "tmt.metalhead",
        "3c2d8b09-8694-45ab-be01-f8dc17378cf0",
        "Metalhead",
        "{4}{U}",
        &["Robot", "Turtle"],
        (4, 4),
        "When Metalhead enters, return up to one other target artifact or creature to its owner's hand.\n{R}, Sacrifice another artifact: Put a +1/+1 counter on Metalhead. He gains menace and haste until end of turn.",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    another: true,
                    ..TargetRequirement::up_to(1, bounce.clone())
                },
                effects: vec![Effect::return_to_hand(ObjectSelector::Target(bounce))],
            }])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{R}"),
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    count: 1,
                    predicate: CardPredicate::card_type(CardType::Artifact),
                    another: true,
                    attached_to_source: false,
                })],
                effects: {
                    let mut effects = vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::PlusOnePlusOne,
                        1,
                    )];
                    effects.push(Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Menace, Keyword::Haste])),
                    ));
                    effects
                },
                ..Default::default()
            }],
            ..Default::default()
        },
    ));
    card.printed.types = CardTypes::new([CardType::Artifact, CardType::Creature]);
    card
}

fn rat_king_verminister() -> CardDefinition {
    let graveyard_creature = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    legendary(creature_card(
        "tmt.rat_king_verminister",
        "be464d88-8933-46e8-97b0-3be05f1976a3",
        "Rat King, Verminister",
        "{1}{B}",
        &["Rat", "Avatar"],
        (1, 1),
        "Disappear \u{2014} At the beginning of your end step, if a permanent left the battlefield under your control this turn, create a 1/1 black Rat creature token and put a +1/+1 counter on Rat King.\n{T}, Sacrifice three Rats: Return target creature card and all other cards with the same name as that card from your graveyard to the battlefield tapped.",
        PrintedCharacteristics {
            abilities: vec![disappear_end_step(vec![
                Effect::create_tokens("token.rat", 1),
                Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
            ])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::Sacrifice(SacrificeCost {
                        count: 3,
                        predicate: CardPredicate::subtype("Rat"),
                        another: false,
                        attached_to_source: false,
                    }),
                ],
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(graveyard_creature.clone()),
                    effects: vec![Effect::put_onto_battlefield(
                        ObjectSelector::TargetAndSameName(graveyard_creature),
                        true,
                    )],
                }],
                ..Default::default()
            }],
            ..Default::default()
        },
    ))
}

fn saved_by_the_shell() -> CardDefinition {
    let mine = || TargetSpec::creature_you_control();
    let mut card = spell_card(
        "tmt.saved_by_the_shell",
        "f6314c7f-41dc-4bbd-99db-3a8a1d2977b2",
        "Saved by the Shell",
        "{1}{G}",
        CardType::Instant,
        "This spell costs {1} less to cast if you control a Turtle.\nPut a +1/+1 counter on target creature you control. It gains trample, hexproof, and indestructible until end of turn.",
        vec![
            Effect::put_counters(ObjectSelector::Target(mine()), CounterKind::PlusOnePlusOne, 1),
            Effect::until_end_of_turn(
                ObjectSelector::Target(mine()),
                Modification::AddKeywords(Keywords::of(&[
                    Keyword::Trample,
                    Keyword::Hexproof,
                    Keyword::Indestructible,
                ])),
            ),
        ],
    );
    card.printed.targeting = vec![TargetRequirement::one(mine())];
    card.printed.statics = vec![CostModification::reduce(CostSubject::This, 1)
        .when(Condition::at_least(
            ObjectSelector::each_you_control(CardPredicate::subtype("Turtle")).count(),
            1,
        ))
        .into()];
    card
}

fn stomped_by_the_foot() -> CardDefinition {
    let target = || ObjectSelector::Target(TargetSpec::creature());
    let mut card = spell_card(
        "tmt.stomped_by_the_foot",
        "3fdec16f-77f5-4792-9698-b9099a204028",
        "Stomped by the Foot",
        "{1}{B}",
        CardType::Instant,
        "Kicker\u{2014}Sacrifice an artifact or creature. (You may sacrifice an artifact or creature in addition to any other costs as you cast this spell.)\nTarget creature gets -2/-2 until end of turn. If this spell was kicked, that creature gets -5/-5 until end of turn instead.",
        vec![Effect::If {
            condition: Condition::Kicked,
            then: vec![Effect::until_end_of_turn(target(), Modification::pump(-5, -5))],
            otherwise: vec![Effect::until_end_of_turn(target(), Modification::pump(-2, -2))],
        }],
    );
    card.printed.targeting = vec![TargetRequirement::one(TargetSpec::creature())];
    card.printed.additional_costs = vec![AdditionalCost::Kicker(PaymentCost::Sacrifice(
        SacrificeCost {
            count: 1,
            predicate: CardPredicate {
                card_types_any: vec![CardType::Artifact, CardType::Creature],
                ..Default::default()
            },
            another: false,
            attached_to_source: false,
        },
    ))];
    card
}

fn triceraton_commander() -> CardDefinition {
    let dinosaurs = || ObjectSelector::each_other_you_control(CardPredicate::subtype("Dinosaur"));
    let mut pump = vec![Effect::until_end_of_turn(
        dinosaurs(),
        Modification::pump(1, 1),
    )];
    pump.push(Effect::until_end_of_turn(
        dinosaurs(),
        Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
    ));
    creature_card(
        "tmt.triceraton_commander",
        "6445b690-71ce-4371-ae9c-bac0e70dda81",
        "Triceraton Commander",
        "{X}{X}{W}{W}",
        &["Dinosaur", "Soldier"],
        (2, 2),
        "Flying\nWhen this creature enters, create X 2/2 white Dinosaur Soldier creature tokens.\nWhenever this creature attacks, Dinosaurs you control other than this creature get +1/+1 and gain flying until end of turn.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![
                Ability::enters(vec![Effect::create_tokens(
                    "token.dinosaur_soldier_2_2_w",
                    EffectValue::X,
                )]),
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    program: pump.into(),
                },
            ],
            ..Default::default()
        },
    )
}

fn leatherhead_swamp_stalker() -> CardDefinition {
    // Combat damage to a player in a two-player game hits an opponent.
    let victim = TargetSpec::permanent_opponent_controls(CardPredicate {
        card_types_any: vec![CardType::Artifact, CardType::Enchantment],
        ..Default::default()
    });
    legendary(creature_card(
        "tmt.leatherhead_swamp_stalker",
        "b1f6b5b5-12ca-468d-bc53-dd0cde60e7b6",
        "Leatherhead, Swamp Stalker",
        "{2}{G}{G}",
        &["Crocodile", "Mutant", "Rogue"],
        (5, 4),
        "Trample\nLeatherhead enters with a hexproof counter on her.\nWhenever Leatherhead deals combat damage to a player, you may remove a counter from her. When you do, destroy target artifact or enchantment that player controls.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                on: EntryScope::This,
                kind: CounterKind::Hexproof,
                count: 1.into(),
                condition: None,
            }],
            abilities: vec![combat_damage_to_player(vec![
                Effect::remove_counters(ObjectSelector::This, 1, true),
                Effect::If {
                    condition: Condition::at_least(EffectValue::CountersRemovedThisWay, 1),
                    then: vec![Effect::WhenYouDo {
                        x: None,
                        program: vec![Effect::TargetClause {
                            requirement: TargetRequirement::one(victim.clone()),
                            effects: vec![Effect::destroy(ObjectSelector::Target(victim))],
                        }]
                        .into(),
                    }],
                    otherwise: vec![],
                },
            ])],
            ..Default::default()
        },
    ))
}

fn artifact_creature_predicate() -> CardPredicate {
    CardPredicate {
        card_type: Some(CardType::Artifact),
        card_types_any: vec![CardType::Creature],
        ..Default::default()
    }
}

fn baxter_stockman() -> CardDefinition {
    let spec = TargetSpec::permanent_you_control(artifact_creature_predicate());
    let target = ObjectSelector::Target(spec.clone());
    legendary(creature_card(
        "tmt.baxter_stockman",
        "117b1341-2cf0-466e-b3a8-7e1afa42cd4c",
        "Baxter Stockman",
        "{3}{U}{R}",
        &["Human", "Scientist"],
        (3, 3),
        "When Baxter Stockman enters, create a 1/1 colorless Robot artifact creature token.\nAt the beginning of combat on your turn, target artifact creature you control gets +3/+0 and gains first strike and vigilance until end of turn.",
        PrintedCharacteristics {
            abilities: vec![
                Ability::enters(vec![Effect::create_tokens("token.robot_1_1", 1)]),
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                    intervening_if: None,
                    program: vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(spec),
                        effects: vec![
                            Effect::until_end_of_turn(target.clone(), Modification::pump(3, 0)),
                            Effect::until_end_of_turn(
                                target,
                                Modification::AddKeywords(Keywords::of(&[
                                    Keyword::FirstStrike,
                                    Keyword::Vigilance,
                                ])),
                            ),
                        ],
                    }]
                    .into(),
                },
            ],
            ..Default::default()
        },
    ))
}

fn epf_point_squad() -> CardDefinition {
    creature_card(
        "tmt.epf_point_squad",
        "faab52c0-ce79-40af-a156-b193a62d439e",
        "EPF Point Squad",
        "{1}{R/W}{R/W}",
        &["Human", "Soldier"],
        (2, 1),
        "Alliance — Whenever another creature you control enters, put a +1/+1 counter on this creature.",
        PrintedCharacteristics {
            abilities: vec![alliance(vec![Effect::put_counters(
                ObjectSelector::This,
                CounterKind::PlusOnePlusOne,
                1,
            )])],
            ..Default::default()
        },
    )
}

fn foot_elite() -> CardDefinition {
    let spec = TargetSpec::permanent_you_control(CardPredicate::creature());
    let target = ObjectSelector::Target(spec.clone());
    creature_card(
        "tmt.foot_elite",
        "24bd571e-652a-4e7c-afc6-a45f0ccf62f6",
        "Foot Elite",
        "{2}{W/B}",
        &["Human", "Ninja"],
        (2, 4),
        "Whenever this creature attacks, another target creature you control gets +1/+0 and gains indestructible until end of turn. (Damage and effects that say \"destroy\" don't destroy it.)",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::another_target(spec, |_| {
                    vec![
                        Effect::until_end_of_turn(target.clone(), Modification::pump(1, 0)),
                        Effect::until_end_of_turn(
                            target.clone(),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
                        ),
                    ]
                })]
                .into(),
            }],
            ..Default::default()
        },
    )
}

fn mechanized_ninja_cavalry() -> CardDefinition {
    artifact_creature(creature_card(
        "tmt.mechanized_ninja_cavalry",
        "2cb65388-dc6c-4e2a-93ac-49ea484849e9",
        "Mechanized Ninja Cavalry",
        "{1}{R/W}",
        &["Robot", "Ninja"],
        (1, 1),
        "When this creature enters, create a 1/1 colorless Robot artifact creature token.",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.robot_1_1",
                1,
            )])],
            ..Default::default()
        },
    ))
}

fn primordial_pachyderm() -> CardDefinition {
    creature_card(
        "tmt.primordial_pachyderm",
        "e1a866e6-4108-4290-9680-8f1652fbcf77",
        "Primordial Pachyderm",
        "{3}{G}",
        &["Elephant", "Avatar"],
        (4, 4),
        "Reach, trample\nWhen this creature enters, you gain 2 life.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Trample]),
            abilities: vec![Ability::enters(vec![Effect::gain_life(2)])],
            ..Default::default()
        },
    )
}

fn punk_frogs() -> CardDefinition {
    creature_card(
        "tmt.punk_frogs",
        "375c91a3-53c4-4f2d-bf7b-2c79a219d3ae",
        "Punk Frogs",
        "{3}{G/U}{G/U}",
        &["Frog", "Mutant", "Rebel"],
        (4, 5),
        "Ward {3} (Whenever this creature becomes the target of a spell or ability an opponent controls, counter it unless that player pays {3}.)",
        PrintedCharacteristics {
            statics: vec![StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse("{3}")))],
            ..Default::default()
        },
    )
}

fn raphael_tough_turtle() -> CardDefinition {
    let opponent = TargetSpec::opponent();
    legendary(creature_card(
        "tmt.raphael_tough_turtle",
        "f24c90c8-ed04-4b4e-8b19-c7d07a90c6b8",
        "Raphael, Tough Turtle",
        "{1}{R}",
        &["Mutant", "Ninja", "Turtle"],
        (1, 3),
        "Alliance — Whenever another creature you control enters, Raphael deals 1 damage to target opponent.",
        PrintedCharacteristics {
            abilities: vec![alliance(vec![Effect::TargetClause {
                requirement: TargetRequirement::one(opponent.clone()),
                effects: vec![Effect::DealDamageToPlayer {
                    by: None,
                    player: PlayerSelector::Target(Box::new(opponent)),
                    amount: 1.into(),
                }],
            }])],
            ..Default::default()
        },
    ))
}

fn ravenous_robots() -> CardDefinition {
    artifact_creature(creature_card(
        "tmt.ravenous_robots",
        "3b303ea3-9f4d-4c28-9446-285a23f841a0",
        "Ravenous Robots",
        "{1}{R}",
        &["Robot"],
        (2, 1),
        "Whenever you cast an artifact spell, create a 1/1 colorless Robot artifact creature token.\n{R}, {T}: Creature tokens you control gain haste until end of turn.",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(
                    Actor::You,
                    CardPredicate::card_type(CardType::Artifact),
                ),
                intervening_if: None,
                program: vec![Effect::create_tokens("token.robot_1_1", 1)].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{R}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate {
                        token: true,
                        ..CardPredicate::creature()
                    }),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                )],
                ..Default::default()
            }],
            ..Default::default()
        },
    ))
}

fn rock_soldiers() -> CardDefinition {
    let spec = TargetSpec::permanent(
        CardPredicate::card_type(CardType::Artifact).and_not(CardPredicate::creature()),
    );
    artifact_creature(creature_card(
        "tmt.rock_soldiers",
        "0fada65d-fd8d-4be9-b2bb-ea5cac78fdd7",
        "Rock Soldiers",
        "{3}{R}",
        &["Elemental", "Soldier"],
        (4, 3),
        "When this creature enters, destroy up to one target noncreature artifact.",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, spec.clone()),
                effects: vec![Effect::destroy(ObjectSelector::Target(spec))],
            }])],
            ..Default::default()
        },
    ))
}

fn slash_reptile_rampager() -> CardDefinition {
    legendary(creature_card(
        "tmt.slash_reptile_rampager",
        "c6dc0dbf-0d41-4677-a200-62a966876c1d",
        "Slash, Reptile Rampager",
        "{3}{R}{R}",
        &["Mutant", "Berserker", "Turtle"],
        (7, 5),
        "Alliance — Whenever another creature you control enters, Slash deals 2 damage to each opponent.\nWhenever Slash attacks, create a 2/2 red Mutant creature token.",
        PrintedCharacteristics {
            abilities: vec![
                alliance(vec![Effect::DealDamageToPlayer {
                    by: None,
                    player: PlayerSelector::EachOpponent,
                    amount: 2.into(),
                }]),
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    program: vec![Effect::create_tokens("token.mutant_2_2_r", 1)].into(),
                },
            ],
            ..Default::default()
        },
    ))
}

fn tenderize() -> CardDefinition {
    let mut card = spell_card(
        "tmt.tenderize",
        "bc19807b-09e8-4923-abc3-d4bbe8cde5fc",
        "Tenderize",
        "{1}{G}",
        CardType::Instant,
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

fn tap_cost() -> Vec<PaymentCost> {
    vec![PaymentCost::source(How::Tapped)]
}

fn frog_butler() -> CardDefinition {
    creature_card(
        "tmt.frog_butler",
        "d1a72d09-9cfc-463a-a9ec-3359003d54da",
        "Frog Butler",
        "{1}{G}",
        &["Frog", "Spirit"],
        (1, 1),
        "Deathtouch\n{T}: Add one mana of any color.\n{2}: This creature gains reach until end of turn.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: tap_cost(),
                    effects: vec![Effect::any_color_mana()],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{2}"),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Reach])),
                    )],
                    ..Default::default()
                },
            ],
            ..Default::default()
        },
    )
}

fn groundchuck_and_dirtbag() -> CardDefinition {
    legendary(creature_card(
        "tmt.groundchuck_and_dirtbag",
        "1563592e-0f21-4488-a3ec-ca766386e423",
        "Groundchuck & Dirtbag",
        "{4}{G}{G}",
        &["Ox", "Mole", "Mutant"],
        (8, 8),
        "Trample\nWhenever you tap a land for mana, add {G}.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            triggered_mana_abilities: vec![TriggeredManaAbility {
                who: Actor::You,
                predicate: CardPredicate::card_type(CardType::Land),
                output: TriggeredManaOutput::Fixed(Mana::parse("G")),
            }],
            ..Default::default()
        },
    ))
}

fn mona_lisa_science_geek() -> CardDefinition {
    legendary(creature_card(
        "tmt.mona_lisa_science_geek",
        "c2164204-120c-4dff-86ac-46ca9012ccd9",
        "Mona Lisa, Science Geek",
        "{2}{G}",
        &["Lizard", "Mutant"],
        (1, 3),
        "Reach\n{T}: Add X mana of any one color, where X is Mona Lisa's power.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: tap_cost(),
                effects: vec![Effect::AddOneColorManaValue {
                    amount: ObjectSelector::This
                        .property(ObjectProperty::Power, Aggregate::Sum)
                        .non_negative(),
                    chosen_color: false,
                    creature_purposes: vec![],
                    restriction: None,
                }],
                ..Default::default()
            }],
            ..Default::default()
        },
    ))
}

fn omni_cheese_pizza() -> CardDefinition {
    let mut card = pizza(
        "tmt.omni_cheese_pizza",
        "f2c8397c-2014-4a43-9ed7-41795880011f",
        "Omni-Cheese Pizza",
        "{2}",
        false,
        "When this artifact enters, draw a card.\n{1}, {T}, Sacrifice this artifact: Add one mana of any color.",
        vec![Effect::draw_cards(1.into())],
    );
    card.printed.activated_abilities.insert(
        0,
        ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("{1}"),
            costs: vec![
                PaymentCost::source(How::Tapped),
                PaymentCost::source(How::Sacrificed),
            ],
            effects: vec![Effect::any_color_mana()],
            ..Default::default()
        },
    );
    card
}

fn purple_dragon_punks() -> CardDefinition {
    let restriction = ManaRestriction::only_predicates(
        [
            SpendPredicate::Spell(CardPredicate::card_type(CardType::Artifact)),
            SpendPredicate::Activated {
                source: CardPredicate::default(),
                equip: false,
            },
        ]
        .into(),
    );
    creature_card(
        "tmt.purple_dragon_punks",
        "bbe1d7e5-68e2-4458-aa3f-5e97fa8e7cae",
        "Purple Dragon Punks",
        "{1}{R}",
        &["Human", "Rogue"],
        (2, 2),
        "{T}: Add {R}. Spend this mana only to cast an artifact spell or to activate an ability.",
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: tap_cost(),
                effects: vec![Effect::add_mana(Mana::restricted_to(
                    restriction,
                    [0, 0, 0, 1, 0, 0],
                ))],
                ..Default::default()
            }],
            ..Default::default()
        },
    )
}

fn transdimensional_bovine() -> CardDefinition {
    creature_card(
        "tmt.transdimensional_bovine",
        "56b62da5-80eb-4058-bcad-b7e2b374a9ba",
        "Transdimensional Bovine",
        "{2}{G}",
        &["Ox", "Avatar"],
        (0, 4),
        "Flying\n{T}: Add two mana of any one color.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: tap_cost(),
                effects: vec![Effect::AddOneColorManaValue {
                    amount: 2.into(),
                    chosen_color: false,
                    creature_purposes: vec![],
                    restriction: None,
                }],
                ..Default::default()
            }],
            ..Default::default()
        },
    )
}

fn ninja_or_turtle() -> CardPredicate {
    CardPredicate {
        subtypes_any: vec!["Ninja".into(), "Turtle".into()],
        ..CardPredicate::creature()
    }
}

fn turtle_lair() -> CardDefinition {
    let spec = TargetSpec::permanent(ninja_or_turtle());
    let mut card = spell_card(
        "tmt.turtle_lair",
        "c50c4580-979b-4863-86b9-16e258198972",
        "Turtle Lair",
        "{0}",
        CardType::Land,
        "{T}: Add {C}.\n{T}: Add one mana of any color. Spend this mana only to cast a Ninja or Turtle spell.\n{3}, {T}: Target Ninja or Turtle can't be blocked this turn.",
        Vec::new(),
    );
    card.printed.mana_cost = None;
    card.printed.mana_abilities = vec![ManaAbility {
        mana: Mana::parse("C"),
    }];
    card.printed.activated_abilities = vec![
        ActivatedAbilityDefinition {
            costs: tap_cost(),
            effects: vec![Effect::one_mana_of_any_color(Some(ManaRestriction::only(
                ["Ninja", "Turtle"],
                [],
            )))],
            ..Default::default()
        },
        ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("{3}"),
            costs: tap_cost(),
            effects: vec![Effect::TargetClause {
                requirement: TargetRequirement::one(spec.clone()),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(spec),
                    Modification::Restriction(Restriction::CantBeBlocked),
                )],
            }],
            ..Default::default()
        },
    ];
    card
}

fn weather_maker() -> CardDefinition {
    let mut card = spell_card(
        "tmt.weather_maker",
        "73a5749e-eec1-4dfc-acbc-b6e4fcabe9a4",
        "Weather Maker",
        "{3}",
        CardType::Artifact,
        "Landfall — Whenever a land you control enters, put a charge counter on this artifact.\n{T}: Add one mana of any color.\n{T}, Remove two charge counters from this artifact: Add {C}{C}.\n{T}, Remove three charge counters from this artifact: It deals 3 damage to any target.",
        Vec::new(),
    );
    let any = TargetSpec::any_target();
    let remove = |count| {
        vec![
            PaymentCost::source(How::Tapped),
            PaymentCost::remove_counters(CounterKind::Charge, count),
        ]
    };
    card.printed.abilities = vec![Ability::when_enters(
        TriggerSubject::you_control(CardPredicate::card_type(CardType::Land)),
        vec![Effect::put_counters(
            ObjectSelector::This,
            CounterKind::Charge,
            1,
        )],
    )];
    card.printed.activated_abilities = vec![
        ActivatedAbilityDefinition {
            costs: tap_cost(),
            effects: vec![Effect::any_color_mana()],
            ..Default::default()
        },
        ActivatedAbilityDefinition {
            costs: remove(2),
            effects: vec![Effect::add_mana(Mana::parse("CC"))],
            ..Default::default()
        },
        ActivatedAbilityDefinition {
            costs: remove(3),
            effects: vec![Effect::TargetClause {
                requirement: TargetRequirement::one(any.clone()),
                effects: vec![Effect::deal_damage(3, ObjectSelector::Target(any))],
            }],
            ..Default::default()
        },
    ];
    card
}

fn krang_utrom_warlord() -> CardDefinition {
    let keywords = Keywords::of(&[
        Keyword::Flying,
        Keyword::Trample,
        Keyword::Indestructible,
        Keyword::Haste,
    ]);
    legendary(artifact_creature(creature_card(
        "tmt.krang_utrom_warlord",
        "51409265-aa99-423e-be34-f62e122dbac3",
        "Krang, Utrom Warlord",
        "{9}",
        &["Utrom", "Robot"],
        (9, 9),
        "Flying, trample, indestructible, haste\nOther artifact creatures you control have flying, trample, indestructible, and haste.",
        PrintedCharacteristics {
            keywords: keywords.clone(),
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::matching(
                    Whose::controlled_by(Actor::You),
                    artifact_creature_predicate(),
                    true,
                ),
                condition: None,
                keywords,
            })],
            ..Default::default()
        },
    )))
}

fn null_group_biological_assets() -> CardDefinition {
    creature_card(
        "tmt.null_group_biological_assets",
        "eb44c134-fcd8-4ad8-841c-f1723ba93216",
        "Null Group Biological Assets",
        "{2}{R}",
        &["Mutant", "Mercenary"],
        (3, 1),
        "During your turn, this creature has first strike.\nWhenever this creature attacks, you may discard a card. If you do, draw a card.",
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::YourTurn),
                vec![Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike]))],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::may_discard(1, vec![Effect::draw_cards(1.into())])].into(),
            }],
            ..Default::default()
        },
    )
}

fn turtle_power() -> CardDefinition {
    let mut card = spell_card(
        "tmt.turtle_power",
        "4079ca90-dcc3-4184-9dfc-a626e0776332",
        "Turtle Power!",
        "{2}{G}",
        CardType::Enchantment,
        "Flash\nTurtles you control get +2/+2.",
        Vec::new(),
    );
    card.printed.keywords = Keywords::of(&[Keyword::Flash]);
    card.printed.statics = vec![StaticAbility::continuous(
        StaticScope::you_control(CardPredicate::subtype("Turtle")),
        None,
        vec![Modification::pump(2, 2)],
    )];
    card
}

fn mind_transfer_protocol() -> CardDefinition {
    let spec = TargetSpec::permanent(CardPredicate {
        card_types_any: vec![CardType::Artifact, CardType::Creature],
        ..Default::default()
    });
    let target = ObjectSelector::Target(spec.clone());
    spell_card(
        "tmt.mind_transfer_protocol",
        "2ddfcc4d-dd5f-42f1-8f33-a8e8b5354534",
        "Mind Transfer Protocol",
        "{2}{U}",
        CardType::Instant,
        "Until end of turn, target artifact or creature becomes an artifact creature with base power and toughness 4/5.\nDraw a card.",
        vec![Effect::TargetClause {
            requirement: TargetRequirement::one(spec),
            effects: vec![
                Effect::until_end_of_turn(
                    target.clone(),
                    Modification::SetTypes {
                        types: vec![CardType::Artifact, CardType::Creature],
                        subtypes: vec![],
                    },
                ),
                Effect::until_end_of_turn(target, Modification::base_pt(Some(4), Some(5))),
                Effect::draw_cards(1.into()),
            ],
        }],
    )
}

fn pain_101() -> CardDefinition {
    let spec = TargetSpec::creature();
    let target = ObjectSelector::Target(spec.clone());
    spell_card(
        "tmt.pain_101",
        "a1c70bf2-b2bd-4585-ba50-304f4dad8e62",
        "Pain 101",
        "{1}{B}",
        CardType::Instant,
        "Until end of turn, target creature gains deathtouch and \"When this creature dies, return it to the battlefield tapped under its owner's control.\"",
        vec![Effect::TargetClause {
            requirement: TargetRequirement::one(spec),
            effects: vec![
                Effect::until_end_of_turn(
                    target.clone(),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Deathtouch])),
                ),
                Effect::until_end_of_turn(
                    target,
                    Modification::GrantTriggered(Box::new(Ability::Triggered {
                        condition: TriggerCondition::dies(TriggerSubject::This),
                        intervening_if: None,
                        program: vec![Effect::return_to_owner(ObjectSelector::This, true, None)]
                            .into(),
                    })),
                ),
            ],
        }],
    )
}

fn bot_bashing_time() -> CardDefinition {
    let spec = TargetSpec::creature();
    let target = ObjectSelector::Target(spec.clone());
    spell_card(
        "tmt.bot_bashing_time",
        "08b3af61-d516-45ca-aede-2f50ba23cb07",
        "Bot Bashing Time",
        "{3}{R}",
        CardType::Sorcery,
        "Bot Bashing Time deals 6 damage to target creature. If that creature would die this turn, exile it instead.",
        vec![Effect::TargetClause {
            requirement: TargetRequirement::one(spec),
            effects: vec![
                Effect::deal_damage(6, target.clone()),
                Effect::until_end_of_turn(
                    target,
                    Modification::replacement(ReplacementEffect::exile_this_instead_of_dying()),
                ),
            ],
        }],
    )
}

fn cool_but_rude() -> CardDefinition {
    noncreature_card(
        "tmt.cool_but_rude",
        "a566ab2d-6ec8-4833-8ad6-210378b1a20e",
        "Cool but Rude",
        "{1}{R}",
        &[CardType::Enchantment],
        &["Class"],
        "(Gain the next level as a sorcery to add its ability.)\nWhenever you attack, you may discard a card. If you do, draw a card.\n{1}{R}: Level 2\nWhenever you discard a card, this Class deals 2 damage to each opponent.\n{1}{R}: Level 3\nWhen this Class becomes level 3, search your library for a card, put it into your hand, shuffle, then discard a card at random.",
        PrintedCharacteristics {
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::attacks(
                        TriggerSubject::you_control(CardPredicate::creature()),
                        Per::Batch,
                    ),
                    intervening_if: None,
                    program: vec![Effect::may_discard(1, vec![Effect::draw_cards(1.into())])]
                        .into(),
                },
                Ability::Triggered {
                    condition: at_class_level(
                        2,
                        TriggerCondition::Discards {
                            who: Actor::You,
                            per: Per::Object,
                            card: TriggerSubject::any(CardPredicate::default()),
                        },
                    ),
                    intervening_if: None,
                    program: vec![Effect::DealDamageToPlayer {
                        by: None,
                        player: PlayerSelector::EachOpponent,
                        amount: 2.into(),
                    }]
                    .into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::BecomesClassLevel(3),
                    intervening_if: None,
                    program: vec![
                        Effect::search_library(
                            CardPredicate::default(),
                            1.into(),
                            vec![Effect::move_to(ObjectSelector::Selected, ZoneType::Hand)],
                        ),
                        Effect::discard_at_random(ObjectSelector::Zone(ZoneType::Hand), 1),
                    ]
                    .into(),
                },
            ],
            activated_abilities: vec![class_level_up("{1}{R}", 2), class_level_up("{1}{R}", 3)],
            ..Default::default()
        },
    )
}

const CLASS_REMINDER: &str = "(Gain the next level as a sorcery to add its ability.)";

fn leaders_talent() -> CardDefinition {
    let attacker = TargetSpec::permanent(CardPredicate {
        attacking: true,
        ..CardPredicate::creature()
    });
    let with_counter = CardPredicate::creature().and_not(CardPredicate {
        no_counters: true,
        ..Default::default()
    });
    noncreature_card(
        "tmt.leaders_talent",
        "4cbcb622-1aff-460f-b8fa-4502d991e0ad",
        "Leader's Talent",
        "{1}{W}",
        &[CardType::Enchantment],
        &["Class"],
        &format!("{CLASS_REMINDER}\nWhenever you attack, put a +1/+1 counter on target attacking creature.\n{{2}}{{W}}: Level 2\nWhenever a creature you control leaves the battlefield, if it had a counter on it, you gain 2 life.\n{{3}}{{W}}: Level 3\nWhenever you cast a spell, put a +1/+1 counter on each creature you control."),
        PrintedCharacteristics {
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::attacks(
                        TriggerSubject::you_control(CardPredicate::creature()),
                        Per::Batch,
                    ),
                    intervening_if: None,
                    program: vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(attacker.clone()),
                        effects: vec![Effect::put_counters(
                            ObjectSelector::Target(attacker),
                            CounterKind::PlusOnePlusOne,
                            1,
                        )],
                    }]
                    .into(),
                },
                Ability::Triggered {
                    condition: at_class_level(
                        2,
                        TriggerCondition::LeavesTheBattlefield {
                            subject: TriggerSubject::you_control(with_counter),
                            to: None,
                        },
                    ),
                    intervening_if: None,
                    program: vec![Effect::gain_life(2)].into(),
                },
                Ability::Triggered {
                    condition: at_class_level(
                        3,
                        TriggerCondition::casts(Actor::You, CardPredicate::default()),
                    ),
                    intervening_if: None,
                    program: vec![Effect::put_counters(
                        ObjectSelector::each_you_control(CardPredicate::creature()),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )]
                    .into(),
                },
            ],
            activated_abilities: vec![
                class_level_up("{2}{W}", 2),
                class_level_up("{3}{W}", 3),
            ],
            ..Default::default()
        },
    )
}

fn party_dude() -> CardDefinition {
    let attacker = TargetSpec::permanent(CardPredicate {
        attacking: true,
        ..CardPredicate::creature()
    });
    let hand = EffectValue::player(PlayerSelector::You, PlayerQuantity::CardsInHand);
    noncreature_card(
        "tmt.party_dude",
        "d27b6f2a-84df-4097-a66a-8e463db47f58",
        "Party Dude",
        "{G}",
        &[CardType::Enchantment],
        &["Class"],
        &format!("{CLASS_REMINDER}\nWhen this Class enters, each player creates a Food token.\n{{1}}{{G}}: Level 2\nWhenever an artifact an opponent controls is put into a graveyard from the battlefield, draw a card.\n{{4}}{{G}}: Level 3\nWhenever one or more of your opponents are attacked, up to one target attacking creature gets +X/+X until end of turn, where X is the number of cards in your hand."),
        PrintedCharacteristics {
            abilities: vec![
                Ability::enters(vec![Effect::ForPlayer {
                    player: PlayerSelector::EachPlayer,
                    effects: vec![Effect::create_tokens("token.food", 1)],
                }]),
                Ability::Triggered {
                    condition: at_class_level(
                        2,
                        TriggerCondition::Dies {
                            subject: TriggerSubject::matching(
                                Actor::Opponent,
                                CardPredicate::card_type(CardType::Artifact),
                                false,
                            ),
                            per: Per::Object,
                        },
                    ),
                    intervening_if: None,
                    program: vec![Effect::draw_cards(1.into())].into(),
                },
                Ability::Triggered {
                    condition: at_class_level(
                        3,
                        TriggerCondition::Attacks {
                            subject: TriggerSubject::any(CardPredicate::creature()),
                            per: Per::Batch,
                            attackers: AttackSize::Any,
                            attacked: Actor::Opponent,
                            attacked_kind: AttackedKind::Player,
                            nth: None,
                        },
                    ),
                    intervening_if: None,
                    program: vec![Effect::TargetClause {
                        requirement: TargetRequirement::up_to(1, attacker.clone()),
                        effects: vec![Effect::until_end_of_turn(
                            ObjectSelector::Target(attacker),
                            Modification::ModifyPt {
                                power: hand.clone(),
                                toughness: hand,
                            },
                        )],
                    }]
                    .into(),
                },
            ],
            activated_abilities: vec![
                class_level_up("{1}{G}", 2),
                class_level_up("{4}{G}", 3),
            ],
            ..Default::default()
        },
    )
}

fn does_machines() -> CardDefinition {
    let artifacts =
        TargetSpec::graveyard_card_you_own(CardPredicate::card_type(CardType::Artifact));
    let artifact = TargetSpec::permanent_you_control(CardPredicate::card_type(CardType::Artifact));
    noncreature_card(
        "tmt.does_machines",
        "989da63a-2cbd-41a9-9bbb-99f4ad1c6a25",
        "Does Machines",
        "{1}{U}",
        &[CardType::Enchantment],
        &["Class"],
        &format!("{CLASS_REMINDER}\nWhen this Class enters, mill two cards, draw two cards, then discard two cards.\n{{1}}{{U}}: Level 2\nWhen this Class becomes level 2, return up to two target artifact cards from your graveyard to your hand.\n{{4}}{{U}}: Level 3\nAt the beginning of combat on your turn, put three +1/+1 counters on target artifact you control. If it isn't a creature, it becomes a 0/0 Robot creature in addition to its other types."),
        PrintedCharacteristics {
            abilities: vec![
                Ability::enters(vec![
                    Effect::MillCards {
                        count: 2.into(),
                        target: None,
                        player: Some(PlayerSelector::You),
                    },
                    Effect::draw_cards(2.into()),
                    Effect::Discard {
                        what: ObjectSelector::You,
                        count: 2.into(),
                    },
                ]),
                Ability::Triggered {
                    condition: TriggerCondition::BecomesClassLevel(2),
                    intervening_if: None,
                    program: vec![Effect::TargetClause {
                        requirement: TargetRequirement::up_to(2, artifacts.clone()),
                        effects: vec![Effect::return_to_hand(ObjectSelector::Target(artifacts))],
                    }]
                    .into(),
                },
                Ability::Triggered {
                    condition: at_class_level(
                        3,
                        TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                    ),
                    intervening_if: None,
                    program: vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(artifact.clone()),
                        effects: counters_and_animate(&artifact, "Robot"),
                    }]
                    .into(),
                },
            ],
            activated_abilities: vec![
                class_level_up("{1}{U}", 2),
                class_level_up("{4}{U}", 3),
            ],
            ..Default::default()
        },
    )
}

/// "Put three +1/+1 counters on [target]. If it isn't a creature, it becomes
/// a 0/0 [subtype] creature in addition to its other types."
fn counters_and_animate(spec: &TargetSpec, subtype: &str) -> Vec<Effect> {
    let target = ObjectSelector::Target(spec.clone());
    // CR 608.2c: the counters go on first, so a noncreature target is not yet
    // a creature when creature-only counter triggers and replacements look.
    vec![
        Effect::put_counters(target.clone(), CounterKind::PlusOnePlusOne, 3),
        Effect::If {
            condition: Condition::not(Condition::TargetMatches {
                whose: Whose::ANY,
                another: false,
                predicate: CardPredicate::creature(),
            }),
            then: [
                Modification::BecomeCreature,
                Modification::AddSubtypes(vec![subtype.into()]),
                Modification::base_pt(Some(0), Some(0)),
            ]
            .into_iter()
            .map(|m| Effect::indefinitely(target.clone(), m))
            .collect(),
            otherwise: Vec::new(),
        },
    ]
}

fn artifact_or_creature() -> CardPredicate {
    CardPredicate {
        any_of: vec![
            CardPredicate::card_type(CardType::Artifact),
            CardPredicate::creature(),
        ],
        ..Default::default()
    }
}

fn donatello_mutant_mechanic() -> CardDefinition {
    let artifact = TargetSpec::permanent_you_control(CardPredicate::card_type(CardType::Artifact));
    let receiver = TargetSpec::permanent_you_control(artifact_or_creature());
    legendary(creature_card(
        "tmt.donatello_mutant_mechanic",
        "3271b821-8efc-49e2-96fd-c48e2b2585c6",
        "Donatello, Mutant Mechanic",
        "{3}{U}",
        &["Mutant", "Ninja", "Turtle"],
        (3, 5),
        "{T}: Put three +1/+1 counters on target artifact you control. If it isn't a creature, it becomes a 0/0 Robot creature in addition to its other types. Activate only as a sorcery.\nWhenever an artifact you control is put into a graveyard from the battlefield, if it had counters on it, put those counters on up to one target artifact or creature you control.",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::you_control(
                    CardPredicate::card_type(CardType::Artifact),
                )),
                intervening_if: Some(Condition::TriggeringHadCounters),
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, receiver.clone()),
                    effects: vec![Effect::PutCountersFrom {
                        from: ObjectSelector::Triggering,
                        on: ObjectSelector::Target(receiver),
                    }],
                }]
                .into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: tap_cost(),
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(artifact.clone()),
                    effects: counters_and_animate(&artifact, "Robot"),
                }],
                ..Default::default()
            }],
            ..Default::default()
        },
    ))
}

fn pizza_face_gastromancer() -> CardDefinition {
    let receiver = TargetSpec::permanent(artifact_or_creature());
    artifact_creature(legendary(creature_card(
        "tmt.pizza_face_gastromancer",
        "b03cf0bb-3207-4e8e-bb3f-e3e4367aa86e",
        "Pizza Face, Gastromancer",
        "{3}{B}{G}",
        &["Food", "Mutant"],
        (2, 4),
        "When Pizza Face enters, create a Food token.\nDisappear — At the beginning of your end step, if a permanent left the battlefield under your control this turn, put three +1/+1 counters on up to one other target artifact or creature. If it isn't a creature, it becomes a 0/0 Mutant creature in addition to its other types.\n{10}, {T}, Sacrifice Pizza Face: You gain 15 life.",
        PrintedCharacteristics {
            abilities: vec![
                Ability::enters(vec![Effect::create_tokens("token.food", 1)]),
                disappear_end_step(vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        another: true,
                        ..TargetRequirement::up_to(1, receiver.clone())
                    },
                    effects: counters_and_animate(&receiver, "Mutant"),
                }]),
            ],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{10}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                ],
                effects: vec![Effect::gain_life(15)],
                ..Default::default()
            }],
            ..Default::default()
        },
    )))
}

fn ninja_teen() -> CardDefinition {
    noncreature_card(
        "tmt.ninja_teen",
        "0825a28f-f60b-4f80-83e3-cad6f9b266ce",
        "Ninja Teen",
        "{2}{B}",
        &[CardType::Enchantment],
        &["Class"],
        &format!("{CLASS_REMINDER}\nWhenever a creature you control leaves the battlefield, each opponent loses 1 life.\n{{1}}{{B}}: Level 2\nCreatures you control get +1/+0 and have menace.\n{{B}}: Level 3\nCreature cards in your graveyard have sneak {{3}}{{B}}.\nYou may cast creature spells from your graveyard using their sneak abilities."),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::LeavesTheBattlefield {
                    subject: TriggerSubject::you_control(CardPredicate::creature()),
                    to: None,
                },
                intervening_if: None,
                program: vec![Effect::LoseLife {
                    player: PlayerSelector::EachOpponent,
                    amount: 1.into(),
                }]
                .into(),
            }],
            statics: vec![StaticAbility::continuous(
                StaticScope::you_control(CardPredicate::creature()),
                Some(Condition::SourceClassLevelAtLeast(2)),
                vec![
                    Modification::pump(1, 0),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Menace])),
                ],
            ),
            StaticAbility::PlayPermission(Arc::new(StaticPlay {
                keyword: Some(PlayKeyword::Sneak),
                ..StaticPlay::new(
                    PlayScope::Zone {
                        zone: ZoneType::Graveyard,
                        owner: Actor::You,
                    },
                    PlayTerms {
                        predicate: CardPredicate::creature(),
                        flash: true,
                        condition: Some(Condition::SourceClassLevelAtLeast(3)),
                        cost: PlayCost::Sneak(Some(ManaCost::parse("{3}{B}"))),
                        ..PlayTerms::default()
                    },
                )
            })),
            StaticAbility::PlayPermission(Arc::new(StaticPlay {
                keyword: Some(PlayKeyword::Sneak),
                ..StaticPlay::new(
                    PlayScope::Zone {
                        zone: ZoneType::Graveyard,
                        owner: Actor::You,
                    },
                    PlayTerms {
                        predicate: CardPredicate::creature(),
                        flash: true,
                        condition: Some(Condition::SourceClassLevelAtLeast(3)),
                        cost: PlayCost::Sneak(None),
                        ..PlayTerms::default()
                    },
                )
            }))],
            activated_abilities: vec![
                class_level_up("{1}{B}", 2),
                class_level_up("{B}", 3),
            ],
            ..Default::default()
        },
    )
}

fn cowabunga() -> CardDefinition {
    spell_card(
        "tmt.cowabunga",
        "0ffce972-bed9-445a-a9a0-4816f156d88d",
        "Cowabunga!",
        "{G}",
        CardType::Sorcery,
        "Look at the top four cards of your library. You may reveal a Mutant, Ninja, Turtle, or land card from among them and put it into your hand. Put the rest on the bottom of your library in a random order.",
        vec![Effect::look_at_top(
            4,
            CardPredicate {
                any_of: vec![
                    CardPredicate::subtype("Mutant"),
                    CardPredicate::subtype("Ninja"),
                    CardPredicate::subtype("Turtle"),
                    CardPredicate::land(),
                ],
                ..Default::default()
            },
            0,
            1,
            Effect::move_to(ObjectSelector::Selected, ZoneType::Hand),
            LibraryEnd::BottomRandom,
        )],
    )
}

fn henchbots() -> CardDefinition {
    artifact_creature(creature_card(
        "tmt.henchbots",
        "d77aa46e-fa57-4427-b0a3-0a957dc994dc",
        "Henchbots",
        "{4}",
        &["Robot"],
        (2, 3),
        "When this creature enters, exile target tapped creature an opponent controls until this creature leaves the battlefield.",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::exile_until_source_leaves(
                TargetSpec::permanent_opponent_controls(CardPredicate {
                    tapped: true,
                    ..CardPredicate::creature()
                }),
                1,
            )])],
            ..Default::default()
        },
    ))
}

fn tunnel_rats() -> CardDefinition {
    creature_card(
        "tmt.tunnel_rats",
        "70faf7d8-008a-454a-a21b-702aa661b8f9",
        "Tunnel Rats",
        "{1}{B}",
        &["Rat"],
        (2, 2),
        "{4}{B}: Return this card from your graveyard to the battlefield tapped.",
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{4}{B}"),
                effects: vec![Effect::put_onto_battlefield(ObjectSelector::This, true)],
                ..Default::default()
            }],
            ..Default::default()
        },
    )
}

fn nobody() -> CardDefinition {
    let spec = TargetSpec::permanent_you_control(CardPredicate::card_type(CardType::Artifact));
    artifact_creature(creature_card(
        "tmt.nobody",
        "0966b8ff-61d3-4394-a357-97c35f042a29",
        "Nobody",
        "{1}{U/R}{U/R}",
        &["Human", "Hero"],
        (3, 2),
        "When this creature enters, return up to one other target artifact you control to its owner's hand. Scry 1. (Look at the top card of your library. You may put that card on the bottom.)",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![
                Effect::TargetClause {
                    requirement: TargetRequirement {
                        another: true,
                        ..TargetRequirement::up_to(1, spec.clone())
                    },
                    effects: vec![Effect::return_to_hand(ObjectSelector::Target(spec))],
                },
                Effect::Scry { count: 1 },
            ])],
            ..Default::default()
        },
    ))
}

fn ragamuffin_raptor() -> CardDefinition {
    let spec = TargetSpec::graveyard_card_you_own(CardPredicate {
        any_of: vec![CardPredicate::creature(), CardPredicate::subtype("Food")],
        ..Default::default()
    });
    creature_card(
        "tmt.ragamuffin_raptor",
        "2edc1d40-3154-4ec0-88c7-faf35fd5e560",
        "Ragamuffin Raptor",
        "{4}{G}",
        &["Dinosaur"],
        (4, 3),
        "When this creature enters, return up to one target creature or Food card from your graveyard to your hand.",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, spec.clone()),
                effects: vec![Effect::return_to_hand(ObjectSelector::Target(spec))],
            }])],
            ..Default::default()
        },
    )
}

fn mouser_attack() -> CardDefinition {
    let spec = TargetSpec::creature();
    let mode_two = vec![Effect::TargetClause {
        requirement: TargetRequirement::one(spec.clone()),
        effects: Effect::pump_and_grant_until_end_of_turn(
            ObjectSelector::Target(spec),
            3,
            0,
            Keyword::FirstStrike,
        ),
    }];
    spell_card(
        "tmt.mouser_attack",
        "058490f4-0ada-45e6-b4f0-e433537f52d6",
        "Mouser Attack!",
        "{1}{R}",
        CardType::Instant,
        "Choose one —\n• Create a 1/1 colorless Robot artifact creature token.\n• Target creature gets +3/+0 and gains first strike until end of turn.",
        vec![Effect::Modal(Modes {
            modes: vec![vec![Effect::create_tokens("token.robot_1_1", 1)], mode_two],
            ..Default::default()
        })],
    )
}

fn lessons_from_life() -> CardDefinition {
    spell_card(
        "tmt.lessons_from_life",
        "0f886117-aff3-4db7-9cf5-7cbe94c8cd02",
        "Lessons from Life",
        "{2}{G}{U}",
        CardType::Sorcery,
        "Draw three cards. You may put a land card from your hand onto the battlefield tapped.",
        vec![
            Effect::draw_cards(3.into()),
            Effect::SelectCards {
                from: ObjectSelector::Zone(ZoneType::Hand),
                predicate: CardPredicate::land(),
                max_mana_value: None,
                max_total_mana_value: None,
                slots: Vec::new(),
                min: 0,
                max: 1.into(),
                may: false,
                distinct_names: false,
                random: false,
                effects: vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                if_declined: Vec::new(),
            },
        ],
    )
}

fn sally_pride_lioness_leader() -> CardDefinition {
    legendary(creature_card(
        "tmt.sally_pride_lioness_leader",
        "bcd8ee6b-7142-4548-8b7a-691a36411851",
        "Sally Pride, Lioness Leader",
        "{3}{W}{W}",
        &["Cat", "Mutant", "Rebel"],
        (2, 4),
        "When Sally Pride enters, create X 2/2 red Mutant creature tokens, where X is the number of nontoken creatures you control.\nWhenever Sally Pride attacks, put a +1/+1 counter on each creature you control.",
        PrintedCharacteristics {
            abilities: vec![
                Ability::enters(vec![Effect::create_tokens(
                    "token.mutant_2_2_r",
                    ObjectSelector::each_you_control(CardPredicate {
                        token: false,
                        ..CardPredicate::creature()
                    })
                    .count(),
                )]),
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    program: vec![Effect::put_counters(
                        ObjectSelector::each_you_control(CardPredicate::creature()),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )]
                    .into(),
                },
            ],
            ..Default::default()
        },
    ))
}

fn featherbrained_filcher() -> CardDefinition {
    creature_card(
        "tmt.featherbrained_filcher",
        "78c55706-4d00-4b97-965c-0b2d0963e59d",
        "Featherbrained Filcher",
        "{W}",
        &["Bird", "Mutant"],
        (0, 2),
        "Flying\nWhen this creature leaves the battlefield, create a Food token. (It's an artifact with \"{2}, {T}, Sacrifice this token: You gain 3 life.\")",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::LeavesTheBattlefield {
                    subject: TriggerSubject::This,
                    to: None,
                },
                intervening_if: None,
                program: vec![Effect::create_tokens("token.food", 1)].into(),
            }],
            ..Default::default()
        },
    )
}

fn shredders_revenge() -> CardDefinition {
    let player = || PlayerSelector::Target(Box::new(TargetSpec::player()));
    spell_card(
        "tmt.shredders_revenge",
        "72fadf47-2e0b-4b24-b1bc-7c86780716b6",
        "Shredder's Revenge",
        "{2}{B}",
        CardType::Sorcery,
        "Choose one —\n• Target player discards two cards.\n• Target player draws two cards and loses 2 life.",
        vec![Effect::choose_one(vec![
            vec![Effect::ForPlayer {
                player: player(),
                effects: vec![Effect::Discard {
                    what: ObjectSelector::You,
                    count: 2.into(),
                }],
            }],
            vec![
                Effect::DrawCards {
                    who: player(),
                    count: 2.into(),
                },
                Effect::LoseLife {
                    player: player(),
                    amount: 2.into(),
                },
            ],
        ])],
    )
}

fn south_wind_avatar() -> CardDefinition {
    creature_card(
        "tmt.south_wind_avatar",
        "c17bc07c-7147-4c84-aa0b-8a0865fba94e",
        "South Wind Avatar",
        "{3}{B}",
        &["Snake", "Spirit", "Avatar"],
        (3, 4),
        "Deathtouch\nWhenever another creature you control dies, you gain life equal to its toughness.\nWhenever you gain life, each opponent loses 1 life.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::another_you_control(
                        CardPredicate::creature(),
                    )),
                    intervening_if: None,
                    program: vec![Effect::gain_life(
                        ObjectSelector::Triggering
                            .property(ObjectProperty::Toughness, Aggregate::Sum),
                    )]
                    .into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::GainsLife {
                        who: Actor::You,
                        nth: None,
                    },
                    intervening_if: None,
                    program: vec![Effect::LoseLife {
                        player: PlayerSelector::EachOpponent,
                        amount: 1.into(),
                    }]
                    .into(),
                },
            ],
            ..Default::default()
        },
    )
}

fn north_wind_avatar() -> CardDefinition {
    creature_card(
        "tmt.north_wind_avatar",
        "41439cfe-bb3e-42f3-9d81-de9db537ce68",
        "North Wind Avatar",
        "{2}{U}{U}{R}",
        &["Dragon", "Spirit", "Avatar"],
        (5, 5),
        "Flying\nWhen this creature enters, if you cast it, you may put a card you own from outside the game into your hand.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::WasCast {
                    condition: Box::new(TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                        per: Per::Object,
                    }),
                },
                intervening_if: None,
                program: vec![Effect::SelectCards {
                    from: ObjectSelector::OutsideGame,
                    predicate: CardPredicate::default(),
                    max_total_mana_value: None,
                    slots: Vec::new(),
                    max_mana_value: None,
                    min: 1,
                    max: 1.into(),
                    may: true,
                    distinct_names: false,
                    random: false,
                    effects: vec![Effect::move_to(ObjectSelector::Selected, ZoneType::Hand)],
                    if_declined: Vec::new(),
                }]
                .into(),
            }],
            ..Default::default()
        },
    )
}

fn turtles_forever() -> CardDefinition {
    let legend = CardPredicate {
        supertype: Some("Legendary".into()),
        ..CardPredicate::creature()
    };
    CardDefinition {
        key: "tmt.turtles_forever",
        scryfall_id: "f0db974a-3289-4727-9aaf-e9cca9113c87",
        printed: PrintedCharacteristics {
            name: "Turtles Forever".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "Search your library and/or outside the game for exactly four legendary creature cards you own with different names, then reveal those cards. An opponent chooses two of them. Put the chosen cards into your hand and shuffle the rest into your library.".into(),
            spell_effects: vec![Effect::SelectCards {
                from: ObjectSelector::Union(vec![
                    ObjectSelector::Zone(ZoneType::Library),
                    ObjectSelector::OutsideGame,
                ]),
                predicate: legend,
                max_total_mana_value: None,
                slots: Vec::new(),
                max_mana_value: None,
                min: 4,
                max: 4.into(),
                may: true,
                distinct_names: true,
                random: false,
                effects: vec![Effect::OpponentChoosesRevealed {
                    from: ObjectSelector::Selected,
                    count: 2,
                    effects: vec![
                        Effect::move_to(ObjectSelector::Selected, ZoneType::Hand),
                        Effect::ShuffleIntoLibrary {
                            player: PlayerSelector::You,
                            what: ObjectSelector::Unselected,
                        },
                    ],
                }],
                if_declined: vec![Effect::ShuffleLibrary],
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mouser_foundry() -> CardDefinition {
    let robot = || Ability::Triggered {
        condition: TriggerCondition::LeavesTheBattlefield {
            subject: TriggerSubject::This,
            to: None,
        },
        intervening_if: None,
        program: vec![Effect::create_tokens("token.robot_1_1", 1)].into(),
    };
    let mut card = spell_card(
        "tmt.mouser_foundry",
        "8aae3bd6-a935-44a5-aa4d-a525b00cbf50",
        "Mouser Foundry",
        "{1}{R}",
        CardType::Artifact,
        "When this artifact enters or leaves the battlefield, create a 1/1 colorless Robot artifact creature token.\n{4}{R}, Sacrifice this artifact: It deals 3 damage to target creature.",
        Vec::new(),
    );
    let spec = TargetSpec::creature();
    card.printed.abilities = vec![
        Ability::enters(vec![Effect::create_tokens("token.robot_1_1", 1)]),
        robot(),
    ];
    card.printed.activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{4}{R}"),
        costs: vec![PaymentCost::source(How::Sacrificed)],
        effects: vec![Effect::TargetClause {
            requirement: TargetRequirement::one(spec.clone()),
            effects: vec![Effect::deal_damage(3, ObjectSelector::Target(spec))],
        }],
        ..Default::default()
    }];
    card
}

fn sewer_veillance_cam() -> CardDefinition {
    let spec = TargetSpec::creature();
    let tap_or_untap = || {
        vec![Effect::TargetClause {
            requirement: TargetRequirement::one(spec.clone()),
            effects: vec![Effect::choose_one(vec![
                vec![Effect::tap(ObjectSelector::Target(spec.clone()))],
                vec![Effect::untap(ObjectSelector::Target(spec.clone()))],
                vec![],
            ])],
        }]
    };
    let mut card = spell_card(
        "tmt.sewer_veillance_cam",
        "ab47a37b-b66d-4f70-9bf0-4d5ed6b518f3",
        "Sewer-veillance Cam",
        "{U}",
        CardType::Artifact,
        "Flash\nWhen this artifact enters or leaves the battlefield, you may tap or untap target creature.\n{3}{U}, Sacrifice this artifact: Draw two cards.",
        Vec::new(),
    );
    card.printed.keywords = Keywords::of(&[Keyword::Flash]);
    card.printed.abilities = vec![
        Ability::enters(tap_or_untap()),
        Ability::Triggered {
            condition: TriggerCondition::LeavesTheBattlefield {
                subject: TriggerSubject::This,
                to: None,
            },
            intervening_if: None,
            program: tap_or_untap().into(),
        },
    ];
    card.printed.activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{3}{U}"),
        costs: vec![PaymentCost::source(How::Sacrificed)],
        effects: vec![Effect::draw_cards(2.into())],
        ..Default::default()
    }];
    card
}

fn manhole_missile() -> CardDefinition {
    let spec = TargetSpec::creature();
    spell_card(
        "tmt.manhole_missile",
        "243e392b-48b0-4e90-ae22-9a696f45e878",
        "Manhole Missile",
        "{1}{R}",
        CardType::Instant,
        "Manhole Missile deals 3 damage to target creature. You may put a card from your hand on the bottom of your library. If you do, draw a card.",
        vec![
            Effect::TargetClause {
                requirement: TargetRequirement::one(spec.clone()),
                effects: vec![Effect::deal_damage(3, ObjectSelector::Target(spec))],
            },
            Effect::select_cards(
                ObjectSelector::Zone(ZoneType::Hand),
                CardPredicate::default(),
                0,
                1.into(),
                vec![
                    Effect::put_in_library(ObjectSelector::Selected, LibraryEnd::Bottom),
                    Effect::if_you_do(vec![Effect::draw_cards(1.into())]),
                ],
                Vec::new(),
            ),
        ],
    )
}

fn tainted_treats() -> CardDefinition {
    let spec = TargetSpec::permanent(CardPredicate {
        any_of: vec![
            CardPredicate::creature(),
            CardPredicate::card_type(CardType::Artifact),
        ],
        ..Default::default()
    });
    spell_card(
        "tmt.tainted_treats",
        "fa684608-ecd3-43e2-99a1-71318f133e29",
        "Tainted Treats",
        "{1}{B}{G}",
        CardType::Instant,
        "Destroy target artifact or creature. If its mana value was 4 or less, create a Food token. (It's an artifact with \"{2}, {T}, Sacrifice this token: You gain 3 life.\")",
        vec![Effect::TargetClause {
            requirement: TargetRequirement::one(spec.clone()),
            effects: vec![
                Effect::destroy(ObjectSelector::Target(spec.clone())),
                Effect::If {
                    condition: Condition::compare(
                        ObjectSelector::Target(spec).property(ObjectProperty::ManaValue, Aggregate::Sum),
                        CompareOp::Le,
                        4,
                    ),
                    then: vec![Effect::create_tokens("token.food", 1)],
                    otherwise: Vec::new(),
                },
            ],
        }],
    )
}

fn paramecia_coloniex() -> CardDefinition {
    creature_card(
        "tmt.paramecia_coloniex",
        "654e2646-78ac-4b08-bed1-3c71355d55fc",
        "Paramecia Coloniex",
        "{1}{B}",
        &["Zombie", "Worm"],
        (2, 2),
        "When this creature enters, mill three cards. (Put the top three cards of your library into your graveyard.)\nWhen this creature dies, you may exile it. When you do, put target creature card from your graveyard on top of your library.",
        PrintedCharacteristics {
            abilities: vec![
                Ability::enters(vec![Effect::MillCards {
                    count: 3.into(),
                    target: None,
                    player: Some(PlayerSelector::You),
                }]),
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::This),
                    intervening_if: None,
                    program: vec![Effect::select_cards(
                        ObjectSelector::This,
                        CardPredicate::default(),
                        0,
                        1.into(),
                        vec![
                            Effect::exile(ObjectSelector::Selected),
                            Effect::if_you_do(vec![Effect::select_cards(
                                ObjectSelector::Zone(ZoneType::Graveyard),
                                CardPredicate::creature(),
                                1,
                                1.into(),
                                vec![Effect::put_in_library(
                                    ObjectSelector::Selected,
                                    LibraryEnd::Top,
                                )],
                                Vec::new(),
                            )]),
                        ],
                        Vec::new(),
                    )]
                    .into(),
                },
            ],
            ..Default::default()
        },
    )
}

fn courier_of_comestibles() -> CardDefinition {
    creature_card(
        "tmt.courier_of_comestibles",
        "53f5f704-2265-42bb-bff5-fd9d85bc2bfb",
        "Courier of Comestibles",
        "{1}{G}",
        &["Human", "Citizen"],
        (1, 2),
        "When this creature enters, you may search your library for a Food card, reveal it, put it into your hand, then shuffle. If you don't put a card into your hand this way, create a Food token. (It's an artifact with \"{2}, {T}, Sacrifice this token: You gain 3 life.\")",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![
                Effect::search_library(
                    CardPredicate::subtype("Food"),
                    1.into(),
                    vec![Effect::move_to(ObjectSelector::Selected, ZoneType::Hand)],
                ),
                Effect::If {
                    condition: Condition::Moved,
                    then: Vec::new(),
                    otherwise: vec![Effect::create_tokens("token.food", 1)],
                },
            ])],
            ..Default::default()
        },
    )
}

fn everything_pizza() -> CardDefinition {
    let any = TargetSpec::any_target();
    let creature = TargetSpec::creature();
    let player = || PlayerSelector::Target(Box::new(TargetSpec::player()));
    let mut card = spell_card(
        "tmt.everything_pizza",
        "df2cdaa5-9ea0-4aa5-89d3-9edf40fa2a39",
        "Everything Pizza",
        "{2}",
        CardType::Artifact,
        "When this artifact enters, search your library for a basic land card, reveal it, put it into your hand, then shuffle.\n{2}{W}{U}{B}{R}{G}, {T}, Sacrifice this artifact: Target player gains 3 life and draws a card. Each of your opponents discards a card. This artifact deals 3 damage to any target. Put three +1/+1 counters on up to one target creature.",
        Vec::new(),
    );
    card.printed.subtypes = vec!["Food".into()];
    card.printed.abilities = vec![Ability::enters(vec![Effect::search_library(
        CardPredicate::basic_land(),
        1.into(),
        vec![Effect::move_to(ObjectSelector::Selected, ZoneType::Hand)],
    )])];
    card.printed.activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{2}{W}{U}{B}{R}{G}"),
        costs: vec![
            PaymentCost::source(How::Tapped),
            PaymentCost::source(How::Sacrificed),
        ],
        effects: vec![
            Effect::ForPlayer {
                player: player(),
                effects: vec![Effect::gain_life(3), Effect::draw_cards(1.into())],
            },
            Effect::ForPlayer {
                player: PlayerSelector::EachOpponent,
                effects: vec![Effect::discard()],
            },
            Effect::TargetClause {
                requirement: TargetRequirement::one(any.clone()),
                effects: vec![Effect::deal_damage(3, ObjectSelector::Target(any))],
            },
            Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, creature.clone()),
                effects: vec![Effect::put_counters(
                    ObjectSelector::Target(creature),
                    CounterKind::PlusOnePlusOne,
                    3,
                )],
            },
        ],
        ..Default::default()
    }];
    card
}

fn go_ninja_go() -> CardDefinition {
    let mine = TargetSpec::creature_you_control();
    let theirs = TargetSpec::creature_opponent_controls();
    let greatest = ObjectSelector::each_you_control(CardPredicate::creature())
        .property(ObjectProperty::Power, Aggregate::Max);
    spell_card(
        "tmt.go_ninja_go",
        "90e68cd8-ea76-4bd1-9199-474da9c3e8bf",
        "Go Ninja Go",
        "{R}{W}",
        CardType::Sorcery,
        "Choose one or both —\n• Exile target creature you control, then return it to the battlefield under its owner's control.\n• Go Ninja Go deals damage equal to the greatest power among creatures you control to target creature an opponent controls.",
        vec![Effect::Modal(Modes {
            min: 1,
            up_to: Some(2.into()),
            modes: vec![
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(mine.clone()),
                    effects: vec![
                        Effect::exile(ObjectSelector::Target(mine)),
                        Effect::return_to_owner(ObjectSelector::Moved, false, None),
                    ],
                }],
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(theirs.clone()),
                    effects: vec![Effect::deal_damage(greatest, ObjectSelector::Target(theirs))],
                }],
            ],
            ..Default::default()
        })],
    )
}

fn casey_jones_jury_rig_justiciar() -> CardDefinition {
    legendary(creature_card(
        "tmt.casey_jones_jury_rig_justiciar",
        "808a5bc0-0999-47cf-854c-30db6277efe5",
        "Casey Jones, Jury-Rig Justiciar",
        "{1}{R}",
        &["Human", "Berserker"],
        (2, 1),
        "Haste\nWhen Casey Jones enters, look at the top four cards of your library. You may reveal an artifact card from among them and put it into your hand. Put the rest on the bottom of your library in a random order.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Haste]),
            abilities: vec![Ability::enters(vec![Effect::look_at_top(
                4,
                CardPredicate::card_type(CardType::Artifact),
                0,
                1,
                Effect::move_to(ObjectSelector::Selected, ZoneType::Hand),
                LibraryEnd::BottomRandom,
            )])],
            ..Default::default()
        },
    ))
}

fn casey_jones_vigilante() -> CardDefinition {
    legendary(creature_card(
        "tmt.casey_jones_vigilante",
        "a6a3258d-2e9b-4862-b2e3-bbfae9bd4d33",
        "Casey Jones, Vigilante",
        "{1}{R}{R}",
        &["Human", "Berserker"],
        (4, 3),
        "When Casey Jones enters, draw three cards. At the beginning of your next upkeep, discard three cards at random.",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![
                Effect::draw_cards(3.into()),
                Effect::when_next(
                    DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                        TurnStep::Upkeep,
                        Actor::You,
                    ))),
                    ObjectSelector::This,
                    vec![Effect::discard_at_random(ObjectSelector::Zone(ZoneType::Hand), 3)],
                ),
            ])],
            ..Default::default()
        },
    ))
}

fn old_hob_alleycat_blues() -> CardDefinition {
    let attacking_token = TargetSpec::permanent(CardPredicate {
        attacking: true,
        token: true,
        ..CardPredicate::creature()
    });
    let mut card = legendary(creature_card(
        "tmt.old_hob_alleycat_blues",
        "1515eed9-3b21-42f0-ab57-de5df19317af",
        "Old Hob, Alleycat Blues",
        "{4}{R}",
        &["Cat", "Mutant", "Rebel"],
        (4, 4),
        "At the beginning of combat on your turn, create a 2/2 red Mutant creature token. It gains haste until end of turn. Destroy it at the beginning of the next end step.\n{1}{W}: Target attacking creature token gains indestructible until end of turn.",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![
                    Effect::create_tokens("token.mutant_2_2_r", 1),
                    Effect::until_end_of_turn(
                        ObjectSelector::CreatedThisWay,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                    ),
                    Effect::when_next(
                        DelayedEvent::EndStep { your_turn: false },
                        ObjectSelector::CreatedThisWay,
                        vec![Effect::destroy(ObjectSelector::Remembered)],
                    ),
                ]
                .into(),
            }],
            ..Default::default()
        },
    ));
    card.printed.activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{1}{W}"),
        effects: vec![Effect::TargetClause {
            requirement: TargetRequirement::one(attacking_token.clone()),
            effects: vec![Effect::until_end_of_turn(
                ObjectSelector::Target(attacking_token),
                Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
            )],
        }],
        ..Default::default()
    }];
    card
}

fn don_and_leo_problem_solvers() -> CardDefinition {
    let artifact = TargetSpec::permanent_you_control(CardPredicate::card_type(CardType::Artifact));
    let creature = TargetSpec::creature_you_control();
    legendary(creature_card(
        "tmt.don_and_leo_problem_solvers",
        "d239beaf-4f5b-494e-be5c-ffa8b6e28bde",
        "Don & Leo, Problem Solvers",
        "{3}{W/U}{W/U}",
        &["Mutant", "Ninja", "Turtle"],
        (4, 6),
        "Vigilance\nAt the beginning of your end step, exile up to one target artifact you control and up to one target creature you control. Then return them to the battlefield under their owners' control.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: None,
                program: vec![
                    Effect::TargetClause {
                        requirement: TargetRequirement::up_to(1, artifact),
                        effects: Vec::new(),
                    },
                    Effect::TargetClause {
                        requirement: TargetRequirement::up_to(1, creature),
                        effects: Vec::new(),
                    },
                    Effect::exile(ObjectSelector::AllTargets),
                    Effect::return_to_owner(ObjectSelector::Moved, false, None),
                ]
                .into(),
            }],
            ..Default::default()
        },
    ))
}

fn broadcast_takeover() -> CardDefinition {
    let theirs = || {
        ObjectSelector::each(ObjectClause::permanent_opponent_controls(
            CardPredicate::card_type(CardType::Artifact),
        ))
    };
    spell_card(
        "tmt.broadcast_takeover",
        "e640e930-0907-40f2-9015-88f8c1e8ee5c",
        "Broadcast Takeover",
        "{2}{R}{R}{R}",
        CardType::Sorcery,
        "Gain control of all artifacts your opponents control until end of turn. Untap them. They gain haste until end of turn.",
        vec![
            Effect::Remember { what: theirs() },
            Effect::GainControl {
                what: ObjectSelector::Remembered,
                player: PlayerSelector::You,
                duration: managym_state::effect::EffectDuration::EndOfTurn,
            },
            Effect::untap(ObjectSelector::Remembered),
            Effect::until_end_of_turn(
                ObjectSelector::Remembered,
                Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
            ),
        ],
    )
}

fn lita_little_orphan_amphibian() -> CardDefinition {
    legendary(creature_card(
        "tmt.lita_little_orphan_amphibian",
        "9fbaabb5-e981-4cbf-888c-46449412711f",
        "Lita, Little Orphan Amphibian",
        "{1}{W}",
        &["Mutant", "Ninja", "Turtle"],
        (2, 1),
        "Alliance — Whenever another creature you control enters, choose one that hasn't been chosen this turn.\n• Put a +1/+1 counter on Lita.\n• Create a Food token. (It's an artifact with \"{2}, {T}, Sacrifice this token: You gain 3 life.\")\n• Scry 1.",
        PrintedCharacteristics {
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(CardPredicate::creature()),
                TriggerProgram::Modes(Modes {
                    unchosen_this_turn: true,
                    modes: vec![
                        vec![Effect::put_counters(
                            ObjectSelector::This,
                            CounterKind::PlusOnePlusOne,
                            1,
                        )],
                        vec![Effect::create_tokens("token.food", 1)],
                        vec![Effect::Scry { count: 1 }],
                    ],
                    ..Default::default()
                }),
            )],
            ..Default::default()
        },
    ))
}

fn northampton_farm() -> CardDefinition {
    let mine = TargetSpec::permanent_you_own(CardPredicate::creature());
    let mut card = spell_card(
        "tmt.northampton_farm",
        "dbca168e-095f-4fbc-88f8-3048d83caf94",
        "Northampton Farm",
        "{0}",
        CardType::Land,
        "{T}: Add {C}.\n{1}, {T}: Exile target creature you own.\n{2}, {T}, Sacrifice this land: Return a creature card exiled with this land to the battlefield under your control. Return each other card exiled with this land to its owner's hand.",
        Vec::new(),
    );
    card.printed.mana_cost = None;
    card.printed.mana_abilities = vec![ManaAbility {
        mana: Mana::parse("C"),
    }];
    card.printed.activated_abilities = vec![
        ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("{1}"),
            costs: tap_cost(),
            effects: vec![Effect::TargetClause {
                requirement: TargetRequirement::one(mine.clone()),
                effects: vec![Effect::exile_linked(
                    ObjectSelector::Target(mine),
                    LinkedExile::WithSource,
                )],
            }],
            ..Default::default()
        },
        ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("{2}"),
            costs: vec![
                PaymentCost::source(How::Tapped),
                PaymentCost::source(How::Sacrificed),
            ],
            effects: vec![
                Effect::select_cards(
                    ObjectSelector::ExiledWithSource,
                    CardPredicate::creature(),
                    1,
                    1.into(),
                    vec![Effect::put_onto_battlefield(
                        ObjectSelector::Selected,
                        false,
                    )],
                    Vec::new(),
                ),
                Effect::return_to_hand(ObjectSelector::ExiledWithSource),
            ],
            ..Default::default()
        },
    ];
    card
}

fn turtles_in_time() -> CardDefinition {
    spell_card(
        "tmt.turtles_in_time",
        "bdb3efe7-7b12-4503-83e9-7977eb099db5",
        "Turtles in Time",
        "{5}{U}{U}",
        CardType::Sorcery,
        "Return all creatures to their owners' hands. Each player may shuffle their hand and graveyard into their library, then each player who does draws seven cards.\nExile Turtles in Time.",
        vec![
            Effect::return_to_hand(ObjectSelector::each(ObjectClause::creature())),
            Effect::EachPlayerMay {
                effects: vec![
                    Effect::ForPlayer {
                        player: PlayerSelector::Accepting,
                        effects: vec![Effect::ShuffleIntoLibrary {
                            player: PlayerSelector::You,
                            what: ObjectSelector::Union(vec![
                                ObjectSelector::Zone(ZoneType::Hand),
                                ObjectSelector::graveyard(Actor::You, CardPredicate::default()),
                            ]),
                        }],
                    },
                    Effect::DrawCards {
                        who: PlayerSelector::Accepting,
                        count: 7.into(),
                    },
                ],
            },
            Effect::exile(ObjectSelector::This),
        ],
    )
}

fn kitsune_dragons_daughter() -> CardDefinition {
    let creature = TargetSpec::creature();
    let exchange = || {
        vec![
            Effect::TargetClause {
                requirement: TargetRequirement::another(creature.clone()),
                effects: vec![],
            },
            Effect::TargetClause {
                requirement: TargetRequirement {
                    another: true,
                    relation: Some(TargetRelation::DifferentControllerFrom(0)),
                    ..TargetRequirement::one(creature.clone())
                },
                // "You may": the catalog's zero-cost optional payment.
                effects: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::default()),
                    if_paid: vec![Effect::ExchangeControl {
                        what: ObjectSelector::AllTargets,
                    }],
                    if_declined: vec![],
                }],
            },
        ]
    };
    legendary(creature_card(
        "tmt.kitsune_dragons_daughter",
        "a87a9257-4535-4286-8b59-a842ac45d05e",
        "Kitsune, Dragon's Daughter",
        "{4}{U}{U}",
        &["Fox", "Warlock", "Avatar"],
        (6, 6),
        "Vigilance\nWhenever Kitsune enters or deals combat damage to a player, you may exchange control of two other target creatures controlled by different players.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![
                Ability::enters(exchange()),
                combat_damage_to_player(exchange()),
            ],
            ..Default::default()
        },
    ))
}

fn koya_death_from_above() -> CardDefinition {
    let spec = TargetSpec::creature();
    legendary(creature_card(
        "tmt.koya_death_from_above",
        "7a4f1ccc-2225-4cd0-abef-0eb7a8eae9cf",
        "Koya, Death from Above",
        "{2}{W}",
        &["Mutant", "Ninja", "Bird"],
        (2, 1),
        "Flying\nWhen Koya enters, exile up to one other target creature. At the beginning of the next end step, you may pay {3}{B}. If you don't, return that card to the battlefield under its owner's control.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    another: true,
                    ..TargetRequirement::up_to(1, spec.clone())
                },
                effects: vec![
                    Effect::exile(ObjectSelector::Target(spec)),
                    Effect::when_next(
                        DelayedEvent::EndStep { your_turn: false },
                        ObjectSelector::Moved,
                        vec![Effect::OptionalPayment {
                            cost: PaymentCost::Mana(ManaCost::parse("{3}{B}")),
                            if_paid: vec![],
                            if_declined: vec![Effect::return_to_owner(
                                ObjectSelector::Remembered,
                                false,
                                None,
                            )],
                        }],
                    ),
                ],
            }])],
            ..Default::default()
        },
    ))
}

fn chrome_dome() -> CardDefinition {
    let artifact = TargetSpec::permanent_you_control(CardPredicate::card_type(CardType::Artifact));
    let mut card = creature_card(
        "tmt.chrome_dome",
        "994a01eb-2689-49e7-be23-0713da9da9a8",
        "Chrome Dome",
        "{2}",
        &["Robot", "Ninja"],
        (1, 3),
        "Other artifact creatures you control get +1/+0.\n{5}: Create a token that's a copy of another target artifact you control. That token gains haste. Sacrifice it at the beginning of the next end step.",
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::other_you_control(artifact_creature_predicate()),
                None,
                vec![Modification::pump(1, 0)],
            )],
            ..Default::default()
        },
    );
    card.printed.types = CardTypes::new([CardType::Artifact, CardType::Creature]);
    card.printed.activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{5}"),
        effects: vec![Effect::TargetClause {
            requirement: TargetRequirement::another(artifact.clone()),
            effects: vec![
                Effect::CreateTokenCopy {
                    count: 1.into(),
                    of: ObjectSelector::Target(artifact),
                    exceptions: vec![],
                    tapped: false,
                    tapped_and_attacking: false,
                },
                Effect::ApplyContinuous {
                    affected: ObjectSelector::CreatedThisWay,
                    modification: Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                    duration: managym_state::effect::EffectDuration::Indefinite,
                },
                Effect::when_next(
                    DelayedEvent::EndStep { your_turn: false },
                    ObjectSelector::CreatedThisWay,
                    vec![Effect::Sacrifice {
                        who: PlayerSelector::You,
                        what: ObjectSelector::Remembered,
                        optional: false,
                        exploit: false,
                    }],
                ),
            ],
        }],
        ..Default::default()
    }];
    card
}

fn the_neutrinos() -> CardDefinition {
    let mine = TargetSpec::permanent_you_own(CardPredicate::creature());
    legendary(creature_card(
        "tmt.the_neutrinos",
        "1308dadc-08a9-40bd-98a4-fb66d792e27d",
        "The Neutrinos",
        "{2}{R}{W}",
        &["Elf", "Rebel"],
        (2, 4),
        "Flying\nAlliance — Whenever another creature you control enters, The Neutrinos get +1/+0 until end of turn.\nWhenever The Neutrinos attack, exile up to one target creature you own, then return it to the battlefield under your control tapped and attacking.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![
                alliance_pump_self(),
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    program: vec![Effect::TargetClause {
                        requirement: TargetRequirement::up_to(1, mine.clone()),
                        effects: vec![
                            Effect::exile(ObjectSelector::Target(mine)),
                            Effect::Move {
                                unrevealed: false,
                                face_down: false,
                                library_end: None,
                                what: ObjectSelector::Moved,
                                to: ZoneType::Battlefield,
                                tapped: true,
                                transformed: false,
                                attacking: true,
                                under: None,
                                with_counter: None,
                                entry_modifications: Vec::new(),
                                linked: None,
                                attacking_player: None,
                                attach_to: None,
                            },
                        ],
                    }]
                    .into(),
                },
            ],
            ..Default::default()
        },
    ))
}

fn wingnut_bat_on_the_belfry() -> CardDefinition {
    let grant = |k| {
        vec![Effect::until_end_of_turn(
            ObjectSelector::This,
            Modification::AddKeywords(Keywords::of(&[k])),
        )]
    };
    legendary(creature_card(
        "tmt.wingnut_bat_on_the_belfry",
        "40b9b1d0-b7d1-473e-b6a9-a29d527c2f35",
        "Wingnut, Bat on the Belfry",
        "{1}{R}",
        &["Bat", "Mutant"],
        (1, 2),
        "Alliance — Whenever another creature you control enters, Wingnut gains your choice of flying, menace, or haste until end of turn.\nWhenever Wingnut attacks, each other attacking creature gets +1/+0 until end of turn.",
        PrintedCharacteristics {
            abilities: vec![
                Ability::when_enters(
                    TriggerSubject::another_you_control(CardPredicate::creature()),
                    TriggerProgram::Modes(Modes {
                        modes: vec![
                            grant(Keyword::Flying),
                            grant(Keyword::Menace),
                            grant(Keyword::Haste),
                        ],
                        ..Default::default()
                    }),
                ),
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    program: vec![Effect::until_end_of_turn(
                        ObjectSelector::Each {
                            clause: ObjectClause::permanent(CardPredicate {
                                attacking: true,
                                ..CardPredicate::creature()
                            }),
                            controller: None,
                            except: Some(managym_state::ability::Except::This),
                            max_mana_value: None,
                            exact_mana_value: None,
                        },
                        Modification::pump(1, 0),
                    )]
                    .into(),
                },
            ],
            ..Default::default()
        },
    ))
}

fn renet_temporal_apprentice() -> CardDefinition {
    legendary(creature_card(
        "tmt.renet_temporal_apprentice",
        "2ae30766-c858-4f4e-a042-14af55698cb2",
        "Renet, Temporal Apprentice",
        "{3}{U}{U}",
        &["Human", "Wizard"],
        (4, 3),
        "Flash\nWhen Renet enters, return each other nonland permanent that entered this turn to its owner's hand.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::enters(vec![Effect::return_to_hand(
                ObjectSelector::Each {
                    clause: ObjectClause::permanent(CardPredicate {
                        entered_this_turn: true,
                        ..CardPredicate::nonland()
                    }),
                    controller: None,
                    except: Some(managym_state::ability::Except::This),
                    max_mana_value: None,
                    exact_mana_value: None,
                },
            )])],
            ..Default::default()
        },
    ))
}

fn crew_ability(power: i32) -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        costs: vec![PaymentCost::crew(power)],
        effects: vec![Effect::until_end_of_turn(
            ObjectSelector::This,
            Modification::BecomeCreature,
        )],
        ..Default::default()
    }
}

fn turtle_blimp() -> CardDefinition {
    noncreature_card(
        "tmt.turtle_blimp",
        "6e118fc5-b0ae-4592-8292-d611856ae203",
        "Turtle Blimp",
        "{5}",
        &[CardType::Artifact],
        &["Vehicle"],
        "Flying\nWhen this Vehicle enters, create a 2/2 red Mutant creature token.\nCrew 2 (Tap any number of creatures you control with total power 2 or more: This Vehicle becomes an artifact creature until end of turn.)",
        PrintedCharacteristics {
            power: Some(3),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![Effect::create_tokens("token.mutant_2_2_r", 1)])],
            activated_abilities: vec![crew_ability(2)],
            ..Default::default()
        },
    )
}

fn krang_and_shredder() -> CardDefinition {
    legendary(creature_card(
        "tmt.krang_and_shredder",
        "9b5437e2-e3f4-4c19-a2aa-a75f65a001bb",
        "Krang & Shredder",
        "{4}{U/B}{U/B}",
        &["Utrom", "Human", "Ninja"],
        (6, 7),
        "Whenever Krang & Shredder enter or attack, each opponent exiles cards from the top of their library until they exile a nonland card.\nDisappear — At the beginning of your end step, if a permanent left the battlefield under your control this turn, you may cast a card exiled with Krang & Shredder without paying its mana cost.",
        PrintedCharacteristics {
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::AnyOf(vec![
                        TriggerCondition::EntersTheBattlefield {
                            subject: TriggerSubject::This,
                            per: Per::Object,
                        },
                        TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    ]),
                    intervening_if: None,
                    program: vec![Effect::ExileUntil {
                        player: PlayerSelector::EachOpponent,
                        predicate: CardPredicate::nonland(),
                        effects: Vec::new(),
                        linked: true,
                    }]
                    .into(),
                },
                disappear_end_step(vec![Effect::MayCast(
                    CastWindow::new(CastFrom::ExiledWithSource {
                        owner: Actor::AnyPlayer,
                    })
                    .free(),
                )]),
            ],
            ..Default::default()
        },
    ))
}

fn turtle_van() -> CardDefinition {
    let target = || {
        ObjectSelector::Target(TargetSpec::permanent(CardPredicate {
            crewed_source_this_turn: true,
            ..CardPredicate::creature()
        }))
    };
    let counters = || {
        target().property(
            ObjectProperty::Counters(CounterKind::PlusOnePlusOne),
            Aggregate::Sum,
        )
    };
    noncreature_card(
        "tmt.turtle_van",
        "fce6a8b6-b43c-4045-9378-97b2463f9b4d",
        "Turtle Van",
        "{3}",
        &[CardType::Artifact],
        &["Vehicle"],
        "Whenever this Vehicle attacks, put a +1/+1 counter on target creature that crewed it this turn. Then if that creature is a Mutant, Ninja, or Turtle, double the number of +1/+1 counters on it.\nCrew 1 (Tap any number of creatures you control with total power 1 or more: This Vehicle becomes an artifact creature until end of turn.)",
        PrintedCharacteristics {
            power: Some(4),
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![
                    Effect::put_counters(target(), CounterKind::PlusOnePlusOne, 1),
                    // Doubling puts as many counters as it has now (CR 122.8).
                    Effect::If {
                        condition: Condition::TargetMatches {
                            whose: Whose::ANY,
                            another: false,
                            predicate: CardPredicate {
                                subtypes_any: vec!["Mutant".into(), "Ninja".into(), "Turtle".into()],
                                ..CardPredicate::creature()
                            },
                        },
                        then: vec![Effect::put_counters(
                            target(),
                            CounterKind::PlusOnePlusOne,
                            counters(),
                        )],
                        otherwise: Vec::new(),
                    },
                ]
                .into(),
            }],
            activated_abilities: vec![crew_ability(1)],
            ..Default::default()
        },
    )
}

fn april_reporter_of_the_weird() -> CardDefinition {
    legendary(creature_card(
        "tmt.april_reporter_of_the_weird",
        "31aa943f-c9db-43dc-8a72-7ef56f9f5c8b",
        "April, Reporter of the Weird",
        "{2}{U}",
        &["Human", "Detective"],
        (2, 2),
        "Whenever April deals combat damage to a player, draw that many cards, then discard a card.",
        PrintedCharacteristics {
            abilities: vec![combat_damage_to_player(vec![
                Effect::draw_cards(EffectValue::TriggeringAmount),
                Effect::discard(),
            ])],
            ..Default::default()
        },
    ))
}

fn super_shredder() -> CardDefinition {
    legendary(creature_card(
        "tmt.super_shredder",
        "37a497b8-e908-4ddc-996e-a8470df72afb",
        "Super Shredder",
        "{1}{B}",
        &["Mutant", "Ninja", "Human"],
        (1, 1),
        "Menace\nWhenever another permanent leaves the battlefield, put a +1/+1 counter on Super Shredder.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::LeavesTheBattlefield {
                    subject: TriggerSubject::another(CardPredicate::default()),
                    to: None,
                },
                intervening_if: None,
                program: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )]
                .into(),
            }],
            ..Default::default()
        },
    ))
}

fn savanti_romero_times_exile() -> CardDefinition {
    let counters = || ObjectSelector::This.property(ObjectProperty::TotalCounters, Aggregate::Sum);
    legendary(creature_card(
        "tmt.savanti_romero_times_exile",
        "01cb8ded-7f77-4b75-b799-23e9f5efb513",
        "Savanti Romero, Time's Exile",
        "{3}{B}{B}",
        &["Demon", "Wizard"],
        (4, 4),
        "Trample\nAt the beginning of combat on your turn, put a +1/+1 counter on Savanti Romero. Then you draw X cards and lose X life, where X is the number of counters on Savanti Romero.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                    Effect::draw_cards(counters()),
                    Effect::LoseLife {
                        player: PlayerSelector::You,
                        amount: counters(),
                    },
                ]
                .into(),
            }],
            ..Default::default()
        },
    ))
}

fn mikey_and_don_party_planners() -> CardDefinition {
    legendary(creature_card(
        "tmt.mikey_and_don_party_planners",
        "6353df1a-9a1b-41fd-985b-8c8acba36c23",
        "Mikey & Don, Party Planners",
        "{2}{G/U}{G/U}",
        &["Mutant", "Ninja", "Turtle"],
        (3, 3),
        "Ward {2}\nYou may look at the top card of your library any time.\nYou may play lands and cast Mutant, Ninja, or Turtle spells from the top of your library. If you cast a creature spell this way, that creature enters with an additional +1/+1 counter on it.",
        PrintedCharacteristics {
            statics: vec![
                StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse("{2}"))),
                StaticAbility::LookAtLibraryTop,
                StaticAbility::PlayPermission(Arc::new(StaticPlay::new(
                    PlayScope::LibraryTop { owner: Actor::You },
                    PlayTerms {
                        predicate: CardPredicate {
                            card_type: Some(CardType::Creature),
                            subtypes_any: vec!["Mutant".into(), "Ninja".into(), "Turtle".into()],
                            ..Default::default()
                        },
                        enters_with: Some(CounterKind::PlusOnePlusOne),
                        ..PlayTerms::default()
                    },
                ))),
                StaticAbility::PlayPermission(Arc::new(StaticPlay::new(
                    PlayScope::LibraryTop { owner: Actor::You },
                    PlayTerms {
                        predicate: CardPredicate {
                            any_of: vec![
                                CardPredicate::land(),
                                CardPredicate {
                                    none_of: vec![CardPredicate::creature()],
                                    subtypes_any: vec!["Mutant".into(), "Ninja".into(), "Turtle".into()],
                                    ..Default::default()
                                },
                            ],
                            ..Default::default()
                        },
                        play_lands: true,
                        ..PlayTerms::default()
                    },
                ))),
            ],
            ..Default::default()
        },
    ))
}

fn mikey_and_leo_chaos_and_order() -> CardDefinition {
    legendary(creature_card(
        "tmt.mikey_and_leo_chaos_and_order",
        "9cfeb2b4-937c-4bcc-bb03-467cc0effba2",
        "Mikey & Leo, Chaos & Order",
        "{G/W}{G/W}",
        &["Mutant", "Ninja", "Turtle"],
        (2, 2),
        "Whenever you put a counter on a creature you control, draw a card. This ability triggers only once each turn.",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::PutsCountersOn {
 players: false,
                        who: Actor::You,
                        kind: None,
                        subject: TriggerSubject::you_control(CardPredicate::creature()),
                        per: Per::Object,
                    }),
                },
                intervening_if: None,
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            ..Default::default()
        },
    ))
}

fn raph_and_mikey_troublemakers() -> CardDefinition {
    legendary(creature_card(
        "tmt.raph_and_mikey_troublemakers",
        "8795fba4-0ff3-4c04-a81c-60408608a00c",
        "Raph & Mikey, Troublemakers",
        "{5}{R/G}{R/G}",
        &["Mutant", "Ninja", "Turtle"],
        (7, 7),
        "Trample, haste\nWhenever Raph & Mikey attack, reveal cards from the top of your library until you reveal a creature card. Put that card onto the battlefield tapped and attacking and the rest on the bottom of your library in a random order.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample, Keyword::Haste]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::RevealUntil {
                    predicate: CardPredicate::creature(),
                    effects: vec![
                        Effect::Move {
                            unrevealed: false,
                            face_down: false,
                            library_end: None,
                            what: ObjectSelector::Selected,
                            to: ZoneType::Battlefield,
                            tapped: true,
                            transformed: false,
                            attacking: true,
                            under: None,
                            with_counter: None,
                            entry_modifications: Vec::new(),
                            linked: None,
                            attacking_player: None,
                            attach_to: None,
                        },
                        Effect::put_in_library(ObjectSelector::Unselected, LibraryEnd::BottomRandom),
                    ],
                }]
                .into(),
            }],
            ..Default::default()
        },
    ))
}

fn raph_and_leo_sibling_rivals() -> CardDefinition {
    let attacker = TargetSpec::permanent(CardPredicate {
        attacking: true,
        ..CardPredicate::creature()
    });
    legendary(creature_card(
        "tmt.raph_and_leo_sibling_rivals",
        "49293f77-5d7b-4106-b485-db6ce0ed37e6",
        "Raph & Leo, Sibling Rivals",
        "{1}{R/W}{R/W}",
        &["Mutant", "Ninja", "Turtle"],
        (2, 4),
        "Whenever Raph & Leo attack, if it's the first combat phase of the turn, untap one or two target attacking creatures. After this phase, there is an additional combat phase.",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: Some(Condition::FirstOfTurn(managym_state::ability::TurnOccurrence::CombatPhase)),
                program: vec![
                    Effect::TargetClause {
                        requirement: TargetRequirement::up_to(2, attacker.clone()),
                        effects: vec![Effect::untap(ObjectSelector::Target(attacker))],
                    },
                    Effect::AdditionalCombatPhase { attackers: None, followed_by_main: false },
                ]
                .into(),
            }],
            ..Default::default()
        },
    ))
}

fn venus_torn_between_worlds() -> CardDefinition {
    let with_counter = CardPredicate {
        none_of: vec![CardPredicate {
            no_counters: true,
            ..Default::default()
        }],
        ..CardPredicate::creature()
    };
    legendary(creature_card(
        "tmt.venus_torn_between_worlds",
        "fcb59b16-3d76-478e-9306-969dd2cb1b5a",
        "Venus, Torn Between Worlds",
        "{4}{G}",
        &["Mutant", "Frog", "Turtle"],
        (5, 5),
        "Whenever Venus is dealt damage, put that many +1/+1 counters on her. (She must survive the damage to get the counters.)\nWhenever a creature you control with a counter on it deals combat damage to a player, you may pay {U}. If you do, draw a card.",
        PrintedCharacteristics {
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::IsDealtDamage {
                        subject: TriggerSubject::This,
                        kind: DamageKind::Any,
                    },
                    intervening_if: None,
                    program: vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::PlusOnePlusOne,
                        EffectValue::TriggeringAmount,
                    )]
                    .into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::DealsCombatDamage {
                        subject: TriggerSubject::you_control(with_counter),
                        to: Some(Actor::AnyPlayer),
                        per: Per::Object,
                    },
                    intervening_if: None,
                    program: vec![Effect::OptionalPayment {
                        cost: PaymentCost::Mana(ManaCost::parse("{U}")),
                        if_paid: vec![Effect::draw_cards(1.into())],
                        if_declined: vec![],
                    }]
                    .into(),
                },
            ],
            ..Default::default()
        },
    ))
}

fn splinter_radical_rat() -> CardDefinition {
    let ninja = TargetSpec::permanent(CardPredicate::subtype("Ninja"));
    let mut card = legendary(creature_card(
        "tmt.splinter_radical_rat",
        "f0797466-c527-4d35-86bc-e0e90fd04073",
        "Splinter, Radical Rat",
        "{1}{W/B}{W/B}",
        &["Mutant", "Ninja", "Rat"],
        (2, 4),
        "If a triggered ability of a Ninja creature you control triggers, that ability triggers an additional time.\n{1}{U}: Target Ninja can't be blocked this turn.",
        PrintedCharacteristics {
            statics: vec![StaticAbility::TriggersAdditionalTime(
                managym_state::card::AdditionalTriggers::of(StaticScope::you_control(
                    CardPredicate::subtype("Ninja"),
                )),
            )],
            ..Default::default()
        },
    ));
    card.printed.activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{1}{U}"),
        effects: vec![Effect::TargetClause {
            requirement: TargetRequirement::one(ninja.clone()),
            effects: vec![Effect::until_end_of_turn(
                ObjectSelector::Target(ninja),
                Modification::Restriction(Restriction::CantBeBlocked),
            )],
        }],
        ..Default::default()
    }];
    card
}

fn brilliance_unleashed() -> CardDefinition {
    let artifact_card =
        TargetSpec::graveyard_card_you_own(CardPredicate::card_type(CardType::Artifact));
    let to_battlefield = || {
        Effect::move_to(
            ObjectSelector::Target(artifact_card.clone()),
            ZoneType::Battlefield,
        )
    };
    let robot = ObjectSelector::Moved;
    spell_card(
        "tmt.brilliance_unleashed",
        "b7ab2110-5aad-46c9-8dc4-1eac24b6f46b",
        "Brilliance Unleashed",
        "{4}{U}{R}",
        CardType::Sorcery,
        "Choose one or both —\n• Brilliance Unleashed deals 5 damage to target creature.\n• Choose target artifact card in your graveyard. Return it to the battlefield if it's an artifact creature card. Otherwise, return it to the battlefield and it's a 3/3 Robot artifact creature with flying.",
        vec![Effect::Modal(Modes {
            min: 1,
            up_to: Some(2.into()),
            modes: vec![
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature()),
                    effects: vec![Effect::deal_damage(5, ObjectSelector::Target(TargetSpec::creature()))],
                }],
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(artifact_card.clone()),
                    effects: vec![Effect::If {
                        condition: Condition::TargetMatches {
                            whose: Whose::ANY,
                            another: false,
                            predicate: CardPredicate::creature(),
                        },
                        then: vec![to_battlefield()],
                        otherwise: vec![
                            to_battlefield(),
                            Effect::indefinitely(robot.clone(), Modification::BecomeCreature),
                            Effect::indefinitely(robot.clone(), Modification::AddSubtypes(vec!["Robot".into()])),
                            Effect::indefinitely(robot.clone(), Modification::base_pt(Some(3), Some(3))),
                            Effect::indefinitely(robot, Modification::AddKeywords(Keywords::of(&[Keyword::Flying]))),
                        ],
                    }],
                }],
            ],
            ..Default::default()
        })],
    )
}

fn the_last_ronin() -> CardDefinition {
    let creature_card = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    let lone_attacker = TriggerCondition::Attacks {
        subject: TriggerSubject::you_control(CardPredicate::creature()),
        per: Per::Object,
        attackers: AttackSize::Alone,
        attacked: Actor::AnyPlayer,
        attacked_kind: Default::default(),
        nth: None,
    };
    let triggering = ObjectSelector::Triggering;
    noncreature_card(
        "tmt.the_last_ronin",
        "72ab3ccf-3ddb-4dd1-9cfb-98802a18d954",
        "The Last Ronin",
        "{4}{B}{G}",
        &[CardType::Enchantment],
        &["Saga"],
        "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after III.)\nI — Destroy all creatures.\nII — Mill four cards. When you do, return target creature card from your graveyard to your hand.\nIII — Whenever a creature you control attacks alone this turn, put three +1/+1 counters on it. It gains trample, lifelink, and indestructible until end of turn.",
        PrintedCharacteristics {
            abilities: vec![
                Ability::chapter(
                    1,
                    vec![Effect::destroy(ObjectSelector::each(ObjectClause::permanent(
                        CardPredicate::creature(),
                    )))],
                ),
                Ability::chapter(
                    2,
                    vec![
                        Effect::MillCards {
                            count: 4.into(),
                            target: None,
                            player: None,
                        },
                        Effect::WhenYouDo {
                            x: None,
                            program: vec![Effect::TargetClause {
                                requirement: TargetRequirement::one(creature_card.clone()),
                                effects: vec![Effect::move_to(
                                    ObjectSelector::Target(creature_card),
                                    ZoneType::Hand,
                                )],
                            }]
                            .into(),
                        },
                    ],
                ),
                Ability::chapter(
                    3,
                    vec![Effect::CreateDelayedTrigger {
                        intervening_if: None,
                        event: DelayedEvent::Whenever(Box::new(lone_attacker)),
                        frequency: DelayedFrequency::EachMatch,
                        expiry: DelayedExpiry::ThisTurn,
                        remember: None,
                        x: None,
                        program: vec![
                            Effect::put_counters(triggering.clone(), CounterKind::PlusOnePlusOne, 3),
                            Effect::until_end_of_turn(
                                triggering,
                                Modification::AddKeywords(Keywords::of(&[
                                    Keyword::Trample,
                                    Keyword::Lifelink,
                                    Keyword::Indestructible,
                                ])),
                            ),
                        ]
                        .into(),
                    }],
                ),
            ],
            ..Default::default()
        },
    )
}

fn the_cloning_of_shredder() -> CardDefinition {
    let creature_card = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    let mutant_copy = || Effect::CreateTokenCopy {
        count: 1.into(),
        of: ObjectSelector::ExiledWithSource,
        exceptions: vec![
            CopyException::Nonlegendary,
            CopyException::AddSubtypes(vec!["Mutant".into()]),
        ],
        tapped: false,
        tapped_and_attacking: false,
    };
    noncreature_card(
        "tmt.the_cloning_of_shredder",
        "94449d88-2df4-4850-8ffa-d6d193835dda",
        "The Cloning of Shredder",
        "{4}{B}{B}",
        &[CardType::Enchantment],
        &["Saga"],
        "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after III.)\nI — Exile target creature card from your graveyard. Create a token that's a copy of it, except it isn't legendary and is a Mutant in addition to its other types.\nII, III — Create a token that's a copy of a card exiled with this Saga, except it isn't legendary and is a Mutant in addition to its other types.",
        PrintedCharacteristics {
            abilities: vec![
                Ability::chapter(
                    1,
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(creature_card.clone()),
                        effects: vec![
                            Effect::exile_linked(
                                ObjectSelector::Target(creature_card),
                                LinkedExile::WithSource,
                            ),
                            mutant_copy(),
                        ],
                    }],
                ),
                Ability::chapter(2, vec![mutant_copy()]),
                Ability::chapter(3, vec![mutant_copy()]),
            ],
            ..Default::default()
        },
    )
}

fn april_oneil_hacktivist() -> CardDefinition {
    let castable = [
        CardType::Artifact,
        CardType::Battle,
        CardType::Creature,
        CardType::Enchantment,
        CardType::Instant,
        CardType::Kindred,
        CardType::Planeswalker,
        CardType::Sorcery,
    ];
    // One draw per distinct card type among the spells cast this turn.
    legendary(creature_card(
        "tmt.april_oneil_hacktivist",
        "f0147f6d-b797-4d5e-aca2-a9d309896eca",
        "April O'Neil, Hacktivist",
        "{3}{U}",
        &["Human", "Scientist"],
        (1, 5),
        "At the beginning of your end step, draw a card for each card type among spells you've cast this turn.",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: None,
                program: castable
                    .into_iter()
                    .map(|card_type| Effect::If {
                        condition: Condition::CastThisTurn(CardPredicate::card_type(card_type)),
                        then: vec![Effect::draw_cards(1.into())],
                        otherwise: Vec::new(),
                    })
                    .collect::<Vec<_>>()
                    .into(),
            }],
            ..Default::default()
        },
    ))
}

fn mondo_gecko() -> CardDefinition {
    let becomes_color = |color: Color| {
        vec![
            Effect::until_end_of_turn(
                ObjectSelector::This,
                Modification::SetColors([color].into_iter().collect()),
            ),
            Effect::until_end_of_turn(
                ObjectSelector::This,
                Modification::GrantStatic(Box::new(StaticAbility::HexproofFrom(
                    SourceQuality::Color(color),
                ))),
            ),
        ]
    };
    legendary(creature_card(
        "tmt.mondo_gecko",
        "665e44f9-bc0d-40aa-83a4-f7fe64f2506d",
        "Mondo Gecko",
        "{1}{U}{U}",
        &["Lizard", "Mutant"],
        (2, 3),
        "{1}, Discard a card: Until end of turn, Mondo Gecko becomes the color of your choice and gains hexproof from that color.\nWhenever Mondo Gecko deals combat damage to a player, draw a card for each color among permanents you control.",
        PrintedCharacteristics {
            abilities: vec![combat_damage_to_player(vec![Effect::draw_cards(
                ObjectSelector::each_you_control(CardPredicate::default())
                    .property(ObjectProperty::Colors, Aggregate::Distinct),
            )])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}"),
                costs: vec![PaymentCost::Discard],
                effects: vec![Effect::choose_one(
                    Color::COLORS.into_iter().map(becomes_color).collect(),
                )],
                ..Default::default()
            }],
            ..Default::default()
        },
    ))
}

fn tokka_and_rahzar_terrible_twos() -> CardDefinition {
    let spell = ObjectSelector::Triggering;
    legendary(creature_card(
        "tmt.tokka_and_rahzar_terrible_twos",
        "284f9012-a58d-41da-be7c-962dca052711",
        "Tokka & Rahzar, Terrible Twos",
        "{B/R}{B/R}",
        &["Turtle", "Wolf", "Mutant"],
        (3, 2),
        "This spell can't be countered.\nMenace\nWhenever a player casts a spell, if the amount of mana spent to cast it was less than its mana value, Tokka & Rahzar deal 3 damage to that player.",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            statics: vec![StaticAbility::CantBeCountered],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::AnyPlayer, CardPredicate::default()),
                intervening_if: Some(Condition::compare(
                    spell.clone().property(ObjectProperty::ManaSpent, Aggregate::Sum),
                    CompareOp::Lt,
                    spell.property(ObjectProperty::ManaValue, Aggregate::Sum),
                )),
                program: vec![Effect::DealDamageToPlayer {
                    player: PlayerSelector::TriggeringPlayer,
                    amount: 3.into(),
                    by: None,
                }]
                .into(),
            }],
            ..Default::default()
        },
    ))
}
