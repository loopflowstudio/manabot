//! Reality Fracture.
use super::enters_prepared;
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, AttackSize, AttackedKind, CompareOp, Condition, DamageKind,
        DamageRecipientFilter, DelayedEvent, DelayedExpiry, DelayedFrequency, Effect, EffectValue,
        Except, HistoryTurn, KeywordAction, LibraryEnd, LinkedExile, ObjectProperty,
        ObjectSelector, PaymentCost, Per, PlayerSelector, Scope, SpellTargetFilter,
        SpellTargetQuantifier, TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject,
        TurnCount, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, ActivationZone, AdditionalCost, CardDefinition, CardType,
        CardTypes, EntryScope, InsetSpell, Keyword, Keywords, LayerCount, LayerValue, ManaAbility,
        PrintedCharacteristics, ReplacementEffect, Restriction, SacrificeCost, StateBasedAction,
        StaticAbility, StaticContinuous, StaticKeywordGrant, StaticRestriction, StaticScope,
    },
    effect::{CopyException, EffectDuration, Modification},
    mana::{Color, Mana, ManaCost, ManaRestriction},
    permanent::CounterKind,
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        ajani_resolute(),
        infinite_coursework(),
        paradox_shaper(),
        woodwork_prodigy(),
        stingerquill_voxmancer(),
        prudent_fateseer(),
        diviner_of_victory(),
        CardDefinition {
            key: "fra.blossom_blessed_angel",
            scryfall_id: "5e77fbf0-9d1f-4e7d-a02e-43065d11b0d9",
            printed: PrintedCharacteristics {
                name: "Blossom-Blessed Angel".into(),
                mana_cost: Some(ManaCost::parse("{3}{W}")),
                subtypes: vec!["Angel".into(), "Cleric".into()],
                power: Some(2),
                toughness: Some(4),
                keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
                text_box: "Flying, vigilance\nThis creature enters prepared.".into(),
                ..enters_prepared(seed_suture())
            },
            ..Default::default()
        },
        CardDefinition {
            key: "fra.emergency_phytomedic",
            scryfall_id: "de94d388-919d-44ff-baef-8c90a417ac6d",
            printed: PrintedCharacteristics {
                name: "Emergency Phytomedic".into(),
                mana_cost: Some(ManaCost::parse("{G/W}")),
                subtypes: vec!["Dryad".into(), "Cleric".into()],
                power: Some(1),
                toughness: Some(1),
                text_box: "This creature enters prepared.".into(),
                ..enters_prepared(seed_suture())
            },
            ..Default::default()
        },
        carnivorous_cultivator(),
        fatehold_chronologist(),
        hallway_heckler(),
        konstrari_improviser(),
        heartwood_crafter(),
        codie_ravenous_codex(),
        pompous_battlemage(),
        semester_foreseer(),
        theorix_metamage(),
        vigorbloom_vanguard(),
        dedicated_commons(),
        fatehold_annex(),
        formidable_commons(),
        innovative_commons(),
        konstrari_annex(),
        meticulous_commons(),
        stingerquill_annex(),
        theorix_annex(),
        transformative_commons(),
        vigorbloom_annex(),
        void_extrapolator(),
        the_theorist(),
        tomik_orzhov_lawmage(),
        academic_ascent(),
        arcane_amphisbaena(),
        campus_crier(),
        fatehold_charm(),
        hexhaven_battalion(),
        inspired_tethermage(),
        jaces_machinations(),
        keeper_of_the_quiet_hour(),
        mindseeker_oculus(),
        no_admittance(),
        overwrite_the_multiverse(),
        plan_for_all_outcomes(),
        proteges_awakening(),
        repurposed_enforcer(),
        rewrite_regrets(),
        solve_for_disappointment(),
        tams_resistance(),
        theorists_proxy(),
        violent_echoes(),
        vraskas_final_mercy(),
        way_of_the_mentor(),
        way_of_the_necromancer(),
        way_of_the_cryomancer(),
        way_of_the_deathbringer(),
        way_of_the_healer(),
        way_of_the_pyromancer(),
        way_of_the_warlord(),
        way_of_the_wildspeaker(),
        way_of_the_mind_sculptor(),
        way_of_the_paradox(),
        avatar_of_burgeoning_echoes(),
        kiora_of_salt_and_sand(),
        sanctum_lurker(),
        gideon_the_oathless(),
        ajani_unrelenting(),
        garruk_curse_breaker(),
        garruk_veiled_butcher(),
        tinybones_pocket_nuisance(),
        titanbones_towering_heart(),
        jiang_yanggu_alone(),
        jace_reality_sculptor(),
        teyo_lightshield_expert(),
        teyo_diamondblade_mage(),
        your_fate_ends_here(),
        terminal_criticism(),
        refute_destiny(),
        extended_absence(),
        fulminous_forte(),
        essence_burn(),
        wrath_of_the_bloodmane(),
        silence_the_echo(),
        break_under_pressure(),
        awaken_the_inferno(),
        craftwork_crusher(),
        compel_brutality(),
        edgar_ancient_bloodlord(),
        liliana_the_faultless(),
        liliana_the_repentant(),
        massacre_girl_most_wanted(),
        winter_tormented_loner(),
        mabel_bitter_recluse(),
        living_library(),
        identity_echo(),
        vindictive_triumph(),
        entrust_the_spark(),
        loyal_tutor(),
        mind_meanderer(),
        lichs_relic(),
        face_yourself(),
        cruel_calculations(),
        surveillance_phantasm(),
        desperate_futurescribe(),
        proctor_of_potential(),
        darklight_phoenix(),
        command_the_stage(),
        grim_repriser(),
        ruric_thar_magecrusher(),
        danitha_sword_of_hope(),
        danitha_spear_of_agony(),
        tetsuko_umezawa_pursuer(),
        roiling_canopy(),
        ingris_stingerquill(),
        gallia_the_merrymaker(),
        mabel_valley_hero(),
        solitary_cell(),
        germinate_recruits(),
        unflinching_hortimancer(),
        apex_witchstalker(),
        master_of_barbs(),
        gardenize(),
        greenhouse_propagator(),
        bloombrute(),
        denzilore_fatehold(),
        kwia_vigorbloom(),
        solarium_sentry(),
        koth_of_the_homestead(),
        lyra_archangel_of_dawn(),
        saheeli_consul_of_oversight(),
        lyra_tolarian_archangel(),
        proft_consulting_detective(),
        koth_the_geomancer(),
        edgar_moonlit_sovereign(),
        fateshaper_aspirant(),
        flickering_hound(),
        generous_revival(),
        graft_surgeon(),
        memory_trap(),
        predictive_preparations(),
        shatterwing_pegasus(),
        surgical_precision(),
        cryotheory_adept(),
        divining_duelist(),
        icy_reception(),
        perfected_theory(),
        precise_redaction(),
        sphinx_of_false_conclusions(),
        undulating_witness(),
        cast_away_doubt(),
        multiply_by_zero(),
        rampart_hunter(),
        rank_rat(),
        screeching_soulbreaker(),
        artifist_acumen(),
        chandras_emberling(),
        craterclaw_colossus(),
        eardrum_rattler(),
        heartstring_puller(),
        skilled_battlecarver(),
        bestial_incursion(),
        flourishing_grapple(),
        restore_with_empathy(),
        simulacrum_shaper(),
        sureshot_sower(),
        tethermages_advantage(),
        vinelasher_adept(),
        wrecking_gecko(),
        aerid_konstrari(),
        blessed_ghoul(),
        charge_the_sanctum(),
        ferocity_of_the_hunt(),
        frostbite_pyromental(),
        konstrari_charm(),
        stingerquill_charm(),
        stinging_vitriol(),
        theorix_charm(),
        twisted_fates(),
        vigorbloom_charm(),
        afterthought_sentry(),
        archive_arbiter(),
        murmuring_volume(),
        rescue_girl_first_responder(),
        arni_humble_scribe(),
        hapatra_the_desert_frost(),
        ruric_thar_biomagus(),
        yargle_goliath_of_otaria(),
        arni_renowned_champion(),
        kiora_of_fire_and_ashes(),
        pia_determined_rebuilder(),
        samut_hazorets_champion(),
        jiang_yanggu_never_alone(),
        marwyn_the_preserver(),
        yoshimaru_scrappy_stray(),
        saheeli_jewel_of_avishkar(),
        vraska_soul_of_stone(),
        vraska_the_cutting_glare(),
        traxos_scourge_eternal(),
    ]
}

fn tomik_orzhov_lawmage() -> CardDefinition {
    let restriction = StaticAbility::Restriction(StaticRestriction {
        scope: StaticScope::This,
        kind: Restriction::CantBeAttackedByMoreThanOne,
        unless: None,
    });
    CardDefinition {
        key: "fra.tomik_orzhov_lawmage",
        scryfall_id: "7ca95235-6e54-4ff8-bc2e-6a3d483ff007",
        printed: PrintedCharacteristics {
            name: "Tomik, Orzhov Lawmage".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Advisor".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flying]),
            text_box: "Flying\nPlaneswalkers you control have \"No more than one creature can attack this planeswalker each combat.\"\n{T}: Target creature with a +1/+1 counter on it gains flying until end of turn.".into(),
            statics: vec![StaticAbility::Continuous(StaticContinuous {
                scope: StaticScope::YouControl(CardPredicate {
                    card_type: Some(CardType::Planeswalker),
                    ..Default::default()
                }),
                condition: None,
                characteristic_defining: false,
                modifications: vec![Modification::GrantStatic(Box::new(restriction))],
            })],
            activated_abilities: vec![ActivatedAbilityDefinition {
                tap_source: true,
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::Permanent {
                        predicate: CardPredicate { with_counter: true, ..CardPredicate::creature() },
                    }),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                )],
                ..Default::default()
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_theorist() -> CardDefinition {
    let text_box = "At the beginning of each opponent's draw step, you draw a card.\n+1: Create a 1/1 blue Illusion creature token.\n−2: For each opponent, return up to one target artifact or creature that player controls to its owner's hand.\n−6: Draw three cards. Then put X +1/+1 counters on each creature you control, where X is the number of cards in your hand.";
    let bounce = TargetSpec::PermanentOpponentControls {
        predicate: CardPredicate {
            card_types_any: vec![CardType::Artifact, CardType::Creature],
            ..Default::default()
        },
    };
    let loyalty = ActivatedAbilityDefinition::loyalty;
    CardDefinition {
        key: "fra.the_theorist_jace_beleren",
        scryfall_id: "20bb8c55-4b0b-425f-8201-b54fa2fdde86",
        printed: PrintedCharacteristics {
            name: "The Theorist, Jace Beleren".into(),
            types: CardTypes::new([CardType::Planeswalker]),
            subtypes: vec!["Jace".into()],
            supertypes: vec!["Legendary".into()],
            mana_cost: Some(ManaCost::parse("{2}{U}{U}")),
            loyalty: Some(3),
            text_box: text_box.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Draw, Actor::Opponent),
                intervening_if: None,
                effects: vec![Effect::DrawCards { count: 1.into() }],
            }],
            activated_abilities: vec![
                loyalty(1, vec![Effect::create_tokens("token.illusion_1_1_u", 1)]),
                loyalty(
                    -2,
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::up_to(1, bounce.clone()),
                        effects: vec![Effect::return_to_hand(ObjectSelector::Target(bounce))],
                    }],
                ),
                loyalty(
                    -6,
                    vec![
                        Effect::DrawCards { count: 3.into() },
                        Effect::PutCounters {
                            on: ObjectSelector::each_you_control(CardPredicate::creature()),
                            kind: CounterKind::PlusOnePlusOne,
                            amount: EffectValue::CardsInHand,
                        },
                    ],
                ),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn infinite_coursework() -> CardDefinition {
    let text = "Enchant creature\nWhen this Aura enters, tap enchanted creature. It becomes unprepared.\nEnchanted creature loses all abilities and doesn't untap during its controller's untap step.";
    CardDefinition {
        key: "fra.infinite_coursework",
        scryfall_id: "a5988272-faaa-463d-a0a1-a8e96b946bad",
        printed: PrintedCharacteristics {
            name: "Infinite Coursework".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            text_box: text.into(),
            targeting: vec![TargetRequirement::one(TargetSpec::Creature)],
            spell_effects: vec![Effect::AttachSourceTo {
                what: ObjectSelector::Target(TargetSpec::Creature),
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                intervening_if: None,
                effects: vec![
                    Effect::tap(ObjectSelector::Attached),
                    Effect::Unprepare {
                        what: ObjectSelector::Attached,
                    },
                ],
            }],
            statics: vec![
                StaticAbility::Restriction(StaticRestriction {
                    scope: StaticScope::Attached,
                    kind: Restriction::DoesntUntap,
                    unless: None,
                }),
                StaticAbility::Continuous(StaticContinuous {
                    scope: StaticScope::Attached,
                    condition: None,
                    characteristic_defining: false,
                    modifications: vec![Modification::LoseAllAbilities],
                }),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}
fn prepares_at_upkeep(spell: PrintedCharacteristics) -> PrintedCharacteristics {
    PrintedCharacteristics {
        types: CardTypes::new([CardType::Creature]),
        inset: Some(InsetSpell::Prepared(spell.into())),
        abilities: vec![Ability::Triggered {
            condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
            intervening_if: Some(Condition::SourceUnprepared),
            effects: vec![Effect::Prepare {
                what: ObjectSelector::This,
            }],
        }],
        ..Default::default()
    }
}
fn paradox_shaper() -> CardDefinition {
    let text = "At the beginning of your upkeep, if this creature isn't prepared, it becomes prepared.\n{2}: Put target card from your graveyard on the bottom of your library.";
    CardDefinition {
        key: "fra.paradox_shaper",
        scryfall_id: "e61b9d48-0ace-4453-afe0-a1024444bac0",
        printed: PrintedCharacteristics {
            name: "Paradox Shaper".into(),
            mana_cost: Some(ManaCost::parse("{1}{U/B}")),
            subtypes: vec!["Octopus".into(), "Wizard".into()],
            power: Some(1),
            toughness: Some(3),
            text_box: text.into(),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                effects: vec![Effect::put_in_library(
                    ObjectSelector::Target(TargetSpec::GraveyardCardYouOwn {
                        predicate: CardPredicate::default(),
                    }),
                    LibraryEnd::Bottom,
                )],
                ..Default::default()
            }],
            ..prepares_at_upkeep(omit_variables())
        },
        ..Default::default()
    }
}
fn stingerquill_voxmancer() -> CardDefinition {
    let text = "At the beginning of your upkeep, if this creature isn't prepared, it becomes prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "fra.stingerquill_voxmancer",
        scryfall_id: "84b1c268-3b8a-41b6-92e3-a2ce0cc3d738",
        printed: PrintedCharacteristics {
            name: "Stingerquill Voxmancer".into(),
            mana_cost: Some(ManaCost::parse("{B/R}")),
            subtypes: vec!["Goblin".into(), "Sorcerer".into()],
            power: Some(1),
            toughness: Some(2),
            text_box: text.into(),

            ..prepares_at_upkeep(vicious_verse())
        },
        ..Default::default()
    }
}
fn woodwork_prodigy() -> CardDefinition {
    let text = "At the beginning of your upkeep, if this creature isn't prepared, it becomes prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "fra.woodwork_prodigy",
        scryfall_id: "7d17f7e3-7b63-4674-9024-4fd1827f40ec",
        printed: PrintedCharacteristics {
            name: "Woodwork Prodigy".into(),
            mana_cost: Some(ManaCost::parse("{2}{R/G}")),
            subtypes: vec!["Cat".into(), "Druid".into()],
            power: Some(3),
            toughness: Some(3),
            text_box: text.into(),

            ..prepares_at_upkeep(soul_tether())
        },
        ..Default::default()
    }
}

fn carnivorous_cultivator() -> CardDefinition {
    let text = "Deathtouch\nThis creature enters prepared.\nWhenever this creature deals combat damage to a player, return target land card from your graveyard to your hand.";
    CardDefinition {
        key: "fra.carnivorous_cultivator",
        scryfall_id: "79dd5c54-5ea5-47b5-8f9b-50ed57a5ea45",
        printed: PrintedCharacteristics {
            name: "Carnivorous Cultivator".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            text_box: text.into(),
            subtypes: vec!["Elf".into(), "Warlock".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::This,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Object,
                },
                intervening_if: None,
                effects: vec![Effect::return_to_hand(ObjectSelector::Target(
                    TargetSpec::GraveyardCardYouOwn {
                        predicate: CardPredicate {
                            card_type: Some(CardType::Land),
                            ..Default::default()
                        },
                    },
                ))],
            }],
            ..enters_prepared(enroot())
        },
        ..Default::default()
    }
}

fn fatehold_chronologist() -> CardDefinition {
    let text = "Flying\nThis creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "fra.fatehold_chronologist",
        scryfall_id: "29e7ec16-0c16-48aa-8e09-ce6e0d5bd40b",
        printed: PrintedCharacteristics {
            name: "Fatehold Chronologist".into(),
            mana_cost: Some(ManaCost::parse("{1}{W/U}")),
            text_box: text.into(),
            subtypes: vec!["Bird".into(), "Wizard".into()],
            power: Some(1),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying]),
            ..enters_prepared(peer_review())
        },
        ..Default::default()
    }
}

fn hallway_heckler() -> CardDefinition {
    let text = "This creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)\n{T}, Discard a card: Draw a card.";
    CardDefinition {
        key: "fra.hallway_heckler",
        scryfall_id: "7e324816-552f-455d-97c4-5ea6b26d2e6e",
        printed: PrintedCharacteristics {
            name: "Hallway Heckler".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            text_box: text.into(),
            subtypes: vec!["Elemental".into(), "Sorcerer".into()],
            power: Some(2),
            toughness: Some(3),
            activated_abilities: vec![ActivatedAbilityDefinition {
                tap_source: true,
                discard_card: Some(Box::default()),
                effects: vec![Effect::DrawCards { count: 1.into() }],
                ..Default::default()
            }],
            ..enters_prepared(vicious_verse())
        },
        ..Default::default()
    }
}

fn konstrari_improviser() -> CardDefinition {
    let text = "This creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "fra.konstrari_improviser",
        scryfall_id: "42e28bd2-486b-45d4-8840-6e33c19c2d57",
        printed: PrintedCharacteristics {
            name: "Konstrari Improviser".into(),
            mana_cost: Some(ManaCost::parse("{1}{R/G}")),
            text_box: text.into(),
            subtypes: vec!["Human".into(), "Artificer".into()],
            power: Some(2),
            toughness: Some(2),
            ..enters_prepared(soul_tether())
        },
        ..Default::default()
    }
}

fn heartwood_crafter() -> CardDefinition {
    let text_box = "This creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)\n{T}: Add {C}. This mana can't be spent to cast spells from your hand.";
    CardDefinition {
        key: "fra.heartwood_crafter",
        scryfall_id: "910a1f41-17fd-4ab0-9597-7151e79dc760",
        printed: PrintedCharacteristics {
            name: "Heartwood Crafter".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            text_box: text_box.into(),
            subtypes: vec!["Elf".into(), "Artificer".into()],
            power: Some(1),
            toughness: Some(1),
            activated_abilities: vec![ActivatedAbilityDefinition {
                tap_source: true,
                effects: vec![Effect::add_mana(Mana::restricted_to(
                    ManaRestriction::ExceptSpellsFromHand,
                    [0, 0, 0, 0, 0, 1],
                ))],
                ..Default::default()
            }],
            ..enters_prepared(soul_tether())
        },
        ..Default::default()
    }
}

fn codie_ravenous_codex() -> CardDefinition {
    let text_box = "Whenever you cast a prepared spell, copy it. You may choose new targets for the copy.\n{W}{U}{B}{R}{G}, {T}: Each creature you control becomes prepared. (Only creatures with prepare spells can become prepared.)";
    CardDefinition {
        key: "fra.codie_ravenous_codex",
        scryfall_id: "c3192390-1518-49fc-8716-f2c7a0384f39",
        printed: PrintedCharacteristics {
            name: "Codie, Ravenous Codex".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Book".into(), "Construct".into()],
            power: Some(1),
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Prepared {
                    condition: Box::new(TriggerCondition::casts(
                        Actor::You,
                        CardPredicate::default(),
                    )),
                },
                intervening_if: None,
                effects: vec![Effect::CopyTriggeringObject],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{W}{U}{B}{R}{G}"),
                tap_source: true,
                effects: vec![Effect::Prepare {
                    what: ObjectSelector::each_you_control(CardPredicate::creature()),
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn pompous_battlemage() -> CardDefinition {
    let text = "Prowess\nThis creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "fra.pompous_battlemage",
        scryfall_id: "aa0f77ac-741a-444a-8bf0-a42c644726bf",
        printed: PrintedCharacteristics {
            name: "Pompous Battlemage".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            text_box: text.into(),
            subtypes: vec!["Goblin".into(), "Sorcerer".into()],
            power: Some(1),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                intervening_if: None,
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(1, 1),
                )],
            }],
            ..enters_prepared(improvised_act())
        },
        ..Default::default()
    }
}

fn semester_foreseer() -> CardDefinition {
    let text = "This creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)\nWhen this creature enters, surveil 1.";
    CardDefinition {
        key: "fra.semester_foreseer",
        scryfall_id: "7e5a640b-fd88-4b5a-9dfc-1d8f5a5cef41",
        printed: PrintedCharacteristics {
            name: "Semester Foreseer".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            text_box: text.into(),
            subtypes: vec!["Human".into(), "Wizard".into()],
            power: Some(3),
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                intervening_if: None,
                effects: vec![Effect::Surveil { count: 1 }],
            }],
            ..enters_prepared(peer_review())
        },
        ..Default::default()
    }
}

fn theorix_metamage() -> CardDefinition {
    let text = "This creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)\nThreshold — This creature gets +1/+0 and has flying as long as there are seven or more cards in your graveyard.";
    CardDefinition {
        key: "fra.theorix_metamage",
        scryfall_id: "fb6bad96-841d-4738-8e62-92f346f914fd",
        printed: PrintedCharacteristics {
            name: "Theorix Metamage".into(),
            mana_cost: Some(ManaCost::parse("{2}{U/B}")),
            text_box: text.into(),
            subtypes: vec!["Shade".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(3),
            statics: vec![StaticAbility::Continuous(StaticContinuous {
                scope: StaticScope::This,
                condition: Some(Condition::GraveyardAtLeast {
                    count: 7,
                    predicate: CardPredicate::default(),
                }),
                characteristic_defining: false,
                modifications: vec![
                    Modification::ModifyPt {
                        power: LayerValue::Fixed(1),
                        toughness: LayerValue::Fixed(0),
                    },
                    Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                ],
            })],
            ..enters_prepared(omit_variables())
        },
        ..Default::default()
    }
}

fn vigorbloom_vanguard() -> CardDefinition {
    let text = "This creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)\nEach creature you control with a +1/+1 counter on it has vigilance.";
    CardDefinition {
        key: "fra.vigorbloom_vanguard",
        scryfall_id: "acefc515-bf97-4dc0-b0f7-ae8ae5a61671",
        printed: PrintedCharacteristics {
            name: "Vigorbloom Vanguard".into(),
            mana_cost: Some(ManaCost::parse("{1}{G/W}")),
            text_box: text.into(),
            subtypes: vec!["Troll".into(), "Druid".into()],
            power: Some(2),
            toughness: Some(2),
            statics: vec![StaticAbility::Continuous(StaticContinuous {
                scope: StaticScope::YouControl(CardPredicate {
                    with_counter: true,
                    ..CardPredicate::creature()
                }),
                condition: None,
                characteristic_defining: false,
                modifications: vec![Modification::AddKeywords(Keywords::of(&[
                    Keyword::Vigilance,
                ]))],
            })],
            ..enters_prepared(seed_suture())
        },
        ..Default::default()
    }
}

fn void_extrapolator() -> CardDefinition {
    let text = "This creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)\nThreshold — This creature gets +1/+1 as long as there are seven or more cards in your graveyard.";
    CardDefinition {
        key: "fra.void_extrapolator",
        scryfall_id: "0eae2efb-bf25-48ee-9c07-9098008110ad",
        printed: PrintedCharacteristics {
            name: "Void Extrapolator".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            text_box: text.into(),
            subtypes: vec!["Aetherborn".into(), "Warlock".into()],
            power: Some(2),
            toughness: Some(2),
            statics: vec![StaticAbility::Continuous(StaticContinuous {
                scope: StaticScope::This,
                condition: Some(Condition::GraveyardAtLeast {
                    count: 7,
                    predicate: CardPredicate::default(),
                }),
                characteristic_defining: false,
                modifications: vec![Modification::ModifyPt {
                    power: LayerValue::Fixed(1),
                    toughness: LayerValue::Fixed(1),
                }],
            })],
            ..enters_prepared(omit_variables())
        },
        ..Default::default()
    }
}

fn enroot() -> PrintedCharacteristics {
    PrintedCharacteristics {
        name: "Enroot".into(),
        mana_cost: Some(ManaCost::parse("{G}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: "Search your library for a land card, put it into your graveyard, then shuffle."
            .into(),
        spell_effects: vec![Effect::search_library(
            CardPredicate {
                card_type: Some(CardType::Land),
                ..Default::default()
            },
            1.into(),
            vec![Effect::move_to(
                ObjectSelector::Selected,
                ZoneType::Graveyard,
            )],
        )],
        ..Default::default()
    }
}

fn peer_review() -> PrintedCharacteristics {
    PrintedCharacteristics {
        name: "Peer Review".into(),
        mana_cost: Some(ManaCost::parse("{2}{W/U}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: "Create a 2/2 colorless Wizard Soldier creature token named Cadet. Surveil 1."
            .into(),
        spell_effects: vec![
            Effect::create_tokens("token.cadet", 1),
            Effect::Surveil { count: 1 },
        ],
        ..Default::default()
    }
}

fn vicious_verse() -> PrintedCharacteristics {
    let text = "Vicious Verse deals 1 damage to target opponent.";
    PrintedCharacteristics {
        name: "Vicious Verse".into(),
        mana_cost: Some(ManaCost::parse("{B/R}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: text.into(),
        spell_effects: vec![Effect::deal_damage(
            1,
            ObjectSelector::Target(TargetSpec::Opponent),
        )],
        ..Default::default()
    }
}

fn soul_tether() -> PrintedCharacteristics {
    let text =
        "Create a Heartwood token. (It's a red and green artifact with \"{T}: Add {R} or {G}.\")";
    PrintedCharacteristics {
        name: "Soul Tether".into(),
        mana_cost: Some(ManaCost::parse("{2}{R/G}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: text.into(),
        spell_effects: vec![Effect::create_tokens("token.heartwood", 1)],
        ..Default::default()
    }
}

fn improvised_act() -> PrintedCharacteristics {
    let text = "You may discard a card. If you do, draw a card.";
    PrintedCharacteristics {
        name: "Improvised Act".into(),
        mana_cost: Some(ManaCost::parse("{R}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: text.into(),
        spell_effects: vec![Effect::discard_draw(1, 1)],
        ..Default::default()
    }
}

fn omit_variables() -> PrintedCharacteristics {
    PrintedCharacteristics {
        name: "Omit Variables".into(),
        mana_cost: Some(ManaCost::parse("{U/B}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box:
            "Mill three cards. (Put the top three cards of your library into your graveyard.)"
                .into(),
        spell_effects: vec![Effect::MillCards {
            count: 3.into(),
            target: None,
            player: None,
        }],
        ..Default::default()
    }
}

fn seed_suture() -> PrintedCharacteristics {
    let text = "Put a +1/+1 counter on target creature. You gain 1 life.";
    PrintedCharacteristics {
        name: "Seed Suture".into(),
        mana_cost: Some(ManaCost::parse("{G/W}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: text.into(),
        spell_effects: vec![
            Effect::put_counters(
                ObjectSelector::Target(TargetSpec::Creature),
                CounterKind::PlusOnePlusOne,
                1,
            ),
            Effect::gain_life(1),
        ],
        ..Default::default()
    }
}

fn diviner_of_victory() -> CardDefinition {
    let text = "This creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)\nWhenever you scry or surveil, this creature gets +1/+1 until end of turn.";
    let spell_text = "Return target creature an opponent controls with mana value 3 or less to its owner's hand. Surveil 1.";
    CardDefinition {
        key: "fra.diviner_of_victory",
        scryfall_id: "0853bb80-8664-432a-8457-600139fd96d5",
        printed: PrintedCharacteristics {
            name: "Diviner of Victory".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            subtypes: vec!["Dwarf".into(), "Wizard".into()],
            power: Some(1),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Performs {
                    who: Actor::You,
                    any_of: vec![KeywordAction::Scry, KeywordAction::Surveil],
                },
                intervening_if: None,
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(1, 1),
                )],
            }],
            text_box: text.into(),
            ..enters_prepared(PrintedCharacteristics {
                name: "Unwind History".into(),
                mana_cost: Some(ManaCost::parse("{1}{U}")),
                types: CardTypes::new([CardType::Sorcery]),
                text_box: spell_text.into(),
                spell_effects: vec![
                    Effect::return_to_hand(ObjectSelector::Target(
                        TargetSpec::PermanentOpponentControls {
                            predicate: CardPredicate {
                                max_mana_value: Some(3),
                                ..CardPredicate::creature()
                            },
                        },
                    )),
                    Effect::Surveil { count: 1 },
                ],
                ..Default::default()
            })
        },
        ..Default::default()
    }
}

fn prudent_fateseer() -> CardDefinition {
    let text = "This creature enters prepared.\nWhenever you scry or surveil, creatures you control get +1/+0 until end of turn. This ability triggers only once each turn.";
    CardDefinition {
        key: "fra.prudent_fateseer",
        scryfall_id: "6c1c790b-9e0e-4964-9ea3-554843907f06",
        printed: PrintedCharacteristics {
            name: "Prudent Fateseer".into(),
            mana_cost: Some(ManaCost::parse("{1}{W/U}{W/U}")),
            subtypes: vec!["Dwarf".into(), "Wizard".into()],
            power: Some(1),
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::Performs {
                        who: Actor::You,
                        any_of: vec![KeywordAction::Scry, KeywordAction::Surveil],
                    }),
                },
                intervening_if: None,
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate::creature()),
                    Modification::pump(1, 0),
                )],
            }],
            text_box: text.into(),
            ..enters_prepared(peer_review())
        },
        ..Default::default()
    }
}

fn planeswalker_land(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    colors: [&str; 2],
) -> CardDefinition {
    let [first, second] = colors;
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            types: CardTypes::new([CardType::Land]),
            replacement_effects: vec![ReplacementEffect::EntersTappedUnlessControls {
                predicate: CardPredicate {
                    card_type: Some(CardType::Planeswalker),
                    ..Default::default()
                },
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                tap_source: true,
                effects: vec![Effect::mana_choice(colors.map(Mana::parse))],
                ..Default::default()
            }],
            text_box: format!("This land enters tapped unless you control a planeswalker.\n{{T}}: Add {{{first}}} or {{{second}}}.").into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dedicated_commons() -> CardDefinition {
    planeswalker_land(
        "fra.dedicated_commons",
        "3223e5db-5cc4-42f9-ae9e-ff58abc7c390",
        "Dedicated Commons",
        ["R", "W"],
    )
}

fn fatehold_annex() -> CardDefinition {
    planeswalker_land(
        "fra.fatehold_annex",
        "5140f962-62f3-40fd-a322-44896c7e2613",
        "Fatehold Annex",
        ["W", "U"],
    )
}

fn formidable_commons() -> CardDefinition {
    planeswalker_land(
        "fra.formidable_commons",
        "e6ca6c3e-f145-42d6-8a17-90770c15afaf",
        "Formidable Commons",
        ["B", "G"],
    )
}

fn innovative_commons() -> CardDefinition {
    planeswalker_land(
        "fra.innovative_commons",
        "84ea799a-faa2-4ff1-a933-432d4ee31a3b",
        "Innovative Commons",
        ["U", "R"],
    )
}

fn konstrari_annex() -> CardDefinition {
    planeswalker_land(
        "fra.konstrari_annex",
        "39c805e3-82cd-42a9-80fe-8d81712a94ea",
        "Konstrari Annex",
        ["R", "G"],
    )
}

fn meticulous_commons() -> CardDefinition {
    planeswalker_land(
        "fra.meticulous_commons",
        "93ac525e-1919-43dd-aba4-073b7e4c1768",
        "Meticulous Commons",
        ["W", "B"],
    )
}

fn stingerquill_annex() -> CardDefinition {
    planeswalker_land(
        "fra.stingerquill_annex",
        "6ede3143-69ac-4cbe-922a-d25b07c26da7",
        "Stingerquill Annex",
        ["B", "R"],
    )
}

fn theorix_annex() -> CardDefinition {
    planeswalker_land(
        "fra.theorix_annex",
        "97bbbd23-ecb1-4407-ac14-dede08532a1e",
        "Theorix Annex",
        ["U", "B"],
    )
}

fn transformative_commons() -> CardDefinition {
    planeswalker_land(
        "fra.transformative_commons",
        "b57d5be7-3157-4b49-aeb8-d7368ca7e9dd",
        "Transformative Commons",
        ["G", "U"],
    )
}

fn vigorbloom_annex() -> CardDefinition {
    planeswalker_land(
        "fra.vigorbloom_annex",
        "db8c7bdd-76cd-4be0-ae0d-d430e9a5fe7a",
        "Vigorbloom Annex",
        ["G", "W"],
    )
}

fn academic_ascent() -> CardDefinition {
    let text_box = "Target creature gets +2/+2 and gains flying until end of turn.\nEmpower Jace 2. (Put two loyalty counters on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")";
    let mut effects = Effect::pump_and_grant_until_end_of_turn(
        ObjectSelector::Target(TargetSpec::Creature),
        2,
        2,
        Keyword::Flying,
    );
    effects.extend(Effect::empower_jace(2));
    CardDefinition {
        key: "fra.academic_ascent",
        scryfall_id: "730d8c28-1e58-4b8e-89e9-445d154d2e83",
        printed: PrintedCharacteristics {
            name: "Academic Ascent".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: text_box.into(),
            spell_effects: effects,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn arcane_amphisbaena() -> CardDefinition {
    let text_box = "Deathtouch\nWhen this creature enters, empower Jace 2. (Put two loyalty counters on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")";
    CardDefinition {
        key: "fra.arcane_amphisbaena",
        scryfall_id: "1bf923c4-f0b7-4271-978c-fd2e79fe1cc8",
        printed: PrintedCharacteristics {
            name: "Arcane Amphisbaena".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Snake".into()],
            power: Some(1),
            toughness: Some(1),
            text_box: text_box.into(),
            abilities: vec![Ability::enters(Effect::empower_jace(2))],
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn campus_crier() -> CardDefinition {
    let text_box = "{1}, Exile this card from your graveyard: Empower Jace 2. (Put two loyalty counters on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")";
    CardDefinition {
        key: "fra.campus_crier",
        scryfall_id: "6047b14c-91d5-4f8e-af3f-057a541e2546",
        printed: PrintedCharacteristics {
            name: "Campus Crier".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Advisor".into()],
            power: Some(3),
            toughness: Some(1),
            text_box: text_box.into(),
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                exile_source: true,
                mana_cost: ManaCost::parse("{1}"),
                effects: Effect::empower_jace(2),
                ..Default::default()
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fatehold_charm() -> CardDefinition {
    let text_box = "Choose one —\n• Draw a card. Empower Jace 2.\n• Return target spell or creature to its owner's hand.\n• Creatures you control get +1/+2 until end of turn.";
    let mut draw = vec![Effect::DrawCards { count: 1.into() }];
    draw.extend(Effect::empower_jace(2));
    CardDefinition {
        key: "fra.fatehold_charm",
        scryfall_id: "cfc54011-647e-4428-bcdb-59400e1da49d",
        printed: PrintedCharacteristics {
            name: "Fatehold Charm".into(),
            mana_cost: Some(ManaCost::parse("{W}{U}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: text_box.into(),
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    draw,
                    vec![Effect::return_to_hand(ObjectSelector::Target(
                        TargetSpec::CreatureOrSpell,
                    ))],
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::each_you_control(CardPredicate::creature()),
                        Modification::pump(1, 2),
                    )],
                ],
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn hexhaven_battalion() -> CardDefinition {
    let text_box = "Create three 2/2 colorless Wizard Soldier creature tokens named Cadet. Empower Jace 2. (Put two loyalty counters on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")\nBasic landcycling {2} ({2}, Discard this card: Search your library for a basic land card, reveal it, put it into your hand, then shuffle.)";
    let mut effects = vec![Effect::create_tokens("token.cadet", 3)];
    effects.extend(Effect::empower_jace(2));
    CardDefinition {
        key: "fra.hexhaven_battalion",
        scryfall_id: "3b6ac80e-c726-4bd0-893a-e666041a04a6",
        printed: PrintedCharacteristics {
            name: "Hexhaven Battalion".into(),
            mana_cost: Some(ManaCost::parse("{4}{W}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: text_box.into(),
            spell_effects: effects,
            activated_abilities: vec![basic_landcycling_two()],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn inspired_tethermage() -> CardDefinition {
    let text_box = "Whenever you put one or more loyalty counters on a planeswalker, put a +1/+1 counter on this creature.\n{6}: Empower Jace 2. (Put two loyalty counters on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")";
    CardDefinition {
        key: "fra.inspired_tethermage",
        scryfall_id: "073f4998-a204-447b-93d5-746ae87fd6a1",
        printed: PrintedCharacteristics {
            name: "Inspired Tethermage".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Warrior".into()],
            power: Some(3),
            toughness: Some(2),
            text_box: text_box.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::PutsCounters {
                    who: Actor::You,
                    kind: CounterKind::Loyalty,
                    on: CardPredicate {
                        card_type: Some(CardType::Planeswalker),
                        ..Default::default()
                    },
                },
                intervening_if: None,
                effects: vec![Effect::PutCounters {
                    on: ObjectSelector::This,
                    kind: CounterKind::PlusOnePlusOne,
                    amount: 1.into(),
                }],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{6}"),
                effects: Effect::empower_jace(2),
                ..Default::default()
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn jaces_machinations() -> CardDefinition {
    let text_box = "Until end of turn, you may activate loyalty abilities of Jace planeswalkers you control on any player's turn any time you could cast an instant.\nEmpower Jace 8. (Put eight loyalty counters on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")";
    let mut effects = vec![Effect::until_end_of_turn(
        ObjectSelector::You,
        Modification::LoyaltyAtInstantSpeed(Box::new(CardPredicate {
            card_type: Some(CardType::Planeswalker),
            subtype: Some("Jace".into()),
            ..Default::default()
        })),
    )];
    effects.extend(Effect::empower_jace(8));
    CardDefinition {
        key: "fra.jaces_machinations",
        scryfall_id: "282588b9-3656-453b-aa25-2419e078ddc1",
        printed: PrintedCharacteristics {
            name: "Jace's Machinations".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: text_box.into(),
            spell_effects: effects,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn keeper_of_the_quiet_hour() -> CardDefinition {
    let text_box = "When this creature enters, empower Jace 2. (Put two loyalty counters on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")";
    CardDefinition {
        key: "fra.keeper_of_the_quiet_hour",
        scryfall_id: "b6331218-dbb8-44a9-8ba5-5fb1ab41c5c0",
        printed: PrintedCharacteristics {
            name: "Keeper of the Quiet Hour".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Chimera".into()],
            power: Some(3),
            toughness: Some(2),
            text_box: text_box.into(),
            abilities: vec![Ability::enters(Effect::empower_jace(2))],

            ..Default::default()
        },
        ..Default::default()
    }
}

fn mindseeker_oculus() -> CardDefinition {
    let text_box = "When this creature enters, empower Jace 4. (Put four loyalty counters on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")";
    CardDefinition {
        key: "fra.mindseeker_oculus",
        scryfall_id: "f5324741-353a-4a70-adb2-b631b00806dd",
        printed: PrintedCharacteristics {
            name: "Mindseeker Oculus".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Homunculus".into()],
            power: Some(2),
            toughness: Some(1),
            text_box: text_box.into(),
            abilities: vec![Ability::enters(Effect::empower_jace(4))],

            ..Default::default()
        },
        ..Default::default()
    }
}

fn no_admittance() -> CardDefinition {
    let text_box = "No Admittance deals 3 damage to any target.\nEmpower Jace 1. (Put a loyalty counter on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")";
    let mut effects = vec![Effect::deal_damage(
        3,
        ObjectSelector::Target(TargetSpec::AnyTarget),
    )];
    effects.extend(Effect::empower_jace(1));
    CardDefinition {
        key: "fra.no_admittance",
        scryfall_id: "11ba4fdd-cc03-4bb6-a493-91a9785771d0",
        printed: PrintedCharacteristics {
            name: "No Admittance".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: text_box.into(),
            spell_effects: effects,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn overwrite_the_multiverse() -> CardDefinition {
    let text_box = "Exile all creatures. Empower Jace X, where X is the number of creatures exiled this way. (Put that many loyalty counters on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")";
    let mut effects = vec![Effect::exile(ObjectSelector::each(
        Scope::Battlefield,
        CardPredicate::creature(),
    ))];
    effects.extend(Effect::empower_jace(EffectValue::Objects {
        of: Box::new(ObjectSelector::Moved),
        predicate: None,
        in_zone: Some(ZoneType::Exile),
    }));
    CardDefinition {
        key: "fra.overwrite_the_multiverse",
        scryfall_id: "c4554f5b-791b-48f6-bf54-ad28699e1beb",
        printed: PrintedCharacteristics {
            name: "Overwrite the Multiverse".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: text_box.into(),
            spell_effects: effects,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn plan_for_all_outcomes() -> CardDefinition {
    let text_box = "When this enchantment enters, the owner of up to one other target nonland permanent puts it on their choice of the top or bottom of their library.\nWhenever you cast your first noncreature spell each turn, empower Jace 1. (Put a loyalty counter on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")";
    let spec = TargetSpec::Permanent {
        predicate: CardPredicate::nonland(),
    };
    CardDefinition {
        key: "fra.plan_for_all_outcomes",
        scryfall_id: "c4effc17-0d0e-423a-b5f2-597ea6c71f67",
        printed: PrintedCharacteristics {
            name: "Plan for All Outcomes".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            text_box: text_box.into(),
            abilities: vec![
                Ability::enters(vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        another: true,
                        ..TargetRequirement::up_to(1, spec.clone())
                    },
                    effects: vec![Effect::OwnerPutsIntoLibrary {
                        target: spec,
                        top: true,
                    }],
                }]),
                Ability::Triggered {
                    condition: TriggerCondition::Casts {
                        who: Actor::You,
                        predicate: CardPredicate::noncreature(),
                        nth: Some(1),
                        targets: managym_state::ability::SpellTargetFilter::Any,
                    },
                    intervening_if: None,
                    effects: Effect::empower_jace(1),
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn proteges_awakening() -> CardDefinition {
    let text_box = "Empower Jace 6. (Put six loyalty counters on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")\nDraw a card.";
    let mut effects = Effect::empower_jace(6);
    effects.push(Effect::DrawCards { count: 1.into() });
    CardDefinition {
        key: "fra.proteges_awakening",
        scryfall_id: "a08c7ec2-4c6a-4db2-85a7-41afe8731523",
        printed: PrintedCharacteristics {
            name: "Protege's Awakening".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: text_box.into(),
            spell_effects: effects,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn repurposed_enforcer() -> CardDefinition {
    let text_box = "Whenever this creature attacks, empower Jace X, where X is the number of creatures you control. (Put that many loyalty counters on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")";
    CardDefinition {
        key: "fra.repurposed_enforcer",
        scryfall_id: "35000e93-85d3-44f8-976a-5918ee4c71e0",
        printed: PrintedCharacteristics {
            name: "Repurposed Enforcer".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(3),
            toughness: Some(2),
            text_box: text_box.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                effects: Effect::empower_jace(EffectValue::BattlefieldMatching {
                    predicate: CardPredicate::creature(),
                }),
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rewrite_regrets() -> CardDefinition {
    let text_box = "Return target creature or planeswalker card with mana value 6 or less from your graveyard to the battlefield.\nEmpower Jace 2. (Put two loyalty counters on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")";
    let mut effects = vec![Effect::put_onto_battlefield(
        ObjectSelector::Target(TargetSpec::GraveyardCardYouOwn {
            predicate: CardPredicate {
                card_types_any: vec![CardType::Creature, CardType::Planeswalker],
                max_mana_value: Some(6),
                ..Default::default()
            },
        }),
        false,
    )];
    effects.extend(Effect::empower_jace(2));
    CardDefinition {
        key: "fra.rewrite_regrets",
        scryfall_id: "453cfde7-c460-4b55-9472-b714e16f24bb",
        printed: PrintedCharacteristics {
            name: "Rewrite Regrets".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: text_box.into(),
            spell_effects: effects,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn solve_for_disappointment() -> CardDefinition {
    let text_box = "Target opponent reveals their hand. You choose a nonland permanent card from it. That player discards that card.\nEmpower Jace 1. (Put a loyalty counter on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")";
    let mut effects = vec![Effect::RevealHandDiscardChosen {
        target: TargetSpec::Opponent,
        predicate: CardPredicate {
            none_of: vec![
                CardPredicate::card_type(CardType::Land),
                CardPredicate::card_type(CardType::Instant),
                CardPredicate::card_type(CardType::Sorcery),
            ],
            ..Default::default()
        },
    }];
    effects.extend(Effect::empower_jace(1));
    CardDefinition {
        key: "fra.solve_for_disappointment",
        scryfall_id: "7beaa8c9-1a2c-4c88-b579-91e371d8d9e3",
        printed: PrintedCharacteristics {
            name: "Solve for Disappointment".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: text_box.into(),
            spell_effects: effects,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tams_resistance() -> CardDefinition {
    let text_box = "Put a +1/+1 counter on up to one target creature. It gains vigilance until end of turn.\nEmpower Jace 4. (Put four loyalty counters on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")";
    let creature = ObjectSelector::Target(TargetSpec::Creature);
    let mut effects = vec![Effect::TargetClause {
        requirement: TargetRequirement::up_to(1, TargetSpec::Creature),
        effects: vec![
            Effect::PutCounters {
                on: creature.clone(),
                kind: CounterKind::PlusOnePlusOne,
                amount: 1.into(),
            },
            Effect::until_end_of_turn(
                creature,
                Modification::AddKeywords(Keywords::of(&[Keyword::Vigilance])),
            ),
        ],
    }];
    effects.extend(Effect::empower_jace(4));
    CardDefinition {
        key: "fra.tams_resistance",
        scryfall_id: "b3d33df2-a77b-4c2e-ba7f-2cc9c1505f9b",
        printed: PrintedCharacteristics {
            name: "Tam's Resistance".into(),
            mana_cost: Some(ManaCost::parse("{1}{G/U}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: text_box.into(),
            spell_effects: effects,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn theorists_proxy() -> CardDefinition {
    let text_box = "Flash\nWhen this creature enters, empower Jace 3. (Put three loyalty counters on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")\n{U}, Sacrifice this creature: The next spell you cast this turn can't be countered.";
    CardDefinition {
        key: "fra.theorists_proxy",
        scryfall_id: "710302ca-c4be-4069-8ce1-f531414c74e9",
        printed: PrintedCharacteristics {
            name: "Theorist's Proxy".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Illusion".into()],
            power: Some(0),
            toughness: Some(3),
            text_box: text_box.into(),
            abilities: vec![Ability::enters(Effect::empower_jace(3))],
            keywords: Keywords::of(&[Keyword::Flash]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{U}"),
                sacrifice_source: true,
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::NextSpellYouCast,
                    Modification::CantBeCountered,
                )],
                ..Default::default()
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn violent_echoes() -> CardDefinition {
    let text_box = "Violent Echoes deals 6 damage to target creature or planeswalker. If excess damage was dealt to that permanent this way, empower Jace X, where X is that excess damage. (Put that many loyalty counters on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")";
    CardDefinition {
        key: "fra.violent_echoes",
        scryfall_id: "ad03ba90-2442-4a71-94df-2088b5b63662",
        printed: PrintedCharacteristics {
            name: "Violent Echoes".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{R}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: text_box.into(),
            spell_effects: vec![
                Effect::deal_damage(
                    6,
                    ObjectSelector::Target(TargetSpec::Permanent {
                        predicate: CardPredicate {
                            card_types_any: vec![CardType::Creature, CardType::Planeswalker],
                            ..Default::default()
                        },
                    }),
                ),
                Effect::If {
                    condition: Condition::compare(EffectValue::ExcessDamage, CompareOp::Gt, 0),
                    then: Effect::empower_jace(EffectValue::ExcessDamage),
                    otherwise: vec![],
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn vraskas_final_mercy() -> CardDefinition {
    let text_box = "Choose one —\n• You lose 2 life. Destroy target creature or planeswalker.\n• You lose 2 life. Empower Jace 6. (Put six loyalty counters on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")";
    let lose_life = Effect::LoseLife {
        player: PlayerSelector::You,
        amount: 2.into(),
    };
    let mut empower = vec![lose_life.clone()];
    empower.extend(Effect::empower_jace(6));
    CardDefinition {
        key: "fra.vraskas_final_mercy",
        scryfall_id: "992bd991-7cfb-459f-bafd-9a44f3c925c5",
        printed: PrintedCharacteristics {
            name: "Vraska's Final Mercy".into(),
            mana_cost: Some(ManaCost::parse("{B}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: text_box.into(),
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    vec![
                        lose_life,
                        Effect::Destroy {
                            what: ObjectSelector::Target(TargetSpec::Permanent {
                                predicate: CardPredicate {
                                    card_types_any: vec![
                                        CardType::Creature,
                                        CardType::Planeswalker,
                                    ],
                                    ..Default::default()
                                },
                            }),
                        },
                    ],
                    empower,
                ],
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

/// "Planeswalkers you control" (CR 306), the scope every Way grants to.
fn planeswalker() -> CardPredicate {
    CardPredicate::card_type(CardType::Planeswalker)
}

/// "Planeswalkers you control have \"[ability]\"": a layer-6 grant (CR
/// 613.1f) each holder activates as its own loyalty ability, sharing that
/// holder's one loyalty activation each turn (CR 606.3).
fn planeswalkers_you_control_have(ability: ActivatedAbilityDefinition) -> StaticAbility {
    StaticAbility::continuous(
        StaticScope::YouControl(planeswalker()),
        None,
        vec![Modification::GrantActivated(Box::new(ability))],
    )
}

/// The reminder text of "empower Jace N" in the Way cycle's first ability.
fn empower_reminder(name: &str, count: &str) -> String {
    format!(
        "When {name} enters, empower Jace {count_digit}. (Put {count} loyalty counters on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")",
        count_digit = match count {
            "two" => "2",
            "five" => "5",
            "seven" => "7",
            _ => unreachable!("no Way empowers {count}"),
        },
    )
}

/// A Way: a legendary enchantment that empowers Jace as it enters, then
/// either grants planeswalkers you control a loyalty ability or watches them.
struct Way {
    key: &'static str,
    scryfall_id: &'static str,
    name: &'static str,
    mana_cost: &'static str,
    empower: &'static str,
    text: &'static str,
    abilities: Vec<Ability>,
    statics: Vec<StaticAbility>,
}

fn way(way: Way) -> CardDefinition {
    let amount = match way.empower {
        "two" => 2,
        "five" => 5,
        "seven" => 7,
        _ => unreachable!("no Way empowers {}", way.empower),
    };
    let text_box = format!("{}\n{}", empower_reminder(way.name, way.empower), way.text);
    let mut abilities = vec![Ability::enters(Effect::empower_jace(amount))];
    abilities.extend(way.abilities);
    CardDefinition {
        key: way.key,
        scryfall_id: way.scryfall_id,
        printed: PrintedCharacteristics {
            name: way.name.into(),
            mana_cost: Some(ManaCost::parse(way.mana_cost)),
            types: CardTypes::new([CardType::Enchantment]),
            supertypes: vec!["Legendary".into()],
            text_box: text_box.into(),
            abilities,
            statics: way.statics,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn way_of_the_mentor() -> CardDefinition {
    way(Way {
        key: "fra.way_of_the_mentor",
        scryfall_id: "1a59d5b1-12d6-486b-bd29-ca371359addd",
        name: "Way of the Mentor",
        mana_cost: "{2}{W}",
        empower: "five",
        text: "Whenever you gain life, put a loyalty counter on each planeswalker you control.",
        abilities: vec![Ability::when_you_gain_life(Effect::put_counters(
            ObjectSelector::each_you_control(planeswalker()),
            CounterKind::Loyalty,
            1,
        ))],
        statics: Vec::new(),
    })
}

fn way_of_the_necromancer() -> CardDefinition {
    way(Way {
        key: "fra.way_of_the_necromancer",
        scryfall_id: "a0ff9689-ea49-4fff-b37c-4abbaeb0f73d",
        name: "Way of the Necromancer",
        mana_cost: "{1}{B}",
        empower: "two",
        text: "Whenever a creature you control dies, put a loyalty counter on each planeswalker you control.",
        abilities: vec![Ability::Triggered {
            condition: TriggerCondition::Dies {
                subject: TriggerSubject::you_control(CardPredicate::creature()),
            },
            intervening_if: None,
            effects: vec![Effect::put_counters(
                ObjectSelector::each_you_control(planeswalker()),
                CounterKind::Loyalty,
                1,
            )],
        }],
        statics: Vec::new(),
    })
}

fn way_of_the_cryomancer() -> CardDefinition {
    way(Way {
        key: "fra.way_of_the_cryomancer",
        scryfall_id: "838b0efb-7398-4df9-8fdf-b8af43b47938",
        name: "Way of the Cryomancer",
        mana_cost: "{2}{U}",
        empower: "five",
        text: "Planeswalkers you control have \"[−3]: When you next cast an instant or sorcery spell this turn, copy that spell. You may choose new targets for the copy.\"",
        abilities: Vec::new(),
        statics: vec![planeswalkers_you_control_have(
            ActivatedAbilityDefinition::loyalty(
                -3,
                vec![Effect::CreateDelayedTrigger {
                    remember: None,
                    event: DelayedEvent::YouCastSpell(Box::new(CardPredicate::instant_or_sorcery())),
                    frequency: DelayedFrequency::Once,
                    expiry: DelayedExpiry::ThisTurn,
                    effects: vec![Effect::CopyTriggeringObject],
                }],
            ),
        )],
    })
}

fn way_of_the_deathbringer() -> CardDefinition {
    way(Way {
        key: "fra.way_of_the_deathbringer",
        scryfall_id: "12dd46b2-e892-4660-b120-55766fd4d878",
        name: "Way of the Deathbringer",
        mana_cost: "{2}{B}",
        empower: "five",
        text: "Planeswalkers you control have \"[−2]: You may sacrifice a creature. If you do, create a 4/4 green Beast creature token with trample.\"",
        abilities: Vec::new(),
        statics: vec![planeswalkers_you_control_have(
            ActivatedAbilityDefinition::loyalty(
                -2,
                vec![
                    Effect::may_sacrifice(CardPredicate::creature(), false),
                    Effect::if_you_do(vec![Effect::create_tokens("token.beast_4_4_g_trample", 1)]),
                ],
            ),
        )],
    })
}

fn way_of_the_healer() -> CardDefinition {
    way(Way {
        key: "fra.way_of_the_healer",
        scryfall_id: "50326a2a-7e10-464b-a97e-e880bda0558c",
        name: "Way of the Healer",
        mana_cost: "{3}{W}",
        empower: "five",
        text: "Planeswalkers you control have \"[−2]: Create a 2/2 colorless Wizard Soldier creature token named Cadet. Surveil 1.\"",
        abilities: Vec::new(),
        statics: vec![planeswalkers_you_control_have(
            ActivatedAbilityDefinition::loyalty(
                -2,
                vec![
                    Effect::create_tokens("token.cadet", 1),
                    Effect::Surveil { count: 1 },
                ],
            ),
        )],
    })
}

fn way_of_the_pyromancer() -> CardDefinition {
    way(Way {
        key: "fra.way_of_the_pyromancer",
        scryfall_id: "c1a00020-7c14-4503-a057-5763704bb83e",
        name: "Way of the Pyromancer",
        mana_cost: "{1}{R}",
        empower: "two",
        text: "Planeswalkers you control have \"[+1]: Add {R}.\"",
        abilities: Vec::new(),
        // A loyalty ability is never a mana ability (CR 605.1a): it uses the stack.
        statics: vec![planeswalkers_you_control_have(
            ActivatedAbilityDefinition::loyalty(1, vec![Effect::add_mana(Mana::parse("R"))]),
        )],
    })
}

fn way_of_the_warlord() -> CardDefinition {
    let creature_or_planeswalker = TargetSpec::Permanent {
        predicate: CardPredicate::creature_or_planeswalker(),
    };
    way(Way {
        key: "fra.way_of_the_warlord",
        scryfall_id: "6d86e410-20c4-4248-96bf-5780ece6274a",
        name: "Way of the Warlord",
        mana_cost: "{2}{R}",
        empower: "five",
        text: "Planeswalkers you control have \"[−4]: This planeswalker deals 2 damage to up to one target creature or planeswalker and 2 damage to target player.\"",
        abilities: Vec::new(),
        // Two independent target clauses (CR 601.2c): the player is still
        // dealt damage when no creature or planeswalker is chosen.
        statics: vec![planeswalkers_you_control_have(
            ActivatedAbilityDefinition::loyalty(
                -4,
                vec![
                    Effect::TargetClause {
                        requirement: TargetRequirement::up_to(1, creature_or_planeswalker.clone()),
                        effects: vec![Effect::deal_damage(
                            2,
                            ObjectSelector::Target(creature_or_planeswalker),
                        )],
                    },
                    Effect::TargetClause {
                        requirement: TargetRequirement::one(TargetSpec::Player),
                        effects: vec![Effect::DealDamageToPlayer {
                            by: None,
                            player: PlayerSelector::Target(Box::new(TargetSpec::Player)),
                            amount: 2.into(),
                        }],
                    },
                ],
            ),
        )],
    })
}

fn way_of_the_wildspeaker() -> CardDefinition {
    way(Way {
        key: "fra.way_of_the_wildspeaker",
        scryfall_id: "a252cb01-537b-4afe-9abc-81a98c4a1439",
        name: "Way of the Wildspeaker",
        mana_cost: "{4}{G}",
        empower: "seven",
        text: "Planeswalkers you control have \"[−4]: Create a 4/4 green Beast creature token with trample.\"",
        abilities: Vec::new(),
        statics: vec![planeswalkers_you_control_have(
            ActivatedAbilityDefinition::loyalty(
                -4,
                vec![Effect::create_tokens("token.beast_4_4_g_trample", 1)],
            ),
        )],
    })
}

fn way_of_the_mind_sculptor() -> CardDefinition {
    way(Way {
        key: "fra.way_of_the_mind_sculptor",
        scryfall_id: "5838af68-66c3-4fe8-ab89-0a1721b0cfeb",
        name: "Way of the Mind Sculptor",
        mana_cost: "{4}{U}",
        empower: "five",
        text: "Whenever you activate a loyalty ability, if you removed two or more loyalty counters to activate it, draw a card.",
        abilities: vec![Ability::Triggered {
            condition: TriggerCondition::ActivatesLoyaltyAbility {
                who: Actor::You,
                min_counters_removed: 2,
            },
            intervening_if: None,
            effects: vec![Effect::DrawCards { count: 1.into() }],
        }],
        statics: Vec::new(),
    })
}

fn way_of_the_paradox() -> CardDefinition {
    way(Way {
        key: "fra.way_of_the_paradox",
        scryfall_id: "98dc5470-507a-4364-8480-42607255e56c",
        name: "Way of the Paradox",
        mana_cost: "{2}{G}",
        empower: "five",
        text: "Whenever you activate a loyalty ability, you gain 1 life. You may play an additional land this turn.",
        abilities: vec![Ability::Triggered {
            condition: TriggerCondition::ActivatesLoyaltyAbility {
                who: Actor::You,
                min_counters_removed: 0,
            },
            intervening_if: None,
            effects: vec![
                Effect::gain_life(1),
                Effect::until_end_of_turn(ObjectSelector::You, Modification::AdditionalLandPlay),
            ],
        }],
        statics: Vec::new(),
    })
}

fn avatar_of_burgeoning_echoes() -> CardDefinition {
    let text_box = "Landfall — Whenever a land you control enters, empower Jace 2. (Put two loyalty counters on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")\nPlaneswalkers you control have \"[−10]: Put a +1/+1 counter on target creature for each land you control.\"";
    let land = CardPredicate::card_type(CardType::Land);
    CardDefinition {
        key: "fra.avatar_of_burgeoning_echoes",
        scryfall_id: "5905995b-7a20-4602-a7cc-90aa5089a082",
        printed: PrintedCharacteristics {
            name: "Avatar of Burgeoning Echoes".into(),
            mana_cost: Some(ManaCost::parse("{G}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Avatar".into()],
            power: Some(2),
            toughness: Some(3),
            text_box: text_box.into(),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(land.clone()),
                Effect::empower_jace(2),
            )],
            statics: vec![planeswalkers_you_control_have(
                ActivatedAbilityDefinition::loyalty(
                    -10,
                    vec![Effect::put_counters(
                        ObjectSelector::Target(TargetSpec::Creature),
                        CounterKind::PlusOnePlusOne,
                        ObjectSelector::each_you_control(land).count(),
                    )],
                ),
            )],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn kiora_of_salt_and_sand() -> CardDefinition {
    let text_box = "Whenever you attack, if you've activated a loyalty ability this turn, untap target attacking creature. It can't be blocked this turn.\nPlaneswalkers you control have \"[−8]: Create an 8/8 blue Leviathan creature token with hexproof.\"";
    let attacking = TargetSpec::Permanent {
        predicate: CardPredicate {
            attacking: true,
            ..CardPredicate::creature()
        },
    };
    CardDefinition {
        key: "fra.kiora_of_salt_and_sand",
        scryfall_id: "8151f5f5-e9f6-4fbe-b543-f456ebf22aa5",
        printed: PrintedCharacteristics {
            name: "Kiora of Salt and Sand".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Merfolk".into(), "Noble".into()],
            power: Some(2),
            toughness: Some(4),
            text_box: text_box.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(
                    TriggerSubject::you_control(CardPredicate::creature()),
                    Per::Batch,
                ),
                intervening_if: Some(Condition::this_turn_at_least(
                    PlayerSelector::You,
                    TurnCount::LoyaltyActivations,
                    1,
                )),
                effects: vec![
                    Effect::untap(ObjectSelector::Target(attacking.clone())),
                    Effect::until_end_of_turn(
                        ObjectSelector::Target(attacking),
                        Modification::CantBeBlocked,
                    ),
                ],
            }],
            statics: vec![planeswalkers_you_control_have(
                ActivatedAbilityDefinition::loyalty(
                    -8,
                    vec![Effect::create_tokens("token.leviathan_8_8_u_hexproof", 1)],
                ),
            )],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tinybones_pocket_nuisance() -> CardDefinition {
    CardDefinition {
        key: "fra.tinybones_pocket_nuisance",
        scryfall_id: "2f47ddf7-35b6-4205-8045-f057914c5f64",
        printed: PrintedCharacteristics {
            name: "Tinybones, Pocket Nuisance".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Skeleton".into(), "Rogue".into()],
            power: Some(2),
            toughness: Some(1),
            text_box: "When Tinybones enters, each opponent discards a card.\nWhenever a player discards one or more cards, Tinybones deals 1 damage to each opponent.".into(),
            abilities: vec![
                Ability::enters(vec![Effect::ForPlayer {
                    player: PlayerSelector::EachOpponent,
                    effects: vec![Effect::discard()],
                }]),
                Ability::Triggered {
                    condition: TriggerCondition::Discards {
                        who: Actor::AnyPlayer,
                        per: Per::Batch,
                        card: TriggerSubject::any(CardPredicate::default()),
                    },
                    intervening_if: None,
                    effects: vec![Effect::DealDamageToPlayer {
                        by: None,
                        player: PlayerSelector::EachOpponent,
                        amount: 1.into(),
                    }],
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn titanbones_towering_heart() -> CardDefinition {
    CardDefinition {
        key: "fra.titanbones_towering_heart",
        scryfall_id: "edea6f70-a5a7-475d-b7f2-97933d0f32cf",
        printed: PrintedCharacteristics {
            name: "Titanbones, Towering Heart".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Skeleton".into(), "Druid".into()],
            power: Some(4),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Reach]),
            text_box: "Reach\nWhenever you gain life, put two +1/+1 counters on Titanbones.\nWhen you discard this card, you gain 3 life.".into(),
            abilities: vec![
                Ability::when_you_gain_life(Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    2,
                )),
                Ability::Triggered {
                    condition: TriggerCondition::Discards {
                        who: Actor::You,
                        per: Per::Object,
                        card: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![Effect::gain_life(3)],
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn jiang_yanggu_alone() -> CardDefinition {
    CardDefinition {
        key: "fra.jiang_yanggu_alone",
        scryfall_id: "e8c1ce21-b77d-40bf-9ed1-478604e71f5f",
        printed: PrintedCharacteristics {
            name: "Jiang Yanggu, Alone".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Berserker".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Menace]),
            text_box: "Menace\nWhenever a creature you control attacks a player alone, discard a card, then draw a card. Then put a +1/+1 counter on that creature for each card you've discarded this turn.".into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Attacks {
                    subject: TriggerSubject::you_control(CardPredicate::creature()),
                    per: Per::Object,
                    attackers: AttackSize::Alone,
                    attacked: Actor::AnyPlayer,
                    attacked_kind: AttackedKind::Player,
                    nth: None,
                },
                intervening_if: None,
                effects: vec![
                    Effect::discard(),
                    Effect::DrawCards { count: 1.into() },
                    Effect::put_counters(
                        ObjectSelector::Triggering,
                        CounterKind::PlusOnePlusOne,
                        EffectValue::this_turn_count(PlayerSelector::You, TurnCount::CardsDiscarded),
                    ),
                ],
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sanctum_lurker() -> CardDefinition {
    let text_box = "When this creature enters, empower Jace 1. (Put a loyalty counter on a Jace token you control. If you don't control one, first create a blue Jace planeswalker token with \"[−1]: Surveil 1\" and \"[−3]: Draw a card.\")\nPlaneswalkers you control aren't put into their owners' graveyards for having 0 loyalty.\nPlaneswalkers you control have \"[+2]: This planeswalker deals 1 damage to each opponent and you gain 1 life.\"";
    CardDefinition {
        key: "fra.sanctum_lurker",
        scryfall_id: "2185c08f-bb4d-49d5-8b6c-c629a48bb61c",
        printed: PrintedCharacteristics {
            name: "Sanctum Lurker".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Horror".into()],
            power: Some(3),
            toughness: Some(2),
            text_box: text_box.into(),
            abilities: vec![Ability::enters(Effect::empower_jace(1))],
            statics: vec![
                StaticAbility::StateBasedActionDoesntApply {
                    action: StateBasedAction::ZeroLoyalty,
                    scope: StaticScope::YouControl(planeswalker()),
                },
                planeswalkers_you_control_have(ActivatedAbilityDefinition::loyalty(
                    2,
                    vec![
                        Effect::DealDamageToPlayer {
                            by: None,
                            player: PlayerSelector::EachOpponent,
                            amount: 1.into(),
                        },
                        Effect::gain_life(1),
                    ],
                )),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gideon_the_oathless() -> CardDefinition {
    let text_box = "Ward—Discard a card.\nWhenever a creature an opponent controls enters, Gideon deals 1 damage to that player.\nWhenever an opponent activates a loyalty ability, Gideon deals 1 damage to that player.";
    let damage_that_player = || Effect::DealDamageToPlayer {
        by: None,
        player: PlayerSelector::TriggeringPlayer,
        amount: 1.into(),
    };
    CardDefinition {
        key: "fra.gideon_the_oathless",
        scryfall_id: "c985b0d1-25bd-4069-aab7-a566ff27a8f6",
        printed: PrintedCharacteristics {
            name: "Gideon the Oathless".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Mercenary".into()],
            power: Some(3),
            toughness: Some(3),
            text_box: text_box.into(),
            statics: vec![StaticAbility::Ward(PaymentCost::Discard)],
            abilities: vec![
                Ability::when_enters(
                    TriggerSubject::matching(Actor::Opponent, CardPredicate::creature(), false),
                    vec![damage_that_player()],
                ),
                Ability::Triggered {
                    condition: TriggerCondition::ActivatesLoyaltyAbility {
                        who: Actor::Opponent,
                        min_counters_removed: 0,
                    },
                    intervening_if: None,
                    effects: vec![damage_that_player()],
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ajani_resolute() -> CardDefinition {
    let text_box = "Whenever you gain life, put a loyalty counter on Ajani.\n0: You gain 1 life.\n−4: Create a 2/2 white Cat Soldier creature token named Ajani's Pridemate with \"Whenever you gain life, put a +1/+1 counter on this token.\"\n−10: You get an emblem with \"Creatures you control get +2/+2.\"";
    let loyalty = ActivatedAbilityDefinition::loyalty;
    CardDefinition {
        key: "fra.ajani_resolute",
        scryfall_id: "a5e1a7dd-8c49-4435-935c-bcc78704082b",
        printed: PrintedCharacteristics {
            name: "Ajani Resolute".into(),
            types: CardTypes::new([CardType::Planeswalker]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Ajani".into()],
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            loyalty: Some(2),
            text_box: text_box.into(),
            abilities: vec![Ability::when_you_gain_life(Effect::put_counters(
                ObjectSelector::This,
                CounterKind::Loyalty,
                1,
            ))],
            activated_abilities: vec![
                loyalty(0, vec![Effect::gain_life(1)]),
                loyalty(-4, vec![Effect::create_tokens("token.ajanis_pridemate", 1)]),
                loyalty(
                    -10,
                    vec![Effect::CreateEmblem {
                        key: "emblem.ajani_resolute".into(),
                    }],
                ),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ajani_unrelenting() -> CardDefinition {
    let text_box = "Whenever you activate a loyalty ability, create a 2/2 colorless Wizard Soldier creature token named Cadet.\n+1: Creatures you control get +1/+0 and gain haste until end of turn.\n−2: Discard your hand, then draw a card for each creature you control.\n−3: Ajani deals 4 damage to each creature except for tokens you control.";
    let loyalty = ActivatedAbilityDefinition::loyalty;
    CardDefinition {
        key: "fra.ajani_unrelenting",
        scryfall_id: "bc3c096f-7f6c-474c-a2c8-75d3e6ddd6f5",
        printed: PrintedCharacteristics {
            name: "Ajani Unrelenting".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}{R}")),
            types: CardTypes::new([CardType::Planeswalker]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Ajani".into()],
            loyalty: Some(5),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::ActivatesLoyaltyAbility {
                    who: Actor::You,
                    min_counters_removed: 0,
                },
                intervening_if: None,
                effects: vec![Effect::create_tokens("token.cadet", 1)],
            }],
            activated_abilities: vec![
                loyalty(
                    1,
                    Effect::pump_and_grant_until_end_of_turn(
                        ObjectSelector::each_you_control(CardPredicate::creature()),
                        1,
                        0,
                        Keyword::Haste,
                    ),
                ),
                loyalty(
                    -2,
                    vec![
                        Effect::move_to(ObjectSelector::Zone(ZoneType::Hand), ZoneType::Graveyard),
                        Effect::DrawCards {
                            count: ObjectSelector::each_you_control(CardPredicate::creature())
                                .count(),
                        },
                    ],
                ),
                loyalty(
                    -3,
                    vec![Effect::deal_damage(
                        4,
                        ObjectSelector::Each {
                            of: Scope::Battlefield,
                            predicate: CardPredicate::creature(),
                            except: Some(Except::Matching {
                                controlled_by: Actor::You,
                                predicate: Box::new(CardPredicate {
                                    token: true,
                                    ..Default::default()
                                }),
                            }),
                            max_mana_value: None,
                            exact_mana_value: None,
                        },
                    )],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn garruk_curse_breaker() -> CardDefinition {
    let text_box = "Whenever a creature you control with power 4 or greater enters, draw a card.\n+2: Untap up to two target lands.\n−3: Create a 4/4 green Beast creature token with trample.\n−4: Until your next turn, whenever one or more creatures attack one of your opponents, those creatures get +2/+2 and gain trample until end of turn.";
    let loyalty = ActivatedAbilityDefinition::loyalty;
    let land_target = TargetSpec::Permanent {
        predicate: CardPredicate::card_type(CardType::Land),
    };
    CardDefinition {
        key: "fra.garruk_curse_breaker",
        scryfall_id: "90ca5812-ceb5-46bd-b049-aed7ff10e6af",
        printed: PrintedCharacteristics {
            name: "Garruk, Curse Breaker".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}{G}")),
            types: CardTypes::new([CardType::Planeswalker]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Garruk".into()],
            loyalty: Some(5),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate {
                    card_type: Some(CardType::Creature),
                    min_power: Some(4),
                    ..Default::default()
                }),
                vec![Effect::DrawCards { count: 1.into() }],
            )],
            activated_abilities: vec![
                loyalty(
                    2,
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::up_to(2, land_target.clone()),
                        effects: vec![Effect::untap(ObjectSelector::Targets(land_target))],
                    }],
                ),
                loyalty(
                    -3,
                    vec![Effect::create_tokens("token.beast_4_4_g_trample", 1)],
                ),
                loyalty(
                    -4,
                    vec![Effect::CreateDelayedTrigger {
                        event: DelayedEvent::Whenever(Box::new(TriggerCondition::Attacks {
                            subject: TriggerSubject::any(CardPredicate::creature()),
                            per: Per::Batch,
                            attackers: AttackSize::Any,
                            attacked: Actor::Opponent,
                            attacked_kind: AttackedKind::Player,
                            nth: None,
                        })),
                        frequency: DelayedFrequency::EachMatch,
                        expiry: DelayedExpiry::UntilYourNextTurn,
                        remember: None,
                        effects: Effect::pump_and_grant_until_end_of_turn(
                            ObjectSelector::Remembered,
                            2,
                            2,
                            Keyword::Trample,
                        ),
                    }],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn garruk_veiled_butcher() -> CardDefinition {
    let text_box = "If a creature an opponent controls would die, exile it instead.\n+2: Up to one target creature gets -4/-1 until your next turn.\n−2: Each player sacrifices a creature of their choice. If you sacrificed a creature this way, create a 4/4 green Beast creature token with trample.\n−3: Each opponent discards two cards. For each opponent who didn't discard two nonland cards this way, you draw a card.";
    let loyalty = ActivatedAbilityDefinition::loyalty;
    CardDefinition {
        key: "fra.garruk_veiled_butcher",
        scryfall_id: "d48bfb8a-d135-45f3-be99-4694b4b9ab93",
        printed: PrintedCharacteristics {
            name: "Garruk, Veiled Butcher".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}{B}")),
            types: CardTypes::new([CardType::Planeswalker]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Garruk".into()],
            loyalty: Some(5),
            replacement_effects: vec![ReplacementEffect::ExileIfWouldDie {
                controlled_by: Actor::Opponent,
                predicate: CardPredicate::creature(),
            }],
            activated_abilities: vec![
                loyalty(
                    2,
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::up_to(1, TargetSpec::Creature),
                        effects: vec![Effect::ApplyContinuous {
                            affected: ObjectSelector::Target(TargetSpec::Creature),
                            modification: Modification::pump(-4, -1),
                            duration: EffectDuration::UntilYourNextTurn,
                        }],
                    }],
                ),
                loyalty(
                    -2,
                    vec![
                        Effect::EachPlayerSacrifices {
                            predicate: CardPredicate::creature(),
                            count: 1,
                        },
                        Effect::if_you_do(vec![Effect::create_tokens(
                            "token.beast_4_4_g_trample",
                            1,
                        )]),
                    ],
                ),
                loyalty(
                    -3,
                    vec![
                        Effect::ForPlayer {
                            player: PlayerSelector::EachOpponent,
                            effects: vec![Effect::Discard {
                                what: ObjectSelector::You,
                                count: 2,
                            }],
                        },
                        Effect::If {
                            condition: Condition::compare(
                                EffectValue::Objects {
                                    of: Box::new(ObjectSelector::CardsThisWay),
                                    predicate: Some(CardPredicate::nonland()),
                                    in_zone: None,
                                },
                                CompareOp::Lt,
                                2,
                            ),
                            then: vec![Effect::DrawCards { count: 1.into() }],
                            otherwise: Vec::new(),
                        },
                    ],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn jace_reality_sculptor() -> CardDefinition {
    let text_box = "+1: Empower Jace X, where X is the number of Islands you control.\n−3: Until your next turn, whenever a creature attacks you or a planeswalker you control, it gets -5/-0 until end of turn.\n0: Exile all but the bottom card of each opponent's library. Activate only if there are twenty-five or more loyalty counters among Jaces you control.";
    let loyalty = ActivatedAbilityDefinition::loyalty;
    CardDefinition {
        key: "fra.jace_reality_sculptor",
        scryfall_id: "74087795-0b38-4fd2-9841-147583baca41",
        printed: PrintedCharacteristics {
            name: "Jace, Reality Sculptor".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}{U}")),
            types: CardTypes::new([CardType::Planeswalker]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Jace".into()],
            loyalty: Some(5),
            activated_abilities: vec![
                loyalty(
                    1,
                    Effect::empower_jace(
                        ObjectSelector::each_you_control(CardPredicate::subtype("Island")).count(),
                    ),
                ),
                loyalty(
                    -3,
                    vec![Effect::CreateDelayedTrigger {
                        event: DelayedEvent::Whenever(Box::new(TriggerCondition::Attacks {
                            subject: TriggerSubject::any(CardPredicate::creature()),
                            per: Per::Object,
                            attackers: AttackSize::Any,
                            attacked: Actor::You,
                            attacked_kind: AttackedKind::PlayerOrPlaneswalker,
                            nth: None,
                        })),
                        frequency: DelayedFrequency::EachMatch,
                        expiry: DelayedExpiry::UntilYourNextTurn,
                        remember: None,
                        effects: vec![Effect::until_end_of_turn(
                            ObjectSelector::Triggering,
                            Modification::pump(-5, 0),
                        )],
                    }],
                ),
                ActivatedAbilityDefinition {
                    condition: Some(Condition::compare(
                        ObjectSelector::each_you_control(CardPredicate::subtype("Jace")).property(
                            ObjectProperty::Counters(CounterKind::Loyalty),
                            Aggregate::Sum,
                        ),
                        CompareOp::Ge,
                        25,
                    )),
                    ..loyalty(
                        0,
                        vec![Effect::ForPlayer {
                            player: PlayerSelector::EachOpponent,
                            effects: vec![Effect::exile(ObjectSelector::LibraryExceptBottom)],
                        }],
                    )
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn teyo_enters(keyword: Keyword) -> Ability {
    let spec = TargetSpec::PermanentYouControl {
        predicate: CardPredicate::default(),
    };
    Ability::enters(vec![Effect::TargetClause {
        requirement: TargetRequirement::one(spec.clone()),
        effects: vec![
            Effect::until_end_of_turn(
                ObjectSelector::Target(spec.clone()),
                Modification::AddKeywords(Keywords::of(&[keyword])),
            ),
            Effect::If {
                condition: Condition::TargetMatches(CardPredicate::creature()),
                then: vec![Effect::put_counters(
                    ObjectSelector::Target(spec.clone()),
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
                otherwise: Vec::new(),
            },
            Effect::If {
                condition: Condition::TargetMatches(CardPredicate::card_type(
                    CardType::Planeswalker,
                )),
                then: vec![Effect::put_counters(
                    ObjectSelector::Target(spec),
                    CounterKind::Loyalty,
                    1,
                )],
                otherwise: Vec::new(),
            },
        ],
    }])
}

fn teyo_lightshield_expert() -> CardDefinition {
    let text_box = "Flash\nWhen Teyo enters, target permanent you control gains hexproof until end of turn. Put a +1/+1 counter on it if it's a creature. Put a loyalty counter on it if it's a planeswalker. (It can't be the target of spells or abilities your opponents control.)";
    CardDefinition {
        key: "fra.teyo_lightshield_expert",
        scryfall_id: "5f7521d7-9f1f-4f03-b2ea-dd2a1b1e4e5b",
        printed: PrintedCharacteristics {
            name: "Teyo, Lightshield Expert".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Cleric".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![teyo_enters(Keyword::Hexproof)],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn teyo_diamondblade_mage() -> CardDefinition {
    let text_box = "Flash\nWhen Teyo enters, target permanent you control gains deathtouch until end of turn. Put a +1/+1 counter on it if it's a creature. Put a loyalty counter on it if it's a planeswalker.";
    CardDefinition {
        key: "fra.teyo_diamondblade_mage",
        scryfall_id: "100c3b67-0c92-4224-b5ed-67789c612df7",
        printed: PrintedCharacteristics {
            name: "Teyo, Diamondblade Mage".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Warlock".into()],
            power: Some(3),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![teyo_enters(Keyword::Deathtouch)],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn your_fate_ends_here() -> CardDefinition {
    let text_box = "Destroy target creature or planeswalker with mana value 3 or greater. Surveil 1. (Look at the top card of your library. You may put it into your graveyard.)";
    CardDefinition {
        key: "fra.your_fate_ends_here",
        scryfall_id: "25000a17-b701-4d69-b2ef-2c74029199d3",
        printed: PrintedCharacteristics {
            name: "Your Fate Ends Here".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::destroy(ObjectSelector::Target(TargetSpec::Permanent {
                    predicate: CardPredicate {
                        min_mana_value: Some(3),
                        ..CardPredicate::creature_or_planeswalker()
                    },
                })),
                Effect::Surveil { count: 1 },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn terminal_criticism() -> CardDefinition {
    let text_box = "Destroy target creature or planeswalker that's blue or red. You gain 1 life.";
    CardDefinition {
        key: "fra.terminal_criticism",
        scryfall_id: "7ebd7e38-b27c-4c6e-aaea-e8ee5ba5e5df",
        printed: PrintedCharacteristics {
            name: "Terminal Criticism".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::destroy(ObjectSelector::Target(TargetSpec::Permanent {
                    predicate: CardPredicate {
                        colors_any: vec![Color::Blue, Color::Red],
                        ..CardPredicate::creature_or_planeswalker()
                    },
                })),
                Effect::gain_life(1),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn refute_destiny() -> CardDefinition {
    let text_box = "Exile target creature or planeswalker that's green or blue. Surveil 1. (Look at the top card of your library. You may put it into your graveyard.)";
    CardDefinition {
        key: "fra.refute_destiny",
        scryfall_id: "2c588954-c6eb-4aae-a2fa-0651ccf2d90a",
        printed: PrintedCharacteristics {
            name: "Refute Destiny".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::exile(ObjectSelector::Target(TargetSpec::Permanent {
                    predicate: CardPredicate {
                        colors_any: vec![Color::Green, Color::Blue],
                        ..CardPredicate::creature_or_planeswalker()
                    },
                })),
                Effect::Surveil { count: 1 },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn extended_absence() -> CardDefinition {
    let text_box = "Exile target creature or planeswalker. Extended Absence deals 1 damage to each opponent and you gain 1 life.";
    CardDefinition {
        key: "fra.extended_absence",
        scryfall_id: "eb4b6ed8-782e-4473-abc9-d50bf2275c6a",
        printed: PrintedCharacteristics {
            name: "Extended Absence".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::exile(ObjectSelector::Target(TargetSpec::Permanent {
                    predicate: CardPredicate::creature_or_planeswalker(),
                })),
                Effect::DealDamageToPlayer {
                    by: None,
                    player: PlayerSelector::EachOpponent,
                    amount: 1.into(),
                },
                Effect::gain_life(1),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fulminous_forte() -> CardDefinition {
    let text_box = "Choose one —\n• Fulminous Forte deals 1 damage to each creature and planeswalker your opponents control.\n• Fulminous Forte deals 5 damage to target creature or planeswalker.";
    CardDefinition {
        key: "fra.fulminous_forte",
        scryfall_id: "19acb2b5-3b3e-43f0-bd81-8426ed3d9c55",
        printed: PrintedCharacteristics {
            name: "Fulminous Forte".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    vec![Effect::deal_damage(
                        1,
                        ObjectSelector::each(
                            Scope::OpponentsControl,
                            CardPredicate::creature_or_planeswalker(),
                        ),
                    )],
                    vec![Effect::deal_damage(
                        5,
                        ObjectSelector::Target(TargetSpec::Permanent {
                            predicate: CardPredicate::creature_or_planeswalker(),
                        }),
                    )],
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn essence_burn() -> CardDefinition {
    let text_box = "Essence Burn deals 5 damage to target black or green creature or planeswalker. If that permanent would die this turn, exile it instead.";
    let spec = TargetSpec::Permanent {
        predicate: CardPredicate {
            colors_any: vec![Color::Black, Color::Green],
            ..CardPredicate::creature_or_planeswalker()
        },
    };
    CardDefinition {
        key: "fra.essence_burn",
        scryfall_id: "d2e958de-70de-4156-8f9b-b2c0c1ba704a",
        printed: PrintedCharacteristics {
            name: "Essence Burn".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::TargetClause {
                requirement: TargetRequirement::one(spec.clone()),
                effects: vec![
                    Effect::deal_damage(5, ObjectSelector::Target(spec.clone())),
                    Effect::until_end_of_turn(
                        ObjectSelector::Target(spec),
                        Modification::ExileIfWouldDie,
                    ),
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wrath_of_the_bloodmane() -> CardDefinition {
    let text_box = "This spell costs {1} less to cast if you control a legendary creature.\nWrath of the Bloodmane deals 4 damage to target creature or planeswalker.";
    CardDefinition {
        key: "fra.wrath_of_the_bloodmane",
        scryfall_id: "b5b55617-684a-4036-be9b-a3b24fc9cd5a",
        printed: PrintedCharacteristics {
            name: "Wrath of the Bloodmane".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Instant]),
            statics: vec![StaticAbility::CostsLess {
                amount: 1.into(),
                condition: Some(Condition::ControlsAtLeast {
                    distinct_names: false,
                    count: 1,
                    predicate: CardPredicate {
                        supertype: Some("Legendary".into()),
                        ..CardPredicate::creature()
                    },
                }),
            }],
            spell_effects: vec![Effect::deal_damage(
                4,
                ObjectSelector::Target(TargetSpec::Permanent {
                    predicate: CardPredicate::creature_or_planeswalker(),
                }),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn silence_the_echo() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, sacrifice a creature or planeswalker or pay {3}.\nDestroy target creature or planeswalker.";
    CardDefinition {
        key: "fra.silence_the_echo",
        scryfall_id: "f1d274db-751b-4414-a38d-762198168e91",
        printed: PrintedCharacteristics {
            name: "Silence the Echo".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            additional_costs: vec![AdditionalCost::Sacrifice(Box::new(SacrificeCost {
                predicate: CardPredicate::creature_or_planeswalker(),
                another: false,
                or_mana: Some(ManaCost::parse("{3}")),
                count: 1,
            }))],
            spell_effects: vec![Effect::destroy(ObjectSelector::Target(
                TargetSpec::Permanent {
                    predicate: CardPredicate::creature_or_planeswalker(),
                },
            ))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn break_under_pressure() -> CardDefinition {
    let text_box = "Target opponent sacrifices a creature or planeswalker with the greatest mana value among creatures and planeswalkers they control. You gain 2 life.";
    let max_mv = ObjectSelector::each_you_control(CardPredicate::creature_or_planeswalker())
        .property(ObjectProperty::ManaValue, Aggregate::Max);
    CardDefinition {
        key: "fra.break_under_pressure",
        scryfall_id: "46974d94-e900-43e4-92b5-4fb9b9f7cf46",
        printed: PrintedCharacteristics {
            name: "Break Under Pressure".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::ForPlayer {
                    player: PlayerSelector::Target(Box::new(TargetSpec::Opponent)),
                    effects: vec![Effect::SelectCards {
                        from: ObjectSelector::Each {
                            of: Scope::YouControl,
                            predicate: CardPredicate::creature_or_planeswalker(),
                            except: None,
                            max_mana_value: None,
                            exact_mana_value: Some(Box::new(max_mv)),
                        },
                        predicate: CardPredicate::default(),
                        max_mana_value: None,
                        min: 1,
                        max: 1.into(),
                        effects: vec![Effect::Sacrifice {
                            what: ObjectSelector::Selected,
                            optional: false,
                        }],
                        if_declined: Vec::new(),
                    }],
                },
                Effect::gain_life(2),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn awaken_the_inferno() -> CardDefinition {
    let text_box = "Awaken the Inferno deals 6 damage to target creature or planeswalker an opponent controls. Put a +1/+1 counter on up to one target creature you control.\nBasic landcycling {2} ({2}, Discard this card: Search your library for a basic land card, reveal it, put it into your hand, then shuffle.)";
    let opp_target = TargetSpec::PermanentOpponentControls {
        predicate: CardPredicate::creature_or_planeswalker(),
    };
    CardDefinition {
        key: "fra.awaken_the_inferno",
        scryfall_id: "c596c4ec-8480-4be9-a45d-700398a126f6",
        printed: PrintedCharacteristics {
            name: "Awaken the Inferno".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(opp_target.clone()),
                    effects: vec![Effect::deal_damage(6, ObjectSelector::Target(opp_target))],
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, TargetSpec::CreatureYouControl),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::Target(TargetSpec::CreatureYouControl),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                },
            ],
            activated_abilities: vec![basic_landcycling_two()],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn craftwork_crusher() -> CardDefinition {
    let text_box = "Trample\nWhen this creature enters, choose two —\n• This creature deals 4 damage to target creature or planeswalker.\n• Create a 2/2 colorless Wizard Soldier creature token named Cadet.\n• Draw a card.";
    CardDefinition {
        key: "fra.craftwork_crusher",
        scryfall_id: "03f9839c-aa07-4ee7-847b-091e47ab80c4",
        printed: PrintedCharacteristics {
            name: "Craftwork Crusher".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{R}{G}{G}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Boar".into(), "Construct".into()],
            power: Some(7),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::enters(vec![Effect::TriggerModes {
                modes: vec![
                    vec![Effect::deal_damage(
                        4,
                        ObjectSelector::Target(TargetSpec::Permanent {
                            predicate: CardPredicate::creature_or_planeswalker(),
                        }),
                    )],
                    vec![Effect::create_tokens("token.cadet", 1)],
                    vec![Effect::DrawCards { count: 1.into() }],
                ],
                min: 2,
                up_to: Some(2.into()),
                unchosen: false,
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn compel_brutality() -> CardDefinition {
    let text_box = "Choose one —\n• Target creature you control deals damage equal to its power to target creature or planeswalker an opponent controls.\n• Target planeswalker you control deals damage equal to its loyalty to target creature or planeswalker an opponent controls.";
    let opp_target = TargetSpec::PermanentOpponentControls {
        predicate: CardPredicate::creature_or_planeswalker(),
    };
    let own_pw = TargetSpec::PermanentYouControl {
        predicate: CardPredicate::card_type(CardType::Planeswalker),
    };
    let bite_mode = |source_spec: TargetSpec, property: ObjectProperty| {
        vec![
            Effect::TargetClause {
                requirement: TargetRequirement::one(source_spec.clone()),
                effects: vec![Effect::Remember {
                    what: ObjectSelector::Target(source_spec),
                }],
            },
            Effect::TargetClause {
                requirement: TargetRequirement::one(opp_target.clone()),
                effects: vec![Effect::If {
                    condition: Condition::compare(
                        ObjectSelector::Remembered.count(),
                        CompareOp::Ge,
                        1,
                    ),
                    then: vec![Effect::DealDamage {
                        amount: ObjectSelector::Remembered.property(property, Aggregate::Sum),
                        what: ObjectSelector::Target(opp_target.clone()),
                        by: Some(ObjectSelector::Remembered),
                    }],
                    otherwise: Vec::new(),
                }],
            },
        ]
    };
    CardDefinition {
        key: "fra.compel_brutality",
        scryfall_id: "bd32d736-7a58-46b9-90b4-2cac3c3e80a1",
        printed: PrintedCharacteristics {
            name: "Compel Brutality".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    bite_mode(TargetSpec::CreatureYouControl, ObjectProperty::Power),
                    bite_mode(own_pw, ObjectProperty::Counters(CounterKind::Loyalty)),
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn edgar_ancient_bloodlord() -> CardDefinition {
    let text_box = "Whenever another creature or planeswalker you control dies, you gain 1 life.\n{2}, Sacrifice another creature or planeswalker: Put a +1/+1 counter on Edgar. He gains menace until end of turn. (He can't be blocked except by two or more creatures.)";
    CardDefinition {
        key: "fra.edgar_ancient_bloodlord",
        scryfall_id: "7c619fed-2394-4efc-8cdc-6df5f51c1f57",
        printed: PrintedCharacteristics {
            name: "Edgar, Ancient Bloodlord".into(),
            mana_cost: Some(ManaCost::parse("{W}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Vampire".into(), "Noble".into()],
            power: Some(2),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::another_you_control(
                        CardPredicate::creature_or_planeswalker(),
                    ),
                },
                intervening_if: None,
                effects: vec![Effect::gain_life(1)],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                sacrifice: Some(SacrificeCost {
                    predicate: CardPredicate::creature_or_planeswalker(),
                    another: true,
                    or_mana: None,
                    count: 1,
                }),
                effects: vec![
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Menace])),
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

fn liliana_the_faultless() -> CardDefinition {
    let text_box = "Whenever another creature or planeswalker you control enters, you gain 1 life.\n{1}, {T}, Discard a card: Another target creature or planeswalker you control gains hexproof until end of turn.";
    CardDefinition {
        key: "fra.liliana_the_faultless",
        scryfall_id: "70d8c400-87dc-4f15-808f-e54a95d779fc",
        printed: PrintedCharacteristics {
            name: "Liliana the Faultless".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Cleric".into()],
            power: Some(1),
            toughness: Some(1),
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(CardPredicate::creature_or_planeswalker()),
                vec![Effect::gain_life(1)],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}"),
                tap_source: true,
                discard_card: Some(Box::default()),
                effects: vec![Effect::another_target(
                    TargetSpec::PermanentYouControl {
                        predicate: CardPredicate::creature_or_planeswalker(),
                    },
                    |spec| {
                        vec![Effect::until_end_of_turn(
                            ObjectSelector::Target(spec),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
                        )]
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

fn liliana_the_repentant() -> CardDefinition {
    let text_box = "Whenever another creature or planeswalker you control enters, mill two cards.\nExhaust — {5}{B}: Return target creature or planeswalker card from your graveyard to the battlefield. Put a +1/+1 counter on Liliana. Activate only as a sorcery. (Activate each exhaust ability only once.)";
    CardDefinition {
        key: "fra.liliana_the_repentant",
        scryfall_id: "1eb25a6c-d6b4-465d-990e-f1ab86b26b69",
        printed: PrintedCharacteristics {
            name: "Liliana the Repentant".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Warlock".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(CardPredicate::creature_or_planeswalker()),
                vec![Effect::MillCards {
                    count: 2.into(),
                    target: None,
                    player: None,
                }],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                exhaust: true,
                sorcery_timing: true,
                mana_cost: ManaCost::parse("{5}{B}"),
                effects: vec![
                    Effect::put_onto_battlefield(
                        ObjectSelector::Target(TargetSpec::GraveyardCardYouOwn {
                            predicate: CardPredicate::creature_or_planeswalker(),
                        }),
                        false,
                    ),
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn massacre_girl_most_wanted() -> CardDefinition {
    let text_box = "Whenever another creature or planeswalker you control dies, Massacre Girl deals 1 damage to target opponent and you gain 1 life.\nWhenever an opponent is dealt noncombat damage, put a +1/+1 counter on Massacre Girl.";
    CardDefinition {
        key: "fra.massacre_girl_most_wanted",
        scryfall_id: "9028d31f-9c41-47e3-885b-6a869bca8178",
        printed: PrintedCharacteristics {
            name: "Massacre Girl, Most Wanted".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Assassin".into()],
            power: Some(4),
            toughness: Some(4),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::Dies {
                        subject: TriggerSubject::another_you_control(
                            CardPredicate::creature_or_planeswalker(),
                        ),
                    },
                    intervening_if: None,
                    effects: vec![
                        Effect::DealDamageToPlayer {
                            by: None,
                            player: PlayerSelector::Target(Box::new(TargetSpec::Opponent)),
                            amount: 1.into(),
                        },
                        Effect::gain_life(1),
                    ],
                },
                Ability::Triggered {
                    condition: TriggerCondition::DealsDamage {
                        kind: DamageKind::Noncombat,
                        source: TriggerSubject::any(CardPredicate::default()),
                        to: DamageRecipientFilter::Player(Actor::Opponent),
                    },
                    intervening_if: None,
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

fn winter_tormented_loner() -> CardDefinition {
    let text_box = "When Winter enters, you may sacrifice a creature or planeswalker. When you do, each opponent sacrifices a creature of their choice.\nWinter gets +1/+0 for each creature and planeswalker card in your graveyard.";
    CardDefinition {
        key: "fra.winter_tormented_loner",
        scryfall_id: "9670f754-f41f-45ac-8e8b-025ad2c0f66b",
        printed: PrintedCharacteristics {
            name: "Winter, Tormented Loner".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Warlock".into()],
            power: Some(0),
            toughness: Some(3),
            abilities: vec![Ability::enters(vec![
                Effect::may_sacrifice(CardPredicate::creature_or_planeswalker(), false),
                Effect::if_you_do(vec![Effect::WhenYouDo {
                    effects: vec![Effect::ForPlayer {
                        player: PlayerSelector::EachOpponent,
                        effects: vec![Effect::sacrifice(CardPredicate::creature())],
                    }],
                }]),
            ])],
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                None,
                vec![Modification::ModifyPt {
                    power: LayerValue::count(LayerCount::Graveyard {
                        who: Actor::You,
                        predicate: CardPredicate::creature_or_planeswalker(),
                    }),
                    toughness: LayerValue::Fixed(0),
                }],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mabel_bitter_recluse() -> CardDefinition {
    let text_box = "Deathtouch\nWhen Mabel enters, remove up to three counters from another target creature or planeswalker.";
    CardDefinition {
        key: "fra.mabel_bitter_recluse",
        scryfall_id: "b2a412b0-2ae4-4552-bc5e-70654b6b9b4e",
        printed: PrintedCharacteristics {
            name: "Mabel, Bitter Recluse".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Mouse".into(), "Warlock".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![Ability::enters(vec![Effect::another_target(
                TargetSpec::Permanent {
                    predicate: CardPredicate::creature_or_planeswalker(),
                },
                |spec| {
                    vec![Effect::RemoveCounters {
                        from: ObjectSelector::Target(spec),
                        up_to: 3,
                        chosen: None,
                    }]
                },
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn living_library() -> CardDefinition {
    let text_box = "{6}, Sacrifice this creature: Choose target creature or planeswalker an opponent controls. Its owner shuffles it into their library.";
    CardDefinition {
        key: "fra.living_library",
        scryfall_id: "5d4a8e5f-0024-4da3-a2f5-edb48b12e733",
        printed: PrintedCharacteristics {
            name: "Living Library".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Book".into(), "Illusion".into()],
            power: Some(0),
            toughness: Some(4),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{6}"),
                sacrifice_source: true,
                effects: vec![Effect::move_to(
                    ObjectSelector::Target(TargetSpec::PermanentOpponentControls {
                        predicate: CardPredicate::creature_or_planeswalker(),
                    }),
                    ZoneType::Library,
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn identity_echo() -> CardDefinition {
    let text_box = "{3}{R}: Exile target creature or planeswalker you control. Reveal cards from the top of your library until you reveal a creature or planeswalker card. Put that card onto the battlefield and the rest on the bottom of your library in a random order. Activate only as a sorcery.";
    CardDefinition {
        key: "fra.identity_echo",
        scryfall_id: "e600b33b-8916-43dd-95d3-d7cbf874933d",
        printed: PrintedCharacteristics {
            name: "Identity Echo".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{R}"),
                sorcery_timing: true,
                effects: vec![
                    Effect::exile(ObjectSelector::Target(TargetSpec::PermanentYouControl {
                        predicate: CardPredicate::creature_or_planeswalker(),
                    })),
                    Effect::RevealUntil {
                        predicate: CardPredicate::creature_or_planeswalker(),
                        to: ZoneType::Battlefield,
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

fn vindictive_triumph() -> CardDefinition {
    let text_box = "Exile target creature or planeswalker. If that permanent's mana value was 3 or less, return it to the battlefield tapped under your control. Exile it at the beginning of the next end step.";
    let spec = TargetSpec::Permanent {
        predicate: CardPredicate::creature_or_planeswalker(),
    };
    CardDefinition {
        key: "fra.vindictive_triumph",
        scryfall_id: "a803dbe7-153a-4e92-ad4d-c2babebe003d",
        printed: PrintedCharacteristics {
            name: "Vindictive Triumph".into(),
            mana_cost: Some(ManaCost::parse("{W}{B}{B}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::TargetClause {
                requirement: TargetRequirement::one(spec.clone()),
                effects: vec![
                    Effect::exile(ObjectSelector::Target(spec.clone())),
                    Effect::If {
                        condition: Condition::compare(
                            ObjectSelector::Target(spec)
                                .property(ObjectProperty::ManaValue, Aggregate::Sum),
                            CompareOp::Le,
                            3,
                        ),
                        then: vec![
                            Effect::put_onto_battlefield(ObjectSelector::Moved, true),
                            Effect::at_next_end_step(
                                ObjectSelector::Moved,
                                vec![Effect::exile(ObjectSelector::Remembered)],
                            ),
                        ],
                        otherwise: Vec::new(),
                    },
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn entrust_the_spark() -> CardDefinition {
    let text_box = "You may sacrifice a planeswalker. If you do, search your library for a planeswalker card, put it onto the battlefield, then shuffle.";
    let pw = CardPredicate::card_type(CardType::Planeswalker);
    CardDefinition {
        key: "fra.entrust_the_spark",
        scryfall_id: "ca894d25-b9fc-4cd6-8746-70d8c2868721",
        printed: PrintedCharacteristics {
            name: "Entrust the Spark".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::may_sacrifice(pw.clone(), false),
                Effect::if_you_do(vec![Effect::search_library(
                    pw,
                    1.into(),
                    vec![Effect::put_onto_battlefield(
                        ObjectSelector::Selected,
                        false,
                    )],
                )]),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn loyal_tutor() -> CardDefinition {
    let text_box = "Search your library for a planeswalker card, reveal it, then shuffle and put that card on top.";
    CardDefinition {
        key: "fra.loyal_tutor",
        scryfall_id: "490dae91-94ce-42a9-a11f-6c5e77c4e486",
        printed: PrintedCharacteristics {
            name: "Loyal Tutor".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::SelectCards {
                from: ObjectSelector::Zone(ZoneType::Library),
                predicate: CardPredicate::card_type(CardType::Planeswalker),
                max_mana_value: None,
                min: 0,
                max: 1.into(),
                effects: vec![
                    Effect::Reveal {
                        what: ObjectSelector::Selected,
                    },
                    Effect::ShuffleLibrary,
                    Effect::put_in_library(ObjectSelector::Selected, LibraryEnd::Top),
                ],
                if_declined: vec![Effect::ShuffleLibrary],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mind_meanderer() -> CardDefinition {
    let text_box = "Flying\nThis creature has vigilance as long as you control a Jace planeswalker.\nWhen this creature enters, it fights up to one target creature an opponent controls. (Each deals damage equal to its power to the other.)";
    CardDefinition {
        key: "fra.mind_meanderer",
        scryfall_id: "94c290ce-252c-42b3-bcb0-c1ef621df566",
        printed: PrintedCharacteristics {
            name: "Mind Meanderer".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Bird".into(), "Fish".into(), "Illusion".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::This,
                condition: Some(Condition::ControlsAtLeast {
                    distinct_names: false,
                    count: 1,
                    predicate: CardPredicate {
                        card_type: Some(CardType::Planeswalker),
                        subtype: Some("Jace".into()),
                        ..Default::default()
                    },
                }),
                keywords: Keywords::of(&[Keyword::Vigilance]),
            })],
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, TargetSpec::CreatureOpponentControls),
                effects: vec![Effect::Fight {
                    first: ObjectSelector::ExactSource,
                    second: ObjectSelector::Target(TargetSpec::CreatureOpponentControls),
                }],
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn lichs_relic() -> CardDefinition {
    let text_box = "When this Equipment enters, you may pay {2}. When you do, for each opponent, destroy up to one target creature or planeswalker that player controls.\nEquipped creature gets +2/+1.\nEquip {2}";
    let opp_target = TargetSpec::PermanentOpponentControls {
        predicate: CardPredicate::creature_or_planeswalker(),
    };
    CardDefinition {
        key: "fra.lichs_relic",
        scryfall_id: "b105511d-5022-4a84-b6ce-4bb433e93a62",
        printed: PrintedCharacteristics {
            name: "Lich's Relic".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            abilities: vec![Ability::enters(vec![Effect::OptionalPayment {
                cost: PaymentCost::Mana(ManaCost::parse("{2}")),
                if_paid: vec![Effect::WhenYouDo {
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement::up_to(1, opp_target.clone()),
                        effects: vec![Effect::destroy(ObjectSelector::Target(opp_target))],
                    }],
                }],
                if_declined: Vec::new(),
            }])],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::ModifyPt {
                    power: LayerValue::Fixed(2),
                    toughness: LayerValue::Fixed(1),
                }],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn face_yourself() -> CardDefinition {
    let text_box = "For each creature target player controls, create a token that's a copy of that creature, except it has haste and \"At the beginning of the end step, if you don't control a planeswalker, sacrifice this token.\"";
    CardDefinition {
        key: "fra.face_yourself",
        scryfall_id: "3ccf8f64-19bd-4fdf-b70a-30a042bacf2f",
        printed: PrintedCharacteristics {
            name: "Face Yourself".into(),
            mana_cost: Some(ManaCost::parse("{5}{R}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::CreateTokenCopy {
                count: 1.into(),
                of: ObjectSelector::each(Scope::TargetPlayerControls, CardPredicate::creature()),
                exceptions: vec![
                    CopyException::AddKeywords(Keywords::of(&[Keyword::Haste])),
                    CopyException::GrantTriggered(Box::new(Ability::Triggered {
                        condition: TriggerCondition::beginning_of(TurnStep::End, Actor::AnyPlayer),
                        intervening_if: Some(Condition::not(Condition::ControlsAtLeast {
                            distinct_names: false,
                            count: 1,
                            predicate: CardPredicate::card_type(CardType::Planeswalker),
                        })),
                        effects: vec![Effect::sacrifice_this()],
                    })),
                ],
                tapped_and_attacking: false,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cruel_calculations() -> CardDefinition {
    CardDefinition {
        key: "fra.cruel_calculations",
        scryfall_id: "f76c4d8e-3e1f-4264-99af-1b8adb9a06be",
        printed: PrintedCharacteristics {
            name: "Cruel Calculations".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::TargetClause {
                requirement: TargetRequirement::one(TargetSpec::Player),
                effects: vec![Effect::DrawCards {
                    count: EffectValue::this_turn_count(PlayerSelector::TargetClause(0), TurnCount::CardsFromLibraryToGraveyard),
                }],
            }],
            text_box: "Draw X cards, where X is the number of cards that were put into target player's graveyard from their library this turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn scried_or_surveilled() -> Condition {
    Condition::PerformedThisTurn {
        who: Actor::You,
        any_of: vec![KeywordAction::Scry, KeywordAction::Surveil],
    }
}

fn surveillance_phantasm() -> CardDefinition {
    CardDefinition {
        key: "fra.surveillance_phantasm",
        scryfall_id: "9df8a06d-c7de-49af-8c01-06dca3dfef4b",
        printed: PrintedCharacteristics {
            name: "Surveillance Phantasm".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Bird".into(), "Illusion".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Defender, Keyword::Flying, Keyword::Vigilance]),
            statics: vec![StaticAbility::AttacksDespiteDefender(scried_or_surveilled())],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{U}"),
                effects: vec![Effect::Surveil { count: 1 }],
                ..Default::default()
            }],
            text_box: "Defender, flying, vigilance\nAs long as you've scried or surveilled this turn, this creature can attack as though it didn't have defender.\n{3}{U}: Surveil 1.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn desperate_futurescribe() -> CardDefinition {
    CardDefinition {
        key: "fra.desperate_futurescribe",
        scryfall_id: "cfaa3ebd-5c21-4e99-a0dd-8426d19b53a5",
        printed: PrintedCharacteristics {
            name: "Desperate Futurescribe".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Kor".into(), "Scout".into()],
            power: Some(3),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                effects: vec![Effect::another_target(
                    TargetSpec::PermanentYouControl { predicate: CardPredicate::creature() },
                    |spec| {
                        let target = ObjectSelector::Target(spec);
                        vec![Effect::If {
                            condition: scried_or_surveilled(),
                            then: vec![Effect::put_counters(target.clone(), CounterKind::PlusOnePlusOne, 1)],
                            otherwise: vec![Effect::until_end_of_turn(target, Modification::pump(1, 1))],
                        }]
                    },
                )],
            }],
            text_box: "Flying\nAt the beginning of combat on your turn, another target creature you control gets +1/+1 until end of turn. If you've scried or surveilled this turn, put a +1/+1 counter on that creature instead.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn return_with_finality(cost: &str, condition: Condition) -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        zone: ActivationZone::Graveyard,
        mana_cost: ManaCost::parse(cost),
        condition: Some(condition),
        effects: vec![Effect::Move {
            add_type: None,
            what: ObjectSelector::This,
            to: ZoneType::Battlefield,
            tapped: false,
            attacking: false,
            transformed: false,
            under: None,
            with_counter: Some(CounterKind::Finality.into()),
            linked: None,
            library_end: None,
            face_down: false,
            unrevealed: false,
        }],
        ..Default::default()
    }
}

fn proctor_of_potential() -> CardDefinition {
    CardDefinition {
        key: "fra.proctor_of_potential",
        scryfall_id: "cf0eec8c-0475-4050-8144-481a9bb13a0f",
        printed: PrintedCharacteristics {
            name: "Proctor of Potential".into(),
            mana_cost: Some(ManaCost::parse("{W}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Cleric".into()],
            power: Some(3),
            toughness: Some(1),
            abilities: vec![Ability::when_enters(
                TriggerSubject::ThisOr(Box::new(TriggerSubject::another_you_control(CardPredicate::creature()))),
                vec![Effect::Surveil { count: 1 }],
            )],
            activated_abilities: vec![return_with_finality("{W}{U}", scried_or_surveilled())],
            text_box: "Whenever this creature or another creature you control enters, surveil 1.\n{W}{U}: Return this card from your graveyard to the battlefield with a finality counter on it. Activate only if you've scried or surveilled this turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn darklight_phoenix() -> CardDefinition {
    CardDefinition {
        key: "fra.darklight_phoenix",
        scryfall_id: "ec454979-3839-4be3-a34a-9d25482948ba",
        printed: PrintedCharacteristics {
            name: "Darklight Phoenix".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Phoenix".into()],
            power: Some(3),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Haste]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::InGraveyard {
                    condition: Box::new(TriggerCondition::beginning_of(TurnStep::Combat, Actor::You)),
                },
                intervening_if: Some(Condition::this_turn_at_least(PlayerSelector::EachPlayer, TurnCount::CreaturesDied, 2)),
                effects: vec![Effect::put_onto_battlefield(ObjectSelector::This, false)],
            }],
            text_box: "Flying, haste\nAt the beginning of combat on your turn, if two or more creatures died this turn, return this card from your graveyard to the battlefield.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn command_the_stage() -> CardDefinition {
    CardDefinition {
        key: "fra.command_the_stage",
        scryfall_id: "f3307da2-6dad-4ef2-9614-a7d34f38088e",
        printed: PrintedCharacteristics {
            name: "Command the Stage".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::create_tokens("token.cadet", 1),
                Effect::put_counters(
                    ObjectSelector::Each {
                        of: Scope::YouControl,
                        predicate: CardPredicate {
                            token: true,
                            ..CardPredicate::subtype("Wizard")
                        },
                        except: Some(Except::CreatedThisWay),
                        max_mana_value: None,
                        exact_mana_value: None,
                    },
                    CounterKind::PlusOnePlusOne,
                    1,
                ),
            ],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::InGraveyard {
                    condition: Box::new(TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::AnyPlayer)),
                },
                intervening_if: Some(Condition::DealtNoncombatDamage {
                    who: Actor::Opponent,
                    turn: HistoryTurn::LastTurn,
                }),
                effects: vec![Effect::return_to_hand(ObjectSelector::This)],
            }],
            text_box: "Create a 2/2 colorless Wizard Soldier creature token named Cadet, then put a +1/+1 counter on each other Wizard token you control.\nAt the beginning of each upkeep, if an opponent was dealt noncombat damage last turn, return this card from your graveyard to your hand.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn grim_repriser() -> CardDefinition {
    CardDefinition {
        key: "fra.grim_repriser",
        scryfall_id: "8295c48c-b4dd-4bc1-a206-04cf12b79bbd",
        printed: PrintedCharacteristics {
            name: "Grim Repriser".into(),
            mana_cost: Some(ManaCost::parse("{B}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Zombie".into(), "Bard".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::prowess()],
            activated_abilities: vec![return_with_finality("{B}{R}", Condition::DealtNoncombatDamage {
                who: Actor::Opponent,
                turn: HistoryTurn::ThisTurn,
            })],
            text_box: "Prowess\n{B}{R}: Return this card from your graveyard to the battlefield with a finality counter on it. Activate only if an opponent has been dealt noncombat damage this turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ruric_thar_magecrusher() -> CardDefinition {
    CardDefinition {
        key: "fra.ruric_thar_magecrusher",
        scryfall_id: "eed83302-dc2c-45f4-a4bd-af9da51edef5",
        printed: PrintedCharacteristics {
            name: "Ruric Thar, Magecrusher".into(),
            mana_cost: Some(ManaCost::parse("{5}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Ogre".into(), "Warrior".into()],
            supertypes: vec!["Legendary".into()],
            power: Some(7),
            toughness: Some(7),
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Vigilance, Keyword::Trample]),
            statics: vec![
                StaticAbility::CantBeCountered,
                StaticAbility::KeywordGrant(StaticKeywordGrant {
                    scope: StaticScope::This,
                    condition: Some(Condition::not(Condition::SourceDealtCombatDamage)),
                    keywords: Keywords::of(&[Keyword::Hexproof]),
                }),
            ],
            text_box: "This spell can't be countered.\nReach, vigilance, trample\nRuric Thar has hexproof as long as they haven't dealt combat damage yet.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn danitha_sword_of_hope() -> CardDefinition {
    let text_box = "First strike\nWhenever you cast an Equipment spell or a spell that targets a creature you control, draw a card. This ability triggers only once each turn.";
    CardDefinition {
        key: "fra.danitha_sword_of_hope",
        scryfall_id: "d5cb9810-3c2d-4ae4-b8b6-0155ca3f47ad",
        printed: PrintedCharacteristics {
            name: "Danitha, Sword of Hope".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Knight".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::FirstStrike]),
            text_box: text_box.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::AnyOf(vec![
                        TriggerCondition::casts(Actor::You, CardPredicate::subtype("Equipment")),
                        TriggerCondition::Casts {
                            who: Actor::You,
                            predicate: CardPredicate::default(),
                            nth: None,
                            targets: SpellTargetFilter::Matches {
                                quantifier: SpellTargetQuantifier::Any,
                                player: None,
                                permanent: Some(TriggerSubject::matching(
                                    Actor::You,
                                    CardPredicate::creature(),
                                    false,
                                )),
                            },
                        },
                    ])),
                },
                intervening_if: None,
                effects: vec![Effect::DrawCards { count: 1.into() }],
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn danitha_spear_of_agony() -> CardDefinition {
    let text_box = "First strike\nWhenever you cast a spell that targets an opponent or a creature an opponent controls, put a +1/+1 counter on Danitha.";
    CardDefinition {
        key: "fra.danitha_spear_of_agony",
        scryfall_id: "6489814b-3d10-423e-988c-324740d36748",
        printed: PrintedCharacteristics {
            name: "Danitha, Spear of Agony".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Knight".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::FirstStrike]),
            text_box: text_box.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Casts {
                    who: Actor::You,
                    predicate: CardPredicate::default(),
                    nth: None,
                    targets: SpellTargetFilter::Matches {
                        quantifier: SpellTargetQuantifier::Any,
                        player: Some(Actor::Opponent),
                        permanent: Some(TriggerSubject::matching(
                            Actor::Opponent,
                            CardPredicate::creature(),
                            false,
                        )),
                    },
                },
                intervening_if: None,
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tetsuko_umezawa_pursuer() -> CardDefinition {
    let text_box = "Double strike\nProwess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn.)\nWhenever a creature an opponent controls with power or toughness 1 or less blocks, Tetsuko Umezawa deals 1 damage to that creature's controller.";
    CardDefinition {
        key: "fra.tetsuko_umezawa_pursuer",
        scryfall_id: "df818900-ce5e-4b0d-a927-c975cbef7eda",
        printed: PrintedCharacteristics {
            name: "Tetsuko Umezawa, Pursuer".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Mercenary".into()],
            power: Some(2),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::DoubleStrike]),
            text_box: text_box.into(),
            abilities: vec![
                Ability::prowess(),
                Ability::Triggered {
                    condition: TriggerCondition::Blocks {
                        subject: TriggerSubject::matching(
                            Actor::Opponent,
                            CardPredicate {
                                any_of: vec![
                                    CardPredicate {
                                        max_power: Some(1),
                                        ..Default::default()
                                    },
                                    CardPredicate {
                                        max_toughness: Some(1),
                                        ..Default::default()
                                    },
                                ],
                                ..CardPredicate::creature()
                            },
                            false,
                        ),
                        attacker: None,
                    },
                    intervening_if: None,
                    effects: vec![Effect::DealDamageToPlayer {
                        player: PlayerSelector::TriggeringPlayer,
                        amount: 1.into(),
                        by: None,
                    }],
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn roiling_canopy() -> CardDefinition {
    let text_box = "This land enters tapped.\nWhenever a Forest you control enters, if you control at least five other Forests, target creature you control gets +3/+3 until end of turn.\n{T}: Add {G}.";
    let forest = CardPredicate::subtype("Forest");
    let other_forests = ObjectSelector::Each {
        of: Scope::YouControl,
        predicate: forest.clone(),
        except: Some(Except::Triggering),
        max_mana_value: None,
        exact_mana_value: None,
    };
    CardDefinition {
        key: "fra.roiling_canopy",
        scryfall_id: "db61361b-bd12-453e-abc2-bbe09b66e3d9",
        printed: PrintedCharacteristics {
            name: "Roiling Canopy".into(),
            types: CardTypes::new([CardType::Land]),
            replacement_effects: vec![ReplacementEffect::EntersTapped],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("G"),
            }],
            text_box: text_box.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::you_control(forest),
                },
                intervening_if: Some(Condition::compare(other_forests.count(), CompareOp::Ge, 5)),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::PermanentYouControl {
                        predicate: CardPredicate::creature(),
                    }),
                    Modification::pump(3, 3),
                )],
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ingris_stingerquill() -> CardDefinition {
    let text_box = "Flying\nWhenever a creature you control attacks, that creature deals 1 damage to each opponent.\n{4}: Create a 2/2 colorless Wizard Soldier creature token named Cadet. Then creatures you control gain haste until end of turn.";
    CardDefinition {
        key: "fra.ingris_stingerquill",
        scryfall_id: "6471b135-33a8-4005-9a07-ebb74e0bf145",
        printed: PrintedCharacteristics {
            name: "Ingris Stingerquill".into(),
            mana_cost: Some(ManaCost::parse("{B}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Elder".into(), "Sphinx".into()],
            power: Some(1),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            text_box: text_box.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(
                    TriggerSubject::you_control(CardPredicate::creature()),
                    Per::Object,
                ),
                intervening_if: None,
                effects: vec![Effect::DealDamageToPlayer {
                    player: PlayerSelector::EachOpponent,
                    amount: 1.into(),
                    by: Some(ObjectSelector::Triggering),
                }],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}"),
                effects: vec![
                    Effect::create_tokens("token.cadet", 1),
                    Effect::until_end_of_turn(
                        ObjectSelector::each(Scope::YouControl, CardPredicate::creature()),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                    ),
                ],
                ..Default::default()
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gallia_the_merrymaker() -> CardDefinition {
    let text_box = "Haste\nEach other creature you control with a +1/+1 counter on it has haste.\n{1}{R}, {T}: Put a +1/+1 counter on target creature that entered this turn.";
    let target = TargetSpec::Permanent {
        predicate: CardPredicate {
            entered_this_turn: true,
            ..CardPredicate::creature()
        },
    };
    CardDefinition {
        key: "fra.gallia_the_merrymaker",
        scryfall_id: "f27d50f0-d76e-4ce1-a8d9-d997af6a5b41",
        printed: PrintedCharacteristics {
            name: "Gallia, the Merrymaker".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Satyr".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Haste]),
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::OtherYouControl(CardPredicate {
                    with_counter: true,
                    ..CardPredicate::creature()
                }),
                condition: None,
                keywords: Keywords::of(&[Keyword::Haste]),
            })],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{R}"),
                tap_source: true,
                effects: vec![Effect::put_counters(
                    ObjectSelector::Target(target),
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

fn mabel_valley_hero() -> CardDefinition {
    let text_box = "Whenever Mabel or another creature you control enters, put a +1/+1 counter on target creature that entered this turn.";
    let target = TargetSpec::Permanent {
        predicate: CardPredicate {
            entered_this_turn: true,
            ..CardPredicate::creature()
        },
    };
    CardDefinition {
        key: "fra.mabel_valley_hero",
        scryfall_id: "47abea4b-9848-48aa-bc1b-f04f4799e920",
        printed: PrintedCharacteristics {
            name: "Mabel, Valley Hero".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Mouse".into(), "Soldier".into()],
            power: Some(1),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::ThisOr(Box::new(TriggerSubject::another_you_control(
                        CardPredicate::creature(),
                    ))),
                },
                intervening_if: None,
                effects: vec![Effect::put_counters(
                    ObjectSelector::Target(target),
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

fn solitary_cell() -> CardDefinition {
    let text_box = "When this artifact enters, exile target nonland permanent an opponent controls with mana value 3 or less until this artifact leaves the battlefield.\n{1}, {T}, Discard a legendary card: Draw a card.";
    let target = TargetSpec::PermanentOpponentControls {
        predicate: CardPredicate {
            max_mana_value: Some(3),
            ..CardPredicate::nonland()
        },
    };
    CardDefinition {
        key: "fra.solitary_cell",
        scryfall_id: "5142bbb6-194c-4b12-b11a-1a21c9fe81a6",
        printed: PrintedCharacteristics {
            name: "Solitary Cell".into(),
            mana_cost: Some(ManaCost::parse("{R}{W}")),
            types: CardTypes::new([CardType::Artifact]),
            abilities: vec![Ability::enters(vec![Effect::exile_linked(
                ObjectSelector::Target(target),
                LinkedExile::UntilSourceLeaves,
            )])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}"),
                tap_source: true,
                discard_card: Some(Box::new(CardPredicate {
                    supertype: Some("legendary".into()),
                    ..Default::default()
                })),
                effects: vec![Effect::DrawCards { count: 1.into() }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn germinate_recruits() -> CardDefinition {
    let text_box = "Create X 2/2 colorless Wizard Soldier creature tokens named Cadet, where X is the amount of life you gained this turn.";
    CardDefinition {
        key: "fra.germinate_recruits",
        scryfall_id: "1b5d7d19-b32a-4786-ae9a-00da5e6658ad",
        printed: PrintedCharacteristics {
            name: "Germinate Recruits".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::create_tokens(
                "token.cadet",
                EffectValue::this_turn_count(PlayerSelector::You, TurnCount::LifeGained),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn unflinching_hortimancer() -> CardDefinition {
    let text_box = "Ward {1} (Whenever this creature becomes the target of a spell or ability an opponent controls, counter it unless that player pays {1}.)\nWhenever you gain life, put a +1/+1 counter on this creature.";
    CardDefinition {
        key: "fra.unflinching_hortimancer",
        scryfall_id: "63f82985-c9c2-4d0a-ac4f-560166bebd9f",
        printed: PrintedCharacteristics {
            name: "Unflinching Hortimancer".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Cleric".into()],
            power: Some(2),
            toughness: Some(1),
            statics: vec![StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse(
                "{1}",
            )))],
            abilities: vec![Ability::when_you_gain_life(Effect::put_counters(
                ObjectSelector::This,
                CounterKind::PlusOnePlusOne,
                1,
            ))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn apex_witchstalker() -> CardDefinition {
    let text_box = "Menace (This creature can't be blocked except by two or more creatures.)\nWhen this creature enters or dies, you gain 2 life.\nBasic landcycling {2} ({2}, Discard this card: Search your library for a basic land card, reveal it, put it into your hand, then shuffle.)";
    CardDefinition {
        key: "fra.apex_witchstalker",
        scryfall_id: "cd56f047-6bdc-4e83-8a7c-923ebad26302",
        printed: PrintedCharacteristics {
            name: "Apex Witchstalker".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Wolf".into()],
            power: Some(6),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::AnyOf(vec![
                    TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    TriggerCondition::Dies {
                        subject: TriggerSubject::This,
                    },
                ]),
                intervening_if: None,
                effects: vec![Effect::gain_life(2)],
            }],
            activated_abilities: vec![basic_landcycling_two()],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn master_of_barbs() -> CardDefinition {
    let text_box = "Menace\nWhenever one or more opponents are dealt noncombat damage, creatures you control get +1/+0 until end of turn.";
    CardDefinition {
        key: "fra.master_of_barbs",
        scryfall_id: "4404d9d4-9cdd-4dad-a4f6-574d90db5052",
        printed: PrintedCharacteristics {
            name: "Master of Barbs".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Lizard".into(), "Bard".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsDamage {
                    kind: DamageKind::Noncombat,
                    source: TriggerSubject::any(CardPredicate::default()),
                    to: DamageRecipientFilter::Player(Actor::Opponent),
                },
                intervening_if: None,
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate::creature()),
                    Modification::pump(1, 0),
                )],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gardenize() -> CardDefinition {
    let text_box = "Whenever a creature you control dies, put a charge counter on this enchantment.\nAt the beginning of your first main phase, add {G} for each charge counter on this enchantment.";
    CardDefinition {
        key: "fra.gardenize",
        scryfall_id: "930b89c3-4433-48de-829f-20fc3dbfced9",
        printed: PrintedCharacteristics {
            name: "Gardenize".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::Dies {
                        subject: TriggerSubject::you_control(CardPredicate::creature()),
                    },
                    intervening_if: None,
                    effects: vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::Charge,
                        1,
                    )],
                },
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::FirstMain, Actor::You),
                    intervening_if: None,
                    effects: vec![Effect::AddMana {
                        mana: Mana::parse("G"),
                        amount: ObjectSelector::This.property(
                            ObjectProperty::Counters(CounterKind::Charge),
                            Aggregate::Sum,
                        ),
                        until_end_of_combat: false,
                    }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn greenhouse_propagator() -> CardDefinition {
    let text_box = "Whenever another creature you control enters, you gain 1 life.\n{T}: Add {G}.";
    CardDefinition {
        key: "fra.greenhouse_propagator",
        scryfall_id: "a56e0f91-b128-4693-a949-53cb403f4fbf",
        printed: PrintedCharacteristics {
            name: "Greenhouse Propagator".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Cat".into(), "Druid".into()],
            power: Some(2),
            toughness: Some(3),
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(CardPredicate::creature()),
                vec![Effect::gain_life(1)],
            )],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("G"),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bloombrute() -> CardDefinition {
    let text_box = "Whenever you gain life, draw a card. This ability triggers only once each turn.\n{4}{G}{W}: Target creature gains trample and lifelink until end of turn.";
    CardDefinition {
        key: "fra.bloombrute",
        scryfall_id: "6b804503-9c70-4b1f-bb13-a65fb6dd3ef8",
        printed: PrintedCharacteristics {
            name: "Bloombrute".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Plant".into(), "Elemental".into()],
            power: Some(4),
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::GainsLife {
                        who: Actor::You,
                        nth: None,
                    }),
                },
                intervening_if: None,
                effects: vec![Effect::DrawCards { count: 1.into() }],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}{G}{W}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::Creature),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Trample, Keyword::Lifelink])),
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn denzilore_fatehold() -> CardDefinition {
    let text_box = "Flash\nFlying\nWhenever you scry or surveil, put a +1/+1 counter on each creature you control.";
    CardDefinition {
        key: "fra.denzilore_fatehold",
        scryfall_id: "986f9e98-9d8d-428b-9187-860745cf3269",
        printed: PrintedCharacteristics {
            name: "Denzilore Fatehold".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Elder".into(), "Sphinx".into()],
            power: Some(3),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flash, Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: when_you_scry_or_surveil(),
                intervening_if: None,
                effects: vec![Effect::put_counters(
                    ObjectSelector::each_you_control(CardPredicate::creature()),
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

fn kwia_vigorbloom() -> CardDefinition {
    let text_box = "Flying, vigilance, lifelink, ward {2}\nWhenever you gain life, create a colorless artifact token named Lotus with \"{T}, Sacrifice this token: Add three mana of any one color.\" This ability triggers only once each turn.";
    CardDefinition {
        key: "fra.kwia_vigorbloom",
        scryfall_id: "2d6ff182-a853-4898-895b-072c89324ca7",
        printed: PrintedCharacteristics {
            name: "Kwia Vigorbloom".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Elder".into(), "Sphinx".into()],
            power: Some(6),
            toughness: Some(6),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance, Keyword::Lifelink]),
            statics: vec![StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse(
                "{2}",
            )))],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::GainsLife {
                        who: Actor::You,
                        nth: None,
                    }),
                },
                intervening_if: None,
                effects: vec![Effect::create_tokens("token.lotus", 1)],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn solarium_sentry() -> CardDefinition {
    let text_box = "Whenever an opponent casts a spell with mana value 2 or less, you gain 2 life.";
    CardDefinition {
        key: "fra.solarium_sentry",
        scryfall_id: "1ef12dcf-df50-4da6-8c4c-e2937ba9698e",
        printed: PrintedCharacteristics {
            name: "Solarium Sentry".into(),
            mana_cost: Some(ManaCost::parse("{G}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Cat".into(), "Soldier".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(
                    Actor::Opponent,
                    CardPredicate {
                        max_mana_value: Some(2),
                        ..Default::default()
                    },
                ),
                intervening_if: None,
                effects: vec![Effect::gain_life(2)],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn koth_of_the_homestead() -> CardDefinition {
    let text_box = "Landfall — Whenever a land you control enters, you gain 1 life.\nWhenever a Plains you control enters, put a +1/+1 counter on target creature.";
    CardDefinition {
        key: "fra.koth_of_the_homestead",
        scryfall_id: "920703fd-2a2f-454b-8829-af8f2afda4f4",
        printed: PrintedCharacteristics {
            name: "Koth of the Homestead".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Citizen".into()],
            power: Some(2),
            toughness: Some(3),
            abilities: vec![
                Ability::when_enters(
                    TriggerSubject::you_control(CardPredicate::card_type(CardType::Land)),
                    vec![Effect::gain_life(1)],
                ),
                Ability::when_enters(
                    TriggerSubject::you_control(CardPredicate::subtype("Plains")),
                    vec![Effect::put_counters(
                        ObjectSelector::Target(TargetSpec::Creature),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn lyra_archangel_of_dawn() -> CardDefinition {
    let text_box = "Flying\nWhenever you gain life, put a +1/+1 counter on each Angel you control.";
    CardDefinition {
        key: "fra.lyra_archangel_of_dawn",
        scryfall_id: "86a3866e-68a8-402c-baf0-1908e98e3995",
        printed: PrintedCharacteristics {
            name: "Lyra, Archangel of Dawn".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Angel".into(), "Knight".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::when_you_gain_life(Effect::put_counters(
                ObjectSelector::each_you_control(CardPredicate::subtype("Angel")),
                CounterKind::PlusOnePlusOne,
                1,
            ))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn saheeli_consul_of_oversight() -> CardDefinition {
    let text_box = "Flying\nWhenever you scry or surveil, create a 1/1 colorless Thopter artifact creature token with flying. This ability triggers only once each turn.";
    CardDefinition {
        key: "fra.saheeli_consul_of_oversight",
        scryfall_id: "07572be0-6610-493c-a21e-14b78e9805c9",
        printed: PrintedCharacteristics {
            name: "Saheeli, Consul of Oversight".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Advisor".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(when_you_scry_or_surveil()),
                },
                intervening_if: None,
                effects: vec![Effect::create_tokens("token.thopter_1_1_c_flying", 1)],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn lyra_tolarian_archangel() -> CardDefinition {
    let text_box = "Flying\nAt the beginning of each end step, if you've drawn three or more cards this turn, create a 3/3 blue Angel creature token with flying.\n{3}{U}{U}: Until end of turn, whenever Lyra deals combat damage to a player, draw two cards.";
    CardDefinition {
        key: "fra.lyra_tolarian_archangel",
        scryfall_id: "a5183681-447b-4023-91f7-00e9338f4417",
        printed: PrintedCharacteristics {
            name: "Lyra, Tolarian Archangel".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Angel".into(), "Wizard".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::AnyPlayer),
                intervening_if: Some(Condition::this_turn_at_least(
                    PlayerSelector::You,
                    TurnCount::CardsDrawn,
                    3,
                )),
                effects: vec![Effect::create_tokens("token.angel_3_3_u_flying", 1)],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{U}{U}"),
                effects: vec![Effect::CreateDelayedTrigger {
                    event: DelayedEvent::Whenever(Box::new(TriggerCondition::DealsCombatDamage {
                        subject: TriggerSubject::This,
                        to: Some(Actor::AnyPlayer),
                        per: Per::Object,
                    })),
                    frequency: DelayedFrequency::EachMatch,
                    expiry: DelayedExpiry::ThisTurn,
                    remember: None,
                    effects: vec![Effect::DrawCards { count: 2.into() }],
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn proft_consulting_detective() -> CardDefinition {
    let text_box = "Whenever you scry or surveil, you may pay {2}. If you do, put a +1/+1 counter on Proft and draw a card. (Draw after you scry or surveil.)";
    CardDefinition {
        key: "fra.proft_consulting_detective",
        scryfall_id: "b8466593-40fe-4557-89b2-760c1c92087b",
        printed: PrintedCharacteristics {
            name: "Proft, Consulting Detective".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Detective".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                condition: when_you_scry_or_surveil(),
                intervening_if: None,
                effects: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::parse("{2}")),
                    if_paid: vec![
                        Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                        Effect::DrawCards { count: 1.into() },
                    ],
                    if_declined: Vec::new(),
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn koth_the_geomancer() -> CardDefinition {
    let text_box = "Reach\nLandfall — Whenever a land you control enters, Koth deals 1 damage to each opponent. If that land is a Mountain, add {R}.";
    CardDefinition {
        key: "fra.koth_the_geomancer",
        scryfall_id: "54f64e95-5a97-4d7c-9939-7f33a3165562",
        printed: PrintedCharacteristics {
            name: "Koth, the Geomancer".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Warrior".into()],
            power: Some(3),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Reach]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::card_type(CardType::Land)),
                vec![
                    Effect::DealDamageToPlayer {
                        player: PlayerSelector::EachOpponent,
                        amount: 1.into(),
                        by: None,
                    },
                    Effect::If {
                        condition: Condition::TriggeringMatches(CardPredicate::subtype("Mountain")),
                        then: vec![Effect::add_mana(Mana::parse("R"))],
                        otherwise: Vec::new(),
                    },
                ],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn edgar_moonlit_sovereign() -> CardDefinition {
    let text_box = "Flash\nAt the beginning of your end step, if you didn't cast a spell this turn, put two +1/+1 counters on Edgar.\n{4}{G}: Put a +1/+1 counter on each creature you control with a +1/+1 counter on it.";
    CardDefinition {
        key: "fra.edgar_moonlit_sovereign",
        scryfall_id: "dad6afc9-8505-4cdd-bf79-e9ba4670f2bb",
        printed: PrintedCharacteristics {
            name: "Edgar, Moonlit Sovereign".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Werewolf".into(), "Noble".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: Some(Condition::not(Condition::CastThisTurn(
                    CardPredicate::default(),
                ))),
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    2,
                )],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}{G}"),
                effects: vec![Effect::put_counters(
                    ObjectSelector::each_you_control(CardPredicate {
                        with_counter: true,
                        ..CardPredicate::creature()
                    }),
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

fn fateshaper_aspirant() -> CardDefinition {
    let creature = ObjectSelector::Target(TargetSpec::Creature);
    let text_box = "When this creature enters, choose one —\n• Return target legendary card from your graveyard to your hand.\n• Put a +1/+1 counter on target creature. It gains vigilance and indestructible until end of turn.";
    CardDefinition {
        key: "fra.fateshaper_aspirant",
        scryfall_id: "f0c8400d-824f-4d79-84bc-7615a0deb831",
        printed: PrintedCharacteristics {
            name: "Fateshaper Aspirant".into(),
            mana_cost: Some(ManaCost::parse("{4}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Rhino".into(), "Cleric".into()],
            power: Some(3),
            toughness: Some(4),
            abilities: vec![Ability::enters(vec![Effect::TriggerModes {
                modes: vec![
                    vec![Effect::return_to_hand(ObjectSelector::Target(
                        TargetSpec::GraveyardCardYouOwn {
                            predicate: CardPredicate {
                                supertype: Some("legendary".into()),
                                ..Default::default()
                            },
                        },
                    ))],
                    vec![
                        Effect::put_counters(creature.clone(), CounterKind::PlusOnePlusOne, 1),
                        Effect::until_end_of_turn(
                            creature,
                            Modification::AddKeywords(Keywords::of(&[
                                Keyword::Vigilance,
                                Keyword::Indestructible,
                            ])),
                        ),
                    ],
                ],
                min: 1,
                up_to: Some(1.into()),
                unchosen: false,
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn flickering_hound() -> CardDefinition {
    let target = TargetSpec::CreatureYouControl;
    let text_box = "Whenever you cast a creature spell, exile up to one other target creature you control, then return that card to the battlefield under its owner's control.";
    CardDefinition {
        key: "fra.flickering_hound",
        scryfall_id: "686f3a25-305d-4f02-8972-eba7b8e9635f",
        printed: PrintedCharacteristics {
            name: "Flickering Hound".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Dog".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::creature()),
                intervening_if: None,
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 0,
                        ..TargetRequirement::another(target.clone())
                    },
                    effects: vec![
                        Effect::exile(ObjectSelector::Target(target)),
                        Effect::return_to_owner(ObjectSelector::Moved, false, None),
                    ],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn generous_revival() -> CardDefinition {
    let text_box = "Return target creature card with mana value 3 or less from your graveyard to the battlefield with an additional +1/+1 counter on it.\nFlashback {4}{W}";
    CardDefinition {
        key: "fra.generous_revival",
        scryfall_id: "f82f181b-a43b-4cec-b8f6-f6c1dd4c64fd",
        printed: PrintedCharacteristics {
            name: "Generous Revival".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            statics: vec![StaticAbility::Flashback(ManaCost::parse("{4}{W}"))],
            spell_effects: vec![Effect::return_to_owner(
                ObjectSelector::Target(TargetSpec::GraveyardCardYouOwn {
                    predicate: CardPredicate {
                        max_mana_value: Some(3),
                        ..CardPredicate::creature()
                    },
                }),
                false,
                Some(CounterKind::PlusOnePlusOne.into()),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn graft_surgeon() -> CardDefinition {
    let target = TargetSpec::CreatureYouControl;
    let text_box = "This creature enters with a +1/+1 counter on it.\nWhen this creature dies, put its counters on up to one target creature you control.";
    CardDefinition {
        key: "fra.graft_surgeon",
        scryfall_id: "32a7a905-11bf-4b66-a28e-1066a0e372b8",
        printed: PrintedCharacteristics {
            name: "Graft Surgeon".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Cleric".into()],
            power: Some(2),
            toughness: Some(2),
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                on: EntryScope::This,
                kind: CounterKind::PlusOnePlusOne,
                count: 1.into(),
                condition: None,
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::This,
                },
                intervening_if: None,
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 0,
                        ..TargetRequirement::one(target.clone())
                    },
                    effects: vec![Effect::PutCountersFrom {
                        from: ObjectSelector::Triggering,
                        on: ObjectSelector::Target(target),
                    }],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn memory_trap() -> CardDefinition {
    let text_box = "When this enchantment enters, exile target nonland permanent an opponent controls until this enchantment leaves the battlefield.";
    CardDefinition {
        key: "fra.memory_trap",
        scryfall_id: "2f5345ae-4489-4d05-b2d5-c71285254f05",
        printed: PrintedCharacteristics {
            name: "Memory Trap".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::enters(vec![Effect::exile_until_source_leaves(
                TargetSpec::PermanentOpponentControls {
                    predicate: CardPredicate::nonland(),
                },
                1,
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn predictive_preparations() -> CardDefinition {
    CardDefinition {
        key: "fra.predictive_preparations",
        scryfall_id: "50a0e5f0-3c39-4f16-9a73-eec8ef71f12e",
        printed: PrintedCharacteristics {
            name: "Predictive Preparations".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            statics: vec![StaticAbility::Flashback(ManaCost::parse("{3}{W}"))],
            targeting: vec![TargetRequirement {
                max: 2,
                ..TargetRequirement::one(TargetSpec::Creature)
            }],
            spell_effects: vec![Effect::put_counters(
                ObjectSelector::Targets(TargetSpec::Creature),
                CounterKind::PlusOnePlusOne,
                1,
            )],
            text_box:
                "Put a +1/+1 counter on each of one or two target creatures.\nFlashback {3}{W}"
                    .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn shatterwing_pegasus() -> CardDefinition {
    CardDefinition {
        key: "fra.shatterwing_pegasus",
        scryfall_id: "e29095de-59ec-4562-ba8e-73f952e457ae",
        printed: PrintedCharacteristics {
            name: "Shatterwing Pegasus".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Pegasus".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}{W}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate::creature()),
                    Modification::pump(1, 1),
                )],
                ..Default::default()
            }],
            text_box: "Flying\n{4}{W}: Creatures you control get +1/+1 until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn surgical_precision() -> CardDefinition {
    let text_box = "Choose one —\n• Destroy target creature with toughness 4 or greater. You gain 1 life.\n• You draw a card and gain 2 life.";
    CardDefinition {
        key: "fra.surgical_precision",
        scryfall_id: "d3acf176-ef02-4729-88c4-0f0dfbfdada4",
        printed: PrintedCharacteristics {
            name: "Surgical Precision".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    vec![
                        Effect::destroy(ObjectSelector::Target(TargetSpec::Permanent {
                            predicate: CardPredicate {
                                min_toughness: Some(4),
                                ..CardPredicate::creature()
                            },
                        })),
                        Effect::gain_life(1),
                    ],
                    vec![Effect::DrawCards { count: 1.into() }, Effect::gain_life(2)],
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cryotheory_adept() -> CardDefinition {
    let target = ObjectSelector::Target(TargetSpec::Creature);
    let text_box = "Prowess\n{3}{U}, Exile this card from your graveyard: Tap target creature and put a stun counter on it. Activate only as a sorcery.";
    CardDefinition {
        key: "fra.cryotheory_adept",
        scryfall_id: "9ba1f7ce-3404-4932-9795-22967707f762",
        printed: PrintedCharacteristics {
            name: "Cryotheory Adept".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(1),
            abilities: vec![Ability::prowess()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                exile_source: true,
                sorcery_timing: true,
                mana_cost: ManaCost::parse("{3}{U}"),
                effects: vec![
                    Effect::tap(target.clone()),
                    Effect::put_counters(target, CounterKind::Stun, 1),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn divining_duelist() -> CardDefinition {
    let target = ObjectSelector::Target(TargetSpec::Creature);
    let text_box = "Flash\nWhen this creature enters, choose one —\n• Tap target creature.\n• Untap target creature.\n• Draw a card, then discard a card.";
    CardDefinition {
        key: "fra.divining_duelist",
        scryfall_id: "960c7335-331d-488b-be68-2ad1c1c695dc",
        printed: PrintedCharacteristics {
            name: "Divining Duelist".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Merfolk".into(), "Wizard".into()],
            power: Some(3),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::enters(vec![Effect::TriggerModes {
                modes: vec![
                    vec![Effect::tap(target.clone())],
                    vec![Effect::untap(target)],
                    vec![Effect::DrawCards { count: 1.into() }, Effect::discard()],
                ],
                min: 1,
                up_to: Some(1.into()),
                unchosen: false,
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn icy_reception() -> CardDefinition {
    let target = TargetSpec::SpellMatching {
        predicate: CardPredicate {
            any_of: vec![
                CardPredicate::creature(),
                CardPredicate {
                    supertype: Some("legendary".into()),
                    ..Default::default()
                },
            ],
            ..Default::default()
        },
    };
    let text_box = "Choose one —\n• Counter target creature or legendary spell unless its controller pays {3}.\n• Target creature gets -5/-0 until end of turn.";
    CardDefinition {
        key: "fra.icy_reception",
        scryfall_id: "8d754b96-5e44-45af-9c7a-b0da59fbe4c3",
        printed: PrintedCharacteristics {
            name: "Icy Reception".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(target),
                        effects: vec![Effect::CounterUnlessPays {
                            cost: PaymentCost::Mana(ManaCost::parse("{3}")),
                        }],
                    }],
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::Creature),
                        Modification::pump(-5, 0),
                    )],
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn perfected_theory() -> CardDefinition {
    let text_box = "Choose one —\n• Target creature has base power and toughness 1/1 until end of turn.\n• Target creature has base power and toughness 4/5 until end of turn.";
    CardDefinition {
        key: "fra.perfected_theory",
        scryfall_id: "d0ecae06-bc5a-4886-84df-c2900816f226",
        printed: PrintedCharacteristics {
            name: "Perfected Theory".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Modal {
                modes: [(1, 1), (4, 5)]
                    .into_iter()
                    .map(|(power, toughness)| {
                        vec![Effect::until_end_of_turn(
                            ObjectSelector::Target(TargetSpec::Creature),
                            Modification::base_pt(Some(power), Some(toughness)),
                        )]
                    })
                    .collect(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn precise_redaction() -> CardDefinition {
    CardDefinition {
        key: "fra.precise_redaction",
        scryfall_id: "9244efad-35ab-45c0-b173-4bc68276cb67",
        printed: PrintedCharacteristics {
            name: "Precise Redaction".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::CounterSpell {
                what: ObjectSelector::Target(TargetSpec::SpellMatching {
                    predicate: CardPredicate {
                        colors_any: vec![Color::White, Color::Black],
                        ..Default::default()
                    },
                }),
                exile: false,
            }],
            text_box: "Counter target white or black spell.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sphinx_of_false_conclusions() -> CardDefinition {
    let text_box = "Flash\nFlying\nWhenever this creature attacks, draw a card, then discard a card.\nWhen this creature dies, if it isn't a token, create a token that's a copy of it.";
    CardDefinition {
        key: "fra.sphinx_of_false_conclusions",
        scryfall_id: "08ffbd51-2bd3-4262-8809-09576ce2b6f5",
        printed: PrintedCharacteristics {
            name: "Sphinx of False Conclusions".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Sphinx".into(), "Illusion".into()],
            power: Some(4),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flash, Keyword::Flying]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    effects: vec![Effect::DrawCards { count: 1.into() }, Effect::discard()],
                },
                Ability::Triggered {
                    condition: TriggerCondition::Dies {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: Some(Condition::TriggeringMatches(CardPredicate::nontoken())),
                    effects: vec![Effect::CreateTokenCopy {
                        count: 1.into(),
                        of: ObjectSelector::Triggering,
                        exceptions: vec![],
                        tapped_and_attacking: false,
                    }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn undulating_witness() -> CardDefinition {
    CardDefinition {
        key: "fra.undulating_witness",
        scryfall_id: "0adbb4b2-a142-48da-8f4b-fa91529dbac4",
        printed: PrintedCharacteristics {
            name: "Undulating Witness".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Serpent".into()],
            power: Some(3),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Flying]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{2}"),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::pump(1, -1),
                    )],
                    ..Default::default()
                },
                basic_landcycling_two(),
            ],
            text_box:
                "Flying\n{2}: This creature gets +1/-1 until end of turn.\nBasic landcycling {2}"
                    .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cast_away_doubt() -> CardDefinition {
    CardDefinition {
        key: "fra.cast_away_doubt",
        scryfall_id: "3b5b28a4-0abd-4dc2-9856-c9a8d27f6a2d",
        printed: PrintedCharacteristics {
            name: "Cast Away Doubt".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::DrawCards { count: 2.into() },
                Effect::DealDamageToPlayer {
                    player: PlayerSelector::EachPlayer,
                    amount: 2.into(),
                    by: None,
                },
            ],
            text_box: "Draw two cards. Cast Away Doubt deals 2 damage to each player.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn multiply_by_zero() -> CardDefinition {
    CardDefinition {
        key: "fra.multiply_by_zero",
        scryfall_id: "90d684a4-9639-4792-8760-2011a7a85370",
        printed: PrintedCharacteristics {
            name: "Multiply by Zero".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::Creature),
                Modification::base_pt(Some(0), Some(0)),
            )],
            text_box: "Target creature has base power and toughness 0/0 until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rampart_hunter() -> CardDefinition {
    let text_box = "Deathtouch\nWhen this creature enters, target creature gets +2/+2 and gains deathtouch until end of turn.";
    CardDefinition {
        key: "fra.rampart_hunter",
        scryfall_id: "f4a80225-7459-4151-86bb-8fdea31c39a6",
        printed: PrintedCharacteristics {
            name: "Rampart Hunter".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Horror".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![Ability::enters(Effect::pump_and_grant_until_end_of_turn(
                ObjectSelector::Target(TargetSpec::Creature),
                2,
                2,
                Keyword::Deathtouch,
            ))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rank_rat() -> CardDefinition {
    CardDefinition {
        key: "fra.rank_rat",
        scryfall_id: "4ff6da82-d7dd-4b59-b7e6-30670cea7169",
        printed: PrintedCharacteristics {
            name: "Rank Rat".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Zombie".into(), "Rat".into()],
            power: Some(1),
            toughness: Some(1),
            abilities: vec![Ability::enters(vec![Effect::ForPlayer {
                player: PlayerSelector::EachOpponent,
                effects: vec![Effect::discard()],
            }])],
            text_box: "When this creature enters, each opponent discards a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn screeching_soulbreaker() -> CardDefinition {
    let text_box = "Flying\nWhenever this creature attacks, it deals 1 damage to each opponent and you gain 1 life.";
    CardDefinition {
        key: "fra.screeching_soulbreaker",
        scryfall_id: "738667a1-c184-43ea-829f-49fbb69b6fc0",
        printed: PrintedCharacteristics {
            name: "Screeching Soulbreaker".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Siren".into(), "Bard".into()],
            power: Some(1),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                effects: vec![
                    Effect::DealDamageToPlayer {
                        player: PlayerSelector::EachOpponent,
                        amount: 1.into(),
                        by: None,
                    },
                    Effect::gain_life(1),
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn artifist_acumen() -> CardDefinition {
    CardDefinition {
        key: "fra.artifist_acumen",
        scryfall_id: "7d3b720d-f27c-462a-8f80-15748e5086e1",
        printed: PrintedCharacteristics {
            name: "Artifist Acumen".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate::creature()),
                    Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike])),
                ),
                Effect::DrawCards { count: 1.into() },
            ],
            text_box: "Creatures you control gain first strike until end of turn.\nDraw a card."
                .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn chandras_emberling() -> CardDefinition {
    let text_box =
        "Haste\nWhenever you cast a noncreature spell, put a +1/+1 counter on this creature.";
    CardDefinition {
        key: "fra.chandras_emberling",
        scryfall_id: "3a64c5f4-9cfc-4d19-bd99-13d619b1aa9d",
        printed: PrintedCharacteristics {
            name: "Chandra's Emberling".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Gremlin".into(), "Elemental".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Haste]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                intervening_if: None,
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

fn when_you_scry_or_surveil() -> TriggerCondition {
    TriggerCondition::Performs {
        who: Actor::You,
        any_of: vec![KeywordAction::Scry, KeywordAction::Surveil],
    }
}

fn basic_landcycling_two() -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        zone: ActivationZone::Hand,
        discard_source: true,
        cycling: true,
        mana_cost: ManaCost::parse("{2}"),
        effects: vec![Effect::search_library(
            CardPredicate::basic_land(),
            1.into(),
            vec![Effect::return_to_hand(ObjectSelector::Selected)],
        )],
        ..Default::default()
    }
}

/// "Creatures you control get +X/+0 until end of turn, where X is the number
/// of artifacts you control": X is counted once, as the instruction resolves.
fn artifacts_you_control() -> EffectValue {
    EffectValue::BattlefieldMatching {
        predicate: CardPredicate::card_type(CardType::Artifact),
    }
}

fn craterclaw_colossus() -> CardDefinition {
    let creatures = ObjectSelector::each_you_control(CardPredicate::creature());
    let text_box = "Haste\nWhen this creature enters, creatures you control gain trample and get +X/+0 until end of turn, where X is the number of artifacts you control.";
    CardDefinition {
        key: "fra.craterclaw_colossus",
        scryfall_id: "47793a51-08c6-4ad2-a7e5-a4484d83a5cd",
        printed: PrintedCharacteristics {
            name: "Craterclaw Colossus".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}{R}{R}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Beast".into(), "Construct".into()],
            power: Some(5),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Haste]),
            abilities: vec![Ability::enters(vec![
                Effect::until_end_of_turn(
                    creatures.clone(),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                ),
                Effect::until_end_of_turn(
                    creatures,
                    Modification::ModifyPt {
                        power: artifacts_you_control(),
                        toughness: 0.into(),
                    },
                ),
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn eardrum_rattler() -> CardDefinition {
    let target = TargetSpec::PermanentYouControl {
        predicate: CardPredicate {
            max_power: Some(2),
            ..CardPredicate::creature()
        },
    };
    CardDefinition {
        key: "fra.eardrum_rattler",
        scryfall_id: "5f8771f9-8128-4818-a11d-41ea368cf697",
        printed: PrintedCharacteristics {
            name: "Eardrum Rattler".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Bard".into()],
            power: Some(2),
            toughness: Some(2),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}"),
                tap_source: true,
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::another(target.clone()),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(target),
                        Modification::CantBeBlocked,
                    )],
                }],
                ..Default::default()
            }],
            text_box: "{1}, {T}: Another target creature you control with power 2 or less can't be blocked this turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn heartstring_puller() -> CardDefinition {
    CardDefinition {
        key: "fra.heartstring_puller",
        scryfall_id: "cbfe3354-7ced-4773-9a4e-a937ae9f94f8",
        printed: PrintedCharacteristics {
            name: "Heartstring Puller".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Sorcerer".into()],
            power: Some(3),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.cadet",
                1,
            )])],
            text_box: "Trample\nWhen this creature enters, create a 2/2 colorless Wizard Soldier creature token named Cadet.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn skilled_battlecarver() -> CardDefinition {
    CardDefinition {
        key: "fra.skilled_battlecarver",
        scryfall_id: "0e44f959-1322-4abd-b6eb-dea992307c0c",
        printed: PrintedCharacteristics {
            name: "Skilled Battlecarver".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Warrior".into()],
            power: Some(2),
            toughness: Some(1),
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::YourTurn),
                vec![Modification::AddKeywords(Keywords::of(&[
                    Keyword::FirstStrike,
                ]))],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{R}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(1, 0),
                )],
                ..Default::default()
            }],
            text_box: "During your turn, this creature has first strike.\n{1}{R}: This creature gets +1/+0 until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bestial_incursion() -> CardDefinition {
    CardDefinition {
        key: "fra.bestial_incursion",
        scryfall_id: "e0de5f66-f0df-4866-9f73-104ce50411b4",
        printed: PrintedCharacteristics {
            name: "Bestial Incursion".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            statics: vec![StaticAbility::Flashback(ManaCost::parse("{5}{G}"))],
            spell_effects: vec![Effect::create_tokens("token.beast_4_4_g_trample", 1)],
            text_box: "Create a 4/4 green Beast creature token with trample.\nFlashback {5}{G} (You may cast this card from your graveyard for its flashback cost. Then exile it.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn flourishing_grapple() -> CardDefinition {
    let victim = TargetSpec::PermanentOpponentControls {
        predicate: CardPredicate {
            colors_any: vec![Color::Red, Color::White],
            ..CardPredicate::creature_or_planeswalker()
        },
    };
    let grappler = TargetSpec::CreatureYouControl;
    let text_box = "Target creature or planeswalker an opponent controls that's red or white loses all abilities until end of turn. Target creature you control deals damage equal to its power to that permanent.";
    CardDefinition {
        key: "fra.flourishing_grapple",
        scryfall_id: "f71958e9-6d6d-4393-8b49-567103b50877",
        printed: PrintedCharacteristics {
            name: "Flourishing Grapple".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Instant]),
            // "That permanent" is the first clause's target, so the second
            // clause reaches it only while it is still legal (CR 608.2b).
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(victim.clone()),
                    effects: vec![
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(victim.clone()),
                            Modification::LoseAllAbilities,
                        ),
                        Effect::Remember {
                            what: ObjectSelector::Target(victim),
                        },
                    ],
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::one(grappler.clone()),
                    effects: vec![Effect::DealDamage {
                        amount: ObjectSelector::Target(grappler.clone())
                            .property(ObjectProperty::Power, Aggregate::Sum),
                        what: ObjectSelector::Remembered,
                        by: Some(ObjectSelector::Target(grappler)),
                    }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn restore_with_empathy() -> CardDefinition {
    CardDefinition {
        key: "fra.restore_with_empathy",
        scryfall_id: "3546b93b-a7d1-451d-a369-22cc8ddcd00d",
        printed: PrintedCharacteristics {
            name: "Restore with Empathy".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::return_to_hand(ObjectSelector::Target(TargetSpec::GraveyardCardYouOwn {
                    predicate: CardPredicate::permanent(),
                })),
                Effect::gain_life(4),
            ],
            text_box:
                "Return target permanent card from your graveyard to your hand. You gain 4 life."
                    .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn simulacrum_shaper() -> CardDefinition {
    let text_box = "When this creature enters, you may search your library for a basic land card, put that card onto the battlefield tapped, then shuffle.\nWhen this creature dies, draw a card.";
    CardDefinition {
        key: "fra.simulacrum_shaper",
        scryfall_id: "7c725702-8696-4e5a-8318-62f5e2616d52",
        printed: PrintedCharacteristics {
            name: "Simulacrum Shaper".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Druid".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![
                Ability::enters(vec![Effect::Modal {
                    modes: vec![
                        vec![Effect::search_library(
                            CardPredicate::basic_land(),
                            1.into(),
                            vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                        )],
                        vec![],
                    ],
                }]),
                Ability::Triggered {
                    condition: TriggerCondition::Dies {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![Effect::DrawCards { count: 1.into() }],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sureshot_sower() -> CardDefinition {
    CardDefinition {
        key: "fra.sureshot_sower",
        scryfall_id: "b635389c-e286-4edb-80d1-23dbe4a18857",
        printed: PrintedCharacteristics {
            name: "Sureshot Sower".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Archer".into()],
            power: Some(3),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Reach]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Hand,
                discard_source: true,
                mana_cost: ManaCost::parse("{3}{G}"),
                effects: vec![Effect::destroy(ObjectSelector::Target(flying_creature()))],
                ..Default::default()
            }],
            text_box: "Reach\n{3}{G}, Discard this card: Destroy target creature with flying."
                .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn flying_creature() -> TargetSpec {
    TargetSpec::Permanent {
        predicate: CardPredicate {
            keyword: Some(Keyword::Flying),
            ..CardPredicate::creature()
        },
    }
}

fn tethermages_advantage() -> CardDefinition {
    let target = ObjectSelector::Target(TargetSpec::Creature);
    let mut effects =
        Effect::pump_and_grant_until_end_of_turn(target.clone(), 2, 2, Keyword::Reach);
    effects.push(Effect::untap(target));
    CardDefinition {
        key: "fra.tethermages_advantage",
        scryfall_id: "38589a7c-9cfb-4bcc-845e-9dc205095853",
        printed: PrintedCharacteristics {
            name: "Tethermage's Advantage".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: effects,
            text_box: "Target creature gets +2/+2 and gains reach until end of turn. Untap it."
                .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn vinelasher_adept() -> CardDefinition {
    let text_box = "Reach\nWhen this creature enters, put three +1/+1 counters on target creature.\nBasic landcycling {2} ({2}, Discard this card: Search your library for a basic land card, reveal it, put it into your hand, then shuffle.)";
    CardDefinition {
        key: "fra.vinelasher_adept",
        scryfall_id: "e5ed142b-2b61-4ef5-8b23-2db2a0a0319d",
        printed: PrintedCharacteristics {
            name: "Vinelasher Adept".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Rhino".into(), "Soldier".into()],
            power: Some(2),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Reach]),
            abilities: vec![Ability::enters(vec![Effect::put_counters(
                ObjectSelector::Target(TargetSpec::Creature),
                CounterKind::PlusOnePlusOne,
                3,
            )])],
            activated_abilities: vec![basic_landcycling_two()],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wrecking_gecko() -> CardDefinition {
    let text_box = "Ward {2} (Whenever this creature becomes the target of a spell or ability an opponent controls, counter it unless that player pays {2}.)\n{6}{G}{G}: This creature gets +4/+4 and gains trample until end of turn.";
    CardDefinition {
        key: "fra.wrecking_gecko",
        scryfall_id: "3d693cb0-681e-480a-8f70-07e94c39225c",
        printed: PrintedCharacteristics {
            name: "Wrecking Gecko".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Lizard".into(), "Construct".into()],
            power: Some(5),
            toughness: Some(5),
            statics: vec![StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse(
                "{2}",
            )))],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{6}{G}{G}"),
                effects: Effect::pump_and_grant_until_end_of_turn(
                    ObjectSelector::This,
                    4,
                    4,
                    Keyword::Trample,
                ),
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn aerid_konstrari() -> CardDefinition {
    let text_box = "Flying\nWhen Aerid Konstrari enters or dies, create a Heartwood token. (It's a red and green artifact with \"{T}: Add {R} or {G}.\")\n{6}: Create a Heartwood token. Then Aerid Konstrari gets +X/+0 until end of turn, where X is the number of artifacts you control.";
    CardDefinition {
        key: "fra.aerid_konstrari",
        scryfall_id: "f17d2792-b075-4c47-ad38-e7a7eaee5f8c",
        printed: PrintedCharacteristics {
            name: "Aerid Konstrari".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Elder".into(), "Sphinx".into()],
            power: Some(5),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::AnyOf(vec![
                    TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    TriggerCondition::Dies {
                        subject: TriggerSubject::This,
                    },
                ]),
                intervening_if: None,
                effects: vec![Effect::create_tokens("token.heartwood", 1)],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{6}"),
                effects: vec![
                    Effect::create_tokens("token.heartwood", 1),
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::ModifyPt {
                            power: artifacts_you_control(),
                            toughness: 0.into(),
                        },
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

fn blessed_ghoul() -> CardDefinition {
    CardDefinition {
        key: "fra.blessed_ghoul",
        scryfall_id: "bb975803-9bf2-401e-9414-d272df314398",
        printed: PrintedCharacteristics {
            name: "Blessed Ghoul".into(),
            mana_cost: Some(ManaCost::parse("{W/B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Zombie".into(), "Cleric".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Lifelink]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{2}{W/B}"),
                effects: vec![Effect::return_to_hand(ObjectSelector::This)],
                ..Default::default()
            }],
            text_box: "Lifelink\n{2}{W/B}: Return this card from your graveyard to your hand."
                .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn charge_the_sanctum() -> CardDefinition {
    let target = ObjectSelector::Target(TargetSpec::Creature);
    let mut empower =
        Effect::pump_and_grant_until_end_of_turn(target.clone(), 2, 0, Keyword::FirstStrike);
    empower.push(Effect::put_counters(target, CounterKind::PlusOnePlusOne, 1));
    let text_box = "Choose one —\n• Creatures you control get +2/+0 until end of turn.\n• Target creature gets +2/+0 and gains first strike until end of turn. Put a +1/+1 counter on it.";
    CardDefinition {
        key: "fra.charge_the_sanctum",
        scryfall_id: "87b40df5-5c0a-41f5-a09c-a04f17066a91",
        printed: PrintedCharacteristics {
            name: "Charge the Sanctum".into(),
            mana_cost: Some(ManaCost::parse("{2}{R/W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::each_you_control(CardPredicate::creature()),
                        Modification::pump(2, 0),
                    )],
                    empower,
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ferocity_of_the_hunt() -> CardDefinition {
    let text_box = "Flash\nEnchant creature\nEnchanted creature gets +1/+0 and has deathtouch.\nWhen enchanted creature dies, return that card to the battlefield tapped under its owner's control.";
    CardDefinition {
        key: "fra.ferocity_of_the_hunt",
        scryfall_id: "a9793ce9-5a0b-41fe-b9ad-02f6f7da2481",
        printed: PrintedCharacteristics {
            name: "Ferocity of the Hunt".into(),
            mana_cost: Some(ManaCost::parse("{1}{B/G}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            keywords: Keywords::of(&[Keyword::Flash]),
            targeting: vec![TargetRequirement::one(TargetSpec::Creature)],
            spell_effects: vec![Effect::AttachSourceTo {
                what: ObjectSelector::Target(TargetSpec::Creature),
            }],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::pump(1, 0),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Deathtouch])),
                ],
            )],
            // A token that dies leaves no card to return (CR 111.7).
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::Attached,
                },
                intervening_if: None,
                effects: vec![Effect::return_to_owner(
                    ObjectSelector::Triggering,
                    true,
                    None,
                )],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn frostbite_pyromental() -> CardDefinition {
    let text_box = "Trample, haste\nWhenever this creature deals combat damage to a player, draw two cards.\nAt the beginning of the end step, sacrifice this creature.";
    CardDefinition {
        key: "fra.frostbite_pyromental",
        scryfall_id: "7a44581f-8fc4-457d-888a-1e211090ee7e",
        printed: PrintedCharacteristics {
            name: "Frostbite Pyromental".into(),
            mana_cost: Some(ManaCost::parse("{U}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elemental".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Trample, Keyword::Haste]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::DealsCombatDamage {
                        subject: TriggerSubject::This,
                        to: Some(Actor::AnyPlayer),
                        per: Per::Object,
                    },
                    intervening_if: None,
                    effects: vec![Effect::DrawCards { count: 2.into() }],
                },
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::End, Actor::AnyPlayer),
                    intervening_if: None,
                    effects: vec![Effect::sacrifice_this()],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn konstrari_charm() -> CardDefinition {
    let target = ObjectSelector::Target(TargetSpec::Creature);
    let text_box = "Choose one —\n• Konstrari Charm deals 6 damage to target creature with flying.\n• Put two +1/+1 counters on target creature. It gains trample until end of turn.\n• Add {C}{C}{C}.";
    CardDefinition {
        key: "fra.konstrari_charm",
        scryfall_id: "7d29dfa1-9582-47bc-8f42-62b611bdcc4e",
        printed: PrintedCharacteristics {
            name: "Konstrari Charm".into(),
            mana_cost: Some(ManaCost::parse("{R}{G}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    vec![Effect::deal_damage(
                        6,
                        ObjectSelector::Target(flying_creature()),
                    )],
                    vec![
                        Effect::put_counters(target.clone(), CounterKind::PlusOnePlusOne, 2),
                        Effect::until_end_of_turn(
                            target,
                            Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                        ),
                    ],
                    vec![Effect::add_mana(Mana::parse("CCC"))],
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn stingerquill_charm() -> CardDefinition {
    let text_box = "Choose one —\n• Stingerquill Charm deals 3 damage to any target.\n• Target creature gains first strike and deathtouch until end of turn.\n• Create a 2/2 colorless Wizard Soldier creature token named Cadet. It gains haste until end of turn.";
    CardDefinition {
        key: "fra.stingerquill_charm",
        scryfall_id: "81733ff7-e611-43ee-bf38-6bb700676017",
        printed: PrintedCharacteristics {
            name: "Stingerquill Charm".into(),
            mana_cost: Some(ManaCost::parse("{B}{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    vec![Effect::deal_damage(
                        3,
                        ObjectSelector::Target(TargetSpec::AnyTarget),
                    )],
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::Creature),
                        Modification::AddKeywords(Keywords::of(&[
                            Keyword::FirstStrike,
                            Keyword::Deathtouch,
                        ])),
                    )],
                    vec![
                        Effect::create_tokens("token.cadet", 1),
                        Effect::until_end_of_turn(
                            ObjectSelector::CreatedThisWay,
                            Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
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

fn stinging_vitriol() -> CardDefinition {
    let text_box = "Stinging Vitriol deals 2 damage to target opponent. That player reveals their hand. You choose a nonland card from it. They discard that card.";
    CardDefinition {
        key: "fra.stinging_vitriol",
        scryfall_id: "a7d78297-7411-4ec5-8931-a25146869d5b",
        printed: PrintedCharacteristics {
            name: "Stinging Vitriol".into(),
            mana_cost: Some(ManaCost::parse("{B}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::deal_damage(2, ObjectSelector::Target(TargetSpec::Opponent)),
                Effect::RevealHandDiscardChosen {
                    target: TargetSpec::Opponent,
                    predicate: CardPredicate::nonland(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn theorix_charm() -> CardDefinition {
    let text_box = "Choose one —\n• Counter target noncreature spell unless its controller pays {2}.\n• Target creature gets -2/-2 until end of turn.\n• Mill three cards, then draw a card. (To mill three cards, put the top three cards of your library into your graveyard.)";
    CardDefinition {
        key: "fra.theorix_charm",
        scryfall_id: "2835c9aa-0904-44db-8da2-e8c4e04201aa",
        printed: PrintedCharacteristics {
            name: "Theorix Charm".into(),
            mana_cost: Some(ManaCost::parse("{U}{B}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(TargetSpec::SpellMatching {
                            predicate: CardPredicate::noncreature(),
                        }),
                        effects: vec![Effect::CounterUnlessPays {
                            cost: PaymentCost::Mana(ManaCost::parse("{2}")),
                        }],
                    }],
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::Creature),
                        Modification::pump(-2, -2),
                    )],
                    vec![
                        Effect::MillCards {
                            count: 3.into(),
                            target: None,
                            player: None,
                        },
                        Effect::DrawCards { count: 1.into() },
                    ],
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn twisted_fates() -> CardDefinition {
    let nonland = TargetSpec::Permanent {
        predicate: CardPredicate::nonland(),
    };
    CardDefinition {
        key: "fra.twisted_fates",
        scryfall_id: "c7c0765d-38fd-4d7b-bfb4-49b10ff5939b",
        printed: PrintedCharacteristics {
            name: "Twisted Fates".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{W}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            // Two clauses bind two targets; either can become illegal
            // without stopping the other (CR 608.2b).
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(nonland.clone()),
                    effects: vec![Effect::destroy(ObjectSelector::Target(nonland))],
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::Player),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::each(
                            Scope::TargetPlayerControls,
                            CardPredicate::creature(),
                        ),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                },
            ],
            text_box: "Destroy target nonland permanent. Put a +1/+1 counter on each creature target player controls.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn vigorbloom_charm() -> CardDefinition {
    let protected = TargetSpec::PermanentYouControl {
        predicate: CardPredicate::default(),
    };
    let text_box = "Choose one —\n• Target permanent you control gains hexproof and indestructible until end of turn.\n• You draw a card and gain 3 life.\n• Put a +1/+1 counter on target creature you control. Then it fights target creature an opponent controls. (Each deals damage equal to its power to the other.)";
    CardDefinition {
        key: "fra.vigorbloom_charm",
        scryfall_id: "2b198e10-b507-4314-a29c-a219f06e48b7",
        printed: PrintedCharacteristics {
            name: "Vigorbloom Charm".into(),
            mana_cost: Some(ManaCost::parse("{G}{W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Modal {
                modes: vec![
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(protected),
                        Modification::AddKeywords(Keywords::of(&[
                            Keyword::Hexproof,
                            Keyword::Indestructible,
                        ])),
                    )],
                    vec![Effect::DrawCards { count: 1.into() }, Effect::gain_life(3)],
                    // Each creature is its own clause: the counter lands
                    // while the opposing creature alone is illegal, and no
                    // fight happens unless both are still legal (CR 701.14b).
                    vec![
                        Effect::TargetClause {
                            requirement: TargetRequirement::one(TargetSpec::CreatureYouControl),
                            effects: vec![Effect::put_counters(
                                ObjectSelector::Target(TargetSpec::CreatureYouControl),
                                CounterKind::PlusOnePlusOne,
                                1,
                            )],
                        },
                        Effect::TargetClause {
                            requirement: TargetRequirement::one(
                                TargetSpec::CreatureOpponentControls,
                            ),
                            effects: vec![Effect::fight_last_target()],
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

fn afterthought_sentry() -> CardDefinition {
    let card = TargetSpec::GraveyardCard {
        predicate: CardPredicate::default(),
    };
    let text_box = "{2}: This creature gains flying until end of turn.\nWhenever this creature attacks, exile up to one target card from a graveyard.";
    CardDefinition {
        key: "fra.afterthought_sentry",
        scryfall_id: "4d4b3bf7-a149-4099-b97d-4e36a87dfa60",
        printed: PrintedCharacteristics {
            name: "Afterthought Sentry".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Gargoyle".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, card.clone()),
                    effects: vec![Effect::exile(ObjectSelector::Target(card))],
                }],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn archive_arbiter() -> CardDefinition {
    let text_box = "Flying\nWhen this creature enters, choose one —\n• Destroy target noncreature, nonland permanent.\n• You gain 4 life.";
    CardDefinition {
        key: "fra.archive_arbiter",
        scryfall_id: "024bce1e-a5f3-4292-bc17-d0355a5d65e1",
        printed: PrintedCharacteristics {
            name: "Archive Arbiter".into(),
            mana_cost: Some(ManaCost::parse("{6}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Sphinx".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![Effect::TriggerModes {
                modes: vec![
                    vec![Effect::destroy(ObjectSelector::Target(
                        TargetSpec::Permanent {
                            predicate: CardPredicate::noncreature()
                                .and_not(CardPredicate::card_type(CardType::Land)),
                        },
                    ))],
                    vec![Effect::gain_life(4)],
                ],
                min: 0,
                up_to: None,
                unchosen: false,
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn murmuring_volume() -> CardDefinition {
    CardDefinition {
        key: "fra.murmuring_volume",
        scryfall_id: "d68eab2e-89dd-4377-b7af-01512b1804a0",
        printed: PrintedCharacteristics {
            name: "Murmuring Volume".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Book".into()],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    tap_source: true,
                    effects: vec![Effect::any_color_mana()],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{2}"),
                    tap_source: true,
                    discard_card: Some(Box::default()),
                    effects: vec![Effect::DrawCards { count: 1.into() }],
                    ..Default::default()
                },
            ],
            text_box: "{T}: Add one mana of any color.\n{2}, {T}, Discard a card: Draw a card."
                .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// The printed legendary creature shell shared by the FRA legend cycle.
fn legend(
    name: &str,
    mana_cost: &str,
    subtypes: &[&str],
    power: i32,
    toughness: i32,
    text_box: &str,
) -> PrintedCharacteristics {
    PrintedCharacteristics {
        name: name.into(),
        mana_cost: Some(ManaCost::parse(mana_cost)),
        types: CardTypes::new([CardType::Creature]),
        supertypes: vec!["Legendary".into()],
        subtypes: subtypes.iter().map(|subtype| (*subtype).into()).collect(),
        power: Some(power),
        toughness: Some(toughness),
        text_box: text_box.into(),
        ..Default::default()
    }
}

fn rescue_girl_first_responder() -> CardDefinition {
    let other = TargetSpec::PermanentYouControl {
        predicate: CardPredicate::default(),
    };
    let text_box = "Flying\n{T}: Return another target permanent you control to its owner's hand. Activate only during your turn.";
    CardDefinition {
        key: "fra.rescue_girl_first_responder",
        scryfall_id: "699874e3-1ccf-4a6c-8371-61040de82d08",
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                tap_source: true,
                own_turn_only: true,
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::another(other.clone()),
                    effects: vec![Effect::return_to_hand(ObjectSelector::Target(other))],
                }],
                ..Default::default()
            }],
            ..legend(
                "Rescue Girl, First Responder",
                "{2}{W}",
                &["Human", "Cleric"],
                1,
                3,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn arni_humble_scribe() -> CardDefinition {
    let text_box = "Whenever another nontoken creature you control enters, untap Arni.\n{T}: Draw a card, then discard a card.";
    CardDefinition {
        key: "fra.arni_humble_scribe",
        scryfall_id: "8e3a2239-9348-4639-9318-e9e35b2cf86b",
        printed: PrintedCharacteristics {
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(
                    CardPredicate::creature().and_not(CardPredicate::token()),
                ),
                vec![Effect::untap(ObjectSelector::This)],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                tap_source: true,
                effects: vec![Effect::DrawCards { count: 1.into() }, Effect::discard()],
                ..Default::default()
            }],
            ..legend(
                "Arni, Humble Scribe",
                "{2}{U}",
                &["Human", "Wizard"],
                3,
                2,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn hapatra_the_desert_frost() -> CardDefinition {
    let victim = ObjectSelector::Target(TargetSpec::CreatureOpponentControls);
    let text_box = "When Hapatra enters, for each opponent, tap up to one target creature that player controls. Put a stun counter on each of those creatures. (If a permanent with a stun counter would become untapped, remove one from it instead.)\n{2}{U}: Untap target creature.";
    CardDefinition {
        key: "fra.hapatra_the_desert_frost",
        scryfall_id: "85faaa9d-4656-4365-871d-7cba53ed0996",
        printed: PrintedCharacteristics {
            // One opponent in a two-player game: one optional target.
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, TargetSpec::CreatureOpponentControls),
                effects: vec![
                    Effect::tap(victim.clone()),
                    Effect::put_counters(victim, CounterKind::Stun, 1),
                ],
            }])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{U}"),
                effects: vec![Effect::untap(ObjectSelector::Target(TargetSpec::Creature))],
                ..Default::default()
            }],
            ..legend(
                "Hapatra, the Desert Frost",
                "{3}{U}",
                &["Human", "Wizard"],
                4,
                3,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn ruric_thar_biomagus() -> CardDefinition {
    let text_box = "Flying\nProwess, prowess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn twice.)\nWhenever Ruric Thar becomes the target of a spell or ability an opponent controls, draw a card.";
    CardDefinition {
        key: "fra.ruric_thar_biomagus",
        scryfall_id: "00af4e87-5576-4a43-9422-4c35b2b66775",
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            // Two prowess instances trigger separately (CR 702.108b).
            abilities: vec![
                Ability::prowess(),
                Ability::prowess(),
                Ability::Triggered {
                    condition: TriggerCondition::BecomesTargeted {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![Effect::DrawCards { count: 1.into() }],
                },
            ],
            ..legend(
                "Ruric Thar, Biomagus",
                "{4}{U}{U}",
                &["Ogre", "Crab", "Wizard"],
                4,
                6,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn yargle_goliath_of_otaria() -> CardDefinition {
    CardDefinition {
        key: "fra.yargle_goliath_of_otaria",
        scryfall_id: "f45ba926-6496-4bd4-96eb-663946d56bbf",
        printed: legend(
            "Yargle, Goliath of Otaria",
            "{4}{U}",
            &["Frog", "Spirit"],
            3,
            9,
            "",
        ),
        ..Default::default()
    }
}

fn arni_renowned_champion() -> CardDefinition {
    let text_box = "Trample\nWhenever another creature you control enters, Arni gets +X/+0 until end of turn, where X is that creature's power.";
    CardDefinition {
        key: "fra.arni_renowned_champion",
        scryfall_id: "bd8db649-1dba-457d-8327-e1f1da1aab36",
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(CardPredicate::creature()),
                vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::ModifyPt {
                        power: EffectValue::TriggeringPower,
                        toughness: 0.into(),
                    },
                )],
            )],
            ..legend(
                "Arni, Renowned Champion",
                "{3}{R}",
                &["Human", "Berserker"],
                1,
                5,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn kiora_of_fire_and_ashes() -> CardDefinition {
    let dragon = || Effect::create_tokens("token.dragon_5_5_r_flying", 1);
    let text_box = "When Kiora enters, create a 5/5 red Dragon creature token with flying.\n{8}: Create a 5/5 red Dragon creature token with flying.";
    CardDefinition {
        key: "fra.kiora_of_fire_and_ashes",
        scryfall_id: "08657053-86f9-4c52-abf0-d9cdd443ae3b",
        printed: PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![dragon()])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{8}"),
                effects: vec![dragon()],
                ..Default::default()
            }],
            ..legend(
                "Kiora of Fire and Ashes",
                "{4}{R}{R}",
                &["Merfolk", "Noble"],
                2,
                2,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn pia_determined_rebuilder() -> CardDefinition {
    let text_box = "When Pia enters, create a 1/1 colorless Thopter artifact creature token with flying.\n{5}{R}: Target creature gets +X/+0 until end of turn, where X is the number of artifacts you control.";
    CardDefinition {
        key: "fra.pia_determined_rebuilder",
        scryfall_id: "dd3faaf4-45ca-4714-8dbe-37102ec131cf",
        printed: PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.thopter_1_1_c_flying",
                1,
            )])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}{R}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::Creature),
                    Modification::ModifyPt {
                        power: artifacts_you_control(),
                        toughness: 0.into(),
                    },
                )],
                ..Default::default()
            }],
            ..legend(
                "Pia, Determined Rebuilder",
                "{2}{R}",
                &["Human", "Artificer"],
                2,
                2,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn samut_hazorets_champion() -> CardDefinition {
    CardDefinition {
        key: "fra.samut_hazorets_champion",
        scryfall_id: "ba920f23-f05c-410e-8516-c93abedf1d4d",
        printed: PrintedCharacteristics {
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::YouControl(CardPredicate::creature()),
                condition: None,
                keywords: Keywords::of(&[Keyword::Haste]),
            })],
            ..legend(
                "Samut, Hazoret's Champion",
                "{1}{R}",
                &["Human", "Warrior", "Cleric"],
                2,
                2,
                "Creatures you control have haste.",
            )
        },
        ..Default::default()
    }
}

fn jiang_yanggu_never_alone() -> CardDefinition {
    let text_box = "When Jiang Yanggu enters, create Mowu, a legendary 3/3 green Dog creature token.\nAt the beginning of your end step, untap all tokens you control.";
    CardDefinition {
        key: "fra.jiang_yanggu_never_alone",
        scryfall_id: "f5a0bb3e-8119-4739-8684-e61d1d607dcb",
        printed: PrintedCharacteristics {
            abilities: vec![
                Ability::enters(vec![Effect::create_tokens("token.mowu", 1)]),
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                    intervening_if: None,
                    effects: vec![Effect::untap(ObjectSelector::each_you_control(
                        CardPredicate {
                            token: true,
                            ..Default::default()
                        },
                    ))],
                },
            ],
            ..legend(
                "Jiang Yanggu, Never Alone",
                "{3}{G}",
                &["Human", "Druid"],
                2,
                2,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn marwyn_the_preserver() -> CardDefinition {
    let text_box = "Lands you control have hexproof. (They can't be the targets of spells or abilities your opponents control.)\n{2}: Return target land card from your graveyard to your hand.";
    CardDefinition {
        key: "fra.marwyn_the_preserver",
        scryfall_id: "90f33f99-7bc5-42e1-815e-bfb4c2b74107",
        printed: PrintedCharacteristics {
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::YouControl(CardPredicate::card_type(CardType::Land)),
                condition: None,
                keywords: Keywords::of(&[Keyword::Hexproof]),
            })],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                effects: vec![Effect::return_to_hand(ObjectSelector::Target(
                    TargetSpec::GraveyardCardYouOwn {
                        predicate: CardPredicate::card_type(CardType::Land),
                    },
                ))],
                ..Default::default()
            }],
            ..legend(
                "Marwyn, the Preserver",
                "{1}{G}",
                &["Elf", "Druid"],
                3,
                2,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn yoshimaru_scrappy_stray() -> CardDefinition {
    let text_box = "When Yoshimaru enters, another target creature you control fights up to one target creature an opponent controls. (Each deals damage equal to its power to the other.)\n{6}: Put a +1/+1 counter on target nonlegendary creature.";
    CardDefinition {
        key: "fra.yoshimaru_scrappy_stray",
        scryfall_id: "b8dfd087-2434-42c6-ac4c-1decbcdde2db",
        printed: PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::another(TargetSpec::CreatureYouControl),
                    effects: vec![],
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, TargetSpec::CreatureOpponentControls),
                    effects: vec![Effect::fight_last_target()],
                },
            ])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{6}"),
                effects: vec![Effect::put_counters(
                    ObjectSelector::Target(TargetSpec::Permanent {
                        predicate: CardPredicate::creature()
                            .and_not(CardPredicate::supertype("legendary")),
                    }),
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
                ..Default::default()
            }],
            ..legend(
                "Yoshimaru, Scrappy Stray",
                "{1}{G}",
                &["Dog"],
                1,
                1,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn saheeli_jewel_of_avishkar() -> CardDefinition {
    let text_box = "Thopters you control have haste.\nWhenever you cast a noncreature spell, create a 1/1 colorless Thopter artifact creature token with flying.";
    CardDefinition {
        key: "fra.saheeli_jewel_of_avishkar",
        scryfall_id: "28d84ef6-e190-46d4-882d-1cea5e111e2a",
        printed: PrintedCharacteristics {
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::YouControl(CardPredicate {
                    subtype: Some("Thopter".into()),
                    ..Default::default()
                }),
                condition: None,
                keywords: Keywords::of(&[Keyword::Haste]),
            })],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                intervening_if: None,
                effects: vec![Effect::create_tokens("token.thopter_1_1_c_flying", 1)],
            }],
            ..legend(
                "Saheeli, Jewel of Avishkar",
                "{2}{U}{R}",
                &["Human", "Artificer"],
                2,
                4,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn vraska_soul_of_stone() -> CardDefinition {
    let text_box = "Artifact creatures you control have vigilance.\nWhenever you cast a noncreature spell, create a 1/1 colorless Sculpture Treasure artifact creature token with \"{T}, Sacrifice this token: Add one mana of any color.\"";
    CardDefinition {
        key: "fra.vraska_soul_of_stone",
        scryfall_id: "f3869752-eade-4e7a-8dd1-68cafb9e10be",
        printed: PrintedCharacteristics {
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::YouControl(CardPredicate {
                    card_type: Some(CardType::Artifact),
                    card_types_any: vec![CardType::Creature],
                    ..Default::default()
                }),
                condition: None,
                keywords: Keywords::of(&[Keyword::Vigilance]),
            })],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                intervening_if: None,
                effects: vec![Effect::create_tokens("token.sculpture_treasure", 1)],
            }],
            ..legend(
                "Vraska, Soul of Stone",
                "{U}{R}{W}",
                &["Gorgon", "Wizard"],
                3,
                3,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn vraska_the_cutting_glare() -> CardDefinition {
    let text_box = "Deathtouch\nWhen Vraska enters, if you control six or more lands, destroy target permanent an opponent controls. They create a Treasure token. (It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")";
    CardDefinition {
        key: "fra.vraska_the_cutting_glare",
        scryfall_id: "5c28b012-5efb-488f-a1c1-09e2dddfd6ee",
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                intervening_if: Some(Condition::ControlsAtLeast {
                    distinct_names: false,
                    count: 6,
                    predicate: CardPredicate::card_type(CardType::Land),
                }),
                effects: vec![
                    Effect::destroy(ObjectSelector::Target(
                        TargetSpec::PermanentOpponentControls {
                            predicate: CardPredicate::default(),
                        },
                    )),
                    // Its controller as it last existed, destroyed or not.
                    Effect::ForPlayer {
                        player: PlayerSelector::TargetController,
                        effects: vec![Effect::create_tokens("token.treasure", 1)],
                    },
                ],
            }],
            ..legend(
                "Vraska, the Cutting Glare",
                "{B}{B}{G}",
                &["Gorgon", "Assassin"],
                4,
                4,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn traxos_scourge_eternal() -> CardDefinition {
    let text_box = "Trample\nTraxos doesn't untap during your untap step.\nWhenever you cast an artifact or creature spell, untap Traxos.";
    CardDefinition {
        key: "fra.traxos_scourge_eternal",
        scryfall_id: "05102c46-96f8-44a0-a1e6-e388fa5e0841",
        printed: PrintedCharacteristics {
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            keywords: Keywords::of(&[Keyword::Trample]),
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::This,
                kind: Restriction::DoesntUntap,
                unless: None,
            })],
            // One spell with both types matches once.
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(
                    Actor::You,
                    CardPredicate {
                        card_types_any: vec![CardType::Artifact, CardType::Creature],
                        ..Default::default()
                    },
                ),
                intervening_if: None,
                effects: vec![Effect::untap(ObjectSelector::This)],
            }],
            ..legend(
                "Traxos, Scourge Eternal",
                "{4}",
                &["Dragon", "Construct"],
                5,
                4,
                text_box,
            )
        },
        ..Default::default()
    }
}
