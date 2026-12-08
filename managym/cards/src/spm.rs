//! Marvel’s Spider-Man.
use std::sync::Arc;

use managym_state::{
    ability::{
        Ability, AbilityTarget, Actor, Aggregate, ArithmeticOp, AttackSize, BoundController,
        CastFrom, CastManaValue, CastWindow, CompareOp, Condition, CopyTargets, DamageKind,
        DamageRecipientFilter, DelayedEvent, DelayedExpiry, DelayedFrequency, Effect, EffectValue,
        EntryCounters, LibraryEnd, LinkedExile, Modes, ObjectClause, ObjectProperty,
        ObjectSelector, PaymentCost, Per, PlayerQuantity, PlayerSelector, StackAbilityKind,
        TargetRequirement, TargetSpec, TargetsTogether, TriggerCondition, TriggerProgram,
        TriggerSubject, TurnCount, TurnStep, Whose,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, ActivationZone, AdditionalCost,
        BlockRestriction, CardDefinition, CardType, CardTypes, DamageRecipient, DamageSource,
        DamageTransform, EntryChoiceKind, EntryCopyScope, EntryScope, EntryUnless, Keyword,
        Keywords, ManaAbility, PrintedCharacteristics, ReplacementEffect, Restriction,
        SacrificeCost, StaticAbility, StaticKeywordGrant, StaticRestriction, StaticScope, TapCost,
    },
    cost_modification::{CastOrigin, CostModification, CostSubject, CostTarget},
    effect::{CopyException, EffectDuration, MaxHandSize, Modification},
    mana::{Color, Colors, Mana, ManaCost},
    payment::{How, Toward},
    permanent::CounterKind,
    permission::{PlayCost, PlayDuration, PlayKeyword, PlayScope, PlayTerms, StaticPlay},
    predicate::{CardPredicate, SourceRelation},
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        spider_gwen_free_spirit(),
        wisecrack(),
        damage_control_crew(),
        grow_extra_arms(),
        kapow(),
        kravens_cats(),
        lurking_lizards(),
        pictures_of_spider_man(),
        professional_wrestler(),
        radioactive_spider(),
        scout_the_city(),
        strength_of_will(),
        terrific_team_up(),
        stegron_the_dinosaur_man(),
        spider_ham_peter_porker(),
        spider_rex_daring_dino(),
        lizard_connors_curse(),
        supportive_parents(),
        villainous_wrath(),
        venoms_hunger(),
        romantic_rendezvous(),
        masked_meower(),
        whoosh(),
        inner_demons_gangsters(),
        venom_evil_unleashed(),
        risky_research(),
        angry_rabble(),
        tombstone_career_criminal(),
        alien_symbiosis(),
        morlun_devourer_of_spiders(),
        scorpion_seething_striker(),
        heroes_hangout(),
        hobgoblin_mantled_marauder(),
        molten_man_inferno_incarnate(),
        shocker_unshakable(),
        thwip(),
        spectacular_tactics(),
        flash_thompson_spider_fan(),
        daily_bugle_reporters(),
        selfless_police_captain(),
        web_shooters(),
        cosmic_spider_man(),
        origin_of_spider_man(),
        school_daze(),
        amazing_acrobatics(),
        beetle_legacy_criminal(),
        flying_octobot(),
        doc_ock_sinister_scientist(),
        spider_man_no_more(),
        secret_identity(),
        friendly_neighborhood(),
        hide_on_the_ceiling(),
        chameleon_master_of_disguise(),
        anti_venom_horrifying_healer(),
        with_great_power(),
        behold_the_sinister_six(),
        spider_man_noir(),
        electro_assaulting_battery(),
        peter_parkers_camera(),
        robotics_mastery(),
        spider_slayer_hatred_honed(),
        web_up(),
        spider_punk(),
        j_jonah_jameson(),
        mister_negative(),
        arachne_psionic_weaver(),
        multiversal_passage(),
        superior_spider_man(),
        superior_foes_of_spider_man(),
        gwenom_remorseless(),
        black_cat_cunning_thief(),
        jackal_genius_geneticist(),
        spinneret_and_spiderling(),
        kraven_the_hunter(),
        spider_verse(),
        mysterio_master_of_illusion(),
        the_clone_saga(),
        spider_uk(),
        shadow_of_the_goblin(),
        interdimensional_web_watch(),
        gwen_stacy_ghost_spider(),
        maximum_carnage(),
        parker_luck(),
        spider_man_2099(),
        vibrant_cityscape(),
        urban_retreat(),
        rent_is_due(),
        rhinos_rampage(),
        madame_web_clairvoyant(),
        lady_octopus_inspired_inventor(),
        hydro_man_fluid_felon(),
        the_death_of_gwen_stacy(),
        eddie_brock_venom_lethal_protector(),
        gallant_citizen(),
        hot_dog_cart(),
        news_helicopter(),
        web_warriors(),
        steel_wrecking_ball(),
        spider_suit(),
        spider_bot(),
        wraith_vicious_vigilante(),
        mary_jane_watson(),
        doc_ocks_tentacles(),
        bagel_and_schmear(),
        daily_bugle_building(),
        spider_mobile(),
        passenger_ferry(),
        wall_crawl(),
        subway_train(),
        spider_manifestation(),
        sun_spider_nimble_webber(),
        cheering_crowd(),
        spider_girl_legacy_hero(),
        vulture_scheming_scavenger(),
        spider_woman_stunning_savior(),
        eerie_gravestone(),
        mechanical_mobster(),
        pumpkin_bombardment(),
        impostor_syndrome(),
        web_of_life_and_destiny(),
        rhino_barreling_brute(),
        green_goblin_revenant(),
        morbius_the_living_vampire(),
        shriek_treblemaker(),
        living_brain_mechanical_marvel(),
        iron_spider_stark_upgrade(),
        sandman_shifting_scoundrel(),
        kravens_last_hunt(),
        doctor_octopus_master_planner(),
        kraven_proud_predator(),
        miles_morales(),
        symbiote_spider_man(),
        the_spot_living_portal(),
        spider_man_web_slinger(),
        spider_sense(),
        scarlet_spider_ben_reilly(),
        spider_man_brooklyn_visionary(),
        spiders_man_heroic_horde(),
        silk_web_weaver(),
        spider_man_india(),
        scorpions_sting(),
        peter_parker(),
        sudden_strike(),
        aunt_may(),
        city_pigeon(),
        wild_pack_squad(),
        common_crook(),
        merciless_enforcers(),
        the_spot_s_portal(),
        venomized_cat(),
        taxi_driver(),
        ominous_asylum(),
        savage_mansion(),
        sinister_hideout(),
        suburban_sanctuary(),
        university_campus(),
        the_soul_stone(),
        mob_lookout(),
        doc_ock_s_henchmen(),
        prowler_clawed_thief(),
        unstable_experiment(),
        spectacular_spider_man(),
        starling_aerial_ally(),
        mysterio_s_phantasm(),
        oscorp_research_team(),
        spider_byte_web_warden(),
        agent_venom(),
        ezekiel_sims_spider_totem(),
        guy_in_the_chair(),
        spider_islanders(),
        raging_goblinoids(),
        electro_s_bolt(),
        swarm_being_of_bees(),
        sandmans_quicksand(),
        rocket_powered_goblin_glider(),
        prison_break(),
        scarlet_spider_kaine(),
        ultimate_green_goblin(),
        carnage_crimson_chaos(),
        oscorp_industries(),
        norman_osborn(),
        skyward_spider(),
        costume_closet(),
        silver_sable_mercenary_leader(),
        biorganic_carapace(),
        arana_heart_of_the_spider(),
        sp_dr_piloted_by_peni(),
    ]
}

fn supportive_parents() -> CardDefinition {
    let text_box = "Tap two untapped creatures you control: Add one mana of any color.";
    CardDefinition {
        key: "spm.supportive_parents",
        scryfall_id: "d3fe8a5b-4166-46cc-b910-71cd1a19ae1b",
        printed: PrintedCharacteristics {
            name: "Supportive Parents".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Citizen".into()],
            power: Some(3),
            toughness: Some(3),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::tap(CardPredicate::creature(), 2)],
                effects: vec![Effect::any_color_mana()],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spider_man_web_slinger() -> CardDefinition {
    let text_box = "Web-slinging {W} (You may cast this spell for {W} if you also return a tapped creature you control to its owner's hand.)";
    CardDefinition {
        key: "spm.spider_man_web_slinger",
        scryfall_id: "897418bc-df8c-4c97-b6bf-7c9133a8a577",
        printed: PrintedCharacteristics {
            name: "Spider-Man, Web-Slinger".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Spider".into(), "Human".into(), "Hero".into()],
            power: Some(3),
            toughness: Some(3),
            additional_costs: vec![AdditionalCost::WebSlinging(ManaCost::parse("{W}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spider_sense() -> CardDefinition {
    let text_box = "Web-slinging {U} (You may cast this spell for {U} if you also return a tapped creature you control to its owner's hand.)\nCounter target instant spell, sorcery spell, or triggered ability.";
    CardDefinition {
        key: "spm.spider_sense",
        scryfall_id: "4499a25b-f4a5-4f2c-9ebd-bc68c7840b39",
        printed: PrintedCharacteristics {
            name: "Spider-Sense".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Instant]),
            additional_costs: vec![AdditionalCost::WebSlinging(ManaCost::parse("{U}"))],
            spell_effects: vec![Effect::Counter {
                what: ObjectSelector::Target(TargetSpec {
                    objects: ObjectClause::spell_matching(CardPredicate {
                        card_types_any: vec![CardType::Instant, CardType::Sorcery],
                        ..Default::default()
                    }),
                    ..TargetSpec::ability_matching(StackAbilityKind::Triggered)
                }),
                exile_if: None,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn scarlet_spider_ben_reilly() -> CardDefinition {
    let text_box = "Web-slinging {R}{G} (You may cast this spell for {R}{G} if you also return a tapped creature you control to its owner's hand.)\nTrample\nSensational Save — If Scarlet Spider was cast using web-slinging, he enters with X +1/+1 counters on him, where X is the mana value of the returned creature.";
    CardDefinition {
        key: "spm.scarlet_spider_ben_reilly",
        scryfall_id: "ee771581-f867-48d7-9ddb-897a1ffcdf0a",
        printed: PrintedCharacteristics {
            name: "Scarlet Spider, Ben Reilly".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{G}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Spider".into(), "Human".into(), "Hero".into()],
            power: Some(4),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Trample]),
            additional_costs: vec![AdditionalCost::WebSlinging(ManaCost::parse("{R}{G}"))],
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                on: EntryScope::This,
                kind: CounterKind::PlusOnePlusOne,
                count: ObjectSelector::Paid(How::Returned)
                    .property(ObjectProperty::ManaValue, Aggregate::Sum),
                condition: Some(Condition::PaidToward(Toward::WebSlinging)),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn web_slinging_creature(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    web_cost: &str,
    subtypes: &[&str],
    (power, toughness): (i32, i32),
    printed: PrintedCharacteristics,
) -> CardDefinition {
    let rest = printed.text_box.to_string();
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            mana_cost: Some(ManaCost::parse(cost)),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes.iter().map(|subtype| (*subtype).into()).collect(),
            power: Some(power),
            toughness: Some(toughness),
            additional_costs: vec![AdditionalCost::WebSlinging(ManaCost::parse(web_cost))],
            text_box: format!("Web-slinging {web_cost} (You may cast this spell for {web_cost} if you also return a tapped creature you control to its owner's hand.)\n{rest}").into(),
            ..printed
        },
        ..Default::default()
    }
}

fn spider_man_brooklyn_visionary() -> CardDefinition {
    web_slinging_creature(
        "spm.spider_man_brooklyn_visionary",
        "e19929bc-cbe1-4970-952d-8e9d0193ddce",
        "Spider-Man, Brooklyn Visionary",
        "{4}{G}",
        "{2}{G}",
        &["Spider", "Human", "Hero"],
        (4, 3),
        PrintedCharacteristics {
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::search_library(
                    CardPredicate::basic_land(),
                    1.into(),
                    vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                )],
            )],
            text_box: "When Spider-Man enters, search your library for a basic land card, put it onto the battlefield tapped, then shuffle.".into(),
            ..Default::default()
        },
    )
}

fn spiders_man_heroic_horde() -> CardDefinition {
    web_slinging_creature(
        "spm.spiders_man_heroic_horde",
        "1183262e-1f02-46b3-8cfa-fe30e0016c11",
        "Spiders-Man, Heroic Horde",
        "{1}{G}",
        "{4}{G}{G}",
        &["Spider", "Hero"],
        (2, 3),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: Per::Object,
                },
                intervening_if: Some(Condition::PaidToward(Toward::WebSlinging)),
                program: vec![
                    Effect::gain_life(3),
                    Effect::create_tokens("token.spider_2_1_g_reach", 2),
                ]
                .into(),
            }],
            text_box: "When Spiders-Man enters, if they were cast using web-slinging, you gain 3 life and create two 2/1 green Spider creature tokens with reach.".into(),
            ..Default::default()
        },
    )
}

fn silk_web_weaver() -> CardDefinition {
    web_slinging_creature(
        "spm.silk_web_weaver",
        "588dc8d9-6ce0-4bd7-afbd-84bb251fdcb1",
        "Silk, Web Weaver",
        "{2}{G}{W}",
        "{1}{G}{W}",
        &["Spider", "Human", "Hero"],
        (3, 5),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::creature()),
                intervening_if: None,
                program: vec![Effect::create_tokens("token.human_citizen_1_1_gw", 1)].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{G}{W}"),
                effects: Effect::pump_and_grant_until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate::creature()),
                    2,
                    2,
                    Keyword::Vigilance,
                ),
                ..Default::default()
            }],
            text_box: "Whenever you cast a creature spell, create a 1/1 green and white Human Citizen creature token.\n{3}{G}{W}: Creatures you control get +2/+2 and gain vigilance until end of turn.".into(),
            ..Default::default()
        },
    )
}

fn spider_man_india() -> CardDefinition {
    let own_creature = TargetSpec::creature_you_control();
    web_slinging_creature(
        "spm.spider_man_india",
        "65b8af30-559b-43a9-8526-62c28c378339",
        "Spider-Man India",
        "{3}{G}{W}",
        "{1}{G}{W}",
        &["Spider", "Human", "Hero"],
        (4, 4),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::creature()),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(own_creature.clone()),
                    effects: vec![
                        Effect::put_counters(
                            ObjectSelector::Target(own_creature.clone()),
                            CounterKind::PlusOnePlusOne,
                            1,
                        ),
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(own_creature),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                        ),
                    ],
                }]
                .into(),
            }],
            text_box: "Pavitr's Sevā — Whenever you cast a creature spell, put a +1/+1 counter on target creature you control. It gains flying until end of turn.".into(),
            ..Default::default()
        },
    )
}

fn scorpions_sting() -> CardDefinition {
    let target = TargetSpec::creature();
    CardDefinition {
        key: "spm.scorpions_sting",
        scryfall_id: "0fb03437-32cf-4c97-bf91-ea8b2ad3f964",
        printed: PrintedCharacteristics {
            name: "Scorpion's Sting".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Instant]),
            targeting: vec![TargetRequirement::one(target.clone())],
            spell_effects: vec![Effect::until_end_of_turn(
                ObjectSelector::Target(target),
                Modification::pump(-3, -3),
            )],
            text_box: "Target creature gets -3/-3 until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn peter_parker() -> CardDefinition {
    let front_text = "When Peter Parker enters, create a 2/1 green Spider creature token with reach.\n{1}{G}{W}{U}: Transform Peter Parker. Activate only as a sorcery.";
    let back_text = "Vigilance, reach\nEach legendary spell you cast that's one or more colors has web-slinging {G}{W}{U}. (You may cast a spell for its web-slinging cost if you also return a tapped creature you control to its owner's hand.)";
    CardDefinition {
        key: "spm.peter_parker",
        scryfall_id: "3ce33422-5dba-4a42-8375-dd8ccc692a7b",
        printed: PrintedCharacteristics {
            name: "Peter Parker".into(),
            modal_back: true,
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Scientist".into(), "Hero".into()],
            power: Some(0),
            toughness: Some(1),
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.spider_2_1_g_reach",
                1,
            )])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions::sorcery(),
                mana_cost: ManaCost::parse("{1}{G}{W}{U}"),
                effects: vec![Effect::transform_this()],
                ..Default::default()
            }],
            text_box: front_text.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Amazing Spider-Man".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}{W}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Spider".into(), "Human".into(), "Hero".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Vigilance, Keyword::Reach]),
            statics: vec![StaticAbility::SpellsHave {
                predicate: CardPredicate {
                    supertype: Some("Legendary".into()),
                    colors_any: Color::COLORS.to_vec(),
                    ..Default::default()
                },
                cost: AdditionalCost::WebSlinging(ManaCost::parse("{G}{W}{U}")),
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn sudden_strike() -> CardDefinition {
    CardDefinition {
        key: "spm.sudden_strike",
        scryfall_id: "6eea2718-93d2-4d83-9b5d-eb943a0f1d11",
        printed: PrintedCharacteristics {
            name: "Sudden Strike".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Instant]),
            targeting: vec![TargetRequirement::one(combatant())],
            spell_effects: vec![Effect::destroy(ObjectSelector::Target(combatant()))],
            text_box: "Destroy target attacking or blocking creature.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn aunt_may() -> CardDefinition {
    CardDefinition {
        key: "spm.aunt_may",
        scryfall_id: "ad96343b-baac-428c-8270-fcffbbbe9fb8",
        printed: PrintedCharacteristics {
            name: "Aunt May".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Citizen".into()],
            power: Some(0),
            toughness: Some(2),
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(CardPredicate::creature()),
                vec![
                    Effect::gain_life(1),
                    Effect::If {
                        condition: Condition::TriggeringMatches(CardPredicate::subtype("Spider")),
                        then: vec![Effect::put_counters(
                            ObjectSelector::Triggering,
                            CounterKind::PlusOnePlusOne,
                            1,
                        )],
                        otherwise: Vec::new(),
                    },
                ],
            )],
            text_box: "Whenever another creature you control enters, you gain 1 life. If it's a Spider, put a +1/+1 counter on it.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn city_pigeon() -> CardDefinition {
    CardDefinition {
        key: "spm.city_pigeon",
        scryfall_id: "56d67fb4-5b23-432c-9ffb-39545035c117",
        printed: PrintedCharacteristics {
            name: "City Pigeon".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Bird".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::LeavesTheBattlefield {
                    subject: TriggerSubject::This,
                    to: None,
                },
                intervening_if: None,
                program: vec![Effect::create_tokens("token.food", 1)].into(),
            }],
            text_box: "Flying\nWhen this creature leaves the battlefield, create a Food token. (It's an artifact with \"{2}, {T}, Sacrifice this token: You gain 3 life.\")".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wild_pack_squad() -> CardDefinition {
    CardDefinition {
        key: "spm.wild_pack_squad",
        scryfall_id: "7b0eda7c-e44d-4d9b-9042-4a1eb8c4ed4a",
        printed: PrintedCharacteristics {
            name: "Wild Pack Squad".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Mercenary".into()],
            power: Some(2),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, TargetSpec::creature()),
                    effects: vec![
                        Effect::until_end_of_turn(
                            ObjectSelector::Targets(TargetSpec::creature()),
                            Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike, Keyword::Vigilance])),
                        ),
                    ],
                }]
                .into(),
            }],
            text_box: "At the beginning of combat on your turn, up to one target creature gains first strike and vigilance until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn common_crook() -> CardDefinition {
    CardDefinition {
        key: "spm.common_crook",
        scryfall_id: "6f5872df-e692-44aa-b18d-22447f5f274c",
        printed: PrintedCharacteristics {
            name: "Common Crook".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Rogue".into(), "Villain".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: None,
                program: vec![Effect::create_tokens("token.treasure", 1)].into(),
            }],
            text_box: "When this creature dies, create a Treasure token. (It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn merciless_enforcers() -> CardDefinition {
    CardDefinition {
        key: "spm.merciless_enforcers",
        scryfall_id: "fba9c76c-1432-4554-88bd-3f5e8709a963",
        printed: PrintedCharacteristics {
            name: "Merciless Enforcers".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Mercenary".into(), "Villain".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Lifelink]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{B}"),
                effects: vec![Effect::DealDamageToPlayer {
                    player: PlayerSelector::EachOpponent,
                    amount: 1.into(),
                    by: None,
                }],
                ..Default::default()
            }],
            text_box: "Lifelink\n{3}{B}: This creature deals 1 damage to each opponent.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_spot_s_portal() -> CardDefinition {
    CardDefinition {
        key: "spm.the_spot_s_portal",
        scryfall_id: "67a8bf52-7562-4cdd-b970-106717a0aad6",
        printed: PrintedCharacteristics {
            name: "The Spot's Portal".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Instant]),
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            spell_effects: vec![
                Effect::put_in_library(
                    ObjectSelector::Target(TargetSpec::creature()),
                    LibraryEnd::Bottom,
                ),
                Effect::If {
                    condition: Condition::compare(
                        ObjectSelector::each_you_control(CardPredicate::subtype("Villain")).count(),
                        CompareOp::Lt,
                        1,
                    ),
                    then: vec![Effect::LoseLife {
                        player: PlayerSelector::You,
                        amount: 2.into(),
                    }],
                    otherwise: Vec::new(),
                },
            ],
            text_box: "Put target creature on the bottom of its owner's library. You lose 2 life unless you control a Villain.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn venomized_cat() -> CardDefinition {
    CardDefinition {
        key: "spm.venomized_cat",
        scryfall_id: "6330f3e9-e031-4d55-b5d8-536c16bba063",
        printed: PrintedCharacteristics {
            name: "Venomized Cat".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Symbiote".into(), "Cat".into(), "Villain".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![Ability::enters(vec![Effect::MillCards {
                count: 2.into(),
                target: None,
                player: None,
            }])],
            text_box: "Deathtouch\nWhen this creature enters, mill two cards. (Put the top two cards of your library into your graveyard.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn taxi_driver() -> CardDefinition {
    CardDefinition {
        key: "spm.taxi_driver",
        scryfall_id: "a80d3ed9-5e81-41b7-bb74-ab86cba841c8",
        printed: PrintedCharacteristics {
            name: "Taxi Driver".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Pilot".into()],
            power: Some(3),
            toughness: Some(1),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature()),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::creature()),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                    )],
                }],
                ..Default::default()
            }],
            text_box: "{1}, {T}: Target creature gains haste until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn surveil_land(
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
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(colors.map(Mana::parse))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::surveil(1)],
                    ..Default::default()
                },
            ],
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            text_box: format!("This land enters tapped.\n{{T}}: Add {{{first}}} or {{{second}}}.\n{{4}}, {{T}}: Surveil 1. (Look at the top card of your library. You may put it into your graveyard.)").into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ominous_asylum() -> CardDefinition {
    surveil_land(
        "spm.ominous_asylum",
        "4329f94a-9110-4f07-b4a6-f1ccae97ccc9",
        "Ominous Asylum",
        ["B", "R"],
    )
}

fn savage_mansion() -> CardDefinition {
    surveil_land(
        "spm.savage_mansion",
        "855f59a5-17a8-4aca-8a4d-f98111eba14c",
        "Savage Mansion",
        ["R", "G"],
    )
}

fn sinister_hideout() -> CardDefinition {
    surveil_land(
        "spm.sinister_hideout",
        "23190d7e-5165-49bd-b307-bf81877d228d",
        "Sinister Hideout",
        ["U", "B"],
    )
}

fn suburban_sanctuary() -> CardDefinition {
    surveil_land(
        "spm.suburban_sanctuary",
        "467df77a-a99c-4cfd-9af4-502eaa2eb2e3",
        "Suburban Sanctuary",
        ["G", "W"],
    )
}

fn university_campus() -> CardDefinition {
    surveil_land(
        "spm.university_campus",
        "2752f21c-f535-4772-a8b3-e97e1339e9c9",
        "University Campus",
        ["W", "U"],
    )
}

fn combatant() -> TargetSpec {
    TargetSpec::permanent(CardPredicate {
        in_combat: true,
        ..CardPredicate::creature()
    })
}

fn creature_card(
    key: &'static str,
    scryfall_id: &'static str,
    printed: PrintedCharacteristics,
) -> CardDefinition {
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            types: CardTypes::new([CardType::Creature]),
            ..printed
        },
        ..Default::default()
    }
}

fn the_soul_stone() -> CardDefinition {
    let target = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    // CR 702.186a: the infinity ability exists only while harnessed.
    let infinity = Ability::Triggered {
        condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
        intervening_if: None,
        program: vec![Effect::TargetClause {
            requirement: TargetRequirement::one(target.clone()),
            effects: vec![Effect::put_onto_battlefield(
                ObjectSelector::Target(target),
                false,
            )],
        }]
        .into(),
    };
    CardDefinition {
        key: "spm.the_soul_stone",
        scryfall_id: "1982f910-a9bd-4e94-a187-84381b22aacc",
        printed: PrintedCharacteristics {
            name: "The Soul Stone".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Infinity".into(), "Stone".into()],
            keywords: Keywords::of(&[Keyword::Indestructible]),
            mana_abilities: vec![ManaAbility { mana: Mana::parse("B") }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{6}{B}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::Exile { what: ObjectSelector::each(ObjectClause::creature_you_control()) },
                ],
                effects: vec![Effect::Harness { what: ObjectSelector::This }],
                ..Default::default()
            }],
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::SourceHarnessed),
                vec![Modification::GrantTriggered(Box::new(infinity))],
            )],
            text_box: "Indestructible\n{T}: Add {B}.\n{6}{B}, {T}, Exile a creature you control: Harness The Soul Stone. (Once harnessed, its \u{221e} ability is active.)\n\u{221e} \u{2014} At the beginning of your upkeep, return target creature card from your graveyard to the battlefield.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mob_lookout() -> CardDefinition {
    let target = TargetSpec::from(ObjectClause::creature_you_control());
    creature_card(
        "spm.mob_lookout",
        "e0e3b660-d391-454b-ba57-bff4ddcf27b7",
        PrintedCharacteristics {
            name: "Mob Lookout".into(),
            mana_cost: Some(ManaCost::parse("{1}{U/B}")),
            subtypes: vec!["Human".into(), "Rogue".into(), "Villain".into()],
            power: Some(0),
            toughness: Some(3),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::one(target.clone()),
                effects: vec![Effect::connive(ObjectSelector::Target(target))],
            }])],
            text_box: "When this creature enters, target creature you control connives. (Draw a card, then discard a card. If you discarded a nonland card, put a +1/+1 counter on that creature.)".into(),
            ..Default::default()
        },
    )
}

fn doc_ock_s_henchmen() -> CardDefinition {
    creature_card(
        "spm.doc_ock_s_henchmen",
        "a383c442-3f4a-4115-97e4-23f0eb88465b",
        PrintedCharacteristics {
            name: "Doc Ock's Henchmen".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            subtypes: vec!["Human".into(), "Villain".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::connive(ObjectSelector::This)].into(),
            }],
            text_box: "Flash\nWhenever this creature attacks, it connives. (Draw a card, then discard a card. If you discarded a nonland card, put a +1/+1 counter on this creature.)".into(),
            ..Default::default()
        },
    )
}

fn prowler_clawed_thief() -> CardDefinition {
    CardDefinition {
        key: "spm.prowler_clawed_thief",
        scryfall_id: "bd31953a-7259-44e3-a94f-013bda68006d",
        printed: PrintedCharacteristics {
            name: "Prowler, Clawed Thief".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Rogue".into(), "Villain".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(CardPredicate::subtype("Villain")),
                vec![Effect::connive(ObjectSelector::This)],
            )],
            text_box: "Menace (This creature can't be blocked except by two or more creatures.)\nWhenever another Villain you control enters, Prowler connives. (Draw a card, then discard a card. If you discarded a nonland card, put a +1/+1 counter on this creature.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn unstable_experiment() -> CardDefinition {
    let player = TargetSpec::player();
    let creature = TargetSpec::from(ObjectClause::creature_you_control());
    CardDefinition {
        key: "spm.unstable_experiment",
        scryfall_id: "be9d5985-0a39-4ee3-80de-30d17d08f404",
        printed: PrintedCharacteristics {
            name: "Unstable Experiment".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(player.clone()),
                    effects: vec![Effect::DrawCards {
                        who: PlayerSelector::Target(Box::new(player)),
                        count: 1.into(),
                    }],
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, creature.clone()),
                    effects: vec![Effect::connive(ObjectSelector::Target(creature))],
                },
            ],
            text_box: "Target player draws a card, then up to one target creature you control connives. (Draw a card, then discard a card. If you discarded a nonland card, put a +1/+1 counter on that creature.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spectacular_spider_man() -> CardDefinition {
    CardDefinition {
        key: "spm.spectacular_spider_man",
        scryfall_id: "32bff506-efc0-42ef-8286-ed939bf853d7",
        printed: PrintedCharacteristics {
            name: "Spectacular Spider-Man".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Spider".into(), "Human".into(), "Hero".into()],
            power: Some(3),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flash]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{1}"),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                    )],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{1}"),
                    costs: vec![PaymentCost::source(How::Sacrificed)],
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::each_you_control(CardPredicate::creature()),
                        Modification::AddKeywords(Keywords::of(&[
                            Keyword::Hexproof,
                            Keyword::Indestructible,
                        ])),
                    )],
                    ..Default::default()
                },
            ],
            text_box: "Flash\n{1}: Spectacular Spider-Man gains flying until end of turn.\n{1}, Sacrifice Spectacular Spider-Man: Creatures you control gain hexproof and indestructible until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn starling_aerial_ally() -> CardDefinition {
    let target = TargetSpec::from(ObjectClause::creature_you_control());
    CardDefinition {
        key: "spm.starling_aerial_ally",
        scryfall_id: "babbf53d-3e10-4110-8725-91f766c8cdad",
        printed: PrintedCharacteristics {
            name: "Starling, Aerial Ally".into(),
            mana_cost: Some(ManaCost::parse("{4}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Hero".into()],
            power: Some(3),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::another(target.clone()),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(target),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                )],
            }])],
            text_box: "Flying\nWhen Starling enters, another target creature you control gains flying until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mysterio_s_phantasm() -> CardDefinition {
    creature_card(
        "spm.mysterio_s_phantasm",
        "79aa0a78-80a2-44be-8a79-92bcba9c040f",
        PrintedCharacteristics {
            name: "Mysterio's Phantasm".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            subtypes: vec!["Illusion".into(), "Villain".into()],
            power: Some(1),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::MillCards { count: 1.into(), target: None, player: None }].into(),
            }],
            text_box: "Flying, vigilance\nWhenever this creature attacks, mill a card. (Put the top card of your library into your graveyard.)".into(),
            ..Default::default()
        },
    )
}

fn oscorp_research_team() -> CardDefinition {
    creature_card(
        "spm.oscorp_research_team",
        "a800ffb4-0c48-41eb-b221-cf1d855131d9",
        PrintedCharacteristics {
            name: "Oscorp Research Team".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            subtypes: vec!["Human".into(), "Scientist".into()],
            power: Some(1),
            toughness: Some(5),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{6}{U}"),
                effects: vec![Effect::draw_cards(2.into())],
                ..Default::default()
            }],
            text_box: "{6}{U}: Draw two cards.".into(),
            ..Default::default()
        },
    )
}

fn spider_byte_web_warden() -> CardDefinition {
    let target = TargetSpec::permanent(CardPredicate::nonland());
    CardDefinition {
        key: "spm.spider_byte_web_warden",
        scryfall_id: "210ae606-12a4-453b-bfb4-73ca9c22b8b5",
        printed: PrintedCharacteristics {
            name: "Spider-Byte, Web Warden".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Spider".into(), "Avatar".into(), "Hero".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, target.clone()),
                effects: vec![Effect::return_to_hand(ObjectSelector::Target(target))],
            }])],
            text_box: "When Spider-Byte enters, return up to one target nonland permanent to its owner's hand.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn agent_venom() -> CardDefinition {
    CardDefinition {
        key: "spm.agent_venom",
        scryfall_id: "f5f80d82-d64c-466f-8874-9cfb00469f02",
        printed: PrintedCharacteristics {
            name: "Agent Venom".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Symbiote".into(), "Soldier".into(), "Hero".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flash, Keyword::Menace]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::another_you_control(
                    CardPredicate::creature().and_not(CardPredicate::token()),
                )),
                intervening_if: None,
                program: vec![
                    Effect::draw_cards(1.into()),
                    Effect::LoseLife { player: PlayerSelector::You, amount: 1.into() },
                ]
                .into(),
            }],
            text_box: "Flash\nMenace\nWhenever another nontoken creature you control dies, you draw a card and lose 1 life.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ezekiel_sims_spider_totem() -> CardDefinition {
    let target = TargetSpec::from(ObjectClause::permanent_you_control(CardPredicate::subtype(
        "Spider",
    )));
    CardDefinition {
        key: "spm.ezekiel_sims_spider_totem",
        scryfall_id: "bb7c3ae2-6b01-4472-8bd1-9a7456401ddc",
        printed: PrintedCharacteristics {
            name: "Ezekiel Sims, Spider-Totem".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Spider".into(), "Human".into(), "Advisor".into()],
            power: Some(3),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Reach]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(target.clone()),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(target),
                        Modification::pump(2, 2),
                    )],
                }]
                .into(),
            }],
            text_box: "Reach\nAt the beginning of combat on your turn, target Spider you control gets +2/+2 until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn guy_in_the_chair() -> CardDefinition {
    let target = TargetSpec::from(ObjectClause::permanent(CardPredicate::subtype("Spider")));
    creature_card(
        "spm.guy_in_the_chair",
        "65e97c06-55a6-4841-be0f-055c015df90a",
        PrintedCharacteristics {
            name: "Guy in the Chair".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            subtypes: vec!["Human".into(), "Advisor".into()],
            power: Some(2),
            toughness: Some(3),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::any_color_mana()],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{2}{G}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    restrictions: ActivationRestrictions::sorcery(),
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(target.clone()),
                        effects: vec![Effect::put_counters(
                            ObjectSelector::Target(target),
                            CounterKind::PlusOnePlusOne,
                            1,
                        )],
                    }],
                    ..Default::default()
                },
            ],
            text_box: "{T}: Add one mana of any color.\nWeb Support \u{2014} {2}{G}, {T}: Put a +1/+1 counter on target Spider. Activate only as a sorcery.".into(),
            ..Default::default()
        },
    )
}

fn spider_islanders() -> CardDefinition {
    CardDefinition {
        key: "spm.spider_islanders",
        scryfall_id: "c9132e45-4ddb-4565-ac45-86f1ecc6230d",
        printed: PrintedCharacteristics {
            name: "Spider-Islanders".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Spider".into(), "Horror".into(), "Citizen".into()],
            power: Some(4),
            toughness: Some(3),
            statics: vec![StaticAbility::mayhem(Some(ManaCost::parse("{1}{R}")))],
            text_box: "Mayhem {1}{R} (You may cast this card from your graveyard for {1}{R} if you discarded it this turn. Timing rules still apply.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn raging_goblinoids() -> CardDefinition {
    CardDefinition {
        key: "spm.raging_goblinoids",
        scryfall_id: "8519598f-ab7f-49b0-90cc-c0b6422ebdf8",
        printed: PrintedCharacteristics {
            name: "Raging Goblinoids".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Berserker".into(), "Villain".into()],
            power: Some(5),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Haste]),
            statics: vec![StaticAbility::mayhem(Some(ManaCost::parse("{2}{R}")))],
            text_box: "Haste\nMayhem {2}{R} (You may cast this card from your graveyard for {2}{R} if you discarded it this turn. Timing rules still apply.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn swarm_being_of_bees() -> CardDefinition {
    CardDefinition {
        key: "spm.swarm_being_of_bees",
        scryfall_id: "cb83d54e-6641-4929-99ad-c0ba5b610902",
        printed: PrintedCharacteristics {
            name: "Swarm, Being of Bees".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Insect".into(), "Villain".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flash, Keyword::Flying]),
            statics: vec![StaticAbility::mayhem(Some(ManaCost::parse("{B}")))],
            text_box: "Flash\nFlying\nMayhem {B} (You may cast this card from your graveyard for {B} if you discarded it this turn. Timing rules still apply.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn electro_s_bolt() -> CardDefinition {
    CardDefinition {
        key: "spm.electro_s_bolt",
        scryfall_id: "25fe063f-35e4-4fca-9889-06834a8ef9b9",
        printed: PrintedCharacteristics {
            name: "Electro's Bolt".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            targeting: vec![TargetRequirement::one(TargetSpec::permanent(
                CardPredicate::creature(),
            ))],
            spell_effects: vec![Effect::deal_damage(
                4,
                ObjectSelector::Target(TargetSpec::permanent(CardPredicate::creature())),
            )],
            statics: vec![StaticAbility::mayhem(Some(ManaCost::parse("{1}{R}")))],
            text_box: "Electro's Bolt deals 4 damage to target creature.\nMayhem {1}{R} (You may cast this card from your graveyard for {1}{R} if you discarded it this turn. Timing rules still apply.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sandmans_quicksand() -> CardDefinition {
    CardDefinition {
        key: "spm.sandmans_quicksand",
        scryfall_id: "b7795e17-6717-464c-9ae3-20da52ba005a",
        printed: PrintedCharacteristics {
            name: "Sandman's Quicksand".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::If {
                condition: Condition::CastWithKeyword(PlayKeyword::Mayhem),
                then: vec![Effect::until_end_of_turn(
                    ObjectSelector::each(ObjectClause::creature_opponent_controls()),
                    Modification::pump(-2, -2),
                )],
                otherwise: vec![Effect::until_end_of_turn(
                    ObjectSelector::each(ObjectClause::creature()),
                    Modification::pump(-2, -2),
                )],
            }],
            statics: vec![StaticAbility::mayhem(Some(ManaCost::parse("{3}{B}")))],
            text_box: "Mayhem {3}{B} (You may cast this card from your graveyard for {3}{B} if you discarded it this turn. Timing rules still apply.)\nAll creatures get -2/-2 until end of turn. If this spell's mayhem cost was paid, creatures your opponents control get -2/-2 until end of turn instead.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rocket_powered_goblin_glider() -> CardDefinition {
    CardDefinition {
        key: "spm.rocket_powered_goblin_glider",
        scryfall_id: "c6c39232-72cc-4363-83d0-b5873f14f231",
        printed: PrintedCharacteristics {
            name: "Rocket-Powered Goblin Glider".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: Per::Object,
                },
                intervening_if: Some(Condition::CastFrom { zone: Some(ZoneType::Graveyard), owner: Some(Actor::You) }),
                program: vec![Effect::attach(ObjectSelector::Target(TargetSpec::creature_you_control()))].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))],
            statics: vec![
                StaticAbility::continuous(StaticScope::Attached, None, vec![Modification::pump(2, 0)]),
                StaticAbility::KeywordGrant(StaticKeywordGrant {
                    scope: StaticScope::Attached,
                    condition: None,
                    keywords: Keywords::of(&[Keyword::Flying, Keyword::Haste]),
                }),
                StaticAbility::mayhem(Some(ManaCost::parse("{2}"))),
            ],
            text_box: "When this Equipment enters, if it was cast from your graveyard, attach it to target creature you control.\nEquipped creature gets +2/+0 and has flying and haste.\nEquip {2}\nMayhem {2}".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn prison_break() -> CardDefinition {
    let fallen = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    CardDefinition {
        key: "spm.prison_break",
        scryfall_id: "6c45a5df-048e-4b73-89c6-5cdaa330319e",
        printed: PrintedCharacteristics {
            name: "Prison Break".into(),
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
                    with_counter: Some(EntryCounters { kind: CounterKind::PlusOnePlusOne, count: 1.into() }),
                    entry_modifications: Vec::new(),
                    linked: None,
                    attacking_player: None,
                    attach_to: None,
                }],
            }],
            statics: vec![StaticAbility::mayhem(Some(ManaCost::parse("{3}{B}")))],
            text_box: "Return target creature card from your graveyard to the battlefield with an additional +1/+1 counter on it.\nMayhem {3}{B} (You may cast this card from your graveyard for {3}{B} if you discarded it this turn. Timing rules still apply.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn scarlet_spider_kaine() -> CardDefinition {
    CardDefinition {
        key: "spm.scarlet_spider_kaine",
        scryfall_id: "2cb00060-8cc5-42dc-bcbf-affd9e59f8fd",
        printed: PrintedCharacteristics {
            name: "Scarlet Spider, Kaine".into(),
            mana_cost: Some(ManaCost::parse("{B}{R}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Spider".into(), "Human".into(), "Hero".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::enters(vec![Effect::may_discard(
                1,
                vec![Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, EffectValue::Fixed(1))],
            )])],
            statics: vec![StaticAbility::mayhem(Some(ManaCost::parse("{B/R}")))],
            text_box: "Menace (This creature can't be blocked except by two or more creatures.)\nWhen Scarlet Spider enters, you may discard a card. If you do, put a +1/+1 counter on him.\nMayhem {B/R} (You may cast this card from your graveyard for {B/R} if you discarded it this turn. Timing rules still apply.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ultimate_green_goblin() -> CardDefinition {
    CardDefinition {
        key: "spm.ultimate_green_goblin",
        scryfall_id: "e82d3f71-8404-40e7-b7fa-35713d1b384e",
        printed: PrintedCharacteristics {
            name: "Ultimate Green Goblin".into(),
            mana_cost: Some(ManaCost::parse("{1}{B/R}{B/R}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Villain".into()],
            power: Some(5),
            toughness: Some(4),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                program: vec![
                    Effect::Discard { what: ObjectSelector::You, count: 1.into() },
                    Effect::create_tokens("token.treasure", 1),
                ]
                .into(),
            }],
            statics: vec![StaticAbility::mayhem(Some(ManaCost::parse("{2}{B/R}")))],
            text_box: "At the beginning of your upkeep, discard a card, then create a Treasure token.\nMayhem {2}{B/R} (You may cast this card from your graveyard for {2}{B/R} if you discarded it this turn. Timing rules still apply.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn carnage_crimson_chaos() -> CardDefinition {
    let fallen = TargetSpec::graveyard_card_you_own(CardPredicate {
        max_mana_value: Some(3),
        ..CardPredicate::creature()
    });
    CardDefinition {
        key: "spm.carnage_crimson_chaos",
        scryfall_id: "930befba-6068-493e-baa2-e9371cd99e93",
        printed: PrintedCharacteristics {
            name: "Carnage, Crimson Chaos".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{R}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Symbiote".into(), "Villain".into()],
            power: Some(4),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::one(fallen.clone()),
                effects: vec![
                    Effect::Move {
                        unrevealed: false,
                        face_down: false,
                        library_end: None,
                        what: ObjectSelector::Targets(fallen),
                        to: ZoneType::Battlefield,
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
                    Effect::indefinitely(
                        ObjectSelector::Moved,
                        Modification::GrantStatic(Box::new(StaticAbility::Restriction(
                            StaticRestriction {
                                scope: StaticScope::This,
                                unless: None,
                                kind: Restriction::AttacksEachCombat,
                            },
                        ))),
                    ),
                    Effect::indefinitely(
                        ObjectSelector::Moved,
                        Modification::GrantTriggered(Box::new(Ability::Triggered {
                            condition: TriggerCondition::DealsCombatDamage {
                                subject: TriggerSubject::This,
                                to: Some(Actor::AnyPlayer),
                                per: Per::Object,
                            },
                            intervening_if: None,
                            program: vec![Effect::sacrifice_this()].into(),
                        })),
                    ),
                ],
            }])],
            statics: vec![StaticAbility::mayhem(Some(ManaCost::parse("{B}{R}")))],
            text_box: "Trample\nWhen Carnage enters, return target creature card with mana value 3 or less from your graveyard to the battlefield. It gains \"This creature attacks each combat if able\" and \"When this creature deals combat damage to a player, sacrifice it.\"\nMayhem {B}{R}".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn oscorp_industries() -> CardDefinition {
    CardDefinition {
        key: "spm.oscorp_industries",
        scryfall_id: "1e609d6e-9e37-45d2-87de-8c76675f7cec",
        printed: PrintedCharacteristics {
            name: "Oscorp Industries".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::mana_choice(["U", "B", "R"].map(Mana::parse))],
                ..Default::default()
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::FromZone {
                    zone: ZoneType::Graveyard,
                    condition: Box::new(TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                        per: Per::Object,
                    }),
                },
                intervening_if: None,
                program: vec![Effect::LoseLife {
                    player: PlayerSelector::You,
                    amount: 2.into(),
                }]
                .into(),
            }],
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            statics: vec![StaticAbility::mayhem(None)],
            text_box: "This land enters tapped.\nWhen this land enters from a graveyard, you lose 2 life.\n{T}: Add {U}, {B}, or {R}.\nMayhem (You may play this card from your graveyard if you discarded it this turn. Timing rules still apply.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn norman_osborn() -> CardDefinition {
    let front_text = "Norman Osborn can't be blocked.\nWhenever Norman Osborn deals combat damage to a player, he connives. (Draw a card, then discard a card. If you discarded a nonland card, put a +1/+1 counter on this creature.)\n{1}{U}{B}{R}: Transform Norman Osborn. Activate only as a sorcery.";
    let back_text = "Flying, menace\nSpells you cast from your graveyard cost {2} less to cast.\nGoblin Formula — Each nonland card in your graveyard has mayhem. The mayhem cost is equal to its mana cost. (You may cast a card from your graveyard for its mayhem cost if you discarded it this turn. Timing rules still apply.)";
    CardDefinition {
        key: "spm.norman_osborn",
        scryfall_id: "d5c53af9-7150-4e78-8771-2de7980aa307",
        printed: PrintedCharacteristics {
            name: "Norman Osborn".into(),
            modal_back: true,
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Scientist".into(), "Villain".into()],
            power: Some(1),
            toughness: Some(1),
            statics: vec![StaticAbility::restriction(
                StaticScope::This,
                Restriction::CantBeBlocked,
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::This,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Batch,
                },
                intervening_if: None,
                program: vec![Effect::connive(ObjectSelector::This)].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions::sorcery(),
                mana_cost: ManaCost::parse("{1}{U}{B}{R}"),
                effects: vec![Effect::transform_this()],
                ..Default::default()
            }],
            text_box: front_text.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Green Goblin".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{B}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Goblin".into(), "Human".into(), "Villain".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Menace]),
            statics: vec![
                CostModification::reduce(
                    CostSubject::Spells {
                        predicate: CardPredicate::default(),
                        origin: CastOrigin::Graveyard,
                    },
                    2,
                )
                .into(),
                StaticAbility::PlayPermission(Arc::new(StaticPlay {
                    keyword: Some(PlayKeyword::Mayhem),
                    ..StaticPlay::new(
                        PlayScope::Zone {
                            zone: ZoneType::Graveyard,
                            owner: Actor::You,
                        },
                        PlayTerms {
                            predicate: CardPredicate::nonland().discarded_this_turn(),
                            cost: PlayCost::OwnManaCost,
                            ..PlayTerms::default()
                        },
                    )
                })),
            ],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn modified() -> CardPredicate {
    CardPredicate {
        modified: true,
        ..CardPredicate::creature()
    }
}

/// "Whenever a modified creature you control deals combat damage to a player".
fn modified_creature_hits_a_player(program: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::DealsCombatDamage {
            subject: TriggerSubject::you_control(modified()),
            to: Some(Actor::AnyPlayer),
            per: Per::Object,
        },
        intervening_if: None,
        program: program.into(),
    }
}

const MODIFIED_REMINDER: &str = "(Equipment, Auras you control, and counters are modifications.)";

fn skyward_spider() -> CardDefinition {
    CardDefinition {
        key: "spm.skyward_spider",
        scryfall_id: "f5cbb580-cd02-4c60-acb7-b7ed1f1fce59",
        printed: PrintedCharacteristics {
            name: "Skyward Spider".into(),
            mana_cost: Some(ManaCost::parse("{W/U}{W/U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Spider".into(), "Human".into(), "Hero".into()],
            power: Some(2),
            toughness: Some(2),
            statics: vec![
                StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse("{2}"))),
                StaticAbility::KeywordGrant(StaticKeywordGrant {
                    scope: StaticScope::This,
                    condition: Some(Condition::SourceMatches(CardPredicate {
                        modified: true,
                        ..Default::default()
                    })),
                    keywords: Keywords::of(&[Keyword::Flying]),
                }),
            ],
            text_box: format!("Ward {{2}} (Whenever this creature becomes the target of a spell or ability an opponent controls, counter it unless that player pays {{2}}.)\nThis creature has flying as long as it's modified. {MODIFIED_REMINDER}").into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn costume_closet() -> CardDefinition {
    CardDefinition {
        key: "spm.costume_closet",
        scryfall_id: "cc641f4a-ddbe-4f7d-bb55-eabf11f8b7fb",
        printed: PrintedCharacteristics {
            name: "Costume Closet".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Artifact]),
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                on: EntryScope::This,
                condition: None,
                kind: CounterKind::PlusOnePlusOne,
                count: 2.into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature_you_control()),
                    effects: vec![Effect::MoveCounters {
                        from: ObjectSelector::This,
                        to: ObjectSelector::Target(TargetSpec::creature_you_control()),
                        kind: CounterKind::PlusOnePlusOne,
                        count: 1.into(),
                    }],
                }],
                ..Default::default()
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::LeavesTheBattlefield {
                    subject: TriggerSubject::you_control(modified()),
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
            text_box: format!("This artifact enters with two +1/+1 counters on it.\n{{T}}: Move a +1/+1 counter from this artifact onto target creature you control. Activate only as a sorcery.\nWhenever a modified creature you control leaves the battlefield, put a +1/+1 counter on this artifact. {MODIFIED_REMINDER}").into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn silver_sable_mercenary_leader() -> CardDefinition {
    CardDefinition {
        key: "spm.silver_sable_mercenary_leader",
        scryfall_id: "cf0d4116-acee-4d9a-985c-396d10e03838",
        printed: PrintedCharacteristics {
            name: "Silver Sable, Mercenary Leader".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Mercenary".into(), "Hero".into()],
            power: Some(2),
            toughness: Some(3),
            abilities: vec![
                Ability::enters(vec![Effect::another_target(
                    TargetSpec::creature(),
                    |target| {
                        vec![Effect::put_counters(
                            ObjectSelector::Target(target),
                            CounterKind::PlusOnePlusOne,
                            1,
                        )]
                    },
                )]),
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    program: vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(TargetSpec::permanent_you_control(
                            modified(),
                        )),
                        effects: vec![Effect::until_end_of_turn(
                            ObjectSelector::Target(TargetSpec::permanent_you_control(modified())),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Lifelink])),
                        )],
                    }]
                    .into(),
                },
            ],
            text_box: format!("When Silver Sable enters, put a +1/+1 counter on another target creature.\nWhenever Silver Sable attacks, target modified creature you control gains lifelink until end of turn. {MODIFIED_REMINDER}").into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn biorganic_carapace() -> CardDefinition {
    CardDefinition {
        key: "spm.biorganic_carapace",
        scryfall_id: "9658fdab-9702-4e13-bc53-01a25a2ed41a",
        printed: PrintedCharacteristics {
            name: "Biorganic Carapace".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{U}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            abilities: vec![Ability::enters(vec![Effect::attach(ObjectSelector::Target(
                TargetSpec::creature_you_control(),
            ))])],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::pump(2, 2),
                    Modification::GrantTriggered(Box::new(Ability::Triggered {
                        condition: TriggerCondition::DealsCombatDamage {
                            subject: TriggerSubject::This,
                            to: Some(Actor::AnyPlayer),
                            per: Per::Object,
                        },
                        intervening_if: None,
                        program: vec![Effect::draw_cards(
                            ObjectSelector::each_you_control(modified()).count(),
                        )]
                        .into(),
                    })),
                ],
            )],
            text_box: format!("When this Equipment enters, attach it to target creature you control.\nEquipped creature gets +2/+2 and has \"Whenever this creature deals combat damage to a player, draw a card for each modified creature you control.\" {MODIFIED_REMINDER}\nEquip {{2}}").into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn arana_heart_of_the_spider() -> CardDefinition {
    let attacking = TargetSpec::permanent(CardPredicate {
        attacking: true,
        ..CardPredicate::creature()
    });
    CardDefinition {
        key: "spm.arana_heart_of_the_spider",
        scryfall_id: "b02bfa0e-f761-45e1-b35c-f44ff7c5d0e8",
        printed: PrintedCharacteristics {
            name: "Araña, Heart of the Spider".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Spider".into(), "Human".into(), "Hero".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::attacks(
                        TriggerSubject::you_control(CardPredicate::creature()),
                        Per::Batch,
                    ),
                    intervening_if: None,
                    program: vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(attacking.clone()),
                        effects: vec![Effect::put_counters(
                            ObjectSelector::Target(attacking),
                            CounterKind::PlusOnePlusOne,
                            1,
                        )],
                    }]
                    .into(),
                },
                modified_creature_hits_a_player(Effect::exile_top_to_play(1, PlayDuration::ThisTurn)),
            ],
            text_box: format!("Whenever you attack, put a +1/+1 counter on target attacking creature.\nWhenever a modified creature you control deals combat damage to a player, exile the top card of your library. You may play that card this turn. {MODIFIED_REMINDER}").into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sp_dr_piloted_by_peni() -> CardDefinition {
    CardDefinition {
        key: "spm.sp_dr_piloted_by_peni",
        scryfall_id: "c47c1d83-e76d-4939-9ed6-05a9e709dea1",
        printed: PrintedCharacteristics {
            name: "SP//dr, Piloted by Peni".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}{U}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Spider".into(), "Hero".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![
                Ability::enters(vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature()),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::Target(TargetSpec::creature()),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                }]),
                modified_creature_hits_a_player(vec![Effect::draw_cards(EffectValue::Fixed(1))]),
            ],
            text_box: format!("Vigilance\nWhen SP//dr enters, put a +1/+1 counter on target creature.\nWhenever a modified creature you control deals combat damage to a player, draw a card. {MODIFIED_REMINDER}").into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn web_up() -> CardDefinition {
    let text_box = "When this enchantment enters, exile target nonland permanent an opponent controls until this enchantment leaves the battlefield.";
    CardDefinition {
        key: "spm.web_up",
        scryfall_id: "1ab7c1e6-54af-4002-8a81-23a1ccafa3ff",
        printed: PrintedCharacteristics {
            name: "Web Up".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::enters(vec![Effect::exile_until_source_leaves(
                TargetSpec::permanent_opponent_controls(CardPredicate::nonland()),
                1,
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn one_target(spec: TargetSpec, effects: impl FnOnce(ObjectSelector) -> Vec<Effect>) -> Effect {
    Effect::TargetClause {
        requirement: TargetRequirement::one(spec.clone()),
        effects: effects(ObjectSelector::Target(spec)),
    }
}

fn anti_venom_horrifying_healer() -> CardDefinition {
    let target = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    CardDefinition {
        key: "spm.anti_venom_horrifying_healer",
        scryfall_id: "560384fe-7be0-4b93-a515-2fe687ab2492",
        printed: PrintedCharacteristics {
            name: "Anti-Venom, Horrifying Healer".into(),
            mana_cost: Some(ManaCost::parse("{W}{W}{W}{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Symbiote".into(), "Hero".into()],
            power: Some(5),
            toughness: Some(5),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::WasCast {
                    condition: Box::new(TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                        per: Per::Object,
                    }),
                },
                intervening_if: None,
                program: vec![one_target(target, |target| {
                    vec![Effect::put_onto_battlefield(target, false)]
                })]
                .into(),
            }],
            replacement_effects: vec![ReplacementEffect::ModifyDamage {
                source: DamageSource::any(),
                recipient: DamageRecipient::This,
                combat: None,
                transform: DamageTransform::PreventAndAddCounters {
                    kind: CounterKind::PlusOnePlusOne,
                },
            }],
            text_box: "When Anti-Venom enters, if he was cast, return target creature card from your graveyard to the battlefield.\nIf damage would be dealt to Anti-Venom, prevent that damage and put that many +1/+1 counters on him.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn with_great_power() -> CardDefinition {
    let attached =
        ObjectSelector::AttachedTo(Box::new(ObjectSelector::Attached)).matching(CardPredicate {
            any_of: vec![
                CardPredicate::subtype("Aura"),
                CardPredicate::subtype("Equipment"),
            ],
            ..Default::default()
        });
    CardDefinition {
        key: "spm.with_great_power",
        scryfall_id: "f717c096-e161-426e-a8d7-c93b117e16b9",
        printed: PrintedCharacteristics {
            name: "With Great Power . . .".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(TargetSpec::creature_you_control())],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::ModifyPt {
                    power: attached.clone().count().times(2),
                    toughness: attached.count().times(2),
                }],
            )],
            replacement_effects: vec![ReplacementEffect::ModifyDamage {
                source: DamageSource::any(),
                recipient: DamageRecipient::player(Actor::You),
                combat: None,
                transform: DamageTransform::RedirectToAttached,
            }],
            text_box: "Enchant creature you control\nEnchanted creature gets +2/+2 for each Aura and Equipment attached to it.\nAll damage that would be dealt to you is dealt to enchanted creature instead.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn behold_the_sinister_six() -> CardDefinition {
    let target = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    CardDefinition {
        key: "spm.behold_the_sinister_six",
        scryfall_id: "1919bfec-1906-4178-ad32-d4589842e563",
        printed: PrintedCharacteristics {
            name: "Behold the Sinister Six!".into(),
            mana_cost: Some(ManaCost::parse("{6}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    min: 0,
                    max: 6,
                    together: Some(TargetsTogether::DistinctNames),
                    ..TargetRequirement::one(target.clone())
                },
                effects: vec![Effect::put_onto_battlefield(
                    ObjectSelector::Targets(target),
                    false,
                )],
            }],
            text_box: "Return up to six target creature cards with different names from your graveyard to the battlefield.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spider_man_noir() -> CardDefinition {
    let attacker = ObjectSelector::Triggering;
    CardDefinition {
        key: "spm.spider_man_noir",
        scryfall_id: "bc64366c-2691-48cd-bb4b-a4b088c6f16b",
        printed: PrintedCharacteristics {
            name: "Spider-Man Noir".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Spider".into(), "Human".into(), "Hero".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Attacks {
                    subject: TriggerSubject::you_control(CardPredicate::creature()),
                    per: Per::Object,
                    attackers: AttackSize::Alone,
                    attacked: Actor::AnyPlayer,
                    attacked_kind: Default::default(),
                    nth: None,
                },
                intervening_if: None,
                program: vec![
                    Effect::put_counters(attacker.clone(), CounterKind::PlusOnePlusOne, 1),
                    Effect::Surveil {
                        count: attacker.property(ObjectProperty::TotalCounters, Aggregate::Sum),
                    },
                ]
                .into(),
            }],
            text_box: "Menace\nWhenever a creature you control attacks alone, put a +1/+1 counter on it. Then surveil X, where X is the number of counters on it. (Look at the top X cards of your library, then put any number of them into your graveyard and the rest on top of your library in any order.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn electro_assaulting_battery() -> CardDefinition {
    CardDefinition {
        key: "spm.electro_assaulting_battery",
        scryfall_id: "d672cfad-e656-47f8-bf93-64f262aff33e",
        printed: PrintedCharacteristics {
            name: "Electro, Assaulting Battery".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{R}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Villain".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::controller_has(
                Modification::KeepUnspentMana(Color::Red),
            )],
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::casts(
                        Actor::You,
                        CardPredicate::instant_or_sorcery(),
                    ),
                    intervening_if: None,
                    program: vec![Effect::add_mana(Mana::parse("R"))].into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::LeavesTheBattlefield {
                        subject: TriggerSubject::This,
                        to: None,
                    },
                    intervening_if: None,
                    program: vec![Effect::OptionalManaPaymentX {
                        min: 0,
                        max: None,
                        if_paid: vec![Effect::WhenYouDo {
                            x: None,
                            program: vec![Effect::TargetClause {
                                requirement: TargetRequirement::one(TargetSpec::player()),
                                effects: vec![Effect::DealDamageToPlayer {
                                    player: PlayerSelector::Target(Box::new(TargetSpec::player())),
                                    amount: EffectValue::X,
                                    by: None,
                                }],
                            }]
                            .into(),
                        }],
                    }]
                    .into(),
                },
            ],
            text_box: "Flying\nYou don't lose unspent red mana as steps and phases end.\nWhenever you cast an instant or sorcery spell, add {R}.\nWhen Electro leaves the battlefield, you may pay {X}. When you do, he deals X damage to target player.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn peter_parkers_camera() -> CardDefinition {
    let ability = TargetSpec {
        abilities: Some(AbilityTarget {
            controller: Actor::You,
            kind: None,
            ..AbilityTarget::default()
        }),
        ..TargetSpec::default()
    };
    CardDefinition {
        key: "spm.peter_parkers_camera",
        scryfall_id: "47875dff-c046-4cb0-b1e3-f926cbe25b59",
        printed: PrintedCharacteristics {
            name: "Peter Parker's Camera".into(),
            mana_cost: Some(ManaCost::parse("{1}")),
            types: CardTypes::new([CardType::Artifact]),
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                on: EntryScope::This,
                kind: CounterKind::Film,
                count: 3.into(),
                condition: None,
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::remove_counters(CounterKind::Film, 1),
                ],
                effects: vec![Effect::CopySpell {
                    what: ObjectSelector::Target(ability),
                    exceptions: Vec::new(),
                    targets: CopyTargets::MayChooseNew,
                }],
                ..Default::default()
            }],
            text_box: "This artifact enters with three film counters on it.\n{2}, {T}, Remove a film counter from this artifact: Copy target activated or triggered ability you control. You may choose new targets for the copy.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn robotics_mastery() -> CardDefinition {
    CardDefinition {
        key: "spm.robotics_mastery",
        scryfall_id: "d0e92939-6d86-44b4-8a43-1963e97a2bb3",
        printed: PrintedCharacteristics {
            name: "Robotics Mastery".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            keywords: Keywords::of(&[Keyword::Flash]),
            spell_effects: vec![Effect::enchant(TargetSpec::creature())],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::ModifyPt {
                    power: 2.into(),
                    toughness: 2.into(),
                }],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::create_tokens("token.robot_1_1_flying", 2)].into(),
            }],
            text_box: "Flash\nEnchant creature\nWhen this Aura enters, create two 1/1 colorless Robot artifact creature tokens with flying.\nEnchanted creature gets +2/+2.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spider_slayer_hatred_honed() -> CardDefinition {
    CardDefinition {
        key: "spm.spider_slayer_hatred_honed",
        scryfall_id: "ac37ca6f-a6ee-4dfb-949f-2562f98d09d0",
        printed: PrintedCharacteristics {
            name: "Spider-Slayer, Hatred Honed".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Human".into(), "Villain".into()],
            power: Some(2),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsDamage {
                    kind: DamageKind::Any,
                    source: TriggerSubject::This,
                    to: DamageRecipientFilter::Permanent(Box::new(TriggerSubject::any(
                        CardPredicate::subtype("Spider"),
                    ))),
                    per: Per::Object,
                    min_amount: None,
                },
                intervening_if: None,
                program: vec![Effect::destroy(ObjectSelector::Triggering)].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{6}"),
                costs: vec![PaymentCost::source(How::Exiled)],
                effects: vec![Effect::CreateToken {
                    token: "token.robot_1_1_flying".into(),
                    count: 2.into(),
                    tapped_and_attacking: false,
                    tapped: true,
                    base_pt: None,
                }],
                ..Default::default()
            }],
            text_box: "Whenever Spider-Slayer deals damage to a Spider, destroy that creature.\n{6}, Exile this card from your graveyard: Create two tapped 1/1 colorless Robot artifact creature tokens with flying.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn thwip() -> CardDefinition {
    let spec = TargetSpec::creature();
    let target = || ObjectSelector::Target(TargetSpec::creature());
    CardDefinition {
        key: "spm.thwip",
        scryfall_id: "b2dac88e-1204-4640-94ce-e1aff434ea06",
        printed: PrintedCharacteristics {
            name: "Thwip!".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Instant]),
            targeting: vec![TargetRequirement::one(spec)],
            spell_effects: vec![
                Effect::until_end_of_turn(target(), Modification::pump(2, 2)),
                Effect::until_end_of_turn(
                    target(),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                ),
                Effect::If {
                    condition: Condition::target_matches(CardPredicate::subtype("Spider")),
                    then: vec![Effect::gain_life(2)],
                    otherwise: vec![],
                },
            ],
            text_box: "Target creature gets +2/+2 and gains flying until end of turn. If it's a Spider, you gain 2 life.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spectacular_tactics() -> CardDefinition {
    let big = TargetSpec::permanent(CardPredicate {
        min_power: Some(4),
        ..CardPredicate::creature()
    });
    CardDefinition {
        key: "spm.spectacular_tactics",
        scryfall_id: "836b4246-f1f2-4495-8664-650dda70ed4f",
        printed: PrintedCharacteristics {
            name: "Spectacular Tactics".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::choose_one(vec![
                vec![one_target(TargetSpec::creature_you_control(), |target| {
                    vec![
                        Effect::put_counters(target.clone(), CounterKind::PlusOnePlusOne, 1),
                        Effect::until_end_of_turn(
                            target,
                            Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
                        ),
                    ]
                })],
                vec![one_target(big, |target| vec![Effect::destroy(target)])],
            ])],
            text_box: "Choose one —\n• Put a +1/+1 counter on target creature you control. It gains hexproof until end of turn.\n• Destroy target creature with power 4 or greater.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn flash_thompson_spider_fan() -> CardDefinition {
    CardDefinition {
        key: "spm.flash_thompson_spider_fan",
        scryfall_id: "44cf372b-f668-45e9-981e-4533295dcc74",
        printed: PrintedCharacteristics {
            name: "Flash Thompson, Spider-Fan".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Citizen".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::enters(TriggerProgram::Modes(Modes {
                min: 1,
                up_to: Some(2.into()),
                modes: vec![
                    vec![one_target(TargetSpec::creature(), |target| {
                        vec![Effect::tap(target)]
                    })],
                    vec![one_target(TargetSpec::creature(), |target| {
                        vec![Effect::untap(target)]
                    })],
                ],
                ..Default::default()
            }))],
            text_box: "Flash\nWhen Flash Thompson enters, choose one or both —\n• Heckle — Tap target creature.\n• Hero Worship — Untap target creature.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn daily_bugle_reporters() -> CardDefinition {
    let two = TargetSpec::creature();
    let card = TargetSpec::graveyard_card_you_own(CardPredicate {
        max_mana_value: Some(2),
        ..CardPredicate::creature()
    });
    CardDefinition {
        key: "spm.daily_bugle_reporters",
        scryfall_id: "530dbeb0-b0cd-473e-a43e-7b23c88650a3",
        printed: PrintedCharacteristics {
            name: "Daily Bugle Reporters".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Citizen".into()],
            power: Some(2),
            toughness: Some(3),
            abilities: vec![Ability::enters(TriggerProgram::Modes(Modes {
                min: 1,
                up_to: None,
                modes: vec![
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::up_to(2, two.clone()),
                        effects: vec![Effect::put_counters(
                            ObjectSelector::Targets(two),
                            CounterKind::PlusOnePlusOne,
                            1,
                        )],
                    }],
                    vec![one_target(card, |target| {
                        vec![Effect::return_to_hand(target)]
                    })],
                ],
                ..Default::default()
            }))],
            text_box: "When this creature enters, choose one —\n• Puff Piece — Put a +1/+1 counter on each of up to two target creatures.\n• Investigative Journalism — Return target creature card with mana value 2 or less from your graveyard to your hand.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn selfless_police_captain() -> CardDefinition {
    CardDefinition {
        key: "spm.selfless_police_captain",
        scryfall_id: "fb0fd7bd-10d0-4d29-af88-387d1e07f3b7",
        printed: PrintedCharacteristics {
            name: "Selfless Police Captain".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Detective".into()],
            power: Some(1),
            toughness: Some(1),
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                on: EntryScope::This,
                condition: None,
                kind: CounterKind::PlusOnePlusOne,
                count: 1.into(),
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::LeavesTheBattlefield {
                    subject: TriggerSubject::This,
                    to: None,
                },
                intervening_if: None,
                program: vec![one_target(TargetSpec::creature_you_control(), |target| {
                    vec![Effect::put_counters(
                        target,
                        CounterKind::PlusOnePlusOne,
                        ObjectSelector::This.property(
                            ObjectProperty::Counters(CounterKind::PlusOnePlusOne),
                            Aggregate::Sum,
                        ),
                    )]
                })]
                .into(),
            }],
            text_box: "This creature enters with a +1/+1 counter on it.\nWhen this creature leaves the battlefield, put its +1/+1 counters on target creature you control.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn web_shooters() -> CardDefinition {
    CardDefinition {
        key: "spm.web_shooters",
        scryfall_id: "a0ca1108-6d99-4dc2-96ab-7728d65b0c06",
        printed: PrintedCharacteristics {
            name: "Web-Shooters".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::pump(1, 1),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Reach])),
                    Modification::GrantTriggered(Box::new(Ability::Triggered {
                        condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                        intervening_if: None,
                        program: vec![one_target(
                            TargetSpec::creature_opponent_controls(),
                            |target| vec![Effect::tap(target)],
                        )]
                        .into(),
                    })),
                ],
            )],
            text_box: "Equipped creature gets +1/+1 and has reach and \"Whenever this creature attacks, tap target creature an opponent controls.\"\nEquip {2} ({2}: Attach to target creature you control. Equip only as a sorcery.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cosmic_spider_man() -> CardDefinition {
    let granted = Keywords::of(&[
        Keyword::Flying,
        Keyword::FirstStrike,
        Keyword::Trample,
        Keyword::Lifelink,
        Keyword::Haste,
    ]);
    CardDefinition {
        key: "spm.cosmic_spider_man",
        scryfall_id: "f82f4013-7308-4917-9042-19a5909f2134",
        printed: PrintedCharacteristics {
            name: "Cosmic Spider-Man".into(),
            mana_cost: Some(ManaCost::parse("{W}{U}{B}{R}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Spider".into(), "Human".into(), "Hero".into()],
            power: Some(5),
            toughness: Some(5),
            keywords: granted.clone(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![Effect::until_end_of_turn(
                    ObjectSelector::each_other_you_control(CardPredicate::subtype("Spider")),
                    Modification::AddKeywords(granted),
                )]
                .into(),
            }],
            text_box: "Flying, first strike, trample, lifelink, haste\nAt the beginning of combat on your turn, other Spiders you control gain flying, first strike, trample, lifelink, and haste until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn origin_of_spider_man() -> CardDefinition {
    CardDefinition {
        key: "spm.origin_of_spider_man",
        scryfall_id: "a10a7da7-d9cb-495a-9c9f-205d355c390d",
        printed: PrintedCharacteristics {
            name: "Origin of Spider-Man".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(
                    1,
                    vec![Effect::create_tokens("token.spider_2_1_g_reach", 1)],
                ),
                Ability::chapter(
                    2,
                    vec![one_target(TargetSpec::creature_you_control(), |target| {
                        vec![
                            Effect::put_counters(target.clone(), CounterKind::PlusOnePlusOne, 1),
                            Effect::indefinitely(target.clone(), Modification::Legendary),
                            Effect::indefinitely(
                                target,
                                Modification::AddSubtypes(vec!["Spider".into(), "Hero".into()]),
                            ),
                        ]
                    })],
                ),
                Ability::chapter(
                    3,
                    vec![one_target(TargetSpec::creature_you_control(), |target| {
                        vec![Effect::until_end_of_turn(
                            target,
                            Modification::AddKeywords(Keywords::of(&[Keyword::DoubleStrike])),
                        )]
                    })],
                ),
            ],
            text_box: "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after III.)\nI — Create a 2/1 green Spider creature token with reach.\nII — Put a +1/+1 counter on target creature you control. It becomes a legendary Spider Hero in addition to its other types.\nIII — Target creature you control gains double strike until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn school_daze() -> CardDefinition {
    CardDefinition {
        key: "spm.school_daze",
        scryfall_id: "e5b61b9d-31a2-4e09-9612-4980bf8de708",
        printed: PrintedCharacteristics {
            name: "School Daze".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::choose_one(vec![
                vec![Effect::draw_cards(3.into())],
                vec![one_target(TargetSpec::spell(), |target| {
                    vec![
                        Effect::Counter {
                            what: target,
                            exile_if: None,
                        },
                        Effect::draw_cards(1.into()),
                    ]
                })],
            ])],
            text_box: "Choose one —\n• Do Homework — Draw three cards.\n• Fight Crime — Counter target spell. Draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn amazing_acrobatics() -> CardDefinition {
    CardDefinition {
        key: "spm.amazing_acrobatics",
        scryfall_id: "9a2f6d84-3d83-4f48-9906-11f681171930",
        printed: PrintedCharacteristics {
            name: "Amazing Acrobatics".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Modal(Modes {
                min: 1,
                up_to: Some(2.into()),
                modes: vec![
                    vec![one_target(TargetSpec::spell(), |target| {
                        vec![Effect::Counter {
                            what: target,
                            exile_if: None,
                        }]
                    })],
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement {
                            min: 1,
                            ..TargetRequirement::up_to(2, TargetSpec::creature())
                        },
                        effects: vec![Effect::tap(ObjectSelector::Targets(TargetSpec::creature()))],
                    }],
                ],
                ..Default::default()
            })],
            text_box:
                "Choose one or both —\n• Counter target spell.\n• Tap one or two target creatures."
                    .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn beetle_legacy_criminal() -> CardDefinition {
    CardDefinition {
        key: "spm.beetle_legacy_criminal",
        scryfall_id: "a194f930-c99f-4915-8a62-e20ab2b4ad1f",
        printed: PrintedCharacteristics {
            name: "Beetle, Legacy Criminal".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Rogue".into(), "Villain".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{1}{U}"),
                restrictions: ActivationRestrictions::sorcery(),
                costs: vec![PaymentCost::source(How::Exiled)],
                effects: vec![one_target(TargetSpec::creature(), |target| {
                    vec![
                        Effect::put_counters(target.clone(), CounterKind::PlusOnePlusOne, 1),
                        Effect::until_end_of_turn(
                            target,
                            Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                        ),
                    ]
                })],
                ..Default::default()
            }],
            text_box: "Flying\n{1}{U}, Exile this card from your graveyard: Put a +1/+1 counter on target creature. It gains flying until end of turn. Activate only as a sorcery.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn flying_octobot() -> CardDefinition {
    CardDefinition {
        key: "spm.flying_octobot",
        scryfall_id: "ebadcd4a-f58f-4328-a765-0ea8d8028417",
        printed: PrintedCharacteristics {
            name: "Flying Octobot".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Robot".into(), "Villain".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::another_you_control(CardPredicate::subtype("Villain")),
                        per: Per::Object,
                    }),
                },
                intervening_if: None,
                program: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )]
                .into(),
            }],
            text_box: "Flying\nWhenever another Villain you control enters, put a +1/+1 counter on this creature. This ability triggers only once each turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn doc_ock_sinister_scientist() -> CardDefinition {
    CardDefinition {
        key: "spm.doc_ock_sinister_scientist",
        scryfall_id: "de16ad65-c8c3-48c0-9d13-5af91b4e6f01",
        printed: PrintedCharacteristics {
            name: "Doc Ock, Sinister Scientist".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Scientist".into(), "Villain".into()],
            power: Some(4),
            toughness: Some(5),
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::This,
                    Some(Condition::compare(
                        ObjectSelector::graveyard(Actor::You, CardPredicate::default()).count(),
                        CompareOp::Ge,
                        8,
                    )),
                    vec![Modification::SetBasePt {
                        power: Some(EffectValue::Fixed(8)),
                        toughness: Some(EffectValue::Fixed(8)),
                    }],
                ),
                StaticAbility::KeywordGrant(StaticKeywordGrant {
                    scope: StaticScope::This,
                    condition: Some(Condition::compare(
                        ObjectSelector::each_other_you_control(CardPredicate::subtype("Villain")).count(),
                        CompareOp::Ge,
                        1,
                    )),
                    keywords: Keywords::of(&[Keyword::Hexproof]),
                }),
            ],
            text_box: "As long as there are eight or more cards in your graveyard, Doc Ock has base power and toughness 8/8.\nAs long as you control another Villain, Doc Ock has hexproof. (He can't be the target of spells or abilities your opponents control.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spider_man_no_more() -> CardDefinition {
    CardDefinition {
        key: "spm.spider_man_no_more",
        scryfall_id: "72dbab11-96ed-43db-8b59-ceca47c8cd22",
        printed: PrintedCharacteristics {
            name: "Spider-Man No More".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            // The loss precedes the grant it keeps (CR 613.7a).
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::SetCreatureTypes(vec!["Citizen".into()]),
                    Modification::LoseAllAbilities,
                    Modification::AddKeywords(Keywords::of(&[Keyword::Defender])),
                    Modification::SetBasePt {
                        power: Some(EffectValue::Fixed(1)),
                        toughness: Some(EffectValue::Fixed(1)),
                    },
                ],
            )],
            spell_effects: vec![Effect::enchant(TargetSpec::creature())],
            text_box: "Enchant creature\nEnchanted creature is a Citizen with base power and toughness 1/1. It has defender and loses all other abilities. (It also loses all other creature types.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn secret_identity() -> CardDefinition {
    let mode = |subtype: &str, power: i32, toughness: i32, keywords: &[Keyword]| {
        vec![one_target(TargetSpec::creature_you_control(), |target| {
            [
                Modification::SetCreatureTypes(vec![subtype.into()]),
                Modification::SetBasePt {
                    power: Some(power.into()),
                    toughness: Some(toughness.into()),
                },
                Modification::AddKeywords(Keywords::of(keywords)),
            ]
            .into_iter()
            .map(|change| Effect::until_end_of_turn(target.clone(), change))
            .collect()
        })]
    };
    CardDefinition {
        key: "spm.secret_identity",
        scryfall_id: "37a31d84-e87b-406e-9249-fae1b5e23e72",
        printed: PrintedCharacteristics {
            name: "Secret Identity".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::choose_one(vec![
                mode("Citizen", 1, 1, &[Keyword::Hexproof]),
                mode("Hero", 3, 4, &[Keyword::Flying, Keyword::Vigilance]),
            ])],
            text_box: "Choose one —\n• Conceal — Until end of turn, target creature you control becomes a Citizen with base power and toughness 1/1 and gains hexproof.\n• Reveal — Until end of turn, target creature you control becomes a Hero with base power and toughness 3/4 and gains flying and vigilance.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn chameleon_master_of_disguise() -> CardDefinition {
    CardDefinition {
        key: "spm.chameleon_master_of_disguise",
        scryfall_id: "43892ce7-f63a-4294-922b-8f879f684033",
        printed: PrintedCharacteristics {
            name: "Chameleon, Master of Disguise".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Shapeshifter".into(), "Villain".into()],
            power: Some(2),
            toughness: Some(3),
            replacement_effects: vec![ReplacementEffect::EntersAsCopy {
                on: EntryCopyScope::This(ObjectClause::permanent_you_control(
                    CardPredicate::creature(),
                )),
                exceptions: vec![CopyException::SetName(
                    "Chameleon, Master of Disguise".into(),
                )],
                additional_counters: None,
                then: Vec::new(),
            }],
            statics: vec![StaticAbility::mayhem(Some(ManaCost::parse("{2}{U}")))],
            text_box: "You may have Chameleon enter as a copy of a creature you control, except his name is Chameleon, Master of Disguise.\nMayhem {2}{U} (You may cast this card from your graveyard for {2}{U} if you discarded it this turn. Timing rules still apply.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn friendly_neighborhood() -> CardDefinition {
    let land = TargetSpec::permanent(CardPredicate::card_type(CardType::Land));
    CardDefinition {
        key: "spm.friendly_neighborhood",
        scryfall_id: "17a18e2f-221f-4fc2-8dab-25bf12fb8756",
        printed: PrintedCharacteristics {
            name: "Friendly Neighborhood".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(land)],
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.human_citizen_1_1_gw",
                3,
            )])],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::GrantActivated(Box::new(
                    ActivatedAbilityDefinition {
                        mana_cost: ManaCost::parse("{1}"),
                        costs: vec![PaymentCost::source(How::Tapped)],
                        restrictions: ActivationRestrictions::sorcery(),
                        effects: vec![one_target(TargetSpec::creature(), |target| {
                            vec![Effect::until_end_of_turn(
                                target,
                                Modification::ModifyPt {
                                    power: ObjectSelector::each_you_control(
                                        CardPredicate::creature(),
                                    )
                                    .count(),
                                    toughness: ObjectSelector::each_you_control(
                                        CardPredicate::creature(),
                                    )
                                    .count(),
                                },
                            )]
                        })],
                        ..Default::default()
                    },
                ))],
            )],
            text_box: "Enchant land\nWhen this Aura enters, create three 1/1 green and white Human Citizen creature tokens.\nEnchanted land has \"{1}, {T}: Target creature gets +1/+1 until end of turn for each creature you control. Activate only as a sorcery.\"".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn hide_on_the_ceiling() -> CardDefinition {
    let spec = || {
        TargetSpec::permanent(CardPredicate {
            card_types_any: vec![CardType::Artifact, CardType::Creature],
            ..Default::default()
        })
    };
    CardDefinition {
        key: "spm.hide_on_the_ceiling",
        scryfall_id: "7977e448-01fa-4fa5-a275-0d6a1357b35c",
        printed: PrintedCharacteristics {
            name: "Hide on the Ceiling".into(),
            mana_cost: Some(ManaCost::parse("{X}{U}")),
            types: CardTypes::new([CardType::Instant]),
            targeting: vec![TargetRequirement {
                min: 1,
                max_x: true,
                ..TargetRequirement::one(spec())
            }],
            spell_effects: vec![
                Effect::exile(ObjectSelector::Targets(spec())),
                Effect::at_next_end_step(
                    ObjectSelector::Moved,
                    vec![Effect::return_to_owner(ObjectSelector::Remembered, false, None)],
                ),
            ],
            text_box: "Exile X target artifacts and/or creatures. Return the exiled cards to the battlefield under their owners' control at the beginning of the next end step.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn named_creature(
    key: &'static str,
    id: &'static str,
    name: &str,
    cost: &str,
    legendary: bool,
    subtypes: &[&str],
    pt: (i32, i32),
    printed: PrintedCharacteristics,
) -> CardDefinition {
    CardDefinition {
        key,
        scryfall_id: id,
        printed: PrintedCharacteristics {
            name: name.into(),
            mana_cost: Some(ManaCost::parse(cost)),
            types: CardTypes::new([CardType::Creature]),
            supertypes: if legendary {
                vec!["Legendary".into()]
            } else {
                vec![]
            },
            subtypes: subtypes.iter().map(|s| s.to_string()).collect(),
            power: Some(pt.0),
            toughness: Some(pt.1),
            ..printed
        },
        ..Default::default()
    }
}

fn madame_web_clairvoyant() -> CardDefinition {
    named_creature(
        "spm.madame_web_clairvoyant",
        "a16ca3fc-3cdf-4333-93e0-524afafe367b",
        "Madame Web, Clairvoyant",
        "{4}{U}{U}",
        true,
        &["Mutant", "Advisor"],
        (4, 4),
        PrintedCharacteristics {
            statics: vec![
                StaticAbility::LookAtLibraryTop,
                StaticAbility::PlayPermission(Arc::new(StaticPlay::new(
                    PlayScope::LibraryTop { owner: Actor::You },
                    PlayTerms {
                        predicate: CardPredicate {
                            any_of: vec![CardPredicate::subtype("Spider"), CardPredicate::noncreature()],
                            ..Default::default()
                        },
                        ..PlayTerms::default()
                    },
                ))),
            ],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(
                    TriggerSubject::you_control(CardPredicate::creature()),
                    Per::Batch,
                ),
                intervening_if: None,
                program: vec![Effect::choose_one(vec![
                    vec![Effect::MillCards {
                        count: 1.into(),
                        target: None,
                        player: None,
                    }],
                    vec![],
                ])]
                .into(),
            }],
            text_box: "You may look at the top card of your library any time.\nYou may cast Spider spells and noncreature spells from the top of your library.\nWhenever you attack, you may mill a card. (You may put the top card of your library into your graveyard.)".into(),
            ..Default::default()
        },
    )
}

fn lady_octopus_inspired_inventor() -> CardDefinition {
    let ingenuity = |nth| Ability::Triggered {
        condition: TriggerCondition::Draws {
            who: Actor::You,
            nth: Some(nth),
        },
        intervening_if: None,
        program: vec![Effect::put_counters(
            ObjectSelector::This,
            CounterKind::Ingenuity,
            1,
        )]
        .into(),
    };
    named_creature(
        "spm.lady_octopus_inspired_inventor",
        "8c5f360b-f9a0-46e0-9e8b-58e5b4b0389e",
        "Lady Octopus, Inspired Inventor",
        "{U}",
        true,
        &["Human", "Scientist", "Villain"],
        (0, 2),
        PrintedCharacteristics {
            abilities: vec![ingenuity(1), ingenuity(2)],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::MayCast(CastWindow {
                    predicate: CardPredicate::card_type(CardType::Artifact),
                    mana_value: Some(CastManaValue::TotalAtMost(
                        ObjectSelector::This.property(
                            ObjectProperty::Counters(CounterKind::Ingenuity),
                            Aggregate::Sum,
                        ),
                    )),
                    ..CastWindow::new(CastFrom::Hand).free()
                })],
                ..Default::default()
            }],
            text_box: "Whenever you draw your first or second card each turn, put an ingenuity counter on Lady Octopus.\n{T}: You may cast an artifact spell from your hand with mana value less than or equal to the number of ingenuity counters on Lady Octopus without paying its mana cost.".into(),
            ..Default::default()
        },
    )
}

fn the_death_of_gwen_stacy() -> CardDefinition {
    CardDefinition {
        key: "spm.the_death_of_gwen_stacy",
        scryfall_id: "690f1f31-f8c5-4336-9ec9-72ff761e3adc",
        printed: PrintedCharacteristics {
            name: "The Death of Gwen Stacy".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(
                    1,
                    vec![one_target(TargetSpec::creature(), |target| {
                        vec![Effect::destroy(target)]
                    })],
                ),
                Ability::chapter(
                    2,
                    vec![Effect::EachPlayerMay {
                        effects: vec![
                            Effect::Discard {
                                what: ObjectSelector::Players(PlayerSelector::Accepting),
                                count: 1.into(),
                            },
                            Effect::LoseLife {
                                player: PlayerSelector::Declining,
                                amount: 3.into(),
                            },
                        ],
                    }],
                ),
                Ability::chapter(
                    3,
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::up_to(2, TargetSpec::player()),
                        effects: vec![Effect::ForPlayer {
                            player: PlayerSelector::TargetClause(0),
                            effects: vec![Effect::exile(ObjectSelector::graveyard(
                                Actor::You,
                                CardPredicate::default(),
                            ))],
                        }],
                    }],
                ),
            ],
            text_box: "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after III.)\nI — Destroy target creature.\nII — Each player may discard a card. Each player who doesn't loses 3 life.\nIII — Exile any number of target players' graveyards.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn eddie_brock_venom_lethal_protector() -> CardDefinition {
    let fallen = TargetSpec::graveyard_card_you_own(CardPredicate {
        max_mana_value: Some(1),
        ..CardPredicate::creature()
    });
    let sacrificed_value =
        || ObjectSelector::Remembered.property(ObjectProperty::ManaValue, Aggregate::Sum);
    let mut drop_permanent = Effect::select_cards(
        ObjectSelector::Zone(ZoneType::Hand),
        CardPredicate::permanent(),
        0,
        1.into(),
        vec![Effect::move_to(
            ObjectSelector::Selected,
            ZoneType::Battlefield,
        )],
        Vec::new(),
    );
    if let Effect::SelectCards { max_mana_value, .. } = &mut drop_permanent {
        *max_mana_value = Some(Box::new(sacrificed_value()));
    }
    CardDefinition {
        key: "spm.eddie_brock_venom_lethal_protector",
        scryfall_id: "f3455651-e643-445e-9489-51e4e24fca4c",
        printed: PrintedCharacteristics {
            name: "Eddie Brock".into(),
            modal_back: true,
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Hero".into(), "Villain".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::one(fallen.clone()),
                effects: vec![Effect::put_onto_battlefield(
                    ObjectSelector::Targets(fallen),
                    false,
                )],
            }])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions::sorcery(),
                mana_cost: ManaCost::parse("{3}{B}{R}{G}"),
                effects: vec![Effect::transform_this()],
                ..Default::default()
            }],
            text_box: "When Eddie Brock enters, return target creature card with mana value 1 or less from your graveyard to the battlefield.\n{3}{B}{R}{G}: Transform Eddie Brock. Activate only as a sorcery.".into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Venom, Lethal Protector".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}{R}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Symbiote".into(), "Hero".into(), "Villain".into()],
            power: Some(5),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Menace, Keyword::Trample, Keyword::Haste]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![
                    Effect::may_sacrifice(CardPredicate::creature(), true),
                    Effect::if_you_do(vec![
                        Effect::Remember {
                            what: ObjectSelector::Moved,
                        },
                        Effect::draw_cards(sacrificed_value()),
                        drop_permanent,
                    ]),
                ]
                .into(),
            }],
            text_box: "Menace, trample, haste\nWhenever Venom attacks, you may sacrifice another creature. If you do, draw X cards, then you may put a permanent card with mana value X or less from your hand onto the battlefield, where X is the sacrificed creature's mana value.".into(),
            ..Default::default()
        })),
        ..Default::default()
    }
}

fn hydro_man_fluid_felon() -> CardDefinition {
    let until_your_next_turn = |modification| Effect::ApplyContinuous {
        affected: ObjectSelector::This,
        modification,
        duration: EffectDuration::UntilYourNextTurn,
    };
    named_creature(
        "spm.hydro_man_fluid_felon",
        "e53115a4-8959-40fa-b763-931504a1c5a2",
        "Hydro-Man, Fluid Felon",
        "{U}{U}",
        true,
        &["Elemental", "Villain"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::Casts {
                        owner: Default::default(),
                        who: Actor::You,
                        predicate: CardPredicate {
                            colors_any: vec![Color::Blue],
                            ..Default::default()
                        },
                        nth: None,
                        targets: managym_state::ability::SpellTargetFilter::Any,
                        cast_from: None,
                        cast_outside_hand: false,
                    },
                    intervening_if: Some(Condition::SourceMatches(CardPredicate::creature())),
                    program: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::pump(1, 1),
                    )]
                    .into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                    intervening_if: None,
                    program: vec![
                        Effect::untap(ObjectSelector::This),
                        until_your_next_turn(Modification::SetTypes {
                            types: vec![CardType::Land],
                            subtypes: vec![],
                        }),
                        until_your_next_turn(Modification::GrantActivated(Box::new(
                            ActivatedAbilityDefinition {
                                costs: vec![PaymentCost::source(How::Tapped)],
                                effects: vec![Effect::add_mana(Mana::parse("U"))],
                                ..Default::default()
                            },
                        ))),
                    ]
                    .into(),
                },
            ],
            text_box: "Whenever you cast a blue spell, if Hydro-Man is a creature, he gets +1/+1 until end of turn.\nAt the beginning of your end step, untap Hydro-Man. Until your next turn, he becomes a land and gains \"{T}: Add {U}.\" (He's not a creature during that time.)".into(),
            ..Default::default()
        },
    )
}

fn villainous_wrath() -> CardDefinition {
    CardDefinition {
        key: "spm.villainous_wrath",
        scryfall_id: "d78e36fd-5817-4c4a-8880-dabe6dd4ba81",
        printed: PrintedCharacteristics {
            name: "Villainous Wrath".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            targeting: vec![TargetRequirement::one(TargetSpec::opponent())],
            spell_effects: vec![
                Effect::LoseLife {
                    player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                    amount: ObjectSelector::each_controlled_by(
                        BoundController::TargetPlayer,
                        CardPredicate::creature(),
                    )
                    .count(),
                },
                Effect::destroy(ObjectSelector::each(ObjectClause::creature())),
            ],
            text_box: "Target opponent loses life equal to the number of creatures they control. Then destroy all creatures.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn venoms_hunger() -> CardDefinition {
    CardDefinition {
        key: "spm.venoms_hunger",
        scryfall_id: "01d276cd-e4ad-488f-8447-004aefad1ebb",
        printed: PrintedCharacteristics {
            name: "Venom's Hunger".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            statics: vec![CostModification::reduce(CostSubject::This, 2)
                .when(Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate::subtype("Villain")).count(),
                    1,
                ))
                .into()],
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            spell_effects: vec![
                Effect::destroy(ObjectSelector::Target(TargetSpec::creature())),
                Effect::gain_life(2),
            ],
            text_box: "This spell costs {2} less to cast if you control a Villain.\nDestroy target creature. You gain 2 life.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn romantic_rendezvous() -> CardDefinition {
    CardDefinition {
        key: "spm.romantic_rendezvous",
        scryfall_id: "38120361-153f-414e-8a45-f86bb2e35a17",
        printed: PrintedCharacteristics {
            name: "Romantic Rendezvous".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::discard(), Effect::draw_cards(2.into())],
            text_box: "Discard a card, then draw two cards.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn masked_meower() -> CardDefinition {
    named_creature(
        "spm.masked_meower",
        "6aa0dc1f-6c83-4ac9-b4f2-428e0e0bbf88",
        "Masked Meower",
        "{R}",
        false,
        &["Spider", "Cat", "Hero"],
        (1, 1),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Haste]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Discard, PaymentCost::source(How::Sacrificed)],
                effects: vec![Effect::draw_cards(1.into())],
                ..Default::default()
            }],
            text_box: "Haste\nDiscard a card, Sacrifice this creature: Draw a card.".into(),
            ..Default::default()
        },
    )
}

fn whoosh() -> CardDefinition {
    let target = || TargetSpec::permanent(CardPredicate::nonland());
    CardDefinition {
        key: "spm.whoosh",
        scryfall_id: "ccc05deb-ad8d-4fae-a7a4-2b2a118fc696",
        printed: PrintedCharacteristics {
            name: "Whoosh!".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Instant]),
            additional_costs: vec![AdditionalCost::kicker(ManaCost::parse("{1}{U}"))],
            targeting: vec![TargetRequirement::one(target())],
            spell_effects: vec![
                Effect::return_to_hand(ObjectSelector::Target(target())),
                Effect::If {
                    condition: Condition::Kicked,
                    then: vec![Effect::draw_cards(1.into())],
                    otherwise: vec![],
                },
            ],
            text_box: "Kicker {1}{U} (You may pay an additional {1}{U} as you cast this spell.)\nReturn target nonland permanent to its owner's hand. If this spell was kicked, draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn inner_demons_gangsters() -> CardDefinition {
    named_creature(
        "spm.inner_demons_gangsters",
        "f0252819-4eda-457d-9688-b08b83b1edc9",
        "Inner Demons Gangsters",
        "{3}{B}",
        false,
        &["Human", "Rogue", "Villain"],
        (3, 4),
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Discard],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![
                    Effect::until_end_of_turn(ObjectSelector::This, Modification::pump(1, 0)),
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Menace])),
                    ),
                ],
                ..Default::default()
            }],
            text_box: "Discard a card: This creature gets +1/+0 and gains menace until end of turn. Activate only as a sorcery. (It can't be blocked except by two or more creatures.)".into(),
            ..Default::default()
        },
    )
}

fn venom_evil_unleashed() -> CardDefinition {
    named_creature(
        "spm.venom_evil_unleashed",
        "ab3d51a4-40f0-4606-b5f9-2686c12fd54b",
        "Venom, Evil Unleashed",
        "{4}{B}",
        true,
        &["Symbiote", "Villain"],
        (4, 5),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{2}{B}"),
                restrictions: ActivationRestrictions::sorcery(),
                costs: vec![PaymentCost::source(How::Exiled)],
                effects: vec![one_target(TargetSpec::creature(), |target| {
                    vec![
                        Effect::put_counters(target.clone(), CounterKind::PlusOnePlusOne, 2),
                        Effect::until_end_of_turn(
                            target,
                            Modification::AddKeywords(Keywords::of(&[Keyword::Deathtouch])),
                        ),
                    ]
                })],
                ..Default::default()
            }],
            text_box: "Deathtouch\n{2}{B}, Exile this card from your graveyard: Put two +1/+1 counters on target creature. It gains deathtouch until end of turn. Activate only as a sorcery.".into(),
            ..Default::default()
        },
    )
}

fn risky_research() -> CardDefinition {
    CardDefinition {
        key: "spm.risky_research",
        scryfall_id: "1f8aa705-6177-42e9-95cb-e7f880c186e3",
        printed: PrintedCharacteristics {
            name: "Risky Research".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::surveil(2),
                Effect::draw_cards(2.into()),
                Effect::LoseLife {
                    player: PlayerSelector::You,
                    amount: EffectValue::Fixed(2),
                },
            ],
            text_box: "Surveil 2, then draw two cards. You lose 2 life.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn angry_rabble() -> CardDefinition {
    named_creature(
        "spm.angry_rabble",
        "938730fa-496f-4871-80ec-3e9843ecb219",
        "Angry Rabble",
        "{1}{R}",
        false,
        &["Human", "Citizen"],
        (2, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(
                    Actor::You,
                    CardPredicate { min_mana_value: Some(4), ..Default::default() },
                ),
                intervening_if: None,
                program: vec![Effect::DealDamageToPlayer {
                    player: PlayerSelector::EachOpponent,
                    amount: 1.into(),
                    by: None,
                }]
                .into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}{R}"),
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    2,
                )],
                ..Default::default()
            }],
            text_box: "Trample\nWhenever you cast a spell with mana value 4 or greater, this creature deals 1 damage to each opponent.\n{5}{R}: Put two +1/+1 counters on this creature. Activate only as a sorcery.".into(),
            ..Default::default()
        },
    )
}

fn tombstone_career_criminal() -> CardDefinition {
    let villain = TargetSpec::graveyard_card_you_own(CardPredicate::subtype("Villain"));
    named_creature(
        "spm.tombstone_career_criminal",
        "313189ef-fe6e-4511-9386-920a88a49a88",
        "Tombstone, Career Criminal",
        "{2}{B}",
        true,
        &["Human", "Villain"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![one_target(villain, |target| {
                vec![Effect::return_to_hand(target)]
            })])],
            statics: vec![CostModification::reduce(
                CostSubject::spells(CardPredicate::subtype("Villain")),
                1,
            )
            .into()],
            text_box: "When Tombstone enters, return target Villain card from your graveyard to your hand.\nVillain spells you cast cost {1} less to cast.".into(),
            ..Default::default()
        },
    )
}

fn alien_symbiosis() -> CardDefinition {
    CardDefinition {
        key: "spm.alien_symbiosis",
        scryfall_id: "b898ccb7-758e-4f11-95e0-b412721d8bf9",
        printed: PrintedCharacteristics {
            name: "Alien Symbiosis".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(TargetSpec::creature())],
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::Attached,
                    None,
                    vec![
                        Modification::pump(1, 1),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Menace])),
                        Modification::AddSubtypes(vec!["Symbiote".into()]),
                    ],
                ),
                StaticAbility::PlayPermission(Arc::new(StaticPlay::new(
                    PlayScope::ThisCard(ZoneType::Graveyard),
                    PlayTerms {
                        face: managym_state::permission::PlayFace::FrontOnly,
                        additional_costs: vec![PaymentCost::Discard],
                        ..PlayTerms::default()
                    },
                ))),
            ],
            text_box: "Enchant creature\nEnchanted creature gets +1/+1, has menace, and is a Symbiote in addition to its other types.\nYou may cast this card from your graveyard by discarding a card in addition to paying its other costs.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn morlun_devourer_of_spiders() -> CardDefinition {
    named_creature(
        "spm.morlun_devourer_of_spiders",
        "1beb2eb9-90b5-43ba-8b04-cfce7dcb744b",
        "Morlun, Devourer of Spiders",
        "{X}{B}{B}",
        true,
        &["Vampire", "Villain"],
        (2, 1),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Lifelink]),
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                on: EntryScope::This,
                kind: CounterKind::PlusOnePlusOne,
                count: EffectValue::X,
                condition: None,
            }],
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::one(TargetSpec::opponent()),
                effects: vec![Effect::DealDamageToPlayer {
                    player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                    amount: EffectValue::X,
                    by: None,
                }],
            }])],
            text_box: "Lifelink\nMorlun enters with X +1/+1 counters on him.\nWhen Morlun enters, he deals X damage to target opponent.".into(),
            ..Default::default()
        },
    )
}

fn scorpion_seething_striker() -> CardDefinition {
    named_creature(
        "spm.scorpion_seething_striker",
        "cf407e08-b27f-42ba-b824-75846a80e238",
        "Scorpion, Seething Striker",
        "{3}{B}",
        true,
        &["Scorpion", "Human", "Villain"],
        (3, 3),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: Some(Condition::this_turn_at_least(
                    PlayerSelector::EachPlayer,
                    managym_state::ability::TurnCount::CreaturesDied,
                    1,
                )),
                program: vec![one_target(TargetSpec::creature_you_control(), |target| {
                    vec![Effect::connive(target)]
                })]
                .into(),
            }],
            text_box: "Deathtouch\nAt the beginning of your end step, if a creature died this turn, target creature you control connives. (Draw a card, then discard a card. If you discarded a nonland card, put a +1/+1 counter on that creature.)".into(),
            ..Default::default()
        },
    )
}

fn heroes_hangout() -> CardDefinition {
    CardDefinition {
        key: "spm.heroes_hangout",
        scryfall_id: "4148d7e8-6371-468c-858b-35254995409a",
        printed: PrintedCharacteristics {
            name: "Heroes' Hangout".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::choose_one(vec![
                vec![
                    Effect::exile(ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(2)))),
                    Effect::select_cards(
                        ObjectSelector::Moved,
                        CardPredicate::default(),
                        1,
                        EffectValue::Fixed(1),
                        vec![Effect::GrantPlay {
                            what: ObjectSelector::Selected,
                            until: PlayDuration::ThroughYourNextTurn,
                            terms: Box::new(PlayTerms {
                                play_lands: true,
                                ..PlayTerms::default()
                            }),
                        }],
                        Vec::new(),
                    ),
                ],
                vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 1,
                        ..TargetRequirement::up_to(2, TargetSpec::creature())
                    },
                    effects: vec![
                        Effect::until_end_of_turn(
                            ObjectSelector::Targets(TargetSpec::creature()),
                            Modification::pump(1, 0),
                        ),
                        Effect::until_end_of_turn(
                            ObjectSelector::Targets(TargetSpec::creature()),
                            Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike])),
                        ),
                    ],
                }],
            ])],
            text_box: "Choose one —\n• Date Night — Exile the top two cards of your library. Choose one of them. Until the end of your next turn, you may play that card.\n• Patrol Night — One or two target creatures each get +1/+0 and gain first strike until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn hobgoblin_mantled_marauder() -> CardDefinition {
    named_creature(
        "spm.hobgoblin_mantled_marauder",
        "50716fe3-7a19-431e-8758-984fc48d714e",
        "Hobgoblin, Mantled Marauder",
        "{1}{R}",
        true,
        &["Goblin", "Human", "Villain"],
        (1, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Haste]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Discards {
                    who: Actor::You,
                    per: Per::Object,
                    card: TriggerSubject::any(CardPredicate::default()),
                },
                intervening_if: None,
                program: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(2, 0),
                )]
                .into(),
            }],
            text_box: "Flying, haste\nWhenever you discard a card, Hobgoblin gets +2/+0 until end of turn.".into(),
            ..Default::default()
        },
    )
}

fn molten_man_inferno_incarnate() -> CardDefinition {
    let mountains = || ObjectSelector::each_you_control(CardPredicate::subtype("Mountain"));
    named_creature(
        "spm.molten_man_inferno_incarnate",
        "f469d621-25d0-4d8e-909f-47dac0b9c5b0",
        "Molten Man, Inferno Incarnate",
        "{2}{R}",
        true,
        &["Elemental", "Villain"],
        (0, 0),
        PrintedCharacteristics {
            abilities: vec![
                Ability::enters(vec![Effect::search_library(
                    CardPredicate {
                        supertype: Some("basic".into()),
                        ..CardPredicate::subtype("Mountain")
                    },
                    1.into(),
                    vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                )]),
                Ability::Triggered {
                    condition: TriggerCondition::LeavesTheBattlefield {
                        subject: TriggerSubject::This,
                        to: None,
                    },
                    intervening_if: None,
                    program: vec![Effect::sacrifice(CardPredicate::land())].into(),
                },
            ],
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                None,
                vec![Modification::ModifyPt {
                    power: mountains().count(),
                    toughness: mountains().count(),
                }],
            )],
            text_box: "When Molten Man enters, search your library for a basic Mountain card, put it onto the battlefield tapped, then shuffle.\nMolten Man gets +1/+1 for each Mountain you control.\nWhen Molten Man leaves the battlefield, sacrifice a land.".into(),
            ..Default::default()
        },
    )
}

fn shocker_unshakable() -> CardDefinition {
    named_creature(
        "spm.shocker_unshakable",
        "8b2c0d9a-364a-4823-aa4c-fe473d4463f0",
        "Shocker, Unshakable",
        "{4}{R}{R}",
        true,
        &["Human", "Rogue", "Villain"],
        (5, 5),
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::YourTurn),
                vec![Modification::AddKeywords(Keywords::of(&[
                    Keyword::FirstStrike,
                ]))],
            )],
            abilities: vec![Ability::enters(vec![one_target(
                TargetSpec::creature(),
                |target| {
                    vec![
                        Effect::deal_damage(2, target),
                        Effect::DealDamageToPlayer {
                            player: PlayerSelector::TargetController,
                            amount: 2.into(),
                            by: None,
                        },
                    ]
                },
            )])],
            text_box: "During your turn, Shocker has first strike.\nVibro-Shock Gauntlets — When Shocker enters, he deals 2 damage to target creature and 2 damage to that creature's controller.".into(),
            ..Default::default()
        },
    )
}

fn spider_gwen_free_spirit() -> CardDefinition {
    named_creature(
        "spm.spider_gwen_free_spirit",
        "3bc04fa7-6265-4549-91f6-eebdcd67398a",
        "Spider-Gwen, Free Spirit",
        "{2}{R}",
        true,
        &["Spider", "Human", "Hero"],
        (2, 3),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::BecomesTapped {
                    subject: TriggerSubject::This,
                    toward: None,
                    per: Per::Object,
                    first_this_turn: false,
                },
                intervening_if: None,
                program: vec![Effect::may_discard(
                    1,
                    vec![Effect::draw_cards(1.into())],
                )]
                .into(),
            }],
            text_box: "Reach\nWhenever Spider-Gwen becomes tapped, you may discard a card. If you do, draw a card.".into(),
            ..Default::default()
        },
    )
}

fn stegron_the_dinosaur_man() -> CardDefinition {
    named_creature(
        "spm.stegron_the_dinosaur_man",
        "485ceacb-fa76-4517-8466-c3c6bf6bcd6e",
        "Stegron the Dinosaur Man",
        "{4}{R}",
        true,
        &["Dinosaur", "Villain"],
        (5, 4),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Hand,
                costs: vec![PaymentCost::source(How::Discarded)],
                mana_cost: ManaCost::parse("{1}{R}"),
                effects: vec![one_target(TargetSpec::creature_you_control(), |target| {
                    vec![
                        Effect::until_end_of_turn(target.clone(), Modification::pump(3, 1)),
                        Effect::until_end_of_turn(
                            target,
                            Modification::AddSubtypes(vec!["Dinosaur".into()]),
                        ),
                    ]
                })],
                ..Default::default()
            }],
            text_box: "Menace (This creature can't be blocked except by two or more creatures.)\nDinosaur Formula — {1}{R}, Discard this card: Until end of turn, target creature you control gets +3/+1 and becomes a Dinosaur in addition to its other types.".into(),
            ..Default::default()
        },
    )
}

fn spider_ham_peter_porker() -> CardDefinition {
    let animals = [
        "Spider", "Boar", "Bat", "Bear", "Bird", "Cat", "Dog", "Frog", "Jackal", "Lizard", "Mouse",
        "Otter", "Rabbit", "Raccoon", "Rat", "Squirrel", "Turtle", "Wolf",
    ];
    named_creature(
        "spm.spider_ham_peter_porker",
        "41f18f42-b86b-4a12-9f0d-76b761571195",
        "Spider-Ham, Peter Porker",
        "{1}{G}",
        true,
        &["Spider", "Boar", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::create_tokens("token.food", 1)])],
            statics: vec![StaticAbility::continuous(
                StaticScope::matching(
                    Whose::controlled_by(Actor::You),
                    CardPredicate {
                        subtypes_any: animals.iter().map(|s| s.to_string()).collect(),
                        ..CardPredicate::creature()
                    },
                    true,
                ),
                None,
                vec![Modification::pump(1, 1)],
            )],
            text_box: "When Spider-Ham enters, create a Food token. (It's an artifact with \"{2}, {T}, Sacrifice this token: You gain 3 life.\")\nAnimal May-Ham — Other Spiders, Boars, Bats, Bears, Birds, Cats, Dogs, Frogs, Jackals, Lizards, Mice, Otters, Rabbits, Raccoons, Rats, Squirrels, Turtles, and Wolves you control get +1/+1.".into(),
            ..Default::default()
        },
    )
}

fn spider_rex_daring_dino() -> CardDefinition {
    named_creature(
        "spm.spider_rex_daring_dino",
        "5b6e0bea-f126-4adb-8808-901950a77c7b",
        "Spider-Rex, Daring Dino",
        "{4}{G}{G}",
        true,
        &["Spider", "Dinosaur", "Hero"],
        (6, 6),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Trample]),
            statics: vec![StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse("{2}")))],
            text_box: "Reach, trample\nWard {2} (Whenever this creature becomes the target of a spell or ability an opponent controls, counter it unless that player pays {2}.)".into(),
            ..Default::default()
        },
    )
}

fn lizard_connors_curse() -> CardDefinition {
    named_creature(
        "spm.lizard_connors_curse",
        "6add5d2a-950e-4bee-9850-e68f5f6d6142",
        "Lizard, Connors's Curse",
        "{2}{G}{G}",
        true,
        &["Lizard", "Villain"],
        (5, 5),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    another: true,
                    ..TargetRequirement::up_to(1, TargetSpec::creature())
                },
                effects: [
                    Modification::LoseAllAbilities,
                    Modification::SetTypes {
                        types: vec![CardType::Creature],
                        subtypes: vec!["Lizard".into()],
                    },
                    Modification::SetColors(Colors::from_iter([Color::Green])),
                    Modification::SetBasePt {
                        power: Some(EffectValue::Fixed(4)),
                        toughness: Some(EffectValue::Fixed(4)),
                    },
                ]
                .into_iter()
                .map(|m| Effect::indefinitely(ObjectSelector::Target(TargetSpec::creature()), m))
                .collect(),
            }])],
            text_box: "Trample\nLizard Formula — When Lizard, Connors's Curse enters, up to one other target creature loses all abilities and becomes a green Lizard creature with base power and toughness 4/4.".into(),
            ..Default::default()
        },
    )
}

fn rhino_barreling_brute() -> CardDefinition {
    named_creature(
        "spm.rhino_barreling_brute",
        "4b8ac400-1e98-49fc-94be-00386d15f2ae",
        "Rhino, Barreling Brute",
        "{3}{R}{R}{G}{G}",
        true,
        &["Human", "Villain"],
        (6, 7),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance, Keyword::Trample, Keyword::Haste]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: Some(Condition::CastThisTurn(CardPredicate {
                    min_mana_value: Some(4),
                    ..CardPredicate::default()
                })),
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            text_box: "Vigilance, trample, haste\nWhenever Rhino attacks, if you've cast a spell with mana value 4 or greater this turn, draw a card.".into(),
            ..Default::default()
        },
    )
}

fn green_goblin_revenant() -> CardDefinition {
    named_creature(
        "spm.green_goblin_revenant",
        "218ef931-46f5-4a4d-9f26-898a1ff8f70f",
        "Green Goblin, Revenant",
        "{3}{B}{R}",
        true,
        &["Goblin", "Human", "Villain"],
        (3, 3),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Deathtouch]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![
                    Effect::discard(),
                    Effect::draw_cards(EffectValue::this_turn_count(
                        PlayerSelector::You,
                        TurnCount::CardsDiscarded,
                    )),
                ]
                .into(),
            }],
            text_box: "Flying, deathtouch\nWhenever Green Goblin attacks, discard a card. Then draw a card for each card you've discarded this turn.".into(),
            ..Default::default()
        },
    )
}

fn morbius_the_living_vampire() -> CardDefinition {
    named_creature(
        "spm.morbius_the_living_vampire",
        "b978d0e2-f5a7-4ade-befc-11b406e84477",
        "Morbius the Living Vampire",
        "{2}{U}{B}",
        true,
        &["Vampire", "Scientist", "Villain"],
        (3, 1),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance, Keyword::Lifelink]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{U}{B}"),
                costs: vec![PaymentCost::source(How::Exiled)],
                effects: vec![Effect::look_at_top(
                    3,
                    CardPredicate::default(),
                    1,
                    1,
                    Effect::move_to(ObjectSelector::Selected, ZoneType::Hand),
                    LibraryEnd::Bottom,
                )],
                ..Default::default()
            }],
            text_box: "Flying, vigilance, lifelink\n{U}{B}, Exile this card from your graveyard: Look at the top three cards of your library. Put one of them into your hand and the rest on the bottom of your library in any order.".into(),
            ..Default::default()
        },
    )
}

fn shriek_treblemaker() -> CardDefinition {
    named_creature(
        "spm.shriek_treblemaker",
        "01f1900e-b10f-47dd-8b3d-6913fa661186",
        "Shriek, Treblemaker",
        "{2}{B/R}",
        true,
        &["Mutant", "Villain"],
        (2, 3),
        PrintedCharacteristics {
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::FirstMain, Actor::You),
                    intervening_if: None,
                    program: vec![Effect::may_discard(
                        1,
                        vec![Effect::WhenYouDo {
                            x: None,
                            program: vec![Effect::until_end_of_turn(
                                ObjectSelector::Target(TargetSpec::creature()),
                                Modification::Restriction(Restriction::CantBlock),
                            )]
                            .into(),
                        }],
                    )]
                    .into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::matching(
                        Actor::Opponent,
                        CardPredicate::creature(),
                        false,
                    )),
                    intervening_if: None,
                    program: vec![Effect::DealDamageToPlayer {
                        by: None,
                        player: PlayerSelector::TriggeringController,
                        amount: 1.into(),
                    }]
                    .into(),
                },
            ],
            text_box: "At the beginning of your first main phase, you may discard a card. When you do, target creature can't block this turn.\nSonic Blast — Whenever a creature an opponent controls dies, Shriek deals 1 damage to that player.".into(),
            ..Default::default()
        },
    )
}

fn living_brain_mechanical_marvel() -> CardDefinition {
    let target = TargetSpec::permanent_you_control(CardPredicate {
        card_type: Some(CardType::Artifact),
        none_of: vec![CardPredicate::subtype("Equipment")],
        ..CardPredicate::default()
    });
    let mut card = named_creature(
        "spm.living_brain_mechanical_marvel",
        "26833b64-2e6d-4977-9a6e-6fe73c54d671",
        "Living Brain, Mechanical Marvel",
        "{4}",
        true,
        &["Robot", "Villain"],
        (3, 3),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![one_target(target, |target| {
                    vec![
                        Effect::until_end_of_turn(target.clone(), Modification::BecomeCreature),
                        Effect::until_end_of_turn(
                            target.clone(),
                            Modification::base_pt(Some(3), Some(3)),
                        ),
                        Effect::untap(target),
                    ]
                })]
                .into(),
            }],
            text_box: "At the beginning of combat on your turn, target non-Equipment artifact you control becomes an artifact creature with base power and toughness 3/3 until end of turn. Untap it.".into(),
            ..Default::default()
        },
    );
    card.printed.types = CardTypes::new([CardType::Artifact, CardType::Creature]);
    card
}

fn iron_spider_stark_upgrade() -> CardDefinition {
    let artifact_creature = CardPredicate {
        card_type: Some(CardType::Creature),
        card_types_any: vec![CardType::Artifact],
        ..CardPredicate::default()
    };
    let mut card = named_creature(
        "spm.iron_spider_stark_upgrade",
        "8da5f34e-7f40-406a-88d2-bb1e3ed25200",
        "Iron Spider, Stark Upgrade",
        "{3}",
        true,
        &["Spider", "Hero"],
        (2, 3),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::put_counters(
                        ObjectSelector::each_you_control(CardPredicate {
                            any_of: vec![artifact_creature, CardPredicate::subtype("Vehicle")],
                            ..CardPredicate::default()
                        }),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{2}"),
                    costs: vec![PaymentCost::RemoveCounters {
                        from: ObjectSelector::each_you_control(CardPredicate::card_type(
                            CardType::Artifact,
                        )),
                        kind: Some(CounterKind::PlusOnePlusOne),
                        count: 2,
                    }],
                    effects: vec![Effect::draw_cards(1.into())],
                    ..Default::default()
                },
            ],
            text_box: "Vigilance\n{T}: Put a +1/+1 counter on each artifact creature and/or Vehicle you control.\n{2}, Remove two +1/+1 counters from among artifacts you control: Draw a card.".into(),
            ..Default::default()
        },
    );
    card.printed.types = CardTypes::new([CardType::Artifact, CardType::Creature]);
    card
}

fn sandman_shifting_scoundrel() -> CardDefinition {
    let lands = || ObjectSelector::each_you_control(CardPredicate::land()).count();
    CardDefinition {
        key: "spm.sandman_shifting_scoundrel",
        scryfall_id: "609ac18c-ec58-4fa7-bbee-3912a69d0ec6",
        printed: PrintedCharacteristics {
            name: "Sandman, Shifting Scoundrel".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Sand".into(), "Elemental".into(), "Villain".into()],
            statics: vec![
                StaticAbility::cda(vec![Modification::SetBasePt {
                    power: Some(lands()),
                    toughness: Some(lands()),
                }]),
                StaticAbility::BlockRestriction(BlockRestriction::CantBeBlockedBy(
                    CardPredicate {
                        max_power: Some(2),
                        ..CardPredicate::default()
                    },
                )),
            ],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{3}{G}{G}"),
                effects: vec![one_target(
                    TargetSpec::graveyard_card_you_own(CardPredicate::land()),
                    |land| {
                        vec![
                            Effect::put_onto_battlefield(ObjectSelector::This, true),
                            Effect::put_onto_battlefield(land, true),
                        ]
                    },
                )],
                ..Default::default()
            }],
            text_box: "Sandman's power and toughness are each equal to the number of lands you control.\nSandman can't be blocked by creatures with power 2 or less.\n{3}{G}{G}: Return this card and target land card from your graveyard to the battlefield tapped.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn doctor_octopus_master_planner() -> CardDefinition {
    let hand = || EffectValue::Player {
        who: PlayerSelector::You,
        quantity: PlayerQuantity::CardsInHand,
    };
    named_creature(
        "spm.doctor_octopus_master_planner",
        "76e1d361-18a1-4dec-a203-f83bf0014e02",
        "Doctor Octopus, Master Planner",
        "{5}{U}{B}",
        true,
        &["Human", "Scientist", "Villain"],
        (4, 8),
        PrintedCharacteristics {
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::matching(
                        Whose::controlled_by(Actor::You),
                        CardPredicate::subtype("Villain"),
                        true,
                    ),
                    None,
                    vec![Modification::pump(2, 2)],
                ),
                StaticAbility::controller_has(Modification::MaxHandSize(MaxHandSize::Set(8))),
            ],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: Some(Condition::compare(hand(), CompareOp::Lt, 8)),
                program: vec![Effect::draw_cards(EffectValue::Arithmetic {
                    op: ArithmeticOp::Sub,
                    left: Box::new(8.into()),
                    right: Box::new(hand()),
                })]
                .into(),
            }],
            text_box: "Other Villains you control get +2/+2.\nYour maximum hand size is eight.\nAt the beginning of your end step, if you have fewer than eight cards in hand, draw cards equal to the difference.".into(),
            ..Default::default()
        },
    )
}

fn kraven_proud_predator() -> CardDefinition {
    let mut card = named_creature(
        "spm.kraven_proud_predator",
        "af7c63e1-eccc-40a2-ba14-ce0d2a6123fc",
        "Kraven, Proud Predator",
        "{1}{R}{G}",
        true,
        &["Human", "Warrior", "Villain"],
        (0, 4),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            statics: vec![StaticAbility::cda(vec![Modification::SetBasePt {
                power: Some(
                    ObjectSelector::each_you_control(CardPredicate::default())
                        .property(ObjectProperty::ManaValue, Aggregate::Max),
                ),
                toughness: None,
            }])],
            text_box: "Vigilance\nTop of the Food Chain \u{2014} Kraven's power is equal to the greatest mana value among permanents you control.".into(),
            ..Default::default()
        },
    );
    card.printed.power = None;
    card
}

fn the_spot_living_portal() -> CardDefinition {
    let permanent = TargetSpec::permanent(CardPredicate::nonland());
    let card = TargetSpec::graveyard_card(CardPredicate {
        card_types_any: vec![
            CardType::Artifact,
            CardType::Battle,
            CardType::Creature,
            CardType::Enchantment,
            CardType::Planeswalker,
        ],
        ..CardPredicate::default()
    });
    CardDefinition {
        key: "spm.the_spot_living_portal",
        scryfall_id: "09081740-1180-48ea-b50b-e016d9c3828a",
        printed: PrintedCharacteristics {
            name: "The Spot, Living Portal".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Scientist".into(), "Villain".into()],
            power: Some(4),
            toughness: Some(4),
            abilities: vec![
                Ability::enters(vec![
                    Effect::TargetClause {
                        requirement: TargetRequirement::up_to(1, permanent.clone()),
                        effects: vec![Effect::exile_linked(
                            ObjectSelector::Target(permanent),
                            LinkedExile::WithSource,
                        )],
                    },
                    Effect::TargetClause {
                        requirement: TargetRequirement::up_to(1, card.clone()),
                        effects: vec![Effect::exile_linked(
                            ObjectSelector::Target(card),
                            LinkedExile::WithSource,
                        )],
                    },
                ]),
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::This),
                    intervening_if: None,
                    program: vec![
                        Effect::put_in_library(ObjectSelector::This, LibraryEnd::Bottom),
                        Effect::If {
                            condition: Condition::Moved,
                            then: vec![Effect::return_to_hand(ObjectSelector::ExiledWithSource)],
                            otherwise: vec![],
                        },
                    ]
                    .into(),
                },
            ],
            text_box: "When The Spot enters, exile up to one target nonland permanent and up to one target nonland permanent card from a graveyard.\nWhen The Spot dies, put him on the bottom of his owner's library. If you do, return the exiled cards to their owners' hands.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn symbiote_spider_man() -> CardDefinition {
    let hit = || Ability::Triggered {
        condition: TriggerCondition::DealsCombatDamage {
            subject: TriggerSubject::This,
            to: Some(Actor::AnyPlayer),
            per: Per::Object,
        },
        intervening_if: None,
        program: vec![Effect::select_cards(
            ObjectSelector::LibraryTop(Box::new(EffectValue::TriggeringAmount)),
            CardPredicate::default(),
            1,
            EffectValue::Fixed(1),
            vec![
                Effect::move_to(ObjectSelector::Selected, ZoneType::Hand),
                Effect::move_to(ObjectSelector::Unselected, ZoneType::Graveyard),
            ],
            vec![Effect::move_to(
                ObjectSelector::Unselected,
                ZoneType::Graveyard,
            )],
        )]
        .into(),
    };
    CardDefinition {
        key: "spm.symbiote_spider_man",
        scryfall_id: "6a21c0ff-b51a-4946-9737-7872a7eef97b",
        printed: PrintedCharacteristics {
            name: "Symbiote Spider-Man".into(),
            mana_cost: Some(ManaCost::parse("{2}{U/B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Symbiote".into(), "Spider".into(), "Hero".into()],
            power: Some(2),
            toughness: Some(4),
            abilities: vec![hit()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{2}{U/B}"),
                restrictions: ActivationRestrictions::sorcery(),
                costs: vec![PaymentCost::source(How::Exiled)],
                effects: vec![one_target(TargetSpec::creature_you_control(), |target| {
                    vec![
                        Effect::put_counters(target.clone(), CounterKind::PlusOnePlusOne, 1),
                        Effect::indefinitely(
                            target,
                            Modification::GrantTriggered(Box::new(hit())),
                        ),
                    ]
                })],
                ..Default::default()
            }],
            text_box: "Whenever this creature deals combat damage to a player, look at that many cards from the top of your library. Put one of them into your hand and the rest into your graveyard.\nFind New Host \u{2014} {2}{U/B}, Exile this card from your graveyard: Put a +1/+1 counter on target creature you control. It gains this card's other abilities. Activate only as a sorcery.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn miles_morales() -> CardDefinition {
    let two = TargetSpec::creature();
    let ultimate = ObjectSelector::This;
    let spider_or_legendary = CardPredicate {
        any_of: vec![
            CardPredicate::subtype("Spider"),
            CardPredicate {
                supertype: Some("Legendary".into()),
                ..CardPredicate::creature()
            },
        ],
        ..CardPredicate::default()
    };
    CardDefinition {
        key: "spm.miles_morales",
        scryfall_id: "9f8b4d9b-208a-4673-a617-5e3edd069c33",
        printed: PrintedCharacteristics {
            name: "Miles Morales".into(),
            modal_back: true,
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Citizen".into(), "Hero".into()],
            power: Some(1),
            toughness: Some(2),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(2, two.clone()),
                effects: vec![Effect::put_counters(
                    ObjectSelector::Targets(two),
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            }])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions::sorcery(),
                mana_cost: ManaCost::parse("{3}{R}{G}{W}"),
                effects: vec![Effect::transform_this()],
                ..Default::default()
            }],
            text_box: "When Miles Morales enters, put a +1/+1 counter on each of up to two target creatures.\n{3}{R}{G}{W}: Transform Miles Morales. Activate only as a sorcery.".into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Ultimate Spider-Man".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{G}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Spider".into(), "Human".into(), "Hero".into()],
            power: Some(4),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::FirstStrike, Keyword::Haste]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                effects: vec![
                    Effect::put_counters(ultimate.clone(), CounterKind::PlusOnePlusOne, 1),
                    Effect::until_end_of_turn(
                        ultimate.clone(),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
                    ),
                    Effect::until_end_of_turn(ultimate, Modification::SetColors(Colors::new())),
                ],
                ..Default::default()
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(
                    TriggerSubject::you_control(CardPredicate::creature()),
                    Per::Batch,
                ),
                intervening_if: None,
                program: vec![Effect::double_counters(ObjectSelector::each_you_control(
                    spider_or_legendary,
                ))]
                .into(),
            }],
            text_box: "First strike, haste\nCamouflage \u{2014} {2}: Put a +1/+1 counter on Ultimate Spider-Man. He gains hexproof and becomes colorless until end of turn.\nWhenever you attack, double the number of each kind of counter on each Spider and legendary creature you control.".into(),
            ..Default::default()
        })),
    }
}

fn kravens_last_hunt() -> CardDefinition {
    CardDefinition {
        key: "spm.kravens_last_hunt",
        scryfall_id: "d0c18ffe-a2b9-40df-a6b4-a9381e6dc467",
        printed: PrintedCharacteristics {
            name: "Kraven's Last Hunt".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(
                    1,
                    vec![
                        Effect::MillCards {
                            count: 5.into(),
                            target: None,
                            player: None,
                        },
                        // "When you do" needs at least one card actually milled.
                        Effect::If {
                            condition: Condition::CardsThisWayMatch(CardPredicate::default()),
                            then: vec![Effect::WhenYouDo {
                                x: None,
                                program: vec![Effect::deal_damage(
                                    ObjectSelector::graveyard(
                                        Actor::You,
                                        CardPredicate::creature(),
                                    )
                                    .property(ObjectProperty::Power, Aggregate::Max)
                                    .non_negative(),
                                    ObjectSelector::Target(TargetSpec::creature()),
                                )]
                                .into(),
                            }],
                            otherwise: Vec::new(),
                        },
                    ],
                ),
                Ability::chapter(
                    2,
                    vec![one_target(TargetSpec::creature_you_control(), |target| {
                        vec![Effect::until_end_of_turn(target, Modification::pump(2, 2))]
                    })],
                ),
                Ability::chapter(
                    3,
                    vec![one_target(
                        TargetSpec::graveyard_card_you_own(CardPredicate::creature()),
                        |card| vec![Effect::return_to_hand(card)],
                    )],
                ),
            ],
            text_box: "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after III.)\nI — Mill five cards. When you do, this Saga deals damage equal to the greatest power among creature cards in your graveyard to target creature.\nII — Target creature you control gets +2/+2 until end of turn.\nIII — Return target creature card from your graveyard to your hand.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spell(
    key: &'static str,
    id: &'static str,
    name: &str,
    cost: &str,
    card_type: CardType,
    printed: PrintedCharacteristics,
) -> CardDefinition {
    CardDefinition {
        key,
        scryfall_id: id,
        printed: PrintedCharacteristics {
            name: name.into(),
            mana_cost: Some(ManaCost::parse(cost)),
            types: CardTypes::new([card_type]),
            ..printed
        },
        ..Default::default()
    }
}

fn wisecrack() -> CardDefinition {
    let attacking = CardPredicate {
        attacking: true,
        ..CardPredicate::creature()
    };
    spell(
        "spm.wisecrack",
        "8f452dac-bf22-4010-8a10-3c1cfa7d4df6",
        "Wisecrack",
        "{2}{R}",
        CardType::Instant,
        PrintedCharacteristics {
            spell_effects: vec![one_target(TargetSpec::creature(), |target| {
                vec![
                    Effect::DealDamage {
                        amount: target
                            .clone()
                            .property(ObjectProperty::Power, Aggregate::Sum)
                            .non_negative(),
                        what: target.clone(),
                        by: Some(target),
                    },
                    Effect::If {
                        condition: Condition::target_matches(attacking),
                        then: vec![Effect::DealDamageToPlayer {
                            player: PlayerSelector::TargetController,
                            amount: 2.into(),
                            by: None,
                        }],
                        otherwise: vec![],
                    },
                ]
            })],
            text_box: "Target creature deals damage equal to its power to itself. If that creature is attacking, Wisecrack deals 2 damage to that creature's controller.".into(),
            ..Default::default()
        },
    )
}

fn damage_control_crew() -> CardDefinition {
    let card = || {
        TargetSpec::graveyard_card_you_own(CardPredicate {
            min_mana_value: Some(4),
            ..Default::default()
        })
    };
    let junk = || {
        TargetSpec::permanent(CardPredicate {
            card_types_any: vec![CardType::Artifact, CardType::Enchantment],
            ..Default::default()
        })
    };
    named_creature(
        "spm.damage_control_crew",
        "ad2cab87-691d-44fe-ab2f-33760b1feb0f",
        "Damage Control Crew",
        "{3}{G}",
        false,
        &["Human", "Citizen"],
        (3, 3),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(TriggerProgram::Modes(Modes {
                modes: vec![
                    vec![Effect::return_to_hand(ObjectSelector::Target(card()))],
                    vec![Effect::exile(ObjectSelector::Target(junk()))],
                ],
                ..Default::default()
            }))],
            text_box: "When this creature enters, choose one —\n• Repair — Return target card with mana value 4 or greater from your graveyard to your hand.\n• Impound — Exile target artifact or enchantment.".into(),
            ..Default::default()
        },
    )
}

fn grow_extra_arms() -> CardDefinition {
    spell(
        "spm.grow_extra_arms",
        "63fab399-00db-4398-922e-c3ca3356731a",
        "Grow Extra Arms",
        "{1}{G}",
        CardType::Instant,
        PrintedCharacteristics {
            statics: vec![CostModification::reduce(CostSubject::This, 1)
                .if_targets(CostTarget::Matching {
                    predicate: CardPredicate::subtype("Spider"),
                    per_counter: None,
                })
                .into()],
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            spell_effects: vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                Modification::pump(4, 4),
            )],
            text_box: "This spell costs {1} less to cast if it targets a Spider.\nTarget creature gets +4/+4 until end of turn.".into(),
            ..Default::default()
        },
    )
}

fn kapow() -> CardDefinition {
    spell(
        "spm.kapow",
        "cec575f6-43c9-41c6-a996-bb806bf82185",
        "Kapow!",
        "{2}{G}",
        CardType::Sorcery,
        PrintedCharacteristics {
            spell_effects: vec![
                one_target(TargetSpec::creature_you_control(), |target| {
                    vec![Effect::put_counters(target, CounterKind::PlusOnePlusOne, 1)]
                }),
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature_opponent_controls()),
                    effects: vec![Effect::fight_last_target()],
                },
            ],
            text_box: "Put a +1/+1 counter on target creature you control. It fights target creature an opponent controls. (Each deals damage equal to its power to the other.)".into(),
            ..Default::default()
        },
    )
}

fn kravens_cats() -> CardDefinition {
    named_creature(
        "spm.kravens_cats",
        "86c415d8-1d2d-4339-955b-0f2aebeb3c95",
        "Kraven's Cats",
        "{1}{G}",
        false,
        &["Cat", "Villain"],
        (2, 2),
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{G}"),
                restrictions: ActivationRestrictions::once_each_turn(),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(2, 2),
                )],
                ..Default::default()
            }],
            text_box:
                "{2}{G}: This creature gets +2/+2 until end of turn. Activate only once each turn."
                    .into(),
            ..Default::default()
        },
    )
}

fn lurking_lizards() -> CardDefinition {
    named_creature(
        "spm.lurking_lizards",
        "58b5b49c-ddd6-4d1b-9b61-6e02d8fc55ad",
        "Lurking Lizards",
        "{1}{G}",
        false,
        &["Lizard", "Villain"],
        (1, 3),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Casts {
                    owner: Default::default(),
                    who: Actor::You,
                    predicate: CardPredicate { min_mana_value: Some(4), ..Default::default() },
                    nth: None,
                    targets: managym_state::ability::SpellTargetFilter::Any,
                    cast_from: None, cast_outside_hand: false,
                },
                intervening_if: None,
                program: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )]
                .into(),
            }],
            text_box: "Trample\nWhenever you cast a spell with mana value 4 or greater, put a +1/+1 counter on this creature.".into(),
            ..Default::default()
        },
    )
}

fn pictures_of_spider_man() -> CardDefinition {
    spell(
        "spm.pictures_of_spider_man",
        "e1ec41d4-0180-42f7-9c54-f3c39b4ffb8d",
        "Pictures of Spider-Man",
        "{2}{G}",
        CardType::Artifact,
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::look_at_top(
                5,
                CardPredicate::creature(),
                0,
                2,
                Effect::move_to(ObjectSelector::Selected, ZoneType::Hand),
                LibraryEnd::BottomRandom,
            )])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                ],
                mana_cost: ManaCost::parse("{1}"),
                effects: vec![Effect::create_tokens("token.treasure", 1)],
                ..Default::default()
            }],
            text_box: "When this artifact enters, look at the top five cards of your library. You may reveal up to two creature cards from among them and put them into your hand. Put the rest on the bottom of your library in a random order.\n{1}, {T}, Sacrifice this artifact: Create a Treasure token. (It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")".into(),
            ..Default::default()
        },
    )
}

fn professional_wrestler() -> CardDefinition {
    named_creature(
        "spm.professional_wrestler",
        "8a5381e7-ddda-47e7-886d-812250ffb745",
        "Professional Wrestler",
        "{3}{G}",
        false,
        &["Human", "Warrior", "Performer"],
        (4, 4),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::create_tokens("token.treasure", 1)])],
            statics: vec![StaticAbility::restriction(
                StaticScope::This,
                Restriction::CantBeBlockedByMoreThanOne,
            )],
            text_box: "When this creature enters, create a Treasure token. (It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")\nThis creature can't be blocked by more than one creature.".into(),
            ..Default::default()
        },
    )
}

fn radioactive_spider() -> CardDefinition {
    named_creature(
        "spm.radioactive_spider",
        "f2d267f5-7f12-45f8-8fcb-e0ba3fbdeddc",
        "Radioactive Spider",
        "{G}",
        false,
        &["Spider"],
        (1, 1),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Deathtouch]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Sacrificed)],
                mana_cost: ManaCost::parse("{2}"),
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::search_library(
                    CardPredicate {
                        subtype: Some("Spider".into()),
                        subtypes_any: vec!["Hero".into()],
                        ..Default::default()
                    },
                    1.into(),
                    vec![Effect::move_to(ObjectSelector::Selected, ZoneType::Hand)],
                )],
                ..Default::default()
            }],
            text_box: "Reach, deathtouch\nFateful Bite — {2}, Sacrifice this creature: Search your library for a Spider Hero card, reveal it, put it into your hand, then shuffle. Activate only as a sorcery.".into(),
            ..Default::default()
        },
    )
}

fn scout_the_city() -> CardDefinition {
    let flier = TargetSpec::permanent(CardPredicate {
        keyword: Some(Keyword::Flying),
        ..CardPredicate::creature()
    });
    spell(
        "spm.scout_the_city",
        "90b9504d-d23d-402f-8b16-1964ebd8f6b9",
        "Scout the City",
        "{1}{G}",
        CardType::Sorcery,
        PrintedCharacteristics {
            spell_effects: vec![Effect::choose_one(vec![
                vec![
                    Effect::MillCards {
                        count: 3.into(),
                        target: None,
                        player: None,
                    },
                    Effect::select_cards(
                        ObjectSelector::CardsThisWay,
                        CardPredicate::permanent(),
                        0,
                        1.into(),
                        vec![Effect::return_to_hand(ObjectSelector::Selected)],
                        vec![],
                    ),
                    Effect::gain_life(3),
                ],
                vec![one_target(flier, |target| vec![Effect::destroy(target)])],
            ])],
            text_box: "Choose one —\n• Look Around — Mill three cards. You may put a permanent card from among them into your hand. You gain 3 life. (To mill three cards, put the top three cards of your library into your graveyard.)\n• Bring Down — Destroy target creature with flying.".into(),
            ..Default::default()
        },
    )
}

fn strength_of_will() -> CardDefinition {
    spell(
        "spm.strength_of_will",
        "68f985c7-7765-46c3-ad31-edae3abb9fbf",
        "Strength of Will",
        "{1}{G}",
        CardType::Instant,
        PrintedCharacteristics {
            spell_effects: vec![one_target(TargetSpec::creature_you_control(), |target| {
                vec![
                    Effect::until_end_of_turn(
                        target.clone(),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
                    ),
                    Effect::until_end_of_turn(
                        target,
                        Modification::GrantTriggered(Box::new(Ability::Triggered {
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
                        })),
                    ),
                ]
            })],
            text_box: "Until end of turn, target creature you control gains indestructible and \"Whenever this creature is dealt damage, put that many +1/+1 counters on it.\"".into(),
            ..Default::default()
        },
    )
}

fn terrific_team_up() -> CardDefinition {
    spell(
        "spm.terrific_team_up",
        "f3c587b0-66b9-46bf-90ee-a6163c006c9e",
        "Terrific Team-Up",
        "{3}{G}",
        CardType::Instant,
        PrintedCharacteristics {
            statics: vec![CostModification::reduce(CostSubject::This, 2)
                .when(Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate {
                        min_mana_value: Some(4),
                        ..CardPredicate::permanent()
                    })
                    .count(),
                    1,
                ))
                .into()],
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 1,
                        max: 2,
                        ..TargetRequirement::one(TargetSpec::creature_you_control())
                    },
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::Targets(TargetSpec::creature_you_control()),
                        Modification::pump(1, 0),
                    )],
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature_opponent_controls()),
                    effects: vec![Effect::DealDamage {
                        amount: ObjectSelector::Affected
                            .property(ObjectProperty::Power, Aggregate::Sum)
                            .non_negative(),
                        what: ObjectSelector::ClauseTarget(1),
                        by: Some(ObjectSelector::ClauseTarget(0)),
                    }],
                },
            ],
            text_box: "This spell costs {2} less to cast if you control a permanent with mana value 4 or greater.\nOne or two target creatures you control each get +1/+0 until end of turn. They each deal damage equal to their power to target creature an opponent controls.".into(),
            ..Default::default()
        },
    )
}

fn spider_punk() -> CardDefinition {
    CardDefinition {
        key: "spm.spider_punk",
        scryfall_id: "0bd41879-fcd4-4211-9b98-47e7cdba5399",
        printed: PrintedCharacteristics {
            name: "Spider-Punk".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Spider".into(), "Human".into(), "Hero".into()],
            power: Some(2),
            toughness: Some(1),
            replacement_effects: vec![
                ReplacementEffect::Riot {
                    on: EntryScope::This,
                },
                ReplacementEffect::Riot {
                    on: EntryScope::matching(
                        Whose::controlled_by(Actor::You),
                        CardPredicate::subtype("Spider"),
                    ),
                },
            ],
            statics: vec![
                StaticAbility::PlayerHas {
                    who: Actor::You,
                    modification: Box::new(Modification::NothingCanBeCountered),
                    condition: None,
                },
                StaticAbility::PlayerHas {
                    who: Actor::You,
                    modification: Box::new(Modification::DamageCantBePrevented),
                    condition: None,
                },
            ],
            text_box: "Riot (This creature enters with your choice of a +1/+1 counter or haste.)\nOther Spiders you control have riot.\nSpells and abilities can't be countered.\nDamage can't be prevented.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn j_jonah_jameson() -> CardDefinition {
    let creature = TargetSpec::creature();
    CardDefinition {
        key: "spm.j_jonah_jameson",
        scryfall_id: "9ee905d6-b647-4eb1-a8d9-89add9bafc31",
        printed: PrintedCharacteristics {
            name: "J. Jonah Jameson".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Citizen".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![
                Ability::when_enters(
                    TriggerSubject::This,
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::up_to(1, creature.clone()),
                        effects: vec![Effect::Suspect {
                            what: ObjectSelector::Target(creature),
                        }],
                    }],
                ),
                Ability::Triggered {
                    condition: TriggerCondition::Attacks {
                        subject: TriggerSubject::you_control(CardPredicate {
                            keyword: Some(Keyword::Menace),
                            ..CardPredicate::creature()
                        }),
                        per: Per::Object,
                        attackers: AttackSize::Any,
                        attacked: Actor::AnyPlayer,
                        attacked_kind: Default::default(),
                        nth: None,
                    },
                    intervening_if: None,
                    program: vec![Effect::create_tokens("token.treasure", 1)].into(),
                },
            ],
            text_box: "When J. Jonah Jameson enters, suspect up to one target creature. (A suspected creature has menace and can't block.)\nWhenever a creature you control with menace attacks, create a Treasure token.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mister_negative() -> CardDefinition {
    let opponent = TargetSpec::opponent();
    CardDefinition {
        key: "spm.mister_negative",
        scryfall_id: "2c9cb13d-55ff-4e26-aa49-755f8bcebc11",
        printed: PrintedCharacteristics {
            name: "Mister Negative".into(),
            mana_cost: Some(ManaCost::parse("{5}{W}{B}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Villain".into()],
            power: Some(5),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Vigilance, Keyword::Lifelink]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(opponent.clone()),
                    effects: vec![Effect::OptionalPayment {
                        cost: PaymentCost::Mana(ManaCost::default()),
                        if_paid: vec![
                            Effect::ExchangeLifeTotals {
                                with: PlayerSelector::Target(Box::new(opponent)),
                            },
                            Effect::draw_cards(EffectValue::LifeLostThisWay),
                        ],
                        if_declined: Vec::new(),
                    }],
                }],
            )],
            text_box: "Vigilance, lifelink\nDarkforce Inversion — When Mister Negative enters, you may exchange life totals with target opponent. If you lost life this way, draw that many cards.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn arachne_psionic_weaver() -> CardDefinition {
    web_slinging_creature(
        "spm.arachne_psionic_weaver",
        "7c1f871a-bd85-402e-b474-1deb64c18a52",
        "Arachne, Psionic Weaver",
        "{2}{W}",
        "{W}",
        &["Spider", "Human", "Hero"],
        (3, 3),
        PrintedCharacteristics {
            replacement_effects: vec![ReplacementEffect::AsEntersChoose {
                kind: EntryChoiceKind::NoncreatureCardType,
                look_at_opponent_hand: true,
            }],
            statics: vec![CostModification::increase(
                CostSubject::spells(
                    CardPredicate::default().with_source(SourceRelation::ChosenCardType),
                ),
                ManaCost::parse("{1}"),
            )
            .who(Actor::AnyPlayer)
            .into()],
            text_box: "As Arachne enters, look at an opponent's hand, then choose a card type other than creature.\nSpells of the chosen type cost {1} more to cast.".into(),
            ..Default::default()
        },
    )
}

fn multiversal_passage() -> CardDefinition {
    CardDefinition {
        key: "spm.multiversal_passage",
        scryfall_id: "f5fb426a-5618-4dd4-9c51-0cc847be8c1d",
        printed: PrintedCharacteristics {
            name: "Multiversal Passage".into(),
            types: CardTypes::new([CardType::Land]),
            replacement_effects: vec![
                ReplacementEffect::AsEntersChoose {
                    kind: EntryChoiceKind::BasicLandType,
                    look_at_opponent_hand: false,
                },
                ReplacementEffect::EntersTappedUnless(EntryUnless::Pay(PaymentCost::Life(2))),
            ],
            statics: vec![StaticAbility::HasChosenBasicLandType],
            text_box: "As this land enters, choose a basic land type. Then you may pay 2 life. If you don't, it enters tapped.\nThis land is the chosen type.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn superior_spider_man() -> CardDefinition {
    CardDefinition {
        key: "spm.superior_spider_man",
        scryfall_id: "ad4adc3e-ec41-4406-8ff2-59ba8067cf4e",
        printed: PrintedCharacteristics {
            name: "Superior Spider-Man".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Spider".into(), "Human".into(), "Hero".into()],
            power: Some(4),
            toughness: Some(4),
            replacement_effects: vec![ReplacementEffect::EntersAsCopy {
                on: EntryCopyScope::This(ObjectClause::new(
                    managym_state::zone::ZoneSet::single(ZoneType::Graveyard),
                    CardPredicate::creature(),
                )),
                exceptions: vec![
                    CopyException::SetName("Superior Spider-Man".into()),
                    CopyException::SetBasePt {
                        power: Some(4),
                        toughness: Some(4),
                    },
                    CopyException::AddSubtypes(vec![
                        "Spider".into(),
                        "Human".into(),
                        "Hero".into(),
                    ]),
                ],
                additional_counters: None,
                then: vec![Effect::exile(ObjectSelector::Triggering)],
            }],
            text_box: "Mind Swap — You may have Superior Spider-Man enter as a copy of any creature card in a graveyard, except his name is Superior Spider-Man and he's a 4/4 Spider Human Hero in addition to his other types. When you do, exile that card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gwenom_remorseless() -> CardDefinition {
    CardDefinition {
        key: "spm.gwenom_remorseless",
        scryfall_id: "46b6cc5d-7a37-4e8b-a1a5-9a573056610c",
        printed: PrintedCharacteristics {
            name: "Gwenom, Remorseless".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}{B}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Symbiote".into(), "Spider".into(), "Hero".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Deathtouch, Keyword::Lifelink]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![
                    Effect::until_end_of_turn(
                        ObjectSelector::You,
                        Modification::GrantStatic(Box::new(StaticAbility::LookAtLibraryTop)),
                    ),
                    Effect::until_end_of_turn(
                        ObjectSelector::You,
                        Modification::GrantStatic(Box::new(StaticAbility::PlayPermission(Arc::new(
                            StaticPlay::new(
                                PlayScope::LibraryTop { owner: Actor::You },
                                PlayTerms {
                                    play_lands: true,
                                    cost: PlayCost::PayLifeManaValue,
                                    ..PlayTerms::default()
                                },
                            ),
                        )))),
                    ),
                ]
                .into(),
            }],
            text_box: "Deathtouch, lifelink\nWhenever Gwenom attacks, until end of turn, you may look at the top card of your library any time and you may play cards from the top of your library. If you cast a spell this way, pay life equal to its mana value rather than pay its mana cost.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn black_cat_cunning_thief() -> CardDefinition {
    let rest = Effect::put_in_library(ObjectSelector::Unselected, LibraryEnd::BottomRandom);
    let mut take = Effect::exile_face_down_to_look_at(
        ObjectSelector::Selected,
        managym_state::ability::ExileViewer::SourceController,
    );
    take.push(Effect::GrantPlay {
        what: ObjectSelector::Moved,
        until: PlayDuration::WhileInZone,
        terms: Box::new(PlayTerms {
            play_lands: true,
            spending: Some(managym_state::mana::ManaSpending::AnyType),
            ..PlayTerms::default()
        }),
    });
    take.push(rest.clone());
    let target = TargetSpec::opponent();
    creature_card(
        "spm.black_cat_cunning_thief",
        "0ed36ada-22c8-4e40-86c5-c116a0bee1c2",
        PrintedCharacteristics {
            name: "Black Cat, Cunning Thief".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}{B}")),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Rogue".into(), "Villain".into()],
            power: Some(2),
            toughness: Some(3),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::one(target.clone()),
                effects: vec![Effect::select_cards(
                    ObjectSelector::LibraryTopOf {
                        player: PlayerSelector::Target(Box::new(target)),
                        count: Box::new(9.into()),
                    },
                    CardPredicate::default(),
                    2,
                    2.into(),
                    take,
                    vec![rest],
                )],
            }])],
            text_box: "When Black Cat enters, look at the top nine cards of target opponent's library, exile two of them face down, then put the rest on the bottom of their library in a random order. You may play the exiled cards for as long as they remain exiled. Mana of any type can be spent to cast spells this way.".into(),
            ..Default::default()
        },
    )
}

fn superior_foes_of_spider_man() -> CardDefinition {
    CardDefinition {
        key: "spm.superior_foes_of_spider_man",
        scryfall_id: "28e7bf86-5791-4412-8184-fa63fb292be4",
        printed: PrintedCharacteristics {
            name: "Superior Foes of Spider-Man".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Rogue".into(), "Villain".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(
                    Actor::You,
                    CardPredicate { min_mana_value: Some(4), ..Default::default() },
                ),
                intervening_if: None,
                program: vec![Effect::choose_one(vec![
                    Effect::exile_top_to_play(1, PlayDuration::UntilAnotherExiledWithSource),
                    vec![],
                ])]
                .into(),
            }],
            text_box: "Trample\nWhenever you cast a spell with mana value 4 or greater, you may exile the top card of your library. If you do, you may play that card until you exile another card with this creature.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn jackal_genius_geneticist() -> CardDefinition {
    CardDefinition {
        key: "spm.jackal_genius_geneticist",
        scryfall_id: "c0ab07d6-b7c3-4129-9aef-cfdcfabec4b2",
        printed: PrintedCharacteristics {
            name: "Jackal, Genius Geneticist".into(),
            mana_cost: Some(ManaCost::parse("{G}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Scientist".into(), "Villain".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(
                    Actor::You,
                    CardPredicate::creature().with_source(SourceRelation::ManaValueEqualsSourcePower),
                ),
                intervening_if: None,
                program: vec![
                    Effect::CopySpell {
                        what: ObjectSelector::Triggering,
                        exceptions: vec![CopyException::Nonlegendary],
                        targets: CopyTargets::MayChooseNew,
                    },
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                ]
                .into(),
            }],
            text_box: "Trample\nWhenever you cast a creature spell with mana value equal to Jackal's power, copy that spell, except the copy isn't legendary. Then put a +1/+1 counter on Jackal. (The copy becomes a token.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spinneret_and_spiderling() -> CardDefinition {
    CardDefinition {
        key: "spm.spinneret_and_spiderling",
        scryfall_id: "a27834b7-e763-48ac-845e-ed49f2fa6c6d",
        printed: PrintedCharacteristics {
            name: "Spinneret and Spiderling".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Spider".into(), "Human".into(), "Hero".into()],
            power: Some(1),
            toughness: Some(2),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::Attacks {
                        subject: TriggerSubject::you_control(CardPredicate::subtype("Spider")),
                        per: Per::Batch,
                        attackers: AttackSize::MatchingAtLeast(2),
                        attacked: Actor::AnyPlayer,
                        attacked_kind: Default::default(),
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
                Ability::Triggered {
                    condition: TriggerCondition::DealsDamage {
                        kind: DamageKind::Any,
                        source: TriggerSubject::This,
                        to: DamageRecipientFilter::Any,
                        per: Per::Object,
                        min_amount: Some(4),
                    },
                    intervening_if: None,
                    program: vec![
                        Effect::exile(ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(1)))),
                        Effect::GrantPlay {
                            what: ObjectSelector::Moved,
                            until: PlayDuration::ThroughYourNextTurn,
                            terms: Box::new(PlayTerms {
                                play_lands: true,
                                ..PlayTerms::default()
                            }),
                        },
                    ]
                    .into(),
                },
            ],
            text_box: "Whenever you attack with two or more Spiders, put a +1/+1 counter on Spinneret and Spiderling.\nWhenever Spinneret and Spiderling deals 4 or more damage, exile the top card of your library. Until the end of your next turn, you may play that card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn kraven_the_hunter() -> CardDefinition {
    CardDefinition {
        key: "spm.kraven_the_hunter",
        scryfall_id: "afdab464-3674-449b-be01-1cbd21fced23",
        printed: PrintedCharacteristics {
            name: "Kraven the Hunter".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Warrior".into(), "Villain".into()],
            power: Some(4),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::GreatestPower(Box::new(
                    TriggerSubject::matching(Actor::Opponent, CardPredicate::creature(), false),
                ))),
                intervening_if: None,
                program: vec![
                    Effect::draw_cards(1.into()),
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                ]
                .into(),
            }],
            text_box: "Trample\nWhenever a creature an opponent controls with the greatest power among creatures that player controls dies, draw a card and put a +1/+1 counter on Kraven the Hunter.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spider_verse() -> CardDefinition {
    let copy = |exceptions| Effect::CopySpell {
        what: ObjectSelector::Triggering,
        exceptions,
        targets: CopyTargets::MayChooseNew,
    };
    CardDefinition {
        key: "spm.spider_verse",
        scryfall_id: "f8779eb2-1210-430d-8d42-3077053441ee",
        printed: PrintedCharacteristics {
            name: "Spider-Verse".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            statics: vec![StaticAbility::continuous(
                StaticScope::you_control(CardPredicate::subtype("Spider")),
                None,
                vec![Modification::StateBasedActionDoesntApply(
                    managym_state::card::StateBasedAction::LegendRule,
                )],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Casts {
                    who: Actor::You,
                    predicate: CardPredicate::default(),
                    nth: None,
                    targets: managym_state::ability::SpellTargetFilter::Any,
                    owner: Default::default(),
                    cast_from: None,
                    cast_outside_hand: true,
                },
                intervening_if: None,
                program: vec![Effect::MayOnceEachTurn {
                    effects: vec![Effect::If {
                        condition: Condition::TriggeringSpellMatches(CardPredicate::permanent()),
                        then: vec![copy(vec![CopyException::AddKeywords(Keywords::of(&[
                            Keyword::Haste,
                        ]))])],
                        otherwise: vec![copy(Vec::new())],
                    }],
                }]
                .into(),
            }],
            text_box: "The \"legend rule\" doesn't apply to Spiders you control.\nWhenever you cast a spell from anywhere other than your hand, you may copy it. If you do, you may choose new targets for the copy. If the copy is a permanent spell, it gains haste. Do this only once each turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mysterio_master_of_illusion() -> CardDefinition {
    CardDefinition {
        key: "spm.mysterio_master_of_illusion",
        scryfall_id: "facbd96f-c088-4377-b740-5e0fe99102bb",
        printed: PrintedCharacteristics {
            name: "Mysterio, Master of Illusion".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Villain".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![
                    Effect::create_tokens(
                        "token.illusion_villain_3_3_u",
                        ObjectSelector::each_you_control(
 CardPredicate::subtype("Villain").and_not(CardPredicate::token()),
 )
                        .count(),
                    ),
                    // CR 603.7: with Mysterio already gone, no watcher is created.
                    Effect::If {
                        condition: Condition::at_least(ObjectSelector::This.count(), 1),
                        then: vec![Effect::CreateDelayedTrigger {
                            intervening_if: None,
                            x: None,
                            remember: Some(ObjectSelector::CreatedThisWay),
                            event: DelayedEvent::Whenever(Box::new(
                                TriggerCondition::LeavesTheBattlefield {
                                    subject: TriggerSubject::This,
                                    to: None,
                                },
                            )),
                            frequency: DelayedFrequency::Once,
                            expiry: DelayedExpiry::Never,
                            program: vec![Effect::exile(ObjectSelector::Remembered)].into(),
                        }],
                        otherwise: vec![],
                    },
                ],
            )],
            text_box: "When Mysterio enters, create a 3/3 blue Illusion Villain creature token for each nontoken Villain you control. Exile those tokens when Mysterio leaves the battlefield.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_clone_saga() -> CardDefinition {
    CardDefinition {
        key: "spm.the_clone_saga",
        scryfall_id: "976432b3-bc17-4edb-86d6-00fd1baf9670",
        printed: PrintedCharacteristics {
            name: "The Clone Saga".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(1, vec![Effect::surveil(3)]),
                Ability::chapter(
                    2,
                    vec![Effect::CreateDelayedTrigger {
                        intervening_if: None,
                        x: None,
                        remember: None,
                        event: DelayedEvent::YouCastSpell(Box::new(CardPredicate::creature())),
                        frequency: DelayedFrequency::Once,
                        expiry: DelayedExpiry::ThisTurn,
                        program: vec![Effect::CopySpell {
                            what: ObjectSelector::Triggering,
                            exceptions: vec![CopyException::Nonlegendary],
                            targets: CopyTargets::MayChooseNew,
                        }]
                        .into(),
                    }],
                ),
                Ability::chapter(
                    3,
                    vec![Effect::ChooseValue {
                        kind: EntryChoiceKind::CardName,
                        effects: vec![Effect::CreateDelayedTrigger {
                            intervening_if: None,
                            x: None,
                            remember: None,
                            event: DelayedEvent::Whenever(Box::new(
                                TriggerCondition::DealsDamage {
                                    kind: DamageKind::Combat,
                                    source: TriggerSubject::any(CardPredicate {
                                        card_type: Some(CardType::Creature),
                                        source_relation: Some(SourceRelation::ChosenName),
                                        ..Default::default()
                                    }),
                                    to: DamageRecipientFilter::Player(Actor::AnyPlayer),
                                    per: Per::Object,
                                    min_amount: None,
                                },
                            )),
                            frequency: DelayedFrequency::EachMatch,
                            expiry: DelayedExpiry::ThisTurn,
                            program: vec![Effect::draw_cards(1.into())].into(),
                        }],
                    }],
                ),
            ],
            text_box: "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after III.)\nI — Surveil 3.\nII — When you next cast a creature spell this turn, copy it, except the copy isn't legendary.\nIII — Choose a card name. Whenever a creature with the chosen name deals combat damage to a player this turn, draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spider_uk() -> CardDefinition {
    web_slinging_creature(
        "spm.spider_uk",
        "6beb4548-1fab-4b9e-bf24-f7b9aadecc87",
        "Spider-UK",
        "{3}{W}",
        "{2}{W}",
        &["Spider", "Human", "Hero"],
        (3, 4),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: Some(Condition::PermanentsEnteredThisTurnAtLeast {
                    predicate: CardPredicate::creature(),
                    count: 2,
                }),
                program: vec![Effect::draw_cards(1.into()), Effect::gain_life(2)].into(),
            }],
            text_box: "At the beginning of your end step, if two or more creatures entered the battlefield under your control this turn, you draw a card and gain 2 life.".into(),
            ..Default::default()
        },
    )
}

fn shadow_of_the_goblin() -> CardDefinition {
    let ping = vec![Effect::DealDamageToPlayer {
        by: None,
        player: PlayerSelector::EachOpponent,
        amount: EffectValue::Fixed(1),
    }];
    CardDefinition {
        key: "spm.shadow_of_the_goblin",
        scryfall_id: "854b6898-c480-435b-8952-a077c7977cec",
        printed: PrintedCharacteristics {
            name: "Shadow of the Goblin".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::FirstMain, Actor::You),
                    intervening_if: None,
                    program: vec![
                        Effect::discard(),
                        Effect::If {
                            condition: Condition::Moved,
                            then: vec![Effect::draw_cards(1.into())],
                            otherwise: vec![],
                        },
                    ]
                    .into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::AnyOf(vec![
                        TriggerCondition::plays_land(Actor::You, CardPredicate::default())
                            .land_from_outside_hand(),
                        TriggerCondition::casts(Actor::You, CardPredicate::default())
                            .from_outside_hand(),
                    ]),
                    intervening_if: None,
                    program: ping.into(),
                },
            ],
            text_box: "Unreliable Visions — At the beginning of your first main phase, discard a card. If you do, draw a card.\nUndying Vengeance — Whenever you play a land or cast a spell from anywhere other than your hand, this enchantment deals 1 damage to each opponent.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn interdimensional_web_watch() -> CardDefinition {
    CardDefinition {
        key: "spm.interdimensional_web_watch",
        scryfall_id: "87a8e112-e72f-413f-88a3-e7ce72c2ec53",
        printed: PrintedCharacteristics {
            name: "Interdimensional Web Watch".into(),
            mana_cost: Some(ManaCost::parse("{4}")),
            types: CardTypes::new([CardType::Artifact]),
            abilities: vec![Ability::enters(Effect::exile_top_to_play(
                2,
                PlayDuration::ThroughYourNextTurn,
            ))],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::AddManaCombination {
                    amount: 2.into(),
                    colors: Color::COLORS.into_iter().collect(),
                    restriction: Some(managym_state::mana::ManaRestriction::OnlySpellsFrom(ZoneType::Exile)),
                }],
                ..Default::default()
            }],
            text_box: "When this artifact enters, exile the top two cards of your library. Until the end of your next turn, you may play those cards.\n{T}: Add two mana in any combination of colors. Spend this mana only to cast spells from exile.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gwen_stacy_ghost_spider() -> CardDefinition {
    CardDefinition {
        key: "spm.gwen_stacy_ghost_spider",
        scryfall_id: "b0f1597f-1dc7-465e-8fcb-0afe61bcca46",
        printed: PrintedCharacteristics {
            name: "Gwen Stacy".into(),
            modal_back: true,
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Performer".into(), "Hero".into()],
            power: Some(2),
            toughness: Some(1),
            abilities: vec![Ability::enters(vec![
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
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions::sorcery(),
                mana_cost: ManaCost::parse("{2}{U}{R}{W}"),
                effects: vec![Effect::transform_this()],
                ..Default::default()
            }],
            text_box: "When Gwen Stacy enters, exile the top card of your library. You may play that card for as long as you control this creature.\n{2}{U}{R}{W}: Transform Gwen Stacy. Activate only as a sorcery.".into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Ghost-Spider".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{R}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Spider".into(), "Human".into(), "Hero".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance, Keyword::Haste]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::AnyOf(vec![
                    TriggerCondition::plays_land(Actor::You, CardPredicate::default())
                        .land_from_zone(ZoneType::Exile),
                    TriggerCondition::casts(Actor::You, CardPredicate::default())
                        .from_zone(ZoneType::Exile),
                ]),
                intervening_if: None,
                program: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )]
                .into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::RemoveCounters {
                    from: ObjectSelector::This,
                    kind: None,
                    count: 2,
                }],
                effects: vec![
                    Effect::exile(ObjectSelector::LibraryTop(Box::new(1.into()))),
                    Effect::GrantPlay {
                        what: ObjectSelector::Moved,
                        until: PlayDuration::ThisTurn,
                        terms: Box::new(PlayTerms {
                            play_lands: true,
                            ..PlayTerms::default()
                        }),
                    },
                ],
                ..Default::default()
            }],
            text_box: "Flying, vigilance, haste\nWhenever you play a land from exile or cast a spell from exile, put a +1/+1 counter on Ghost-Spider.\nRemove two counters from Ghost-Spider: Exile the top card of your library. You may play that card this turn.".into(),
            ..Default::default()
        })),
    }
}

fn maximum_carnage() -> CardDefinition {
    let everyone = || ObjectSelector::Players(PlayerSelector::EachPlayer);
    CardDefinition {
        key: "spm.maximum_carnage",
        scryfall_id: "7d72d867-6ed2-4900-a8ae-9d86f581ce32",
        printed: PrintedCharacteristics {
            name: "Maximum Carnage".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(
                    1,
                    vec![Effect::ApplyContinuous {
                        affected: everyone(),
                        modification: Modification::EachCreatureAttacksAndAvoidsController,
                        duration: EffectDuration::UntilYourNextTurn,
                    }],
                ),
                Ability::chapter(2, vec![Effect::add_mana(Mana::parse("RRR"))]),
                Ability::chapter(
                    3,
                    vec![Effect::DealDamageToPlayer {
                        player: PlayerSelector::EachOpponent,
                        amount: 5.into(),
                        by: None,
                    }],
                ),
            ],
            text_box: "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after III.)\nI — Until your next turn, each creature attacks each combat if able and attacks a player other than you if able.\nII — Add {R}{R}{R}.\nIII — This Saga deals 5 damage to each opponent.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn parker_luck() -> CardDefinition {
    let players = TargetSpec::player();
    CardDefinition {
        key: "spm.parker_luck",
        scryfall_id: "e375bcf0-7fcb-4fe4-a7e8-a4cbf9b23e3c",
        printed: PrintedCharacteristics {
            name: "Parker Luck".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 2,
                        max: 2,
                        ..TargetRequirement::one(players)
                    },
                    effects: vec![
                        Effect::RevealTopCrossLoseLife {
                            players: PlayerSelector::TargetClause(0),
                        },
                        Effect::return_to_hand(ObjectSelector::CardsThisWay),
                    ],
                }]
                .into(),
            }],
            text_box: "At the beginning of your end step, two target players each reveal the top card of their library. They each lose life equal to the mana value of the card revealed by the other player. Then they each put the card they revealed into their hand.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spider_man_2099() -> CardDefinition {
    CardDefinition {
        key: "spm.spider_man_2099",
        scryfall_id: "2a72c7e7-34f5-4cb0-9959-35516e398e49",
        printed: PrintedCharacteristics {
            name: "Spider-Man 2099".into(),
            mana_cost: Some(ManaCost::parse("{U}{R}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Spider".into(), "Human".into(), "Hero".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::DoubleStrike, Keyword::Vigilance]),
            statics: vec![StaticAbility::CastOnlyIf(Condition::at_least(
                EffectValue::player(PlayerSelector::You, PlayerQuantity::TurnsTaken),
                4,
            ))],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: Some(Condition::this_turn_at_least(
                    PlayerSelector::You,
                    TurnCount::PlaysOutsideHand,
                    1,
                )),
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::any_target()),
                    effects: vec![Effect::DealDamage {
                        amount: ObjectSelector::This
                            .property(ObjectProperty::Power, Aggregate::Sum)
                            .non_negative(),
                        what: ObjectSelector::ClauseTarget(0),
                        by: Some(ObjectSelector::This),
                    }],
                }]
                .into(),
            }],
            text_box: "From the Future — You can't cast Spider-Man 2099 during your first, second, or third turns of the game.\nDouble strike, vigilance\nAt the beginning of your end step, if you've played a land or cast a spell this turn from anywhere other than your hand, Spider-Man 2099 deals damage equal to his power to any target.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn vibrant_cityscape() -> CardDefinition {
    CardDefinition {
        key: "spm.vibrant_cityscape",
        scryfall_id: "9c110fa1-2320-4652-b282-ed064a9ec9a9",
        printed: PrintedCharacteristics {
            name: "Vibrant Cityscape".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![ActivatedAbilityDefinition {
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
            }],
            text_box: "{T}, Sacrifice this land: Search your library for a basic land card, put it onto the battlefield tapped, then shuffle.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn urban_retreat() -> CardDefinition {
    CardDefinition {
        key: "spm.urban_retreat",
        scryfall_id: "2581f320-8238-413d-ab04-d5535da55630",
        printed: PrintedCharacteristics {
            name: "Urban Retreat".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(["G", "W", "U"].map(Mana::parse))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    zone: ActivationZone::Hand,
                    mana_cost: ManaCost::parse("{2}"),
                    costs: vec![PaymentCost::ReturnToHand(SacrificeCost {
                        count: 1,
                        predicate: CardPredicate {
                            tapped: true,
                            ..CardPredicate::card_type(CardType::Creature)
                        },
                        another: false,
                        attached_to_source: false,
                    })],
                    restrictions: ActivationRestrictions::sorcery(),
                    effects: vec![Effect::put_onto_battlefield(ObjectSelector::This, false)],
                    ..Default::default()
                },
            ],
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            text_box: "This land enters tapped.\n{T}: Add {G}, {W}, or {U}.\n{2}, Return a tapped creature you control to its owner's hand: Put this card from your hand onto the battlefield. Activate only as a sorcery.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rent_is_due() -> CardDefinition {
    CardDefinition {
        key: "spm.rent_is_due",
        scryfall_id: "b3f8d221-081f-49f5-a501-07e5eb21a840",
        printed: PrintedCharacteristics {
            name: "Rent Is Due".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: None,
                program: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Tap(
                        TapCost {
                            predicate: CardPredicate {
                                any_of: vec![CardPredicate::creature(), CardPredicate::subtype("Treasure")],
                                ..Default::default()
                            },
                            count: 2,
                        },
                        Toward::Printed,
                    ),
                    if_paid: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    if_declined: vec![Effect::sacrifice_this()],
                }]
                .into(),
            }],
            text_box: "At the beginning of your end step, you may tap two untapped creatures and/or Treasures you control. If you do, draw a card. Otherwise, sacrifice this enchantment.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rhinos_rampage() -> CardDefinition {
    let artifact = || {
        TargetSpec::permanent(CardPredicate {
            max_mana_value: Some(3),
            ..CardPredicate::card_type(CardType::Artifact).and_not(CardPredicate::creature())
        })
    };
    CardDefinition {
        key: "spm.rhinos_rampage",
        scryfall_id: "f668817c-1cab-44c5-b6a8-95113e480d5e",
        printed: PrintedCharacteristics {
            name: "Rhino's Rampage".into(),
            mana_cost: Some(ManaCost::parse("{R/G}")),
            types: CardTypes::new([CardType::Sorcery]),
            targeting: vec![
                TargetRequirement::one(TargetSpec::creature_you_control()),
                TargetRequirement::one(TargetSpec::creature_opponent_controls()),
            ],
            spell_effects: vec![
                Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature_you_control()),
                    Modification::pump(1, 0),
                ),
                Effect::fight_last_target(),
                Effect::If {
                    condition: Condition::compare(EffectValue::ExcessDamage, CompareOp::Gt, 0),
                    then: vec![Effect::WhenYouDo {
                        x: None,
                        program: vec![Effect::TargetClause {
                            requirement: TargetRequirement::up_to(1, artifact()),
                            effects: vec![Effect::destroy(ObjectSelector::Target(artifact()))],
                        }]
                        .into(),
                    }],
                    otherwise: Vec::new(),
                },
            ],
            text_box: "Target creature you control gets +1/+0 until end of turn. It fights target creature an opponent controls. When excess damage is dealt to the creature an opponent controls this way, destroy up to one target noncreature artifact with mana value 3 or less.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gallant_citizen() -> CardDefinition {
    CardDefinition {
        key: "spm.gallant_citizen",
        scryfall_id: "43790471-6ec8-4c1d-b6d3-74c6cdf8ce43",
        printed: PrintedCharacteristics {
            name: "Gallant Citizen".into(),
            mana_cost: Some(ManaCost::parse("{G/W}{G/W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Citizen".into()],
            power: Some(1),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::draw_cards(EffectValue::Fixed(1))].into(),
            }],
            text_box: "When this creature enters, draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn hot_dog_cart() -> CardDefinition {
    CardDefinition {
        key: "spm.hot_dog_cart",
        scryfall_id: "6ee3b883-e9f5-426f-a2ea-96fe9ff3aba9",
        printed: PrintedCharacteristics {
            name: "Hot Dog Cart".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::create_tokens("token.food", 1)].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::any_color_mana()],
                ..Default::default()
            }],
            text_box: "When this artifact enters, create a Food token. (It's an artifact with \"{2}, {T}, Sacrifice this token: You gain 3 life.\")\n{T}: Add one mana of any color.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn news_helicopter() -> CardDefinition {
    CardDefinition {
        key: "spm.news_helicopter",
        scryfall_id: "15717af0-30cd-4417-947a-c27cca06d93a",
        printed: PrintedCharacteristics {
            name: "News Helicopter".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Construct".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::create_tokens("token.human_citizen_1_1_gw", 1)].into(),
            }],
            text_box: "Flying\nWhen this creature enters, create a 1/1 green and white Human Citizen creature token.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn web_warriors() -> CardDefinition {
    CardDefinition {
        key: "spm.web_warriors",
        scryfall_id: "741f5373-b51a-421a-9a74-326f0575c99b",
        printed: PrintedCharacteristics {
            name: "Web-Warriors".into(),
            mana_cost: Some(ManaCost::parse("{4}{G/W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Spider".into(), "Hero".into()],
            power: Some(4),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::put_counters(
                    ObjectSelector::each_other_you_control(CardPredicate::creature()),
                    CounterKind::PlusOnePlusOne,
                    1,
                )]
                .into(),
            }],
            text_box:
                "When this creature enters, put a +1/+1 counter on each other creature you control."
                    .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn steel_wrecking_ball() -> CardDefinition {
    CardDefinition {
        key: "spm.steel_wrecking_ball",
        scryfall_id: "7f2c74f5-1cfe-4918-a86b-0d58ac8b7469",
        printed: PrintedCharacteristics {
            name: "Steel Wrecking Ball".into(),
            mana_cost: Some(ManaCost::parse("{5}")),
            types: CardTypes::new([CardType::Artifact]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![one_target(TargetSpec::creature(), |t| vec![Effect::deal_damage(5, t)])].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Hand,
                costs: vec![PaymentCost::source(How::Discarded)],
                mana_cost: ManaCost::parse("{1}{R}"),
                effects: vec![one_target(TargetSpec::permanent(CardPredicate::card_type(CardType::Artifact)), |t| vec![Effect::destroy(t)])],
                ..Default::default()
            }],
            text_box: "When this artifact enters, it deals 5 damage to target creature.\n{1}{R}, Discard this card: Destroy target artifact.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spider_suit() -> CardDefinition {
    CardDefinition {
        key: "spm.spider_suit",
        scryfall_id: "436527ec-5af4-4b6d-a5a0-d21fc466a625",
        printed: PrintedCharacteristics {
            name: "Spider-Suit".into(),
            mana_cost: Some(ManaCost::parse("{1}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{3}"))],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::pump(2, 2),
                    Modification::AddSubtypes(vec!["Spider".into(), "Hero".into()]),
                ],
            )],
            text_box: "Equipped creature gets +2/+2 and is a Spider Hero in addition to its other types.\nEquip {3}".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spider_bot() -> CardDefinition {
    CardDefinition {
        key: "spm.spider_bot",
        scryfall_id: "24df824a-c1d6-4f09-b866-313b31fec5fb",
        printed: PrintedCharacteristics {
            name: "Spider-Bot".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Spider".into(), "Robot".into(), "Scout".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Reach]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::select_cards(
                    ObjectSelector::Zone(ZoneType::Library),
                    CardPredicate::basic_land(),
                    0,
                    1.into(),
                    vec![
                        Effect::Reveal { what: ObjectSelector::Selected },
                        Effect::shuffle_and_place(ObjectSelector::Selected, LibraryEnd::Top),
                    ],
                    vec![Effect::ShuffleLibrary],
                )].into(),
            }],
            text_box: "Reach\nWhen this creature enters, you may search your library for a basic land card, reveal it, then shuffle and put that card on top.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wraith_vicious_vigilante() -> CardDefinition {
    named_creature(
        "spm.wraith_vicious_vigilante",
        "5f46ed93-de6d-4180-9018-26ee07f75464",
        "Wraith, Vicious Vigilante",
        "{1}{W}{U}",
        true,
        &["Human", "Detective", "Hero"],
        (1, 1),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::DoubleStrike]),
            statics: vec![StaticAbility::restriction(
                StaticScope::This,
                Restriction::CantBeBlocked,
            )],
            text_box: "Double strike\nFear Gas — Wraith can't be blocked.".into(),
            ..Default::default()
        },
    )
}

fn mary_jane_watson() -> CardDefinition {
    named_creature(
        "spm.mary_jane_watson",
        "178345f7-8ccd-4e47-80f4-5bd31bab6655",
        "Mary Jane Watson",
        "{1}{G/W}",
        true,
        &["Human", "Performer"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::you_control(CardPredicate::subtype("Spider")),
                        per: Per::Object,
                    }),
                },
                intervening_if: None,
                program: vec![Effect::draw_cards(EffectValue::Fixed(1))].into(),
            }],
            text_box: "Whenever a Spider you control enters, draw a card. This ability triggers only once each turn.".into(),
            ..Default::default()
        },
    )
}

fn doc_ocks_tentacles() -> CardDefinition {
    CardDefinition {
        key: "spm.doc_ocks_tentacles",
        scryfall_id: "fed9547c-9d0d-4e62-9639-887ed09231a2",
        printed: PrintedCharacteristics {
            name: "Doc Ock's Tentacles".into(),
            mana_cost: Some(ManaCost::parse("{1}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::you_control(CardPredicate {
                        min_mana_value: Some(5),
                        ..CardPredicate::creature()
                    }),
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::Attach {
                    attachment: ObjectSelector::This,
                    what: ObjectSelector::Triggering,
                    optional: true,
                }]
                .into(),
            }],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::pump(4, 4)],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{5}"))],
            text_box: "Whenever a creature you control with mana value 5 or greater enters, you may attach this Equipment to it.\nEquipped creature gets +4/+4.\nEquip {5}".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bagel_and_schmear() -> CardDefinition {
    let creature = TargetSpec::creature();
    CardDefinition {
        key: "spm.bagel_and_schmear",
        scryfall_id: "7f927f72-fc9b-444f-9e0e-78a5e8e7bcaa",
        printed: PrintedCharacteristics {
            name: "Bagel and Schmear".into(),
            mana_cost: Some(ManaCost::parse("{1}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Food".into()],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{W}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    restrictions: ActivationRestrictions::sorcery(),
                    effects: vec![
                        Effect::TargetClause {
                            requirement: TargetRequirement::up_to(1, creature.clone()),
                            effects: vec![Effect::put_counters(
                                ObjectSelector::Target(creature),
                                CounterKind::PlusOnePlusOne,
                                1,
                            )],
                        },
                        Effect::draw_cards(EffectValue::Fixed(1)),
                    ],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{2}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::source(How::Sacrificed),
                    ],
                    effects: vec![Effect::gain_life(3), Effect::draw_cards(EffectValue::Fixed(1))],
                    ..Default::default()
                },
            ],
            text_box: "Share — {W}, {T}, Sacrifice this artifact: Put a +1/+1 counter on up to one target creature. Draw a card. Activate only as a sorcery.\nNosh — {2}, {T}, Sacrifice this artifact: You gain 3 life and draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn daily_bugle_building() -> CardDefinition {
    let legend = TargetSpec::permanent(CardPredicate {
        supertype: Some("legendary".into()),
        ..CardPredicate::creature()
    });
    CardDefinition {
        key: "spm.daily_bugle_building",
        scryfall_id: "669bbcb1-0981-40e7-905e-b94e74bc4861",
        printed: PrintedCharacteristics {
            name: "Daily Bugle Building".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![ManaAbility { mana: Mana::parse("C") }],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{1}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::any_color_mana()],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{1}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    restrictions: ActivationRestrictions::sorcery(),
                    effects: vec![one_target(legend, |t| {
                        vec![Effect::until_end_of_turn(
                            t,
                            Modification::AddKeywords(Keywords::of(&[Keyword::Menace])),
                        )]
                    })],
                    ..Default::default()
                },
            ],
            text_box: "{T}: Add {C}.\n{1}, {T}: Add one mana of any color.\nSmear Campaign — {1}, {T}: Target legendary creature gains menace until end of turn. Activate only as a sorcery.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn crew_vehicle() -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        costs: vec![PaymentCost::crew(2)],
        effects: vec![Effect::until_end_of_turn(
            ObjectSelector::This,
            Modification::BecomeCreature,
        )],
        ..Default::default()
    }
}

fn spider_mobile() -> CardDefinition {
    let spiders = ObjectSelector::each_you_control(CardPredicate::subtype("Spider")).count();
    CardDefinition {
        key: "spm.spider_mobile",
        scryfall_id: "f12664c0-d7cd-4acb-87db-cfa3c85f32a9",
        printed: PrintedCharacteristics {
            name: "Spider-Mobile".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Vehicle".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::AnyOf(vec![
                    TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    TriggerCondition::Blocks {
                        subject: TriggerSubject::This,
                        attacker: None,
                    },
                ]),
                intervening_if: None,
                program: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::ModifyPt {
                        power: spiders.clone(),
                        toughness: spiders,
                    },
                )]
                .into(),
            }],
            activated_abilities: vec![crew_vehicle()],
            text_box: "Trample\nWhenever this Vehicle attacks or blocks, it gets +1/+1 until end of turn for each Spider you control.\nCrew 2".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn passenger_ferry() -> CardDefinition {
    let attacker = TargetSpec::permanent(CardPredicate {
        attacking: true,
        ..CardPredicate::creature()
    });
    CardDefinition {
        key: "spm.passenger_ferry",
        scryfall_id: "2495f477-b88c-4938-a86a-f72c3c861188",
        printed: PrintedCharacteristics {
            name: "Passenger Ferry".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Vehicle".into()],
            power: Some(4),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::parse("{U}")),
                    if_paid: vec![Effect::WhenYouDo {
                        x: None,
                        program: vec![Effect::another_target(attacker, |t| {
                            vec![Effect::until_end_of_turn(
                                ObjectSelector::Target(t),
                                Modification::Restriction(Restriction::CantBeBlocked),
                            )]
                        })]
                        .into(),
                    }],
                    if_declined: Vec::new(),
                }]
                .into(),
            }],
            activated_abilities: vec![crew_vehicle()],
            text_box: "Whenever this Vehicle attacks, you may pay {U}. When you do, another target attacking creature can't be blocked this turn.\nCrew 2".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wall_crawl() -> CardDefinition {
    let spiders = || ObjectSelector::each_you_control(CardPredicate::subtype("Spider"));
    let scope = StaticScope::Matching {
        whose: Whose::controlled_by(Actor::You),
        predicate: Box::new(CardPredicate::subtype("Spider")),
        another: false,
    };
    CardDefinition {
        key: "spm.wall_crawl",
        scryfall_id: "97a2a1ab-57ec-4210-9412-765ae4f02db0",
        printed: PrintedCharacteristics {
            name: "Wall Crawl".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::enters(vec![
                Effect::create_tokens("token.spider_2_1_g_reach", 1),
                Effect::gain_life(spiders().count()),
            ])],
            statics: vec![StaticAbility::continuous(
                scope,
                None,
                vec![
                    Modification::pump(1, 1),
                    Modification::GrantStatic(Box::new(StaticAbility::BlockRestriction(
                        BlockRestriction::CantBeBlockedBy(CardPredicate::keyword(Keyword::Defender)),
                    ))),
                ],
            )],
            text_box: "When this enchantment enters, create a 2/1 green Spider creature token with reach, then you gain 1 life for each Spider you control.\nSpiders you control get +1/+1 and can't be blocked by creatures with defender.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn subway_train() -> CardDefinition {
    CardDefinition {
        key: "spm.subway_train",
        scryfall_id: "96f869f7-db88-4580-82b7-8749a55e525c",
        printed: PrintedCharacteristics {
            name: "Subway Train".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Vehicle".into()],
            power: Some(3),
            toughness: Some(1),
            abilities: vec![Ability::enters(vec![Effect::OptionalPayment {
                cost: PaymentCost::Mana(ManaCost::parse("{G}")),
                if_paid: vec![Effect::search_library(
                    CardPredicate::basic_land(),
                    1.into(),
                    vec![
                    Effect::Reveal { what: ObjectSelector::Selected },
                    Effect::return_to_hand(ObjectSelector::Selected),
                ],
                )],
                if_declined: Vec::new(),
            }])],
            activated_abilities: vec![crew_vehicle()],
            text_box: "When this Vehicle enters, you may pay {G}. If you do, search your library for a basic land card, reveal it, put it into your hand, then shuffle.\nCrew 2".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spider_manifestation() -> CardDefinition {
    named_creature(
        "spm.spider_manifestation",
        "99223677-b8a5-48f1-8009-e8475eada7db",
        "Spider Manifestation",
        "{1}{R/G}",
        false,
        &["Spider", "Avatar"],
        (2, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(
                    Actor::You,
                    CardPredicate { min_mana_value: Some(4), ..Default::default() },
                ),
                intervening_if: None,
                program: vec![Effect::untap(ObjectSelector::This)].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::mana_choice(["R", "G"].map(Mana::parse))],
                ..Default::default()
            }],
            text_box: "Reach\n{T}: Add {R} or {G}.\nWhenever you cast a spell with mana value 4 or greater, untap this creature.".into(),
            ..Default::default()
        },
    )
}

fn sun_spider_nimble_webber() -> CardDefinition {
    named_creature(
        "spm.sun_spider_nimble_webber",
        "2b54d4a5-634f-4ae3-b592-0dc527f60d56",
        "Sun-Spider, Nimble Webber",
        "{3}{W/U}",
        true,
        &["Spider", "Human", "Hero"],
        (3, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::search_library(
                CardPredicate {
                    subtypes_any: vec!["Aura".into(), "Equipment".into()],
                    ..Default::default()
                },
                1.into(),
                vec![
                    Effect::Reveal { what: ObjectSelector::Selected },
                    Effect::return_to_hand(ObjectSelector::Selected),
                ],
            )])],
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::This,
                condition: Some(Condition::YourTurn),
                keywords: Keywords::of(&[Keyword::Flying]),
            })],
            text_box: "During your turn, Sun-Spider has flying.\nWhen Sun-Spider enters, search your library for an Aura or Equipment card, reveal it, put it into your hand, then shuffle.".into(),
            ..Default::default()
        },
    )
}

fn cheering_crowd() -> CardDefinition {
    named_creature(
        "spm.cheering_crowd",
        "5fbce72f-e9a1-4d9f-b9b3-24dbafeef841",
        "Cheering Crowd",
        "{1}{R/G}",
        false,
        &["Human", "Citizen"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::FirstMain, Actor::AnyPlayer),
                intervening_if: None,
                program: vec![Effect::ForPlayer {
                    player: PlayerSelector::TriggeringPlayer,
                    effects: vec![Effect::OptionalPayment {
                        cost: PaymentCost::Mana(ManaCost::parse("{0}")),
                        if_paid: vec![
                            Effect::put_counters(
                                ObjectSelector::This,
                                CounterKind::PlusOnePlusOne,
                                1,
                            ),
                            Effect::AddMana {
                                mana: Mana::parse("C"),
                                amount: ObjectSelector::This.property(
                                    ObjectProperty::TotalCounters,
                                    Aggregate::Sum,
                                ),
                                until_end_of_combat: false,
                            },
                        ],
                        if_declined: Vec::new(),
                    }],
                }]
                .into(),
            }],
            text_box: "At the beginning of each player's first main phase, that player may put a +1/+1 counter on this creature. If they do, they add {C} for each counter on it.".into(),
            ..Default::default()
        },
    )
}

fn spider_girl_legacy_hero() -> CardDefinition {
    named_creature(
        "spm.spider_girl_legacy_hero",
        "d1f3196a-fe48-446f-ab07-00c66b7816c8",
        "Spider-Girl, Legacy Hero",
        "{G}{W}",
        true,
        &["Spider", "Human", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::LeavesTheBattlefield {
                    subject: TriggerSubject::This,
                    to: None,
                },
                intervening_if: None,
                program: vec![Effect::create_tokens("token.human_citizen_1_1_gw", 1)].into(),
            }],
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::This,
                condition: Some(Condition::YourTurn),
                keywords: Keywords::of(&[Keyword::Flying]),
            })],
            text_box: "During your turn, Spider-Girl has flying.\nWhen Spider-Girl leaves the battlefield, create a 1/1 green and white Human Citizen creature token.".into(),
            ..Default::default()
        },
    )
}

fn vulture_scheming_scavenger() -> CardDefinition {
    named_creature(
        "spm.vulture_scheming_scavenger",
        "e29281be-e722-4149-93a0-6dd3f0f64253",
        "Vulture, Scheming Scavenger",
        "{5}{U/B}",
        true,
        &["Human", "Artificer", "Villain"],
        (4, 6),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::until_end_of_turn(
                    ObjectSelector::each_other_you_control(CardPredicate::subtype("Villain")),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                )]
                .into(),
            }],
            text_box: "Flying\nWhenever Vulture attacks, other Villains you control gain flying until end of turn.".into(),
            ..Default::default()
        },
    )
}

fn spider_woman_stunning_savior() -> CardDefinition {
    named_creature(
        "spm.spider_woman_stunning_savior",
        "bc9b2a76-3cce-4fd0-a4ef-932747cb11b2",
        "Spider-Woman, Stunning Savior",
        "{1}{W/U}",
        true,
        &["Spider", "Human", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            replacement_effects: vec![ReplacementEffect::EntersTapped {
                on: EntryScope::opponents_control(CardPredicate {
                    card_types_any: vec![CardType::Artifact, CardType::Creature],
                    ..Default::default()
                }),
            }],
            text_box: "Flying\nVenom Blast \u{2014} Artifacts and creatures your opponents control enter tapped.".into(),
            ..Default::default()
        },
    )
}

fn eerie_gravestone() -> CardDefinition {
    CardDefinition {
        key: "spm.eerie_gravestone",
        scryfall_id: "7675e91f-dba7-4e64-a7ff-1dd56665a4cc",
        printed: PrintedCharacteristics {
            name: "Eerie Gravestone".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact]),
            abilities: vec![Ability::enters(vec![Effect::draw_cards(1.into())])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{B}"),
                costs: vec![PaymentCost::source(How::Sacrificed)],
                effects: vec![
                    Effect::MillCards {
                        count: EffectValue::Fixed(4),
                        target: None,
                        player: None,
                    },
                    Effect::select_cards(
                        ObjectSelector::CardsThisWay,
                        CardPredicate::creature(),
                        0,
                        EffectValue::Fixed(1),
                        vec![Effect::return_to_hand(ObjectSelector::Selected)],
                        vec![],
                    ),
                ],
                ..Default::default()
            }],
            text_box: "When this artifact enters, draw a card.\n{1}{B}, Sacrifice this artifact: Mill four cards. You may put a creature card from among them into your hand.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mechanical_mobster() -> CardDefinition {
    let graveyard = TargetSpec::graveyard_card(CardPredicate::default());
    let creature = TargetSpec::creature_you_control();
    CardDefinition {
        key: "spm.mechanical_mobster",
        scryfall_id: "6c6d9ecc-2dd1-471a-8678-a2461b1084fa",
        printed: PrintedCharacteristics {
            name: "Mechanical Mobster".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Human".into(), "Robot".into(), "Villain".into()],
            power: Some(2),
            toughness: Some(1),
            abilities: vec![Ability::enters(vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, graveyard.clone()),
                    effects: vec![Effect::exile(ObjectSelector::Target(graveyard))],
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::one(creature.clone()),
                    effects: vec![Effect::connive(ObjectSelector::Target(creature))],
                },
            ])],
            text_box: "When this creature enters, exile up to one target card from a graveyard. Target creature you control connives. (Draw a card, then discard a card. If you discarded a nonland card, put a +1/+1 counter on that creature.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn pumpkin_bombardment() -> CardDefinition {
    CardDefinition {
        key: "spm.pumpkin_bombardment",
        scryfall_id: "b64074c0-5fa5-4d6c-b3ef-9a9f69ca385c",
        printed: PrintedCharacteristics {
            name: "Pumpkin Bombardment".into(),
            mana_cost: Some(ManaCost::parse("{B/R}")),
            types: CardTypes::new([CardType::Sorcery]),
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::AnyOf(vec![
                PaymentCost::Discard,
                PaymentCost::Mana(ManaCost::parse("{2}")),
            ]))],
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            spell_effects: vec![Effect::deal_damage(
                3,
                ObjectSelector::Target(TargetSpec::creature()),
            )],
            text_box: "As an additional cost to cast this spell, discard a card or pay {2}.\nPumpkin Bombardment deals 3 damage to target creature.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn impostor_syndrome() -> CardDefinition {
    CardDefinition {
        key: "spm.impostor_syndrome",
        scryfall_id: "08da9f92-0e25-4f39-aaa4-d8974af81a41",
        printed: PrintedCharacteristics {
            name: "Impostor Syndrome".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::you_control(CardPredicate {
                        none_of: vec![CardPredicate::token()],
                        ..CardPredicate::creature()
                    }),
                    to: Some(Actor::AnyPlayer),
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::CreateTokenCopy {
                    count: 1.into(),
                    of: ObjectSelector::Triggering,
                    exceptions: vec![CopyException::Nonlegendary],
                    tapped: false,
                    tapped_and_attacking: false,
                }]
                .into(),
            }],
            text_box: "Whenever a nontoken creature you control deals combat damage to a player, create a token that's a copy of it, except it isn't legendary.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn web_of_life_and_destiny() -> CardDefinition {
    let rest = Effect::put_in_library(ObjectSelector::Unselected, LibraryEnd::BottomRandom);
    CardDefinition {
        key: "spm.web_of_life_and_destiny",
        scryfall_id: "3b3c609e-f7c9-4fe5-84d9-4f4c76020a4b",
        printed: PrintedCharacteristics {
            name: "Web of Life and Destiny".into(),
            mana_cost: Some(ManaCost::parse("{6}{G}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            additional_costs: vec![AdditionalCost::Convoke],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![Effect::select_cards(
                    ObjectSelector::LibraryTop(Box::new(5.into())),
                    CardPredicate::creature(),
                    0,
                    1.into(),
                    vec![
                        Effect::put_onto_battlefield(ObjectSelector::Selected, false),
                        rest.clone(),
                    ],
                    vec![rest.clone()],
                )]
                .into(),
            }],
            text_box: "Convoke (Your creatures can help cast this spell. Each creature you tap while casting this spell pays for {1} or one mana of that creature's color.)\nAt the beginning of combat on your turn, look at the top five cards of your library. You may put a creature card from among them onto the battlefield. Put the rest on the bottom of your library in a random order.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
