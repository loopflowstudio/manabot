//! Marvel Super Heroes.
use std::sync::Arc;

use managym_state::{
    ability::{
        Ability, AbilityTarget, Actor, Aggregate, ArithmeticOp, AttackSize, AttackedKind, CastFrom,
        CastManaValue, CastWindow, CompareOp, Condition, CopyTargets, Effect, EffectValue,
        EntryCounters, Except, LibraryEnd, LinkedExile, Modes, ObjectClause, ObjectProperty,
        ObjectSelector, PaymentCost, Per, PlayerQuantity, PlayerSelector, SpellTargetFilter,
        SpellTargetQuantifier, TargetRelation, TargetRequirement, TargetSpec, TriggerCondition,
        TriggerProgram, TriggerSubject, TurnCount, TurnStep, WhenKicked, Whose,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, ActivationZone, AdditionalCost,
        CardDefinition, CardType, CardTypes, DamageRecipient, DamageSource, DamageTransform,
        EntryChoiceKind, EntryScope, Keyword, Keywords, ManaAbility, PrintedCharacteristics,
        ReplacementEffect, Restriction, SacrificeCost, StaticAbility, StaticContinuous,
        StaticKeywordGrant, StaticRestriction, StaticScope,
    },
    cost_modification::{CostModification, CostSubject, CostTarget},
    effect::{CopyException, EffectDuration, MaxHandSize, Modification},
    mana::{Color, Mana, ManaCost, ManaRestriction, ManaSpending, SpendPredicate},
    payment::{How, Toward},
    permanent::CounterKind,
    permission::{PlayDuration, PlayScope, PlayTerms, StaticPlay},
    predicate::{CardPredicate, SourceRelation},
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        ironheart_clever_champion(),
        the_masters_of_evil(),
        absorbing_man(),
        taskmaster_mercenary_mimic(),
        secret_invasion(),
        super_soldier_serum(),
        the_wondrous_wasp(),
        thunderbolts_conspiracy(),
        iron_man_armor(),
        thor_god_of_thunder(),
        the_super_hero_civil_war(),
        the_mighty_thor_jane_foster(),
        shuri_wakandan_inventor(),
        ultron_artificial_malevolence(),
        wiccan_rising_magician(),
        iron_fist_living_weapon(),
        ms_marvel_kamala_khan(),
        quicksilver_brash_blur(),
        monica_rambeau(),
        construct_a_cosmic_cube(),
        aim_scientists(),
        red_room_recruit(),
        madame_masque(),
        kang_temporal_tyrant(),
        tricksters_stratagem(),
        modok(),
        baron_strucker(),
        leader_super_genius(),
        villainous_hideout(),
        swordsman_sharp_scoundrel(),
        the_mind_stone(),
        crowd_of_true_believers(),
        super_intelligence(),
        wakandan_royal_guard(),
        falcon_winged_wonder(),
        dark_deed(),
        agent_13_sharon_carter(),
        agent_phil_coulson(),
        agent_of_atlas(),
        agents_of_hydra(),
        agents_of_shield(),
        black_widow_double_agent(),
        futurist_forge(),
        ghost_spectral_saboteur(),
        guerrilla_gorilla(),
        hero_in_training(),
        hire_a_crew(),
        hydra_infiltration(),
        kree_commandos(),
        hour_of_defeat(),
        arc_reactor(),
        avengers_under_siege(),
        armor_wars(),
        world_war_hulk(),
        wakandan_drone_flock(),
        the_kingpin_of_crime(),
        speed_young_avenger(),
        storm_windrider(),
        speedball_new_warrior(),
        namor_the_sub_mariner(),
        the_astonishing_ant_man(),
        spider_man_to_the_rescue(),
        baron_helmut_zemo(),
        training_regimen(),
        vision_of_love(),
        undercover_skrull(),
        white_widow_free_agent(),
        vision_quest(),
        winter_soldier_icy_assassin(),
        the_ten_rings(),
        invisible_woman_sue_storm(),
        rewrite_history(),
        robot_domination(),
        claim_the_kingdom(),
        death_to_our_enemies(),
        political_triumph(),
        mister_fantastic_reed_richards(),
        wolverine_fierce_fighter(),
        mjolnir_hammer_of_thor(),
        doc_samson_super_psychiatrist(),
        hawkeye_young_avenger(),
        red_hulk(),
        shang_chi_master_of_kung_fu(),
        frozen_in_ice(),
        spider_woman_secret_agent(),
        ronin_shadow_stalker(),
        echo_perceptive_prodigy(),
        scientist_supreme_of_aim(),
        captain_americas_shield(),
        falcons_wing_harness(),
        luke_cage_power_man(),
        machinesmith_automaton(),
        madame_hydra(),
        okoye_dora_milaje_leader(),
        panther_pounce(),
        patriot_shield_wielder(),
        project_deathlok_soldier(),
        pym_particles(),
        quake_agent_of_shield(),
        shield_deployment_drone(),
        shield_spy_kit(),
        stark_industries_executive(),
        stolen_stark_tech(),
        super_suit(),
        super_skrull(),
        the_coming_of_galactus(),
        the_sentry_golden_guardian(),
        the_thing_ben_grimm(),
        the_unbeatable_squirrel_girl(),
        us_agent_john_walker(),
        vibranium_energy_daggers(),
        yellowjacket_heartless_marauder(),
    ]
    .into_iter()
    .chain(hero_mdfcs())
    .chain(counter_cards())
    .chain(teamwork_cards())
    .chain(power_up_cards())
    .chain(gain_lands())
    .chain(basic_check_lands())
    .chain(utility_lands_and_vehicles())
    .chain(cost_cards())
    .chain(events_cards())
    .chain(composing_cards())
    .collect()
}

/// A land of the MSH-01 cycle: enters tapped, gains 1 life on entering and
/// taps for either of two colors.
fn gain_land(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    colors: [&str; 2],
) -> CardDefinition {
    let text_box = format!(
        "This land enters tapped.\nWhen this land enters, you gain 1 life.\n{{T}}: Add {{{}}} or {{{}}}.",
        colors[0], colors[1]
    );
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            types: CardTypes::new([CardType::Land]),
            abilities: vec![Ability::enters(vec![Effect::gain_life(1)])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::mana_choice(colors.map(Mana::parse))],
                ..Default::default()
            }],
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gain_lands() -> Vec<CardDefinition> {
    vec![
        gain_land(
            "msh.a_i_m_labs",
            "ca24cd9f-fd9f-4ea0-8b9c-ecf98db219a6",
            "A.I.M. Labs",
            ["U", "B"],
        ),
        gain_land(
            "msh.asgardian_citadel",
            "d5f88c3d-b17b-46aa-a573-449350f95d46",
            "Asgardian Citadel",
            ["R", "W"],
        ),
        gain_land(
            "msh.avengers_hangar",
            "c5d03ebb-1ce9-4a6b-b13e-a72f0b075ae8",
            "Avengers Hangar",
            ["W", "U"],
        ),
        gain_land(
            "msh.birnin_zana_plaza",
            "41463827-46de-40c4-ac2b-1fdf6aa36f65",
            "Birnin Zana Plaza",
            ["G", "W"],
        ),
        gain_land(
            "msh.fisk_tower",
            "7690e624-93c1-46f4-8f33-e28d881787d3",
            "Fisk Tower",
            ["W", "B"],
        ),
        gain_land(
            "msh.hells_kitchen",
            "6137c34e-cc4c-4342-a8e4-cfa9c767c67b",
            "Hell's Kitchen",
            ["B", "R"],
        ),
        gain_land(
            "msh.los_diablos_missile_base",
            "2123fcb5-8181-47ab-9a2d-7ede5b5118e8",
            "Los Diablos Missile Base",
            ["R", "G"],
        ),
        gain_land(
            "msh.pym_technologies",
            "1de583ce-e805-45f1-907f-198bc82fd3b5",
            "Pym Technologies",
            ["G", "U"],
        ),
        gain_land(
            "msh.stark_industries",
            "fe3609d8-71a2-49d9-a3fa-25e0906a1a0e",
            "Stark Industries",
            ["U", "R"],
        ),
        gain_land(
            "msh.subterranean_cavern",
            "038bf500-e23a-4d38-9312-db1909e20353",
            "Subterranean Cavern",
            ["B", "G"],
        ),
    ]
}

/// A land of the MSH-03 cycle: taps for {C}, or for either of two colors
/// only if it entered this turn or you control a basic land.
fn basic_check_land(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    colors: [&str; 2],
) -> CardDefinition {
    let text_box = format!(
        "{{T}}: Add {{C}}.\n{{T}}: Add {{{}}} or {{{}}}. Activate only if this land entered this turn or if you control a basic land.",
        colors[0], colors[1]
    );
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("C"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                restrictions: ActivationRestrictions {
                    condition: Some(Condition::AnyOf(vec![
                        Condition::SourceMatches(CardPredicate {
                            entered_this_turn: true,
                            ..Default::default()
                        }),
                        Condition::at_least(
                            ObjectSelector::each_you_control(CardPredicate::basic_land()).count(),
                            1,
                        ),
                    ])),
                    ..Default::default()
                },
                effects: vec![Effect::mana_choice(colors.map(Mana::parse))],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn basic_check_lands() -> Vec<CardDefinition> {
    vec![
        basic_check_land(
            "msh.dark_fortress",
            "c16fd43c-7c47-4c1b-860f-91146532e89d",
            "Dark Fortress",
            ["B", "R"],
        ),
        basic_check_land(
            "msh.gathering_place",
            "081cdbd0-5081-4a9e-90ba-f5baf4ac137e",
            "Gathering Place",
            ["G", "W"],
        ),
        basic_check_land(
            "msh.gleaming_bastion",
            "c9131bf5-17e3-4aa6-97ed-ed6426b247d0",
            "Gleaming Bastion",
            ["W", "U"],
        ),
        basic_check_land(
            "msh.hidden_lair",
            "0742ddb6-71ed-444e-91ad-84f876725a4a",
            "Hidden Lair",
            ["U", "B"],
        ),
        basic_check_land(
            "msh.training_compound",
            "c91e28db-307f-462a-88aa-581d10e77f10",
            "Training Compound",
            ["R", "G"],
        ),
    ]
}

fn utility_lands_and_vehicles() -> Vec<CardDefinition> {
    vec![
        avengers_tower(),
        baxter_building(),
        castle_doom(),
        surveillance_room(),
        dependable_quinjet(),
        shield_helicarrier(),
    ]
}

fn colorless_mana_ability() -> ManaAbility {
    ManaAbility {
        mana: Mana::parse("C"),
    }
}

fn tap_for_restricted_color(restriction: ManaRestriction) -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::one_mana_of_any_color(Some(restriction))],
        ..Default::default()
    }
}

fn avengers_tower() -> CardDefinition {
    let restriction = ManaRestriction::only_predicates(
        [
            SpendPredicate::Spell(hero()),
            SpendPredicate::activated(hero()),
        ]
        .into(),
    );
    CardDefinition {
        key: "msh.avengers_tower",
        scryfall_id: "88f0d9c9-8a1f-4b5a-b6f9-821ddd658d27",
        printed: PrintedCharacteristics {
            name: "Avengers Tower".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![colorless_mana_ability()],
            activated_abilities: vec![
                tap_for_restricted_color(restriction),
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::look_at_top(
                        3,
                        hero(),
                        0,
                        1,
                        Effect::return_to_hand(ObjectSelector::Selected),
                        LibraryEnd::Bottom,
                    )],
                    ..Default::default()
                },
            ],
            text_box: "{T}: Add {C}.\n{T}: Add one mana of any color. Spend this mana only to cast a Hero spell or to activate an ability of a Hero source.\n{4}, {T}: Look at the top three cards of your library. You may reveal a Hero card from among them and put it into your hand. Put the rest on the bottom of your library in any order.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn baxter_building() -> CardDefinition {
    let tough_creature = CardPredicate {
        min_toughness: Some(4),
        ..CardPredicate::creature()
    };
    CardDefinition {
        key: "msh.baxter_building",
        scryfall_id: "1abc652f-8e9d-4df7-bc4e-d8b515a40fec",
        printed: PrintedCharacteristics {
            name: "Baxter Building".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![colorless_mana_ability()],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::AddManaCombination {
                        amount: 4.into(),
                        colors: [Color::White, Color::Blue, Color::Black, Color::Red, Color::Green]
                            .into(),
                    }],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    restrictions: ActivationRestrictions {
                        condition: Some(Condition::at_least(
                            ObjectSelector::each_you_control(tough_creature).count(),
                            1,
                        )),
                        ..Default::default()
                    },
                    effects: vec![Effect::draw_cards(1.into())],
                    ..Default::default()
                },
            ],
            text_box: "{T}: Add {C}.\n{4}, {T}: Add four mana in any combination of colors.\n{4}, {T}: Draw a card. Activate only if you control a creature with toughness 4 or greater.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn castle_doom() -> CardDefinition {
    let restriction = ManaRestriction::only_predicates(
        [SpendPredicate::Spell(CardPredicate::card_type(
            CardType::Artifact,
        ))]
        .into(),
    );
    CardDefinition {
        key: "msh.castle_doom",
        scryfall_id: "6b39d7a6-ca2d-4376-a18e-efd0138e83bc",
        printed: PrintedCharacteristics {
            name: "Castle Doom".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![colorless_mana_ability()],
            activated_abilities: vec![
                tap_for_restricted_color(restriction),
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{3}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::Sacrifice(SacrificeCost {
                            count: 1,
                            predicate: CardPredicate::card_type(CardType::Artifact),
                            another: false,
                            attached_to_source: false,
                        }),
                    ],
                    restrictions: ActivationRestrictions::sorcery(),
                    effects: vec![Effect::create_tokens("token.doombot", 1)],
                    ..Default::default()
                },
            ],
            text_box: "{T}: Add {C}.\n{T}: Add one mana of any color. Spend this mana only to cast an artifact spell.\n{3}, {T}, Sacrifice an artifact: Create a 3/3 colorless Robot Villain artifact creature token named Doombot. Activate only as a sorcery.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn surveillance_room() -> CardDefinition {
    CardDefinition {
        key: "msh.surveillance_room",
        scryfall_id: "8fb51fbb-ab7f-4484-a3c9-dc50cb6f2756",
        printed: PrintedCharacteristics {
            name: "Surveillance Room".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![colorless_mana_ability()],
            abilities: vec![Ability::enters(vec![Effect::Surveil { count: 1 }])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::any_color_mana()],
                ..Default::default()
            }],
            text_box: "When this land enters, surveil 1. (Look at the top card of your library. You may put it into your graveyard.)\n{T}: Add {C}.\n{1}, {T}: Add one mana of any color.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dependable_quinjet() -> CardDefinition {
    CardDefinition {
        key: "msh.dependable_quinjet",
        scryfall_id: "c035c625-4de5-4c3b-9d07-aa1df8fc7b78",
        printed: PrintedCharacteristics {
            name: "Dependable Quinjet".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Vehicle".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::any_color_mana()],
                    ..Default::default()
                },
                crew_ability(4),
            ],
            text_box: "Flying\n{T}: Add one mana of any color.\nCrew 4 (Tap any number of creatures you control with total power 4 or more: This Vehicle becomes an artifact creature until end of turn.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn shield_helicarrier() -> CardDefinition {
    CardDefinition {
        key: "msh.shield_helicarrier",
        scryfall_id: "364dc091-3161-4cd7-838c-742b9325fc32",
        printed: PrintedCharacteristics {
            name: "S.H.I.E.L.D. Helicarrier".into(),
            mana_cost: Some(ManaCost::parse("{4}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Vehicle".into()],
            power: Some(4),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.soldier_1_1_w",
                2,
            )])],
            activated_abilities: vec![crew_ability(6)],
            text_box: "Flying\nWhen this Vehicle enters, create two 1/1 white Soldier creature tokens.\nCrew 6 (Tap any number of creatures you control with total power 6 or more: This Vehicle becomes an artifact creature until end of turn.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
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

fn power_up_cards() -> Vec<CardDefinition> {
    let mut cards = vec![
        wonder_man_hollywood_hero(),
        hulk_gamma_goliath(),
        kang_the_conqueror(),
    ];
    cards.extend(simple_power_ups());
    cards.extend(power_ups_with_other_abilities());
    cards
}

fn power_up() -> ActivationRestrictions {
    ActivationRestrictions {
        power_up: true,
        ..Default::default()
    }
}

struct PowerUpCard {
    key: &'static str,
    id: &'static str,
    name: &'static str,
    cost: &'static str,
    types: &'static [CardType],
    legendary: bool,
    subtypes: &'static [&'static str],
    pt: (i32, i32),
    keywords: &'static [Keyword],
    power_up_cost: &'static str,
    effects: Vec<Effect>,
    text: &'static str,
}

impl PowerUpCard {
    fn define(self) -> CardDefinition {
        CardDefinition {
            key: self.key,
            scryfall_id: self.id,
            printed: PrintedCharacteristics {
                name: self.name.into(),
                mana_cost: Some(ManaCost::parse(self.cost)),
                types: CardTypes::new(self.types.iter().copied()),
                supertypes: if self.legendary {
                    vec!["Legendary".into()]
                } else {
                    vec![]
                },
                subtypes: self.subtypes.iter().map(|s| s.to_string()).collect(),
                power: Some(self.pt.0),
                toughness: Some(self.pt.1),
                keywords: Keywords::of(self.keywords),
                activated_abilities: vec![ActivatedAbilityDefinition {
                    restrictions: power_up(),
                    mana_cost: ManaCost::parse(self.power_up_cost),
                    effects: self.effects,
                    ..Default::default()
                }],
                text_box: self.text.into(),
                ..Default::default()
            },
            ..Default::default()
        }
    }
}

fn counters(n: i32) -> Effect {
    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, n)
}

fn simple_power_ups() -> Vec<CardDefinition> {
    const CREATURE: &[CardType] = &[CardType::Creature];
    const ARTIFACT_CREATURE: &[CardType] = &[CardType::Artifact, CardType::Creature];
    vec![
        PowerUpCard {
            key: "msh.bold_biochemist", id: "10644127-3da0-484e-9afc-de26d9c34390",
            name: "Bold Biochemist", cost: "{1}{U}", types: CREATURE, legendary: false,
            subtypes: &["Human", "Scientist"], pt: (1, 3), keywords: &[],
            power_up_cost: "{5}{U}",
            effects: vec![counters(1), Effect::draw_cards(2.into())],
            text: "Power-up — {5}{U}: Put a +1/+1 counter on this creature and draw two cards. (Activate each power-up ability only once. Reduce the cost by its mana cost if it entered this turn.)",
        },
        PowerUpCard {
            key: "msh.pet_avengers", id: "108a0b92-2134-4776-a2f7-da92050f1b21",
            name: "Pet Avengers", cost: "{3}{G}", types: CREATURE, legendary: false,
            subtypes: &["Dragon", "Cat", "Dog", "Bird", "Frog", "Hero"], pt: (4, 4),
            keywords: &[Keyword::Reach], power_up_cost: "{6}{G}",
            effects: vec![counters(1), Effect::create_tokens("token.hero_3_2_w_vigilance", 1)],
            text: "Reach\nPower-up — {6}{G}: Put a +1/+1 counter on this creature and create a 3/2 white Hero creature token with vigilance. (Activate each power-up ability only once. Reduce the cost by its mana cost if it entered this turn.)",
        },
        PowerUpCard {
            key: "msh.ultron_drone", id: "149a0a3b-c470-414c-a7de-d773b8b4cc82",
            name: "Ultron Drone", cost: "{3}", types: ARTIFACT_CREATURE, legendary: false,
            subtypes: &["Robot", "Villain"], pt: (2, 3), keywords: &[],
            power_up_cost: "{6}",
            effects: vec![counters(2), Effect::create_tokens("token.robot_villain_2_2", 1)],
            text: "Power-up — {6}: Put two +1/+1 counters on this creature and create a 2/2 colorless Robot Villain artifact creature token. (Activate each power-up ability only once. Reduce the cost by its mana cost if it entered this turn.)",
        },
        PowerUpCard {
            key: "msh.brave_brawler", id: "2242b5c3-42ef-4be0-a61f-65c93e56fcab",
            name: "Brave Brawler", cost: "{1}{W}", types: CREATURE, legendary: false,
            subtypes: &["Human", "Warrior", "Hero"], pt: (2, 1), keywords: &[Keyword::Lifelink],
            power_up_cost: "{4}{W}", effects: vec![counters(2)],
            text: "Lifelink\nPower-up — {4}{W}: Put two +1/+1 counters on this creature. (Activate each power-up ability only once. Reduce the cost by its mana cost if it entered this turn.)",
        },
        PowerUpCard {
            key: "msh.volcanic_villain", id: "4f48ba40-9934-40fd-a251-e15a68e772d2",
            name: "Volcanic Villain", cost: "{2}{R}", types: CREATURE, legendary: false,
            subtypes: &["Elemental", "Villain"], pt: (3, 2), keywords: &[Keyword::Haste],
            power_up_cost: "{5}{R}", effects: vec![counters(2)],
            text: "Haste\nPower-up — {5}{R}: Put two +1/+1 counters on this creature. (Activate each power-up ability only once. Reduce the cost by its mana cost if it entered this turn.)",
        },
        PowerUpCard {
            key: "msh.serpent_specialist", id: "72727c2a-08a9-47bc-a5eb-cda52e21684b",
            name: "Serpent Specialist", cost: "{G}", types: CREATURE, legendary: false,
            subtypes: &["Human", "Snake", "Villain"], pt: (1, 1), keywords: &[Keyword::Deathtouch],
            power_up_cost: "{3}{G}", effects: vec![counters(2)],
            text: "Deathtouch\nPower-up — {3}{G}: Put two +1/+1 counters on this creature. (Activate each power-up ability only once. Reduce the cost by its mana cost if it entered this turn.)",
        },
        PowerUpCard {
            key: "msh.aerial_doombot", id: "e727ec1c-dc3b-4f1a-8a62-18549f118b89",
            name: "Aerial Doombot", cost: "{U}", types: ARTIFACT_CREATURE, legendary: false,
            subtypes: &["Robot", "Villain"], pt: (1, 1), keywords: &[Keyword::Flying],
            power_up_cost: "{5}{U}", effects: vec![counters(3)],
            text: "Flying\nPower-up — {5}{U}: Put three +1/+1 counters on this creature. (Activate each power-up ability only once. Reduce the cost by its mana cost if it entered this turn.)",
        },
        PowerUpCard {
            key: "msh.ninja_of_the_hand", id: "6b8116d8-2cc6-449b-a8b4-8a5166553497",
            name: "Ninja of the Hand", cost: "{2}{B}", types: CREATURE, legendary: false,
            subtypes: &["Human", "Ninja", "Villain"], pt: (2, 2), keywords: &[Keyword::Deathtouch],
            power_up_cost: "{4}{B}",
            effects: vec![
                Effect::ForPlayer { player: PlayerSelector::EachOpponent, effects: vec![Effect::discard()] },
                counters(1),
            ],
            text: "Deathtouch\nPower-up — {4}{B}: Each opponent discards a card. Put a +1/+1 counter on this creature. (Activate each power-up ability only once. Reduce the cost by its mana cost if it entered this turn.)",
        },
        PowerUpCard {
            key: "msh.captain_marvel_earths_protector", id: "824e1378-b09e-4de1-ae48-4fc026220ab6",
            name: "Captain Marvel, Earth's Protector", cost: "{3}{W}{W}", types: CREATURE, legendary: true,
            subtypes: &["Human", "Kree", "Hero"], pt: (5, 4),
            keywords: &[Keyword::Flash, Keyword::Flying, Keyword::Lifelink],
            power_up_cost: "{5}{W}{W}",
            effects: vec![
                counters(1),
                Effect::put_counters(ObjectSelector::This, CounterKind::Indestructible, 1),
            ],
            text: "Flash\nFlying, lifelink\nPower-up — {5}{W}{W}: Put a +1/+1 counter and an indestructible counter on Captain Marvel. (Activate each power-up ability only once. Reduce the cost by her mana cost if she entered this turn.)",
        },
        PowerUpCard {
            key: "msh.hercules_prince_of_power", id: "d610d9fe-f8ae-473f-9325-e2f28f7e8a69",
            name: "Hercules, Prince of Power", cost: "{2}{G}", types: CREATURE, legendary: true,
            subtypes: &["Demigod", "Warrior", "Hero"], pt: (3, 3), keywords: &[],
            power_up_cost: "{4}{G}",
            effects: vec![
                counters(1),
                Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::AddKeywords(Keywords::of(&[
                        Keyword::Vigilance,
                        Keyword::Indestructible,
                        Keyword::Haste,
                    ])),
                ),
            ],
            text: "Power-up — {4}{G}: Put a +1/+1 counter on Hercules. He gains vigilance, indestructible, and haste until end of turn. (Activate each power-up ability only once. Reduce the cost by his mana cost if he entered this turn.)",
        },
    ]
    .into_iter()
    .map(PowerUpCard::define)
    .collect()
}

fn hero() -> CardPredicate {
    CardPredicate::subtype("Hero")
}

/// "[effects] up to one target [spec]": a clause that resolves with no target.
fn up_to_one(spec: TargetSpec, effects: Vec<Effect>) -> Effect {
    Effect::TargetClause {
        requirement: TargetRequirement::up_to(1, spec),
        effects,
    }
}

fn power_ups_with_other_abilities() -> Vec<CardDefinition> {
    const CREATURE: &[CardType] = &[CardType::Creature];
    let ability = |card: PowerUpCard, extra: Vec<Ability>, statics: Vec<StaticAbility>| {
        let mut card = card.define();
        card.printed.abilities = extra;
        card.printed.statics = statics;
        card
    };
    let opposing_creature = TargetSpec::creature_opponent_controls();
    let power = || ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum);
    let mut loki = ability(
        PowerUpCard {
            key: "msh.loki_laufeyson",
            id: "53b795a7-11f8-423a-b021-f811007fc82f",
            name: "Loki Laufeyson",
            cost: "{1}{R}",
            types: CREATURE,
            legendary: true,
            subtypes: &["God", "Sorcerer", "Villain"],
            pt: (2, 1),
            keywords: &[],
            power_up_cost: "{4}{R}",
            effects: vec![counters(2)],
            text: "",
        },
        vec![],
        vec![],
    );
    loki.printed.activated_abilities.insert(
        0,
        ActivatedAbilityDefinition {
            costs: vec![PaymentCost::source(How::Tapped)],
            mana_cost: ManaCost::parse("{1}"),
            effects: vec![Effect::copy_next_spell_this_turn(
                CardPredicate::instant_or_sorcery()
                    .with_source(SourceRelation::ManaValueAtMostSourcePower),
            )],
            ..Default::default()
        },
    );
    loki.printed.text_box = "{1}, {T}: When you next cast an instant or sorcery spell with mana value less than or equal to Loki's power this turn, copy that spell. You may choose new targets for the copy.\nPower-up — {4}{R}: Put two +1/+1 counters on Loki. (Activate each power-up ability only once. Reduce the cost by his mana cost if he entered this turn.)".into();
    vec![
        ability(
            PowerUpCard {
                key: "msh.thanos_the_mad_titan",
                id: "29e82e97-79b3-4495-9aa0-a90242d594b2",
                name: "Thanos, the Mad Titan",
                cost: "{R}{W}{B}",
                types: CREATURE,
                legendary: true,
                subtypes: &["Eternal", "Villain"],
                pt: (4, 4),
                keywords: &[Keyword::Deathtouch, Keyword::Lifelink],
                power_up_cost: "{C}{W}{U}{B}{R}{G}",
                effects: vec![
                    counters(2),
                    Effect::ChooseValue {
                        kind: EntryChoiceKind::Parity,
                        effects: vec![Effect::destroy(ObjectSelector::Each {
                            clause: ObjectClause::permanent(
                                CardPredicate::creature().with_source(SourceRelation::ChosenParity),
                            ),
                            controller: None,
                            except: Some(Except::This),
                            max_mana_value: None,
                            exact_mana_value: None,
                        })],
                    },
                ],
                text: "Deathtouch, lifelink\nPower-up — {C}{W}{U}{B}{R}{G}: Put two +1/+1 counters on Thanos. Choose odd or even. Destroy each other creature with mana value of the chosen quality. (Activate each power-up ability only once. Reduce the cost by his mana cost if he entered this turn. Zero is even.)",
            },
            vec![],
            vec![],
        ),
        ability(
            PowerUpCard {
                key: "msh.abomination_terrifying_titan",
                id: "2c6ab9bb-dba2-4b5b-a4d9-54735f65ac21",
                name: "Abomination, Terrifying Titan",
                cost: "{3}{R/G}",
                types: CREATURE,
                legendary: true,
                subtypes: &["Gamma", "Villain"],
                pt: (4, 4),
                keywords: &[Keyword::Trample],
                power_up_cost: "{5}{R/G}{R/G}",
                effects: vec![
                    counters(1),
                    up_to_one(
                        opposing_creature.clone(),
                        vec![Effect::Fight {
                            first: ObjectSelector::This,
                            second: ObjectSelector::Target(opposing_creature),
                        }],
                    ),
                ],
                text: "Trample\nPower-up — {5}{R/G}{R/G}: Put a +1/+1 counter on Abomination. He fights up to one target creature an opponent controls. (Activate each power-up ability only once. Reduce the cost by his mana cost if he entered this turn.)",
            },
            vec![],
            vec![],
        ),
        {
            let spec = TargetSpec::permanent(CardPredicate {
                card_types_any: vec![CardType::Artifact, CardType::Enchantment],
                ..Default::default()
            });
            ability(
                PowerUpCard {
                    key: "msh.she_hulk_jade_defender",
                    id: "d22a8d02-023c-4f71-a771-16b5aa2a05d7",
                    name: "She-Hulk, Jade Defender",
                    cost: "{3}{G}",
                    types: CREATURE,
                    legendary: true,
                    subtypes: &["Gamma", "Hero"],
                    pt: (4, 4),
                    keywords: &[Keyword::Reach, Keyword::Trample],
                    power_up_cost: "{4}{G}{G}",
                    effects: vec![
                        up_to_one(
                            spec.clone(),
                            vec![Effect::destroy(ObjectSelector::Target(spec))],
                        ),
                        counters(1),
                    ],
                    text: "Reach, trample\nPower-up — {4}{G}{G}: Destroy up to one target artifact or enchantment. Put a +1/+1 counter on She-Hulk. (Activate each power-up ability only once. Reduce the cost by her mana cost if she entered this turn.)",
                },
                vec![],
                vec![],
            )
        },
        ability(
            PowerUpCard {
                key: "msh.human_torch_johnny_storm",
                id: "2fa8010c-3f88-4fbe-880e-7facfea06893",
                name: "Human Torch, Johnny Storm",
                cost: "{2}{R}",
                types: CREATURE,
                legendary: true,
                subtypes: &["Human", "Hero"],
                pt: (2, 2),
                keywords: &[Keyword::Flying],
                power_up_cost: "{6}{R}",
                effects: vec![counters(3)],
                text: "Flying\nWhenever you draw a card, if you control another Hero, Human Torch deals 1 damage to target opponent.\nPower-up — {6}{R}: Put three +1/+1 counters on Human Torch. (Activate each power-up ability only once. Reduce the cost by his mana cost if he entered this turn.)",
            },
            vec![Ability::Triggered {
                condition: TriggerCondition::Draws {
                    who: Actor::You,
                    nth: None,
                },
                intervening_if: Some(Condition::compare(
                    ObjectSelector::each_other_you_control(hero()).count(),
                    CompareOp::Ge,
                    1,
                )),
                program: vec![on_target(
                    TargetSpec::opponent(),
                    vec![Effect::deal_damage(
                        1,
                        ObjectSelector::Target(TargetSpec::opponent()),
                    )],
                )]
                .into(),
            }],
            vec![],
        ),
        {
            let wanted = CardPredicate {
                any_of: vec![
                    hero(),
                    CardPredicate::subtype("Equipment"),
                    CardPredicate::subtype("Vehicle"),
                ],
                ..Default::default()
            };
            ability(
                PowerUpCard {
                    key: "msh.nick_fury_agent_of_shield",
                    id: "307db766-8d25-485d-81da-eb72548f9ce0",
                    name: "Nick Fury, Agent of S.H.I.E.L.D.",
                    cost: "{W}",
                    types: CREATURE,
                    legendary: true,
                    subtypes: &["Human", "Spy", "Hero"],
                    pt: (2, 1),
                    keywords: &[],
                    power_up_cost: "{W}{U}{B}{R}{G}",
                    effects: vec![
                        counters(2),
                        Effect::select_cards(
                            ObjectSelector::LibraryTop(Box::new(7.into())),
                            wanted,
                            0,
                            EffectValue::Fixed(1),
                            vec![
                                Effect::put_onto_battlefield(ObjectSelector::Selected, false),
                                Effect::Transform {
                                    what: ObjectSelector::Moved,
                                    may: true,
                                },
                                Effect::put_in_library(
                                    ObjectSelector::Unselected,
                                    LibraryEnd::BottomRandom,
                                ),
                            ],
                            vec![Effect::put_in_library(
                                ObjectSelector::Unselected,
                                LibraryEnd::BottomRandom,
                            )],
                        ),
                    ],
                    text: "Power-up — {W}{U}{B}{R}{G}: Put two +1/+1 counters on Nick Fury, then look at the top seven cards of your library. You may put a Hero, Equipment, or Vehicle card from among them onto the battlefield. If it's a double-faced card, you may transform it. Put the rest on the bottom of your library in a random order. (Activate each power-up ability only once. Reduce the cost by his mana cost if he entered this turn.)",
                },
                vec![],
                vec![],
            )
        },
        loki,
        {
            let spec = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
            ability(
                PowerUpCard {
                    key: "msh.unliving_legionnaire",
                    id: "ce08f4bb-7da3-4199-8b90-fcdb29e84e98",
                    name: "Unliving Legionnaire",
                    cost: "{3}{B}",
                    types: CREATURE,
                    legendary: false,
                    subtypes: &["Vampire", "Villain"],
                    pt: (3, 2),
                    keywords: &[Keyword::Flying],
                    power_up_cost: "{5}{B}{B}",
                    effects: vec![
                        up_to_one(
                            spec.clone(),
                            vec![Effect::return_to_hand(ObjectSelector::Target(spec))],
                        ),
                        counters(2),
                    ],
                    text: "Flying\nPower-up — {5}{B}{B}: Return up to one target creature card from your graveyard to your hand. Put two +1/+1 counters on this creature. (Activate each power-up ability only once. Reduce the cost by its mana cost if it entered this turn.)",
                },
                vec![],
                vec![],
            )
        },
        ability(
            PowerUpCard {
                key: "msh.viv_vision_teen_synthezoid",
                id: "85cc170a-ecd2-4870-b675-7ece88813995",
                name: "Viv Vision, Teen Synthezoid",
                cost: "{3}",
                types: &[CardType::Artifact, CardType::Creature],
                legendary: true,
                subtypes: &["Robot", "Hero"],
                pt: (2, 2),
                keywords: &[Keyword::Flying],
                power_up_cost: "{7}",
                effects: vec![counters(2)],
                text: "Flying\nCybernetic Senses — Whenever Viv Vision attacks, draw a card if her power is 4 or greater.\nPower-up — {7}: Put two +1/+1 counters on Viv Vision. (Activate each power-up ability only once. Reduce the cost by her mana cost if she entered this turn.)",
            },
            vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::If {
                    condition: Condition::at_least(power(), 4),
                    then: vec![Effect::draw_cards(1.into())],
                    otherwise: vec![],
                }]
                .into(),
            }],
            vec![],
        ),
        ability(
            PowerUpCard {
                key: "msh.white_tiger_ava_ayala",
                id: "c1589e2e-32a8-48b8-93eb-a9af344e7084",
                name: "White Tiger, Ava Ayala",
                cost: "{1}{G}",
                types: CREATURE,
                legendary: true,
                subtypes: &["Human", "Hero"],
                pt: (2, 2),
                keywords: &[],
                power_up_cost: "{5}{G}",
                effects: vec![counters(1), Effect::create_tokens("token.the_tiger_god", 1)],
                text: "Power-up — {5}{G}: Put a +1/+1 counter on White Tiger and create The Tiger God, a legendary 4/4 green Cat God creature token with \"The Tiger God can't be blocked by more than one creature.\" (Activate each power-up ability only once. Reduce the cost by her mana cost if she entered this turn.)",
            },
            vec![],
            vec![],
        ),
        ability(
            PowerUpCard {
                key: "msh.stature_size_shifter",
                id: "fe692959-64ca-4065-9f9e-1abe590e3d0f",
                name: "Stature, Size Shifter",
                cost: "{U}",
                types: CREATURE,
                legendary: true,
                subtypes: &["Human", "Hero"],
                pt: (1, 1),
                keywords: &[],
                power_up_cost: "{X}{U}{U}",
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    EffectValue::X,
                )],
                text: "Stature can't be blocked if her power is 1 or less.\nPower-up — {X}{U}{U}: Put X +1/+1 counters on Stature. (Activate each power-up ability only once. Reduce the cost by her mana cost if she entered this turn.)",
            },
            vec![],
            vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::This,
                kind: Restriction::CantBeBlocked,
                unless: Some(Condition::not(Condition::compare(power(), CompareOp::Le, 1))),
            })],
        ),
    ]
}

fn wonder_man_hollywood_hero() -> CardDefinition {
    CardDefinition {
        key: "msh.wonder_man_hollywood_hero",
        scryfall_id: "1ee52395-9523-4da1-9108-8ab79229fc7a",
        printed: PrintedCharacteristics {
            name: "Wonder Man, Hollywood Hero".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Performer".into(), "Hero".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::ExtraPowerUpActivation],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: power_up(),
                mana_cost: ManaCost::parse("{5}{R}{R}"),
                effects: vec![Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 2)],
                ..Default::default()
            }],
            text_box: "Flying\nEach power-up ability of permanents you control can be activated an additional time.\nPower-up — {5}{R}{R}: Put two +1/+1 counters on Wonder Man. (Activate each power-up ability only . . . once? Reduce the cost by his mana cost if he entered this turn.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn hulk_gamma_goliath() -> CardDefinition {
    CardDefinition {
        key: "msh.hulk_gamma_goliath",
        scryfall_id: "682b9f91-18bb-4113-9d5c-a381c191def9",
        printed: PrintedCharacteristics {
            name: "Hulk, Gamma Goliath".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Gamma".into(), "Berserker".into(), "Hero".into()],
            power: Some(6),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Trample]),
            statics: vec![CostModification::reduce(
                CostSubject::other_power_up(CardPredicate::creature()),
                3,
            )
            .into()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: power_up(),
                mana_cost: ManaCost::parse("{6}{R}{G}"),
                effects: vec![Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 5)],
                ..Default::default()
            }],
            text_box: "Reach, trample\nPower-up abilities of other creatures you control cost {3} less to activate.\nPower-up — {6}{R}{G}: Put five +1/+1 counters on Hulk. (Activate each power-up ability only once. Reduce the cost by his mana cost if he entered this turn.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn kang_the_conqueror() -> CardDefinition {
    CardDefinition {
        key: "msh.kang_the_conqueror",
        scryfall_id: "55b486ad-53bd-4255-9f8e-286b300e7e43",
        printed: PrintedCharacteristics {
            name: "Kang the Conqueror".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Villain".into()],
            power: Some(4),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Flying]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: power_up(),
                mana_cost: ManaCost::parse("{5}{U}{U}{U}"),
                effects: vec![
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                    Effect::TakeExtraTurn {
                        during: vec![Effect::ForPlayer {
                            player: PlayerSelector::EachPlayer,
                            effects: vec![Effect::until_end_of_turn(
                                ObjectSelector::You,
                                Modification::CantActivatePowerUp,
                            )],
                        }],
                    },
                ],
                ..Default::default()
            }],
            text_box: "Flying\nPower-up — {5}{U}{U}{U}: Put a +1/+1 counter on Kang. Take an extra turn after this one. During that turn, power-up abilities can't be activated. (Activate each power-up ability only once. Reduce the cost by his mana cost if he entered this turn.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ironheart_clever_champion() -> CardDefinition {
    let text_box = "Improvise (Your artifacts can help cast this spell. Each artifact you tap after you're done activating mana abilities pays for {1}.)\nFlying\nNoncreature spells you cast have improvise.";
    CardDefinition {
        key: "msh.ironheart_clever_champion",
        scryfall_id: "395e477a-861f-4661-b329-6c1ad5343ed5",
        printed: PrintedCharacteristics {
            name: "Ironheart, Clever Champion".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Hero".into()],
            power: Some(3),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            additional_costs: vec![AdditionalCost::Improvise],
            statics: vec![StaticAbility::SpellsHave {
                predicate: CardPredicate::noncreature(),
                cost: AdditionalCost::Improvise,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn quicksilver_brash_blur() -> CardDefinition {
    use managym_state::{
        ability::{Effect, ObjectSelector},
        card::ActivatedAbilityDefinition,
        permanent::CounterKind,
    };
    CardDefinition {
        key: "msh.quicksilver_brash_blur",
        scryfall_id: "2d5819ca-165d-4f4c-9500-3ac206994880",
        printed: PrintedCharacteristics {
            name: "Quicksilver, Brash Blur".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Mutant".into(), "Hero".into()],
            power: Some(1), toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Haste]),
            statics: vec![StaticAbility::BeginOnBattlefield],
            activated_abilities: vec![ActivatedAbilityDefinition {
 restrictions: ActivationRestrictions { power_up: true, ..Default::default() }, mana_cost: ManaCost::parse("{4}{R}"),
                effects: vec![Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne,1), Effect::put_counters(ObjectSelector::This,CounterKind::DoubleStrike,1)],
                ..Default::default()
            }],
            text_box: "If Quicksilver, Brash Blur is in your opening hand, you may begin the game with him on the battlefield.\nHaste\nPower-up — {4}{R}: Put a +1/+1 counter and a double strike counter on Quicksilver. (Activate each power-up ability only once. Reduce the cost by his mana cost if he entered this turn.)".into(),
            ..Default::default()
        }, ..Default::default()
    }
}

fn construct_a_cosmic_cube() -> CardDefinition {
    use managym_state::{
        ability::{
            Ability, Actor, Effect, ObjectSelector, PlayerControlDuration, TargetSpec,
            TriggerCondition,
        },
        permanent::CounterKind,
    };
    let text_box = "Whenever you draw your second card each turn, create a 2/1 black Villain creature token with menace and put a plan counter on this enchantment.\nWhen the seventh plan counter is put on this enchantment, sacrifice it. When you do, you control target opponent during their next turn. (You see all cards that player could see and make all decisions for them.)";
    CardDefinition {
        key: "msh.construct_a_cosmic_cube",
        scryfall_id: "448de757-ac16-4529-b851-1a1331b821a5",
        printed: PrintedCharacteristics {
            name: "Construct a Cosmic Cube".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Plan".into()],
            abilities: vec![
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::Draws {
                        who: Actor::You,
                        nth: Some(2),
                    },
                    program: vec![
                        Effect::create_tokens("token.villain", 1),
                        Effect::put_counters(ObjectSelector::This, CounterKind::Plan, 1),
                    ]
                    .into(),
                },
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::NthCounter {
                        kind: CounterKind::Plan,
                        nth: 7,
                    },
                    program: vec![
                        Effect::sacrifice_this(),
                        Effect::if_you_do(vec![Effect::WhenYouDo {
                            x: None,
                            program: vec![Effect::ControlPlayer {
                                what: ObjectSelector::Target(TargetSpec::opponent()),
                                duration: PlayerControlDuration::NextTurn,
                            }]
                            .into(),
                        }]),
                    ]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn monica_rambeau() -> CardDefinition {
    let rules_text = "Flying, prowess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn.)\n{2}{R}{W}{W}: Transform Monica Rambeau. Activate only as a sorcery.";
    let other_face_text = "Flying, hexproof, prowess\nWhenever you cast a noncreature spell, put a +1/+1 counter on each other creature you control.";
    use managym_state::{
        ability::{Ability, Actor, Effect, ObjectSelector, TriggerCondition},
        card::ActivatedAbilityDefinition,
        permanent::CounterKind,
    };
    let noncreature_trigger = |effect| Ability::Triggered {
        condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
        intervening_if: None,
        program: vec![effect].into(),
    };
    let prowess = noncreature_trigger(Effect::until_end_of_turn(
        ObjectSelector::This,
        managym_state::effect::Modification::pump(1, 1),
    ));
    CardDefinition {
        key: "msh.monica_rambeau",
        scryfall_id: "3f995518-b12a-4623-9ab3-b79a5cef3cba",
        printed: PrintedCharacteristics {
            name: "Monica Rambeau".into(),
            modal_back: true,
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Hero".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![prowess.clone()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions::sorcery(),
                mana_cost: ManaCost::parse("{2}{R}{W}{W}"),
                effects: vec![Effect::transform_this()],
                ..Default::default()
            }],
            text_box: rules_text.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Photon, Living Light".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Elemental".into(), "Hero".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Hexproof]),
            abilities: vec![
                prowess,
                noncreature_trigger(Effect::put_counters(
                    ObjectSelector::each_other_you_control(CardPredicate::creature()),
                    CounterKind::PlusOnePlusOne,
                    1,
                )),
            ],
            text_box: other_face_text.into(),
            ..Default::default()
        })),
    }
}

/// "{cost}: Transform this. Activate only as a sorcery."
fn sorcery_transform(cost: &str) -> managym_state::card::ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        restrictions: ActivationRestrictions::sorcery(),
        mana_cost: ManaCost::parse(cost),
        effects: vec![Effect::transform_this()],
        ..Default::default()
    }
}

fn hero_mdfcs() -> Vec<CardDefinition> {
    vec![
        jennifer_walters(),
        king_tchalla(),
        bruce_banner(),
        tony_stark(),
    ]
}

/// "During your turn, your opponents can't cast spells."
fn opponents_cant_cast_on_your_turn() -> StaticAbility {
    StaticAbility::PlayerHas {
        who: Actor::Opponent,
        modification: Box::new(Modification::CantCast(Box::default())),
        condition: Some(Condition::YourTurn),
    }
}

fn jennifer_walters() -> CardDefinition {
    let cant_cast = "Your opponents can't cast spells during your turn.";
    let front_text = format!(
        "{cant_cast}\n{{3}}{{G}}{{W}}{{W}}: Transform Jennifer Walters. Activate only as a sorcery."
    );
    let back_text = format!(
        "Reach, trample\n{cant_cast}\nWhenever a creature you control is dealt damage, you may have The Sensational She-Hulk deal that much damage to any target. Do this only once each turn."
    );
    let redirect = Ability::Triggered {
        condition: TriggerCondition::IsDealtDamage {
            subject: TriggerSubject::you_control(CardPredicate::creature()),
            kind: managym_state::ability::DamageKind::Any,
        },
        intervening_if: None,
        program: vec![Effect::MayOnceEachTurn {
            effects: vec![Effect::deal_damage(
                EffectValue::TriggeringAmount,
                ObjectSelector::Target(TargetSpec::any_target()),
            )],
        }]
        .into(),
    };
    CardDefinition {
        key: "msh.jennifer_walters",
        scryfall_id: "61237530-ad49-469c-a952-67c92315708e",
        printed: PrintedCharacteristics {
            name: "Jennifer Walters".into(),
            modal_back: true,
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Advisor".into(), "Hero".into()],
            power: Some(2),
            toughness: Some(3),
            statics: vec![opponents_cant_cast_on_your_turn()],
            activated_abilities: vec![sorcery_transform("{3}{G}{W}{W}")],
            text_box: front_text.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "The Sensational She-Hulk".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Gamma".into(), "Hero".into()],
            power: Some(6),
            toughness: Some(6),
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Trample]),
            statics: vec![opponents_cant_cast_on_your_turn()],
            abilities: vec![redirect],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn king_tchalla() -> CardDefinition {
    use managym_state::{
        ability::Per,
        card::{DamageRecipient, DamageTransform},
    };
    CardDefinition {
        key: "msh.king_tchalla",
        scryfall_id: "add7d3ce-aa58-4da0-8c2a-cfd01c3a8975",
        printed: PrintedCharacteristics {
            name: "King T'Challa".into(),
            modal_back: true,
            mana_cost: Some(ManaCost::parse("{1}{W}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Noble".into(), "Hero".into()],
            power: Some(3),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Draws {
                    who: Actor::AnyPlayer,
                    nth: Some(2),
                },
                intervening_if: None,
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            activated_abilities: vec![sorcery_transform("{4}{W}{U}")],
            text_box: "Flash\nWhenever a player draws their second card each turn, you draw a card.\n{4}{W}{U}: Transform King T'Challa. Activate only as a sorcery.".into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Black Panther, Hope Enduring".into(),
            mana_cost: Some(ManaCost::parse("{4}{W}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Warrior".into(), "Hero".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flash, Keyword::DoubleStrike]),
            replacement_effects: vec![ReplacementEffect::ModifyDamage {
                source: managym_state::card::DamageSource::any(),
                recipient: DamageRecipient::This,
                combat: None,
                transform: DamageTransform::PreventAll,
            }],
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::DealsCombatDamage {
                        subject: TriggerSubject::This,
                        to: Some(Actor::AnyPlayer),
                        per: Per::Batch,
                    },
                    intervening_if: None,
                    program: vec![Effect::draw_cards(1.into())].into(),
                },
            ],
            text_box: "Flash\nDouble strike\nPrevent all damage that would be dealt to Black Panther.\nWhenever Black Panther deals combat damage to a player, draw a card.".into(),
            ..Default::default()
        })),
    }
}

fn bruce_banner() -> CardDefinition {
    let enrage = Ability::Triggered {
        condition: TriggerCondition::IsDealtDamage {
            subject: TriggerSubject::This,
            kind: managym_state::ability::DamageKind::Any,
        },
        intervening_if: None,
        program: vec![
            Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
            Effect::If {
                condition: Condition::SourceMatches(CardPredicate {
                    attacking: true,
                    ..Default::default()
                }),
                then: vec![
                    Effect::untap(ObjectSelector::This),
                    Effect::AdditionalCombatPhase { attackers: None },
                ],
                otherwise: Vec::new(),
            },
        ]
        .into(),
    };
    CardDefinition {
        key: "msh.bruce_banner",
        scryfall_id: "e0dbbdcf-84e1-494f-8b8c-0a094f603fa9",
        printed: PrintedCharacteristics {
            name: "Bruce Banner".into(),
            modal_back: true,
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Scientist".into(), "Hero".into()],
            power: Some(1),
            toughness: Some(1),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{X}{X}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    restrictions: ActivationRestrictions::sorcery(),
                    effects: vec![Effect::draw_cards(EffectValue::X)],
                    ..Default::default()
                },
                sorcery_transform("{2}{R}{R}{G}{G}"),
            ],
            text_box: "{X}{X}, {T}: Draw X cards. Activate only as a sorcery.\n{2}{R}{R}{G}{G}: Transform Bruce Banner. Activate only as a sorcery.".into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "The Incredible Hulk".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{R}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Gamma".into(), "Berserker".into(), "Hero".into()],
            power: Some(8),
            toughness: Some(8),
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Trample]),
            abilities: vec![enrage],
            text_box: "Reach, trample\nEnrage \u{2014} Whenever The Incredible Hulk is dealt damage, put a +1/+1 counter on him. If he's attacking, untap him and there is an additional combat phase after this phase.".into(),
            ..Default::default()
        })),
    }
}

fn tony_stark() -> CardDefinition {
    let artifact = || CardPredicate::card_type(CardType::Artifact);
    let look = Effect::SelectCards {
        may: true,
        distinct_names: false,
        random: false,
        from: ObjectSelector::LibraryTop(Box::new(4.into())),
        predicate: artifact(),
        max_mana_value: None,
        min: 0,
        max: 1.into(),
        effects: vec![
            Effect::move_to(ObjectSelector::Selected, ZoneType::Hand),
            Effect::put_in_library(ObjectSelector::Unselected, LibraryEnd::BottomRandom),
        ],
        if_declined: vec![Effect::put_in_library(
            ObjectSelector::Unselected,
            LibraryEnd::BottomRandom,
        )],
    };
    let drop_artifact = Ability::Triggered {
        condition: TriggerCondition::beginning_of(
            managym_state::ability::TurnStep::Combat,
            Actor::You,
        ),
        intervening_if: None,
        program: vec![Effect::SelectCards {
            may: true,
            distinct_names: false,
            random: false,
            from: ObjectSelector::Zone(ZoneType::Hand),
            predicate: artifact(),
            max_mana_value: None,
            min: 0,
            max: 1.into(),
            effects: vec![
                Effect::put_onto_battlefield(ObjectSelector::Selected, false),
                Effect::Attach {
                    attachment: ObjectSelector::Moved.matching(CardPredicate::subtype("Equipment")),
                    what: ObjectSelector::This,
                    optional: false,
                },
            ],
            if_declined: Vec::new(),
        }]
        .into(),
    };
    CardDefinition {
        key: "msh.tony_stark",
        scryfall_id: "4cea42fd-035e-4b8f-8b1d-ff363b694f14",
        printed: PrintedCharacteristics {
            name: "Tony Stark".into(),
            modal_back: true,
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Artificer".into(), "Hero".into()],
            power: Some(1),
            toughness: Some(3),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{1}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![look],
                    ..Default::default()
                },
                sorcery_transform("{4}{U}{R}"),
            ],
            text_box: "{1}, {T}: Look at the top four cards of your library. You may reveal an artifact card from among them and put it into your hand. Put the rest on the bottom of your library in a random order.\n{4}{U}{R}: Transform Tony Stark. Activate only as a sorcery.".into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "The Invincible Iron Man".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}{R}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Hero".into()],
            power: Some(5),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Haste]),
            abilities: vec![drop_artifact],
            text_box: "Flying, haste\nAt the beginning of combat on your turn, you may put an artifact card from your hand onto the battlefield. If it's an Equipment, attach it to The Invincible Iron Man.".into(),
            ..Default::default()
        })),
    }
}

const TEAMWORK_REMINDER: &str = "(As an additional cost to cast this spell, you may tap any number of creatures you control with total power";

fn teamwork_text(n: u8, rest: &str) -> String {
    format!("Teamwork {n} {TEAMWORK_REMINDER} {n} or more.)\n{rest}")
}

fn teamwork_cards() -> Vec<CardDefinition> {
    vec![
        agent_maria_hill(),
        atlantis_attacks(),
        cruel_alliance(),
        earths_mightiest_heroes(),
        go_nuts(),
        helicarrier_strike(),
        hulk_smash(),
        murdocks_crusade(),
        repulsor_blast(),
        team_tactics(),
        too_evil_to_stay_dead(),
        we_say_thee_nay(),
        widows_bite(),
    ]
}

/// A Teamwork spell: its cost, types and Teamwork N, around `body`.
fn teamwork_spell(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    types: CardTypes,
    teamwork: u8,
    text: &str,
    body: impl FnOnce(&mut PrintedCharacteristics),
) -> CardDefinition {
    let mut printed = PrintedCharacteristics {
        name: name.into(),
        mana_cost: Some(ManaCost::parse(cost)),
        types,
        additional_costs: vec![AdditionalCost::Teamwork(teamwork)],
        text_box: teamwork_text(teamwork, text).into(),
        ..Default::default()
    };
    body(&mut printed);
    CardDefinition {
        key,
        scryfall_id,
        printed,
        ..Default::default()
    }
}

/// "Choose one. If this spell was cast using teamwork, choose both instead."
fn choose_one_or_both(modes: Vec<Vec<Effect>>) -> Effect {
    Effect::Modal(Modes {
        modes,
        when_kicked: Some(WhenKicked::ChooseAll),
        ..Default::default()
    })
}

/// "[Mode one]. If this spell was cast using teamwork, instead [mode two]."
fn teamwork_instead(unkicked: Vec<Effect>, kicked: Vec<Effect>) -> Effect {
    Effect::Modal(Modes {
        modes: vec![unkicked, kicked],
        when_kicked: Some(WhenKicked::Instead),
        ..Default::default()
    })
}

fn on_target(spec: TargetSpec, effects: Vec<Effect>) -> Effect {
    Effect::TargetClause {
        requirement: TargetRequirement::one(spec),
        effects,
    }
}

fn if_teamwork(then: Vec<Effect>, otherwise: Vec<Effect>) -> Effect {
    Effect::If {
        condition: Condition::Kicked,
        then,
        otherwise,
    }
}

fn instant() -> CardTypes {
    CardTypes::new([CardType::Instant])
}

fn sorcery() -> CardTypes {
    CardTypes::new([CardType::Sorcery])
}

fn agent_maria_hill() -> CardDefinition {
    CardDefinition {
        key: "msh.agent_maria_hill",
        scryfall_id: "9e327c67-1cf1-4d82-903c-b41c8e7cf747",
        printed: PrintedCharacteristics {
            name: "Agent Maria Hill".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Spy".into(), "Hero".into()],
            power: Some(2),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::BecomesTapped {
                    subject: TriggerSubject::This,
                    toward: Some(Toward::Teamwork), per: managym_state::ability::Per::Object,
first_this_turn: false, },
                program: vec![
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                    Effect::draw_cards(1.into()),
                ]
                .into(),
            }],
            text_box: "Whenever Agent Maria Hill becomes tapped to pay a teamwork cost, put a +1/+1 counter on her and draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn atlantis_attacks() -> CardDefinition {
    let permanents = TargetSpec::permanent(CardPredicate::nonland());
    teamwork_spell(
        "msh.atlantis_attacks",
        "40bc4380-055d-4913-93cb-280c9c1d1a87",
        "Atlantis Attacks",
        "{5}{U}{U}",
        sorcery(),
        4,
        "Choose one. If this spell was cast using teamwork, choose both instead.\n• Target player creates a 6/5 blue Leviathan creature token with hexproof.\n• Return one or two target nonland permanents to their owners' hands.",
        |printed| {
            printed.spell_effects = vec![choose_one_or_both(vec![
                vec![on_target(
                    TargetSpec::player(),
                    vec![Effect::ForPlayer {
                        player: PlayerSelector::Target(Box::new(TargetSpec::player())),
                        effects: vec![Effect::create_tokens("token.leviathan_6_5_u_hexproof", 1)],
                    }],
                )],
                vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 1,
                        max: 2,
                        ..TargetRequirement::one(permanents.clone())
                    },
                    effects: vec![Effect::return_to_hand(ObjectSelector::Target(permanents))],
                }],
            ])];
        },
    )
}

fn cruel_alliance() -> CardDefinition {
    let small = TargetSpec::permanent(CardPredicate {
        max_mana_value: Some(3),
        ..CardPredicate::creature()
    });
    let any = TargetSpec::creature();
    teamwork_spell(
        "msh.cruel_alliance",
        "d895d5a1-d382-438b-8551-e142bb5142af",
        "Cruel Alliance",
        "{2}{B}",
        sorcery(),
        2,
        "Exile target creature with mana value 3 or less. If this spell was cast using teamwork, instead exile target creature and you gain 3 life.",
        |printed| {
            printed.spell_effects = vec![teamwork_instead(
                vec![on_target(
                    small.clone(),
                    vec![Effect::exile(ObjectSelector::Target(small))],
                )],
                vec![on_target(
                    any.clone(),
                    vec![
                        Effect::exile(ObjectSelector::Target(any)),
                        Effect::gain_life(3),
                    ],
                )],
            )];
        },
    )
}

fn earths_mightiest_heroes() -> CardDefinition {
    let from_top = || ObjectSelector::LibraryTop(Box::new(8.into()));
    let pick = |max: i32| {
        Effect::select_cards(
            from_top(),
            CardPredicate::creature(),
            0,
            EffectValue::Fixed(max),
            vec![
                Effect::put_onto_battlefield(ObjectSelector::Selected, false),
                Effect::move_to(ObjectSelector::Unselected, ZoneType::Graveyard),
            ],
            vec![Effect::move_to(
                ObjectSelector::Unselected,
                ZoneType::Graveyard,
            )],
        )
    };
    teamwork_spell(
        "msh.earths_mightiest_heroes",
        "b3534144-0738-4bbc-8d77-c78e28ce42eb",
        "Earth's Mightiest Heroes",
        "{4}{G}{G}",
        sorcery(),
        5,
        "Reveal the top eight cards of your library. You may put a creature card from among them onto the battlefield. If this spell was cast using teamwork, put any number of creature cards from among them onto the battlefield instead. Put the rest into your graveyard.",
        |printed| {
            printed.spell_effects = vec![
                Effect::Reveal { what: from_top() },
                if_teamwork(vec![pick(8)], vec![pick(1)]),
            ];
        },
    )
}

/// "Target creature you control deals damage equal to its power to target
/// creature an opponent controls" and "fights", as one mode's two clauses.
fn mine_acts_on_theirs(act: impl FnOnce(ObjectSelector, ObjectSelector) -> Effect) -> Vec<Effect> {
    let mine = TargetSpec::creature_you_control();
    let theirs = TargetSpec::creature_opponent_controls();
    vec![
        on_target(
            mine.clone(),
            vec![Effect::Remember {
                what: ObjectSelector::Target(mine),
            }],
        ),
        on_target(
            theirs.clone(),
            vec![Effect::If {
                condition: Condition::compare(ObjectSelector::Remembered.count(), CompareOp::Ge, 1),
                then: vec![act(
                    ObjectSelector::Remembered,
                    ObjectSelector::Target(theirs),
                )],
                otherwise: Vec::new(),
            }],
        ),
    ]
}

fn go_nuts() -> CardDefinition {
    let creature = TargetSpec::creature();
    teamwork_spell(
        "msh.go_nuts",
        "152a7b5b-2d95-45d3-8fd9-0ca1d5a79f8b",
        "Go Nuts!",
        "{G}",
        sorcery(),
        3,
        "Choose one. If this spell was cast using teamwork, choose both instead.\n• Put a +1/+1 counter on target creature.\n• Target creature you control fights target creature an opponent controls.",
        |printed| {
            printed.spell_effects = vec![choose_one_or_both(vec![
                vec![on_target(
                    creature.clone(),
                    vec![Effect::put_counters(
                        ObjectSelector::Target(creature),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                )],
                mine_acts_on_theirs(|first, second| Effect::Fight { first, second }),
            ])];
        },
    )
}

fn helicarrier_strike() -> CardDefinition {
    let combatant = TargetSpec::permanent(CardPredicate {
        in_combat: true,
        ..CardPredicate::creature()
    });
    teamwork_spell(
        "msh.helicarrier_strike",
        "6e518842-ce44-4af2-8f38-89869828294a",
        "Helicarrier Strike",
        "{W}",
        instant(),
        2,
        "Helicarrier Strike deals 2 damage to target attacking or blocking creature. If this spell was cast using teamwork, it deals 4 damage to that creature instead.",
        |printed| {
            let hit = |amount| {
                vec![Effect::deal_damage(
                    amount,
                    ObjectSelector::Target(combatant.clone()),
                )]
            };
            printed.spell_effects = vec![on_target(
                combatant.clone(),
                vec![if_teamwork(hit(4), hit(2))],
            )];
        },
    )
}

fn hulk_smash() -> CardDefinition {
    let artifact = TargetSpec::permanent(
        CardPredicate::card_type(CardType::Artifact).and_not(CardPredicate::creature()),
    );
    teamwork_spell(
        "msh.hulk_smash",
        "0d01bc37-ebf4-4f08-9beb-fef8787f8e7a",
        "HULK SMASH!",
        "{1}{R}",
        instant(),
        4,
        "Choose one. If this spell was cast using teamwork, choose both instead.\n• Destroy target noncreature artifact.\n• Target creature you control deals damage equal to its power to target creature an opponent controls.",
        |printed| {
            printed.spell_effects = vec![choose_one_or_both(vec![
                vec![on_target(
                    artifact.clone(),
                    vec![Effect::destroy(ObjectSelector::Target(artifact))],
                )],
                mine_acts_on_theirs(|source, victim| Effect::DealDamage {
                    amount: source
                        .clone()
                        .property(ObjectProperty::Power, Aggregate::Sum),
                    what: victim,
                    by: Some(source),
                }),
            ])];
        },
    )
}

fn murdocks_crusade() -> CardDefinition {
    let big = TargetSpec::permanent(CardPredicate {
        min_toughness: Some(4),
        ..CardPredicate::creature()
    });
    let enchantment = TargetSpec::permanent(CardPredicate {
        min_mana_value: Some(4),
        ..CardPredicate::card_type(CardType::Enchantment)
    });
    teamwork_spell(
        "msh.murdocks_crusade",
        "98df64ca-39c3-47e6-8143-4106c8e9cf59",
        "Murdock's Crusade",
        "{1}{W}",
        sorcery(),
        4,
        "Choose one. If this spell was cast using teamwork, choose both instead.\n• Street Justice — Exile target creature with toughness 4 or greater.\n• Legal Justice — Exile target enchantment with mana value 4 or greater.",
        |printed| {
            printed.spell_effects = vec![choose_one_or_both(vec![
                vec![on_target(
                    big.clone(),
                    vec![Effect::exile(ObjectSelector::Target(big))],
                )],
                vec![on_target(
                    enchantment.clone(),
                    vec![Effect::exile(ObjectSelector::Target(enchantment))],
                )],
            ])];
        },
    )
}

fn repulsor_blast() -> CardDefinition {
    let creature = TargetSpec::creature();
    teamwork_spell(
        "msh.repulsor_blast",
        "837265b0-fc15-4d96-9d6b-fd1c78534262",
        "Repulsor Blast",
        "{3}{R}",
        sorcery(),
        2,
        "Repulsor Blast deals 5 damage to target creature. If this spell was cast using teamwork, it also deals 2 damage to that creature's controller.",
        |printed| {
            printed.spell_effects = vec![on_target(
                creature.clone(),
                vec![
                    Effect::deal_damage(5, ObjectSelector::Target(creature)),
                    if_teamwork(
                        vec![Effect::ForPlayer {
                            player: PlayerSelector::TargetController,
                            effects: vec![Effect::deal_damage(2, ObjectSelector::You)],
                        }],
                        Vec::new(),
                    ),
                ],
            )];
        },
    )
}

fn team_tactics() -> CardDefinition {
    let creature = TargetSpec::creature();
    let gains = |keyword| {
        Effect::until_end_of_turn(
            ObjectSelector::Target(TargetSpec::creature()),
            Modification::AddKeywords(Keywords::of(&[keyword])),
        )
    };
    teamwork_spell(
        "msh.team_tactics",
        "db1c7a71-3d01-4f2a-9b25-2a19bb0d1a56",
        "Team Tactics",
        "{1}{R}",
        instant(),
        1,
        "Target creature gains double strike until end of turn. If this spell was cast using teamwork, that creature also gains trample until end of turn.",
        |printed| {
            printed.spell_effects = vec![on_target(
                creature,
                vec![
                    gains(Keyword::DoubleStrike),
                    if_teamwork(vec![gains(Keyword::Trample)], Vec::new()),
                ],
            )];
        },
    )
}

fn too_evil_to_stay_dead() -> CardDefinition {
    let cheap = TargetSpec::graveyard_card_you_own(CardPredicate {
        max_mana_value: Some(4),
        ..CardPredicate::creature()
    });
    let any = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    let revive = |spec: TargetSpec| {
        vec![on_target(
            spec.clone(),
            vec![Effect::put_onto_battlefield(
                ObjectSelector::Target(spec),
                false,
            )],
        )]
    };
    teamwork_spell(
        "msh.too_evil_to_stay_dead",
        "f471e9ce-73bb-4090-98f2-f591c7cf4efe",
        "Too Evil to Stay Dead",
        "{2}{B}",
        sorcery(),
        4,
        "Choose target creature card in your graveyard with mana value 4 or less. If this spell was cast using teamwork, instead choose target creature card in your graveyard. Return the chosen card to the battlefield.",
        |printed| {
            printed.spell_effects = vec![teamwork_instead(revive(cheap), revive(any))];
        },
    )
}

fn we_say_thee_nay() -> CardDefinition {
    let counter = |tax: &str| Effect::CounterUnlessPays {
        x: None,
        cost: PaymentCost::Mana(ManaCost::parse(tax)),
        exile_if: None,
    };
    teamwork_spell(
        "msh.we_say_thee_nay",
        "13b70321-75bd-4d44-b9f6-5f062a5dda0f",
        "We Say Thee Nay!",
        "{1}{U}",
        instant(),
        2,
        "Counter target spell unless its controller pays {2}. Counter that spell unless its controller pays {4} instead if this spell was cast using teamwork.",
        |printed| {
            printed.subtypes = vec!["Arcane".into()];
            printed.targeting = vec![TargetRequirement::one(TargetSpec::spell())];
            printed.spell_effects = vec![if_teamwork(vec![counter("{4}")], vec![counter("{2}")])];
        },
    )
}

fn widows_bite() -> CardDefinition {
    let creature = TargetSpec::creature();
    teamwork_spell(
        "msh.widows_bite",
        "dbee18af-9ade-4251-81a1-f6e7ffbf480f",
        "Widow's Bite",
        "{1}{B}",
        instant(),
        3,
        "Choose one. If this spell was cast using teamwork, choose both instead.\n• Target creature gains deathtouch until end of turn.\n• Target creature gets -2/-2 until end of turn.",
        |printed| {
            let on_creature = |modification| {
                vec![on_target(
                    creature.clone(),
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(creature.clone()),
                        modification,
                    )],
                )]
            };
            printed.spell_effects = vec![choose_one_or_both(vec![
                on_creature(Modification::AddKeywords(Keywords::of(&[
                    Keyword::Deathtouch,
                ]))),
                on_creature(Modification::pump(-2, -2)),
            ])];
        },
    )
}

/// Counter-keyed MSH cards and durations.
fn counter_cards() -> Vec<CardDefinition> {
    vec![
        evils_thrall(),
        alien_invasion(),
        captain_america(),
        super_adaptoid(),
    ]
}

fn evils_thrall() -> CardDefinition {
    let text_box = "Gain control of target creature until end of turn. If you control a Villain with greater mana value than that creature, gain control of that creature until the end of your next turn instead. Untap that creature. It gains haste until end of turn.";
    let creature = || ObjectSelector::Target(TargetSpec::creature());
    let gain_control = |duration| Effect::GainControl {
        player: PlayerSelector::You,
        what: creature(),
        duration,
    };
    CardDefinition {
        key: "msh.evils_thrall",
        scryfall_id: "310e30cd-b8c3-40ea-9d61-57c5c5fc2a0b",
        printed: PrintedCharacteristics {
            name: "Evil's Thrall".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::If {
                    condition: Condition::compare(
                        ObjectSelector::each_you_control(CardPredicate::subtype("Villain"))
                            .property(ObjectProperty::ManaValue, Aggregate::Max),
                        CompareOp::Gt,
                        creature().property(ObjectProperty::ManaValue, Aggregate::Max),
                    ),
                    then: vec![gain_control(EffectDuration::UntilEndOfYourNextTurn)],
                    otherwise: vec![gain_control(EffectDuration::EndOfTurn)],
                },
                Effect::untap(creature()),
                Effect::until_end_of_turn(
                    creature(),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn alien_invasion() -> CardDefinition {
    let invasion = || {
        ObjectSelector::This.property(
            ObjectProperty::Counters(CounterKind::Invasion),
            Aggregate::Sum,
        )
    };
    CardDefinition {
        key: "msh.alien_invasion",
        scryfall_id: "f46a7158-5807-4750-a1f3-853aabb56b99",
        printed: PrintedCharacteristics {
            name: "Alien Invasion".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{R}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(managym_state::ability::TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![
                    Effect::create_tokens("token.alien_1_1_r_haste", 1),
                    Effect::put_counters(ObjectSelector::CreatedThisWay, CounterKind::PlusOnePlusOne, invasion()),
                    Effect::put_counters(ObjectSelector::This, CounterKind::Invasion, 1),
                ]
                .into(),
            }],
            text_box: "At the beginning of combat on your turn, create a 1/1 red Alien creature token with haste and \"This token attacks each combat if able.\" Put a +1/+1 counter on it for each invasion counter on this enchantment, then put an invasion counter on this enchantment.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn captain_america() -> CardDefinition {
    let shielded = || {
        Condition::at_least(
            ObjectSelector::This.property(
                ObjectProperty::Counters(CounterKind::Shield),
                Aggregate::Sum,
            ),
            1,
        )
    };
    CardDefinition {
        key: "msh.captain_america_super_soldier",
        scryfall_id: "33631d6c-c584-42ff-afe5-2647b5fb321f",
        printed: PrintedCharacteristics {
            name: "Captain America, Super-Soldier".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Soldier".into(), "Hero".into()],
            power: Some(3),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::FirstStrike]),
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                on: EntryScope::This,
                kind: CounterKind::Shield,
                count: 1.into(),
                condition: None,
            }],
            statics: vec![
                StaticAbility::PlayerHas {
                    who: Actor::You,
                    modification: Box::new(Modification::Hexproof),
                    condition: Some(shielded()),
                },
                StaticAbility::KeywordGrant(StaticKeywordGrant {
                    scope: StaticScope::other_you_control(hero()),
                    condition: Some(shielded()),
                    keywords: Keywords::of(&[Keyword::Hexproof]),
                }),
            ],
            text_box: "First strike\nCaptain America enters with a shield counter on him. (If he would be dealt damage or destroyed, remove a shield counter from him instead.)\nAs long as Captain America has a shield counter on him, you and other Heroes you control have hexproof.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn super_adaptoid() -> CardDefinition {
    let legends = CardPredicate {
        supertype: Some("legendary".into()),
        ..CardPredicate::creature()
    };
    let copy = |keyword: Keyword| Effect::If {
        condition: Condition::AllOf(vec![
            Condition::target_matches(CardPredicate::keyword(keyword)),
            Condition::Not(Box::new(Condition::SourceMatches(CardPredicate::keyword(
                keyword,
            )))),
        ]),
        then: vec![Effect::put_counters(
            ObjectSelector::This,
            CounterKind::keyword_counter(keyword).expect("keyword counter"),
            1,
        )],
        otherwise: Vec::new(),
    };
    CardDefinition {
        key: "msh.super_adaptoid",
        scryfall_id: "fbbd8609-5a00-4188-96fe-77251579b88d",
        printed: PrintedCharacteristics {
            name: "Super-Adaptoid".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Robot".into(), "Villain".into()],
            toughness: Some(2),
            statics: vec![StaticAbility::cda(vec![Modification::SetBasePt {
                power: Some(ObjectSelector::each_you_control(legends).count()),
                toughness: None,
            }])],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::AnyOf(vec![
                    TriggerCondition::EntersTheBattlefield { subject: TriggerSubject::This, per: managym_state::ability::Per::Object, },
                    TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                ]),
                intervening_if: None,
                program: vec![Effect::another_target(TargetSpec::creature(), |_| {
                    [
                        Keyword::Haste,
                        Keyword::Flying,
                        Keyword::FirstStrike,
                        Keyword::DoubleStrike,
                        Keyword::Deathtouch,
                        Keyword::Indestructible,
                        Keyword::Lifelink,
                        Keyword::Menace,
                        Keyword::Reach,
                        Keyword::Trample,
                        Keyword::Vigilance,
                    ]
                    .map(copy)
                    .into()
                })]
                .into(),
            }],
            text_box: "Super-Adaptoid's power is equal to the number of legendary creatures you control.\nWhenever Super-Adaptoid enters or attacks, choose another target creature. If that creature has haste and Super-Adaptoid doesn't, put a haste counter on Super-Adaptoid. Do the same for flying, first strike, double strike, deathtouch, indestructible, lifelink, menace, reach, trample, and vigilance.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

const CONNIVE_REMINDER: &str = "When this creature enters, it connives. (Draw a card, then discard a card. If you discarded a nonland card, put a +1/+1 counter on this creature.)";

fn aim_scientists() -> CardDefinition {
    CardDefinition {
        key: "msh.a_i_m_scientists",
        scryfall_id: "ab96b656-100e-491a-a8c9-94dbb9482c4d",
        printed: PrintedCharacteristics {
            name: "A.I.M. Scientists".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Scientist".into(), "Villain".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::enters(vec![Effect::connive(ObjectSelector::This)])],
            activated_abilities: vec![ActivatedAbilityDefinition::typecycling(
                ManaCost::parse("{2}"),
                CardPredicate::basic_land(),
            )],
            text_box: format!("{CONNIVE_REMINDER}\nBasic landcycling {{2}} ({{2}}, Discard this card: Search your library for a basic land card, reveal it, put it into your hand, then shuffle.)").into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn red_room_recruit() -> CardDefinition {
    CardDefinition {
        key: "msh.red_room_recruit",
        scryfall_id: "f52a5ba3-a618-4f52-9d33-ba85345eb627",
        printed: PrintedCharacteristics {
            name: "Red Room Recruit".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Spy".into(), "Villain".into()],
            power: Some(1),
            toughness: Some(2),
            abilities: vec![Ability::enters(vec![Effect::connive(ObjectSelector::This)])],
            text_box: CONNIVE_REMINDER.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

const CONNIVE_THIS: &str = "(Draw a card, then discard a card. If you discarded a nonland card, put a +1/+1 counter on this creature.)";

fn madame_masque() -> CardDefinition {
    CardDefinition {
        key: "msh.madame_masque",
        scryfall_id: "f54197b8-6279-43ee-9340-69bd22cf3775",
        printed: PrintedCharacteristics {
            name: "Madame Masque".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Villain".into()],
            power: Some(3),
            toughness: Some(2),
            abilities: vec![
                Ability::enters(vec![Effect::connive(ObjectSelector::This)]),
                Ability::on_second_draw(vec![Effect::create_tokens("token.villain", 1)]),
            ],
            text_box: format!("When Madame Masque enters, she connives. {CONNIVE_THIS}\nWhenever you draw your second card each turn, create a 2/1 black Villain creature token with menace. (It can't be blocked except by two or more creatures.)").into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn kang_temporal_tyrant() -> CardDefinition {
    CardDefinition {
        key: "msh.kang_temporal_tyrant",
        scryfall_id: "fb96ee86-5139-472a-9c4b-8a8a4280fc7e",
        printed: PrintedCharacteristics {
            name: "Kang, Temporal Tyrant".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Villain".into()],
            power: Some(3),
            toughness: Some(4),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    program: vec![Effect::connive(ObjectSelector::This)].into(),
                },
                Ability::on_second_draw(vec![
                    Effect::LoseLife { player: PlayerSelector::EachOpponent, amount: 1.into() },
                    Effect::gain_life(1),
                ]),
            ],
            text_box: format!("Whenever Kang attacks, he connives. {CONNIVE_THIS}\nWhenever you draw your second card each turn, each opponent loses 1 life and you gain 1 life.").into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tricksters_stratagem() -> CardDefinition {
    CardDefinition {
        key: "msh.tricksters_stratagem",
        scryfall_id: "620376d0-dc0c-405f-8121-eb36d9b4f4c2",
        printed: PrintedCharacteristics {
            name: "Trickster's Stratagem".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                on_target(
                    TargetSpec::creature_opponent_controls(),
                    vec![Effect::OwnerPutsIntoLibrary {
                        target: TargetSpec::creature_opponent_controls(),
                        top: false,
                        if_top: Vec::new(),
                    }],
                ),
                up_to_one(
                    TargetSpec::creature_you_control(),
                    vec![Effect::connive(ObjectSelector::Target(TargetSpec::creature_you_control()))],
                ),
            ],
            text_box: "The owner of target creature an opponent controls puts it into their library second from the top or on the bottom. Then up to one target creature you control connives. (Draw a card, then discard a card. If you discarded a nonland card, put a +1/+1 counter on that creature.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn modok() -> CardDefinition {
    let text_box = format!(
        "Flying, lifelink\nMental Organism — Pay 3 life: M.O.D.O.K. connives. Activate only during your turn. {CONNIVE_THIS}\nDesigned Only for Killing — Creatures your opponents control get -1/-1."
    );
    CardDefinition {
        key: "msh.m_o_d_o_k",
        scryfall_id: "38e87542-50f7-4812-9338-84e4b9b7bb44",
        printed: PrintedCharacteristics {
            name: "M.O.D.O.K.".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}{B}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Villain".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Lifelink]),
            statics: vec![StaticAbility::continuous(
                StaticScope::opponents_control(CardPredicate::creature()),
                None,
                vec![Modification::pump(-1, -1)],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Life(3)],
                restrictions: ActivationRestrictions {
                    own_turn_only: true,
                    ..Default::default()
                },
                effects: vec![Effect::connive(ObjectSelector::This)],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn baron_strucker() -> CardDefinition {
    CardDefinition {
        key: "msh.baron_strucker_hydra_overlord",
        scryfall_id: "eaf2251a-ffaf-4055-9474-7e3d08d89609",
        printed: PrintedCharacteristics {
            name: "Baron Strucker, HYDRA Overlord".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Villain".into()],
            power: Some(2),
            toughness: Some(2),
            statics: vec![CostModification::reduce(
                CostSubject::spells(CardPredicate::subtype("Villain")),
                1,
            )
            .into()],
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(CardPredicate::subtype("Villain")),
                vec![Effect::MayOnceEachTurn {
                    effects: vec![Effect::connive(ObjectSelector::Triggering)],
                }],
            )],
            text_box: "Villain spells you cast cost {1} less to cast.\nWhenever another Villain you control enters, you may have it connive. Do this only once each turn. (Draw a card, then discard a card. If you discarded a nonland card, put a +1/+1 counter on that creature.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn leader_super_genius() -> CardDefinition {
    CardDefinition {
        key: "msh.leader_super_genius",
        scryfall_id: "2c8aab8d-2dfe-49c8-9aa8-536b0587b467",
        printed: PrintedCharacteristics {
            name: "Leader, Super-Genius".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Gamma".into(), "Scientist".into(), "Villain".into()],
            power: Some(1),
            toughness: Some(3),
            replacement_effects: vec![ReplacementEffect::ConniveInstead {
                whose: Whose::controlled_by(Actor::You),
                predicate: CardPredicate::creature(),
                effects: vec![
                    Effect::draw_cards(1.into()),
                    Effect::Connive {
                        what: ObjectSelector::Remembered,
                    },
                ],
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(managym_state::ability::TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![Effect::connive(ObjectSelector::Target(TargetSpec::creature_you_control()))].into(),
            }],
            text_box: "If a creature you control would connive, instead you draw a card, then that creature connives.\nAt the beginning of combat on your turn, target creature you control connives. (Draw a card, then discard a card. If you discarded a nonland card, put a +1/+1 counter on that creature.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn villainous_hideout() -> CardDefinition {
    let villain = TargetSpec::permanent_you_control(CardPredicate::subtype("Villain"));
    CardDefinition {
        key: "msh.villainous_hideout",
        scryfall_id: "822b0249-e1df-453d-8b60-75a5196ed818",
        printed: PrintedCharacteristics {
            name: "Villainous Hideout".into(),
            types: CardTypes::new([CardType::Land]),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("1"),
            }],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::one_mana_of_any_color(Some(ManaRestriction::only(
                        ["Villain"],
                        ["Villain"],
                    )))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{3}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    restrictions: ActivationRestrictions::sorcery(),
                    effects: vec![on_target(
                        villain.clone(),
                        vec![Effect::connive(ObjectSelector::Target(villain))],
                    )],
                    ..Default::default()
                },
            ],
            text_box: "{T}: Add {C}.\n{T}: Add one mana of any color. Spend this mana only to cast a Villain spell or to activate an ability of a Villain source.\n{3}, {T}: Target Villain you control connives. Activate only as a sorcery. (Draw a card, then discard a card. If you discarded a nonland card, put a +1/+1 counter on that creature.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn swordsman_sharp_scoundrel() -> CardDefinition {
    let equipment = TargetSpec::permanent_you_control(CardPredicate::subtype("Equipment"));
    let equipped = CardPredicate {
        equipped: true,
        ..CardPredicate::creature()
    };
    CardDefinition {
        key: "msh.swordsman_sharp_scoundrel",
        scryfall_id: "6572aafe-18ed-4182-92e9-25f003f5fe3d",
        printed: PrintedCharacteristics {
            name: "Swordsman, Sharp Scoundrel".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Hero".into(), "Villain".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![
                Ability::when_enters(
                    TriggerSubject::another_you_control(CardPredicate::subtype("Villain")),
                    vec![
                        Effect::TargetClause {
                            requirement: TargetRequirement::up_to(1, equipment),
                            effects: Vec::new(),
                        },
                        on_target(
                            TargetSpec::creature_you_control(),
                            vec![Effect::Attach {
                                attachment: ObjectSelector::ClauseTarget(0),
                                what: ObjectSelector::ClauseTarget(1),
                                optional: false,
                            }],
                        ),
                    ],
                ),
                Ability::Triggered {
                    condition: TriggerCondition::attacks(
                        TriggerSubject::you_control(equipped),
                        Per::Object,
                    ),
                    intervening_if: None,
                    program: vec![Effect::connive(ObjectSelector::Triggering)].into(),
                },
            ],
            text_box: "Whenever another Villain you control enters, attach up to one target Equipment you control to target creature you control.\nWhenever an equipped creature you control attacks, it connives. (Draw a card, then discard a card. If you discarded a nonland card, put a +1/+1 counter on that creature.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_mind_stone() -> CardDefinition {
    let target = TargetSpec::from(ObjectClause::permanent_you_control(CardPredicate::nonland()));
    // CR 702.186a: the infinity ability exists only while harnessed.
    let infinity = Ability::Triggered {
        condition: TriggerCondition::beginning_of(
            managym_state::ability::TurnStep::End,
            Actor::You,
        ),
        intervening_if: None,
        program: vec![Effect::TargetClause {
            requirement: TargetRequirement {
                min: 0,
                ..TargetRequirement::another(target.clone())
            },
            effects: vec![
                Effect::exile(ObjectSelector::Target(target)),
                Effect::return_to_owner(ObjectSelector::Moved, false, None),
            ],
        }]
        .into(),
    };
    CardDefinition {
        key: "msh.the_mind_stone",
        scryfall_id: "87f1e69a-6d74-4982-afda-82613637799a",
        printed: PrintedCharacteristics {
            name: "The Mind Stone".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Infinity".into(), "Stone".into()],
            keywords: Keywords::of(&[Keyword::Indestructible]),
            mana_abilities: vec![ManaAbility { mana: Mana::parse("W") }],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    mana_cost: ManaCost::parse("{5}{W}"),
                    effects: vec![Effect::Harness { what: ObjectSelector::This }],
                    ..Default::default()
                },
            ],
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::SourceHarnessed),
                vec![Modification::GrantTriggered(Box::new(infinity))],
            )],
            text_box: "Indestructible\n{T}: Add {W}.\n{5}{W}, {T}: Harness The Mind Stone. (Once harnessed, its \u{221e} ability is active.)\n\u{221e} \u{2014} At the beginning of your end step, exile up to one other target nonland permanent you control, then return that card to the battlefield under its owner's control.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn crowd_of_true_believers() -> CardDefinition {
    let target = TargetSpec::from(ObjectClause::permanent_you_control(CardPredicate {
        attacking_alone: true,
        ..CardPredicate::creature()
    }));
    CardDefinition {
        key: "msh.crowd_of_true_believers",
        scryfall_id: "4b2fffb8-d538-4772-8fbc-9bec3b9c4d9c",
        printed: PrintedCharacteristics {
            name: "Crowd of True Believers".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Citizen".into()],
            power: Some(1),
            toughness: Some(2),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(target.clone()),
                    effects: vec![
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(target),
                            Modification::pump(1, 0),
                        ),
                        Effect::gain_life(1),
                    ],
                }],
                ..Default::default()
            }],
            text_box: "{T}: Target creature you control that's attacking alone gets +1/+0 until end of turn. You gain 1 life.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn super_intelligence() -> CardDefinition {
    CardDefinition {
        key: "msh.super_intelligence",
        scryfall_id: "f26613a1-b4ad-4c7f-8dd9-8f82de995f0c",
        printed: PrintedCharacteristics {
            name: "Super Intelligence".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(TargetSpec::creature())],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::BeginningOf {
                    step: managym_state::ability::TurnStep::Upkeep,
                    whose: Actor::AnyPlayer,
                    attached_controller: true,
                },
                intervening_if: None,
                program: vec![Effect::ForPlayer {
                    player: PlayerSelector::TriggeringPlayer,
                    effects: vec![Effect::draw_cards(1.into())],
                }]
                .into(),
            }],
            text_box: "Enchant creature\nAt the beginning of the upkeep of enchanted creature's controller, that player draws a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn falcon_winged_wonder() -> CardDefinition {
    legendary_creature(
        "msh.falcon_winged_wonder",
        "8dc209ed-0d4c-4d0c-90e8-04cadc3d4c3d",
        "Falcon, Winged Wonder",
        "{4}{U}",
        &["Human", "Hero"],
        (3, 4),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![Effect::create_tokens("token.redwing", 1)])],
            text_box: "Flying\nAvian Telepathy — When Falcon enters, create Redwing, a legendary 1/1 blue Bird Scout creature token with flying and \"Whenever Redwing attacks, surveil 1.\" (Look at the top card of your library. You may put it into your graveyard.)".into(),
            ..Default::default()
        },
    )
}

fn instant_spell(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    text_box: &str,
    spell_effects: Vec<Effect>,
) -> CardDefinition {
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            mana_cost: Some(ManaCost::parse(cost)),
            types: instant(),
            spell_effects,
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dark_deed() -> CardDefinition {
    let creature = TargetSpec::creature();
    instant_spell(
        "msh.dark_deed",
        "49e36cac-3999-40b3-91b3-85af4fded679",
        "Dark Deed",
        "{1}{B}",
        "Target creature gets -4/-4 until end of turn.",
        vec![on_target(
            creature.clone(),
            vec![Effect::until_end_of_turn(
                ObjectSelector::Target(creature),
                Modification::pump(-4, -4),
            )],
        )],
    )
}

fn hour_of_defeat() -> CardDefinition {
    let creature = TargetSpec::creature();
    instant_spell(
        "msh.hour_of_defeat",
        "9e0034dd-396e-46af-b931-0daa25da4406",
        "Hour of Defeat",
        "{3}{B}",
        "Destroy target creature. Surveil 1. (Look at the top card of your library. You may put it into your graveyard.)",
        vec![on_target(
            creature.clone(),
            vec![
                Effect::destroy(ObjectSelector::Target(creature)),
                Effect::Surveil { count: 1 },
            ],
        )],
    )
}

/// "Whenever a creature you control attacks alone, [program]."
fn your_creature_attacks_alone(program: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: attacks_alone(TriggerSubject::you_control(CardPredicate::creature())),
        intervening_if: None,
        program: program.into(),
    }
}

fn agent_13_sharon_carter() -> CardDefinition {
    legendary_creature(
        "msh.agent_13_sharon_carter",
        "107cb521-9806-47dc-92d8-b43112b63caa",
        "Agent 13, Sharon Carter",
        "{2}{W}",
        &["Human", "Spy", "Hero"],
        (3, 2),
        PrintedCharacteristics {
            abilities: vec![your_creature_attacks_alone(vec![Effect::create_tokens(
                "token.clue",
                1,
            )])],
            text_box: "Whenever a creature you control attacks alone, investigate. (Create a Clue token. It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")".into(),
            ..Default::default()
        },
    )
}

fn agent_phil_coulson() -> CardDefinition {
    legendary_creature(
        "msh.agent_phil_coulson",
        "1383e587-df58-4b45-9067-b9399e90b9ed",
        "Agent Phil Coulson",
        "{1}{W}",
        &["Human", "Spy", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::put_counters(
                    ObjectSelector::each_other_you_control(hero()),
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
                ..Default::default()
            }],
            text_box: "Vigilance\n{T}: Put a +1/+1 counter on each other Hero you control.".into(),
            ..Default::default()
        },
    )
}

fn agent_of_atlas() -> CardDefinition {
    creature_card(
        "msh.agent_of_atlas",
        "a9db550e-ed1f-4973-a7f5-ec2e6adb8e6b",
        "Agent of Atlas",
        "{1}{W}",
        &["Human", "Spy", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::prowess()],
            text_box: "Prowess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn.)".into(),
            ..Default::default()
        },
    )
}

fn agents_of_hydra() -> CardDefinition {
    creature_card(
        "msh.agents_of_hydra",
        "857fef2e-df1f-4ec6-a262-f6fa52389cf9",
        "Agents of HYDRA",
        "{1}{B}",
        &["Human", "Spy", "Villain"],
        (1, 1),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: None,
                program: vec![Effect::create_tokens("token.villain", 1)].into(),
            }],
            text_box: "When this creature dies, create a 2/1 black Villain creature token with menace. (It can't be blocked except by two or more creatures.)".into(),
            ..Default::default()
        },
    )
}

fn agents_of_shield() -> CardDefinition {
    creature_card(
        "msh.agents_of_shield",
        "d9b5e156-0764-44e0-b0c7-de2561ea9e04",
        "Agents of S.H.I.E.L.D.",
        "{2}{W}",
        &["Human", "Spy", "Hero"],
        (2, 4),
        PrintedCharacteristics {
            abilities: vec![your_creature_attacks_alone(vec![Effect::until_end_of_turn(
                ObjectSelector::Triggering,
                Modification::pump(1, 1),
            )])],
            text_box: "Whenever a creature you control attacks alone, that creature gets +1/+1 until end of turn.".into(),
            ..Default::default()
        },
    )
}

fn black_widow_double_agent() -> CardDefinition {
    legendary_creature(
        "msh.black_widow_double_agent",
        "aa8dbbb9-36a5-48e0-9e30-aeed0fb5d522",
        "Black Widow, Double Agent",
        "{1}{W}{B}",
        &["Human", "Hero", "Villain"],
        (3, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![your_creature_attacks_alone(vec![Effect::until_end_of_turn(
                ObjectSelector::Triggering,
                Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike, Keyword::Menace])),
            )])],
            text_box: "Deathtouch\nWhenever a creature you control attacks alone, it gains first strike and menace until end of turn. (It can't be blocked except by two or more creatures.)".into(),
            ..Default::default()
        },
    )
}

fn futurist_forge() -> CardDefinition {
    CardDefinition {
        key: "msh.futurist_forge",
        scryfall_id: "a50feebf-c660-43f1-9fae-75294703b346",
        printed: PrintedCharacteristics {
            name: "Futurist Forge".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Artifact]),
            abilities: vec![Ability::enters(vec![Effect::draw_cards(1.into())])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{U}"),
                costs: vec![PaymentCost::source(How::Sacrificed)],
                effects: vec![Effect::draw_cards(2.into())],
                ..Default::default()
            }],
            text_box: "When this artifact enters, draw a card.\n{3}{U}, Sacrifice this artifact: Draw two cards.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ghost_spectral_saboteur() -> CardDefinition {
    legendary_creature(
        "msh.ghost_spectral_saboteur",
        "c22bb4d5-6b6f-4c43-b005-48ae4042739d",
        "Ghost, Spectral Saboteur",
        "{2}{U/B}",
        &["Human", "Rogue", "Villain"],
        (2, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash]),
            statics: vec![StaticAbility::restriction(
                StaticScope::This,
                Restriction::CantBeBlocked,
            )],
            text_box: "Flash\nIntangibility — Ghost can't be blocked.".into(),
            ..Default::default()
        },
    )
}

fn guerrilla_gorilla() -> CardDefinition {
    let target = TargetSpec::from(ObjectClause::permanent(CardPredicate {
        any_of: vec![
            CardPredicate {
                card_type: Some(CardType::Artifact),
                ..CardPredicate::noncreature()
            },
            CardPredicate {
                card_type: Some(CardType::Enchantment),
                ..CardPredicate::noncreature()
            },
        ],
        ..Default::default()
    }));
    creature_card(
        "msh.guerrilla_gorilla",
        "af6bc9d2-5783-489a-8963-af65f54f4f17",
        "Guerrilla Gorilla",
        "{1}{G}",
        &["Ape", "Soldier", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions::sorcery(),
                costs: vec![PaymentCost::source(How::Sacrificed)],
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(target.clone()),
                    effects: vec![Effect::destroy(ObjectSelector::Target(target))],
                }],
                ..Default::default()
            }],
            text_box: "Reach\nSacrifice this creature: Destroy target noncreature artifact or noncreature enchantment. Activate only as a sorcery.".into(),
            ..Default::default()
        },
    )
}

fn hero_in_training() -> CardDefinition {
    creature_card(
        "msh.hero_in_training",
        "105a937b-289c-47b5-96a4-654c697bbb7d",
        "Hero in Training",
        "{2}{W}",
        &["Human", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![
                Effect::draw_cards(1.into()),
                Effect::If {
                    condition: Condition::compare(
                        ObjectSelector::each_other_you_control(hero()).count(),
                        CompareOp::Ge,
                        1,
                    ),
                    then: vec![Effect::gain_life(2)],
                    otherwise: vec![],
                },
            ])],
            text_box: "When this creature enters, draw a card. If you control another Hero, you gain 2 life.".into(),
            ..Default::default()
        },
    )
}

fn hire_a_crew() -> CardDefinition {
    instant_spell(
        "msh.hire_a_crew",
        "50a6aa80-79a3-46f3-9cc1-5bf663b64976",
        "Hire a Crew",
        "{2}{R}",
        "Create a 2/1 black Villain creature token with menace, then creatures you control get +1/+0 until end of turn. (A creature with menace can't be blocked except by two or more creatures.)",
        vec![
            Effect::create_tokens("token.villain", 1),
            Effect::until_end_of_turn(
                ObjectSelector::each_you_control(CardPredicate::creature()),
                Modification::pump(1, 0),
            ),
        ],
    )
}

fn hydra_infiltration() -> CardDefinition {
    let opponent = TargetSpec::opponent();
    CardDefinition {
        key: "msh.hydra_infiltration",
        scryfall_id: "c2e446e1-e384-4d5f-8099-544f78c08510",
        printed: PrintedCharacteristics {
            name: "HYDRA Infiltration".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::enters(vec![on_target(
                    opponent.clone(),
                    vec![Effect::ForPlayer {
                        player: PlayerSelector::Target(Box::new(opponent.clone())),
                        effects: vec![Effect::Discard {
                            what: ObjectSelector::You,
                            count: 2.into(),
                        }],
                    }],
                )]),
                your_creature_attacks_alone(vec![on_target(
                    opponent.clone(),
                    vec![
                        Effect::LoseLife {
                            player: PlayerSelector::Target(Box::new(opponent)),
                            amount: 1.into(),
                        },
                        Effect::gain_life(1),
                    ],
                )]),
            ],
            text_box: "When this enchantment enters, target opponent discards two cards.\nWhenever a creature you control attacks alone, target opponent loses 1 life and you gain 1 life.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn kree_commandos() -> CardDefinition {
    creature_card(
        "msh.kree_commandos",
        "401f9ccf-f30c-4777-9a5b-4c340e724fff",
        "Kree Commandos",
        "{2}{W}",
        &["Kree", "Soldier", "Villain"],
        (2, 1),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            abilities: vec![Ability::prowess()],
            text_box: "Flying, vigilance\nProwess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn.)".into(),
            ..Default::default()
        },
    )
}

fn arc_reactor() -> CardDefinition {
    CardDefinition {
        key: "msh.arc_reactor",
        scryfall_id: "339acb17-4b8e-4836-9cc5-8a0a946ebc73",
        printed: PrintedCharacteristics {
            name: "Arc Reactor".into(),
            mana_cost: Some(ManaCost::parse("{5}")),
            types: CardTypes::new([CardType::Artifact]),
            additional_costs: vec![AdditionalCost::Improvise],
            mana_abilities: vec![ManaAbility { mana: Mana::parse("CCC") }],
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            text_box: "Improvise (Your artifacts can help cast this spell. Each artifact you tap after you're done activating mana abilities pays for {1}.)\nThis artifact enters tapped.\n{T}: Add {C}{C}{C}.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wakandan_royal_guard() -> CardDefinition {
    let target = TargetSpec::creature();
    CardDefinition {
        key: "msh.wakandan_royal_guard",
        scryfall_id: "9bf0b1e9-32b5-4591-8dd2-6b5f9768c72d",
        printed: PrintedCharacteristics {
            name: "Wakandan Royal Guard".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into(), "Hero".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(target.clone()),
                    effects: vec![Effect::If {
                        condition: Condition::TargetMatches {
                            whose: Whose::ANY,
                            another: true,
                            predicate: hero(),
                        },
                        then: vec![Effect::put_counters(
                            ObjectSelector::Target(target.clone()),
                            CounterKind::PlusOnePlusOne,
                            2,
                        )],
                        otherwise: vec![Effect::put_counters(
                            ObjectSelector::Target(target),
                            CounterKind::PlusOnePlusOne,
                            1,
                        )],
                    }],
                }],
            )],
            text_box: "Vigilance\nWhen this creature enters, put a +1/+1 counter on target creature. If that creature is another Hero, put two +1/+1 counters on it instead.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn artifact() -> CardPredicate {
    CardPredicate {
        card_type: Some(CardType::Artifact),
        ..Default::default()
    }
}

fn legendary_creature(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    subtypes: &[&str],
    pt: (i32, i32),
    printed: PrintedCharacteristics,
) -> CardDefinition {
    let mut card = creature_card(key, scryfall_id, name, cost, subtypes, pt, printed);
    card.printed.supertypes = vec!["Legendary".into()];
    card
}

fn creature_card(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    subtypes: &[&str],
    pt: (i32, i32),
    mut printed: PrintedCharacteristics,
) -> CardDefinition {
    printed.name = name.into();
    printed.mana_cost = Some(ManaCost::parse(cost));
    printed.types.types.insert(CardType::Creature);
    printed.subtypes = subtypes.iter().map(|s| s.to_string()).collect();
    printed.power = Some(pt.0);
    printed.toughness = Some(pt.1);
    CardDefinition {
        key,
        scryfall_id,
        printed,
        ..Default::default()
    }
}

fn attacks_alone(subject: TriggerSubject) -> TriggerCondition {
    TriggerCondition::Attacks {
        subject,
        per: Per::Object,
        attackers: AttackSize::Alone,
        attacked: Actor::AnyPlayer,
        attacked_kind: Default::default(),
        nth: None,
    }
}

fn luke_cage_power_man() -> CardDefinition {
    legendary_creature(
        "msh.luke_cage_power_man",
        "3b72c9e9-1cb2-4374-873a-53af293d86d0",
        "Luke Cage, Power Man",
        "{3}{W}",
        &["Human", "Hero"],
        (2, 5),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: attacks_alone(TriggerSubject::This),
                intervening_if: None,
                program: vec![
                    Effect::until_end_of_turn(ObjectSelector::This, Modification::pump(2, 0)),
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
                    ),
                ]
                .into(),
            }],
            text_box: "Unbreakable Skin — Whenever Luke Cage attacks alone, he gets +2/+0 and gains indestructible until end of turn. (Damage and effects that say \"destroy\" don't destroy him.)".into(),
            ..Default::default()
        },
    )
}

fn machinesmith_automaton() -> CardDefinition {
    CardDefinition {
        key: "msh.machinesmith_automaton",
        scryfall_id: "802e663e-9529-46da-8af4-eb9ca07971b1",
        printed: PrintedCharacteristics {
            name: "Machinesmith Automaton".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Robot".into(), "Villain".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::another_you_control(artifact()), per: managym_state::ability::Per::Object, },
                intervening_if: None,
                program: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )]
                .into(),
            }],
            text_box: "Trample\nWhenever another artifact you control enters, put a +1/+1 counter on this creature.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn madame_hydra() -> CardDefinition {
    legendary_creature(
        "msh.madame_hydra",
        "e94ccedb-1d27-4098-8823-d8d99b30387c",
        "Madame Hydra",
        "{2}{B}{R}",
        &["Human", "Villain"],
        (2, 3),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Casts {
                    owner: Default::default(),
                    who: Actor::You,
                    predicate: CardPredicate::subtype("Villain"),
                    nth: None,
                    targets: managym_state::ability::SpellTargetFilter::Any, cast_from: None, },
                intervening_if: None,
                program: vec![Effect::create_tokens("token.villain", 1)].into(),
            }],
            text_box: "Whenever you cast a Villain spell, create a 2/1 black Villain creature token with menace. (It can't be blocked except by two or more creatures.)".into(),
            ..Default::default()
        },
    )
}

fn okoye_dora_milaje_leader() -> CardDefinition {
    legendary_creature(
        "msh.okoye_dora_milaje_leader",
        "2c89acf5-20f0-4441-b96f-2c5cacd685fb",
        "Okoye, Dora Milaje Leader",
        "{3}{W}",
        &["Human", "Warrior", "Hero"],
        (3, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.soldier_1_1_w",
                2,
            )])],
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::you_control(CardPredicate {
                    token: true,
                    attacking: true,
                    ..CardPredicate::creature()
                }),
                condition: None,
                keywords: Keywords::of(&[Keyword::FirstStrike]),
            })],
            text_box: "When Okoye enters, create two 1/1 white Soldier creature tokens.\nAttacking creature tokens you control have first strike.".into(),
            ..Default::default()
        },
    )
}

fn panther_pounce() -> CardDefinition {
    let creature = TargetSpec::creature();
    CardDefinition {
        key: "msh.panther_pounce",
        scryfall_id: "4122ae40-800d-4b6b-93c9-aa503c33f1a9",
        printed: PrintedCharacteristics {
            name: "Panther Pounce".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                on_target(
                    TargetSpec::player(),
                    vec![Effect::ForPlayer {
                        player: PlayerSelector::Target(Box::new(TargetSpec::player())),
                        effects: vec![Effect::create_tokens("token.clue", 1)],
                    }],
                ),
                on_target(
                    creature.clone(),
                    vec![
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(creature.clone()),
                            Modification::pump(1, 0),
                        ),
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(creature.clone()),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                        ),
                        Effect::untap(ObjectSelector::Target(creature)),
                    ],
                ),
            ],
            text_box: "Target player investigates. Target creature gets +1/+0 and gains flying until end of turn. Untap it. (To investigate, create a Clue token. It's an artifact with \"{2}, Sacrifice this token: Draw a card.\")".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn patriot_shield_wielder() -> CardDefinition {
    let ally = TargetSpec::creature_you_control();
    legendary_creature(
        "msh.patriot_shield_wielder",
        "1467d7c9-00d8-43f1-b4e7-a279d2b10503",
        "Patriot, Shield Wielder",
        "{1}{W}",
        &["Human", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::another(ally.clone()),
                    effects: vec![
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(ally.clone()),
                            Modification::pump(2, 0),
                        ),
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(ally),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
                        ),
                    ],
                }],
                ..Default::default()
            }],
            text_box: "{2}, {T}: Another target creature you control gets +2/+0 and gains hexproof until end of turn. (It can't be the target of spells or abilities your opponents control.)".into(),
            ..Default::default()
        },
    )
}

fn project_deathlok_soldier() -> CardDefinition {
    CardDefinition {
        key: "msh.project_deathlok_soldier",
        scryfall_id: "5c21a120-4ec7-46ec-974a-2204edb92abb",
        printed: PrintedCharacteristics {
            name: "Project Deathlok Soldier".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Zombie".into(), "Soldier".into()],
            power: Some(1),
            toughness: Some(2),
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{2}{B}"),
                effects: vec![Effect::return_to_hand(ObjectSelector::This)],
                ..Default::default()
            }],
            text_box: "{2}{B}: Return this card from your graveyard to your hand.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn pym_particles() -> CardDefinition {
    let creature = TargetSpec::creature();
    CardDefinition {
        key: "msh.pym_particles",
        scryfall_id: "928dfa54-1ead-4eff-a538-36cb94f05b78",
        printed: PrintedCharacteristics {
            name: "Pym Particles".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![on_target(
                creature.clone(),
                vec![
                    Effect::until_end_of_turn(
                        ObjectSelector::Target(creature.clone()),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Vigilance])),
                    ),
                    Effect::until_end_of_turn(
                        ObjectSelector::Target(creature),
                        Modification::Restriction(Restriction::CantBeBlocked),
                    ),
                    Effect::draw_cards(1.into()),
                ],
            )],
            text_box: "Target creature gains vigilance until end of turn and can't be blocked this turn.\nDraw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn quake_agent_of_shield() -> CardDefinition {
    let target = TargetSpec::permanent(CardPredicate {
        any_of: vec![
            CardPredicate::creature(),
            CardPredicate {
                card_type: Some(CardType::Land),
                ..Default::default()
            },
        ],
        ..Default::default()
    });
    legendary_creature(
        "msh.quake_agent_of_shield",
        "92dad216-ef8e-4af2-a3c6-1d215721c478",
        "Quake, Agent of S.H.I.E.L.D.",
        "{2}{W}",
        &["Inhuman", "Spy", "Hero"],
        (3, 3),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Casts {
                    owner: Default::default(),
                    who: Actor::You,
                    predicate: CardPredicate::noncreature(),
                    nth: None,
                    targets: managym_state::ability::SpellTargetFilter::Any, cast_from: None, },
                intervening_if: None,
                program: vec![on_target(
                    target.clone(),
                    vec![Effect::tap(ObjectSelector::Target(target))],
                )]
                .into(),
            }],
            text_box: "Seismic Takedown — Whenever you cast a noncreature spell, tap target creature or land.".into(),
            ..Default::default()
        },
    )
}

fn shield_deployment_drone() -> CardDefinition {
    CardDefinition {
        key: "msh.shield_deployment_drone",
        scryfall_id: "c3d0f02f-dfaf-47b6-8053-514417f4dfe2",
        printed: PrintedCharacteristics {
            name: "S.H.I.E.L.D. Deployment Drone".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Robot".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.soldier_1_1_w",
                1,
            )])],
            text_box:
                "Flying\nWhen this creature enters, create a 1/1 white Soldier creature token."
                    .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn equipment_card(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    equip: &str,
    mut printed: PrintedCharacteristics,
) -> CardDefinition {
    printed.name = name.into();
    printed.mana_cost = Some(ManaCost::parse(cost));
    printed.types = CardTypes::new([CardType::Artifact]);
    printed.subtypes = vec!["Equipment".into()];
    printed.activated_abilities = vec![ActivatedAbilityDefinition::equip(ManaCost::parse(equip))];
    CardDefinition {
        key,
        scryfall_id,
        printed,
        ..Default::default()
    }
}

fn shield_spy_kit() -> CardDefinition {
    equipment_card(
        "msh.shield_spy_kit",
        "4938e23f-b5da-493b-9904-af61a3733ba0",
        "S.H.I.E.L.D. Spy Kit",
        "{W}",
        "{1}",
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::pump(1, 1)],
            )],
            abilities: vec![Ability::Triggered {
                condition: attacks_alone(TriggerSubject::Attached),
                intervening_if: None,
                program: vec![
                    Effect::untap(ObjectSelector::Triggering),
                    Effect::Scry { count: 1 },
                ]
                .into(),
            }],
            text_box: "Equipped creature gets +1/+1.\nWhenever equipped creature attacks alone, untap it and scry 1. (Look at the top card of your library. You may put that card on the bottom.)\nEquip {1} ({1}: Attach to target creature you control. Equip only as a sorcery.)".into(),
            ..Default::default()
        },
    )
}

fn stark_industries_executive() -> CardDefinition {
    CardDefinition {
        key: "msh.stark_industries_executive",
        scryfall_id: "709ffd07-706c-471f-b74d-4637afa11686",
        printed: PrintedCharacteristics {
            name: "Stark Industries Executive".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Advisor".into()],
            power: Some(1),
            toughness: Some(2),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::create_tokens("token.treasure", 1)],
                ..Default::default()
            }],
            text_box: "{2}, {T}: Create a Treasure token. (It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// "When this Equipment enters, attach it to target creature you control.
/// [extra]" on a Flash Equipment.
fn flash_attach_equipment(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    equip: &str,
    pump: (i32, i32),
    extra: impl FnOnce(ObjectSelector) -> Effect,
    text_box: &str,
) -> CardDefinition {
    let creature = ObjectSelector::Target(TargetSpec::creature_you_control());
    equipment_card(
        key,
        scryfall_id,
        name,
        cost,
        equip,
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::enters(vec![
                Effect::attach(creature.clone()),
                extra(creature),
            ])],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::pump(pump.0, pump.1)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn stolen_stark_tech() -> CardDefinition {
    flash_attach_equipment(
        "msh.stolen_stark_tech",
        "db4557ad-4141-4dae-870e-a587506f4914",
        "Stolen Stark Tech",
        "{1}{B}",
        "{1}",
        (1, 0),
        |creature| {
            Effect::until_end_of_turn(
                creature,
                Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
            )
        },
        "Flash\nWhen this Equipment enters, attach it to target creature you control. That creature gains indestructible until end of turn. (Damage and effects that say \"destroy\" don't destroy it.)\nEquipped creature gets +1/+0.\nEquip {1} ({1}: Attach to target creature you control. Equip only as a sorcery.)",
    )
}

fn super_suit() -> CardDefinition {
    flash_attach_equipment(
        "msh.super_suit",
        "e87f3a26-c2e5-47c7-b19d-bc01cb794805",
        "Super Suit",
        "{1}{U}",
        "{2}",
        (1, 2),
        Effect::untap,
        "Flash\nWhen this Equipment enters, attach it to target creature you control. Untap that creature.\nEquipped creature gets +1/+2.\nEquip {2} ({2}: Attach to target creature you control. Equip only as a sorcery.)",
    )
}

fn super_skrull() -> CardDefinition {
    let activated = |cost: &str, effects: Vec<Effect>| ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse(cost),
        effects,
        ..Default::default()
    };
    legendary_creature(
        "msh.super_skrull",
        "11fc8221-756a-4919-9272-38793e9c1ad9",
        "Super-Skrull",
        "{1}{B}{B}{B}",
        &["Skrull", "Shapeshifter", "Villain"],
        (4, 5),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            activated_abilities: vec![
                activated("{2}{W}", vec![Effect::create_tokens("token.wall_0_4_defender", 1)]),
                activated(
                    "{3}{G}",
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::pump(4, 4),
                    )],
                ),
                activated(
                    "{4}{R}",
                    vec![on_target(
                        TargetSpec::creature(),
                        vec![Effect::deal_damage(
                            4,
                            ObjectSelector::Target(TargetSpec::creature()),
                        )],
                    )],
                ),
                activated(
                    "{5}{U}",
                    vec![on_target(
                        TargetSpec::player(),
                        vec![Effect::ForPlayer {
                            player: PlayerSelector::Target(Box::new(TargetSpec::player())),
                            effects: vec![Effect::draw_cards(4.into())],
                        }],
                    )],
                ),
            ],
            text_box: "Flying\n{2}{W}: Create a 0/4 colorless Wall creature token with defender.\n{3}{G}: Super-Skrull gets +4/+4 until end of turn.\n{4}{R}: Super-Skrull deals 4 damage to target creature.\n{5}{U}: Target player draws four cards.".into(),
            ..Default::default()
        },
    )
}

fn the_coming_of_galactus() -> CardDefinition {
    let nonland = TargetSpec::permanent(CardPredicate::nonland());
    let lose_two = || {
        vec![Effect::LoseLife {
            player: PlayerSelector::EachOpponent,
            amount: 2.into(),
        }]
    };
    CardDefinition {
        key: "msh.the_coming_of_galactus",
        scryfall_id: "04a38b92-619e-4fe8-b0cb-6fa31f0824ff",
        printed: PrintedCharacteristics {
            name: "The Coming of Galactus".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(
                    1,
                    vec![up_to_one(
                        nonland.clone(),
                        vec![Effect::destroy(ObjectSelector::Target(nonland))],
                    )],
                ),
                Ability::chapter(2, lose_two()),
                Ability::chapter(3, lose_two()),
                Ability::chapter(4, vec![Effect::create_tokens("token.galactus", 1)]),
            ],
            text_box: "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after IV.)\nI — Destroy up to one target nonland permanent.\nII, III — Each opponent loses 2 life.\nIV — Create Galactus, a legendary 16/16 black Elder Alien creature token with flying, trample, and \"Whenever Galactus attacks, destroy target land.\"".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_sentry_golden_guardian() -> CardDefinition {
    legendary_creature(
        "msh.the_sentry_golden_guardian",
        "3f56c0e7-5b07-48e3-b0ca-5d09ddc8de9a",
        "The Sentry, Golden Guardian",
        "{3}{W}",
        &["Human", "Hero"],
        (5, 5),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance, Keyword::Indestructible]),
            abilities: vec![Ability::enters(vec![on_target(
                TargetSpec::opponent(),
                vec![Effect::ForPlayer {
                    player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                    effects: vec![Effect::create_tokens("token.the_void", 1)],
                }],
            )])],
            text_box: "Flying, vigilance, indestructible\nWhen The Sentry enters, target opponent creates The Void, a legendary 5/5 black Horror Villain creature token with flying, indestructible, and \"The Void attacks each combat if able.\"".into(),
            ..Default::default()
        },
    )
}

fn the_unbeatable_squirrel_girl() -> CardDefinition {
    let squirrels = ObjectSelector::each_you_control(CardPredicate::subtype("Squirrel")).count();
    legendary_creature(
        "msh.the_unbeatable_squirrel_girl",
        "d8b94ebb-0b3a-4e68-8c0c-3a61ac32f3ef",
        "The Unbeatable Squirrel Girl",
        "{1}{G}{G}{G}",
        &["Squirrel", "Human", "Hero"],
        (4, 4),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::AnyOf(vec![
                    TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This, per: managym_state::ability::Per::Object, },
                    TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                ]),
                intervening_if: None,
                program: vec![Effect::create_tokens("token.squirrel_1_1_g", 1)].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{G}{G}{G}"),
                effects: vec![Effect::create_tokens("token.squirrel_1_1_g", squirrels)],
                ..Default::default()
            }],
            text_box: "Do You Like Squirrels? — Whenever The Unbeatable Squirrel Girl enters or attacks, create a 1/1 green Squirrel creature token.\nI LOVE Squirrels! — {1}{G}{G}{G}: Create X 1/1 green Squirrel creature tokens, where X is the number of Squirrels you control.".into(),
            ..Default::default()
        },
    )
}

fn us_agent_john_walker() -> CardDefinition {
    legendary_creature(
        "msh.us_agent_john_walker",
        "35e11911-799c-4d82-9109-3ca27964bef0",
        "U.S.Agent, John Walker",
        "{3}{W/B}",
        &["Human", "Soldier", "Hero"],
        (3, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![
                Effect::create_tokens("token.sturdy_shield", 1),
                Effect::Attach {
                    attachment: ObjectSelector::CreatedThisWay,
                    what: ObjectSelector::This,
                    optional: false,
                },
            ])],
            text_box: "When U.S.Agent enters, create a colorless Equipment artifact token named Sturdy Shield with \"Equipped creature gets +1/+2\" and equip {2}. Attach it to U.S.Agent.".into(),
            ..Default::default()
        },
    )
}

fn vibranium_energy_daggers() -> CardDefinition {
    equipment_card(
        "msh.vibranium_energy_daggers",
        "4fe5952d-f50f-443a-b960-657fc4bc1965",
        "Vibranium Energy Daggers",
        "{1}",
        "{3}",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Indestructible]),
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::pump(2, 2)],
            )],
            text_box: "Indestructible (Effects that say \"destroy\" don't destroy this Equipment.)\nEquipped creature gets +2/+2.\nEquip {3} ({3}: Attach to target creature you control. Equip only as a sorcery.)".into(),
            ..Default::default()
        },
    )
}

fn yellowjacket_heartless_marauder() -> CardDefinition {
    legendary_creature(
        "msh.yellowjacket_heartless_marauder",
        "d8f91212-2ff5-4024-8f14-86bb5c4a9754",
        "Yellowjacket, Heartless Marauder",
        "{1}{B}",
        &["Human", "Rogue", "Villain"],
        (1, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::another_you_control(CardPredicate::subtype("Villain")), per: managym_state::ability::Per::Object, },
                intervening_if: None,
                program: vec![
                    Effect::until_end_of_turn(ObjectSelector::This, Modification::pump(1, 0)),
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Lifelink])),
                    ),
                ]
                .into(),
            }],
            text_box: "Flying\nWhenever another Villain you control enters, Yellowjacket gets +1/+0 and gains lifelink until end of turn.".into(),
            ..Default::default()
        },
    )
}

fn armor_wars() -> CardDefinition {
    let artifacts = || CardPredicate::card_type(CardType::Artifact);
    let opponent = TargetSpec::opponent();
    CardDefinition {
        key: "msh.armor_wars",
        scryfall_id: "11a13397-1d31-4257-87c2-a757a751c601",
        printed: PrintedCharacteristics {
            name: "Armor Wars".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(
                    1,
                    vec![Effect::choose_one(vec![
                        vec![
                            Effect::draw_cards(
                                ObjectSelector::each_you_control(artifacts()).count(),
                            ),
                            // "If you do": a draw of zero cards gives opponents nothing.
                            Effect::If {
                                condition: Condition::at_least(EffectValue::CardsDrawnThisWay, 1),
                                then: vec![Effect::DrawCards {
                                    who: PlayerSelector::EachOpponent,
                                    count: 1.into(),
                                }],
                                otherwise: vec![],
                            },
                        ],
                        vec![],
                    ])],
                ),
                Ability::chapter(
                    2,
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::You,
                        Modification::SpellCost(std::sync::Arc::new(CostModification::reduce(
                            CostSubject::spells(artifacts()),
                            1,
                        ))),
                    )],
                ),
                Ability::chapter(
                    3,
                    vec![on_target(
                        opponent.clone(),
                        vec![Effect::DealDamageToPlayer {
                            player: PlayerSelector::Target(Box::new(opponent)),
                            amount: EffectValue::Property {
                                of: Box::new(ObjectSelector::each_you_control(artifacts())),
                                property: ObjectProperty::ManaValue,
                                aggregate: Aggregate::Max,
                            },
                            by: Some(ObjectSelector::This),
                        }],
                    )],
                ),
            ],
            text_box: "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after III.)\nI \u{2014} You may draw a card for each artifact you control. If you do, each opponent draws a card.\nII \u{2014} Artifact spells you cast this turn cost {1} less to cast.\nIII \u{2014} This Saga deals X damage to target opponent, where X is the greatest mana value among artifacts you control.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn world_war_hulk() -> CardDefinition {
    let red_or_green_creature = CardPredicate {
        card_type: Some(CardType::Creature),
        colors_any: vec![Color::Red, Color::Green],
        ..Default::default()
    };
    let mine = || TargetSpec::creature_you_control();
    CardDefinition {
        key: "msh.world_war_hulk",
        scryfall_id: "51524f8a-030c-4522-bfc0-d55c2c7c9326",
        printed: PrintedCharacteristics {
            name: "World War Hulk".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(
                    1,
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::You,
                        Modification::NextSpellFree(Box::new(red_or_green_creature)),
                    )],
                ),
                Ability::chapter(
                    2,
                    vec![on_target(
                        mine(),
                        vec![Effect::put_counters(
                            ObjectSelector::Target(mine()),
                            CounterKind::PlusOnePlusOne,
                            3,
                        )],
                    )],
                ),
                Ability::chapter(
                    3,
                    vec![on_target(
                        mine(),
                        vec![
                            Effect::until_end_of_turn(
                                ObjectSelector::Target(mine()),
                                Modification::ModifyPt {
                                    power: ObjectSelector::Target(mine())
                                        .property(ObjectProperty::Power, Aggregate::Sum),
                                    toughness: ObjectSelector::Target(mine())
                                        .property(ObjectProperty::Toughness, Aggregate::Sum),
                                },
                            ),
                            Effect::until_end_of_turn(
                                ObjectSelector::Target(mine()),
                                Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                            ),
                        ],
                    )],
                ),
            ],
            text_box: "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after III.)\nI \u{2014} The next red or green creature spell you cast this turn can be cast without paying its mana cost.\nII \u{2014} Put three +1/+1 counters on target creature you control.\nIII \u{2014} Choose target creature you control. Until end of turn, double its power and toughness and it gains trample.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn avengers_under_siege() -> CardDefinition {
    let villains = || CardPredicate::subtype("Villain");
    let non_villain_creatures = CardPredicate {
        none_of: vec![villains()],
        ..CardPredicate::creature()
    };
    CardDefinition {
        key: "msh.avengers_under_siege",
        scryfall_id: "3c379a3f-bde1-4dc1-9843-afcb5f40792f",
        printed: PrintedCharacteristics {
            name: "Avengers: Under Siege".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(1, vec![Effect::create_tokens("token.villain", 2)]),
                Ability::chapter(
                    2,
                    vec![
                        Effect::DealDamage {
                            amount: 2.into(),
                            what: ObjectSelector::each(ObjectClause::permanent(non_villain_creatures)),
                            by: Some(ObjectSelector::This),
                        },
                        Effect::DealDamageToPlayer {
                            player: PlayerSelector::EachOpponent,
                            amount: 2.into(),
                            by: Some(ObjectSelector::This),
                        },
                    ],
                ),
                Ability::chapter(
                    3,
                    vec![Effect::create_tokens(
                        "token.treasure",
                        ObjectSelector::each_you_control(villains()).count(),
                    )],
                ),
            ],
            text_box: "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after III.)\nI \u{2014} Create two 2/1 black Villain creature tokens with menace.\nII \u{2014} This Saga deals 2 damage to each non-Villain creature and each opponent.\nIII \u{2014} Create a Treasure token for each Villain you control.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn captain_americas_shield() -> CardDefinition {
    equipment_card(
        "msh.captain_americas_shield",
        "4b5433ac-0d36-4472-bf8b-d22f0ffd367b",
        "Captain America's Shield",
        "{2}",
        "{2}",
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            keywords: Keywords::of(&[Keyword::Indestructible]),
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::pump(0, 8),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Vigilance])),
                ],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::Attached, Per::Object),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature_opponent_controls()),
                    effects: vec![Effect::tap(ObjectSelector::Target(
                        TargetSpec::creature_opponent_controls(),
                    ))],
                }]
                .into(),
            }],
            text_box: "Indestructible\nEquipped creature gets +0/+8 and has vigilance.\nWhenever equipped creature attacks, tap target creature defending player controls.\nEquip {2}".into(),
            ..Default::default()
        },
    )
}

fn falcons_wing_harness() -> CardDefinition {
    equipment_card(
        "msh.falcons_wing_harness",
        "20e93f86-9e20-4e08-9bf7-ae6ebebf6876",
        "Falcon's Wing Harness",
        "{1}{U}",
        "{2}{U}",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::attach(ObjectSelector::Target(
                TargetSpec::creature_you_control(),
            ))])],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::pump(1, 1),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                    Modification::GrantStatic(Box::new(StaticAbility::Ward(PaymentCost::Mana(
                        ManaCost::parse("{1}"),
                    )))),
                ],
            )],
            text_box: "When this Equipment enters, attach it to target creature you control.\nEquipped creature gets +1/+1 and has flying and ward {1}. (Whenever equipped creature becomes the target of a spell or ability an opponent controls, counter it unless that player pays {1}.)\nEquip {2}{U} ({2}{U}: Attach to target creature you control. Equip only as a sorcery.)".into(),
            ..Default::default()
        },
    )
}

fn mister_fantastic_reed_richards() -> CardDefinition {
    legendary_creature(
        "msh.mister_fantastic_reed_richards",
        "6fa1c908-68cb-4832-b972-f9efe7d55cdb",
        "Mister Fantastic, Reed Richards",
        "{3}{U}",
        &["Human", "Scientist", "Hero"],
        (2, 4),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::you_control(CardPredicate {
                        token: true,
                        ..Default::default()
                    }),
                    per: Per::Batch,
                },
                intervening_if: None,
                program: vec![Effect::choose_one(vec![
                    vec![Effect::draw_cards(1.into())],
                    vec![],
                ])]
                .into(),
            }],
            text_box: "Reach\nWhenever one or more tokens you control enter, you may draw a card."
                .into(),
            ..Default::default()
        },
    )
}

fn invisible_woman_sue_storm() -> CardDefinition {
    legendary_creature(
        "msh.invisible_woman_sue_storm",
        "2f80394b-2f7e-40a7-8203-720bcf39d71b",
        "Invisible Woman, Sue Storm",
        "{4}{W}",
        &["Human", "Hero"],
        (2, 5),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Lifelink]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::PutsCountersOn {
                    who: Actor::You,
                    kind: Some(CounterKind::PlusOnePlusOne),
                    subject: TriggerSubject::another_you_control(hero()),
                    per: Per::Batch,
                },
                intervening_if: None,
                program: vec![Effect::choose_one(vec![
                    vec![Effect::create_tokens("token.wall_0_4_defender", 1)],
                    vec![],
                ])]
                .into(),
            }],
            text_box: "Lifelink\nWhenever you put one or more +1/+1 counters on one or more other Heroes you control, you may create a 0/4 colorless Wall creature token with defender.".into(),
            ..Default::default()
        },
    )
}

fn the_thing_ben_grimm() -> CardDefinition {
    legendary_creature(
        "msh.the_thing_ben_grimm",
        "3f1933a8-046f-471a-afcf-cfb08ca0d239",
        "The Thing, Ben Grimm",
        "{5}{G}",
        &["Human", "Hero"],
        (7, 7),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsDamage {
                    kind: managym_state::ability::DamageKind::Any,
                    source: TriggerSubject::you_control(hero()),
                    to: managym_state::ability::DamageRecipientFilter::Player(Actor::AnyPlayer),
                    per: Per::Batch,
                },
                intervening_if: None,
                program: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    2,
                )]
                .into(),
            }],
            text_box: "Trample\nWhenever one or more Heroes you control deal damage to a player, put two +1/+1 counters on The Thing.".into(),
            ..Default::default()
        },
    )
}

fn wolverine_fierce_fighter() -> CardDefinition {
    legendary_creature(
        "msh.wolverine_fierce_fighter",
        "c1c7aa22-51b0-45ee-9a8e-5493a1820d8c",
        "Wolverine, Fierce Fighter",
        "{2}{R}{G}",
        &["Mutant", "Berserker", "Hero"],
        (3, 5),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Haste]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        another: true,
                        ..TargetRequirement::up_to(1, TargetSpec::permanent(CardPredicate::creature()))
                    },
                    effects: vec![Effect::Fight {
                        first: ObjectSelector::This,
                        second: ObjectSelector::Target(TargetSpec::permanent(CardPredicate::creature())),
                    }],
                }])],
            replacement_effects: vec![ReplacementEffect::ModifyDamage {
                source: DamageSource::any(),
                recipient: DamageRecipient::This,
                combat: None,
                transform: DamageTransform::HealPriorDamage,
            }],
            text_box: "Haste\nWhen Wolverine enters, he fights up to one other target creature.\nIf damage would be dealt to Wolverine, instead that damage is dealt, but all other damage already dealt to him is healed.".into(),
            ..Default::default()
        },
    )
}

fn shang_chi_master_of_kung_fu() -> CardDefinition {
    legendary_creature(
        "msh.shang_chi_master_of_kung_fu",
        "2edbb62f-ad45-4422-850b-68dcc18b4c73",
        "Shang-Chi, Master of Kung Fu",
        "{1}{G}",
        &["Human", "Warrior", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            statics: vec![StaticAbility::ActivateAbilitiesAsThoughHaste(CardPredicate::creature())],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::AddOneColorManaValue {
                    amount: 2.into(),
                    chosen_color: false,
                    creature_purposes: vec![],
                    restriction: Some(ManaRestriction::only_predicates(
                        [SpendPredicate::activated(CardPredicate::creature())].into(),
                    )),
                }],
                ..Default::default()
            }],
            text_box: "You may activate abilities of creatures you control as though those creatures had haste.\n{T}: Add two mana of any one color. Spend this mana only to activate abilities of creature sources.".into(),
            ..Default::default()
        },
    )
}

fn frozen_in_ice() -> CardDefinition {
    CardDefinition {
        key: "msh.frozen_in_ice",
        scryfall_id: "a990260b-39b7-4799-930a-bf9ac208d9ed",
        printed: PrintedCharacteristics {
            name: "Frozen in Ice".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            spell_effects: vec![Effect::enchant(TargetSpec::creature())],
            abilities: vec![Ability::enters(vec![Effect::tap(ObjectSelector::Attached)])],
            statics: vec![
                StaticAbility::Restriction(StaticRestriction {
                    scope: StaticScope::Attached,
                    kind: Restriction::CantBecomeUntapped,
                    unless: None,
                }),
                StaticAbility::Continuous(StaticContinuous {
                    scope: StaticScope::Attached,
                    condition: None,
                    characteristic_defining: false,
                    modifications: vec![Modification::LoseAllAbilities],
                }),
            ],
            text_box: "Enchant creature\nWhen this Aura enters, tap enchanted creature.\nEnchanted creature loses all abilities and can't become untapped.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spider_woman_secret_agent() -> CardDefinition {
    legendary_creature(
        "msh.spider_woman_secret_agent",
        "a0325cb5-4c43-418a-8f1b-cf5bf29e74d7",
        "Spider-Woman, Secret Agent",
        "{3}{W/U}",
        &["Spider", "Human", "Spy", "Hero"],
        (1, 4),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature_opponent_controls()),
                    effects: vec![
                        Effect::tap(ObjectSelector::Target(TargetSpec::creature_opponent_controls())),
                        Effect::ApplyContinuous {
                            affected: ObjectSelector::Target(TargetSpec::creature_opponent_controls()),
                            modification: Modification::Restriction(Restriction::CantBecomeUntapped),
                            duration: EffectDuration::WhileYouControlSource,
                        },
                    ],
                }])],
            text_box: "Flash\nWhen Spider-Woman enters, tap target creature an opponent controls. That creature can't become untapped for as long as you control Spider-Woman.".into(),
            ..Default::default()
        },
    )
}

fn ronin_shadow_stalker() -> CardDefinition {
    let equipment = CardPredicate::subtype("Equipment");
    legendary_creature(
        "msh.ronin_shadow_stalker",
        "f74b9794-946e-4ddc-93b2-5a321fc51fd0",
        "Ronin, Shadow Stalker",
        "{2}{B}",
        &["Human", "Rogue", "Hero"],
        (3, 3),
        PrintedCharacteristics {
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::Life(2)],
                    restrictions: ActivationRestrictions::once_each_turn(),
                    effects: vec![Effect::AddOneColorManaValue {
                        amount: 2.into(),
                        chosen_color: false,
                        creature_purposes: vec![],
                        restriction: Some(ManaRestriction::only_predicates(
                            [SpendPredicate::Spell(equipment.clone()), SpendPredicate::equip()]
                                .into(),
                        )),
                    }],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::Sacrifice(SacrificeCost {
                            count: 1,
                            predicate: equipment,
                            another: false,
                            attached_to_source: true,
                        }),
                    ],
                    restrictions: ActivationRestrictions::sorcery(),
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(TargetSpec::creature()),
                        effects: vec![Effect::until_end_of_turn(
                            ObjectSelector::Target(TargetSpec::creature()),
                            Modification::pump(-4, -4),
                        )],
                    }],
                    ..Default::default()
                },
            ],
            text_box: "Pay 2 life: Add two mana of any one color. Spend this mana only to cast Equipment spells or activate equip abilities. Activate only once each turn.\n{T}, Sacrifice an Equipment attached to Ronin: Target creature gets -4/-4 until end of turn. Activate only as a sorcery.".into(),
            ..Default::default()
        },
    )
}

/// "Copy target activated or triggered ability you control from a `source` source."
fn copy_ability_you_control(source: CardPredicate) -> Effect {
    let spec = TargetSpec {
        abilities: Some(AbilityTarget {
            controller: Actor::You,
            kind: None,
            source: Some(Box::new(source)),
        }),
        ..TargetSpec::default()
    };
    Effect::TargetClause {
        requirement: TargetRequirement::one(spec.clone()),
        effects: vec![Effect::CopySpell {
            what: ObjectSelector::Target(spec),
            exceptions: vec![],
            targets: CopyTargets::MayChooseNew,
        }],
    }
}

fn echo_perceptive_prodigy() -> CardDefinition {
    legendary_creature(
        "msh.echo_perceptive_prodigy",
        "cd9b9be6-0143-467c-8a2a-937ecafe0473",
        "Echo, Perceptive Prodigy",
        "{2}{U}",
        &["Human", "Hero"],
        (1, 4),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                mana_cost: ManaCost::parse("{1}"),
                effects: vec![copy_ability_you_control(CardPredicate::creature())],
                ..Default::default()
            }],
            text_box: "Vigilance\n{1}, {T}: Copy target activated or triggered ability you control from a creature source. You may choose new targets for the copy. (Mana abilities can't be targeted.)".into(),
            ..Default::default()
        },
    )
}

fn scientist_supreme_of_aim() -> CardDefinition {
    legendary_creature(
        "msh.scientist_supreme_of_aim",
        "0473a990-88c4-4921-a492-377d9171318a",
        "Scientist Supreme of A.I.M.",
        "{U}{B}",
        &["Human", "Scientist", "Villain"],
        (2, 2),
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Life(2)],
                restrictions: ActivationRestrictions {
                    own_turn_only: true,
                    once_each_turn: true,
                    ..Default::default()
                },
                effects: vec![copy_ability_you_control(CardPredicate::card_type(
                    CardType::Artifact,
                ))],
                ..Default::default()
            }],
            text_box: "Pay 2 life: Copy target activated or triggered ability you control from an artifact source. You may choose new targets for the copy. Activate only during your turn and only once each turn. (Mana abilities can't be targeted.)".into(),
            ..Default::default()
        },
    )
}

fn mjolnir_hammer_of_thor() -> CardDefinition {
    let worthy = CardPredicate {
        supertype: Some("Legendary".into()),
        colors_any: vec![Color::Red, Color::White],
        none_of: vec![CardPredicate::subtype("Villain")],
        ..Default::default()
    };
    let mut card = equipment_card(
        "msh.mjolnir_hammer_of_thor",
        "e0c7f566-5351-44e3-a346-b84b0eb10209",
        "Mjölnir, Hammer of Thor",
        "{3}{R}",
        "{1}",
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            abilities: vec![Ability::enters(vec![up_to_one(
                    TargetSpec::permanent(CardPredicate::creature()),
                    vec![Effect::deal_damage(
                        4,
                        ObjectSelector::Target(TargetSpec::permanent(CardPredicate::creature())),
                    )],
                )])],
            replacement_effects: vec![ReplacementEffect::ModifyDamage {
                source: DamageSource::Attached,
                recipient: DamageRecipient::any(),
                combat: None,
                transform: DamageTransform::Double,
            }],
            text_box: "When Mjölnir enters, it deals 4 damage to up to one target creature.\nDouble all damage equipped creature would deal.\nEquip worthy {1} (A creature is worthy if it's a legendary non-Villain that's red and/or white.)\n{2}{R}, Discard this card: It deals 2 damage to each creature.".into(),
            ..Default::default()
        },
    );
    card.printed.activated_abilities = vec![
        ActivatedAbilityDefinition::equip_matching(ManaCost::parse("{1}"), worthy),
        ActivatedAbilityDefinition {
            zone: ActivationZone::Hand,
            costs: vec![PaymentCost::source(How::Discarded)],
            mana_cost: ManaCost::parse("{2}{R}"),
            effects: vec![Effect::deal_damage(
                2,
                ObjectSelector::each(ObjectClause::permanent(CardPredicate::creature())),
            )],
            ..Default::default()
        },
    ];
    card
}

fn doc_samson_super_psychiatrist() -> CardDefinition {
    legendary_creature(
        "msh.doc_samson_super_psychiatrist",
        "19dc5fcc-d05d-41a0-84c5-2dec996f3e4f",
        "Doc Samson, Super Psychiatrist",
        "{4}{G}",
        &["Gamma", "Doctor", "Hero"],
        (3, 6),
        PrintedCharacteristics {
            replacement_effects: vec![ReplacementEffect::ModifyCounters {
                effects_only: false,
                kind: None,
                predicate: CardPredicate::default(),
                multiplier: 1,
                additional: 1,
                who: Actor::You,
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::AddOneColorManaValue {
                    chosen_color: false,
                    restriction: None,
                    creature_purposes: vec![],
                    amount: EffectValue::Property {
                        of: Box::new(ObjectSelector::This),
                        property: ObjectProperty::Power,
                        aggregate: Aggregate::Sum,
                    },
                }],
                ..Default::default()
            }],
            text_box: "If you would put one or more counters on a permanent you control, put that many plus one of each of those kinds of counters on that permanent instead.\n{T}: Add X mana of any one color, where X is Doc Samson's power.".into(),
            ..Default::default()
        },
    )
}

fn hawkeye_young_avenger() -> CardDefinition {
    legendary_creature(
        "msh.hawkeye_young_avenger",
        "3cebccbb-dde2-41fe-bfdc-0a46ee185749",
        "Hawkeye, Young Avenger",
        "{3}{R}",
        &["Human", "Archer", "Hero"],
        (2, 4),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach]),
            replacement_effects: vec![ReplacementEffect::ModifyDamage {
                source: DamageSource::controlled_by(Actor::You),
                recipient: DamageRecipient::player_or_their_permanents(Actor::Opponent),
                combat: Some(false),
                transform: DamageTransform::add(EffectValue::Property {
                    of: Box::new(ObjectSelector::This),
                    property: ObjectProperty::Power,
                    aggregate: Aggregate::Sum,
                }),
            }],
            text_box: "Reach\nIf a source you control would deal noncombat damage to an opponent or a permanent an opponent controls, instead it deals that much damage plus X, where X is Hawkeye's power.".into(),
            ..Default::default()
        },
    )
}

fn red_hulk() -> CardDefinition {
    legendary_creature(
        "msh.red_hulk",
        "e25468e2-17c6-47b2-8eb6-fcb8ae6f4c17",
        "Red Hulk",
        "{4}{R}{R}",
        &["Gamma", "Berserker", "Villain"],
        (6, 7),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Trample]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::IsDealtDamage {
                    subject: TriggerSubject::This,
                    kind: managym_state::ability::DamageKind::Any,
                },
                intervening_if: None,
                program: vec![
                    counters(1),
                    Effect::If {
                        condition: Condition::CountersPut,
                        then: vec![Effect::WhenYouDo {
                            x: None,
                            program: vec![Effect::TargetClause {
                                requirement: TargetRequirement {
                                    another: true,
                                    ..TargetRequirement::one(TargetSpec::any_target())
                                },
                                effects: vec![Effect::deal_damage(
                                    EffectValue::Property {
                                        of: Box::new(ObjectSelector::This),
                                        property: ObjectProperty::Counters(
                                            CounterKind::PlusOnePlusOne,
                                        ),
                                        aggregate: Aggregate::Sum,
                                    },
                                    ObjectSelector::Target(TargetSpec::any_target()),
                                )],
                            }]
                            .into(),
                        }],
                        otherwise: Vec::new(),
                    },
                ]
                .into(),
            }],
            text_box: "Reach, trample\nEnrage — Whenever Red Hulk is dealt damage, put a +1/+1 counter on him. When you do, he deals damage equal to the number of +1/+1 counters on him to any other target.".into(),
            ..Default::default()
        },
    )
}

fn plan_counter() -> Effect {
    Effect::put_counters(ObjectSelector::This, CounterKind::Plan, 1)
}

fn when_you_do(effect: Effect) -> Vec<Effect> {
    vec![Effect::if_you_do(vec![Effect::WhenYouDo {
        x: None,
        program: vec![effect].into(),
    }])]
}

fn plan_enchantment(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    mana_cost: &str,
    ability: Ability,
    nth: u8,
    after_sacrifice: Vec<Effect>,
    text_box: &str,
) -> CardDefinition {
    let mut sacrifice = vec![Effect::sacrifice_this()];
    sacrifice.extend(after_sacrifice);
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            mana_cost: Some(ManaCost::parse(mana_cost)),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Plan".into()],
            abilities: vec![
                ability,
                trigger(
                    TriggerCondition::NthCounter {
                        kind: CounterKind::Plan,
                        nth,
                    },
                    sacrifice,
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rewrite_history() -> CardDefinition {
    let card = TargetSpec::graveyard_card_you_own(CardPredicate::instant_or_sorcery());
    plan_enchantment(
        "msh.rewrite_history",
        "91fdf444-3f41-4b8b-b9f5-f3ae3d903649",
        "Rewrite History",
        "{2}{U}",
        trigger(
            TriggerCondition::BecomesTapped {
                subject: TriggerSubject::you_control(CardPredicate::creature()),
                toward: None,
                per: Per::Batch,
                first_this_turn: false,
            },
            vec![
                Effect::draw_cards(1.into()),
                Effect::discard(),
                plan_counter(),
            ],
        ),
        4,
        when_you_do(Effect::TargetClause {
            requirement: TargetRequirement::up_to(2, card.clone()),
            effects: vec![Effect::return_to_hand(ObjectSelector::Targets(card))],
        }),
        "Whenever one or more creatures you control become tapped, draw a card, then discard a card and put a plan counter on this enchantment.\nWhen the fourth plan counter is put on this enchantment, sacrifice it. When you do, return up to two target instant and/or sorcery cards from your graveyard to your hand.",
    )
}

fn robot_domination() -> CardDefinition {
    plan_enchantment(
        "msh.robot_domination",
        "b26bb968-6612-43fe-9147-a3d4786cbc20",
        "Robot Domination",
        "{3}{B}",
        trigger(
            TriggerCondition::PutIntoGraveyard {
                whose: Actor::You,
                predicate: CardPredicate::creature(),
                except_from: None,
                per: Per::Batch,
            },
            vec![
                Effect::draw_cards(1.into()),
                Effect::LoseLife {
                    player: PlayerSelector::You,
                    amount: 1.into(),
                },
                plan_counter(),
            ],
        ),
        3,
        vec![Effect::create_tokens("token.robot_villain_2_2", 3)],
        "Whenever one or more creature cards are put into your graveyard from anywhere, you draw a card, lose 1 life, and put a plan counter on this enchantment.\nWhen the third plan counter is put on this enchantment, sacrifice it and create three 2/2 colorless Robot Villain artifact creature tokens.",
    )
}

fn claim_the_kingdom() -> CardDefinition {
    let mine = TargetSpec::creature_you_control();
    plan_enchantment(
        "msh.claim_the_kingdom",
        "cf13bfb1-5b44-4363-8de9-ece234233870",
        "Claim the Kingdom",
        "{1}{G}",
        Ability::when_enters(
            TriggerSubject::you_control(CardPredicate::card_type(CardType::Land)),
            vec![Effect::TargetClause {
                requirement: TargetRequirement::one(mine.clone()),
                effects: vec![
                    plus_one(ObjectSelector::Targets(mine.clone())),
                    plan_counter(),
                ],
            }],
        ),
        4,
        when_you_do(Effect::TargetClause {
            requirement: TargetRequirement::one(mine.clone()),
            effects: vec![Effect::put_counters(
                ObjectSelector::Targets(mine),
                CounterKind::Indestructible,
                1,
            )],
        }),
        "Landfall \u{2014} Whenever a land you control enters, put a +1/+1 counter on target creature you control and a plan counter on this enchantment.\nWhen the fourth plan counter is put on this enchantment, sacrifice it. When you do, put an indestructible counter on target creature you control.",
    )
}

fn death_to_our_enemies() -> CardDefinition {
    let any_target = TargetSpec::any_target();
    plan_enchantment(
        "msh.death_to_our_enemies",
        "f2a8f518-c0b5-4e15-aab2-49b5ef29fb41",
        "Death to Our Enemies",
        "{2}{R}",
        trigger(
            TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
            vec![
                Effect::CreateToken {
                    token: "token.treasure".into(),
                    count: 1.into(),
                    tapped_and_attacking: false,
                    tapped: true,
                    base_pt: None,
                },
                plan_counter(),
            ],
        ),
        4,
        when_you_do(Effect::TargetClause {
            requirement: TargetRequirement {
                min: 1,
                max: 2,
                division: Some(EffectValue::Fixed(7)),
                ..TargetRequirement::one(any_target.clone())
            },
            effects: vec![Effect::deal_damage(
                EffectValue::TargetDivision,
                ObjectSelector::Targets(any_target),
            )],
        }),
        "Whenever you cast a noncreature spell, create a tapped Treasure token and put a plan counter on this enchantment.\nWhen the fourth plan counter is put on this enchantment, sacrifice it. When you do, it deals 7 damage divided as you choose among one or two targets.",
    )
}

fn political_triumph() -> CardDefinition {
    plan_enchantment(
        "msh.political_triumph",
        "dec3dd36-b8ca-432b-8973-d37c6efc4c1a",
        "Political Triumph",
        "{W}",
        Ability::when_enters(
            TriggerSubject::you_control(CardPredicate::creature()),
            vec![Effect::Scry { count: 1 }, plan_counter()],
        ),
        4,
        vec![
            Effect::draw_cards(1.into()),
            Effect::put_counters(
                ObjectSelector::each_you_control(CardPredicate::creature()),
                CounterKind::PlusOnePlusOne,
                1,
            ),
        ],
        "Whenever a creature you control enters, scry 1 and put a plan counter on this enchantment.\nWhen the fourth plan counter is put on this enchantment, sacrifice it, draw a card, and put a +1/+1 counter on each creature you control.",
    )
}

fn villain() -> CardPredicate {
    CardPredicate::subtype("Villain")
}

fn sacrifice_cost(predicate: CardPredicate) -> PaymentCost {
    PaymentCost::Sacrifice(SacrificeCost {
        count: 1,
        predicate,
        another: false,
        attached_to_source: false,
    })
}

/// Cost reduction, discount-by-condition and alternative-payment cards.
fn cost_cards() -> Vec<CardDefinition> {
    vec![
        arnim_zola_bio_fanatic(),
        bullseye_death_dealer(),
        depower(),
        hydraulic_helper(),
        jessica_jones_private_eye(),
        kingpins_enforcers(),
        punishing_punch(),
        raft_security_officer(),
        the_scarlet_witch(),
        titania_rugged_rumbler(),
        truck_toss(),
        visions_of_villainy(),
    ]
}

fn two_creature_cards_in_your_graveyard() -> Condition {
    Condition::at_least(
        ObjectSelector::graveyard(Actor::You, CardPredicate::creature()).count(),
        2,
    )
}

fn arnim_zola_bio_fanatic() -> CardDefinition {
    legendary_creature(
        "msh.arnim_zola_bio_fanatic",
        "07c70df6-b064-424a-852e-201b312a5b54",
        "Arnim Zola, Bio-Fanatic",
        "{2}{B}",
        &["Scientist", "Villain"],
        (2, 3),
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Artifact]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                restrictions: ActivationRestrictions {
                    condition: Some(two_creature_cards_in_your_graveyard()),
                    ..Default::default()
                },
                effects: vec![Effect::CreateToken {
                    token: "token.villain".into(),
                    count: 1.into(),
                    tapped_and_attacking: false,
                    tapped: true,
                    base_pt: None,
                }],
                ..Default::default()
            }],
            text_box: "{3}, {T}: Create a tapped 2/1 black Villain creature token with menace. Activate only if there are two or more creature cards in your graveyard. (It can't be blocked except by two or more creatures.)".into(),
            ..Default::default()
        },
    )
}

fn bullseye_death_dealer() -> CardDefinition {
    let nonland = CardPredicate::nonland();
    let pay = || {
        PaymentCost::AnyOf(vec![
            sacrifice_cost(artifact()),
            PaymentCost::DiscardMatching(Box::new(nonland.clone())),
        ])
    };
    let two_damage = || Effect::TargetClause {
        requirement: TargetRequirement::one(TargetSpec::any_target()),
        effects: vec![Effect::deal_damage(
            2,
            ObjectSelector::Target(TargetSpec::any_target()),
        )],
    };
    legendary_creature(
        "msh.bullseye_death_dealer",
        "fd1f0b5f-5e0e-4da1-ab54-a62db5af3591",
        "Bullseye, Death Dealer",
        "{2}{B/R}",
        &["Human", "Assassin", "Villain"],
        (2, 3),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::OptionalPayment {
                cost: pay(),
                if_paid: vec![Effect::WhenYouDo {
                    x: None,
                    program: vec![two_damage()].into(),
                }],
                if_declined: Vec::new(),
            }])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}"),
                costs: vec![PaymentCost::source(How::Tapped), pay()],
                effects: vec![two_damage()],
                ..Default::default()
            }],
            text_box: "When Bullseye enters, you may sacrifice an artifact or discard a nonland card. When you do, Bullseye deals 2 damage to any target.\n{3}, {T}, Sacrifice an artifact or discard a nonland card: Bullseye deals 2 damage to any target.".into(),
            ..Default::default()
        },
    )
}

fn depower() -> CardDefinition {
    let creature = TargetSpec::creature();
    let mut card = instant_spell(
        "msh.depower",
        "36e9a6e9-1f9d-4860-97ee-f01e66f8eb4d",
        "Depower",
        "{2}{U}",
        "This spell costs {2} less to cast if it targets an attacking creature.\nTarget creature gets -4/-0 until end of turn.\nDraw a card.",
        vec![on_target(
            creature.clone(),
            vec![
                Effect::until_end_of_turn(
                    ObjectSelector::Target(creature),
                    Modification::pump(-4, 0),
                ),
                Effect::draw_cards(1.into()),
            ],
        )],
    );
    card.printed.statics = vec![CostModification::reduce(CostSubject::This, 2)
        .if_targets(CostTarget::Matching {
            predicate: CardPredicate {
                attacking: true,
                ..CardPredicate::creature()
            },
            per_counter: None,
        })
        .into()];
    card
}

fn hydraulic_helper() -> CardDefinition {
    creature_card(
        "msh.hydraulic_helper",
        "06d8a2a0-775b-4813-973f-8b15612b38d1",
        "Hydraulic Helper",
        "{1}{U}",
        &["Robot"],
        (2, 3),
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Artifact]),
            keywords: Keywords::of(&[Keyword::Defender]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::add_mana(Mana::restricted_to(
                    ManaRestriction::ExceptNonartifactSpells,
                    [0, 1, 0, 0, 0, 0],
                ))],
                ..Default::default()
            }],
            text_box:
                "Defender\n{T}: Add {U}. This mana can't be spent to cast a nonartifact spell."
                    .into(),
            ..Default::default()
        },
    )
}

fn jessica_jones_private_eye() -> CardDefinition {
    let power = || ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum);
    let mut effects = vec![Effect::exile(ObjectSelector::LibraryTop(Box::new(power())))];
    effects.push(Effect::GrantPlay {
        what: ObjectSelector::Moved,
        until: PlayDuration::ThisTurn,
        terms: Box::new(PlayTerms {
            play_lands: true,
            ..PlayTerms::default()
        }),
    });
    legendary_creature(
        "msh.jessica_jones_private_eye",
        "b48278fd-1d95-4ad6-9a51-f1c5a2ab9f4b",
        "Jessica Jones, Private Eye",
        "{2}{R}",
        &["Human", "Detective", "Hero"],
        (2, 3),
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::AddCounters {
                        kind: CounterKind::Stun,
                        count: 1,
                    },
                ],
                effects,
                ..Default::default()
            }],
            text_box: "{T}, Put a stun counter on Jessica Jones: Exile the top X cards of your library, where X is Jessica Jones's power. You may play those cards this turn. (If a permanent with a stun counter would become untapped, remove one from it instead.)".into(),
            ..Default::default()
        },
    )
}

fn kingpins_enforcers() -> CardDefinition {
    creature_card(
        "msh.kingpins_enforcers",
        "64056edb-6de2-4694-b771-f35542c25771",
        "Kingpin's Enforcers",
        "{2}{B}",
        &["Human", "Villain"],
        (2, 3),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Lifelink]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{B}"),
                costs: vec![sacrifice_cost(CardPredicate {
                    card_types_any: vec![CardType::Artifact, CardType::Creature],
                    ..Default::default()
                })],
                effects: vec![Effect::draw_cards(1.into())],
                ..Default::default()
            }],
            text_box: "Lifelink\n{2}{B}, Sacrifice an artifact or creature: Draw a card.".into(),
            ..Default::default()
        },
    )
}

fn punishing_punch() -> CardDefinition {
    let mut card = instant_spell(
        "msh.punishing_punch",
        "a33a4cb4-1b57-47ca-8e5e-58ff46a6e0ce",
        "Punishing Punch",
        "{2}{G}",
        "This spell costs {2} less to cast if there are two or more creature cards in your graveyard.\nTarget creature you control deals damage equal to twice its power to target creature an opponent controls.",
        mine_acts_on_theirs(|source, victim| Effect::DealDamage {
            amount: source
                .clone()
                .property(ObjectProperty::Power, Aggregate::Sum)
                .times(2),
            what: victim,
            by: Some(source),
        }),
    );
    card.printed.statics = vec![CostModification::reduce(CostSubject::This, 2)
        .when(two_creature_cards_in_your_graveyard())
        .into()];
    card
}

fn raft_security_officer() -> CardDefinition {
    let target = TargetSpec::creature();
    creature_card(
        "msh.raft_security_officer",
        "f9b9f9d6-b50c-4b29-80be-284ba773c70b",
        "Raft Security Officer",
        "{1}{W}",
        &["Human", "Soldier"],
        (1, 3),
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                cost_modifications: vec![CostModification::reduce(CostSubject::This, 1)
                    .if_targets(CostTarget::Matching {
                        predicate: CardPredicate {
                            max_power: Some(3),
                            ..CardPredicate::creature()
                        },
                        per_counter: None,
                    })],
                effects: vec![on_target(
                    target.clone(),
                    vec![Effect::tap(ObjectSelector::Target(target))],
                )],
                ..Default::default()
            }],
            text_box: "{2}, {T}: Tap target creature. This ability costs {1} less to activate if it targets a creature with power 3 or less.".into(),
            ..Default::default()
        },
    )
}

fn the_scarlet_witch() -> CardDefinition {
    let mut card = legendary_creature(
        "msh.the_scarlet_witch",
        "407e8993-e56d-477d-ab85-d10a2522eab3",
        "The Scarlet Witch",
        "{2}{R}",
        &["Mutant", "Warlock", "Hero"],
        (2, 3),
        PrintedCharacteristics {
            statics: vec![CostModification::reduce(
                CostSubject::spells(CardPredicate {
                    min_mana_value: Some(4),
                    ..CardPredicate::instant_or_sorcery()
                }),
                ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
            )
            .into()],
            text_box: "Instant and sorcery spells you cast with mana value 4 or greater cost {X} less to cast, where X is The Scarlet Witch's power.".into(),
            ..Default::default()
        },
    );
    card.printed.supertypes = vec!["Legendary".into()];
    card
}

fn titania_rugged_rumbler() -> CardDefinition {
    let pay = || {
        PaymentCost::AnyOf(vec![
            PaymentCost::Discard,
            PaymentCost::Mana(ManaCost::parse("{2}")),
        ])
    };
    let mut card = legendary_creature(
        "msh.titania_rugged_rumbler",
        "c281e0ee-155b-4022-b921-ebc391535aad",
        "Titania, Rugged Rumbler",
        "{2}{B/G}",
        &["Human", "Villain"],
        (5, 5),
        PrintedCharacteristics {
            statics: vec![StaticAbility::Ward(pay())],
            text_box: "As an additional cost to cast this spell, discard a card or pay {2}.\nWard—Discard a card or pay {2}. (Whenever this creature becomes the target of a spell or ability an opponent controls, counter it unless that player discards a card or pays {2}.)".into(),
            ..Default::default()
        },
    );
    card.printed.additional_costs = vec![AdditionalCost::Pay(pay())];
    card
}

fn truck_toss() -> CardDefinition {
    let mut card = instant_spell(
        "msh.truck_toss",
        "60f02fbf-1416-48a3-bf94-f27509f6983a",
        "Truck Toss",
        "{2}{R}{R}",
        "This spell costs {2} less to cast if you control a Vehicle.\nTruck Toss deals 4 damage to any target.",
        vec![on_target(
            TargetSpec::any_target(),
            vec![Effect::deal_damage(
                4,
                ObjectSelector::Target(TargetSpec::any_target()),
            )],
        )],
    );
    card.printed.statics = vec![CostModification::reduce(CostSubject::This, 2)
        .when(Condition::at_least(
            ObjectSelector::each_you_control(CardPredicate::subtype("Vehicle")).count(),
            1,
        ))
        .into()];
    card
}

fn visions_of_villainy() -> CardDefinition {
    let mut card = instant_spell(
        "msh.visions_of_villainy",
        "f8f1e4f9-7415-437f-b694-ecbdd76db114",
        "Visions of Villainy",
        "{2}{B}",
        "This spell costs {1} less to cast if you control a Villain.\nYou draw two cards and lose 2 life.",
        vec![
            Effect::draw_cards(2.into()),
            Effect::LoseLife {
                player: PlayerSelector::You,
                amount: 2.into(),
            },
        ],
    );
    card.printed.statics = vec![CostModification::reduce(CostSubject::This, 1)
        .when(Condition::at_least(
            ObjectSelector::each_you_control(villain()).count(),
            1,
        ))
        .into()];
    card
}

/// Event- and history-driven creatures and equipment (counters, second draws,
/// spells that target, entering and attacking triggers).
fn events_cards() -> Vec<CardDefinition> {
    vec![
        ant_man_colony_commander(),
        ares_god_of_war(),
        atlantean_cavalry(),
        attuma_atlantean_warlord(),
        captain_america_wings_of_freedom(),
        captain_mar_vell_space_born(),
        colleen_wing_street_samurai(),
        crossbones_malicious_mercenary(),
        doctor_doom(),
        hawkeyes_bow(),
        hydra_assault_robot(),
        beast_erudite_aerialist(),
        justice_vance_astrovik(),
        kid_loki(),
        black_widow_super_spy(),
        klaw_sonic_subjugator(),
        worlds_within_worlds(),
        cloak_and_dagger_entwined(),
        loki_god_of_mischief(),
        the_vision(),
        cosmic_cube(),
        mister_hyde_monster_within(),
        powerful_broker(),
        the_serpent_society(),
        doom_reigns_supreme(),
        hawkeye_master_marksman(),
        the_ruinous_wrecking_crew(),
        heroic_feast(),
        red_guardian_super_soldier(),
        elektra_daughter_of_the_hand(),
        captain_america_living_legend(),
        avengers_assemble(),
        iron_man_master_of_machines(),
        hulkling_burgeoning_bruiser(),
        knight_of_wundagore(),
        misty_knight_hero_for_hire(),
        mockingbird_ace_agent(),
        moon_girl_and_devil_dinosaur(),
        night_nurse_healer_of_heroes(),
        roxxon_brutes(),
        thor_odinson(),
        tigra_feline_fury(),
        war_machine_legacy_of_iron(),
        whiplash_vengeful_engineer(),
    ]
}

fn plus_one(on: ObjectSelector) -> Effect {
    Effect::put_counters(on, CounterKind::PlusOnePlusOne, 1)
}

fn trigger(condition: TriggerCondition, effects: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition,
        intervening_if: None,
        program: effects.into(),
    }
}

fn casts_spell_targeting_your_creature() -> TriggerCondition {
    TriggerCondition::Casts {
        owner: Default::default(),
        who: Actor::You,
        predicate: CardPredicate::default(),
        nth: None,
        targets: SpellTargetFilter::Matches {
            quantifier: SpellTargetQuantifier::Any,
            player: None,
            permanent: Some(TriggerSubject::you_control(CardPredicate::creature())),
        },
        cast_from: None,
    }
}

fn ant_man_colony_commander() -> CardDefinition {
    let target = TargetSpec::creature();
    legendary_creature(
        "msh.ant_man_colony_commander",
        "26faf2db-ad86-462f-b61f-c1893c9aebbf",
        "Ant-Man, Colony Commander",
        "{1}{G}{U}",
        &["Human", "Rogue", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![
                trigger(
                    TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    vec![Effect::OptionalPayment {
                        cost: PaymentCost::Mana(ManaCost::parse("{1}")),
                        if_paid: vec![Effect::WhenYouDo {
                            x: None,
                            program: vec![Effect::TargetClause {
                                requirement: TargetRequirement::one(target.clone()),
                                effects: vec![plus_one(ObjectSelector::Target(target))],
                            }]
                            .into(),
                        }],
                        if_declined: Vec::new(),
                    }],
                ),
                trigger(
                    TriggerCondition::OnceEachTurn {
                        condition: Box::new(TriggerCondition::PutsCountersOn {
                            who: Actor::You,
                            kind: Some(CounterKind::PlusOnePlusOne),
                            subject: TriggerSubject::any(CardPredicate::creature()),
                            per: Per::Object,
                        }),
                    },
                    vec![Effect::create_tokens("token.insect_1_1_g", 1)],
                ),
            ],
            text_box: "Whenever Ant-Man attacks, you may pay {1}. When you do, put a +1/+1 counter on target creature.\nWhenever you put a +1/+1 counter on a creature, create a 1/1 green Insect creature token. This ability triggers only once each turn.".into(),
            ..Default::default()
        },
    )
}

fn ares_god_of_war() -> CardDefinition {
    legendary_creature(
        "msh.ares_god_of_war",
        "3e121d65-d341-40b9-bebc-1e7d1b83905c",
        "Ares, God of War",
        "{1}{B}{R}",
        &["God", "Warrior", "Villain"],
        (4, 3),
        PrintedCharacteristics {
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::This,
                unless: None,
                kind: Restriction::AttacksEachCombat,
            })],
            abilities: vec![trigger(
                TriggerCondition::dies(TriggerSubject::you_control(CardPredicate {
                    attacking: true,
                    ..CardPredicate::creature()
                })),
                vec![Effect::return_to_hand(ObjectSelector::Triggering)],
            )],
            text_box: "Ares attacks each combat if able.\nWhenever an attacking creature you control dies, return that card to its owner's hand.".into(),
            ..Default::default()
        },
    )
}

fn atlantean_cavalry() -> CardDefinition {
    creature_card(
        "msh.atlantean_cavalry",
        "1319bf54-8705-4cc4-8d08-40f05fd09837",
        "Atlantean Cavalry",
        "{2}{U}",
        &["Merfolk", "Soldier"],
        (3, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![Ability::on_second_draw(vec![plus_one(ObjectSelector::This)])],
            text_box: "Vigilance\nWhenever you draw your second card each turn, put a +1/+1 counter on this creature.".into(),
            ..Default::default()
        },
    )
}

fn attuma_atlantean_warlord() -> CardDefinition {
    let merfolk = CardPredicate::subtype("Merfolk");
    legendary_creature(
        "msh.attuma_atlantean_warlord",
        "c3d5add1-0d0e-414b-a964-8da326472d35",
        "Attuma, Atlantean Warlord",
        "{2}{U}{U}",
        &["Merfolk", "Warrior", "Villain"],
        (3, 4),
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::Matching {
                    whose: Whose::controlled_by(Actor::You),
                    predicate: Box::new(merfolk.clone()),
                    another: true,
                },
                None,
                vec![Modification::pump(1, 1)],
            )],
            abilities: vec![trigger(
                TriggerCondition::Attacks {
                    subject: TriggerSubject::you_control(merfolk),
                    per: Per::Batch,
                    attackers: AttackSize::Any,
                    attacked: Actor::AnyPlayer,
                    attacked_kind: AttackedKind::Player,
                    nth: None,
                },
                vec![Effect::draw_cards(1.into())],
            )],
            text_box: "Other Merfolk you control get +1/+1.\nWhenever one or more Merfolk you control attack a player, draw a card.".into(),
            ..Default::default()
        },
    )
}

fn captain_america_wings_of_freedom() -> CardDefinition {
    let toughness = ObjectSelector::This.property(ObjectProperty::Toughness, Aggregate::Sum);
    legendary_creature(
        "msh.captain_america_wings_of_freedom",
        "c87ca9ce-5034-4137-99cc-c2b28f298912",
        "Captain America, Wings of Freedom",
        "{2}{W}",
        &["Human", "Soldier", "Hero"],
        (3, 1),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying, Keyword::FirstStrike]),
            statics: vec![StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse("{1}")))],
            abilities: vec![trigger(
                TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                vec![Effect::until_end_of_turn(
                    ObjectSelector::each_other_you_control(hero()),
                    Modification::ModifyPt {
                        power: toughness.clone(),
                        toughness,
                    },
                )],
            )],
            text_box: "Flying, first strike, ward {1}\nWhenever Captain America attacks, each other Hero you control gets +X/+X until end of turn, where X is Captain America's toughness.".into(),
            ..Default::default()
        },
    )
}

fn captain_mar_vell_space_born() -> CardDefinition {
    legendary_creature(
        "msh.captain_mar_vell_space_born",
        "27924c2f-756c-42af-9830-18a5a2735137",
        "Captain Mar-Vell, Space-Born",
        "{4}{W}",
        &["Kree", "Soldier", "Hero"],
        (4, 4),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            statics: vec![StaticAbility::CastSpellsAsThoughFlash {
                predicate: CardPredicate::default(),
                condition: Some(Condition::this_turn_at_least(
                    PlayerSelector::EachOpponent,
                    TurnCount::SpellsCast,
                    1,
                )),
            }],
            text_box: "Flying, vigilance\nCosmic Awareness — As long as an opponent has cast a spell this turn, you may cast spells as though they had flash.".into(),
            ..Default::default()
        },
    )
}

fn colleen_wing_street_samurai() -> CardDefinition {
    legendary_creature(
        "msh.colleen_wing_street_samurai",
        "8bffc505-608e-4a5b-9ed9-2321e4cab484",
        "Colleen Wing, Street Samurai",
        "{1}{W}",
        &["Human", "Samurai", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![trigger(
                casts_spell_targeting_your_creature(),
                vec![plus_one(ObjectSelector::This), Effect::Scry { count: 1 }],
            )],
            text_box: "Whenever you cast a spell that targets a creature you control, put a +1/+1 counter on Colleen Wing. Scry 1. (Look at the top card of your library. You may put that card on the bottom.)".into(),
            ..Default::default()
        },
    )
}

fn crossbones_malicious_mercenary() -> CardDefinition {
    legendary_creature(
        "msh.crossbones_malicious_mercenary",
        "1576148a-2371-49ba-8eef-0bc2ec3dcaf3",
        "Crossbones, Malicious Mercenary",
        "{3}{B}",
        &["Human", "Mercenary", "Villain"],
        (3, 3),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![trigger(
                TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::another_you_control(villain()),
                        per: Per::Object,
                    }),
                },
                vec![
                    plus_one(ObjectSelector::This),
                    Effect::DealDamageToPlayer {
                        player: PlayerSelector::EachOpponent,
                        amount: 2.into(),
                        by: Some(ObjectSelector::This),
                    },
                ],
            )],
            text_box: "Deathtouch\nWhenever another Villain you control enters, put a +1/+1 counter on Crossbones. He deals 2 damage to each opponent. This ability triggers only once each turn.".into(),
            ..Default::default()
        },
    )
}

fn doctor_doom() -> CardDefinition {
    let artifact_creature = CardPredicate {
        card_types_any: vec![CardType::Artifact],
        ..CardPredicate::creature()
    };
    legendary_creature(
        "msh.doctor_doom",
        "be8177e1-b0b4-4c8f-90b9-034313c7b271",
        "Doctor Doom",
        "{4}{B}{B}",
        &["Human", "Scientist", "Villain"],
        (3, 3),
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::AnyOf(vec![
                    Condition::at_least(ObjectSelector::each_you_control(artifact_creature).count(), 1),
                    Condition::at_least(
                        ObjectSelector::each_you_control(CardPredicate::subtype("Plan")).count(),
                        1,
                    ),
                ])),
                vec![Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible]))],
            )],
            abilities: vec![
                Ability::enters(vec![Effect::create_tokens("token.doombot", 2)]),
                trigger(
                    TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                    vec![
                        Effect::draw_cards(1.into()),
                        Effect::LoseLife { player: PlayerSelector::You, amount: 1.into() },
                    ],
                ),
            ],
            text_box: "When Doctor Doom enters, create two 3/3 colorless Robot Villain artifact creature tokens named Doombot.\nAs long as you control an artifact creature or a Plan, Doctor Doom has indestructible.\nAt the beginning of your end step, you draw a card and lose 1 life.".into(),
            ..Default::default()
        },
    )
}

fn hawkeyes_bow() -> CardDefinition {
    equipment_card(
        "msh.hawkeyes_bow",
        "485be72b-d784-4886-bb3a-48cff8f781c6",
        "Hawkeye's Bow",
        "{R}",
        "{1}",
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::pump(1, 0),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Reach])),
                ],
            )],
            abilities: vec![trigger(
                TriggerCondition::BecomesTapped {
                    subject: TriggerSubject::Attached,
                    toward: None,
                    per: Per::Object,
first_this_turn: false,
                },
                vec![Effect::DealDamageToPlayer {
                    player: PlayerSelector::EachOpponent,
                    amount: 1.into(),
                    by: Some(ObjectSelector::Triggering),
                }],
            )],
            text_box: "Equipped creature gets +1/+0 and has reach.\nWhenever equipped creature becomes tapped, it deals 1 damage to each opponent.\nEquip {1} ({1}: Attach to target creature you control. Equip only as a sorcery.)".into(),
            ..Default::default()
        },
    )
}

fn hydra_assault_robot() -> CardDefinition {
    let target = TargetSpec::opponent();
    creature_card(
        "msh.hydra_assault_robot",
        "e3b23fff-7d3b-4341-b556-82136f8c113b",
        "HYDRA Assault Robot",
        "{1}{R}",
        &["Robot", "Villain"],
        (1, 3),
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Artifact]),
            abilities: vec![trigger(
                TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::another_you_control(CardPredicate {
                        any_of: vec![villain(), artifact()],
                        ..Default::default()
                    }),
                    per: Per::Object,
                },
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(target.clone()),
                    effects: vec![Effect::DealDamageToPlayer {
                        player: PlayerSelector::Target(Box::new(target)),
                        amount: 1.into(),
                        by: Some(ObjectSelector::This),
                    }],
                }],
            )],
            text_box: "Whenever another Villain and/or artifact you control enters, this creature deals 1 damage to target opponent.".into(),
            ..Default::default()
        },
    )
}

fn justice_vance_astrovik() -> CardDefinition {
    let bounced = || CardPredicate::nonland().and_not(CardPredicate::token());
    legendary_creature(
        "msh.justice_vance_astrovik",
        "f1448731-d50e-4b9c-8eb2-3d85c21516c6",
        "Justice, Vance Astrovik",
        "{2}{U}",
        &["Mutant", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![
                Ability::enters(vec![up_to_one(
                    TargetSpec::permanent(bounced()),
                    vec![Effect::return_to_owner(
                        ObjectSelector::Target(TargetSpec::permanent(bounced())),
                        false,
                        None,
                    )],
                )]),
                Ability::Triggered {
                    condition: TriggerCondition::LeavesTheBattlefield {
                        subject: TriggerSubject::another_you_control(CardPredicate::nonland()),
                        to: Some(ZoneType::Hand),
                    },
                    intervening_if: None,
                    program: vec![plus_one(ObjectSelector::This)].into(),
                },
            ],
            text_box: "Flying\nWhen Justice enters, return up to one target nonland, nontoken permanent to its owner's hand.\nWhenever another nonland permanent you control is returned to its owner's hand, put a +1/+1 counter on Justice.".into(),
            ..Default::default()
        },
    )
}

fn beast_erudite_aerialist() -> CardDefinition {
    legendary_creature(
        "msh.beast_erudite_aerialist",
        "a92a95d2-9529-417a-b7d5-b4244d7fdca7",
        "Beast, Erudite Aerialist",
        "{3}{G/U}",
        &["Mutant", "Scientist", "Hero"],
        (3, 3),
        PrintedCharacteristics {
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::This,
                condition: Some(Condition::PutCounterOnSourceThisTurn {
                    kind: Some(CounterKind::PlusOnePlusOne),
                }),
                keywords: Keywords::of(&[Keyword::Flying]),
            })],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::This,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Batch,
                },
                intervening_if: None,
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            text_box: "As long as you've put one or more +1/+1 counters on Beast this turn, he has flying.\nWhenever Beast deals combat damage to a player, draw a card.".into(),
            ..Default::default()
        },
    )
}

fn black_widow_super_spy() -> CardDefinition {
    let nonland = CardPredicate::nonland();
    legendary_creature(
        "msh.black_widow_super_spy",
        "63ce0909-7d7d-410d-ab6c-c87fa3e23877",
        "Black Widow, Super Spy",
        "{1}{B}",
        &["Human", "Spy", "Hero"],
        (2, 1),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::This,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Batch,
                },
                intervening_if: None,
                program: vec![Effect::ExileUntil {
                    player: PlayerSelector::TriggeringPlayer,
                    predicate: nonland,
                    effects: vec![
                        Effect::Remember {
                            what: ObjectSelector::Selected,
                        },
                        Effect::SelectCards {
                            from: ObjectSelector::This,
                            predicate: CardPredicate::default(),
                            max_mana_value: None,
                            min: 1,
                            max: 1.into(),
                            may: true,
                            distinct_names: false,
                            random: false,
                            effects: vec![plus_one(ObjectSelector::Selected)],
                            if_declined: vec![Effect::GrantPlay {
                                what: ObjectSelector::Remembered,
                                until: PlayDuration::ThisTurn,
                                terms: Box::new(PlayTerms {
                                    spending: Some(ManaSpending::AnyType),
                                    ..PlayTerms::default()
                                }),
                            }],
                        },
                    ],
                }]
                .into(),
            }],
            text_box: "Menace\nWhenever Black Widow deals combat damage to a player, that player exiles cards from the top of their library until they exile a nonland card. You may put a +1/+1 counter on Black Widow. If you don't, you may cast the exiled nonland card until end of turn and mana of any type can be spent to cast that spell.".into(),
            ..Default::default()
        },
    )
}

fn klaw_sonic_subjugator() -> CardDefinition {
    // The target player picks the cards to reveal from their own hand, so the
    // rest stay hidden; `min == max` makes the count exact (or the whole hand).
    let reveal = EffectValue::from(1).plus(
        ObjectSelector::Zone(ZoneType::Graveyard)
            .matching(CardPredicate::creature())
            .count(),
    );
    legendary_creature(
        "msh.klaw_sonic_subjugator",
        "c79a86f8-24e9-49a2-8b1c-72a72fed1985",
        "Klaw, Sonic Subjugator",
        "{2}{B}",
        &["Human", "Rogue", "Villain"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::EachPlayerChooses {
                from: ObjectSelector::Zone(ZoneType::Hand),
                own: true,
                starting_with_you: false,
                chooser: Some(PlayerSelector::Target(Box::new(TargetSpec::player()))),
                per_chooser: false,
                min: reveal.clone(),
                max: Some(reveal),
                max_total_power: None,
                effects: vec![
                    Effect::Reveal {
                        what: ObjectSelector::Selected,
                    },
                    Effect::select_cards(
                        ObjectSelector::Selected,
                        CardPredicate::default(),
                        1,
                        1.into(),
                        vec![Effect::Discard {
                            what: ObjectSelector::Selected,
                            count: 1.into(),
                        }],
                        Vec::new(),
                    ),
                ],
            }])],
            text_box: "Sonic Attack \u{2014} When Klaw enters, target player reveals a number of cards from their hand equal to one plus the number of creature cards in your graveyard. You choose one of them. That player discards that card.".into(),
            ..Default::default()
        },
    )
}

fn cloak_and_dagger_entwined() -> CardDefinition {
    let their_hand = || ObjectSelector::ClausePlayersZone {
        clause: 0,
        zone: ZoneType::Hand,
    };
    legendary_creature(
        "msh.cloak_and_dagger_entwined",
        "fa01d35f-1064-4a7c-9475-4504566df850",
        "Cloak and Dagger, Entwined",
        "{1}{W}{B}",
        &["Human", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Deathtouch, Keyword::Lifelink]),
            abilities: vec![Ability::enters(vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::opponent()),
                    effects: Vec::new(),
                },
                Effect::TargetClause {
                    requirement: TargetRequirement {
                        relation: Some(TargetRelation::SameControllerAs(0)),
                        ..TargetRequirement::up_to(1, TargetSpec::creature())
                    },
                    effects: Vec::new(),
                },
                Effect::Reveal { what: their_hand() },
                Effect::SelectCards {
                    from: ObjectSelector::Union(vec![
                        their_hand().matching(CardPredicate::nonland()),
                        ObjectSelector::ClauseTarget(1),
                    ]),
                    predicate: CardPredicate::default(),
                    min: 0,
                    max: 1.into(),
                    effects: vec![Effect::exile_linked(
                        ObjectSelector::Selected,
                        LinkedExile::UntilSourceLeaves,
                    )],
                    if_declined: Vec::new(),
                    may: true,
                    distinct_names: false,
                    random: false,
                    max_mana_value: None,
                },
            ])],
            text_box: "Deathtouch, lifelink\nWhen Cloak and Dagger enter, choose target opponent and up to one target creature they control. They reveal their hand. You may exile a nonland card from their hand or the chosen creature until Cloak and Dagger leave the battlefield.".into(),
            ..Default::default()
        },
    )
}

fn worlds_within_worlds() -> CardDefinition {
    CardDefinition {
        key: "msh.worlds_within_worlds",
        scryfall_id: "4765e39c-cbf2-4605-9bf1-3baad7d92cfb",
        printed: PrintedCharacteristics {
            name: "Worlds Within Worlds".into(),
            mana_cost: Some(ManaCost::parse("{5}{G}{U}")),
            types: sorcery(),
            spell_effects: vec![
                Effect::exile(ObjectSelector::each(ObjectClause::permanent(
                    CardPredicate::creature(),
                ))),
                Effect::Remember {
                    what: ObjectSelector::Moved,
                },
                Effect::EachPlayerChooses {
                    from: ObjectSelector::Zone(ZoneType::Hand).matching(CardPredicate::creature()),
                    own: true,
                    starting_with_you: false,
                    chooser: None,
                    per_chooser: false,
                    min: 0.into(),
                    max: None,
                    max_total_power: None,
                    effects: vec![Effect::return_to_owner(ObjectSelector::Selected, false, None)],
                },
                Effect::return_to_hand(ObjectSelector::Remembered),
                Effect::exile(ObjectSelector::This),
            ],
            text_box: "Exile all creatures. Each player may put any number of creature cards from their hand onto the battlefield. Then put all cards exiled this way into their owners' hands. Exile Worlds Within Worlds.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn kid_loki() -> CardDefinition {
    legendary_creature(
        "msh.kid_loki",
        "5c9ff69e-6489-49f3-b401-64856f0b7c11",
        "Kid Loki",
        "{U}",
        &["God", "Hero", "Villain"],
        (1, 1),
        PrintedCharacteristics {
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::you_control(CardPredicate {
                    counter_put_by_you_this_turn: Some(CounterKind::PlusOnePlusOne),
                    ..CardPredicate::creature()
                }),
                condition: None,
                keywords: Keywords::of(&[Keyword::Hexproof]),
            })],
            abilities: vec![Ability::on_second_draw(vec![plus_one(ObjectSelector::This)])],
            text_box: "Each creature you control that you've put one or more +1/+1 counters on this turn has hexproof.\nWhenever you draw your second card each turn, put a +1/+1 counter on Kid Loki.".into(),
            ..Default::default()
        },
    )
}

fn loki_god_of_mischief() -> CardDefinition {
    legendary_creature(
        "msh.loki_god_of_mischief",
        "236c437f-ee9d-4145-a4db-b665908089cf",
        "Loki, God of Mischief",
        "{1}{U}",
        &["God", "Sorcerer", "Villain"],
        (2, 1),
        PrintedCharacteristics {
            abilities: vec![trigger(
                TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::BecomesTargeted {
                        subject: TriggerSubject::any(CardPredicate::permanent()),
                        by: Actor::You,
                        spell: None,
                        players: true,
                        abilities_only: true,
                    }),
                },
                vec![Effect::draw_cards(EffectValue::Fixed(1))],
            )],
            text_box: "Whenever a player or permanent becomes the target of an ability you control, draw a card. This ability triggers only once each turn.".into(),
            ..Default::default()
        },
    )
}

fn the_vision() -> CardDefinition {
    legendary_creature(
        "msh.the_vision",
        "2961cf20-33c8-4e66-9d0f-6daca8ea7880",
        "The Vision",
        "{4}",
        &["Robot", "Hero"],
        (2, 5),
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Artifact]),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                intervening_if: None,
                program: TriggerProgram::Modes(Modes {
                    unchosen_this_turn: true,
                    modes: vec![
                        vec![Effect::until_end_of_turn(
                            ObjectSelector::This,
                            Modification::AddKeywords(Keywords::of(&[Keyword::DoubleStrike])),
                        )],
                        vec![Effect::until_end_of_turn(
                            ObjectSelector::This,
                            Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
                        )],
                        vec![Effect::draw_cards(1.into())],
                    ],
                    ..Default::default()
                }),
            }],
            text_box: "Flying, vigilance\nWhenever you cast a noncreature spell, choose one that hasn't been chosen this turn —\n• Solar Beam — The Vision gains double strike until end of turn.\n• Density Control — The Vision gains indestructible until end of turn.\n• Technopathy — Draw a card.".into(),
            ..Default::default()
        },
    )
}

fn cosmic_cube() -> CardDefinition {
    let attackers = CardPredicate {
        attacking: true,
        ..CardPredicate::creature()
    };
    let greatest_power = ObjectSelector::each_you_control(attackers)
        .property(ObjectProperty::Power, Aggregate::Max)
        .non_negative();
    // The six cards stay in the library, looked at privately; the ones not
    // cast go on the bottom in a random order (CR 608.2g).
    let mut window = CastWindow::new(CastFrom::LookLibraryTop(Box::new(6.into()))).free();
    window.mana_value = Some(CastManaValue::TotalAtMost(EffectValue::from(
        greatest_power,
    )));
    CardDefinition {
        key: "msh.cosmic_cube",
        scryfall_id: "d1cf1ead-fe91-4328-89ab-6d0bc9ff6cbe",
        printed: PrintedCharacteristics {
            name: "Cosmic Cube".into(),
            mana_cost: Some(ManaCost::parse("{5}")),
            types: CardTypes::new([CardType::Artifact]),
            statics: vec![StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse("{2}")))],
            abilities: vec![trigger(
                TriggerCondition::attacks(TriggerSubject::you_control(CardPredicate::creature()), Per::Batch),
                vec![Effect::MayCast(window)],
            )],
            text_box: "Ward {2}\nWhenever you attack, look at the top six cards of your library. You may cast a spell from among them with mana value less than or equal to the greatest power among attacking creatures you control without paying its mana cost. Put the rest on the bottom of your library in a random order.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn doom_reigns_supreme() -> CardDefinition {
    let opponent = TargetSpec::opponent();
    let mut window = CastWindow::new(CastFrom::Objects(ObjectSelector::Remembered)).free();
    window.max_casts = Some(2);
    plan_enchantment(
        "msh.doom_reigns_supreme",
        "9b99894b-c774-45c2-9ee9-4d6a8e7522f5",
        "Doom Reigns Supreme",
        "{1}{B}",
        Ability::when_enters(
            TriggerSubject::you_control(CardPredicate::subtype("Villain")),
            vec![
                Effect::LoseLife {
                    player: PlayerSelector::EachOpponent,
                    amount: 1.into(),
                },
                Effect::gain_life(1),
                plan_counter(),
            ],
        ),
        5,
        when_you_do(on_target(
            opponent.clone(),
            vec![
                Effect::ForPlayer {
                    player: PlayerSelector::Target(Box::new(opponent)),
                    effects: vec![Effect::move_to(
                        ObjectSelector::LibraryTop(Box::new(5.into())),
                        ZoneType::Exile,
                    )],
                },
                Effect::Remember {
                    what: ObjectSelector::Moved,
                },
                Effect::MayCast(window),
            ],
        )),
        "Whenever a Villain you control enters, each opponent loses 1 life and you gain 1 life. Put a plan counter on this enchantment.\nWhen the fifth plan counter is put on this enchantment, sacrifice it. When you do, target opponent exiles the top five cards of their library. You may cast up to two spells from among the exiled cards without paying their mana costs.",
    )
}

fn hawkeye_master_marksman() -> CardDefinition {
    let creature = TargetSpec::permanent(CardPredicate::creature());
    let player = TargetSpec::player();
    legendary_creature(
        "msh.hawkeye_master_marksman",
        "9991b684-0ae0-4aa4-8f22-a9c473f5d69c",
        "Hawkeye, Master Marksman",
        "{1}{R}",
        &["Human", "Archer", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach, Keyword::FirstStrike]),
            abilities: vec![trigger(
                TriggerCondition::BecomesTapped {
                    subject: TriggerSubject::This,
                    toward: None,
                    per: Per::Object,
                    first_this_turn: false,
                },
                vec![Effect::OptionalManaPaymentX {
                    min: 1,
                    max: Some(3),
                    if_paid: vec![Effect::WhenYouDo {
                        x: None,
                        program: TriggerProgram::Modes(Modes {
                            up_to: Some(EffectValue::X),
                            modes: vec![
                                vec![on_target(
                                    creature.clone(),
                                    vec![Effect::until_end_of_turn(
                                        ObjectSelector::Target(creature),
                                        Modification::Restriction(Restriction::CantBlock),
                                    )],
                                )],
                                vec![on_target(
                                    player.clone(),
                                    vec![Effect::deal_damage(2, ObjectSelector::Target(player))],
                                )],
                                vec![Effect::discard(), Effect::draw_cards(1.into())],
                            ],
                            ..Default::default()
                        }),
                    }],
                }],
            )],
            text_box: "Reach, first strike\nTrick Arrows \u{2014} Whenever Hawkeye becomes tapped, you may pay {1} up to three times. When you do, choose up to that many \u{2014}\n\u{2022} Net \u{2014} Target creature can't block this turn.\n\u{2022} Explosive \u{2014} Hawkeye deals 2 damage to target player.\n\u{2022} Boomerang \u{2014} Discard a card, then draw a card.".into(),
            ..Default::default()
        },
    )
}

fn the_ruinous_wrecking_crew() -> CardDefinition {
    let token = TargetSpec::permanent(CardPredicate::token());
    legendary_creature(
        "msh.the_ruinous_wrecking_crew",
        "4d8c8ceb-84cd-46d2-9230-ab6ca4569334",
        "The Ruinous Wrecking Crew",
        "{X}{B}{R}",
        &["Human", "Villain"],
        (2, 2),
        PrintedCharacteristics {
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                on: EntryScope::This,
                kind: CounterKind::PlusOnePlusOne,
                count: EffectValue::X,
                condition: None,
            }],
            abilities: vec![Ability::enters(TriggerProgram::Modes(Modes {
                up_to: Some(EffectValue::X),
                modes: vec![
                    vec![Effect::discard(), Effect::draw_cards(1.into())],
                    vec![on_target(
                        TargetSpec::opponent(),
                        vec![Effect::LoseLife {
                            player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                            amount: 2.into(),
                        }],
                    )],
                    vec![on_target(
                        token.clone(),
                        vec![Effect::destroy(ObjectSelector::Target(token))],
                    )],
                    vec![Effect::each_player_sacrifices(CardPredicate::creature(), 1, Vec::new())],
                ],
                ..Default::default()
            }))],
            text_box: "The Ruinous Wrecking Crew enters with X +1/+1 counters on it.\nWhen The Ruinous Wrecking Crew enters, choose up to X —\n• Discard a card, then draw a card.\n• Target opponent loses 2 life.\n• Destroy target token.\n• Each player sacrifices a creature of their choice.".into(),
            ..Default::default()
        },
    )
}

fn heroic_feast() -> CardDefinition {
    let creatures = TargetSpec::creature_you_control();
    CardDefinition {
        key: "msh.heroic_feast",
        scryfall_id: "32d05c3d-cf03-492e-a956-2e77c36e36c4",
        printed: PrintedCharacteristics {
            name: "Heroic Feast".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::enters(vec![Effect::create_tokens("token.food", 1)]),
                trigger(
                    TriggerCondition::GainsLife { who: Actor::You, nth: None },
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement {
                            min: 0,
                            max_x: true,
                            ..TargetRequirement::one(creatures.clone())
                        },
                        effects: vec![plus_one(ObjectSelector::Targets(creatures))],
                    }],
                ),
            ],
            text_box: "When this enchantment enters, create a Food token. (It's an artifact with \"{2}, {T}, Sacrifice this token: You gain 3 life.\")\nWhenever you gain life, choose up to that many target creatures you control. Put a +1/+1 counter on each of them.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn captain_america_living_legend() -> CardDefinition {
    legendary_creature(
        "msh.captain_america_living_legend",
        "6516f292-469d-4092-b099-97c698f373cd",
        "Captain America, Living Legend",
        "{1}{W}{U}",
        &["Human", "Soldier", "Hero"],
        (3, 4),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![trigger(
                TriggerCondition::ActiveIf {
                    active_if: Condition::YourTurn,
                    condition: Box::new(TriggerCondition::BecomesTapped {
                        subject: TriggerSubject::you_control(CardPredicate::creature()),
                        toward: None,
                        per: Per::Object,
                        first_this_turn: true,
                    }),
                },
                vec![Effect::untap(ObjectSelector::Triggering)],
            )],
            text_box: "Vigilance\nWhenever a creature you control becomes tapped during your turn, if it's the first time that creature has become tapped this turn, untap it.".into(),
            ..Default::default()
        },
    )
}

fn avengers_assemble() -> CardDefinition {
    CardDefinition {
        key: "msh.avengers_assemble",
        scryfall_id: "bf736399-af74-4f52-9159-67ea67d0cf83",
        printed: PrintedCharacteristics {
            name: "Avengers Assemble!".into(),
            mana_cost: Some(ManaCost::parse("{4}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            keywords: Keywords::of(&[Keyword::Flash]),
            statics: vec![StaticAbility::continuous(
                StaticScope::you_control(hero()),
                None,
                vec![Modification::pump(2, 2)],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::AnyPlayer),
                intervening_if: Some(Condition::AnyOf(vec![
                    Condition::AttackedThisTurn(hero()),
                    Condition::PermanentEnteredThisTurn(hero()),
                ])),
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            text_box: "Flash\nHeroes you control get +2/+2.\nAt the beginning of each end step, if you attacked with a Hero this turn or a Hero entered the battlefield under your control this turn, draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn iron_man_master_of_machines() -> CardDefinition {
    let artifact = CardPredicate::card_type(CardType::Artifact);
    legendary_creature(
        "msh.iron_man_master_of_machines",
        "8f84ab0a-bf6e-4f28-9da8-998512a224ed",
        "Iron Man, Master of Machines",
        "{2}{U}{R}",
        &["Human", "Hero"],
        (1, 4),
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Artifact]),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                None,
                vec![Modification::ModifyPt {
                    power: ObjectSelector::each_other_you_control(artifact.clone()).count(),
                    toughness: 0.into(),
                }],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: Some(Condition::PermanentEnteredThisTurn(artifact)),
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            text_box: "Flying, vigilance\nIron Man gets +1/+0 for each other artifact you control.\nWhenever Iron Man attacks, if an artifact entered the battlefield under your control this turn, draw a card.".into(),
            ..Default::default()
        },
    )
}

fn hulkling_burgeoning_bruiser() -> CardDefinition {
    let stat = |of: ObjectSelector, property| of.property(property, Aggregate::Sum);
    let greater = |property| {
        Condition::compare(
            stat(ObjectSelector::Triggering, property),
            CompareOp::Gt,
            stat(ObjectSelector::This, property),
        )
    };
    legendary_creature(
        "msh.hulkling_burgeoning_bruiser",
        "9018477f-a67b-4fa4-8661-11ab91fae863",
        "Hulkling, Burgeoning Bruiser",
        "{2}{G}",
        &["Kree", "Skrull", "Hero"],
        (2, 3),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![{
                let mut ability = Ability::when_enters(
                    TriggerSubject::another_you_control(CardPredicate::creature()),
                    vec![plus_one(ObjectSelector::This)],
                );
                let Ability::Triggered { intervening_if, .. } = &mut ability;
                *intervening_if = Some(Condition::AnyOf(vec![
                    greater(ObjectProperty::Power),
                    greater(ObjectProperty::Toughness),
                ]));
                ability
            }],
            text_box: "Vigilance\nWhenever another creature you control enters, if it has greater power or toughness than Hulkling, put a +1/+1 counter on Hulkling.".into(),
            ..Default::default()
        },
    )
}

fn red_guardian_super_soldier() -> CardDefinition {
    let target = TargetSpec::permanent_opponent_controls(CardPredicate {
        has_dealt_damage_this_turn: true,
        ..CardPredicate::creature()
    });
    legendary_creature(
        "msh.red_guardian_super_soldier",
        "c08f8163-319a-4a31-b15a-93974cacd5b7",
        "Red Guardian, Super-Soldier",
        "{2}{W}",
        &["Human", "Soldier", "Villain"],
        (2, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::enters(vec![on_target(
                target.clone(),
                vec![Effect::destroy(ObjectSelector::Target(target))],
            )])],
            text_box: "Flash\nWhen Red Guardian enters, destroy target creature an opponent controls that dealt damage this turn.".into(),
            ..Default::default()
        },
    )
}

fn elektra_daughter_of_the_hand() -> CardDefinition {
    let target = TargetSpec::permanent_opponent_controls(CardPredicate {
        max_power: Some(3),
        ..CardPredicate::creature()
    });
    legendary_creature(
        "msh.elektra_daughter_of_the_hand",
        "0c58b938-f856-4828-9d75-2e4db4547df7",
        "Elektra, Daughter of the Hand",
        "{2}{B}{B}",
        &["Human", "Ninja", "Villain"],
        (3, 3),
        PrintedCharacteristics {
            additional_costs: vec![AdditionalCost::Sneak(ManaCost::parse("{1}{B}{B}"))],
            abilities: vec![Ability::enters(vec![on_target(
                target.clone(),
                vec![Effect::destroy(ObjectSelector::Target(target))],
            )])],
            text_box: "Sneak {1}{B}{B} (You may cast this spell for {1}{B}{B} if you also return an unblocked attacker you control to hand during the declare blockers step. She enters tapped and attacking.)\nWhen Elektra enters, destroy target creature an opponent controls with power 3 or less.".into(),
            ..Default::default()
        },
    )
}

fn knight_of_wundagore() -> CardDefinition {
    creature_card(
        "msh.knight_of_wundagore",
        "f3003766-9383-44e0-8b51-35ccbed137ed",
        "Knight of Wundagore",
        "{1}{G}",
        &["Cat", "Knight", "Villain"],
        (2, 1),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![trigger(
                TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::PutsCountersOn {
                        who: Actor::You,
                        kind: Some(CounterKind::PlusOnePlusOne),
                        subject: TriggerSubject::another(CardPredicate::creature()),
                        per: Per::Object,
                    }),
                },
                vec![plus_one(ObjectSelector::This)],
            )],
            text_box: "Trample\nWhenever you put a +1/+1 counter on another creature, put a +1/+1 counter on this creature. This ability triggers only once each turn.".into(),
            ..Default::default()
        },
    )
}

fn misty_knight_hero_for_hire() -> CardDefinition {
    legendary_creature(
        "msh.misty_knight_hero_for_hire",
        "6b963642-a103-44a0-9eb7-9c3fdde181b7",
        "Misty Knight, Hero for Hire",
        "{1}{R}",
        &["Human", "Detective", "Hero"],
        (3, 1),
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![PaymentCost::source(How::Tapped), PaymentCost::Discard],
                effects: vec![Effect::draw_cards(EffectValue::this_turn_count(
                    PlayerSelector::You,
                    TurnCount::CardsDiscarded,
                ))],
                ..Default::default()
            }],
            text_box:
                "{2}, {T}, Discard a card: Draw a card for each card you've discarded this turn."
                    .into(),
            ..Default::default()
        },
    )
}

fn mockingbird_ace_agent() -> CardDefinition {
    legendary_creature(
        "msh.mockingbird_ace_agent",
        "0f5701ac-ec30-4fb1-bd71-4bac4693c075",
        "Mockingbird, Ace Agent",
        "{3}{W}",
        &["Human", "Spy", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::DoubleStrike]),
            abilities: vec![trigger(
                casts_spell_targeting_your_creature(),
                vec![plus_one(ObjectSelector::This)],
            )],
            text_box: "Double strike\nWhenever you cast a spell that targets a creature you control, put a +1/+1 counter on Mockingbird.".into(),
            ..Default::default()
        },
    )
}

fn moon_girl_and_devil_dinosaur() -> CardDefinition {
    legendary_creature(
        "msh.moon_girl_and_devil_dinosaur",
        "8c6a6d11-45cb-4def-a04b-51b91e1747db",
        "Moon Girl and Devil Dinosaur",
        "{1}{G}{U}",
        &["Human", "Dinosaur", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![
                Ability::on_second_draw(vec![
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::SetBasePt { power: Some(6.into()), toughness: Some(6.into()) },
                    ),
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                    ),
                ]),
                trigger(
                    TriggerCondition::OnceEachTurn {
                        condition: Box::new(TriggerCondition::EntersTheBattlefield {
                            subject: TriggerSubject::you_control(artifact()),
                            per: Per::Object,
                        }),
                    },
                    vec![Effect::draw_cards(1.into())],
                ),
            ],
            text_box: "Whenever you draw your second card each turn, until end of turn, Moon Girl and Devil Dinosaur's base power and toughness become 6/6 and they gain trample.\nWhenever an artifact you control enters, draw a card. This ability triggers only once each turn.".into(),
            ..Default::default()
        },
    )
}

fn night_nurse_healer_of_heroes() -> CardDefinition {
    let target = TargetSpec::graveyard_card_you_own(CardPredicate {
        put_into_graveyard_this_turn: true,
        ..CardPredicate::permanent()
    });
    legendary_creature(
        "msh.night_nurse_healer_of_heroes",
        "3199907b-9f24-4554-942a-8ab5a7701717",
        "Night Nurse, Healer of Heroes",
        "{1}{W}",
        &["Human", "Doctor", "Hero"],
        (2, 1),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash, Keyword::Lifelink]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::one(target.clone()),
                effects: vec![Effect::return_to_hand(ObjectSelector::Target(target))],
            }])],
            text_box: "Flash\nLifelink\nWhen Night Nurse enters, choose target permanent card in your graveyard that was put there from anywhere this turn. Return it to your hand.".into(),
            ..Default::default()
        },
    )
}

fn roxxon_brutes() -> CardDefinition {
    let target = TargetSpec::creature();
    creature_card(
        "msh.roxxon_brutes",
        "66550490-74e1-4bf1-8741-1266dfab3a03",
        "Roxxon Brutes",
        "{4}{B}",
        &["Human", "Berserker", "Villain"],
        (4, 4),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::on_second_draw(vec![Effect::TargetClause {
                requirement: TargetRequirement::one(target.clone()),
                effects: vec![plus_one(ObjectSelector::Target(target))],
            }])],
            activated_abilities: vec![ActivatedAbilityDefinition::typecycling(
                ManaCost::parse("{2}"),
                CardPredicate::basic_land(),
            )],
            text_box: "Menace (This creature can't be blocked except by two or more creatures.)\nWhenever you draw your second card each turn, put a +1/+1 counter on target creature.\nBasic landcycling {2} ({2}, Discard this card: Search your library for a basic land card, reveal it, put it into your hand, then shuffle.)".into(),
            ..Default::default()
        },
    )
}

fn thor_odinson() -> CardDefinition {
    legendary_creature(
        "msh.thor_odinson",
        "0e06f730-ae30-4ef2-88b1-073e02afdb25",
        "Thor Odinson",
        "{3}{R}{W}",
        &["God", "Warrior", "Hero"],
        (4, 4),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            abilities: vec![Ability::prowess(), Ability::prowess()],
            text_box: "Flying, vigilance, prowess, prowess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn twice.)".into(),
            ..Default::default()
        },
    )
}

fn tigra_feline_fury() -> CardDefinition {
    legendary_creature(
        "msh.tigra_feline_fury",
        "73c11aea-4fa4-438d-b886-2fafa60c82f9",
        "Tigra, Feline Fury",
        "{1}{G}",
        &["Cat", "Human", "Hero"],
        (2, 1),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash, Keyword::Trample]),
            abilities: vec![Ability::when_you_gain_life(plus_one(ObjectSelector::This))],
            text_box: "Flash\nTrample\nWhenever you gain life, put a +1/+1 counter on Tigra."
                .into(),
            ..Default::default()
        },
    )
}

fn war_machine_legacy_of_iron() -> CardDefinition {
    let spec = TargetSpec::creature_you_control();
    let power = ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum);
    legendary_creature(
        "msh.war_machine_legacy_of_iron",
        "433a7d97-9c0b-4f5c-85ad-b55342c02d22",
        "War Machine, Legacy of Iron",
        "{2}{R/W}",
        &["Human", "Hero"],
        (1, 3),
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Artifact]),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![trigger(
                TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                vec![Effect::another_target(spec, move |spec| {
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(spec),
                        Modification::ModifyPt { power: power.clone(), toughness: 0.into() },
                    )]
                })],
            )],
            text_box: "Flying\nAt the beginning of combat on your turn, another target creature you control gets +X/+0 until end of turn, where X is War Machine's power.".into(),
            ..Default::default()
        },
    )
}

fn whiplash_vengeful_engineer() -> CardDefinition {
    let equipment = CardPredicate::subtype("Equipment");
    let mut card = legendary_creature(
        "msh.whiplash_vengeful_engineer",
        "6f6e6767-4d20-469c-9f4b-7286b8cc1979",
        "Whiplash, Vengeful Engineer",
        "{B}",
        &["Human", "Artificer", "Villain"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: Some(Condition::SourceMatches(CardPredicate {
                    equipped: true,
                    ..Default::default()
                })),
                program: vec![Effect::DrainLife {
                    amount: ObjectSelector::AttachedTo(Box::new(ObjectSelector::This))
                        .matching(equipment)
                        .count(),
                }]
                .into(),
            }],
            text_box: "Whiplash enters tapped.\nWhenever Whiplash attacks, if he's equipped, each opponent loses X life and you gain X life, where X is the number of Equipment attached to him.".into(),
            ..Default::default()
        },
    );
    card.printed.replacement_effects = vec![ReplacementEffect::enters_tapped()];
    card
}

fn mister_hyde_monster_within() -> CardDefinition {
    let creature_with_counters = CardPredicate::creature().and_not(CardPredicate {
        no_counters: true,
        ..CardPredicate::default()
    });
    legendary_creature(
        "msh.mister_hyde_monster_within",
        "3cf30476-ed92-4dc2-86b7-2b5fd60a2de7",
        "Mister Hyde, Monster Within",
        "{2}{G}",
        &["Human", "Villain"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                program: TriggerProgram::Modes(Modes {
                    modes: vec![
                    vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                    vec![
                        Effect::RemoveCounters {
                            from: ObjectSelector::chosen(creature_with_counters),
                            count: 1.into(),
                            optional: false,
                            chosen: None,
                        },
                        Effect::If {
                            condition: Condition::compare(
                                EffectValue::CountersRemovedThisWay,
                                CompareOp::Ge,
                                1,
                            ),
                            then: vec![Effect::draw_cards(1.into())],
                            otherwise: vec![],
                        },
                    ],
                    ],
                    ..Default::default()
                }),
            }],
            text_box: "At the beginning of your upkeep, choose one \u{2014}\n\u{2022} Put a +1/+1 counter on Mister Hyde.\n\u{2022} Remove a counter from a creature you control. If you do, draw a card.".into(),
            ..Default::default()
        },
    )
}

fn powerful_broker() -> CardDefinition {
    creature_card(
        "msh.powerful_broker",
        "801f0417-b663-4e28-9a61-9570061654d7",
        "Powerful Broker",
        "{2}{G}",
        &["Human", "Villain"],
        (3, 3),
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![on_target(
                    TargetSpec::permanent_or_player(),
                    vec![Effect::AddCounterOfEachKind {
                        what: ObjectSelector::Target(TargetSpec::permanent_or_player()),
                    }],
                )],
                ..Default::default()
            }],
            text_box: "{T}: For each kind of counter on target permanent or player, give that permanent or player another counter of that kind. Activate only as a sorcery.".into(),
            ..Default::default()
        },
    )
}

fn the_serpent_society() -> CardDefinition {
    legendary_creature(
        "msh.the_serpent_society",
        "209855ee-d531-4b58-926b-8da171d46619",
        "The Serpent Society",
        "{1}{B}{G}",
        &["Human", "Snake", "Villain"],
        (3, 4),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            statics: vec![StaticAbility::Ward(PaymentCost::GetCounters {
                kind: CounterKind::Poison,
                count: 5,
            })],
            abilities: vec![trigger(
                TriggerCondition::dies(TriggerSubject::another_you_control(CardPredicate {
                    keyword: Some(Keyword::Deathtouch),
                    ..CardPredicate::creature()
                })),
                vec![Effect::ForPlayer {
                    player: PlayerSelector::EachOpponent,
                    effects: vec![Effect::sacrifice(CardPredicate::creature().and_not(CardPredicate::token()))],
                }],
            )],
            text_box: "Deathtouch\nWard\u{2014}Get five poison counters. (A player with ten or more poison counters loses the game.)\nWhenever another creature you control with deathtouch dies, each opponent sacrifices a nontoken creature of their choice.".into(),
            ..Default::default()
        },
    )
}

fn composing_cards() -> Vec<CardDefinition> {
    vec![
        aim_synthoids(),
        ant_mans_army(),
        borough_backup(),
        kree_sentinel(),
        savage_land_dinosaur(),
        giant_sized_flying_ant(),
        herbie_scout_unit(),
        hydra_troopers(),
        rapid_rescue(),
        restorative_technique(),
        avengers_disassembled(),
        black_panther_vanguard(),
        call_damage_control(),
        decoy_ploy(),
        epic_fight(),
        ka_zar(),
        mole_man(),
        origin_of_the_avengers(),
        rick_jones(),
        crimson_operative(),
        fin_fang_foom(),
        hellcat_undying_vigilante(),
        hex_magic(),
        iron_lad_diverging_destiny(),
        reptil_dinomorpher(),
        shield_flying_car(),
        i_am_iron_man(),
        multiversal_incursion(),
        photon_blast_barrage(),
        kun_lun_warrior(),
        super_speed(),
        super_strength(),
        super_villain_lockup(),
        daredevil_man_without_fear(),
        grim_reaper_lethal_legionnaire(),
        killmonger_scourge_of_wakanda(),
        moonstone_harsh_mistress(),
    ]
}

const BASIC_LANDCYCLING_TEXT: &str = "Basic landcycling {2} ({2}, Discard this card: Search your library for a basic land card, reveal it, put it into your hand, then shuffle.)";

fn basic_landcycling() -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition::typecycling(ManaCost::parse("{2}"), CardPredicate::basic_land())
}

fn aim_synthoids() -> CardDefinition {
    creature_card(
        "msh.a_i_m_synthoids",
        "f29dee50-ea7e-4a54-bc91-99928a8405e3",
        "A.I.M. Synthoids",
        "{2}",
        &["Robot", "Villain"],
        (1, 3),
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Artifact]),
            abilities: vec![Ability::enters(vec![Effect::Surveil { count: 2 }])],
            text_box: "When this creature enters, surveil 2. (Look at the top two cards of your library, then put any number of them into your graveyard and the rest on top of your library in any order.)".into(),
            ..Default::default()
        },
    )
}

fn ant_mans_army() -> CardDefinition {
    creature_card(
        "msh.ant_mans_army",
        "61a89566-06c1-404f-8217-e5276e2dc5a2",
        "Ant-Man's Army",
        "{2}{G}",
        &["Insect"],
        (3, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::choose_one(vec![
                vec![Effect::create_tokens("token.food", 1)],
                vec![Effect::create_tokens("token.treasure", 1)],
            ])])],
            text_box: "When this creature enters, create a Food token or a Treasure token. (A Food token is an artifact with \"{2}, {T}, Sacrifice this token: You gain 3 life.\" A Treasure token is an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")".into(),
            ..Default::default()
        },
    )
}

fn borough_backup() -> CardDefinition {
    CardDefinition {
        key: "msh.borough_backup",
        scryfall_id: "bb753ac8-67e1-44b0-b404-37f04c2b7438",
        printed: PrintedCharacteristics {
            name: "Borough Backup".into(),
            mana_cost: Some(ManaCost::parse("{4}{W}")),
            types: sorcery(),
            spell_effects: vec![Effect::create_tokens("token.hero_3_2_w_vigilance", 2)],
            activated_abilities: vec![basic_landcycling()],
            text_box: format!("Create two 3/2 white Hero creature tokens with vigilance.\n{BASIC_LANDCYCLING_TEXT}").into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn kree_sentinel() -> CardDefinition {
    creature_card(
        "msh.kree_sentinel",
        "ba5e441d-d036-4080-9571-6cf76df7b452",
        "Kree Sentinel",
        "{4}{R}",
        &["Kree", "Robot", "Villain"],
        (5, 5),
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Artifact]),
            keywords: Keywords::of(&[Keyword::Reach]),
            activated_abilities: vec![basic_landcycling()],
            text_box: format!("Reach\n{BASIC_LANDCYCLING_TEXT}").into(),
            ..Default::default()
        },
    )
}

fn savage_land_dinosaur() -> CardDefinition {
    creature_card(
        "msh.savage_land_dinosaur",
        "562bd376-3fba-4de0-b9fc-183004b03732",
        "Savage Land Dinosaur",
        "{4}{G}{G}",
        &["Dinosaur"],
        (7, 6),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            activated_abilities: vec![basic_landcycling()],
            text_box: format!("Trample\n{BASIC_LANDCYCLING_TEXT}").into(),
            ..Default::default()
        },
    )
}

fn giant_sized_flying_ant() -> CardDefinition {
    let nonland = || TargetSpec::permanent(CardPredicate::nonland());
    creature_card(
        "msh.giant_sized_flying_ant",
        "da529bb3-725b-41aa-ac34-b4117ff5d95b",
        "Giant-Sized Flying Ant",
        "{3}{U}",
        &["Insect"],
        (3, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash, Keyword::Flying]),
            abilities: vec![Ability::enters(TriggerProgram::Modes(Modes {
                modes: vec![
                    vec![on_target(nonland(), vec![Effect::tap(ObjectSelector::Target(nonland()))])],
                    vec![on_target(nonland(), vec![Effect::untap(ObjectSelector::Target(nonland()))])],
                ],
                ..Default::default()
            }))],
            text_box: "Flash\nFlying\nWhen this creature enters, choose one \u{2014}\n\u{2022} Tap target nonland permanent.\n\u{2022} Untap target nonland permanent.".into(),
            ..Default::default()
        },
    )
}

fn herbie_scout_unit() -> CardDefinition {
    creature_card(
        "msh.h_e_r_b_i_e_scout_unit",
        "3496d0d4-3fab-4ea4-8986-afe5a7155ec6",
        "H.E.R.B.I.E. Scout Unit",
        "{4}",
        &["Robot", "Scout"],
        (2, 1),
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Artifact]),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![
                Effect::draw_cards(1.into()),
                Effect::select_cards(
                    ObjectSelector::Zone(ZoneType::Hand),
                    CardPredicate::card_type(CardType::Land),
                    0,
                    1.into(),
                    vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                    vec![],
                ),
            ])],
            text_box: "Flying\nWhen this creature enters, draw a card, then you may put a land card from your hand onto the battlefield tapped.".into(),
            ..Default::default()
        },
    )
}

fn hydra_troopers() -> CardDefinition {
    creature_card(
        "msh.hydra_troopers",
        "40c202f1-6e0d-42f4-a41e-e0be3362d585",
        "HYDRA Troopers",
        "{2}{B}",
        &["Human", "Soldier", "Villain"],
        (3, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::If {
                condition: two_creature_cards_in_your_graveyard(),
                then: vec![Effect::CreateToken {
                    token: "token.villain".into(),
                    count: 1.into(),
                    tapped_and_attacking: false,
                    tapped: true,
                    base_pt: None,
                }],
                otherwise: vec![Effect::MillCards {
                    count: 2.into(),
                    target: None,
                    player: None,
                }],
            }])],
            text_box: "When this creature enters, create a tapped 2/1 black Villain creature token with menace if there are two or more creature cards in your graveyard. Otherwise, mill two cards. (Put the top two cards of your library into your graveyard.)".into(),
            ..Default::default()
        },
    )
}

fn rapid_rescue() -> CardDefinition {
    CardDefinition {
        key: "msh.rapid_rescue",
        scryfall_id: "d739e636-681e-4423-84e3-91efd02b2c94",
        printed: PrintedCharacteristics {
            name: "Rapid Rescue".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: instant(),
            spell_effects: vec![
                Effect::MillCards {
                    count: 2.into(),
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
                Effect::gain_life(2),
            ],
            text_box: "Mill two cards. You may put a permanent card from among the milled cards into your hand. You gain 2 life. (To mill two cards, put the top two cards of your library into your graveyard.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn restorative_technique() -> CardDefinition {
    let creature = || TargetSpec::creature();
    CardDefinition {
        key: "msh.restorative_technique",
        scryfall_id: "dbe9102d-b92b-4c32-93f6-5b6dc0fa08e6",
        printed: PrintedCharacteristics {
            name: "Restorative Technique".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: sorcery(),
            spell_effects: vec![
                on_target(
                    TargetSpec::player(),
                    vec![Effect::ForPlayer {
                        player: PlayerSelector::Target(Box::new(TargetSpec::player())),
                        effects: vec![
                            Effect::gain_life(2),
                            Effect::search_library(
                                CardPredicate::basic_land(),
                                1.into(),
                                vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                            ),
                        ],
                    }],
                ),
                Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, creature()),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::Target(creature()),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                },
            ],
            text_box: "Target player gains 2 life, then searches their library for a basic land card, puts it onto the battlefield tapped, then shuffles. Put a +1/+1 counter on up to one target creature.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn avengers_disassembled() -> CardDefinition {
    let land = || TargetSpec::permanent(CardPredicate::card_type(CardType::Land));
    CardDefinition {
        key: "msh.avengers_disassembled",
        scryfall_id: "72d3e750-870b-497d-80d7-e3df097db554",
        printed: PrintedCharacteristics {
            name: "Avengers Disassembled".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{R}")),
            types: sorcery(),
            spell_effects: vec![Effect::Modal(Modes {
                min: 1,
                up_to: Some(2.into()),
                modes: vec![
                    vec![Effect::deal_damage(
                        3,
                        ObjectSelector::each(ObjectClause::creature()),
                    )],
                    vec![on_target(
                        land(),
                        vec![
                            Effect::destroy(ObjectSelector::Target(land())),
                            Effect::ForPlayer {
                                player: PlayerSelector::TargetController,
                                effects: vec![Effect::choose_one(vec![
                                    vec![Effect::search_library(
                                        CardPredicate::basic_land(),
                                        1.into(),
                                        vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                                    )],
                                    vec![],
                                ])],
                            },
                        ],
                    )],
                ],
                ..Default::default()
            })],
            text_box: "Choose one or both \u{2014}\n\u{2022} Avengers Disassembled deals 3 damage to each creature.\n\u{2022} Destroy target land. Its controller may search their library for a basic land card, put it onto the battlefield tapped, then shuffle.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn black_panther_vanguard() -> CardDefinition {
    legendary_creature(
        "msh.black_panther_vanguard",
        "9e308f77-206b-4c9d-bfba-f4c476ea574a",
        "Black Panther, Vanguard",
        "{2}{G}{W}",
        &["Human", "Warrior", "Hero"],
        (4, 4),
        PrintedCharacteristics {
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(hero().and_not(CardPredicate::token())),
                TriggerProgram::Modes(Modes {
                    modes: vec![
                        vec![Effect::create_tokens("token.soldier_1_1_w", 1)],
                        vec![Effect::until_end_of_turn(
                            ObjectSelector::each_you_control(CardPredicate::creature()),
                            Modification::pump(1, 1),
                        )],
                    ],
                    ..Default::default()
                }),
            )],
            text_box: "Whenever another nontoken Hero you control enters, choose one \u{2014}\n\u{2022} Create a 1/1 white Soldier creature token.\n\u{2022} Creatures you control get +1/+1 until end of turn.".into(),
            ..Default::default()
        },
    )
}

fn return_graveyard_card(predicate: CardPredicate) -> Vec<Effect> {
    let spec = TargetSpec::graveyard_card_you_own(predicate);
    vec![on_target(
        spec.clone(),
        vec![Effect::return_to_hand(ObjectSelector::Target(spec))],
    )]
}

fn call_damage_control() -> CardDefinition {
    CardDefinition {
        key: "msh.call_damage_control",
        scryfall_id: "de1ed886-c33b-4cfd-8442-944cec654a8b",
        printed: PrintedCharacteristics {
            name: "Call Damage Control".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: sorcery(),
            spell_effects: vec![Effect::Modal(Modes {
                min: 0,
                up_to: Some(2.into()),
                modes: [CardType::Artifact, CardType::Creature, CardType::Enchantment, CardType::Land]
                    .into_iter()
                    .map(|kind| return_graveyard_card(CardPredicate::card_type(kind)))
                    .collect(),
                ..Default::default()
            })],
            text_box: "Choose up to two. Return those cards from your graveyard to your hand.\n\u{2022} Target artifact card.\n\u{2022} Target creature card.\n\u{2022} Target enchantment card.\n\u{2022} Target land card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn decoy_ploy() -> CardDefinition {
    CardDefinition {
        key: "msh.decoy_ploy",
        scryfall_id: "d8719b74-48ef-4f68-b59a-949edd644ddc",
        printed: PrintedCharacteristics {
            name: "Decoy Ploy".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: instant(),
            spell_effects: vec![Effect::Modal(Modes {
                min: 1,
                up_to: Some(2.into()),
                modes: vec![
                    return_graveyard_card(CardPredicate::subtype("Villain")),
                    return_graveyard_card(hero()),
                ],
                ..Default::default()
            })],
            text_box: "Choose one or both \u{2014}\n\u{2022} Return target Villain card from your graveyard to your hand.\n\u{2022} Return target Hero card from your graveyard to your hand.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn epic_fight() -> CardDefinition {
    let double = |spec: TargetSpec| {
        let power =
            ObjectSelector::Target(spec.clone()).property(ObjectProperty::Power, Aggregate::Sum);
        let toughness = ObjectSelector::Target(spec.clone())
            .property(ObjectProperty::Toughness, Aggregate::Sum);
        Effect::until_end_of_turn(
            ObjectSelector::Target(spec),
            Modification::ModifyPt { power, toughness },
        )
    };
    CardDefinition {
        key: "msh.epic_fight",
        scryfall_id: "d521b80b-4b0b-4d69-bd95-4c83feaf2145",
        printed: PrintedCharacteristics {
            name: "Epic Fight".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: sorcery(),
            spell_effects: vec![Effect::Modal(Modes {
                min: 1,
                up_to: Some(2.into()),
                modes: vec![
                    vec![on_target(
                        TargetSpec::creature(),
                        vec![double(TargetSpec::creature())],
                    )],
                    vec![
                        on_target(TargetSpec::creature_you_control(), vec![]),
                        on_target(
                            TargetSpec::creature_opponent_controls(),
                            // Named by spec: clause numbers span both modes when both are chosen.
                            vec![Effect::Fight {
                                first: ObjectSelector::Target(TargetSpec::creature_you_control()),
                                second: ObjectSelector::Target(TargetSpec::creature_opponent_controls()),
                            }],
                        ),
                    ],
                ],
                ..Default::default()
            })],
            text_box: "Choose one or both \u{2014}\n\u{2022} Double target creature's power and toughness until end of turn.\n\u{2022} Target creature you control fights target creature an opponent controls. (Each deals damage equal to its power to the other.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// "You may play lands from [scope]": a land predicate matches no spell, so
/// the permission offers land plays only.
fn land_play(scope: PlayScope) -> StaticAbility {
    StaticAbility::PlayPermission(Arc::new(StaticPlay::new(
        scope,
        PlayTerms {
            play_lands: true,
            predicate: CardPredicate::card_type(CardType::Land),
            ..PlayTerms::default()
        },
    )))
}

fn ka_zar() -> CardDefinition {
    legendary_creature(
        "msh.ka_zar_of_the_savage_land",
        "caf70fc5-87a0-4b4d-bedd-74dd09569bed",
        "Ka-Zar of the Savage Land",
        "{4}{G}",
        &["Human", "Barbarian", "Hero"],
        (3, 2),
        PrintedCharacteristics {
            statics: vec![
                StaticAbility::LookAtLibraryTop,
                land_play(PlayScope::LibraryTop { owner: Actor::You }),
            ],
            abilities: vec![Ability::enters(vec![Effect::create_tokens("token.zabu", 1)])],
            text_box: "You may look at the top card of your library any time.\nYou may play lands from the top of your library.\nWhen Ka-Zar enters, create Zabu, a legendary 2/2 green Cat creature token with \"Landfall \u{2014} Whenever a land you control enters, put a +1/+1 counter on Zabu.\"".into(),
            ..Default::default()
        },
    )
}

fn mole_man() -> CardDefinition {
    legendary_creature(
        "msh.mole_man_moloid_master",
        "1b406cc5-75c9-430a-83a2-de0f2a8aeae6",
        "Mole Man, Moloid Master",
        "{2}{G}",
        &["Human", "Villain"],
        (1, 1),
        PrintedCharacteristics {
            statics: vec![land_play(PlayScope::Zone {
                zone: ZoneType::Graveyard,
                owner: Actor::You,
            })],
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::card_type(CardType::Land)),
                vec![Effect::create_tokens("token.moloid", 1)],
            )],
            text_box: "You may play lands from your graveyard.\nLandfall \u{2014} Whenever a land you control enters, create a 1/1 green Minion creature token named Moloid with \"Whenever this token attacks, you may mill a card.\"".into(),
            ..Default::default()
        },
    )
}

fn origin_of_the_avengers() -> CardDefinition {
    CardDefinition {
        key: "msh.origin_of_the_avengers",
        scryfall_id: "9b0701e8-e365-425a-b897-92f4df9edcb8",
        printed: PrintedCharacteristics {
            name: "Origin of the Avengers".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(1, vec![Effect::Scry { count: 2 }]),
                Ability::chapter(
                    2,
                    vec![Effect::select_cards(
                        ObjectSelector::Zone(ZoneType::Hand),
                        CardPredicate {
                            card_type: Some(CardType::Creature),
                            max_mana_value: Some(3),
                            ..hero()
                        },
                        0,
                        1.into(),
                        vec![Effect::move_to(ObjectSelector::Selected, ZoneType::Battlefield)],
                        vec![Effect::draw_cards(1.into())],
                    )],
                ),
                Ability::chapter(
                    3,
                    vec![Effect::put_counters(
                        ObjectSelector::each_you_control(CardPredicate::creature()),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                ),
            ],
            text_box: "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after III.)\nI \u{2014} Scry 2.\nII \u{2014} You may put a Hero creature card with mana value 3 or less from your hand onto the battlefield. If you don't, draw a card.\nIII \u{2014} Put a +1/+1 counter on each creature you control.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rick_jones() -> CardDefinition {
    legendary_creature(
        "msh.rick_jones_destined_sidekick",
        "29bffd7c-73be-4185-976b-36a42a4512fe",
        "Rick Jones, Destined Sidekick",
        "{G}",
        &["Human", "Advisor"],
        (0, 3),
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![
                    Effect::MillCards {
                        count: 4.into(),
                        target: None,
                        player: None,
                    },
                    Effect::select_cards(
                        ObjectSelector::CardsThisWay,
                        CardPredicate {
                            any_of: vec![hero(), CardPredicate::card_type(CardType::Enchantment)],
                            ..Default::default()
                        },
                        0,
                        1.into(),
                        vec![Effect::return_to_hand(ObjectSelector::Selected)],
                        vec![],
                    ),
                ],
                ..Default::default()
            }],
            text_box: "{3}, {T}: Mill four cards. You may put a Hero or enchantment card from among those cards into your hand. (To mill four cards, put the top four cards of your library into your graveyard.)".into(),
            ..Default::default()
        },
    )
}

fn hex_magic() -> CardDefinition {
    CardDefinition {
        key: "msh.hex_magic",
        scryfall_id: "259bed47-1950-43ae-8efd-3009537529a8",
        printed: PrintedCharacteristics {
            name: "Hex Magic".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            subtypes: vec!["Arcane".into()],
            spell_effects: vec![
                Effect::exile(ObjectSelector::Zone(ZoneType::Hand)),
                Effect::GrantPlay {
                    what: ObjectSelector::Moved,
                    until: PlayDuration::ThroughYourNextTurn,
                    terms: Box::new(PlayTerms {
                        play_lands: true,
                        ..PlayTerms::default()
                    }),
                },
                Effect::draw_cards(ObjectSelector::Moved.count()),
            ],
            text_box: "Exile all the cards from your hand, then draw that many cards. Until the end of your next turn, you may play cards exiled this way.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn i_am_iron_man() -> CardDefinition {
    let target = ObjectSelector::Target(TargetSpec::permanent(CardPredicate {
        card_types_any: vec![CardType::Artifact, CardType::Creature],
        ..Default::default()
    }));
    CardDefinition {
        key: "msh.i_am_iron_man",
        scryfall_id: "9c401abb-5978-41c0-962b-0432f9433929",
        printed: PrintedCharacteristics {
            name: "I Am Iron Man".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::until_end_of_turn(
                    target.clone(),
                    Modification::SetTypes {
                        types: vec![CardType::Artifact, CardType::Creature],
                        subtypes: vec![],
                    },
                ),
                Effect::until_end_of_turn(
                    target.clone(),
                    Modification::SetBasePt {
                        power: Some(4.into()),
                        toughness: Some(4.into()),
                    },
                ),
                Effect::until_end_of_turn(
                    target,
                    Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                ),
                Effect::draw_cards(1.into()),
            ],
            text_box: "Until end of turn, target artifact or creature becomes an artifact creature with base power and toughness 4/4 and gains flying.\nDraw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn multiversal_incursion() -> CardDefinition {
    CardDefinition {
        key: "msh.multiversal_incursion",
        scryfall_id: "8a505f6f-933c-4644-838f-897f5e4133b0",
        printed: PrintedCharacteristics {
            name: "Multiversal Incursion".into(),
            mana_cost: Some(ManaCost::parse("{5}{U}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::CreateTokenCopy {
                count: 1.into(),
                of: ObjectSelector::each_you_control(CardPredicate::creature().and_not(CardPredicate::token())),
                exceptions: vec![CopyException::Nonlegendary],
                tapped: false,
                tapped_and_attacking: false,
            }],
            text_box: "For each nontoken creature you control, create a token that's a copy of that creature, except it isn't legendary.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn photon_blast_barrage() -> CardDefinition {
    CardDefinition {
        key: "msh.photon_blast_barrage",
        scryfall_id: "f85a77d2-e11e-44bc-a1e7-d783cd49d714",
        printed: PrintedCharacteristics {
            name: "Photon Blast Barrage".into(),
            mana_cost: Some(ManaCost::parse("{X}{R}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::YouCastThis,
                program: vec![Effect::Repeat {
                    count: EffectValue::X,
                    effect: Box::new(Effect::CopyTriggeringObject),
                }]
                .into(),
            }],
            spell_effects: vec![Effect::deal_damage(
                1,
                ObjectSelector::Target(TargetSpec::creature()),
            )],
            text_box: "When you cast this spell, copy it X times. You may choose new targets for the copies.\nPhoton Blast Barrage deals 1 damage to target creature.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fin_fang_foom() -> CardDefinition {
    legendary_creature(
        "msh.fin_fang_foom",
        "7777fac1-7bf5-4454-960d-26ec3183e392",
        "Fin Fang Foom",
        "{2}{R}{R}",
        &["Alien", "Dragon", "Villain"],
        (3, 5),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::Casts {
                    who: Actor::You,
                    predicate: CardPredicate::instant_or_sorcery(),
                    nth: None,
                    targets: SpellTargetFilter::Matches {
                        quantifier: SpellTargetQuantifier::Any,
                        player: None,
                        permanent: Some(TriggerSubject::matching(
                            Actor::AnyPlayer,
                            CardPredicate {
                                any_of: vec![
                                    CardPredicate::card_type(CardType::Artifact),
                                    CardPredicate::card_type(CardType::Land),
                                ],
                                ..Default::default()
                            },
                            false,
                        )),
                    },
                    owner: Actor::AnyPlayer, cast_from: None, },
                program: vec![
                    Effect::CopyTriggeringObject,
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 2),
                ]
                .into(),
            }],
            text_box: "Flying\nWhenever you cast an instant or sorcery spell that targets an artifact or land, copy that spell. You may choose new targets for the copy. Put two +1/+1 counters on Fin Fang Foom.".into(),
            ..Default::default()
        },
    )
}

fn hellcat_undying_vigilante() -> CardDefinition {
    legendary_creature(
        "msh.hellcat_undying_vigilante",
        "d7922c5f-d6ee-4b62-a537-3be5aa280e10",
        "Hellcat, Undying Vigilante",
        "{G}{G}",
        &["Human", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Haste]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::dies(TriggerSubject::This),
                program: vec![
                    Effect::return_to_owner(
                        ObjectSelector::This,
                        false,
                        Some(EntryCounters {
                            kind: CounterKind::PlusOnePlusOne,
                            count: 1.into(),
                        }),
                    ),
                    Effect::indefinitely(ObjectSelector::Moved, Modification::LoseAllAbilities),
                    Effect::indefinitely(
                        ObjectSelector::Moved,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                    ),
                ]
                .into(),
            }],
            text_box: "Haste\nWhen Hellcat dies, return her to the battlefield under her owner's control with a +1/+1 counter on her. She loses all abilities and gains haste.".into(),
            ..Default::default()
        },
    )
}

fn iron_lad_diverging_destiny() -> CardDefinition {
    legendary_creature(
        "msh.iron_lad_diverging_destiny",
        "355e7197-2f20-43b6-9305-73c4e1fd4a3c",
        "Iron Lad, Diverging Destiny",
        "{2}{U}",
        &["Human", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Artifact]),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            statics: vec![StaticAbility::LookAtLibraryTop],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![
                    Effect::RevealLibraryTop,
                    Effect::If {
                        condition: Condition::CardsThisWayMatch(artifact()),
                        then: vec![Effect::draw_cards(1.into())],
                        otherwise: vec![],
                    },
                ],
                ..Default::default()
            }],
            text_box: "Flying, vigilance\nYou may look at the top card of your library any time.\n{T}: Reveal the top card of your library. If it's an artifact card, draw a card.".into(),
            ..Default::default()
        },
    )
}

fn reptil_dinomorpher() -> CardDefinition {
    let dinosaur_hero = vec!["Dinosaur".to_string(), "Hero".to_string()];
    let morph =
        |cost: &str, power: i32, toughness: i32, keywords: &[Keyword]| ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse(cost),
            effects: vec![
                Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::SetCreatureTypes(dinosaur_hero.clone()),
                ),
                Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::SetBasePt {
                        power: Some(power.into()),
                        toughness: Some(toughness.into()),
                    },
                ),
                Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::AddKeywords(Keywords::of(keywords)),
                ),
            ],
            ..Default::default()
        };
    legendary_creature(
        "msh.reptil_dinomorpher",
        "472db3f2-23df-46c1-86c6-f35fbe5ab4e3",
        "Reptil, Dinomorpher",
        "{G}",
        &["Human", "Hero"],
        (1, 2),
        PrintedCharacteristics {
            activated_abilities: vec![
                morph("{3}", 3, 5, &[Keyword::Reach, Keyword::Vigilance]),
                morph("{6}", 6, 6, &[Keyword::Trample]),
            ],
            text_box: "Brontosaurus — {3}: Until end of turn, Reptil becomes a Dinosaur Hero with base power and toughness 3/5 and gains reach and vigilance.\nTyrannosaurus Rex — {6}: Until end of turn, Reptil becomes a Dinosaur Hero with base power and toughness 6/6 and gains trample.".into(),
            ..Default::default()
        },
    )
}

fn shield_flying_car() -> CardDefinition {
    let own = TargetSpec::creature_you_control();
    CardDefinition {
        key: "msh.shield_flying_car",
        scryfall_id: "8e651410-b829-4468-b866-a9dd15f909ad",
        printed: PrintedCharacteristics {
            name: "S.H.I.E.L.D. Flying Car".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Vehicle".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flash, Keyword::Flying]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, own.clone()),
                effects: vec![
                    Effect::exile(ObjectSelector::Target(own)),
                    Effect::at_next_end_step(
                        ObjectSelector::Moved,
                        vec![Effect::return_to_owner(ObjectSelector::Remembered, false, None)],
                    ),
                ],
            }])],
            activated_abilities: vec![crew_ability(1)],
            text_box: "Flash\nFlying\nWhen this Vehicle enters, exile up to one target creature you control. Return that card to the battlefield under its owner's control at the beginning of the next end step.\nCrew 1 (Tap any number of creatures you control with total power 1 or more: This Vehicle becomes an artifact creature until end of turn.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn crimson_operative() -> CardDefinition {
    creature_card(
        "msh.crimson_operative",
        "c4bc077c-f220-47a5-aaf4-5324ca23d0c5",
        "Crimson Operative",
        "{3}{R}",
        &["Human", "Villain"],
        (3, 2),
        PrintedCharacteristics {
            types: CardTypes::new([CardType::Artifact]),
            abilities: vec![
                Ability::prowess(),
                Ability::enters(Effect::exile_top_to_play(1, PlayDuration::ThroughYourNextTurn)),
            ],
            text_box: "Prowess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn.)\nWhen this creature enters, exile the top card of your library. Until the end of your next turn, you may play that card.".into(),
            ..Default::default()
        },
    )
}

fn kun_lun_warrior() -> CardDefinition {
    creature_card(
        "msh.kun_lun_warrior",
        "e6e8359d-12be-49be-8cbe-6a3b8506a9e6",
        "K'un-Lun Warrior",
        "{1}{R}",
        &["Human", "Warrior", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::OptionalPayment {
                cost: PaymentCost::AnyOf(vec![
                    PaymentCost::Sacrifice(SacrificeCost {
                        count: 1,
                        predicate: CardPredicate::card_type(CardType::Artifact),
                        another: false,
                        attached_to_source: false,
                    }),
                    PaymentCost::Discard,
                ]),
                if_paid: vec![Effect::draw_cards(1.into())],
                if_declined: vec![],
            }])],
            text_box: "When this creature enters, you may sacrifice an artifact or discard a card. If you do, draw a card.".into(),
            ..Default::default()
        },
    )
}

fn super_speed() -> CardDefinition {
    CardDefinition {
        key: "msh.super_speed",
        scryfall_id: "2aa2e596-e5e0-4c60-8eea-14adda1cdaae",
        printed: PrintedCharacteristics {
            name: "Super Speed".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            keywords: Keywords::of(&[Keyword::Flash]),
            spell_effects: vec![Effect::enchant(TargetSpec::creature())],
            abilities: vec![Ability::enters(vec![Effect::until_end_of_turn(
                ObjectSelector::Attached,
                Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike])),
            )])],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::pump(1, 0),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                ],
            )],
            text_box: "Flash\nEnchant creature\nWhen this Aura enters, enchanted creature gains first strike until end of turn.\nEnchanted creature gets +1/+0 and has haste.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn super_strength() -> CardDefinition {
    CardDefinition {
        key: "msh.super_strength",
        scryfall_id: "1d24d200-63d4-44cf-8d3a-6c6ece5e16ff",
        printed: PrintedCharacteristics {
            name: "Super Strength".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(TargetSpec::creature())],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::pump(4, 4),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                    Modification::GrantStatic(Box::new(StaticAbility::Ward(PaymentCost::Mana(
                        ManaCost::parse("{1}"),
                    )))),
                ],
            )],
            text_box: "Enchant creature\nEnchanted creature gets +4/+4 and has trample and ward {1}. (Whenever enchanted creature becomes the target of a spell or ability an opponent controls, counter it unless that player pays {1}.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn super_villain_lockup() -> CardDefinition {
    CardDefinition {
        key: "msh.super_villain_lockup",
        scryfall_id: "1af5a1ca-3d11-45e3-ba12-c455c5a7fea1",
        printed: PrintedCharacteristics {
            name: "Super Villain Lockup".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::enters(vec![Effect::exile_until_source_leaves(
                TargetSpec::permanent_opponent_controls(CardPredicate {
                    tapped: true,
                    ..CardPredicate::creature()
                }),
                1,
            )])],
            text_box: "Flash\nWhen this enchantment enters, exile target tapped creature an opponent controls until this enchantment leaves the battlefield.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn daredevil_man_without_fear() -> CardDefinition {
    let attack = Ability::Triggered {
        condition: TriggerCondition::Attacks {
            subject: TriggerSubject::you_control(CardPredicate::creature()),
            per: Per::Batch,
            attackers: AttackSize::Any,
            attacked: Actor::AnyPlayer,
            attacked_kind: Default::default(),
            nth: None,
        },
        intervening_if: None,
        program: vec![Effect::choose_one(vec![
            vec![
                Effect::exile(ObjectSelector::LibraryTop(Box::new(1.into()))),
                Effect::If {
                    condition: Condition::at_least(
                        ObjectSelector::Moved.matching(hero()).count(),
                        1,
                    ),
                    then: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::pump(2, 1),
                    )],
                    otherwise: Vec::new(),
                },
                Effect::GrantPlay {
                    what: ObjectSelector::Moved,
                    until: PlayDuration::ThisTurn,
                    terms: Box::new(PlayTerms {
                        play_lands: true,
                        ..PlayTerms::default()
                    }),
                },
            ],
            vec![],
        ])]
        .into(),
    };
    legendary_creature(
        "msh.daredevil_man_without_fear",
        "14e821bb-55cc-474e-9b63-0ceecc2666c1",
        "Daredevil, Man Without Fear",
        "{2}{R}{W}",
        &["Human", "Hero"],
        (3, 4),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance, Keyword::Haste]),
            statics: vec![StaticAbility::LookAtLibraryTop],
            abilities: vec![attack],
            text_box: "Vigilance, haste\nRadar Sense \u{2014} You may look at the top card of your library any time.\nWhenever you attack, you may exile the top card of your library. If that card is a Hero card, Daredevil gets +2/+1 until end of turn. You may play that card this turn.".into(),
            ..Default::default()
        },
    )
}

fn grim_reaper_lethal_legionnaire() -> CardDefinition {
    let creature_card = || TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    legendary_creature(
        "msh.grim_reaper_lethal_legionnaire",
        "4b1cedfe-4712-4602-a8a8-112bd54c9938",
        "Grim Reaper, Lethal Legionnaire",
        "{3}{B}",
        &["Human", "Villain"],
        (3, 4),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::parse("{3}{B}")),
                    if_paid: vec![Effect::WhenYouDo {
                        x: None,
                        program: vec![Effect::TargetClause {
                            requirement: TargetRequirement::one(creature_card()),
                            effects: vec![Effect::Move {
                                unrevealed: false,
                                face_down: false,
                                what: ObjectSelector::Target(creature_card()),
                                to: ZoneType::Battlefield,
                                tapped: true,
                                transformed: false,
                                attacking: true,
                                under: None,
                                with_counter: Some(EntryCounters {
                                    kind: CounterKind::Finality,
                                    count: 1.into(),
                                }),
                                entry_modifications: Vec::new(),
                                linked: None,
                                attach_to: None,
                                library_end: None,
                            }],
                        }]
                        .into(),
                    }],
                    if_declined: Vec::new(),
                }]
                .into(),
            }],
            text_box: "Whenever Grim Reaper attacks, you may pay {3}{B}. When you do, return target creature card from your graveyard to the battlefield tapped and attacking with a finality counter on it. (If a creature with a finality counter on it would die, exile it instead.)".into(),
            ..Default::default()
        },
    )
}

fn killmonger_scourge_of_wakanda() -> CardDefinition {
    let target = TargetSpec::permanent_opponent_controls(CardPredicate::nonland());
    legendary_creature(
        "msh.killmonger_scourge_of_wakanda",
        "5060aa13-4b33-4b3a-8bdb-dd81308fa3e3",
        "Killmonger, Scourge of Wakanda",
        "{2}{B}{G}",
        &["Human", "Mercenary", "Villain"],
        (3, 3),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![
                Effect::may_sacrifice(CardPredicate::creature(), true),
                Effect::if_you_do(vec![Effect::WhenYouDo {
                    x: None,
                    program: vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(target.clone()),
                        effects: vec![Effect::destroy(ObjectSelector::Target(target))],
                    }]
                    .into(),
                }]),
            ])],
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::at_least(
                    ObjectSelector::Zone(ZoneType::Graveyard)
                        .matching(CardPredicate::creature())
                        .count(),
                    2,
                )),
                vec![Modification::ModifyPt {
                    power: EffectValue::Fixed(2),
                    toughness: EffectValue::Fixed(1),
                }],
            )],
            text_box: "When Killmonger enters, you may sacrifice another creature. When you do, destroy target nonland permanent an opponent controls.\nAs long as there are two or more creature cards in your graveyard, Killmonger gets +2/+1.".into(),
            ..Default::default()
        },
    )
}

fn moonstone_harsh_mistress() -> CardDefinition {
    legendary_creature(
        "msh.moonstone_harsh_mistress",
        "1a1b2bd0-e17d-4b34-a8ee-7c913a6bc945",
        "Moonstone, Harsh Mistress",
        "{3}{B}",
        &["Human", "Doctor", "Villain"],
        (2, 4),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Discards {
                    who: Actor::You,
                    per: Per::Object,
                    card: TriggerSubject::any(CardPredicate::default()),
                },
                intervening_if: None,
                program: vec![Effect::select_cards(
                    ObjectSelector::Triggering,
                    CardPredicate::default(),
                    0,
                    1.into(),
                    vec![
                        Effect::exile(ObjectSelector::Selected),
                        Effect::GrantPlay {
                            what: ObjectSelector::Moved,
                            until: PlayDuration::ThroughYourNextTurn,
                            terms: Box::new(PlayTerms {
                                play_lands: true,
                                ..PlayTerms::default()
                            }),
                        },
                    ],
                    Vec::new(),
                )]
                .into(),
            }],
            text_box: "Flying\nWhenever you discard a card, you may exile that card from your graveyard. If you do, until the end of your next turn, you may play that card.".into(),
            ..Default::default()
        },
    )
}

fn wakandan_drone_flock() -> CardDefinition {
    CardDefinition {
        key: "msh.wakandan_drone_flock",
        scryfall_id: "4b12dc1f-2218-4c71-aafa-ea6a26eeb0aa",
        printed: PrintedCharacteristics {
            name: "Wakandan Drone Flock".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Robot".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![Effect::Scry { count: 2 }])],
            text_box: "Flying\nWhen this creature enters, scry 2. (Look at the top two cards of your library, then put any number of them on the bottom and the rest on top in any order.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn training_regimen() -> CardDefinition {
    let mine = || TargetSpec::creature_you_control();
    CardDefinition {
        key: "msh.training_regimen",
        scryfall_id: "a27aee6d-1fc3-4307-bb16-b964d723fe2f",
        printed: PrintedCharacteristics {
            name: "Training Regimen".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            statics: vec![StaticAbility::continuous(
                StaticScope::you_control(CardPredicate {
                    card_type: Some(CardType::Creature),
                    with_counter: Some(CounterKind::PlusOnePlusOne),
                    ..Default::default()
                }),
                None,
                vec![Modification::AddKeywords(Keywords::of(&[Keyword::Trample]))],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![on_target(
                    mine(),
                    vec![Effect::put_counters(
                        ObjectSelector::Target(mine()),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                )]
                .into(),
            }],
            text_box: "Creatures you control with +1/+1 counters on them have trample.\nAt the beginning of combat on your turn, put a +1/+1 counter on target creature you control.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn vision_of_love() -> CardDefinition {
    instant_spell(
        "msh.vision_of_love",
        "5604cee1-a2ea-48ed-88f4-6878bd053fc8",
        "Vision of Love",
        "{1}{R}",
        "You may sacrifice an artifact or discard a card. If you do, draw two cards.",
        vec![Effect::OptionalPayment {
            cost: PaymentCost::AnyOf(vec![
                PaymentCost::Sacrifice(SacrificeCost {
                    count: 1,
                    predicate: CardPredicate {
                        card_type: Some(CardType::Artifact),
                        ..Default::default()
                    },
                    another: false,
                    attached_to_source: false,
                }),
                PaymentCost::Discard,
            ]),
            if_paid: vec![Effect::draw_cards(2.into())],
            if_declined: Vec::new(),
        }],
    )
}

fn undercover_skrull() -> CardDefinition {
    creature_card(
        "msh.undercover_skrull",
        "90b9a3c0-3fd6-403e-9d6c-201342fea0ad",
        "Undercover Skrull",
        "{1}{G}",
        &["Skrull", "Shapeshifter", "Villain"],
        (1, 1),
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::at_least(
                    ObjectSelector::Zone(ZoneType::Graveyard)
                        .matching(CardPredicate::creature())
                        .count(),
                    2,
                )),
                vec![
                    Modification::ModifyPt {
                        power: EffectValue::Fixed(2),
                        toughness: EffectValue::Fixed(2),
                    },
                    Modification::AllCreatureTypes,
                ],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::one_mana_of_any_color(None)],
                ..Default::default()
            }],
            text_box: "As long as there are two or more creature cards in your graveyard, this creature gets +2/+2 and is all creature types.\n{T}: Add one mana of any color.".into(),
            ..Default::default()
        },
    )
}

fn white_widow_free_agent() -> CardDefinition {
    let creatures = TargetSpec::creature();
    let card = TargetSpec::graveyard_card_you_own(CardPredicate {
        card_types_any: vec![CardType::Artifact, CardType::Enchantment],
        ..Default::default()
    });
    legendary_creature(
        "msh.white_widow_free_agent",
        "57da765f-7d87-42ac-9eb0-a49c296fbbf8",
        "White Widow, Free Agent",
        "{3}{W}",
        &["Human", "Hero", "Villain"],
        (2, 3),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(TriggerProgram::Modes(Modes {
                modes: vec![
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::up_to(2, creatures.clone()),
                        effects: vec![Effect::put_counters(
                            ObjectSelector::Targets(creatures),
                            CounterKind::PlusOnePlusOne,
                            1,
                        )],
                    }],
                    vec![on_target(
                        card.clone(),
                        vec![Effect::return_to_hand(ObjectSelector::Target(card))],
                    )],
                ],
                ..Default::default()
            }))],
            text_box: "When White Widow enters, choose one —\n• Put a +1/+1 counter on each of up to two target creatures.\n• Return target artifact or enchantment card from your graveyard to your hand.".into(),
            ..Default::default()
        },
    )
}

fn vision_quest() -> CardDefinition {
    let artifact_creature = CardPredicate {
        card_type: Some(CardType::Creature),
        card_types_any: vec![CardType::Artifact],
        ..Default::default()
    };
    let put = || {
        vec![
            Effect::Move {
                unrevealed: false,
                face_down: false,
                what: ObjectSelector::Selected,
                to: ZoneType::Battlefield,
                tapped: false,
                transformed: false,
                attacking: false,
                under: None,
                with_counter: Some(EntryCounters {
                    kind: CounterKind::PlusOnePlusOne,
                    count: EffectValue::X,
                }),
                entry_modifications: Vec::new(),
                linked: None,
                attach_to: None,
                library_end: None,
            },
            Effect::If {
                condition: Condition::at_least(EffectValue::X, 4),
                then: vec![Effect::until_end_of_turn(
                    ObjectSelector::Moved,
                    Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                )],
                otherwise: Vec::new(),
            },
        ]
    };
    let search = |from, min, effects, if_declined| Effect::SelectCards {
        from,
        predicate: artifact_creature.clone(),
        max_mana_value: Some(Box::new(EffectValue::X)),
        min,
        max: 1.into(),
        may: false,
        distinct_names: false,
        random: false,
        effects,
        if_declined,
    };
    let graveyard = |min| {
        search(
            ObjectSelector::Zone(ZoneType::Graveyard),
            min,
            put(),
            Vec::new(),
        )
    };
    // CR 701.23b: a library search may find nothing and then the graveyard is
    // searched; only a library search shuffles.
    let library_then_graveyard = search(
        ObjectSelector::Zone(ZoneType::Library),
        0,
        [put(), vec![Effect::ShuffleLibrary]].concat(),
        vec![graveyard(0), Effect::ShuffleLibrary],
    );
    CardDefinition {
        key: "msh.vision_quest",
        scryfall_id: "271ee6c8-164b-4d6a-a7c0-3aa8dea10b7d",
        printed: PrintedCharacteristics {
            name: "Vision Quest".into(),
            mana_cost: Some(ManaCost::parse("{X}{U}{R}")),
            types: sorcery(),
            spell_effects: vec![Effect::choose_one(vec![
                vec![graveyard(1)],
                vec![library_then_graveyard],
            ])],
            text_box: "Search your library and/or graveyard for an artifact creature card with mana value X or less and put it onto the battlefield with X additional +1/+1 counters on it. If X is 4 or greater, it gains haste until end of turn. If you search your library this way, shuffle.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn winter_soldier_icy_assassin() -> CardDefinition {
    let equipment = CardPredicate::subtype("Equipment");
    legendary_creature(
        "msh.winter_soldier_icy_assassin",
        "ebf71ffc-6e3e-4ca0-a84a-3c1ebd2b64b1",
        "Winter Soldier, Icy Assassin",
        "{W}{B}",
        &["Human", "Assassin", "Villain"],
        (2, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance, Keyword::Menace]),
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                None,
                vec![Modification::ModifyPt {
                    power: EffectValue::Arithmetic {
                        op: ArithmeticOp::Mul,
                        left: Box::new(
                            ObjectSelector::AttachedTo(Box::new(ObjectSelector::This))
                                .matching(equipment.clone())
                                .count(),
                        ),
                        right: Box::new(2.into()),
                    },
                    toughness: 0.into(),
                }],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{3}{W}{B}"),
                effects: vec![
                    Effect::Move {
                        unrevealed: false,
                        face_down: false,
                        what: ObjectSelector::This,
                        to: ZoneType::Battlefield,
                        tapped: false,
                        transformed: false,
                        attacking: false,
                        under: None,
                        with_counter: Some(CounterKind::Finality.into()),
                        entry_modifications: Vec::new(),
                        linked: None,
                        attach_to: None,
                        library_end: None,
                    },
                    Effect::Attach {
                        attachment: ObjectSelector::chosen(equipment),
                        what: ObjectSelector::Moved,
                        optional: true,
                    },
                ],
                ..Default::default()
            }],
            text_box: "Vigilance, menace\nWinter Soldier gets +2/+0 for each Equipment attached to him.\n{3}{W}{B}: Return this card from your graveyard to the battlefield with a finality counter on him. Then you may attach an Equipment you control to him. (If a creature with a finality counter on it would die, exile it instead.)".into(),
            ..Default::default()
        },
    )
}

fn the_ten_rings() -> CardDefinition {
    CardDefinition {
        key: "msh.the_ten_rings",
        scryfall_id: "2332bc91-b0f2-4911-844d-d1cc915cd6c8",
        printed: PrintedCharacteristics {
            name: "The Ten Rings".into(),
            mana_cost: Some(ManaCost::parse("{8}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Artifact]),
            statics: vec![StaticAbility::controller_has(Modification::MaxHandSize(
                MaxHandSize::Set(10),
            ))],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: Some(Condition::compare(
                    EffectValue::Player {
                        who: PlayerSelector::You,
                        quantity: PlayerQuantity::CardsInHand,
                    },
                    CompareOp::Lt,
                    10,
                )),
                program: vec![Effect::draw_cards(EffectValue::Arithmetic {
                    op: ArithmeticOp::Sub,
                    left: Box::new(10.into()),
                    right: Box::new(EffectValue::Player {
                        who: PlayerSelector::You,
                        quantity: PlayerQuantity::CardsInHand,
                    }),
                })]
                .into(),
            }],
            text_box: "Your maximum hand size is ten.\nAt the beginning of your end step, if you have fewer than ten cards in hand, draw cards equal to the difference.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spell_targets_your_creature() -> TriggerCondition {
    TriggerCondition::Casts {
        owner: Default::default(),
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
        cast_from: None,
    }
}

fn wiccan_rising_magician() -> CardDefinition {
    let spec = || TargetSpec::permanent(CardPredicate::nonland().and_not(CardPredicate::token()));
    legendary_creature(
        "msh.wiccan_rising_magician",
        "5d27ddec-716d-47e5-ac48-365e91b88ff1",
        "Wiccan, Rising Magician",
        "{4}{U}",
        &["Mutant", "Warlock", "Hero"],
        (4, 4),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::another(spec()),
                    effects: vec![
                        Effect::exile(ObjectSelector::Target(spec())),
                        Effect::at_next_end_step(
                            ObjectSelector::Moved,
                            vec![Effect::return_to_owner(
                                ObjectSelector::Remembered,
                                false,
                                None,
                            )],
                        ),
                    ],
                }]
                .into(),
            }],
            text_box: "Flying\nWhenever you cast a noncreature spell, exile another target nonland, nontoken permanent. Return that card to the battlefield under its owner's control at the beginning of the next end step.".into(),
            ..Default::default()
        },
    )
}

fn iron_fist_living_weapon() -> CardDefinition {
    let ping = ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::another_target(TargetSpec::any_target(), |spec| {
            vec![Effect::deal_damage(
                ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
                ObjectSelector::Target(spec),
            )]
        })],
        ..Default::default()
    };
    legendary_creature(
        "msh.iron_fist_living_weapon",
        "5cc2d948-ac8b-4466-b604-3fabc0ab6bb9",
        "Iron Fist, Living Weapon",
        "{2}{R}",
        &["Human", "Warrior", "Hero"],
        (2, 3),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: spell_targets_your_creature(),
                intervening_if: None,
                program: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::GrantActivated(Box::new(ping)),
                )]
                .into(),
            }],
            text_box: "Whenever you cast a spell that targets a creature you control, Iron Fist gains \"{T}: Iron Fist deals damage equal to his power to any other target\" until end of turn.".into(),
            ..Default::default()
        },
    )
}

fn ms_marvel_kamala_khan() -> CardDefinition {
    let hand = EffectValue::player(PlayerSelector::You, PlayerQuantity::CardsInHand);
    legendary_creature(
        "msh.ms_marvel_kamala_khan",
        "9dd2d627-10fc-4045-8545-03bcf75e60ca",
        "Ms. Marvel, Kamala Khan",
        "{2}{U}",
        &["Mutant", "Inhuman", "Hero"],
        (1, 4),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Vigilance]),
            statics: vec![StaticAbility::controller_has(Modification::MaxHandSize(
                MaxHandSize::Unlimited,
            ))],
            abilities: vec![Ability::Triggered {
                condition: spell_targets_your_creature(),
                intervening_if: None,
                program: vec![
                    Effect::draw_cards(1.into()),
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::GrantStatic(Box::new(StaticAbility::continuous(
                            StaticScope::This,
                            None,
                            vec![Modification::SetBasePt {
                                power: Some(hand),
                                toughness: None,
                            }],
                        ))),
                    ),
                ]
                .into(),
            }],
            text_box: "Reach, vigilance\nYou have no maximum hand size.\nEmbiggen Fist \u{2014} Whenever you cast a spell that targets a creature you control, draw a card. Until end of turn, Ms. Marvel gains \"Ms. Marvel's base power is equal to the number of cards in your hand.\"".into(),
            ..Default::default()
        },
    )
}

fn the_masters_of_evil() -> CardDefinition {
    let mut card = legendary_creature(
        "msh.the_masters_of_evil",
        "65ba4439-3282-4179-85b9-67a25e2e5d24",
        "The Masters of Evil",
        "{5}{B}",
        &["Human", "Villain"],
        (5, 6),
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::Matching {
                    whose: Whose::controlled_by(Actor::You),
                    predicate: Box::new(CardPredicate::subtype("Villain")),
                    another: true,
                },
                None,
                vec![Modification::pump(2, 1)],
            )],
            text_box: "Other Villains you control get +2/+1.\n{1}{B}, Discard this card: Search your library for a Plan card, reveal it, put it into your hand, then shuffle.".into(),
            ..Default::default()
        },
    );
    card.printed.activated_abilities = vec![ActivatedAbilityDefinition {
        zone: ActivationZone::Hand,
        costs: vec![PaymentCost::source(How::Discarded)],
        mana_cost: ManaCost::parse("{1}{B}"),
        effects: vec![Effect::search_library(
            CardPredicate::subtype("Plan"),
            1.into(),
            vec![Effect::return_to_hand(ObjectSelector::Selected)],
        )],
        ..Default::default()
    }];
    card
}

fn the_wondrous_wasp() -> CardDefinition {
    let victim = TargetSpec::creature();
    legendary_creature(
        "msh.the_wondrous_wasp",
        "484e80a4-1d5f-4c27-98a8-ee2ef9d6cbdc",
        "The Wondrous Wasp",
        "{1}{U}",
        &["Human", "Hero"],
        (2, 1),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash, Keyword::Flying]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, victim.clone()),
                effects: vec![
                    Effect::tap(ObjectSelector::Target(victim.clone())),
                    Effect::ApplyContinuous {
                        affected: ObjectSelector::Target(victim),
                        modification: Modification::LoseAllAbilities,
                        duration: EffectDuration::WhileSourceOnBattlefield,
                    },
                ],
            }])],
            text_box: "Flash\nFlying\nWasp's Sting \u{2014} When The Wondrous Wasp enters, tap up to one target creature. It loses all abilities for as long as The Wondrous Wasp remains on the battlefield.".into(),
            ..Default::default()
        },
    )
}

fn thunderbolts_conspiracy() -> CardDefinition {
    CardDefinition {
        key: "msh.thunderbolts_conspiracy",
        scryfall_id: "f498c1a4-54d2-4e87-952f-8cf7e408930c",
        printed: PrintedCharacteristics {
            name: "Thunderbolts Conspiracy".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![trigger(
                TriggerCondition::dies(TriggerSubject::you_control(CardPredicate::subtype(
                    "Villain",
                ))),
                vec![Effect::Move {
                    unrevealed: false,
                    face_down: false,
                    what: ObjectSelector::Triggering,
                    to: ZoneType::Battlefield,
                    tapped: false,
                    transformed: false,
                    attacking: false,
                    under: Some(PlayerSelector::Owner),
                    with_counter: Some(CounterKind::Finality.into()),
                    entry_modifications: vec![Modification::AddSubtypes(vec!["Hero".into()])],
                    linked: None,
                    attach_to: None,
                    library_end: None,
                }],
            )],
            text_box: "Flash\nWhenever a Villain you control dies, return it to the battlefield under its owner's control with a finality counter on it. That creature is a Hero in addition to its other types. (If a creature with a finality counter on it would die, exile it instead.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn iron_man_armor() -> CardDefinition {
    let artifacts = ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Artifact));
    let grow = StaticAbility::continuous(
        StaticScope::This,
        None,
        vec![Modification::ModifyPt {
            power: artifacts.clone().count(),
            toughness: artifacts.count(),
        }],
    );
    let animate = |modification| Effect::until_end_of_turn(ObjectSelector::This, modification);
    let mut card = equipment_card(
        "msh.iron_man_armor",
        "361c2f3b-f04e-446b-a683-9195e238daf0",
        "Iron Man Armor",
        "{3}",
        "{2}",
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::pump(2, 1),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                ],
            )],
            abilities: vec![Ability::enters(vec![on_target(
                TargetSpec::creature_you_control(),
                vec![Effect::Attach {
                    attachment: ObjectSelector::This,
                    what: ObjectSelector::ClauseTarget(0),
                    optional: false,
                }],
            )])],
            text_box: "When this Equipment enters, attach it to target creature you control.\nEquipped creature gets +2/+1 and has flying.\n{2}: If this Equipment isn't a creature, it becomes a 0/0 Construct Hero artifact creature with flying and \"This creature gets +1/+1 for each artifact you control\" until end of turn.\nEquip {2}".into(),
            ..Default::default()
        },
    );
    card.printed
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("{2}"),
            effects: vec![Effect::If {
                condition: Condition::Not(Box::new(Condition::SourceMatches(
                    CardPredicate::creature(),
                ))),
                then: vec![
                    animate(Modification::AddTypes(vec![CardType::Creature])),
                    animate(Modification::AddSubtypes(vec![
                        "Construct".into(),
                        "Hero".into(),
                    ])),
                    animate(Modification::SetBasePt {
                        power: Some(0.into()),
                        toughness: Some(0.into()),
                    }),
                    animate(Modification::AddKeywords(Keywords::of(&[Keyword::Flying]))),
                    animate(Modification::GrantStatic(Box::new(grow))),
                ],
                otherwise: Vec::new(),
            }],
            ..Default::default()
        });
    card
}

fn thor_god_of_thunder() -> CardDefinition {
    let spell_or_equipment = CardPredicate {
        any_of: vec![
            CardPredicate::subtype("Equipment"),
            CardPredicate::instant_or_sorcery(),
        ],
        ..Default::default()
    };
    let card = TargetSpec::graveyard_card_you_own(spell_or_equipment);
    legendary_creature(
        "msh.thor_god_of_thunder",
        "cddd314c-c271-475a-b076-01a8599c8015",
        "Thor, God of Thunder",
        "{3}{R}{R}",
        &["God", "Warrior", "Hero"],
        (5, 5),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![
                Ability::enters(vec![on_target(
                    card,
                    vec![
                        Effect::exile(ObjectSelector::ClauseTarget(0)),
                        Effect::GrantPlay {
                            what: ObjectSelector::Moved,
                            until: PlayDuration::ThroughYourNextTurn,
                            terms: Box::new(PlayTerms::default()),
                        },
                    ],
                )]),
                trigger(
                    TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                    vec![on_target(
                        TargetSpec::any_target(),
                        vec![Effect::deal_damage(
                            ObjectSelector::Triggering
                                .property(ObjectProperty::ManaValue, Aggregate::Sum),
                            ObjectSelector::Target(TargetSpec::any_target()),
                        )],
                    )],
                ),
            ],
            text_box: "Flying\nWhen Thor enters, exile target Equipment, instant, or sorcery card from your graveyard. Until the end of your next turn, you may play that card.\nWhenever you cast a noncreature spell, Thor deals damage equal to that spell's mana value to any target.".into(),
            ..Default::default()
        },
    )
}

fn the_super_hero_civil_war() -> CardDefinition {
    let creature = TargetSpec::creature();
    let mine = TargetSpec::creature_you_control();
    let team = ObjectSelector::each_you_control(CardPredicate::creature());
    CardDefinition {
        key: "msh.the_super_hero_civil_war",
        scryfall_id: "fbd1f333-5640-41f8-b9dd-1c322ac7724a",
        printed: PrintedCharacteristics {
            name: "The Super Hero Civil War".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Saga".into()],
            abilities: vec![
                Ability::chapter(
                    1,
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement {
                            total_mana_value_at_most: Some(6.into()),
                            ..TargetRequirement::up_to(2, creature.clone())
                        },
                        effects: vec![Effect::GainControl {
                            player: PlayerSelector::You,
                            what: ObjectSelector::Targets(creature),
                            duration: EffectDuration::WhileSourceOnBattlefield,
                        }],
                    }],
                ),
                Ability::chapter(
                    2,
                    vec![
                        Effect::until_end_of_turn(team.clone(), Modification::pump(1, 1)),
                        Effect::until_end_of_turn(
                            team,
                            Modification::AddKeywords(Keywords::of(&[Keyword::Vigilance])),
                        ),
                    ],
                ),
                Ability::chapter(
                    3,
                    vec![
                        Effect::TargetClause {
                            requirement: TargetRequirement::one(mine),
                            effects: Vec::new(),
                        },
                        Effect::TargetClause {
                            requirement: TargetRequirement {
                                relation: Some(TargetRelation::DistinctFromEarlier),
                                ..TargetRequirement::up_to(1, TargetSpec::creature())
                            },
                            effects: vec![Effect::fight_last_target()],
                        },
                    ],
                ),
            ],
            text_box: "(As this Saga enters and after your draw step, add a lore counter. Sacrifice after III.)\nI \u{2014} Gain control of up to two target creatures with total mana value 6 or less for as long as this Saga remains on the battlefield.\nII \u{2014} Creatures you control get +1/+1 and gain vigilance until end of turn.\nIII \u{2014} Target creature you control fights up to one other target creature.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_mighty_thor_jane_foster() -> CardDefinition {
    let spec = TargetSpec::permanent(CardPredicate {
        card_types_any: vec![CardType::Artifact, CardType::Creature],
        ..CardPredicate::nontoken()
    });
    legendary_creature(
        "msh.the_mighty_thor_jane_foster",
        "082cc8cc-bbea-4ca7-a0e8-da1f865d6626",
        "The Mighty Thor, Jane Foster",
        "{1}{W}{U}",
        &["Human", "God", "Hero"],
        (3, 3),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![
                trigger(
                    TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::up_to(1, spec.clone()),
                        effects: vec![
                            Effect::exile(ObjectSelector::Target(spec)),
                            Effect::return_to_owner(ObjectSelector::Moved, true, None),
                        ],
                    }],
                ),
                Ability::when_enters(
                    TriggerSubject::you_control(CardPredicate::subtype("Equipment")),
                    vec![Effect::draw_cards(1.into())],
                ),
            ],
            text_box: "Flying\nWhenever The Mighty Thor attacks, exile up to one target nontoken artifact or creature, then return that card to the battlefield tapped under its owner's control.\nWhenever an Equipment you control enters, draw a card.".into(),
            ..Default::default()
        },
    )
}

fn shuri_wakandan_inventor() -> CardDefinition {
    let artifact =
        || TargetSpec::permanent_you_control(CardPredicate::card_type(CardType::Artifact));
    let mut card = legendary_creature(
        "msh.shuri_wakandan_inventor",
        "65005522-555e-4479-939c-be16e0262f6f",
        "Shuri, Wakandan Inventor",
        "{1}{U}",
        &["Human", "Artificer", "Hero"],
        (2, 1),
        PrintedCharacteristics {
            statics: vec![CostModification::reduce(
                CostSubject::spells(CardPredicate::card_type(CardType::Artifact)),
                1,
            )
            .into()],
            text_box: "Artifact spells you cast cost {1} less to cast.\n{1}, {T}: Target artifact you control becomes a copy of a second target artifact you control until end of turn, except it isn't legendary. Activate only as a sorcery.".into(),
            ..Default::default()
        },
    );
    card.printed.activated_abilities = vec![ActivatedAbilityDefinition {
        restrictions: ActivationRestrictions::sorcery(),
        costs: vec![PaymentCost::source(How::Tapped)],
        mana_cost: ManaCost::parse("{1}"),
        effects: vec![
            Effect::TargetClause {
                requirement: TargetRequirement::one(artifact()),
                effects: Vec::new(),
            },
            Effect::TargetClause {
                requirement: TargetRequirement {
                    relation: Some(TargetRelation::DistinctFromEarlier),
                    ..TargetRequirement::one(artifact())
                },
                effects: vec![Effect::BecomeCopy {
                    what: ObjectSelector::ClauseTarget(0),
                    of: ObjectSelector::ClauseTarget(1),
                    exceptions: vec![CopyException::Nonlegendary],
                    retain_ability: false,
                    duration: Some(EffectDuration::EndOfTurn),
                }],
            },
        ],
        ..Default::default()
    }];
    card
}

fn ultron_artificial_malevolence() -> CardDefinition {
    let copy = || Effect::CreateTokenCopy {
        count: 1.into(),
        of: ObjectSelector::Triggering,
        exceptions: Vec::new(),
        tapped: false,
        tapped_and_attacking: false,
    };
    // The token is copied as it is, then becomes a creature afterwards, so it
    // never enters as a creature and the animation is not copiable.
    let not_a_creature = || {
        ObjectSelector::CreatedThisWay.matching(CardPredicate::excluding(CardPredicate::creature()))
    };
    let artifact = CardPredicate::card_type(CardType::Artifact).and_not(CardPredicate::token());
    let mut card = legendary_creature(
        "msh.ultron_artificial_malevolence",
        "32ddd5ac-57ed-4e78-8932-a65980191f6e",
        "Ultron, Artificial Malevolence",
        "{3}",
        &["Robot", "Villain"],
        (2, 4),
        PrintedCharacteristics {
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(artifact),
                vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::parse("{2}")),
                    if_paid: vec![
                        copy(),
                        Effect::indefinitely(
                            not_a_creature(),
                            Modification::AddSubtypes(vec!["Robot".into(), "Villain".into()]),
                        ),
                        Effect::indefinitely(
                            not_a_creature(),
                            Modification::SetBasePt {
                                power: Some(2.into()),
                                toughness: Some(2.into()),
                            },
                        ),
                        // Last: the other two clauses select what is not yet a creature.
                        Effect::indefinitely(
                            not_a_creature(),
                            Modification::AddTypes(vec![CardType::Creature]),
                        ),
                    ],
                    if_declined: Vec::new(),
                }],
            )],
            text_box: "Whenever another nontoken artifact you control enters, you may pay {2}. If you do, create a token that's a copy of it. If the token isn't a creature, it becomes a 2/2 Robot Villain creature in addition to its other types.".into(),
            ..Default::default()
        },
    );
    card.printed.types = CardTypes::new([CardType::Artifact, CardType::Creature]);
    card
}

/// "At the beginning of your first main phase, until your next turn, [this]
/// becomes a copy of up to one target `spec`, except ..." (Absorbing Man,
/// Taskmaster).
fn first_main_copy(spec: TargetSpec, exceptions: Vec<CopyException<EffectValue>>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::beginning_of(TurnStep::FirstMain, Actor::You),
        intervening_if: None,
        program: vec![Effect::TargetClause {
            requirement: TargetRequirement::up_to(1, spec),
            effects: vec![Effect::BecomeCopy {
                what: ObjectSelector::This,
                of: ObjectSelector::ClauseTarget(0),
                exceptions,
                retain_ability: false,
                duration: Some(EffectDuration::UntilYourNextTurn),
            }],
        }]
        .into(),
    }
}

fn absorbing_man() -> CardDefinition {
    let target = CardPredicate {
        any_of: vec![
            CardPredicate::card_type(CardType::Artifact),
            CardPredicate::card_type(CardType::Enchantment).and_not(CardPredicate::subtype("Aura")),
            CardPredicate::card_type(CardType::Land),
        ],
        ..Default::default()
    };
    let mut card = legendary_creature(
        "msh.absorbing_man",
        "7114ef87-53ff-43e9-864c-9faa455d86ef",
        "Absorbing Man",
        "{1}{G}{U}",
        &["Human", "Villain"],
        (4, 4),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            text_box: "Vigilance\nAt the beginning of your first main phase, until your next turn, Absorbing Man becomes a copy of up to one target artifact, non-Aura enchantment, or land, except his name is Absorbing Man, he's a legendary 4/4 Human Villain creature in addition to his other types, and he has vigilance.".into(),
            ..Default::default()
        },
    );
    card.printed.abilities = vec![first_main_copy(
        TargetSpec::permanent(target),
        vec![
            CopyException::SetName("Absorbing Man".into()),
            CopyException::Legendary,
            CopyException::AddTypes(vec![CardType::Creature]),
            CopyException::AddSubtypes(vec!["Human".into(), "Villain".into()]),
            CopyException::SetBasePt {
                power: Some(4.into()),
                toughness: Some(4.into()),
            },
            CopyException::AddKeywords(Keywords::of(&[Keyword::Vigilance])),
        ],
    )];
    card
}

fn taskmaster_mercenary_mimic() -> CardDefinition {
    let creature = CardPredicate::creature();
    let mut card = legendary_creature(
        "msh.taskmaster_mercenary_mimic",
        "0d4265fd-cbfa-4e57-89fd-a1d757acfe81",
        "Taskmaster, Mercenary Mimic",
        "{2}{U}{B}",
        &["Human", "Mercenary", "Villain"],
        (3, 5),
        PrintedCharacteristics {
            text_box: "Photographic Reflexes — At the beginning of your first main phase, until your next turn, Taskmaster becomes a copy of up to one target creature on the battlefield or creature card in a graveyard, except his name is Taskmaster, Mercenary Mimic and he's a legendary Human Mercenary Villain creature.".into(),
            ..Default::default()
        },
    );
    card.printed.abilities = vec![first_main_copy(
        TargetSpec {
            objects: ObjectClause::any_of(vec![
                ObjectClause::permanent(creature.clone()),
                ObjectClause::graveyard_card_by(Actor::AnyPlayer, creature),
            ]),
            ..Default::default()
        },
        vec![
            CopyException::SetName("Taskmaster, Mercenary Mimic".into()),
            CopyException::Legendary,
            CopyException::SetTypes {
                types: vec![CardType::Creature],
                subtypes: vec!["Human".into(), "Mercenary".into(), "Villain".into()],
            },
        ],
    )];
    card
}

fn secret_invasion() -> CardDefinition {
    CardDefinition {
        key: "msh.secret_invasion",
        scryfall_id: "97728b94-7807-45d8-9048-996ece5447e1",
        printed: PrintedCharacteristics {
            name: "Secret Invasion".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(TargetSpec::creature_you_control())],
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    relation: Some(TargetRelation::OtherThanHost),
                    ..TargetRequirement::up_to(1, TargetSpec::creature())
                },
                effects: vec![
                    Effect::Remember {
                        what: ObjectSelector::ClauseTarget(0),
                    },
                    Effect::exile_linked(
                        ObjectSelector::ClauseTarget(0),
                        LinkedExile::UntilSourceLeaves,
                    ),
                    Effect::BecomeCopy {
                        what: ObjectSelector::Attached,
                        of: ObjectSelector::Remembered,
                        exceptions: Vec::new(),
                        retain_ability: false,
                        duration: Some(EffectDuration::WhileSourceOnBattlefield),
                    },
                ],
            }])],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::GrantStatic(Box::new(StaticAbility::Ward(
                    PaymentCost::Mana(ManaCost::parse("{2}")),
                )))],
            )],
            text_box: "Enchant creature you control\nWhen this Aura enters, exile up to one target creature other than enchanted creature until this Aura leaves the battlefield. Enchanted creature becomes a copy of that creature until this Aura leaves the battlefield.\nEnchanted creature has ward {2}.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn super_soldier_serum() -> CardDefinition {
    CardDefinition {
        key: "msh.super_soldier_serum",
        scryfall_id: "845b0be1-4f85-4a8c-8205-dc85c8cf9a61",
        printed: PrintedCharacteristics {
            name: "Super-Soldier Serum".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(TargetSpec::creature())],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::AnyOf(vec![
                    TriggerCondition::attacks(TriggerSubject::Attached, Per::Object),
                    TriggerCondition::Blocks {
                        subject: TriggerSubject::Attached,
                        attacker: None,
                    },
                ]),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 0,
                        max: TargetRequirement::ANY_NUMBER,
                        ..TargetRequirement::one(TargetSpec::permanent_you_control(
                            CardPredicate::subtype("Equipment"),
                        ))
                    },
                    effects: vec![Effect::Attach {
                        attachment: ObjectSelector::ClauseTarget(0),
                        what: ObjectSelector::Attached,
                        optional: false,
                    }],
                }]
                .into(),
            }],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![
                    Modification::pump(2, 2),
                    Modification::AddKeywords(Keywords::of(&[
                        Keyword::FirstStrike,
                        Keyword::Vigilance,
                    ])),
                    Modification::Legendary,
                    Modification::AddSubtypes(vec!["Soldier".into()]),
                ],
            )],
            text_box: "Enchant creature\nEnchanted creature gets +2/+2, has first strike and vigilance, and is a legendary Soldier in addition to its other types.\nWhenever enchanted creature attacks or blocks, attach any number of target Equipment you control to it.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_kingpin_of_crime() -> CardDefinition {
    legendary_creature(
        "msh.the_kingpin_of_crime",
        "495c08ea-5502-4bfe-aa15-fa85556755ae",
        "The Kingpin of Crime",
        "{1}{W}{B}",
        &["Human", "Villain"],
        (1, 5),
        PrintedCharacteristics {
            abilities: vec![
                // Extort (CR 702.101a); `LoseLife` then `LifeLostThisWay`
                // gains nothing when the opponent's life total can't change.
                trigger(
                    TriggerCondition::casts(Actor::You, CardPredicate::default()),
                    vec![Effect::OptionalPayment {
                        cost: PaymentCost::Mana(ManaCost::parse("{W/B}")),
                        if_paid: vec![
                            Effect::LoseLife {
                                player: PlayerSelector::EachOpponent,
                                amount: 1.into(),
                            },
                            Effect::gain_life(EffectValue::LifeLostThisWay),
                        ],
                        if_declined: Vec::new(),
                    }],
                ),
                trigger(
                    TriggerCondition::attacks(
                        TriggerSubject::you_control(CardPredicate::creature()),
                        Per::Batch,
                    ),
                    vec![Effect::OptionalPayment {
                        cost: PaymentCost::Life(2),
                        if_paid: vec![Effect::until_end_of_turn(
                            ObjectSelector::You,
                            Modification::CombatRule(managym_state::card::CombatRule::AssignDamageWithToughnessWhenGreater),
                        )],
                        if_declined: Vec::new(),
                    }],
                ),
            ],
            text_box: "Extort (Whenever you cast a spell, you may pay {W/B}. If you do, each opponent loses 1 life and you gain that much life.)\nWhenever you attack, you may pay 2 life. If you do, until end of turn, creatures you control with toughness greater than their power assign combat damage equal to their toughness rather than their power.".into(),
            ..Default::default()
        },
    )
}

fn speed_young_avenger() -> CardDefinition {
    let hasty = TargetSpec::permanent(CardPredicate {
        keyword: Some(Keyword::Haste),
        ..CardPredicate::creature()
    });
    legendary_creature(
        "msh.speed_young_avenger",
        "d15d187b-dc5d-482d-a79a-b9b98193ad7a",
        "Speed, Young Avenger",
        "{1}{R}",
        &["Mutant", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Haste]),
            abilities: vec![trigger(
                TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::parse("{1}")),
                    if_paid: vec![Effect::WhenYouDo {
                        x: None,
                        program: vec![Effect::TargetClause {
                            requirement: TargetRequirement::one(hasty.clone()),
                            effects: vec![Effect::until_end_of_turn(
                                ObjectSelector::Target(hasty),
                                Modification::CantBeBlockedBy(Box::new(CardPredicate::excluding(
                                    CardPredicate::keyword(Keyword::Haste),
                                ))),
                            )],
                        }]
                        .into(),
                    }],
                    if_declined: Vec::new(),
                }],
            )],
            text_box: "Haste\nWhenever you cast a noncreature spell, you may pay {1}. When you do, target creature with haste can't be blocked this turn except by creatures with haste.".into(),
            ..Default::default()
        },
    )
}

fn storm_windrider() -> CardDefinition {
    let flying_creatures = CardPredicate {
        keyword: Some(Keyword::Flying),
        ..CardPredicate::creature()
    };
    legendary_creature(
        "msh.storm_windrider",
        "e90196a9-5a76-42f8-9b40-097d02b47f33",
        "Storm, Windrider",
        "{1}{G}{W}{W}",
        &["Mutant", "Hero"],
        (4, 4),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![
                StaticAbility::restriction(
                    StaticScope::all(flying_creatures.clone()),
                    Restriction::CantAttackYou,
                ),
                StaticAbility::restriction(
                    StaticScope::all(flying_creatures),
                    Restriction::CantBlockYourCreatures,
                ),
            ],
            abilities: vec![trigger(
                TriggerCondition::Casts {
                    who: Actor::You,
                    predicate: CardPredicate::default(),
                    nth: None,
                    targets: SpellTargetFilter::Matches {
                        quantifier: SpellTargetQuantifier::Any,
                        player: None,
                        permanent: Some(TriggerSubject::matching(
                            Actor::AnyPlayer,
                            CardPredicate::creature(),
                            false,
                        )),
                    },
                    owner: Actor::AnyPlayer, cast_from: None, },
                vec![Effect::until_end_of_turn(
                    ObjectSelector::TriggeringSpellTargets.matching(CardPredicate::creature()),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                )],
            )],
            text_box: "Flying\nCreatures with flying can't attack you or block creatures you control.\nWhenever you cast a spell that targets one or more creatures, those creatures gain flying until end of turn.".into(),
            ..Default::default()
        },
    )
}

fn speedball_new_warrior() -> CardDefinition {
    legendary_creature(
        "msh.speedball_new_warrior",
        "e040b456-9853-4e94-9bf8-9374888168bb",
        "Speedball, New Warrior",
        "{2}{U/R}",
        &["Human", "Hero"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![trigger(
                TriggerCondition::Casts {
                    who: Actor::AnyPlayer,
                    predicate: CardPredicate::default(),
                    nth: None,
                    targets: SpellTargetFilter::Matches {
                        quantifier: SpellTargetQuantifier::Any,
                        player: None,
                        permanent: Some(TriggerSubject::This),
                    },
                    owner: Actor::AnyPlayer, cast_from: None, },
                vec![
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::pump(2, 2),
                    ),
                    Effect::ChangeTarget {
                        what: ObjectSelector::Triggering,
                        may_keep: true,
                    },
                ],
            )],
            text_box: "Whenever a player casts a spell that targets Speedball, he gets +2/+2 until end of turn. You may choose new targets for that spell.".into(),
            ..Default::default()
        },
    )
}

fn namor_the_sub_mariner() -> CardDefinition {
    legendary_creature(
        "msh.namor_the_sub_mariner",
        "7aaefcf9-fbe1-4767-92a5-09825761d116",
        "Namor the Sub-Mariner",
        "{1}{U}{U}",
        &["Mutant", "Merfolk", "Villain"],
        (0, 4),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::cda(vec![Modification::SetBasePt {
                power: Some(ObjectSelector::each_you_control(CardPredicate::subtype("Merfolk")).count()),
                toughness: None,
            }])],
            abilities: vec![trigger(
                TriggerCondition::casts(
                    Actor::You,
                    CardPredicate { colors_any: vec![Color::Blue], ..CardPredicate::noncreature() },
                ),
                vec![Effect::create_tokens(
                    "token.merfolk_1_1_u",
                    ObjectSelector::Triggering.property(
                        ObjectProperty::ManaSymbols(Color::Blue),
                        Aggregate::Sum,
                    ),
                )],
            )],
            text_box: "Flying\nNamor's power is equal to the number of Merfolk you control.\nWhenever you cast a noncreature spell with one or more blue mana symbols in its mana cost, create that many 1/1 blue Merfolk creature tokens.".into(),
            ..Default::default()
        },
    )
}

/// Ant-Man grows when his controller draws; his ability removes any number
/// of those counters (zero included, CR 107.1c) for that many Insects.
fn the_astonishing_ant_man() -> CardDefinition {
    legendary_creature(
        "msh.the_astonishing_ant_man",
        "5d98073e-2828-4365-a8d6-f631aac0cca9",
        "The Astonishing Ant-Man",
        "{G}{U}",
        &["Human", "Scientist", "Hero"],
        (1, 1),
        PrintedCharacteristics {
            abilities: vec![trigger(
                TriggerCondition::Draws { who: Actor::You, nth: None },
                vec![Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1)],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{G}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::RemoveCountersX { kind: CounterKind::PlusOnePlusOne },
                ],
                effects: vec![Effect::create_tokens("token.insect_1_1_g", EffectValue::X)],
                ..Default::default()
            }],
            text_box: "Whenever you draw a card, put a +1/+1 counter on The Astonishing Ant-Man.\n{2}{G}, {T}, Remove any number of +1/+1 counters from The Astonishing Ant-Man: Create that many 1/1 green Insect creature tokens.".into(),
            ..Default::default()
        },
    )
}

/// Spider-Man taps himself as a resolving payment (not a {T} cost, so
/// summoning sickness is no bar, CR 302.6); only then does the reflexive
/// trigger shield another creature that is not attacking.
fn spider_man_to_the_rescue() -> CardDefinition {
    let shielded =
        TargetSpec::permanent_you_control(CardPredicate::creature().and_not(CardPredicate {
            attacking: true,
            ..Default::default()
        }));
    legendary_creature(
        "msh.spider_man_to_the_rescue",
        "e5db6968-1ca3-46bd-8cf9-e2c411ab29c1",
        "Spider-Man, To the Rescue",
        "{2}{G/W}",
        &["Spider", "Human", "Hero"],
        (3, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash, Keyword::Reach, Keyword::Vigilance]),
            abilities: vec![Ability::enters(vec![Effect::OptionalPayment {
                cost: PaymentCost::source(How::Tapped),
                if_paid: vec![Effect::WhenYouDo {
                    x: None,
                    program: vec![Effect::TargetClause {
                        requirement: TargetRequirement { another: true, ..TargetRequirement::one(shielded.clone()) },
                        effects: vec![Effect::until_end_of_turn(
                            ObjectSelector::Target(shielded),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
                        )],
                    }]
                    .into(),
                }],
                if_declined: Vec::new(),
            }])],
            text_box: "Flash\nReach, vigilance\nNo One Dies! \u{2014} When Spider-Man enters, you may tap him. When you do, another target nonattacking creature you control gains indestructible until end of turn.".into(),
            ..Default::default()
        },
    )
}

fn baron_helmut_zemo() -> CardDefinition {
    let black = || CardPredicate {
        colors_any: vec![Color::Black],
        ..Default::default()
    };
    legendary_creature(
        "msh.baron_helmut_zemo",
        "c2aadc25-7755-4bc8-a8af-b01d27eec364",
        "Baron Helmut Zemo",
        "{B}{B}{B}",
        &["Human", "Noble", "Villain"],
        (3, 3),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, black()).from_zone(ZoneType::Hand),
                intervening_if: None,
                program: vec![Effect::connive(ObjectSelector::This)].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::ExileFromGraveyardSymbols {
                    predicate: black(),
                    color: Color::Black,
                    min_symbols: 15,
                }],
                restrictions: ActivationRestrictions {
                    once_each_turn: true,
                    condition: Some(Condition::SourceMatches(CardPredicate {
                        attacked_this_turn: true,
                        ..Default::default()
                    })),
                    ..Default::default()
                },
                effects: vec![Effect::MayCast(CastWindow {
                    max_casts: Some(3),
                    ..CastWindow::new(CastFrom::CopiesOf(ObjectSelector::Paid(How::Exiled))).free()
                })],
                ..Default::default()
            }],
            text_box: "Whenever you cast a black spell from your hand, Baron Helmut Zemo connives.\nBoast \u{2014} Exile any number of black cards from your graveyard with fifteen or more black mana symbols among their mana costs: Copy those exiled cards. You may cast up to three of the copies without paying their mana costs. (Activate only if this creature attacked this turn and only once each turn.)".into(),
            ..Default::default()
        },
    )
}
