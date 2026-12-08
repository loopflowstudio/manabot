//! Innistrad: Crimson Vow.
use managym_state::ability::TriggerProgram;
use managym_state::cost_modification::{CostModification, CostSubject};
use std::sync::Arc;

use managym_cards_shared::slow_land;
use managym_state::permission::{
    PlayCost, PlayDuration, PlayLimit, PlayScope, PlayTerms, StaticPlay,
};
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, AttachHost, AttackSize, AttackedKind, CompareOp, Condition,
        DamageKind, DamageRecipientFilter, DayNight, DelayedEvent, DelayedExpiry, DelayedFrequency,
        Effect, EffectValue, Except, ExileViewer, LibraryEnd, LinkedExile, Modes, ObjectClause,
        ObjectProperty, ObjectSelector, PaymentCost, Per, PlayerQuantity, PlayerSelector,
        SpellTargetFilter, TargetRelation, TargetRequirement, TargetSpec, TriggerCondition,
        TriggerSubject, TurnCount, TurnStep, Whose,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, ActivationZone, AdditionalCost,
        BlockRestriction, CardDefinition, CardType, CardTypes, CombatRule, DamageRecipient,
        DamageSource, DamageTransform, EntryChoiceKind, EntryCopyScope, EntryScope, GraveyardMover,
        InheritedAbilitySource, InsetSpell, Keyword, Keywords, ManaAbility, PrintedCharacteristics,
        Redirect, ReplacementEffect, Restriction, SacrificeCost, SourceQuality, StaticAbility,
        StaticContinuous, StaticKeywordGrant, StaticRestriction, StaticScope,
    },
    effect::{CopyException, EffectDuration, MaxHandSize, Modification},
    mana::{Color, Colors, Mana, ManaCost, ManaExpiry, ManaRestriction, ManaSpending},
    payment::How,
    permanent::CounterKind,
    predicate::{CardPredicate, SourceRelation},
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        halana_and_alena_partners(),
        undying_malice(),
        fearful_villager(),
        hookhand_mariner(),
        weary_prisoner(),
        oakshade_stalker(),
        weaver_of_blossoms(),
        lambholt_raconteur(),
        avabruck_caretaker(),
        child_of_the_pack(),
        infestation_expert(),
        wolfkin_outcast(),
        volatile_arsonist(),
        wolf_strike(),
        into_the_night(),
        howlpack_piper(),
        concealing_curtains(),
        ill_tempered_loner(),
        ballista_watcher(),
        kessig_wolfrider(),
        voltaic_visionary(),
        ragged_recluse(),
        hungry_ridgewolf(),
        packsong_pup(),
        lightning_wolf(),
        snarling_wolf(),
        sporeback_wolf(),
        runebound_wolf(),
        ascendant_packleader(),
        flourishing_hunter(),
        howling_moon(),
        desperate_farmer(),
        panicked_bystander(),
        ulvenwald_oddity(),
        diver_skaab(),
        overcharged_amalgam(),
        repository_skaab(),
        stitched_assistant(),
        fell_stinger(),
        graf_reaver(),
        mindleech_ghoul(),
        rot_tide_gargantua(),
        skull_skaab(),
        gryff_rider(),
        gryffwing_cavalry(),
        hopeful_initiate(),
        parish_blade_trainee(),
        savior_of_ollenbock(),
        apprentice_sharpshooter(),
        cloaked_cadet(),
        rural_recruit(),
        torens_fist_of_the_angels(),
        magma_pummeler(),
        patchwork_crawler(),
        geralf_visionary_stitcher(),
        chill_of_the_grave(),
        catapult_fodder(),
        hiveheart_shaman(),
        sigardian_paladin(),
        angelic_quartermaster(),
        ollenbock_escort(),
        sigardas_summons(),
        unholy_officiant(),
        cobbled_lancer(),
        necroduality(),
        selhoff_entomber(),
        skywarp_skaab(),
        wretched_throng(),
        aim_for_the_head(),
        archghoul_of_thraben(),
        diregraf_scavenger(),
        dying_to_serve(),
        headless_rider(),
        undead_butler(),
        unhallowed_phalanx(),
        wedding_security(),
        dormant_grove(),
        hamlet_vanguard(),
        laid_to_rest(),
        moldgraf_millipede(),
        sawblade_slinger(),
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
        distracting_geist(),
        drogskol_infantry(),
        kindly_ancestor(),
        twinblade_geist(),
        binding_geist(),
        lantern_bearer(),
        mirrorhall_mimic(),
        mischievous_catgeist(),
        dorothea_vengeful_victim(),
        faithbound_judge(),
        radiant_grace(),
        curse_of_hospitality(),
        soulcipher_board(),
        katilda_dawnhart_martyr(),
        brine_comber(),
        stormchaser_drake(),
        gutter_skulker(),
        militia_rallier(),
        dreamshackle_geist(),
        fleeting_spirit(),
        dawnhart_geist(),
        hallowed_haunting(),
        heron_blessed_geist(),
        nebelgast_beguiler(),
        nurturing_presence(),
        sigardas_imprisonment(),
        supernatural_rescue(),
        voice_of_the_blessed(),
        cradle_of_safety(),
        fear_of_death(),
        geistlight_snare(),
        steelclad_spirit(),
        wanderlight_spirit(),
        whispering_wizard(),
        rending_flame(),
        natures_embrace(),
        sheltering_boughs(),
        heron_of_hope(),
        estwald_shieldbasher(),
        traveling_minister(),
        cruel_witness(),
        resistance_squad(),
        fierce_retribution(),
        lantern_flare(),
        alchemists_retrieval(),
        lunar_rejection(),
        wash_away(),
        winged_portent(),
        dread_fugue(),
        parasitic_grasp(),
        path_of_peril(),
        dig_up(),
        hullbreaker_horror(),
        reckless_impulse(),
        cemetery_protector(),
        cemetery_illuminator(),
        cemetery_desecrator(),
        cemetery_gatekeeper(),
        cemetery_prowler(),
        jacob_hauken_inspector(),
        eruth_tormented_prophet(),
        kaya_geist_hunter(),
        alchemists_gambit(),
        inspired_idea(),
        by_invitation_only(),
        cultivator_colossus(),
        toxrill_the_corrosive(),
        grolnok_the_omnivore(),
        dollhouse_of_horrors(),
        brides_gown(),
        grooms_finery(),
        chandra_dressed_to_kill(),
        foreboding_statue(),
        investigators_journal(),
        creepy_puppeteer(),
        wedding_announcement(),
        biolume_egg(),
        consuming_tide(),
        witness_the_future(),
        demonic_bargain(),
        dreadfeast_demon(),
        edgars_awakening(),
        sorin_the_mirthless(),
        change_of_fortune(),
        honeymoon_hearse(),
        manaform_hellkite(),
        stensia_uprising(),
        glorious_sunrise(),
        ancient_lumberknot(),
        wandering_mind(),
        boarded_window(),
        cartographers_survey(),
        screaming_swarm(),
        arm_the_cathars(),
        piercing_light(),
        sanctify(),
        dreadlight_monstrosity(),
        scattered_thoughts(),
        serpentine_ambush(),
        thirst_for_discovery(),
        bleed_dry(),
        courier_bat(),
        persistent_specimen(),
        honored_heirloom(),
        lantern_of_the_lost(),
        ancestral_anger(),
        daybreak_combatants(),
        end_the_festivities(),
        flame_blessed_bolt(),
        frenzied_devils(),
        kessig_flamebreather(),
        pyre_spawn(),
        bramble_wurm(),
        crawling_infestation(),
        dawnhart_disciple(),
        massive_might(),
        reclusive_taxidermist(),
        retrieve(),
        spiked_ripsaw(),
        spore_crawler(),
        toxic_scorpion(),
        witchs_web(),
        vilespawn_spider(),
        slow_land(
            "vow.deathcap_glade",
            "d5523659-98a8-4ae2-9ec7-d77e7352c374",
            "Deathcap Glade",
            ["B", "G"],
        ),
        slow_land(
            "vow.dreamroot_cascade",
            "eb604455-c411-414d-a2ef-e7567ee86a4d",
            "Dreamroot Cascade",
            ["G", "U"],
        ),
        slow_land(
            "vow.shattered_sanctum",
            "ad44c9aa-eb8f-4200-8dfe-2af728d80083",
            "Shattered Sanctum",
            ["W", "B"],
        ),
        slow_land(
            "vow.stormcarved_coast",
            "299f1dee-b3d7-472b-aa0b-2f9b46a96da5",
            "Stormcarved Coast",
            ["U", "R"],
        ),
        slow_land(
            "vow.sundown_pass",
            "8f3fddd7-ede4-41c7-a645-a6af298a3d35",
            "Sundown Pass",
            ["R", "W"],
        ),
    ]
}

// ---------------------------------------------------------------------------
// Day/night werewolves (CR 702.145)
// ---------------------------------------------------------------------------

/// A daybound werewolf: `front` gains daybound and `back` nightbound, the
/// keywords that turn the card over as day and night change.
fn werewolf(
    key: &'static str,
    scryfall_id: &'static str,
    mut front: PrintedCharacteristics,
    mut back: PrintedCharacteristics,
) -> CardDefinition {
    front.keywords.insert(Keyword::Daybound);
    back.keywords.insert(Keyword::Nightbound);
    CardDefinition {
        key,
        scryfall_id,
        printed: front,
        back_face: Some(Box::new(back)),
    }
}

fn single_faced(
    key: &'static str,
    scryfall_id: &'static str,
    printed: PrintedCharacteristics,
) -> CardDefinition {
    CardDefinition {
        key,
        scryfall_id,
        printed,
        back_face: None,
    }
}

fn creature_face(
    name: &str,
    subtypes: &[&str],
    power: i32,
    toughness: i32,
    text_box: &str,
) -> PrintedCharacteristics {
    PrintedCharacteristics {
        name: name.into(),
        types: CardTypes::new([CardType::Creature]),
        subtypes: subtypes.iter().map(|&subtype| subtype.into()).collect(),
        power: Some(power),
        toughness: Some(toughness),
        text_box: text_box.into(),
        ..Default::default()
    }
}

fn creature(
    name: &str,
    mana_cost: &str,
    subtypes: &[&str],
    power: i32,
    toughness: i32,
    text_box: &str,
) -> PrintedCharacteristics {
    PrintedCharacteristics {
        mana_cost: Some(ManaCost::parse(mana_cost)),
        ..creature_face(name, subtypes, power, toughness, text_box)
    }
}

fn back_face(
    name: &str,
    colors: &[Color],
    subtypes: &[&str],
    power: i32,
    toughness: i32,
    text_box: &str,
) -> PrintedCharacteristics {
    PrintedCharacteristics {
        color_override: Some(Colors::from_iter(colors.iter().copied())),
        ..creature_face(name, subtypes, power, toughness, text_box)
    }
}

fn day_face(
    name: &str,
    mana_cost: &str,
    power: i32,
    toughness: i32,
    text_box: &str,
) -> PrintedCharacteristics {
    creature(
        name,
        mana_cost,
        &["Human", "Werewolf"],
        power,
        toughness,
        text_box,
    )
}

fn night_face(
    name: &str,
    colors: &[Color],
    power: i32,
    toughness: i32,
    text_box: &str,
) -> PrintedCharacteristics {
    back_face(name, colors, &["Werewolf"], power, toughness, text_box)
}

const DAYBOUND: &str =
    "Daybound (If a player casts no spells during their own turn, it becomes night next turn.)";
const NIGHTBOUND: &str = "Nightbound (If a player casts at least two spells during their own turn, it becomes day next turn.)";

/// "Wolf or Werewolf".
fn wolf_or_werewolf() -> CardPredicate {
    CardPredicate {
        any_of: vec![
            CardPredicate::subtype("Wolf"),
            CardPredicate::subtype("Werewolf"),
        ],
        ..Default::default()
    }
}

fn fearful_villager() -> CardDefinition {
    let menace = "Menace (This creature can't be blocked except by two or more creatures.)";
    werewolf(
        "vow.fearful_villager",
        "5eb3a08e-1d31-4ab9-854f-a86b060696ec",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            ..day_face(
                "Fearful Villager",
                "{2}{R}",
                2,
                3,
                &format!("{menace}\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            ..night_face(
                "Fearsome Werewolf",
                &[Color::Red],
                4,
                3,
                &format!("{menace}\n{NIGHTBOUND}"),
            )
        },
    )
}

fn hookhand_mariner() -> CardDefinition {
    werewolf(
        "vow.hookhand_mariner",
        "54a4b031-0919-44aa-a35e-68da7a27235a",
        day_face("Hookhand Mariner", "{3}{G}", 4, 4, DAYBOUND),
        PrintedCharacteristics {
            statics: vec![StaticAbility::BlockRestriction(
                BlockRestriction::CantBeBlockedBy(CardPredicate {
                    max_power: Some(2),
                    ..CardPredicate::creature()
                }),
            )],
            ..night_face(
                "Riphook Raider",
                &[Color::Green],
                6,
                4,
                &format!(
                    "This creature can't be blocked by creatures with power 2 or less.\n{NIGHTBOUND}"
                ),
            )
        },
    )
}

fn weary_prisoner() -> CardDefinition {
    werewolf(
        "vow.weary_prisoner",
        "e641467b-ac2e-4d29-aed7-5cc227c3b1ce",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Defender]),
            ..day_face(
                "Weary Prisoner",
                "{3}{R}",
                2,
                6,
                &format!("Defender\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::This,
                unless: None,
                kind: Restriction::AttacksEachCombat,
            })],
            ..night_face(
                "Wrathful Jailbreaker",
                &[Color::Red],
                6,
                6,
                &format!("This creature attacks each combat if able.\n{NIGHTBOUND}"),
            )
        },
    )
}

fn oakshade_stalker() -> CardDefinition {
    werewolf(
        "vow.oakshade_stalker",
        "8bcaa944-4e45-457c-be9c-07377b6ed08b",
        PrintedCharacteristics {
            subtypes: vec!["Human".into(), "Ranger".into(), "Werewolf".into()],
            additional_costs: vec![AdditionalCost::FlashSurcharge(ManaCost::parse("{2}"))],
            ..day_face(
                "Oakshade Stalker",
                "{2}{G}",
                3,
                3,
                &format!("You may cast this spell as though it had flash if you pay {{2}} more to cast it.\n{DAYBOUND}"),
            )
        },
        night_face("Moonlit Ambusher", &[Color::Green], 6, 3, NIGHTBOUND),
    )
}

fn weaver_of_blossoms() -> CardDefinition {
    werewolf(
        "vow.weaver_of_blossoms",
        "73bf2a0a-b97d-4b90-abd6-d1755734ea15",
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::any_color_mana()],
                ..Default::default()
            }],
            ..day_face(
                "Weaver of Blossoms",
                "{2}{G}",
                2,
                3,
                &format!("{{T}}: Add one mana of any color.\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::AddOneColorManaValue {
                    amount: 2.into(),
                    chosen_color: false,
                    restriction: None,
                    creature_purposes: vec![],
                }],
                ..Default::default()
            }],
            ..night_face(
                "Blossom-Clad Werewolf",
                &[Color::Green],
                3,
                4,
                &format!("{{T}}: Add two mana of any one color.\n{NIGHTBOUND}"),
            )
        },
    )
}

/// "Whenever you cast a noncreature spell, this creature deals N damage to
/// each opponent."
fn noncreature_spell_pings(amount: i32) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
        intervening_if: None,
        program: vec![Effect::DealDamageToPlayer {
            player: PlayerSelector::EachOpponent,
            amount: EffectValue::Fixed(amount),
            by: None,
        }]
        .into(),
    }
}

fn lambholt_raconteur() -> CardDefinition {
    werewolf(
        "vow.lambholt_raconteur",
        "0cbee24c-9147-46cb-a5f9-8d919c021aa4",
        PrintedCharacteristics {
            abilities: vec![noncreature_spell_pings(1)],
            ..day_face(
                "Lambholt Raconteur",
                "{3}{R}",
                2,
                4,
                &format!("Whenever you cast a noncreature spell, this creature deals 1 damage to each opponent.\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            abilities: vec![noncreature_spell_pings(2)],
            ..night_face(
                "Lambholt Ravager",
                &[Color::Red],
                4,
                4,
                &format!("Whenever you cast a noncreature spell, this creature deals 2 damage to each opponent.\n{NIGHTBOUND}"),
            )
        },
    )
}

fn avabruck_caretaker() -> CardDefinition {
    let combat = |effects: Vec<Effect>| Ability::Triggered {
        condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
        intervening_if: None,
        program: effects.into(),
    };
    werewolf(
        "vow.avabruck_caretaker",
        "c0c358b4-5af2-438f-8bd5-beb0ee6b518b",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Hexproof]),
            abilities: vec![combat(vec![Effect::TargetClause {
                requirement: TargetRequirement::another(TargetSpec::creature_you_control()),
                effects: vec![Effect::put_counters(
                    ObjectSelector::Target(TargetSpec::creature_you_control()),
                    CounterKind::PlusOnePlusOne,
                    2,
                )],
            }])],
            ..day_face(
                "Avabruck Caretaker",
                "{4}{G}{G}",
                4,
                4,
                &format!("Hexproof\nAt the beginning of combat on your turn, put two +1/+1 counters on another target creature you control.\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Hexproof]),
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::other_you_control(CardPredicate::permanent()),
                condition: None,
                keywords: Keywords::of(&[Keyword::Hexproof]),
            })],
            abilities: vec![combat(vec![Effect::put_counters(
                ObjectSelector::each_you_control(CardPredicate::creature()),
                CounterKind::PlusOnePlusOne,
                2,
            )])],
            ..night_face(
                "Hollowhenge Huntmaster",
                &[Color::Green],
                6,
                6,
                &format!("Hexproof\nOther permanents you control have hexproof.\nAt the beginning of combat on your turn, put two +1/+1 counters on each creature you control.\n{NIGHTBOUND}"),
            )
        },
    )
}

fn child_of_the_pack() -> CardDefinition {
    werewolf(
        "vow.child_of_the_pack",
        "cb168e3c-2c78-4e70-a39b-06aa6a47998c",
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{R}{G}"),
                effects: vec![Effect::create_tokens("token.wolf_2_2_g", 1)],
                ..Default::default()
            }],
            ..day_face(
                "Child of the Pack",
                "{2}{R}{G}",
                2,
                5,
                &format!("{{2}}{{R}}{{G}}: Create a 2/2 green Wolf creature token.\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            statics: vec![StaticAbility::continuous(
                StaticScope::other_you_control(CardPredicate::creature()),
                None,
                vec![Modification::pump(1, 0)],
            )],
            ..night_face(
                "Savage Packmate",
                &[Color::Red, Color::Green],
                5,
                5,
                &format!("Trample\nOther creatures you control get +1/+0.\n{NIGHTBOUND}"),
            )
        },
    )
}

/// "Whenever this creature enters or attacks, create N 1/1 green Insect
/// creature tokens."
fn insects_on_enter_or_attack(count: i32) -> Vec<Ability> {
    let insects = vec![Effect::create_tokens("token.insect_1_1_g", count)];
    vec![
        Ability::when_enters(TriggerSubject::This, insects.clone()),
        Ability::Triggered {
            condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
            intervening_if: None,
            program: insects.into(),
        },
    ]
}

fn infestation_expert() -> CardDefinition {
    werewolf(
        "vow.infestation_expert",
        "0936761c-7cdc-49ef-8a0d-ed79219f1056",
        PrintedCharacteristics {
            abilities: insects_on_enter_or_attack(1),
            ..day_face(
                "Infestation Expert",
                "{4}{G}",
                3,
                4,
                &format!("Whenever this creature enters or attacks, create a 1/1 green Insect creature token.\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            abilities: insects_on_enter_or_attack(2),
            ..night_face(
                "Infested Werewolf",
                &[Color::Green],
                4,
                5,
                &format!("Whenever this creature enters or attacks, create two 1/1 green Insect creature tokens.\n{NIGHTBOUND}"),
            )
        },
    )
}

fn wolfkin_outcast() -> CardDefinition {
    werewolf(
        "vow.wolfkin_outcast",
        "7a743426-6333-4ca6-9207-163b325ba435",
        PrintedCharacteristics {
            statics: vec![CostModification::reduce(CostSubject::This, 2)
                .when(you_control_at_least(1, wolf_or_werewolf()))
                .into()],
            ..day_face(
                "Wolfkin Outcast",
                "{5}{G}",
                5,
                4,
                &format!("This spell costs {{2}} less to cast if you control a Wolf or Werewolf.\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::ThisOr(Box::new(
                        TriggerSubject::another_you_control(wolf_or_werewolf()),
                    ))),
                intervening_if: None,
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            ..night_face(
                "Wedding Crasher",
                &[Color::Green],
                6,
                5,
                &format!("Whenever this creature or another Wolf or Werewolf you control dies, draw a card.\n{NIGHTBOUND}"),
            )
        },
    )
}

/// Choose the three optional targets independently (CR 601.2c), then deal
/// damage to the remaining legal targets in one batch (CR 608.2b).
fn arsonist_attack(amount: i32) -> Ability {
    let planeswalker = TargetSpec::permanent(CardPredicate {
        card_type: Some(CardType::Planeswalker),
        ..Default::default()
    });
    Ability::Triggered {
        condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
        intervening_if: None,
        program: vec![
            Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, TargetSpec::creature()),
                effects: vec![],
            },
            Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, TargetSpec::player()),
                effects: vec![],
            },
            Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, planeswalker),
                effects: vec![],
            },
            Effect::Simultaneously {
                effects: (0..3)
                    .map(|clause| Effect::deal_damage(amount, ObjectSelector::ClauseTarget(clause)))
                    .collect(),
            },
        ]
        .into(),
    }
}

fn volatile_arsonist() -> CardDefinition {
    let keywords = Keywords::of(&[Keyword::Menace, Keyword::Haste]);
    werewolf(
        "vow.volatile_arsonist",
        "87a02ac1-c43a-43cc-9c2b-628cfdeb4cbf",
        PrintedCharacteristics {
            keywords,
            abilities: vec![arsonist_attack(1)],
            ..day_face(
                "Volatile Arsonist",
                "{3}{R}{R}",
                4,
                4,
                &format!("Menace, haste\nWhenever this creature attacks, it deals 1 damage to each of up to one target creature, up to one target player, and/or up to one target planeswalker.\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            keywords,
            abilities: vec![arsonist_attack(2)],
            ..night_face(
                "Dire-Strain Anarchist",
                &[Color::Red],
                5,
                5,
                &format!("Menace, haste\nWhenever this creature attacks, it deals 2 damage to each of up to one target creature, up to one target player, and/or up to one target planeswalker.\n{NIGHTBOUND}"),
            )
        },
    )
}

fn wolf_strike() -> CardDefinition {
    let text_box = "Target creature you control gets +2/+0 until end of turn if it's night. Then it deals damage equal to its power to target creature you don't control.";
    CardDefinition {
        key: "vow.wolf_strike",
        scryfall_id: "02e9cd00-7ffd-44e1-aa0f-c94489ff4a0f",
        printed: PrintedCharacteristics {
            name: "Wolf Strike".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Instant]),
            targeting: vec![
                TargetRequirement::one(TargetSpec::creature_you_control()),
                TargetRequirement::one(TargetSpec::creature_opponent_controls()),
            ],
            spell_effects: vec![
                Effect::If {
                    condition: Condition::DayNight(DayNight::Night),
                    then: vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::creature_you_control()),
                        Modification::pump(2, 0),
                    )],
                    otherwise: vec![],
                },
                Effect::DealDamage {
                    amount: ObjectSelector::Affected
                        .property(ObjectProperty::Power, Aggregate::Sum),
                    what: ObjectSelector::ClauseTarget(1),
                    by: Some(ObjectSelector::ClauseTarget(0)),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn into_the_night() -> CardDefinition {
    let text_box =
        "It becomes night. Discard any number of cards, then draw that many cards plus one.";
    CardDefinition {
        key: "vow.into_the_night",
        scryfall_id: "b5a96286-0dda-4761-a1c5-241288c36275",
        printed: PrintedCharacteristics {
            name: "Into the Night".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::SetDayNight(DayNight::Night),
                Effect::select_cards(
                    ObjectSelector::Zone(ZoneType::Hand),
                    CardPredicate::default(),
                    0,
                    EffectValue::player(PlayerSelector::You, PlayerQuantity::CardsInHand),
                    vec![
                        Effect::move_to(ObjectSelector::Selected, ZoneType::Graveyard),
                        Effect::draw_cards(ObjectSelector::Moved.count()),
                        Effect::draw_cards(1.into()),
                    ],
                    vec![Effect::draw_cards(1.into())],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Transform triggers (CR 701.27)
// ---------------------------------------------------------------------------

fn howlpack_piper() -> CardDefinition {
    let piper = "This spell can't be countered.\n{1}{G}, {T}: You may put a creature card from your hand onto the battlefield. If it's a Wolf or Werewolf, untap this creature. Activate only as a sorcery.";
    let howler = "Whenever this creature enters or transforms into Wildsong Howler, look at the top six cards of your library. You may reveal a creature card from among them and put it into your hand. Put the rest on the bottom of your library in a random order.";
    let put_wolf = Effect::select_cards(
        ObjectSelector::Zone(ZoneType::Hand),
        CardPredicate::creature(),
        0,
        EffectValue::Fixed(1),
        vec![
            Effect::move_to(ObjectSelector::Selected, ZoneType::Battlefield),
            Effect::If {
                condition: Condition::compare(
                    ObjectSelector::Matching {
                        of: Box::new(ObjectSelector::Moved),
                        predicate: wolf_or_werewolf(),
                    }
                    .count(),
                    CompareOp::Ge,
                    1,
                ),
                then: vec![Effect::untap(ObjectSelector::This)],
                otherwise: vec![],
            },
        ],
        vec![],
    );
    werewolf(
        "vow.howlpack_piper",
        "c7ceaf83-09c0-4492-a75d-4c47bd421858",
        PrintedCharacteristics {
            statics: vec![StaticAbility::CantBeCountered],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{G}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![put_wolf],
                ..Default::default()
            }],
            ..day_face(
                "Howlpack Piper",
                "{3}{G}",
                2,
                2,
                &format!("{piper}\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Transforms {
                    subject: TriggerSubject::This,
                    into: Some(CardPredicate {
                        named: Some("Wildsong Howler".into()),
                        ..Default::default()
                    }),
                    or_enters: true,
                },
                intervening_if: None,
                program: vec![Effect::look_at_top(
                    6,
                    CardPredicate::creature(),
                    0,
                    1,
                    Effect::move_to(ObjectSelector::Selected, ZoneType::Hand),
                    LibraryEnd::BottomRandom,
                )]
                .into(),
            }],
            ..night_face(
                "Wildsong Howler",
                &[Color::Green],
                4,
                4,
                &format!("{howler}\n{NIGHTBOUND}"),
            )
        },
    )
}

fn concealing_curtains() -> CardDefinition {
    let curtains = "Defender\n{2}{B}: Transform this creature. Activate only as a sorcery.";
    let eye = "Menace\nWhen this creature transforms into Revealing Eye, target opponent reveals their hand. You may choose a nonland card from it. If you do, that player discards that card, then draws a card.";
    CardDefinition {
        key: "vow.concealing_curtains",
        scryfall_id: "612b2e6e-fe8d-49ad-b845-6fa7fa59ffd1",
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Defender]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{B}"),
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::transform_this()],
                ..Default::default()
            }],
            ..creature("Concealing Curtains", "{B}", &["Wall"], 0, 4, curtains)
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Transforms {
                    subject: TriggerSubject::This,
                    into: Some(CardPredicate {
                        named: Some("Revealing Eye".into()),
                        ..Default::default()
                    }),
                    or_enters: false,
                },
                intervening_if: None,
                program: vec![
                    Effect::RevealHandDiscardChosen {
                        target: TargetSpec::opponent(),
                        predicate: CardPredicate::nonland(),
                        optional: true,
                    },
                    Effect::if_you_do(vec![Effect::DrawCards {
                        who: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                        count: 1.into(),
                    }]),
                ]
                .into(),
            }],
            ..back_face(
                "Revealing Eye",
                &[Color::Black],
                &["Eye", "Horror"],
                3,
                4,
                eye,
            )
        })),
    }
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
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::another(TargetSpec::creature_you_control()),
                    effects: vec![
                        Effect::put_counters(
                            ObjectSelector::Target(TargetSpec::creature_you_control()),
                            CounterKind::PlusOnePlusOne,
                            ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
                        ),
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(TargetSpec::creature_you_control()),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                        ),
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

fn undying_malice() -> CardDefinition {
    let text_box = "Until end of turn, target creature gains \"When this creature dies, return it to the battlefield tapped under its owner's control with a +1/+1 counter on it.\"";
    CardDefinition {
        key: "vow.undying_malice",
        scryfall_id: "8eb38041-043a-4b18-9d9a-f1283684e8f1",
        printed: PrintedCharacteristics {
            name: "Undying Malice".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Instant]),
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            spell_effects: vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                Modification::GrantTriggered(Box::new(Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::This),
                    intervening_if: None,
                    program: vec![Effect::return_to_owner(
                        ObjectSelector::This,
                        true,
                        Some(CounterKind::PlusOnePlusOne.into()),
                    )]
                    .into(),
                })),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Damage recipients (CR 120.3)
// ---------------------------------------------------------------------------

/// "Whenever [subject] is dealt damage, this deals that much damage to any target."
fn dealt_damage_returns(subject: TriggerSubject) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::IsDealtDamage {
            subject,
            kind: DamageKind::Any,
        },
        intervening_if: None,
        program: vec![Effect::deal_damage(
            EffectValue::TriggeringAmount,
            ObjectSelector::Target(TargetSpec::any_target()),
        )]
        .into(),
    }
}

/// "{1}{R}: This creature gets +2/+0 until end of turn."
fn firebreathing_two() -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{1}{R}"),
        effects: vec![Effect::until_end_of_turn(
            ObjectSelector::This,
            Modification::pump(2, 0),
        )],
        ..Default::default()
    }
}

fn ill_tempered_loner() -> CardDefinition {
    werewolf(
        "vow.ill_tempered_loner",
        "f3d1e90b-0c99-46da-b4f6-4b7be27dbd5c",
        PrintedCharacteristics {
            abilities: vec![dealt_damage_returns(TriggerSubject::This)],
            activated_abilities: vec![firebreathing_two()],
            ..day_face(
                "Ill-Tempered Loner",
                "{2}{R}{R}",
                3,
                3,
                &format!("Whenever this creature is dealt damage, it deals that much damage to any target.\n{{1}}{{R}}: This creature gets +2/+0 until end of turn.\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            abilities: vec![dealt_damage_returns(TriggerSubject::you_control(
                CardPredicate::permanent(),
            ))],
            activated_abilities: vec![firebreathing_two()],
            ..night_face(
                "Howlpack Avenger",
                &[Color::Red],
                4,
                4,
                &format!("Whenever a permanent you control is dealt damage, this creature deals that much damage to any target.\n{{1}}{{R}}: This creature gets +2/+0 until end of turn.\n{NIGHTBOUND}"),
            )
        },
    )
}

fn ballista_watcher() -> CardDefinition {
    let ping = || Effect::deal_damage(1, ObjectSelector::Target(TargetSpec::any_target()));
    werewolf(
        "vow.ballista_watcher",
        "63d96c52-66ce-4b46-9a0b-7cd9a43f9253",
        PrintedCharacteristics {
            subtypes: vec!["Human".into(), "Soldier".into(), "Werewolf".into()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{R}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![ping()],
                ..Default::default()
            }],
            ..day_face(
                "Ballista Watcher",
                "{2}{R}{R}",
                4,
                3,
                &format!("{{2}}{{R}}, {{T}}: This creature deals 1 damage to any target.\n{DAYBOUND}"),
            )
        },
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{R}"),
                effects: vec![
                    ping(),
                    Effect::until_end_of_turn(
                        ObjectSelector::Matching {
                            of: Box::new(ObjectSelector::DamagedThisWay),
                            predicate: CardPredicate::creature(),
                        },
                        Modification::Restriction(Restriction::CantBlock),
                    ),
                ],
                ..Default::default()
            }],
            ..night_face(
                "Ballista Wielder",
                &[Color::Red],
                5,
                5,
                &format!("{{2}}{{R}}: This creature deals 1 damage to any target. A creature dealt damage this way can't block this turn.\n{NIGHTBOUND}"),
            )
        },
    )
}

// ---------------------------------------------------------------------------
// Graveyard-exile costs and linked exile (CR 602.2b, 607.2a)
// ---------------------------------------------------------------------------

fn kessig_wolfrider() -> CardDefinition {
    let text_box = "Menace\n{2}{R}, {T}, Exile three cards from your graveyard: Create a 3/2 red Wolf creature token.";
    CardDefinition {
        key: "vow.kessig_wolfrider",
        scryfall_id: "180b1a4f-c071-4742-9c57-9d775be0ed4f",
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{R}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::ExileFromGraveyard {
                        predicate: CardPredicate::default(),
                        count: 3,
                    },
                ],
                effects: vec![Effect::create_tokens("token.wolf_3_2_r", 1)],
                ..Default::default()
            }],
            ..creature(
                "Kessig Wolfrider",
                "{R}",
                &["Human", "Knight"],
                1,
                2,
                text_box,
            )
        },
        back_face: None,
    }
}

fn voltaic_visionary() -> CardDefinition {
    let front = "{T}: This creature deals 2 damage to you. Exile the top card of your library. You may play that card this turn. Activate only as a sorcery.\nWhen you play a card exiled with this creature, transform this creature.";
    CardDefinition {
        key: "vow.voltaic_visionary",
        scryfall_id: "a8b85386-462b-46f8-9412-fd47ed1dc1da",
        printed: PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::PlaysExiledWithThis { who: Actor::You },
                intervening_if: None,
                program: vec![Effect::transform_this()].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![
                    Effect::deal_damage(2, ObjectSelector::you()),
                    Effect::exile_linked(
                        ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(1))),
                        LinkedExile::WithSource,
                    ),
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
            ..creature(
                "Voltaic Visionary",
                "{1}{R}",
                &["Human", "Wizard"],
                3,
                1,
                front,
            )
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            statics: vec![StaticAbility::restriction(
                StaticScope::This,
                Restriction::CantBlock,
            )],
            ..back_face(
                "Volt-Charged Berserker",
                &[Color::Red],
                &["Human", "Berserker"],
                4,
                3,
                "This creature can't block.",
            )
        })),
    }
}

// ---------------------------------------------------------------------------
// Wolves and transforming humans
// ---------------------------------------------------------------------------

/// "At the beginning of your end step, if [condition], transform this creature."
fn end_step_transform(condition: Condition) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
        intervening_if: Some(condition),
        program: vec![Effect::transform_this()].into(),
    }
}

/// "if you control another Wolf or Werewolf": the source is left out by
/// identity, whatever its own creature types (CR 109.4).
fn another_wolf_or_werewolf() -> Condition {
    Condition::compare(
        ObjectSelector::each_other_you_control(wolf_or_werewolf()).count(),
        CompareOp::Ge,
        1,
    )
}

/// "{cost}: This creature gains [keyword] until end of turn."
fn gains_until_end_of_turn(cost: &str, keyword: Keyword) -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse(cost),
        effects: vec![Effect::until_end_of_turn(
            ObjectSelector::This,
            Modification::AddKeywords(Keywords::of(&[keyword])),
        )],
        ..Default::default()
    }
}

fn ragged_recluse() -> CardDefinition {
    CardDefinition {
        key: "vow.ragged_recluse",
        scryfall_id: "7fb728de-0d6e-4b32-b0c4-edd7382d1391",
        printed: PrintedCharacteristics {
            abilities: vec![end_step_transform(Condition::this_turn_at_least(
                PlayerSelector::You,
                TurnCount::CardsDiscarded,
                1,
            ))],
            ..creature(
                "Ragged Recluse",
                "{1}{B}",
                &["Human", "Peasant"],
                2,
                1,
                "At the beginning of your end step, if you discarded a card this turn, transform this creature.",
            )
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                // Two players: the defending player (CR 506.2) is the
                // opponent, whether it attacks them or their planeswalker.
                program: vec![
                    Effect::LoseLife {
                        player: PlayerSelector::EachOpponent,
                        amount: 1.into(),
                    },
                    Effect::gain_life(1),
                ].into(),
            }],
            ..back_face(
                "Odious Witch",
                &[Color::Black],
                &["Human", "Warlock"],
                3,
                3,
                "Whenever this creature attacks, defending player loses 1 life and you gain 1 life.",
            )
        })),
    }
}

fn hungry_ridgewolf() -> CardDefinition {
    CardDefinition {
        key: "vow.hungry_ridgewolf",
        scryfall_id: "804e0e1d-9c9c-46e6-8533-88e18a91ceff",
        printed: PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(another_wolf_or_werewolf()),
                vec![
                    Modification::pump(1, 0),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                ],
            )],
            ..creature(
                "Hungry Ridgewolf",
                "{1}{R}",
                &["Wolf"],
                2,
                2,
                "As long as you control another Wolf or Werewolf, this creature gets +1/+0 and has trample.",
            )
        },
        back_face: None,
    }
}

fn packsong_pup() -> CardDefinition {
    CardDefinition {
        key: "vow.packsong_pup",
        scryfall_id: "d43d9686-a5e4-413b-8a34-3430788dd1b9",
        printed: PrintedCharacteristics {
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                    intervening_if: Some(another_wolf_or_werewolf()),
                    program: vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::PlusOnePlusOne,
                        1,
                    )].into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::This),
                    intervening_if: None,
                    program: vec![Effect::gain_life(
                        ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
                    )].into(),
                },
            ],
            ..creature(
                "Packsong Pup",
                "{1}{G}",
                &["Wolf"],
                1,
                1,
                "At the beginning of combat on your turn, if you control another Wolf or Werewolf, put a +1/+1 counter on this creature.\nWhen this creature dies, you gain life equal to its power.",
            )
        },
        back_face: None,
    }
}

fn lightning_wolf() -> CardDefinition {
    CardDefinition {
        key: "vow.lightning_wolf",
        scryfall_id: "7211e4c3-e940-41da-88e4-4630eab447a6",
        printed: PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                restrictions: ActivationRestrictions::sorcery(),
                ..gains_until_end_of_turn("{1}{R}", Keyword::FirstStrike)
            }],
            ..creature(
                "Lightning Wolf",
                "{3}{R}",
                &["Wolf"],
                4,
                3,
                "{1}{R}: This creature gains first strike until end of turn. Activate only as a sorcery.",
            )
        },
        back_face: None,
    }
}

fn snarling_wolf() -> CardDefinition {
    CardDefinition {
        key: "vow.snarling_wolf",
        scryfall_id: "ecd271d7-a3c8-4448-b8e2-bcef5d7e9118",
        printed: PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{G}"),
                restrictions: ActivationRestrictions::once_each_turn(),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(2, 2),
                )],
                ..Default::default()
            }],
            ..creature(
                "Snarling Wolf",
                "{G}",
                &["Wolf"],
                1,
                1,
                "{1}{G}: This creature gets +2/+2 until end of turn. Activate only once each turn.",
            )
        },
        back_face: None,
    }
}

fn sporeback_wolf() -> CardDefinition {
    CardDefinition {
        key: "vow.sporeback_wolf",
        scryfall_id: "3fb04879-9348-4d4f-9a23-c82fd99d04c6",
        printed: PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::YourTurn),
                vec![Modification::pump(0, 2)],
            )],
            ..creature(
                "Sporeback Wolf",
                "{1}{G}",
                &["Wolf"],
                2,
                2,
                "During your turn, this creature gets +0/+2.",
            )
        },
        back_face: None,
    }
}

fn runebound_wolf() -> CardDefinition {
    CardDefinition {
        key: "vow.runebound_wolf",
        scryfall_id: "6f9615f0-376f-4ac0-b269-5f497f2b5223",
        printed: PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{R}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::deal_damage(
                    ObjectSelector::each_you_control(wolf_or_werewolf()).count(),
                    ObjectSelector::Target(TargetSpec::opponent()),
                )],
                ..Default::default()
            }],
            ..creature(
                "Runebound Wolf",
                "{1}{R}",
                &["Wolf"],
                2,
                2,
                "{3}{R}, {T}: This creature deals damage equal to the number of Wolves and Werewolves you control to target opponent.",
            )
        },
        back_face: None,
    }
}

fn ascendant_packleader() -> CardDefinition {
    let mana_value_four = |predicate: CardPredicate| CardPredicate {
        min_mana_value: Some(4),
        ..predicate
    };
    CardDefinition {
        key: "vow.ascendant_packleader",
        scryfall_id: "142c5b67-5de9-41da-b57f-7ce771457a3e",
        printed: PrintedCharacteristics {
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                tapped_if: None,
                on: EntryScope::This,
                kind: CounterKind::PlusOnePlusOne,
                count: 1.into(),
                condition: Some(you_control_at_least(1, mana_value_four(CardPredicate::permanent()))),
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, mana_value_four(CardPredicate::default())),
                intervening_if: None,
                program: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )].into(),
            }],
            ..creature(
                "Ascendant Packleader",
                "{G}",
                &["Wolf"],
                2,
                1,
                "This creature enters with a +1/+1 counter on it if you control a permanent with mana value 4 or greater.\nWhenever you cast a spell with mana value 4 or greater, put a +1/+1 counter on this creature.",
            )
        },
        back_face: None,
    }
}

fn flourishing_hunter() -> CardDefinition {
    CardDefinition {
        key: "vow.flourishing_hunter",
        scryfall_id: "2abc54df-773d-4f46-b241-e1f42af8ab95",
        printed: PrintedCharacteristics {
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::gain_life(
                    ObjectSelector::each_other_you_control(CardPredicate::creature())
                        .property(ObjectProperty::Toughness, Aggregate::Max),
                )],
            )],
            ..creature(
                "Flourishing Hunter",
                "{4}{G}{G}",
                &["Wolf", "Spirit"],
                6,
                6,
                "When this creature enters, you gain life equal to the greatest toughness among other creatures you control.",
            )
        },
        back_face: None,
    }
}

fn howling_moon() -> CardDefinition {
    let text_box = "At the beginning of combat on your turn, target Wolf or Werewolf you control gets +2/+2 until end of turn.\nWhenever an opponent casts their second spell each turn, create a 2/2 green Wolf creature token.";
    let wolf = TargetSpec::permanent_you_control(wolf_or_werewolf());
    CardDefinition {
        key: "vow.howling_moon",
        scryfall_id: "ca50b6a5-2e58-4de3-b0e1-0b33536f69a6",
        printed: PrintedCharacteristics {
            name: "Howling Moon".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                    intervening_if: None,
                    program: vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(wolf),
                        Modification::pump(2, 2),
                    )]
                    .into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::Casts {
                        owner: Default::default(),
                        who: Actor::Opponent,
                        predicate: CardPredicate::default(),
                        nth: Some(2),
                        targets: SpellTargetFilter::Any,
                        cast_from: None,
                        cast_outside_hand: false,
                    },
                    intervening_if: None,
                    program: vec![Effect::create_tokens("token.wolf_2_2_g", 1)].into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: None,
    }
}

fn desperate_farmer() -> CardDefinition {
    let lifelink = Keywords::of(&[Keyword::Lifelink]);
    CardDefinition {
        key: "vow.desperate_farmer",
        scryfall_id: "467c566e-7f6a-40c9-8fd7-da6ae96df56c",
        printed: PrintedCharacteristics {
            keywords: lifelink,
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::another_you_control(
                    CardPredicate::creature(),
                )),
                intervening_if: None,
                program: vec![Effect::transform_this()].into(),
            }],
            ..creature(
                "Desperate Farmer",
                "{2}{B}",
                &["Human", "Peasant"],
                2,
                2,
                "Lifelink\nWhen another creature you control dies, transform this creature.",
            )
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            keywords: lifelink,
            ..back_face(
                "Depraved Harvester",
                &[Color::Black],
                &["Human", "Knight"],
                4,
                3,
                "Lifelink",
            )
        })),
    }
}

fn panicked_bystander() -> CardDefinition {
    let mourn = || Ability::Triggered {
        condition: TriggerCondition::dies(TriggerSubject::ThisOr(Box::new(
            TriggerSubject::another_you_control(CardPredicate::creature()),
        ))),
        intervening_if: None,
        program: vec![Effect::gain_life(1)].into(),
    };
    let mourn_text =
        "Whenever this creature or another creature you control dies, you gain 1 life.";
    CardDefinition {
        key: "vow.panicked_bystander",
        scryfall_id: "031c5cff-e579-432a-bcee-864b12eb0558",
        printed: PrintedCharacteristics {
            abilities: vec![
                mourn(),
                end_step_transform(Condition::this_turn_at_least(
                    PlayerSelector::You,
                    TurnCount::LifeGained,
                    3,
                )),
            ],
            ..creature(
                "Panicked Bystander",
                "{1}{W}",
                &["Human", "Peasant"],
                2,
                2,
                &format!("{mourn_text}\nAt the beginning of your end step, if you gained 3 or more life this turn, transform this creature."),
            )
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            abilities: vec![mourn()],
            activated_abilities: vec![gains_until_end_of_turn("{1}{B}", Keyword::Deathtouch)],
            ..back_face(
                "Cackling Culprit",
                &[Color::Black],
                &["Human", "Rogue"],
                3,
                5,
                &format!("{mourn_text}\n{{1}}{{B}}: This creature gains deathtouch until end of turn."),
            )
        })),
    }
}

fn ulvenwald_oddity() -> CardDefinition {
    let trample_haste = Keywords::of(&[Keyword::Trample, Keyword::Haste]);
    CardDefinition {
        key: "vow.ulvenwald_oddity",
        scryfall_id: "5fdf5fc4-69c8-4a59-9095-c2feefb64371",
        printed: PrintedCharacteristics {
            keywords: trample_haste,
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}{G}{G}"),
                effects: vec![Effect::transform_this()],
                ..Default::default()
            }],
            ..creature(
                "Ulvenwald Oddity",
                "{2}{G}{G}",
                &["Beast"],
                4,
                4,
                "Trample, haste\n{5}{G}{G}: Transform this creature.",
            )
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            keywords: trample_haste,
            statics: vec![StaticAbility::continuous(
                StaticScope::other_you_control(CardPredicate::creature()),
                None,
                vec![
                    Modification::pump(1, 1),
                    Modification::AddKeywords(trample_haste),
                ],
            )],
            ..back_face(
                "Ulvenwald Behemoth",
                &[Color::Green],
                &["Beast", "Horror"],
                8,
                8,
                "Trample, haste\nOther creatures you control get +1/+1 and have trample and haste.",
            )
        })),
    }
}

const EXPLOIT: &str = "Exploit (When this creature enters, you may sacrifice a creature.)";

/// A Zombie creature with exploit and the rest of its printed abilities.
fn exploit_zombie(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    subtypes: &[&str],
    (power, toughness): (i32, i32),
    keywords: &[Keyword],
    abilities: Vec<Ability>,
    text_box: String,
) -> CardDefinition {
    single_faced(
        key,
        scryfall_id,
        PrintedCharacteristics {
            keywords: Keywords::of(keywords),
            abilities: std::iter::once(Ability::exploit())
                .chain(abilities)
                .collect(),
            ..creature(name, cost, subtypes, power, toughness, &text_box)
        },
    )
}

fn diver_skaab() -> CardDefinition {
    let target = TargetSpec::creature();
    exploit_zombie(
        "vow.diver_skaab",
        "38b5fdf4-3884-436f-8066-bc7593e72b02",
        "Diver Skaab",
        "{3}{U}{U}",
        &["Zombie"],
        (3, 5),
        &[],
        vec![Ability::when_exploits(vec![Effect::TargetClause {
            requirement: TargetRequirement::one(target.clone()),
            effects: vec![Effect::OwnerPutsIntoLibrary {
                target,
                top: true,
                if_top: Vec::new(),
            }],
        }])],
        format!("{EXPLOIT}\nWhen this creature exploits a creature, target creature's owner puts it on their choice of the top or bottom of their library."),
    )
}

fn overcharged_amalgam() -> CardDefinition {
    exploit_zombie(
        "vow.overcharged_amalgam",
        "dbbcd63d-6c25-47a6-a76c-ac53bf12949c",
        "Overcharged Amalgam",
        "{2}{U}{U}",
        &["Zombie", "Horror"],
        (3, 3),
        &[Keyword::Flash, Keyword::Flying],
        vec![Ability::when_exploits(vec![Effect::TargetClause {
            requirement: TargetRequirement::one(TargetSpec::spell_or_ability()),
            effects: vec![Effect::Counter {
                what: ObjectSelector::Target(TargetSpec::spell_or_ability()),
                exile_if: None,
            }],
        }])],
        format!("Flash\nFlying\n{EXPLOIT}\nWhen this creature exploits a creature, counter target spell, activated ability, or triggered ability."),
    )
}

fn repository_skaab() -> CardDefinition {
    exploit_zombie(
        "vow.repository_skaab",
        "7cc22c2a-535a-46b5-817c-da5850abd669",
        "Repository Skaab",
        "{3}{U}",
        &["Zombie"],
        (3, 3),
        &[],
        vec![Ability::when_exploits(vec![Effect::return_to_hand(
            ObjectSelector::Target(TargetSpec::graveyard_card_you_own(CardPredicate::instant_or_sorcery())),
        )])],
        format!("{EXPLOIT}\nWhen this creature exploits a creature, return target instant or sorcery card from your graveyard to your hand."),
    )
}

fn stitched_assistant() -> CardDefinition {
    exploit_zombie(
        "vow.stitched_assistant",
        "c1debb8c-d5e0-49e5-ab27-2d50e6f9d8d2",
        "Stitched Assistant",
        "{2}{U}",
        &["Zombie"],
        (3, 2),
        &[],
        vec![Ability::when_exploits(vec![
            Effect::Scry { count: 1 },
            Effect::draw_cards(EffectValue::Fixed(1)),
        ])],
        format!("{EXPLOIT}\nWhen this creature exploits a creature, scry 1, then draw a card. (To scry 1, look at the top card of your library, then you may put that card on the bottom.)"),
    )
}

fn fell_stinger() -> CardDefinition {
    let player = PlayerSelector::Target(Box::new(TargetSpec::player()));
    exploit_zombie(
        "vow.fell_stinger",
        "27347849-6c07-42c0-bee4-74f93d7ad511",
        "Fell Stinger",
        "{2}{B}",
        &["Zombie", "Scorpion"],
        (3, 2),
        &[Keyword::Deathtouch],
        vec![Ability::when_exploits(vec![
            Effect::DrawCards {
                who: player.clone(),
                count: 2.into(),
            },
            Effect::LoseLife {
                player,
                amount: 2.into(),
            },
        ])],
        format!("Deathtouch\n{EXPLOIT}\nWhen this creature exploits a creature, target player draws two cards and loses 2 life."),
    )
}

fn graf_reaver() -> CardDefinition {
    exploit_zombie(
        "vow.graf_reaver",
        "0bb2103b-3462-4439-a1e1-243a15c5f318",
        "Graf Reaver",
        "{1}{B}",
        &["Zombie", "Warrior"],
        (3, 3),
        &[],
        vec![
            Ability::when_exploits(vec![Effect::destroy(ObjectSelector::Target(
                TargetSpec::permanent(CardPredicate::card_type(CardType::Planeswalker)),
            ))]),
            Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                program: vec![Effect::DealDamageToPlayer {
                    by: None,
                    player: PlayerSelector::You,
                    amount: 1.into(),
                }].into(),
            },
        ],
        format!("{EXPLOIT}\nWhen this creature exploits a creature, destroy target planeswalker.\nAt the beginning of your upkeep, this creature deals 1 damage to you."),
    )
}

fn mindleech_ghoul() -> CardDefinition {
    exploit_zombie(
        "vow.mindleech_ghoul",
        "f5c4e00d-128a-4ddb-9e1b-3ee93121b262",
        "Mindleech Ghoul",
        "{1}{B}",
        &["Zombie"],
        (2, 2),
        &[],
        vec![Ability::when_exploits(vec![Effect::ForPlayer {
            player: PlayerSelector::EachOpponent,
            effects: vec![Effect::select_cards(
                ObjectSelector::Zone(ZoneType::Hand),
                CardPredicate::default(),
                1,
                EffectValue::Fixed(1),
                vec![Effect::move_to(ObjectSelector::Selected, ZoneType::Exile)],
                vec![],
            )],
        }])],
        format!("{EXPLOIT}\nWhen this creature exploits a creature, each opponent exiles a card from their hand."),
    )
}

fn rot_tide_gargantua() -> CardDefinition {
    exploit_zombie(
        "vow.rot_tide_gargantua",
        "1eafefd0-3a9e-400e-8c75-0825aeb2ded1",
        "Rot-Tide Gargantua",
        "{3}{B}{B}",
        &["Zombie", "Kraken"],
        (5, 4),
        &[],
        vec![Ability::when_exploits(vec![Effect::ForPlayer {
            player: PlayerSelector::EachOpponent,
            effects: vec![Effect::sacrifice(CardPredicate::creature())],
        }])],
        format!("{EXPLOIT}\nWhen this creature exploits a creature, each opponent sacrifices a creature of their choice."),
    )
}

fn skull_skaab() -> CardDefinition {
    exploit_zombie(
        "vow.skull_skaab",
        "268fd7e7-0105-4c39-a3ea-77ed32214ff3",
        "Skull Skaab",
        "{U}{B}",
        &["Zombie"],
        (2, 2),
        &[],
        vec![Ability::Triggered {
            intervening_if: None,
            condition: TriggerCondition::Exploits {
                subject: TriggerSubject::you_control(CardPredicate::creature()),
                sacrificed: CardPredicate::creature().and_not(CardPredicate::token()),
            },
            program: vec![Effect::create_tokens("token.zombie", 1)].into(),
        }],
        format!("{EXPLOIT}\nWhenever a creature you control exploits a nontoken creature, create a 2/2 black Zombie creature token."),
    )
}

// ---------------------------------------------------------------------------
// Training (CR 702.149)
// ---------------------------------------------------------------------------

const TRAINING: &str = "Training (Whenever this creature attacks with another creature with greater power, put a +1/+1 counter on this creature.)";

/// A creature with training before the rest of its printed abilities.
fn trainee(
    key: &'static str,
    scryfall_id: &'static str,
    mut printed: PrintedCharacteristics,
) -> CardDefinition {
    printed.abilities.insert(0, Ability::training());
    single_faced(key, scryfall_id, printed)
}

fn gryff_rider() -> CardDefinition {
    trainee(
        "vow.gryff_rider",
        "5317077b-370e-41a9-9162-c713362fd7f4",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            ..creature(
                "Gryff Rider",
                "{2}{W}",
                &["Human", "Knight"],
                2,
                1,
                &format!("Flying\n{TRAINING}"),
            )
        },
    )
}

fn gryffwing_cavalry() -> CardDefinition {
    let attacking_without_flying = TargetSpec::permanent(
        CardPredicate {
            attacking: true,
            ..CardPredicate::creature()
        }
        .and_not(CardPredicate::keyword(Keyword::Flying)),
    );
    trainee(
        "vow.gryffwing_cavalry",
        "792d5b41-27f3-455b-890e-a1771944fc7d",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(attacking_without_flying.clone()),
                    effects: vec![Effect::OptionalPayment {
                        cost: PaymentCost::Mana(ManaCost::parse("{1}{W}")),
                        if_paid: vec![Effect::until_end_of_turn(
                            ObjectSelector::Target(attacking_without_flying),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                        )],
                        if_declined: vec![],
                    }],
                }].into(),
            }],
            ..creature(
                "Gryffwing Cavalry",
                "{3}{W}",
                &["Human", "Knight"],
                2,
                2,
                &format!("Flying\n{TRAINING}\nWhenever this creature attacks, you may pay {{1}}{{W}}. If you do, target attacking creature without flying gains flying until end of turn."),
            )
        },
    )
}

fn hopeful_initiate() -> CardDefinition {
    let target = TargetSpec::permanent(CardPredicate {
        card_types_any: vec![CardType::Artifact, CardType::Enchantment],
        ..Default::default()
    });
    trainee(
        "vow.hopeful_initiate",
        "ec1b3fd1-952a-4bc6-9b31-bd9bd13072f5",
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{W}"),
                costs: vec![PaymentCost::RemoveCounters {
                    from: ObjectSelector::each_you_control(CardPredicate::creature()),
                    kind: Some(CounterKind::PlusOnePlusOne),
                    count: 2,
                }],
                effects: vec![Effect::destroy(ObjectSelector::Target(target))],
                ..Default::default()
            }],
            ..creature(
                "Hopeful Initiate",
                "{W}",
                &["Human", "Warlock"],
                1,
                2,
                &format!("{TRAINING}\n{{2}}{{W}}, Remove two +1/+1 counters from among creatures you control: Destroy target artifact or enchantment."),
            )
        },
    )
}

fn parish_blade_trainee() -> CardDefinition {
    let target = TargetSpec::creature_you_control();
    trainee(
        "vow.parish_blade_trainee",
        "9845cdf2-e5ba-44a0-8136-72a1eb03a6a1",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::dies(TriggerSubject::This),
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(target.clone()),
                    effects: vec![Effect::PutCountersFrom {
                        from: ObjectSelector::This,
                        on: ObjectSelector::Target(target),
                    }],
                }].into(),
            }],
            ..creature(
                "Parish-Blade Trainee",
                "{1}{W}",
                &["Human", "Soldier"],
                1,
                2,
                &format!("{TRAINING}\nWhen this creature dies, put its counters on target creature you control."),
            )
        },
    )
}

fn savior_of_ollenbock() -> CardDefinition {
    let target = TargetSpec::permanent_or_graveyard_card(CardPredicate::creature());
    trainee(
        "vow.savior_of_ollenbock",
        "ba77e83b-1846-4c42-bea0-2e304429fbe0",
        PrintedCharacteristics {
            abilities: vec![
                Ability::when_trains(vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        another: true,
                        ..TargetRequirement::up_to(1, target.clone())
                    },
                    effects: vec![Effect::exile_linked(
                        ObjectSelector::Target(target),
                        LinkedExile::WithSource,
                    )],
                }]),
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::LeavesTheBattlefield {
                        subject: TriggerSubject::This,
                        to: None,
                    },
                    program: vec![Effect::return_to_owner(
                        ObjectSelector::ExiledWithSource,
                        false,
                        None,
                    )].into(),
                },
            ],
            ..creature(
                "Savior of Ollenbock",
                "{1}{W}{W}",
                &["Human", "Soldier"],
                1,
                2,
                &format!("{TRAINING}\nWhenever this creature trains, exile up to one other target creature from the battlefield or creature card from a graveyard.\nWhen this creature leaves the battlefield, put the exiled cards onto the battlefield under their owners' control."),
            )
        },
    )
}

fn apprentice_sharpshooter() -> CardDefinition {
    trainee(
        "vow.apprentice_sharpshooter",
        "f03f0790-cdc9-4bb4-ae54-2c248435b0a4",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach]),
            ..creature(
                "Apprentice Sharpshooter",
                "{2}{G}",
                &["Human", "Archer"],
                1,
                4,
                &format!("Reach\n{TRAINING}"),
            )
        },
    )
}

fn cloaked_cadet() -> CardDefinition {
    trainee(
        "vow.cloaked_cadet",
        "06d86c79-d2c7-4900-9474-4d4bc4c74d44",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::PutsCountersOn {
                        players: false,
                        who: Actor::AnyPlayer,
                        kind: Some(CounterKind::PlusOnePlusOne),
                        subject: TriggerSubject::you_control(CardPredicate::subtype("Human")), per: managym_state::ability::Per::Object, }),
                },
                program: vec![Effect::draw_cards(EffectValue::Fixed(1))].into(),
            }],
            ..creature(
                "Cloaked Cadet",
                "{4}{G}",
                &["Human", "Ranger"],
                2,
                4,
                &format!("{TRAINING}\nWhenever one or more +1/+1 counters are put on one or more Humans you control, draw a card. This ability triggers only once each turn."),
            )
        },
    )
}

fn rural_recruit() -> CardDefinition {
    trainee(
        "vow.rural_recruit",
        "1bf35971-f1c4-4ccb-af5c-fd396391bb4b",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.boar_3_1_g",
                1,
            )])],
            ..creature(
                "Rural Recruit",
                "{3}{G}",
                &["Human", "Peasant"],
                1,
                1,
                &format!("{TRAINING}\nWhen this creature enters, create a 3/1 green Boar creature token."),
            )
        },
    )
}

fn torens_fist_of_the_angels() -> CardDefinition {
    trainee(
        "vow.torens_fist_of_the_angels",
        "bd111dc9-b8de-4e92-a63d-75a961b2db3b",
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::casts(Actor::You, CardPredicate::creature()),
                program: vec![Effect::create_tokens("token.human_soldier_training", 1)].into(),
            }],
            ..creature(
                "Torens, Fist of the Angels",
                "{1}{G}{W}",
                &["Human", "Cleric"],
                2,
                2,
                &format!("{TRAINING}\nWhenever you cast a creature spell, create a 1/1 green and white Human Soldier creature token with training."),
            )
        },
    )
}

// ---------------------------------------------------------------------------
// Counter-removal prevention, linked-exile abilities and sized tokens
// ---------------------------------------------------------------------------

fn magma_pummeler() -> CardDefinition {
    let text_box = "This creature enters with X +1/+1 counters on it.\nIf damage would be dealt to this creature while it has a +1/+1 counter on it, prevent that damage and remove that many +1/+1 counters from it. When one or more counters are removed from this creature this way, it deals that much damage to any target.";
    CardDefinition {
        key: "vow.magma_pummeler",
        scryfall_id: "42f133d6-35c3-49b7-85f6-d6cfa6bac3d9",
        printed: PrintedCharacteristics {
            replacement_effects: vec![
                ReplacementEffect::EntersWithCounters {
                    tapped_if: None,
                    on: EntryScope::This,
                    kind: CounterKind::PlusOnePlusOne,
                    count: EffectValue::X,
                    condition: None,
                },
                ReplacementEffect::ModifyDamage {
                    source: DamageSource::any(),
                    recipient: DamageRecipient::This,
                    combat: None,
                    transform: DamageTransform::PreventAndRemoveCounters {
                        kind: CounterKind::PlusOnePlusOne,
                        then: vec![Effect::deal_damage(
                            EffectValue::X,
                            ObjectSelector::Target(TargetSpec::any_target()),
                        )],
                    },
                },
            ],
            ..creature(
                "Magma Pummeler",
                "{X}{R}{R}",
                &["Elemental"],
                0,
                0,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn patchwork_crawler() -> CardDefinition {
    let text_box = "{2}{U}: Exile target creature card from your graveyard and put a +1/+1 counter on this creature.\nThis creature has all activated abilities of all creature cards exiled with it.";
    CardDefinition {
        key: "vow.patchwork_crawler",
        scryfall_id: "6bb86ebf-f145-43c1-8f05-f4b55ded59b6",
        printed: PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{U}"),
                effects: vec![
                    Effect::exile_linked(
                        ObjectSelector::Target(TargetSpec::graveyard_card_you_own(
                            CardPredicate::creature(),
                        )),
                        LinkedExile::WithSource,
                    ),
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                ],
                ..Default::default()
            }],
            statics: vec![StaticAbility::HasActivatedAbilitiesOf {
                source: InheritedAbilitySource::ExiledWithSource,
                predicate: CardPredicate::creature(),
            }],
            ..creature(
                "Patchwork Crawler",
                "{1}{U}",
                &["Zombie", "Horror"],
                1,
                2,
                text_box,
            )
        },
        ..Default::default()
    }
}

/// The sacrificed creature's toughness as it last existed (CR 608.2h).
fn sacrificed_toughness() -> EffectValue {
    ObjectSelector::Paid(How::Sacrificed).property(ObjectProperty::Toughness, Aggregate::Sum)
}

fn geralf_visionary_stitcher() -> CardDefinition {
    let text_box = "Zombies you control have flying.\n{U}, {T}, Sacrifice another nontoken creature: Create an X/X blue Zombie creature token, where X is the sacrificed creature's toughness.";
    CardDefinition {
        key: "vow.geralf_visionary_stitcher",
        scryfall_id: "69890076-9cc4-434f-8618-63b00fdf4515",
        printed: PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::you_control(CardPredicate::subtype("Zombie")),
                condition: None,
                keywords: Keywords::of(&[Keyword::Flying]),
            })],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{U}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::Sacrifice(SacrificeCost {
                        count: 1,
                        predicate: CardPredicate {
                            card_type: Some(CardType::Creature),
                            ..CardPredicate::nontoken()
                        },
                        another: true,
                        attached_to_source: false,
                    }),
                ],
                effects: vec![Effect::create_sized_token(
                    "token.zombie_x_u",
                    sacrificed_toughness(),
                    sacrificed_toughness(),
                )],
                ..Default::default()
            }],
            ..creature(
                "Geralf, Visionary Stitcher",
                "{2}{U}",
                &["Human", "Wizard"],
                1,
                4,
                text_box,
            )
        },
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Next-untap-step freezes, relational P/T, land types and counter history
// ---------------------------------------------------------------------------

fn chill_of_the_grave() -> CardDefinition {
    let text_box = "This spell costs {1} less to cast if you control a Zombie.\nTap target creature. It doesn't untap during its controller's next untap step.\nDraw a card.";
    let target = ObjectSelector::Target(TargetSpec::creature());
    CardDefinition {
        key: "vow.chill_of_the_grave",
        scryfall_id: "60222e91-a688-4113-a8c2-ab08f52bb6e1",
        printed: PrintedCharacteristics {
            name: "Chill of the Grave".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Instant]),
            statics: vec![CostModification::reduce(CostSubject::This, 1)
                .when(you_control_at_least(1, CardPredicate::subtype("Zombie")))
                .into()],
            spell_effects: vec![
                Effect::tap(target.clone()),
                Effect::ApplyContinuous {
                    affected: target,
                    modification: Modification::Restriction(Restriction::DoesntUntap),
                    duration: EffectDuration::ControllersNextUntapStep,
                },
                Effect::draw_cards(1.into()),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn catapult_fodder() -> CardDefinition {
    let front = "At the beginning of combat on your turn, if you control three or more creatures that each have toughness greater than their power, transform this creature.";
    let back = "{2}{B}, {T}, Sacrifice another creature: Target opponent loses life equal to the sacrificed creature's toughness.";
    CardDefinition {
        key: "vow.catapult_fodder",
        scryfall_id: "e61b3afa-66e0-4f7b-84bc-7ae2cc6d28d4",
        printed: PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: Some(you_control_at_least(
                    3,
                    CardPredicate {
                        toughness_greater_than_power: true,
                        ..CardPredicate::creature()
                    },
                )),
                program: vec![Effect::transform_this()].into(),
            }],
            ..creature("Catapult Fodder", "{2}{B}", &["Zombie"], 1, 5, front)
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{B}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::Sacrifice(SacrificeCost {
                        count: 1,
                        predicate: CardPredicate::creature(),
                        another: true,
                        attached_to_source: false,
                    }),
                ],
                effects: vec![Effect::LoseLife {
                    player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                    amount: sacrificed_toughness(),
                }],
                ..Default::default()
            }],
            ..back_face("Catapult Captain", &[Color::Black], &["Zombie"], 2, 6, back)
        })),
    }
}

fn hiveheart_shaman() -> CardDefinition {
    let text_box = "Whenever this creature attacks, you may search your library for a basic land card that doesn't share a land type with a land you control, put that card onto the battlefield, then shuffle.\n{5}{G}: Create a 1/1 green Insect creature token. Put X +1/+1 counters on it, where X is the number of basic land types among lands you control. Activate only as a sorcery.";
    let basic_land_types =
        ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Land))
            .property(ObjectProperty::BasicLandTypes, Aggregate::Distinct);
    CardDefinition {
        key: "vow.hiveheart_shaman",
        scryfall_id: "33efdb5a-7667-4475-9905-95f8fc9be2d3",
        printed: PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::Modal(Modes {
                    modes: vec![
                        vec![Effect::search_library(
                            CardPredicate {
                                source_relation: Some(
                                    SourceRelation::SharesNoLandTypeWithYourLands,
                                ),
                                ..CardPredicate::basic_land()
                            },
                            1.into(),
                            vec![Effect::put_onto_battlefield(
                                ObjectSelector::Selected,
                                false,
                            )],
                        )],
                        vec![],
                    ],
                    ..Default::default()
                })]
                .into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}{G}"),
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![
                    Effect::create_tokens("token.insect_1_1_g", 1),
                    Effect::put_counters(
                        ObjectSelector::CreatedThisWay,
                        CounterKind::PlusOnePlusOne,
                        basic_land_types,
                    ),
                ],
                ..Default::default()
            }],
            ..creature(
                "Hiveheart Shaman",
                "{3}{G}",
                &["Human", "Shaman"],
                3,
                5,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn sigardian_paladin() -> CardDefinition {
    let text_box = "As long as you've put one or more +1/+1 counters on a creature this turn, this creature has trample and lifelink.\n{1}{G}{W}: Target creature you control with a +1/+1 counter on it gains trample and lifelink until end of turn.";
    let trample_lifelink = || Keywords::of(&[Keyword::Trample, Keyword::Lifelink]);
    CardDefinition {
        key: "vow.sigardian_paladin",
        scryfall_id: "34228fdd-e466-488e-84b2-4c595e758688",
        printed: PrintedCharacteristics {
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::This,
                condition: Some(Condition::this_turn_at_least(
                    PlayerSelector::You,
                    TurnCount::PlusOneCountersPutOnCreatures,
                    1,
                )),
                keywords: trample_lifelink(),
            })],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{G}{W}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::permanent_you_control(CardPredicate {
                        with_counter: Some(CounterKind::PlusOnePlusOne),
                        ..CardPredicate::creature()
                    })),
                    Modification::AddKeywords(trample_lifelink()),
                )],
                ..Default::default()
            }],
            ..creature(
                "Sigardian Paladin",
                "{2}{G}{W}",
                &["Human", "Knight"],
                4,
                4,
                text_box,
            )
        },
        ..Default::default()
    }
}

// Blood tokens and Vampires

/// A Blood token (CR 111.10g): what "Blood token" names in a cost or count.
fn blood_token() -> CardPredicate {
    CardPredicate {
        subtype: Some("Blood".into()),
        token: true,
        ..Default::default()
    }
}

/// "Sacrifice two Blood tokens" as an activation cost.
fn sacrifice_two_blood() -> PaymentCost {
    PaymentCost::Sacrifice(SacrificeCost {
        predicate: blood_token(),
        another: false,
        count: 2,
        attached_to_source: false,
    })
}

/// The Blood token (CR 111.10g) every Blood maker creates.
const BLOOD: &str = "token.blood";

/// Reminder text a card prints after "create a Blood token".
const BLOOD_REMINDER: &str =
    "(It's an artifact with \"{1}, {T}, Discard a card, Sacrifice this token: Draw a card.\")";
/// Reminder text a card prints after "create two Blood tokens".
const BLOODS_REMINDER: &str =
    "(They're artifacts with \"{1}, {T}, Discard a card, Sacrifice this token: Draw a card.\")";

fn blood_on_combat_damage_to_player() -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::DealsCombatDamage {
            subject: TriggerSubject::This,
            to: Some(Actor::AnyPlayer),
            per: Per::Object,
        },
        intervening_if: None,
        program: vec![Effect::create_tokens(BLOOD, 1)].into(),
    }
}

fn falkenrath_forebear() -> CardDefinition {
    let text_box = format!("Flying\nThis creature can't block.\nWhenever this creature deals combat damage to a player, create a Blood token. {BLOOD_REMINDER}\n{{B}}, Sacrifice two Blood tokens: Return this card from your graveyard to the battlefield.");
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
            statics: vec![StaticAbility::restriction(
                StaticScope::This,
                Restriction::CantBlock,
            )],
            abilities: vec![blood_on_combat_damage_to_player()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{B}"),
                costs: vec![sacrifice_two_blood()],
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
    let blood_text = format!("At the beginning of your end step, if you gained life this turn, create a Blood token. {BLOOD_REMINDER}");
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
        program: vec![Effect::create_tokens(BLOOD, 1)].into(),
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
                costs: vec![sacrifice_two_blood()],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::transform_this()],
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
    let returned = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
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
                program: vec![Effect::TargetClause {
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
                            entry_modifications: Vec::new(),
                            linked: None,
                            attacking_player: None,
                            attach_to: None,
                        },
                        // A state trigger (CR 603.8) the returned creature
                        // keeps for as long as it is that object.
                        Effect::indefinitely(
                            ObjectSelector::Moved,
                            Modification::GrantTriggered(Box::new(Ability::Triggered {
                                condition: TriggerCondition::State(Condition::Not(Box::new(
                                    you_control_at_least(1, legendary_vampire),
                                ))),
                                intervening_if: None,
                                program: vec![Effect::exile(ObjectSelector::This)].into(),
                            })),
                        ),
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

fn runo_stromkirk() -> CardDefinition {
    let text_box = "Flying\nWhen Runo enters, put up to one target creature card from your graveyard on top of your library.\nAt the beginning of your upkeep, look at the top card of your library. You may reveal that card. If a creature card with mana value 6 or greater is revealed this way, transform Runo.";
    let back_text = "Flying\nWhenever Krothuss attacks, create a tapped and attacking token that's a copy of another target attacking creature. If that creature is a Kraken, Leviathan, Octopus, or Serpent, create two of those tokens instead.";
    let buried = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    let attacking = TargetSpec::permanent(CardPredicate {
        attacking: true,
        ..CardPredicate::creature()
    });
    let copies = |count: i32| Effect::CreateTokenCopy {
        count: count.into(),
        of: ObjectSelector::Target(attacking.clone()),
        exceptions: Vec::new(),
        tapped: false,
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
                    program: vec![Effect::select_cards(
                        ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(1))),
                        CardPredicate::default(),
                        0,
                        EffectValue::Fixed(1),
                        vec![
                            Effect::Reveal {
                                what: ObjectSelector::Selected,
                            },
                            Effect::If {
                                condition: Condition::CardsThisWayMatch(CardPredicate {
                                    min_mana_value: Some(6),
                                    ..CardPredicate::creature()
                                }),
                                then: vec![Effect::transform_this()],
                                otherwise: Vec::new(),
                            },
                        ],
                        Vec::new(),
                    )]
                    .into(),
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
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::another(attacking.clone()),
                    effects: vec![Effect::If {
                        condition: Condition::target_matches(CardPredicate {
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
                }]
                .into(),
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn vampire() -> CardPredicate {
    CardPredicate::subtype("Vampire")
}

fn alluring_suitor() -> CardDefinition {
    let text_box = "When you attack with exactly two creatures, transform this creature.";
    let back_text = "Trample\nWhen this creature transforms into Deadly Dancer, add {R}{R}. Until end of turn, you don't lose this mana as steps and phases end.\n{R}{R}: This creature and another target creature each get +1/+0 until end of turn.";
    let other = TargetSpec::creature();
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
                program: vec![Effect::transform_this()].into(),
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
                program: vec![Effect::add_mana(
                    Mana::parse("RR").with_expiry(ManaExpiry::EndOfTurn),
                )]
                .into(),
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
                    per: managym_state::ability::Per::Object,
                    min_amount: None,
                },
                intervening_if: None,
                program: vec![Effect::destroy(ObjectSelector::Triggering)].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dominating_vampire() -> CardDefinition {
    let text_box = "When this creature enters, gain control of target creature with mana value less than or equal to the number of Vampires you control until end of turn. Untap that creature. It gains haste until end of turn.";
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
                    max_mana_value: Some(Box::new(
                        ObjectSelector::each_you_control(vampire()).count(),
                    )),
                    ..TargetRequirement::one(TargetSpec::creature())
                },
                effects: Effect::gain_control_untap_and_grant_haste(),
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gift_of_fangs() -> CardDefinition {
    let text_box = "Enchant creature\nEnchanted creature gets +2/+2 as long as it's a Vampire. Otherwise, it gets -2/-2.";
    let is_vampire = Condition::attached_matches(vampire());
    CardDefinition {
        key: "vow.gift_of_fangs",
        scryfall_id: "a864375f-99c3-4c68-9440-bc25ff6d0dc0",
        printed: PrintedCharacteristics {
            name: "Gift of Fangs".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(TargetSpec::creature())],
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
                    TargetSpec::permanent_opponent_controls(CardPredicate {
                        max_mana_value: Some(3),
                        ..CardPredicate::creature()
                    }),
                    1,
                )]),
                Ability::Triggered {
                    condition: TriggerCondition::casts(
                        Actor::Opponent,
                        vampire().with_source(SourceRelation::ExiledWithSourceName),
                    ),
                    intervening_if: None,
                    program: vec![Effect::gain_life(2)].into(),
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
                ObjectSelector::each_you_control(CardPredicate::creature())
                    .property(ObjectProperty::Keywords(Some(listed)), Aggregate::Distinct),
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
                StaticScope::other_you_control(vampire()),
                None,
                vec![Modification::pump(1, 1)],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: None,
                program: vec![Effect::Move {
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
                    entry_modifications: Vec::new(),
                    linked: None,
                    attacking_player: None,
                    attach_to: None,
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Edgar Markov's Coffin".into(),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            color_override: Some(Colors::from_iter([Color::White, Color::Black])),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                program: vec![
                    Effect::create_tokens("token.vampire_1_1_wb_lifelink", 1),
                    Effect::put_counters(ObjectSelector::This, CounterKind::Bloodline, 1),
                    Effect::If {
                        condition: Condition::at_least(
                            ObjectSelector::This.property(
                                ObjectProperty::Counters(CounterKind::Bloodline),
                                Aggregate::Sum,
                            ),
                            3,
                        ),
                        then: vec![
                            Effect::RemoveAllCounters {
                                from: ObjectSelector::This,
                                kind: Some(CounterKind::Bloodline),
                            },
                            Effect::transform_this(),
                        ],
                        otherwise: Vec::new(),
                    },
                ]
                .into(),
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

// ---------------------------------------------------------------------------
// Blood makers and sacrifice payoffs
// ---------------------------------------------------------------------------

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
                Effect::Counter {
                    what: ObjectSelector::Target(TargetSpec::spell_matching(
                        CardPredicate::creature_or_planeswalker(),
                    )),
                    exile_if: None,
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
    let creature_cards = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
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
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                ],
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
                    program: vec![
                        Effect::may_sacrifice(blood_token(), false),
                        Effect::if_you_do(vec![Effect::until_end_of_turn(
                            ObjectSelector::This,
                            Modification::pump(2, 2),
                        )]),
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

fn bloodvial_purveyor() -> CardDefinition {
    let text_box = format!(
        "Flying, trample\nWhenever an opponent casts a spell, that player creates a Blood token. {BLOOD_REMINDER}\nWhenever this creature attacks, it gets +1/+0 until end of turn for each Blood token defending player controls."
    );
    // The game has two players, so the defending player is the attacking
    // player's opponent (CR 506.2).
    let defenders_blood =
        ObjectSelector::each(ObjectClause::permanent_opponent_controls(blood_token())).count();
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
                    program: vec![Effect::ForPlayer {
                        player: PlayerSelector::TriggeringPlayer,
                        effects: vec![Effect::create_tokens(BLOOD, 1)],
                    }]
                    .into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    program: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::ModifyPt {
                            power: defenders_blood,
                            toughness: EffectValue::Fixed(0),
                        },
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
                    program: vec![Effect::gain_life(1)].into(),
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
                Effect::destroy(ObjectSelector::Target(TargetSpec::permanent(
                    CardPredicate::creature_or_planeswalker(),
                ))),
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
                Effect::draw_cards(2.into()),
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
                    player: PlayerSelector::Target(Box::new(TargetSpec::player())),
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
    let your_blood = TargetSpec::permanent_you_control(blood_token());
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
                    condition: TriggerCondition::dies(TriggerSubject::ThisOr(Box::new(
                        TriggerSubject::another_you_control(
                            CardPredicate::creature().and_not(CardPredicate::token()),
                        ),
                    ))),
                    intervening_if: None,
                    program: vec![Effect::create_tokens(BLOOD, 1)].into(),
                },
                // "You create" is a Blood token coming into being under
                // your control (CR 111.1), not a copied spell resolving as
                // one. A second creation that resolves after the flip leaves
                // it alone (CR 701.27f).
                Ability::Triggered {
                    condition: TriggerCondition::WasCreated {
                        condition: Box::new(TriggerCondition::EntersTheBattlefield {
                            subject: TriggerSubject::you_control(blood_token()),
                            per: managym_state::ability::Per::Object,
                        }),
                    },
                    intervening_if: Some(you_control_at_least(5, blood_token())),
                    program: vec![Effect::transform_this()].into(),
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
                program: vec![Effect::TargetClause {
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
                }]
                .into(),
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
            abilities: vec![blood_on_combat_damage_to_player()],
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
            statics: vec![StaticAbility::restriction(
                StaticScope::This,
                Restriction::CantBlock,
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(you_sacrifice_blood()),
                },
                intervening_if: None,
                program: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature()),
                    Modification::Restriction(Restriction::CantBlock),
                )]
                .into(),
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
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: None,
                program: vec![Effect::create_tokens(BLOOD, 1)].into(),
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
    let mut spell_effects = Effect::gain_control_untap_and_grant_haste();
    spell_effects.push(Effect::create_tokens(BLOOD, 1));
    CardDefinition {
        key: "vow.bloody_betrayal",
        scryfall_id: "8970a5d6-dcab-415a-851b-20e228ef7d16",
        printed: PrintedCharacteristics {
            name: "Bloody Betrayal".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects,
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
                Effect::deal_damage(4, ObjectSelector::Target(TargetSpec::creature())),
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
                program: vec![Effect::create_tokens(BLOOD, EffectValue::TriggeringAmount)].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{R}"),
                effects: vec![Effect::deal_damage(
                    1,
                    ObjectSelector::Target(TargetSpec::any_target()),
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
    let becomes = |modification| Effect::until_end_of_turn(ObjectSelector::This, modification);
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
                    program: vec![Effect::choose_one(vec![
                        vec![
                            becomes(Modification::BecomeCreature),
                            becomes(Modification::SetCreatureTypes(vec!["Vampire".into()])),
                            becomes(Modification::base_pt(Some(3), Some(3))),
                            becomes(Modification::AddKeywords(Keywords::of(&[Keyword::Haste]))),
                        ],
                        vec![],
                    ])]
                    .into(),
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
                    ObjectSelector::each(ObjectClause::permanent(
                        CardPredicate::creature().and_not(vampire()),
                    )),
                ),
                Effect::create_tokens(BLOOD, 1),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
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
                        per: managym_state::ability::Per::Object,
                    }),
                },
                intervening_if: None,
                program: vec![Effect::create_tokens(BLOOD, 1)].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    predicate: CardPredicate {
                        any_of: vec![CardPredicate::creature(), blood_token()],
                        ..Default::default()
                    },
                    another: true,
                    count: 1,
                    attached_to_source: false,
                })],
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
    let minus_twice_blood = || {
        ObjectSelector::each_you_control(blood_token())
            .count()
            .times(-2)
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
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                ],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature()),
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
                    program: rutstein_mill().into(),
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
                        program: vec![Effect::create_tokens(BLOOD, 1)].into(),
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
                    costs: vec![PaymentCost::source(How::Tapped), PaymentCost::Life(1)],
                    effects: vec![vampire_mana],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{5}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    cost_modifications: vec![CostModification::reduce(
                        CostSubject::This,
                        ObjectSelector::each_you_control(vampire()).count(),
                    )],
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
                        per: managym_state::ability::Per::Object,
                    }),
                },
                intervening_if: None,
                program: vec![Effect::draw_cards(EffectValue::Fixed(1))].into(),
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
        costs: vec![PaymentCost::Discard],
        effects,
        ..Default::default()
    }
}

fn bloodsworn_squire() -> CardDefinition {
    let text_box = "{1}{B}, Discard a card: This creature gains indestructible until end of turn. Tap it. Then if there are four or more creature cards in your graveyard, transform this creature. (Damage and effects that say \"destroy\" don't destroy it.)";
    let back_text = "Bloodsworn Knight's power and toughness are each equal to the number of creature cards in your graveyard.\n{1}{B}, Discard a card: This creature gains indestructible until end of turn. Tap it. (Damage and effects that say \"destroy\" don't destroy it.)";
    let creature_cards = ObjectSelector::graveyard(Actor::You, CardPredicate::creature()).count();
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
                condition: Condition::at_least(
                    ObjectSelector::graveyard(Actor::You, CardPredicate::creature()).count(),
                    4,
                ),
                then: vec![Effect::transform_this()],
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
                program: TriggerProgram::Modes(Modes {
                    min: 0,
                    up_to: None,
                    unchosen: true,
                    unchosen_this_turn: false,
                    allow_repeat: false,
                    when_kicked: None,
                    costs: Vec::new(),
                    modes: vec![
                        vec![Effect::each_player_sacrifices(
                            CardPredicate::creature(),
                            1,
                            vec![],
                        )],
                        vec![
                            Effect::draw_cards(EffectValue::Fixed(1)),
                            Effect::LoseLife {
                                player: PlayerSelector::You,
                                amount: EffectValue::Fixed(1),
                            },
                        ],
                        vec![Effect::transform_this()],
                    ],
                }),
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
                            CardPredicate::keyword(Keyword::Flying),
                            CardPredicate::keyword(Keyword::Deathtouch),
                            CardPredicate::keyword(Keyword::Lifelink),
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
                program: vec![
                    Effect::ForPlayer {
                        player: PlayerSelector::EachOpponent,
                        effects: vec![Effect::may_sacrifice(CardPredicate::creature(), false)],
                    },
                    Effect::If {
                        condition: Condition::Moved,
                        then: vec![],
                        otherwise: vec![Effect::transform_this()],
                    },
                ]
                .into(),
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
                    ObjectSelector::each(ObjectClause::permanent_opponent_controls(
                        CardPredicate::subtype("Human"),
                    ))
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
        clause: ObjectClause::creature_opponent_controls(),
        controller: None,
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
                    ObjectSelector::Target(TargetSpec::creature_opponent_controls()),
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
    let your_vampire = TargetSpec::permanent_you_control(CardPredicate::subtype("Vampire"));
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
                ..TargetRequirement::one(TargetSpec::creature())
            },
            effects: vec![Effect::If {
                condition: Condition::compare(ObjectSelector::Remembered.count(), CompareOp::Ge, 1),
                then: vec![Effect::DealDamage {
                    amount: ObjectSelector::Remembered
                        .property(ObjectProperty::Power, Aggregate::Sum),
                    what: ObjectSelector::Target(TargetSpec::creature()),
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
            spell_effects: vec![Effect::choose_one(vec![vec![anthem], bite, both])],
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
                program: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::parse("{2}")),
                    if_paid: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    if_declined: vec![],
                }]
                .into(),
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
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(2, TargetSpec::creature_you_control()),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::Targets(TargetSpec::creature_you_control()),
                        Modification::pump(1, 0),
                    )],
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wedding_invitation() -> CardDefinition {
    let text_box = "When this artifact enters, draw a card.\n{T}, Sacrifice this artifact: Target creature can't be blocked this turn. If it's a Vampire, it also gains lifelink until end of turn.";
    let target = || ObjectSelector::Target(TargetSpec::creature());
    CardDefinition {
        key: "vow.wedding_invitation",
        scryfall_id: "ddc22ff6-4081-47ce-bc8a-e063f5f4d044",
        printed: PrintedCharacteristics {
            name: "Wedding Invitation".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact]),
            abilities: vec![Ability::enters(vec![Effect::draw_cards(
                EffectValue::Fixed(1),
            )])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                ],
                effects: vec![
                    Effect::until_end_of_turn(
                        target(),
                        Modification::Restriction(Restriction::CantBeBlocked),
                    ),
                    Effect::If {
                        condition: Condition::target_matches(vampire()),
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

// ---------------------------------------------------------------------------
// Zombies, Humans and +1/+1 counters
// ---------------------------------------------------------------------------

fn zombie() -> CardPredicate {
    CardPredicate::subtype("Zombie")
}

fn creature_with_plus_one_counter() -> CardPredicate {
    CardPredicate {
        with_counter: Some(CounterKind::PlusOnePlusOne),
        ..CardPredicate::creature()
    }
}

fn angelic_quartermaster() -> CardDefinition {
    let others = TargetSpec::creature();
    single_faced(
        "vow.angelic_quartermaster",
        "41d81b88-c19b-4148-89ba-ae8fb53843e1",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    another: true,
                    ..TargetRequirement::up_to(2, others.clone())
                },
                effects: vec![Effect::put_counters(
                    ObjectSelector::Targets(others),
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            }])],
            ..creature(
                "Angelic Quartermaster",
                "{3}{W}{W}",
                &["Angel", "Soldier"],
                3,
                3,
                "Flying\nWhen this creature enters, put a +1/+1 counter on each of up to two other target creatures.",
            )
        },
    )
}

fn ollenbock_escort() -> CardDefinition {
    let countered = TargetSpec::permanent_you_control(creature_with_plus_one_counter());
    single_faced(
        "vow.ollenbock_escort",
        "f7a659bf-9d85-4011-980e-c3a8dc4513e9",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Sacrificed)],
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(countered),
                    Modification::AddKeywords(Keywords::of(&[
                        Keyword::Lifelink,
                        Keyword::Indestructible,
                    ])),
                )],
                ..Default::default()
            }],
            ..creature(
                "Ollenbock Escort",
                "{W}",
                &["Human", "Cleric"],
                1,
                1,
                "Vigilance\nSacrifice this creature: Target creature you control with a +1/+1 counter on it gains lifelink and indestructible until end of turn.",
            )
        },
    )
}

fn sigardas_summons() -> CardDefinition {
    CardDefinition {
        key: "vow.sigardas_summons",
        scryfall_id: "a27f647a-d48e-4f53-ae5b-64c76f4fc745",
        printed: PrintedCharacteristics {
            name: "Sigarda's Summons".into(),
            mana_cost: Some(ManaCost::parse("{4}{W}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            statics: vec![StaticAbility::Continuous(StaticContinuous {
                scope: StaticScope::you_control(creature_with_plus_one_counter()),
                condition: None,
                characteristic_defining: false,
                modifications: vec![
                    Modification::SetBasePt {
                        power: Some(EffectValue::Fixed(4)),
                        toughness: Some(EffectValue::Fixed(4)),
                    },
                    Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                    Modification::AddSubtypes(vec!["Angel".into()]),
                ],
            })],
            text_box: "Creatures you control with +1/+1 counters on them have base power and toughness 4/4, have flying, and are Angels in addition to their other types.".into(),
            ..Default::default()
        },
        back_face: None,
    }
}

fn unholy_officiant() -> CardDefinition {
    single_faced(
        "vow.unholy_officiant",
        "8a4c04a4-e68b-4d3d-89c8-29cdaaac36b2",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}{W}"),
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
                ..Default::default()
            }],
            ..creature(
                "Unholy Officiant",
                "{W}",
                &["Vampire", "Cleric"],
                1,
                2,
                "Vigilance\n{4}{W}: Put a +1/+1 counter on this creature.",
            )
        },
    )
}

fn cobbled_lancer() -> CardDefinition {
    single_faced(
        "vow.cobbled_lancer",
        "4a2d3ba4-07c7-46bd-8241-0fa41105b771",
        PrintedCharacteristics {
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::ExileFromGraveyard {
                predicate: CardPredicate::creature(),
                count: 1,
            })],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{3}{U}"),
                costs: vec![PaymentCost::source(How::Exiled)],
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                ..Default::default()
            }],
            ..creature(
                "Cobbled Lancer",
                "{U}",
                &["Zombie", "Horse"],
                3,
                3,
                "As an additional cost to cast this spell, exile a creature card from your graveyard.\n{3}{U}, Exile this card from your graveyard: Draw a card.",
            )
        },
    )
}

fn necroduality() -> CardDefinition {
    CardDefinition {
        key: "vow.necroduality",
        scryfall_id: "9b674053-1f0f-436d-b106-f91f41cf3959",
        printed: PrintedCharacteristics {
            name: "Necroduality".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            // The copy is a token, so it doesn't trigger this again.
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(zombie().and_not(CardPredicate::token())),
                vec![Effect::create_token_copies(ObjectSelector::Triggering, 1)],
            )],
            text_box: "Whenever a nontoken Zombie you control enters, create a token that's a copy of that creature.".into(),
            ..Default::default()
        },
        back_face: None,
    }
}

fn selhoff_entomber() -> CardDefinition {
    single_faced(
        "vow.selhoff_entomber",
        "f8805db2-5a26-43cf-9b74-f882c283e5e4",
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::DiscardMatching(Box::new(CardPredicate::creature())),
                ],
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                ..Default::default()
            }],
            ..creature(
                "Selhoff Entomber",
                "{1}{U}",
                &["Zombie"],
                1,
                3,
                "{T}, Discard a creature card: Draw a card.",
            )
        },
    )
}

fn skywarp_skaab() -> CardDefinition {
    single_faced(
        "vow.skywarp_skaab",
        "73168804-3c22-4fcb-907a-2f08999c0cea",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            // With fewer than two creature cards there is nothing to choose:
            // exiling one would not be "if you do".
            abilities: vec![Ability::enters(vec![Effect::SelectCards {
                may: true,
                distinct_names: false,
                random: false,
                from: ObjectSelector::Zone(ZoneType::Graveyard),
                predicate: CardPredicate::creature(),
                max_total_mana_value: None,
                slots: Vec::new(),
                max_mana_value: None,
                min: 2,
                max: EffectValue::Fixed(2),
                effects: vec![
                    Effect::move_to(ObjectSelector::Selected, ZoneType::Exile),
                    Effect::draw_cards(EffectValue::Fixed(1)),
                ],
                if_declined: Vec::new(),
            }])],
            ..creature(
                "Skywarp Skaab",
                "{3}{U}{U}",
                &["Zombie", "Drake"],
                2,
                5,
                "Flying\nWhen this creature enters, you may exile two creature cards from your graveyard. If you do, draw a card.",
            )
        },
    )
}

fn wretched_throng() -> CardDefinition {
    let named = CardPredicate {
        named: Some("Wretched Throng".into()),
        ..Default::default()
    };
    single_faced(
        "vow.wretched_throng",
        "eb3991f0-76b8-4f77-9d67-0e2b11fda750",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: None,
                program: vec![Effect::Modal(Modes {
                    modes: vec![
                        vec![Effect::search_library(
                            named,
                            EffectValue::Fixed(1),
                            vec![Effect::return_to_hand(ObjectSelector::Selected)],
                        )],
                        Vec::new(),
                    ],
                    ..Default::default()
                })].into(),
            }],
            ..creature(
                "Wretched Throng",
                "{1}{U}",
                &["Zombie", "Horror"],
                2,
                1,
                "When this creature dies, you may search your library for a card named Wretched Throng, reveal it, put it into your hand, then shuffle.",
            )
        },
    )
}

fn aim_for_the_head() -> CardDefinition {
    CardDefinition {
        key: "vow.aim_for_the_head",
        scryfall_id: "1174e8e1-2e8e-4070-9871-7d5d93e0dd56",
        printed: PrintedCharacteristics {
            name: "Aim for the Head".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::Modal(Modes {
                modes: vec![
                    vec![Effect::exile(ObjectSelector::Target(TargetSpec::permanent(zombie())))],
                    // The opponent chooses the cards they exile.
                    vec![Effect::ForPlayer {
                        player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                        effects: vec![Effect::select_cards(
                            ObjectSelector::Zone(ZoneType::Hand),
                            CardPredicate::default(),
                            2,
                            EffectValue::Fixed(2),
                            vec![Effect::move_to(
                                ObjectSelector::Selected,
                                ZoneType::Exile,
                            )],
                            Vec::new(),
                        )],
                    }],
                ],
                ..Default::default()
            })],
            text_box: "Choose one —\n• Exile target Zombie.\n• Target opponent exiles two cards from their hand.".into(),
            ..Default::default()
        },
        back_face: None,
    }
}

fn archghoul_of_thraben() -> CardDefinition {
    let top = || ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(1)));
    single_faced(
        "vow.archghoul_of_thraben",
        "0cf81c9d-ddb2-470e-8a4a-590049713e95",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::ThisOr(Box::new(
                        TriggerSubject::another_you_control(zombie()),
                    ))),
                intervening_if: None,
                // Looking is private; only a Zombie card put into the hand is
                // revealed. A card left on top may still go to the graveyard.
                program: vec![Effect::select_cards(
                    top(),
                    zombie(),
                    0,
                    EffectValue::Fixed(1),
                    vec![Effect::return_to_hand(ObjectSelector::Selected)],
                    vec![Effect::Modal(Modes {
                        modes: vec![vec![Effect::move_to(top(), ZoneType::Graveyard)], Vec::new()],
                        ..Default::default()
                    })],
                )].into(),
            }],
            ..creature(
                "Archghoul of Thraben",
                "{2}{B}",
                &["Zombie", "Cleric"],
                3,
                2,
                "Whenever this creature or another Zombie you control dies, look at the top card of your library. If it's a Zombie card, you may reveal it and put it into your hand. If you don't put the card into your hand, you may put it into your graveyard.",
            )
        },
    )
}

fn diregraf_scavenger() -> CardDefinition {
    let card = TargetSpec::graveyard_card(CardPredicate::default());
    single_faced(
        "vow.diregraf_scavenger",
        "f72eb127-3f4c-42ed-8ba6-b6d83ea18545",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::up_to(1, card.clone()),
                effects: vec![
                    Effect::exile(ObjectSelector::Target(card)),
                    Effect::If {
                        condition: Condition::TargetCardExiled(CardPredicate::creature()),
                        then: vec![Effect::DrainLife {
                            amount: EffectValue::Fixed(2),
                        }],
                        otherwise: Vec::new(),
                    },
                ],
            }])],
            ..creature(
                "Diregraf Scavenger",
                "{3}{B}",
                &["Zombie", "Bear"],
                2,
                3,
                "Deathtouch (Any amount of damage this deals to a creature is enough to destroy it.)\nWhen this creature enters, exile up to one target card from a graveyard. If a creature card was exiled this way, each opponent loses 2 life and you gain 2 life.",
            )
        },
    )
}

fn dying_to_serve() -> CardDefinition {
    CardDefinition {
        key: "vow.dying_to_serve",
        scryfall_id: "c2ea16cd-801e-478a-b924-5431582b70d1",
        printed: PrintedCharacteristics {
            name: "Dying to Serve".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::Discards {
                        who: Actor::You,
                        per: Per::Batch,
                        card: TriggerSubject::any(CardPredicate::default()),
                    }),
                },
                intervening_if: None,
                program: vec![Effect::CreateToken {
                    token: "token.zombie".into(),
                    count: EffectValue::Fixed(1),
                    tapped_and_attacking: false,
                    tapped: true,
                    base_pt: None,
                }].into(),
            }],
            text_box: "Whenever you discard one or more cards, create a tapped 2/2 black Zombie creature token. This ability triggers only once each turn.".into(),
            ..Default::default()
        },
        back_face: None,
    }
}

fn headless_rider() -> CardDefinition {
    single_faced(
        "vow.headless_rider",
        "c24018e8-b8f1-44a5-9355-8b79f363569d",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::ThisOr(Box::new(
                        TriggerSubject::another_you_control(
                            zombie().and_not(CardPredicate::token()),
                        ),
                    ))),
                intervening_if: None,
                program: vec![Effect::create_tokens("token.zombie", 1)].into(),
            }],
            ..creature(
                "Headless Rider",
                "{2}{B}",
                &["Zombie"],
                3,
                1,
                "Whenever this creature or another nontoken Zombie you control dies, create a 2/2 black Zombie creature token.",
            )
        },
    )
}

fn undead_butler() -> CardDefinition {
    single_faced(
        "vow.undead_butler",
        "2c9b8582-8887-4652-82e2-f9b11ee21545",
        PrintedCharacteristics {
            abilities: vec![
                Ability::enters(vec![Effect::MillCards {
                    count: EffectValue::Fixed(3),
                    target: None,
                    player: None,
                }]),
                // Exiled before its reflexive trigger targets, it can't
                // return itself.
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::This),
                    intervening_if: None,
                    program: vec![Effect::OptionalPayment {
                        cost: PaymentCost::Mana(ManaCost::default()),
                        if_paid: vec![
                            Effect::move_to(ObjectSelector::This, ZoneType::Exile),
                            Effect::if_you_do(vec![Effect::WhenYouDo {
                                x: None,
                                program: vec![Effect::return_to_hand(ObjectSelector::Target(
                                    TargetSpec::graveyard_card_you_own(CardPredicate::creature()),
                                ))].into(),
                            }]),
                        ],
                        if_declined: Vec::new(),
                    }].into(),
                },
            ],
            ..creature(
                "Undead Butler",
                "{1}{B}",
                &["Zombie"],
                1,
                2,
                "When this creature enters, mill three cards. (Put the top three cards of your library into your graveyard.)\nWhen this creature dies, you may exile it. When you do, return target creature card from your graveyard to your hand.",
            )
        },
    )
}

fn unhallowed_phalanx() -> CardDefinition {
    single_faced(
        "vow.unhallowed_phalanx",
        "d5ec541b-1799-4c0e-a3fb-c008cf2eb911",
        PrintedCharacteristics {
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            ..creature(
                "Unhallowed Phalanx",
                "{4}{B}",
                &["Zombie", "Soldier"],
                1,
                13,
                "This creature enters tapped.",
            )
        },
    )
}

fn wedding_security() -> CardDefinition {
    single_faced(
        "vow.wedding_security",
        "1ddfdd10-2a99-4376-abee-f868b0d5e7c1",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![
                    Effect::may_sacrifice(blood_token(), false),
                    Effect::if_you_do(vec![
                        Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                        Effect::draw_cards(EffectValue::Fixed(1)),
                    ]),
                ].into(),
            }],
            ..creature(
                "Wedding Security",
                "{3}{B}{B}",
                &["Vampire", "Soldier"],
                4,
                4,
                "Whenever this creature attacks, you may sacrifice a Blood token. If you do, put a +1/+1 counter on this creature and draw a card.",
            )
        },
    )
}

fn dormant_grove() -> CardDefinition {
    let yours = TargetSpec::creature_you_control();
    CardDefinition {
        key: "vow.dormant_grove",
        scryfall_id: "e7d3012e-1798-4f72-8d9a-b2d16f817502",
        printed: PrintedCharacteristics {
            name: "Dormant Grove".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(yours.clone()),
                    effects: vec![
                        Effect::put_counters(
                            ObjectSelector::Target(yours),
                            CounterKind::PlusOnePlusOne,
                            1,
                        ),
                        Effect::If {
                            condition: Condition::target_matches(CardPredicate {
                                min_toughness: Some(6),
                                ..Default::default()
                            }),
                            then: vec![Effect::transform_this()],
                            otherwise: Vec::new(),
                        },
                    ],
                }].into(),
            }],
            text_box: "At the beginning of combat on your turn, put a +1/+1 counter on target creature you control. Then if that creature has toughness 6 or greater, transform this enchantment.".into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            statics: vec![StaticAbility::Continuous(StaticContinuous {
                scope: StaticScope::other_you_control(CardPredicate::creature()),
                condition: None,
                characteristic_defining: false,
                modifications: vec![Modification::AddKeywords(Keywords::of(&[
                    Keyword::Vigilance,
                ]))],
            })],
            ..back_face(
                "Gnarled Grovestrider",
                &[Color::Green],
                &["Treefolk"],
                3,
                6,
                "Vigilance\nOther creatures you control have vigilance.",
            )
        })),
    }
}

fn hamlet_vanguard() -> CardDefinition {
    single_faced(
        "vow.hamlet_vanguard",
        "f31e108b-8cb5-4f30-b68b-274aa7ac2a81",
        PrintedCharacteristics {
            statics: vec![StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse("{2}")))],
            // Counted as it enters, before it is on the battlefield, so
            // "other" needs no exception (CR 614.1c).
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                tapped_if: None,
                on: EntryScope::This,
                kind: CounterKind::PlusOnePlusOne,
                count: ObjectSelector::each_you_control(
                    CardPredicate::subtype("Human").and_not(CardPredicate::token()),
                ).count().times(2),
                condition: None,
            }],
            ..creature(
                "Hamlet Vanguard",
                "{2}{G}",
                &["Human", "Warrior"],
                1,
                1,
                "Ward {2} (Whenever this creature becomes the target of a spell or ability an opponent controls, counter it unless that player pays {2}.)\nThis creature enters with two +1/+1 counters on it for each other nontoken Human you control.",
            )
        },
    )
}

fn laid_to_rest() -> CardDefinition {
    CardDefinition {
        key: "vow.laid_to_rest",
        scryfall_id: "141f7948-3140-40f2-95dd-ab6c79f2a821",
        printed: PrintedCharacteristics {
            name: "Laid to Rest".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::you_control(CardPredicate::subtype("Human"))),
                    intervening_if: None,
                    program: vec![Effect::draw_cards(EffectValue::Fixed(1))].into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::you_control(creature_with_plus_one_counter())),
                    intervening_if: None,
                    program: vec![Effect::gain_life(2)].into(),
                },
            ],
            text_box: "Whenever a Human you control dies, draw a card.\nWhenever a creature you control with a +1/+1 counter on it dies, you gain 2 life.".into(),
            ..Default::default()
        },
        back_face: None,
    }
}

fn moldgraf_millipede() -> CardDefinition {
    single_faced(
        "vow.moldgraf_millipede",
        "5252ea27-63d1-4b80-beae-8e016373d004",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![
                Effect::MillCards {
                    count: EffectValue::Fixed(3),
                    target: None,
                    player: None,
                },
                Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    ObjectSelector::graveyard(Actor::You, CardPredicate::creature()).count(),
                ),
            ])],
            ..creature(
                "Moldgraf Millipede",
                "{4}{G}",
                &["Insect", "Horror"],
                2,
                2,
                "When this creature enters, mill three cards, then put a +1/+1 counter on this creature for each creature card in your graveyard. (To mill three cards, put the top three cards of your library into your graveyard.)",
            )
        },
    )
}

fn sawblade_slinger() -> CardDefinition {
    let their_zombie = TargetSpec::permanent_opponent_controls(CardPredicate {
        subtype: Some("Zombie".into()),
        ..CardPredicate::creature()
    });
    single_faced(
        "vow.sawblade_slinger",
        "225773f9-1843-4ee0-8564-8e4a5dfef775",
        PrintedCharacteristics {
            abilities: vec![Ability::enters(TriggerProgram::Modes(Modes {
                min: 0,
                up_to: Some(1.into()),
                unchosen: false,
                unchosen_this_turn: false,
                allow_repeat: false,
                when_kicked: None,
                costs: Vec::new(),
                modes: vec![
                    vec![Effect::destroy(ObjectSelector::Target(
                        TargetSpec::permanent_opponent_controls(CardPredicate {
                                card_type: Some(CardType::Artifact),
                                ..Default::default()
                            }),
                    ))],
                    vec![Effect::Fight {
                        first: ObjectSelector::This,
                        second: ObjectSelector::Target(their_zombie),
                    }],
                ],
            }))],
            ..creature(
                "Sawblade Slinger",
                "{3}{G}",
                &["Human", "Archer"],
                4,
                3,
                "When this creature enters, choose up to one —\n• Destroy target artifact an opponent controls.\n• This creature fights target Zombie an opponent controls.",
            )
        },
    )
}

// Disturb ------------------------------------------------------------------

/// Add disturb and its printed reminder to an otherwise complete front face.
fn disturb(cost: &str, mut front: PrintedCharacteristics) -> PrintedCharacteristics {
    front
        .statics
        .push(StaticAbility::disturb(ManaCost::parse(cost)));
    let separator = if front.text_box.is_empty() { "" } else { "\n" };
    front.text_box = format!(
        "{}{separator}Disturb {cost} (You may cast this card from your graveyard transformed for its disturb cost.)",
        front.text_box
    ).into();
    front
}

/// The back face of a disturb card (CR 702.146): an Aura with a color
/// indicator and an exile replacement when it would go to a graveyard.
fn disturbed_aura(
    name: &str,
    colors: &[Color],
    enchant: TargetSpec,
    statics: Vec<StaticAbility>,
    abilities: Vec<Ability>,
    rules: &str,
) -> PrintedCharacteristics {
    let mut aura = back_aura(name, colors, enchant, statics, abilities, rules);
    aura.replacement_effects = vec![ReplacementEffect::GraveyardInstead {
        what: GraveyardMover::This,
        to: Redirect::Exile,
    }];
    aura.text_box = format!(
        "{}\nIf {name} would be put into a graveyard from anywhere, exile it instead.",
        aura.text_box
    )
    .into();
    aura
}

/// The Aura back face of a transforming card: "Enchant creature" or, for a
/// Curse, "Enchant player" (CR 303.4, 702.5d), with a color indicator.
fn back_aura(
    name: &str,
    colors: &[Color],
    enchant: TargetSpec,
    statics: Vec<StaticAbility>,
    abilities: Vec<Ability>,
    rules: &str,
) -> PrintedCharacteristics {
    let curse = enchant.accepts_players();
    let enchant_line = if curse {
        "Enchant player"
    } else {
        "Enchant creature"
    };
    let mut face = aura(name, enchant, &format!("{enchant_line}\n{rules}"));
    if curse {
        face.subtypes.push("Curse".into());
    }
    PrintedCharacteristics {
        color_override: Some(colors.iter().copied().collect()),
        statics,
        abilities,
        ..face
    }
}

/// An Aura enchanting what `enchant` names (CR 303.4a); its mana cost or
/// color indicator, abilities and full printed text are the caller's.
fn aura(name: &str, enchant: TargetSpec, text_box: &str) -> PrintedCharacteristics {
    PrintedCharacteristics {
        name: name.into(),
        types: CardTypes::new([CardType::Enchantment]),
        subtypes: vec!["Aura".into()],
        spell_effects: vec![Effect::enchant(enchant)],
        text_box: text_box.into(),
        ..Default::default()
    }
}

/// "Enchanted creature [gets/has] ...": one continuous effect on the
/// enchanted creature.
fn enchanted(modifications: Vec<Modification<EffectValue>>) -> Vec<StaticAbility> {
    vec![StaticAbility::continuous(
        StaticScope::Attached,
        None,
        modifications,
    )]
}

/// "Whenever this creature attacks, tap target creature defending player
/// controls." In a two-player game the defending player is the attacking
/// creature's controller's opponent (CR 506.2).
fn attacks_tap_defender() -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
        intervening_if: None,
        program: vec![Effect::TargetClause {
            requirement: TargetRequirement::one(TargetSpec::creature_opponent_controls()),
            effects: vec![Effect::tap(ObjectSelector::Target(
                TargetSpec::creature_opponent_controls(),
            ))],
        }]
        .into(),
    }
}

fn distracting_geist() -> CardDefinition {
    let trigger = "Whenever this creature attacks, tap target creature defending player controls.";
    CardDefinition {
        key: "vow.distracting_geist",
        scryfall_id: "a7fc0939-6286-44de-a727-c83bfd3fa752",
        printed: disturb(
            "{4}{W}",
            PrintedCharacteristics {
                abilities: vec![attacks_tap_defender()],
                ..creature("Distracting Geist", "{2}{W}", &["Spirit"], 2, 1, trigger)
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Clever Distraction",
            &[Color::White],
            TargetSpec::creature(),
            enchanted(vec![Modification::GrantTriggered(Box::new(
                attacks_tap_defender(),
            ))]),
            vec![],
            &format!("Enchanted creature has \"{trigger}\""),
        ))),
        ..Default::default()
    }
}

fn drogskol_infantry() -> CardDefinition {
    CardDefinition {
        key: "vow.drogskol_infantry",
        scryfall_id: "f88e269e-ff3d-4775-8520-5b7a6dddf23d",
        printed: disturb(
            "{3}{W}",
            creature(
                "Drogskol Infantry",
                "{1}{W}",
                &["Spirit", "Soldier"],
                2,
                2,
                "",
            ),
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Drogskol Armaments",
            &[Color::White],
            TargetSpec::creature(),
            enchanted(vec![Modification::pump(2, 2)]),
            vec![],
            "Enchanted creature gets +2/+2.",
        ))),
        ..Default::default()
    }
}

fn kindly_ancestor() -> CardDefinition {
    CardDefinition {
        key: "vow.kindly_ancestor",
        scryfall_id: "25193485-7f41-4b05-9a69-4c112679f97c",
        printed: disturb(
            "{1}{W}",
            PrintedCharacteristics {
                keywords: Keywords::of(&[Keyword::Lifelink]),
                ..creature("Kindly Ancestor", "{2}{W}", &["Spirit"], 2, 3, "Lifelink")
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Ancestor's Embrace",
            &[Color::White],
            TargetSpec::creature(),
            enchanted(vec![Modification::AddKeywords(Keywords::of(&[
                Keyword::Lifelink,
            ]))]),
            vec![],
            "Enchanted creature has lifelink.",
        ))),
        ..Default::default()
    }
}

fn twinblade_geist() -> CardDefinition {
    CardDefinition {
        key: "vow.twinblade_geist",
        scryfall_id: "f1deb24b-3d8f-4251-a901-85eeb891f26f",
        printed: disturb(
            "{2}{W}",
            PrintedCharacteristics {
                keywords: Keywords::of(&[Keyword::DoubleStrike]),
                ..creature(
                    "Twinblade Geist",
                    "{1}{W}",
                    &["Spirit", "Warrior"],
                    1,
                    1,
                    "Double strike",
                )
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Twinblade Invocation",
            &[Color::White],
            TargetSpec::creature(),
            enchanted(vec![Modification::AddKeywords(Keywords::of(&[
                Keyword::DoubleStrike,
            ]))]),
            vec![],
            "Enchanted creature has double strike.",
        ))),
        ..Default::default()
    }
}

fn binding_geist() -> CardDefinition {
    let text_box = "Whenever this creature attacks, target creature an opponent controls gets -2/-0 until end of turn.";
    let target = || ObjectSelector::Target(TargetSpec::creature_opponent_controls());
    CardDefinition {
        key: "vow.binding_geist",
        scryfall_id: "730e4629-dc54-415d-9493-88885788ca19",
        printed: disturb(
            "{1}{U}",
            PrintedCharacteristics {
                abilities: vec![Ability::Triggered {
                    condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                    intervening_if: None,
                    program: vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(
                            TargetSpec::creature_opponent_controls(),
                        ),
                        effects: vec![Effect::until_end_of_turn(
                            target(),
                            Modification::pump(-2, 0),
                        )],
                    }]
                    .into(),
                }],
                ..creature("Binding Geist", "{2}{U}", &["Spirit"], 3, 1, text_box)
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Spectral Binding",
            &[Color::Blue],
            TargetSpec::creature(),
            enchanted(vec![Modification::pump(-2, 0)]),
            vec![],
            "Enchanted creature gets -2/-0.",
        ))),
        ..Default::default()
    }
}

fn lantern_bearer() -> CardDefinition {
    CardDefinition {
        key: "vow.lantern_bearer",
        scryfall_id: "a4d3652a-6774-4b16-aa8b-cb11d72ec7aa",
        printed: disturb(
            "{2}{U}",
            PrintedCharacteristics {
                keywords: Keywords::of(&[Keyword::Flying]),
                ..creature("Lantern Bearer", "{U}", &["Spirit"], 1, 1, "Flying")
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Lanterns' Lift",
            &[Color::Blue],
            TargetSpec::creature(),
            enchanted(vec![
                Modification::pump(1, 1),
                Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
            ]),
            vec![],
            "Enchanted creature gets +1/+1 and has flying.",
        ))),
        ..Default::default()
    }
}

fn mirrorhall_mimic() -> CardDefinition {
    let text_box = "You may have this creature enter as a copy of any creature on the battlefield, except it's a Spirit in addition to its other types.";
    CardDefinition {
        key: "vow.mirrorhall_mimic",
        scryfall_id: "823ad188-bd56-476d-9853-bed90bfad582",
        printed: disturb("{3}{U}{U}", PrintedCharacteristics {
                replacement_effects: vec![ReplacementEffect::EntersAsCopy {
                    on: EntryCopyScope::This(ObjectClause::creature()),
                    exceptions: vec![CopyException::AddSubtypes(vec!["Spirit".into()])],
                    additional_counters: None,
                    then: Vec::new(),
                }],
                ..creature("Mirrorhall Mimic", "{3}{U}", &["Spirit"], 0, 0, text_box)
            }),
        back_face: Some(Box::new(disturbed_aura(
            "Ghastly Mimicry",
            &[Color::Blue],
            TargetSpec::creature(),
            vec![],
            vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                program: vec![Effect::CreateTokenCopy {
                    count: EffectValue::Fixed(1),
                    of: ObjectSelector::Attached,
                    exceptions: vec![CopyException::AddSubtypes(vec!["Spirit".into()])],
                    tapped: false,
                    tapped_and_attacking: false,
                }].into(),
            }],
            "At the beginning of your upkeep, create a token that's a copy of enchanted creature, except it's a Spirit in addition to its other types.",
        ))),
        ..Default::default()
    }
}

/// "Whenever this creature deals combat damage to a player, draw a card."
fn combat_damage_draws() -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::DealsCombatDamage {
            subject: TriggerSubject::This,
            to: Some(Actor::AnyPlayer),
            per: Per::Object,
        },
        intervening_if: None,
        program: vec![Effect::draw_cards(EffectValue::Fixed(1))].into(),
    }
}

fn mischievous_catgeist() -> CardDefinition {
    let trigger = "Whenever this creature deals combat damage to a player, draw a card.";
    CardDefinition {
        key: "vow.mischievous_catgeist",
        scryfall_id: "a3ff628a-ef8e-45c4-84e7-a33ec28f025a",
        printed: disturb(
            "{2}{U}",
            PrintedCharacteristics {
                abilities: vec![combat_damage_draws()],
                ..creature(
                    "Mischievous Catgeist",
                    "{1}{U}",
                    &["Cat", "Spirit"],
                    1,
                    1,
                    trigger,
                )
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Catlike Curiosity",
            &[Color::Blue],
            TargetSpec::creature(),
            enchanted(vec![Modification::GrantTriggered(Box::new(
                combat_damage_draws(),
            ))]),
            vec![],
            &format!("Enchanted creature has \"{trigger}\""),
        ))),
        ..Default::default()
    }
}

/// "Sacrifice [what] at end of combat": a delayed trigger at the beginning
/// of this turn's end of combat step (CR 511.2) for the remembered object.
fn sacrifice_at_end_of_combat(remember: ObjectSelector) -> Effect {
    Effect::CreateDelayedTrigger {
        intervening_if: None,
        x: None,
        remember: Some(remember),
        event: DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
            TurnStep::EndOfCombat,
            Actor::AnyPlayer,
        ))),
        frequency: DelayedFrequency::Once,
        expiry: DelayedExpiry::ThisTurn,
        program: vec![Effect::Sacrifice {
            who: PlayerSelector::You,
            what: ObjectSelector::Remembered,
            optional: false,
            exploit: false,
        }]
        .into(),
    }
}

fn dorothea_vengeful_victim() -> CardDefinition {
    let text_box = "Flying\nWhen Dorothea attacks or blocks, sacrifice it at end of combat.";
    let retribution = Ability::Triggered {
        condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
        intervening_if: None,
        program: vec![
            Effect::CreateToken {
                token: "token.spirit_4_4_w_flying".into(),
                count: EffectValue::Fixed(1),
                tapped_and_attacking: true,
                tapped: false,
                base_pt: None,
            },
            sacrifice_at_end_of_combat(ObjectSelector::CreatedThisWay),
        ]
        .into(),
    };
    CardDefinition {
        key: "vow.dorothea_vengeful_victim",
        scryfall_id: "8c927707-abb5-4a9d-ac53-25df182d6e9b",
        printed: disturb(
            "{1}{W}{U}",
            PrintedCharacteristics {
                supertypes: vec!["Legendary".into()],
                keywords: Keywords::of(&[Keyword::Flying]),
                abilities: vec![Ability::Triggered {
                    condition: TriggerCondition::AnyOf(vec![
                        TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                        TriggerCondition::Blocks {
                            subject: TriggerSubject::This,
                            attacker: None,
                        },
                    ]),
                    intervening_if: None,
                    program: vec![sacrifice_at_end_of_combat(ObjectSelector::This)].into(),
                }],
                ..creature(
                    "Dorothea, Vengeful Victim",
                    "{W}{U}",
                    &["Spirit"],
                    4,
                    4,
                    text_box,
                )
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Dorothea's Retribution",
            &[Color::White, Color::Blue],
            TargetSpec::creature(),
            enchanted(vec![Modification::GrantTriggered(Box::new(retribution))]),
            vec![],
            "Enchanted creature has \"Whenever this creature attacks, create a 4/4 white Spirit creature token with flying that's tapped and attacking. Sacrifice that token at end of combat.\"",
        ))),
        ..Default::default()
    }
}

/// "The number of permanents you control that are Spirits and/or
/// enchantments": a Spirit enchantment counts once.
fn spirits_and_enchantments_you_control() -> EffectValue {
    ObjectSelector::each_you_control(CardPredicate {
        any_of: vec![
            CardPredicate::subtype("Spirit"),
            CardPredicate::card_type(CardType::Enchantment),
        ],
        ..Default::default()
    })
    .count()
}

fn katilda_dawnhart_martyr() -> CardDefinition {
    let text_box = "Flying, lifelink, protection from Vampires\nKatilda's power and toughness are each equal to the number of permanents you control that are Spirits and/or enchantments.";
    let count = spirits_and_enchantments_you_control();
    let protection = || StaticAbility::Protection(SourceQuality::subtype("Vampire"));
    CardDefinition {
        key: "vow.katilda_dawnhart_martyr",
        scryfall_id: "0ef240aa-2a88-4ec4-888a-918466372adb",
        printed: disturb(
            "{3}{W}{W}",
            PrintedCharacteristics {
                supertypes: vec!["Legendary".into()],
                power: None,
                toughness: None,
                keywords: Keywords::of(&[Keyword::Flying, Keyword::Lifelink]),
                statics: vec![
                    protection(),
                    StaticAbility::cda(vec![Modification::SetBasePt {
                        power: Some(count.clone()),
                        toughness: Some(count.clone()),
                    }]),
                ],
                ..creature(
                    "Katilda, Dawnhart Martyr",
                    "{1}{W}{W}",
                    &["Spirit", "Warlock"],
                    0,
                    0,
                    text_box,
                )
            },
        ),
        back_face: Some(Box::new(PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            ..disturbed_aura(
                "Katilda's Rising Dawn",
                &[Color::White],
                TargetSpec::creature(),
                enchanted(vec![
                    Modification::AddKeywords(Keywords::of(&[Keyword::Flying, Keyword::Lifelink])),
                    Modification::GrantStatic(Box::new(protection())),
                    Modification::ModifyPt {
                        power: count.clone(),
                        toughness: count,
                    },
                ]),
                vec![],
                "Enchanted creature has flying, lifelink, and protection from Vampires, and it gets +X/+X, where X is the number of permanents you control that are Spirits and/or enchantments.",
            )
        })),
        ..Default::default()
    }
}

/// "[Whenever subject] becomes the target of an Aura spell, create a 1/1
/// white Spirit creature token with flying", also on entering.
fn spirit_on_enter_or_aura_target(subject: TriggerSubject) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::AnyOf(vec![
            TriggerCondition::EntersTheBattlefield {
                subject: TriggerSubject::This,
                per: managym_state::ability::Per::Object,
            },
            TriggerCondition::BecomesTargeted {
                subject,
                by: Actor::AnyPlayer,
                spell: Some(CardPredicate::subtype("Aura")),
                players: false,
                abilities_only: false,
            },
        ]),
        intervening_if: None,
        program: vec![Effect::create_tokens("token.flying_spirit", 1)].into(),
    }
}

fn brine_comber() -> CardDefinition {
    let text_box = "Whenever this creature enters or becomes the target of an Aura spell, create a 1/1 white Spirit creature token with flying.";
    CardDefinition {
        key: "vow.brine_comber",
        scryfall_id: "8d233bc5-8a08-4d38-abd4-21a112141afd",
        printed: disturb("{W}{U}", PrintedCharacteristics {
                abilities: vec![spirit_on_enter_or_aura_target(TriggerSubject::This)],
                ..creature("Brine Comber", "{1}{W}{U}", &["Spirit"], 1, 1, text_box)
            }),
        // Unlike the other disturbed Auras, its Oracle exile line reads "this
        // Aura" rather than its name.
        back_face: Some(Box::new(PrintedCharacteristics {
            text_box: "Enchant creature\nWhenever this Aura enters or enchanted creature becomes the target of an Aura spell, create a 1/1 white Spirit creature token with flying.\nIf this Aura would be put into a graveyard from anywhere, exile it instead.".into(),
            ..disturbed_aura(
                "Brinebound Gift",
                &[Color::White, Color::Blue],
                TargetSpec::creature(),
                vec![],
                vec![spirit_on_enter_or_aura_target(TriggerSubject::Attached)],
                "Whenever this Aura enters or enchanted creature becomes the target of an Aura spell, create a 1/1 white Spirit creature token with flying.",
            )
        })),
        ..Default::default()
    }
}

fn stormchaser_drake() -> CardDefinition {
    CardDefinition {
        key: "vow.stormchaser_drake",
        scryfall_id: "3dd5c860-9d27-40d9-af38-aaf40bd52423",
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::BecomesTargeted {
                    subject: TriggerSubject::This,
                    by: Actor::You,
                    spell: Some(CardPredicate::default()),
                    players: false,
                    abilities_only: false,
                },
                intervening_if: None,
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            ..creature(
                "Stormchaser Drake",
                "{1}{U}",
                &["Drake"],
                2,
                1,
                "Flying\nWhenever this creature becomes the target of a spell you control, draw a card.",
            )
        },
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Enchant player Curses and omen counters
// ---------------------------------------------------------------------------

fn faithbound_judge() -> CardDefinition {
    let judgment = || {
        Condition::at_least(
            ObjectSelector::This.property(
                ObjectProperty::Counters(CounterKind::Judgment),
                Aggregate::Sum,
            ),
            3,
        )
    };
    let text_box = "Defender, flying, vigilance\nAt the beginning of your upkeep, if this creature has two or fewer judgment counters on it, put a judgment counter on it.\nAs long as this creature has three or more judgment counters on it, it can attack as though it didn't have defender.";
    let sinners_judgment = disturbed_aura(
            "Sinner's Judgment",
            &[Color::White],
            TargetSpec::player(),
        vec![],
        vec![Ability::Triggered {
            condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
            intervening_if: None,
            program: vec![
                Effect::put_counters(ObjectSelector::This, CounterKind::Judgment, 1),
                Effect::If {
                    condition: judgment(),
                    then: vec![Effect::ForPlayer {
                        player: PlayerSelector::EnchantedPlayer,
                        effects: vec![Effect::LoseGame],
                    }],
                    otherwise: vec![],
                },
            ].into(),
        }],
        "At the beginning of your upkeep, put a judgment counter on this Aura. Then if there are three or more judgment counters on it, enchanted player loses the game.",
    );
    CardDefinition {
        key: "vow.faithbound_judge",
        scryfall_id: "db791fb6-b0ff-4ded-bd3d-9447cf398312",
        printed: disturb(
            "{5}{W}{W}",
            PrintedCharacteristics {
                keywords: Keywords::of(&[Keyword::Defender, Keyword::Flying, Keyword::Vigilance]),
                abilities: vec![Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                    intervening_if: Some(Condition::not(judgment())),
                    program: vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::Judgment,
                        1,
                    )]
                    .into(),
                }],
                statics: vec![StaticAbility::CombatRule {
                    scope: StaticScope::This,
                    rule: CombatRule::AttacksDespiteDefender,
                    condition: Some(judgment()),
                }],
                ..creature(
                    "Faithbound Judge",
                    "{1}{W}{W}",
                    &["Spirit", "Soldier"],
                    4,
                    4,
                    text_box,
                )
            },
        ),
        back_face: Some(Box::new(sinners_judgment)),
        ..Default::default()
    }
}

fn radiant_grace() -> CardDefinition {
    let text_box = "Enchant creature\nEnchanted creature gets +1/+0 and has vigilance.\nWhen enchanted creature dies, return this card to the battlefield transformed under your control attached to target opponent.";
    CardDefinition {
        key: "vow.radiant_grace",
        scryfall_id: "4a708243-42a1-4fa7-8b0b-9d5163da84bb",
        printed: PrintedCharacteristics {
            mana_cost: Some(ManaCost::parse("{W}")),
            statics: enchanted(vec![
                Modification::pump(1, 0),
                Modification::AddKeywords(Keywords::of(&[Keyword::Vigilance])),
            ]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::Attached),
                intervening_if: None,
                program: vec![Effect::Move {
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
                    attach_to: Some(AttachHost::Player(PlayerSelector::Target(Box::new(
                        TargetSpec::opponent(),
                    )))),
                }]
                .into(),
            }],
            ..aura("Radiant Grace", TargetSpec::creature(), text_box)
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            replacement_effects: vec![ReplacementEffect::EntersTapped {
                on: EntryScope::enchanted_player(CardPredicate::creature()),
            }],
            ..back_aura(
                "Radiant Restraints",
                &[Color::White],
                TargetSpec::player(),
                vec![],
                vec![],
                "Creatures enchanted player controls enter tapped.",
            )
        })),
        ..Default::default()
    }
}

fn curse_of_hospitality() -> CardDefinition {
    let text_box = "Enchant player\nCreatures attacking enchanted player have trample.\nWhenever a creature deals combat damage to enchanted player, that player exiles the top card of their library. Until end of turn, that creature's controller may play that card and they may spend mana as though it were mana of any color to cast that spell.";
    let mut face = aura("Curse of Hospitality", TargetSpec::player(), text_box);
    face.subtypes.push("Curse".into());
    single_faced(
        "vow.curse_of_hospitality",
        "45bcb839-4cff-4349-9892-0c76ae81929c",
        PrintedCharacteristics {
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            statics: vec![StaticAbility::continuous(
                StaticScope::AttackingEnchantedPlayer,
                None,
                vec![Modification::AddKeywords(Keywords::of(&[Keyword::Trample]))],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::DealsDamage {
                    kind: DamageKind::Combat,
                    source: TriggerSubject::any(CardPredicate::creature()),
                    to: DamageRecipientFilter::EnchantedPlayer,
                    per: managym_state::ability::Per::Object,
                    min_amount: None,
                },
                intervening_if: None,
                program: vec![
                    Effect::ForPlayer {
                        player: PlayerSelector::TriggeringPlayer,
                        effects: vec![Effect::exile(ObjectSelector::LibraryTop(Box::new(
                            EffectValue::Fixed(1),
                        )))],
                    },
                    Effect::ForPlayer {
                        player: PlayerSelector::TriggeringController,
                        effects: vec![Effect::GrantPlay {
                            what: ObjectSelector::Moved,
                            until: PlayDuration::ThisTurn,
                            terms: Box::new(PlayTerms {
                                play_lands: true,
                                spending: Some(ManaSpending::AnyColor),
                                ..PlayTerms::default()
                            }),
                        }],
                    },
                ]
                .into(),
            }],
            ..face
        },
    )
}

fn soulcipher_board() -> CardDefinition {
    let text_box = "This artifact enters with three omen counters on it.\n{1}{U}, {T}: Look at the top two cards of your library. Put one of them into your graveyard.\nWhenever a creature card is put into your graveyard from anywhere, remove an omen counter from this artifact. Then if it has no omen counters on it, transform it.";
    CardDefinition {
        key: "vow.soulcipher_board",
        scryfall_id: "3c0fae23-1278-499f-9df7-4a29691726b1",
        printed: PrintedCharacteristics {
            name: "Soulcipher Board".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Artifact]),
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                tapped_if: None,
                on: EntryScope::This,
                condition: None,
                kind: CounterKind::Omen,
                count: 3.into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{U}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::select_cards(
                    ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(2))),
                    CardPredicate::default(),
                    1,
                    EffectValue::Fixed(1),
                    vec![Effect::move_to(ObjectSelector::Selected, ZoneType::Graveyard)],
                    vec![],
                )],
                ..Default::default()
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::PutIntoGraveyard {
                    whose: Actor::You,
                    predicate: CardPredicate::creature(),
                    except_from: None, per: managym_state::ability::Per::Object, },
                intervening_if: None,
                program: vec![
                    Effect::remove_counter(ObjectSelector::This, CounterKind::Omen),
                    Effect::If {
                        condition: Condition::not(Condition::at_least(ObjectSelector::This.property(ObjectProperty::Counters(CounterKind::Omen), Aggregate::Sum), 1)),
                        then: vec![Effect::transform_this()],
                        otherwise: vec![],
                    },
                ].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::BlockRestriction(BlockRestriction::CantBlock(
                CardPredicate::creature().and_not(CardPredicate::keyword(Keyword::Flying)),
            ))],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{U}"),
                effects: vec![Effect::draw_cards(2.into()), Effect::discard()],
                ..Default::default()
            }],
            ..back_face(
                "Cipherbound Spirit",
                &[Color::Blue],
                &["Spirit"],
                3,
                2,
                "Flying\nThis creature can block only creatures with flying.\n{3}{U}: Draw two cards, then discard a card.",
            )
        })),
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Attacking alone, untap-step freezes and graveyard-exile costs
// ---------------------------------------------------------------------------

/// "This creature can't be blocked as long as it's attacking alone"
/// (CR 506.5): asked of the creature that has the ability.
fn unblockable_attacking_alone() -> StaticAbility {
    StaticAbility::Restriction(StaticRestriction {
        scope: StaticScope::This,
        kind: Restriction::CantBeBlocked,
        unless: Some(Condition::not(Condition::SourceAttackingAlone)),
    })
}

fn gutter_skulker() -> CardDefinition {
    CardDefinition {
        key: "vow.gutter_skulker",
        scryfall_id: "ceb84515-7b8f-444d-b6a9-61231621f9b7",
        printed: disturb(
            "{3}{U}",
            PrintedCharacteristics {
                statics: vec![unblockable_attacking_alone()],
                ..creature(
                    "Gutter Skulker",
                    "{3}{U}",
                    &["Spirit"],
                    3,
                    3,
                    "This creature can't be blocked as long as it's attacking alone.",
                )
            },
        ),
        back_face: Some(Box::new(disturbed_aura(
            "Gutter Shortcut",
            &[Color::Blue],
            TargetSpec::creature(),
            enchanted(vec![Modification::GrantStatic(Box::new(
                unblockable_attacking_alone(),
            ))]),
            vec![],
            "Enchanted creature can't be blocked as long as it's attacking alone.",
        ))),
        ..Default::default()
    }
}

fn militia_rallier() -> CardDefinition {
    let text_box =
        "This creature can't attack alone.\nWhenever this creature attacks, untap target creature.";
    CardDefinition {
        key: "vow.militia_rallier",
        scryfall_id: "51b3ff40-3185-4369-985e-17613bb6ad22",
        printed: PrintedCharacteristics {
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                kind: Restriction::CantAttackAlone,
                scope: StaticScope::This,
                unless: None,
            })],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature()),
                    effects: vec![Effect::untap(
                        ObjectSelector::Target(TargetSpec::creature()),
                    )],
                }]
                .into(),
            }],
            ..creature(
                "Militia Rallier",
                "{2}{W}",
                &["Human", "Soldier"],
                3,
                3,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn dreamshackle_geist() -> CardDefinition {
    let text_box = "Flying\nAt the beginning of combat on your turn, choose up to one —\n• Tap target creature.\n• Target creature doesn't untap during its controller's next untap step.";
    CardDefinition {
        key: "vow.dreamshackle_geist",
        scryfall_id: "1b81d90b-708a-48c9-a478-e3b0a3d7e982",
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: TriggerProgram::Modes(Modes {
                    min: 0,
                    up_to: Some(1.into()),
                    unchosen: false,
                    unchosen_this_turn: false,
                    allow_repeat: false,
                    when_kicked: None,
                    costs: Vec::new(),
                    modes: vec![
                        vec![Effect::tap(ObjectSelector::Target(TargetSpec::creature()))],
                        vec![Effect::ApplyContinuous {
                            affected: ObjectSelector::Target(TargetSpec::creature()),
                            modification: Modification::Restriction(Restriction::DoesntUntap),
                            duration: EffectDuration::ControllersNextUntapStep,
                        }],
                    ],
                }),
            }],
            ..creature(
                "Dreamshackle Geist",
                "{1}{U}{U}",
                &["Spirit"],
                3,
                1,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn fleeting_spirit() -> CardDefinition {
    let text_box = "{W}, Exile three cards from your graveyard: This creature gains first strike until end of turn.\nDiscard a card: Exile this creature. Return it to the battlefield under its owner's control at the beginning of the next end step.";
    CardDefinition {
        key: "vow.fleeting_spirit",
        scryfall_id: "db9d80f7-9742-4437-a9f4-6717a678f935",
        printed: PrintedCharacteristics {
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::ExileFromGraveyard {
                        predicate: CardPredicate::default(),
                        count: 3,
                    }],
                    ..gains_until_end_of_turn("{W}", Keyword::FirstStrike)
                },
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::Discard],
                    effects: vec![
                        Effect::exile(ObjectSelector::This),
                        Effect::at_next_end_step(
                            ObjectSelector::Moved,
                            vec![Effect::return_to_owner(
                                ObjectSelector::Remembered,
                                false,
                                None,
                            )],
                        ),
                    ],
                    ..Default::default()
                },
            ],
            ..creature("Fleeting Spirit", "{1}{W}", &["Spirit"], 3, 1, text_box)
        },
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// White and blue Spirits, Auras and enchantments
// ---------------------------------------------------------------------------

/// "if you control a [predicate]" / "you control seven or more
/// [predicate]s".
fn you_control_at_least(count: i32, predicate: CardPredicate) -> Condition {
    Condition::at_least(ObjectSelector::each_you_control(predicate).count(), count)
}

fn enchantment() -> CardPredicate {
    CardPredicate::card_type(CardType::Enchantment)
}

/// "Whenever you cast an enchantment spell, [effects]."
fn on_enchantment_cast(effects: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::casts(Actor::You, enchantment()),
        intervening_if: None,
        program: effects.into(),
    }
}

fn dawnhart_geist() -> CardDefinition {
    CardDefinition {
        key: "vow.dawnhart_geist",
        scryfall_id: "a1d27617-2d3d-44a1-b93f-0694253b6774",
        printed: PrintedCharacteristics {
            abilities: vec![on_enchantment_cast(vec![Effect::gain_life(2)])],
            ..creature(
                "Dawnhart Geist",
                "{1}{W}",
                &["Spirit", "Warlock"],
                1,
                3,
                "Whenever you cast an enchantment spell, you gain 2 life.",
            )
        },
        ..Default::default()
    }
}

fn hallowed_haunting() -> CardDefinition {
    let text_box = "As long as you control seven or more enchantments, creatures you control have flying and vigilance.\nWhenever you cast an enchantment spell, create a white Spirit Cleric creature token with \"This token's power and toughness are each equal to the number of Spirits you control.\"";
    CardDefinition {
        key: "vow.hallowed_haunting",
        scryfall_id: "674c0a50-9c37-4c29-84d8-eb3e34f34d37",
        printed: PrintedCharacteristics {
            name: "Hallowed Haunting".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::you_control(CardPredicate::creature()),
                condition: Some(you_control_at_least(7, enchantment())),
                keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            })],
            abilities: vec![on_enchantment_cast(vec![Effect::create_tokens(
                "token.spirit_cleric",
                1,
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn heron_blessed_geist() -> CardDefinition {
    let text_box = "Flying\n{3}{W}, Exile this card from your graveyard: Create two 1/1 white Spirit creature tokens with flying. Activate only if you control an enchantment and only as a sorcery.";
    CardDefinition {
        key: "vow.heron_blessed_geist",
        scryfall_id: "83bacf4a-4e99-4008-97e4-3a82dddd4e45",
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{3}{W}"),
                costs: vec![PaymentCost::source(How::Exiled)],
                restrictions: ActivationRestrictions {
                    sorcery_timing: true,
                    condition: Some(you_control_at_least(1, enchantment())),
                    ..Default::default()
                },
                effects: vec![Effect::create_tokens("token.flying_spirit", 2)],
                ..Default::default()
            }],
            ..creature("Heron-Blessed Geist", "{4}{W}", &["Spirit"], 3, 3, text_box)
        },
        ..Default::default()
    }
}

fn nebelgast_beguiler() -> CardDefinition {
    CardDefinition {
        key: "vow.nebelgast_beguiler",
        scryfall_id: "04c68dbd-e61b-49a7-aa17-da6b26c9fd29",
        printed: PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{W}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::tap(ObjectSelector::Target(TargetSpec::creature()))],
                ..Default::default()
            }],
            ..creature(
                "Nebelgast Beguiler",
                "{4}{W}",
                &["Spirit"],
                2,
                5,
                "{W}, {T}: Tap target creature.",
            )
        },
        ..Default::default()
    }
}

fn nurturing_presence() -> CardDefinition {
    let text_box = "Enchant creature\nEnchanted creature has \"Whenever a creature you control enters, this creature gets +1/+1 until end of turn.\"\nWhen this Aura enters, create a 1/1 white Spirit creature token with flying.";
    let grows = Ability::when_enters(
        TriggerSubject::you_control(CardPredicate::creature()),
        vec![Effect::until_end_of_turn(
            ObjectSelector::This,
            Modification::pump(1, 1),
        )],
    );
    CardDefinition {
        key: "vow.nurturing_presence",
        scryfall_id: "35e109ea-8b86-4432-b15e-5a6201caf2aa",
        printed: PrintedCharacteristics {
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            statics: enchanted(vec![Modification::GrantTriggered(Box::new(grows))]),
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.flying_spirit",
                1,
            )])],
            ..aura("Nurturing Presence", TargetSpec::creature(), text_box)
        },
        ..Default::default()
    }
}

fn sigardas_imprisonment() -> CardDefinition {
    let text_box = "Enchant creature\nEnchanted creature can't attack or block.\n{4}{W}: Exile enchanted creature. Create a Blood token. (It's an artifact with \"{1}, {T}, Discard a card, Sacrifice this token: Draw a card.\")";
    CardDefinition {
        key: "vow.sigardas_imprisonment",
        scryfall_id: "118995a6-8471-47ac-9404-700ce7fc46f6",
        printed: PrintedCharacteristics {
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                kind: Restriction::CantAttackOrBlock,
                scope: StaticScope::Attached,
                unless: None,
            })],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}{W}"),
                effects: vec![
                    Effect::exile(ObjectSelector::Attached),
                    Effect::create_tokens("token.blood", 1),
                ],
                ..Default::default()
            }],
            ..aura("Sigarda's Imprisonment", TargetSpec::creature(), text_box)
        },
        ..Default::default()
    }
}

fn supernatural_rescue() -> CardDefinition {
    let text_box = "This spell has flash as long as you control a Spirit.\nWhen you cast this spell, tap up to two target creatures you don't control.\nEnchant creature you control\nEnchanted creature gets +1/+2.";
    CardDefinition {
        key: "vow.supernatural_rescue",
        scryfall_id: "960ca69c-916d-4af3-82a4-5f6fb614d6a4",
        printed: PrintedCharacteristics {
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            statics: vec![
                StaticAbility::FlashIf(you_control_at_least(1, CardPredicate::subtype("Spirit"))),
                StaticAbility::continuous(
                    StaticScope::Attached,
                    None,
                    vec![Modification::pump(1, 2)],
                ),
            ],
            // In a two-player game "creatures you don't control" are the
            // opponent's.
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::YouCastThis,
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(
                        2,
                        TargetSpec::creature_opponent_controls(),
                    ),
                    effects: vec![Effect::tap(ObjectSelector::Targets(
                        TargetSpec::creature_opponent_controls(),
                    ))],
                }]
                .into(),
            }],
            ..aura(
                "Supernatural Rescue",
                TargetSpec::creature_you_control(),
                text_box,
            )
        },
        ..Default::default()
    }
}

/// "As long as this creature has `count` or more +1/+1 counters on it, it
/// has [keywords]."
fn keywords_at_counters(count: i32, keywords: &[Keyword]) -> StaticAbility {
    StaticAbility::KeywordGrant(StaticKeywordGrant {
        scope: StaticScope::This,
        condition: Some(Condition::at_least(
            ObjectSelector::This.property(
                ObjectProperty::Counters(CounterKind::PlusOnePlusOne),
                Aggregate::Sum,
            ),
            count,
        )),
        keywords: Keywords::of(keywords),
    })
}

fn voice_of_the_blessed() -> CardDefinition {
    let text_box = "Whenever you gain life, put a +1/+1 counter on this creature.\nAs long as this creature has four or more +1/+1 counters on it, it has flying and vigilance.\nAs long as this creature has ten or more +1/+1 counters on it, it has indestructible.";
    CardDefinition {
        key: "vow.voice_of_the_blessed",
        scryfall_id: "a16c0871-3f40-4d5a-9d21-e7f944b64a65",
        printed: PrintedCharacteristics {
            abilities: vec![Ability::when_you_gain_life(Effect::put_counters(
                ObjectSelector::This,
                CounterKind::PlusOnePlusOne,
                1,
            ))],
            statics: vec![
                keywords_at_counters(4, &[Keyword::Flying, Keyword::Vigilance]),
                keywords_at_counters(10, &[Keyword::Indestructible]),
            ],
            ..creature(
                "Voice of the Blessed",
                "{W}{W}",
                &["Spirit", "Cleric"],
                2,
                2,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn cradle_of_safety() -> CardDefinition {
    let text_box = "Flash\nEnchant creature you control\nWhen this Aura enters, enchanted creature gains hexproof until end of turn. (It can't be the target of spells or abilities your opponents control.)\nEnchanted creature gets +1/+1.";
    CardDefinition {
        key: "vow.cradle_of_safety",
        scryfall_id: "42cbad81-152a-435f-9289-f4b6483a059b",
        printed: PrintedCharacteristics {
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::enters(vec![Effect::until_end_of_turn(
                ObjectSelector::Attached,
                Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
            )])],
            statics: enchanted(vec![Modification::pump(1, 1)]),
            ..aura(
                "Cradle of Safety",
                TargetSpec::creature_you_control(),
                text_box,
            )
        },
        ..Default::default()
    }
}

fn fear_of_death() -> CardDefinition {
    let text_box = "Enchant creature\nWhen this Aura enters, mill two cards. (Put the top two cards of your library into your graveyard.)\nEnchanted creature gets -X/-0, where X is the number of cards in your graveyard.";
    CardDefinition {
        key: "vow.fear_of_death",
        scryfall_id: "b81704d2-d555-4894-b36c-6b65d1ebe681",
        printed: PrintedCharacteristics {
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            abilities: vec![Ability::enters(vec![Effect::MillCards {
                count: 2.into(),
                target: None,
                player: None,
            }])],
            statics: enchanted(vec![Modification::ModifyPt {
                power: ObjectSelector::graveyard(Actor::You, CardPredicate::default())
                    .count()
                    .negated(),
                toughness: 0.into(),
            }]),
            ..aura("Fear of Death", TargetSpec::creature(), text_box)
        },
        ..Default::default()
    }
}

fn geistlight_snare() -> CardDefinition {
    let text_box = "This spell costs {1} less to cast if you control a Spirit. It also costs {1} less to cast if you control an enchantment.\nCounter target spell unless its controller pays {3}.";
    let costs_one_less = |predicate| {
        CostModification::reduce(CostSubject::This, 1)
            .when(you_control_at_least(1, predicate))
            .into()
    };
    CardDefinition {
        key: "vow.geistlight_snare",
        scryfall_id: "7302b5da-cac5-4ce7-ad38-2ff4e410891b",
        printed: PrintedCharacteristics {
            name: "Geistlight Snare".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Instant]),
            statics: vec![
                costs_one_less(CardPredicate::subtype("Spirit")),
                costs_one_less(enchantment()),
            ],
            targeting: vec![TargetRequirement::one(TargetSpec::spell())],
            spell_effects: vec![Effect::CounterUnlessPays {
                x: None,
                cost: PaymentCost::Mana(ManaCost::parse("{3}")),
                exile_if: None,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn steelclad_spirit() -> CardDefinition {
    let text_box = "Defender\nWhenever an enchantment you control enters, this creature can attack this turn as though it didn't have defender.";
    CardDefinition {
        key: "vow.steelclad_spirit",
        scryfall_id: "55fb1426-5a6f-48dd-938b-c64b1a28ee59",
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Defender]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(enchantment()),
                vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::GrantStatic(Box::new(StaticAbility::CombatRule {
                        scope: StaticScope::This,
                        rule: CombatRule::AttacksDespiteDefender,
                        condition: None,
                    })),
                )],
            )],
            ..creature("Steelclad Spirit", "{1}{U}", &["Spirit"], 3, 3, text_box)
        },
        ..Default::default()
    }
}

fn wanderlight_spirit() -> CardDefinition {
    CardDefinition {
        key: "vow.wanderlight_spirit",
        scryfall_id: "7bb3ce5d-330d-427e-a053-8cc4eeb2941b",
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::BlockRestriction(
                BlockRestriction::CantBlock(CardPredicate::excluding(CardPredicate::keyword(
                    Keyword::Flying,
                ))),
            )],
            ..creature(
                "Wanderlight Spirit",
                "{2}{U}",
                &["Spirit"],
                2,
                3,
                "Flying\nThis creature can block only creatures with flying.",
            )
        },
        ..Default::default()
    }
}

fn whispering_wizard() -> CardDefinition {
    let text_box = "Whenever you cast a noncreature spell, create a 1/1 white Spirit creature token with flying. This ability triggers only once each turn.";
    CardDefinition {
        key: "vow.whispering_wizard",
        scryfall_id: "54fb422d-71f2-44ed-9589-32630ab87050",
        printed: PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::casts(
                        Actor::You,
                        CardPredicate::noncreature(),
                    )),
                },
                intervening_if: None,
                program: vec![Effect::create_tokens("token.flying_spirit", 1)].into(),
            }],
            ..creature(
                "Whispering Wizard",
                "{3}{U}",
                &["Human", "Wizard"],
                3,
                2,
                text_box,
            )
        },
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Lifegain, Humans and the cohort's other colors
// ---------------------------------------------------------------------------

fn rending_flame() -> CardDefinition {
    let text_box = "Rending Flame deals 5 damage to target creature or planeswalker. If that permanent is a Spirit, Rending Flame also deals 2 damage to that permanent's controller.";
    CardDefinition {
        key: "vow.rending_flame",
        scryfall_id: "51332c31-41df-4379-aa63-6a734a4df618",
        printed: PrintedCharacteristics {
            name: "Rending Flame".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Instant]),
            // State-based actions wait for resolution (CR 704.3), so a
            // Spirit dealt lethal damage is still a Spirit when the second
            // instruction reads it.
            spell_effects: vec![
                Effect::deal_damage(
                    5,
                    ObjectSelector::Target(TargetSpec::permanent(
                        CardPredicate::creature_or_planeswalker(),
                    )),
                ),
                Effect::If {
                    condition: Condition::target_matches(CardPredicate::subtype("Spirit")),
                    then: vec![Effect::DealDamageToPlayer {
                        player: PlayerSelector::TargetController,
                        amount: 2.into(),
                        by: None,
                    }],
                    otherwise: Vec::new(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn natures_embrace() -> CardDefinition {
    let text_box = "Enchant creature or land\nAs long as enchanted permanent is a creature, it gets +2/+2.\nAs long as enchanted permanent is a land, it has \"{T}: Add two mana of any one color.\"";
    let enchanted_is = |card_type| {
        Some(Condition::attached_matches(CardPredicate::card_type(
            card_type,
        )))
    };
    let two_of_one_color = ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::AddOneColorManaValue {
            amount: 2.into(),
            chosen_color: false,
            restriction: None,
            creature_purposes: vec![],
        }],
        ..Default::default()
    };
    CardDefinition {
        key: "vow.natures_embrace",
        scryfall_id: "39d757af-86fd-4f99-a09a-0f3898ed95f6",
        printed: PrintedCharacteristics {
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            // An animated land is both, and gets both (CR 303.4).
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::Attached,
                    enchanted_is(CardType::Creature),
                    vec![Modification::pump(2, 2)],
                ),
                StaticAbility::continuous(
                    StaticScope::Attached,
                    enchanted_is(CardType::Land),
                    vec![Modification::GrantActivated(Box::new(two_of_one_color))],
                ),
            ],
            ..aura(
                "Nature's Embrace",
                TargetSpec::permanent(CardPredicate {
                    card_types_any: vec![CardType::Creature, CardType::Land],
                    ..Default::default()
                }),
                text_box,
            )
        },
        ..Default::default()
    }
}

fn sheltering_boughs() -> CardDefinition {
    let text_box =
        "Enchant creature\nWhen this Aura enters, draw a card.\nEnchanted creature gets +1/+3.";
    CardDefinition {
        key: "vow.sheltering_boughs",
        scryfall_id: "915dd4c2-0e9f-440c-8e4c-80db351a5eba",
        printed: PrintedCharacteristics {
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            abilities: vec![Ability::enters(vec![Effect::draw_cards(1.into())])],
            statics: enchanted(vec![Modification::pump(1, 3)]),
            ..aura("Sheltering Boughs", TargetSpec::creature(), text_box)
        },
        ..Default::default()
    }
}

fn heron_of_hope() -> CardDefinition {
    let text_box = "Flying\nIf you would gain life, you gain that much life plus 1 instead.\n{1}{W}: This creature gains lifelink until end of turn.";
    CardDefinition {
        key: "vow.heron_of_hope",
        scryfall_id: "fa7e6933-5c64-4fcd-bb7f-740767a149cb",
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            replacement_effects: vec![ReplacementEffect::ModifyLifeGain {
                who: Actor::You,
                multiplier: 1,
                additional: 1,
            }],
            activated_abilities: vec![gains_until_end_of_turn("{1}{W}", Keyword::Lifelink)],
            ..creature("Heron of Hope", "{3}{W}", &["Bird"], 2, 3, text_box)
        },
        ..Default::default()
    }
}

fn estwald_shieldbasher() -> CardDefinition {
    let text_box = "Whenever this creature attacks, you may pay {1}. If you do, it gains indestructible until end of turn. (Damage and effects that say \"destroy\" don't destroy it.)";
    CardDefinition {
        key: "vow.estwald_shieldbasher",
        scryfall_id: "61c7d889-8cc0-4e80-b6d5-d41961820224",
        printed: PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::parse("{1}")),
                    if_paid: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
                    )],
                    if_declined: vec![],
                }]
                .into(),
            }],
            ..creature(
                "Estwald Shieldbasher",
                "{3}{W}",
                &["Human", "Soldier"],
                4,
                2,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn traveling_minister() -> CardDefinition {
    CardDefinition {
        key: "vow.traveling_minister",
        scryfall_id: "e672a05c-5f1a-4aa6-9398-e33df01c7c96",
        printed: PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![
                    Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::creature()),
                        Modification::pump(1, 0),
                    ),
                    Effect::gain_life(1),
                ],
                ..Default::default()
            }],
            ..creature(
                "Traveling Minister",
                "{W}",
                &["Human", "Cleric"],
                1,
                1,
                "{T}: Target creature gets +1/+0 until end of turn. You gain 1 life. Activate only as a sorcery.",
            )
        },
        ..Default::default()
    }
}

fn cruel_witness() -> CardDefinition {
    let text_box = "Flying\nWhenever you cast a noncreature spell, surveil 1. (Look at the top card of your library. You may put it into your graveyard.)";
    CardDefinition {
        key: "vow.cruel_witness",
        scryfall_id: "5bf2c686-efb0-46c7-b34e-c77987914b96",
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                intervening_if: None,
                program: vec![Effect::surveil(1)].into(),
            }],
            ..creature(
                "Cruel Witness",
                "{2}{U}{U}",
                &["Bird", "Horror"],
                3,
                3,
                text_box,
            )
        },
        ..Default::default()
    }
}

fn resistance_squad() -> CardDefinition {
    CardDefinition {
        key: "vow.resistance_squad",
        scryfall_id: "093ae747-350f-4253-b903-8c6892d78c83",
        printed: PrintedCharacteristics {
            // An intervening "if" clause, checked as the trigger fires and
            // again on resolution (CR 603.4).
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: managym_state::ability::Per::Object,
                },
                intervening_if: Some(Condition::compare(
                    ObjectSelector::each_other_you_control(CardPredicate::subtype("Human")).count(),
                    CompareOp::Ge,
                    1,
                )),
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            ..creature(
                "Resistance Squad",
                "{2}{W}",
                &["Human", "Soldier"],
                3,
                2,
                "When this creature enters, if you control another Human, draw a card.",
            )
        },
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Cleave (CR 702.148)
// ---------------------------------------------------------------------------

const CLEAVE_REMINDER: &str = "(You may cast this spell for its cleave cost. If you do, remove the words in square brackets.)";

/// A cleave instant or sorcery. `text` is the printed rules text after the
/// cleave line, brackets included; `front` and `cleaved` are its spell with
/// and without the bracketed words. The cleaved text is the same card (CR
/// 702.148a): only its effects, targets and rules text differ, so its mana
/// value stays that of the printed mana cost.
#[allow(clippy::too_many_arguments)]
fn cleave(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    mana_cost: &str,
    kind: CardType,
    cleave_cost: &str,
    text: &str,
    front: Vec<Effect>,
    cleaved: Vec<Effect>,
) -> CardDefinition {
    let printed = PrintedCharacteristics {
        name: name.into(),
        mana_cost: Some(ManaCost::parse(mana_cost)),
        types: CardTypes::new([kind]),
        additional_costs: vec![AdditionalCost::Cleave(ManaCost::parse(cleave_cost))],
        ..Default::default()
    };
    let cleave_line = format!("Cleave {cleave_cost} {CLEAVE_REMINDER}\n");
    let cleaved = PrintedCharacteristics {
        spell_effects: cleaved,
        text_box: format!("{cleave_line}{}", without_brackets(text)).into(),
        ..printed.clone()
    };
    single_faced(
        key,
        scryfall_id,
        PrintedCharacteristics {
            spell_effects: front,
            text_box: format!("{cleave_line}{text}").into(),
            inset: Some(InsetSpell::Cleave(cleaved.into())),
            ..printed
        },
    )
}

/// The rules text with each bracketed phrase and the space before it removed.
fn without_brackets(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find('[') {
        let close = open + rest[open..].find(']').expect("closed bracket");
        out.push_str(rest[..open].strip_suffix(' ').unwrap_or(&rest[..open]));
        rest = &rest[close + 1..];
    }
    out.push_str(rest);
    out
}

fn fierce_retribution() -> CardDefinition {
    cleave(
        "vow.fierce_retribution",
        "9597b163-5c6b-4f64-b1f1-5f1fa2e23e5d",
        "Fierce Retribution",
        "{1}{W}",
        CardType::Instant,
        "{5}{W}",
        "Destroy target [attacking] creature.",
        vec![Effect::destroy(ObjectSelector::Target(
            TargetSpec::permanent(CardPredicate {
                attacking: true,
                ..CardPredicate::creature()
            }),
        ))],
        vec![Effect::destroy(ObjectSelector::Target(
            TargetSpec::creature(),
        ))],
    )
}

fn lantern_flare() -> CardDefinition {
    let target = || {
        ObjectSelector::Target(TargetSpec::permanent(
            CardPredicate::creature_or_planeswalker(),
        ))
    };
    let creatures = || ObjectSelector::each_you_control(CardPredicate::creature()).count();
    cleave(
        "vow.lantern_flare",
        "dfd59300-7b5c-4263-a7fd-775c9fcb05ad",
        "Lantern Flare",
        "{1}{W}",
        CardType::Instant,
        "{X}{R}{W}",
        "Lantern Flare deals X damage to target creature or planeswalker and you gain X life. [X is the number of creatures you control.]",
        vec![
            Effect::deal_damage(creatures(), target()),
            Effect::gain_life(creatures()),
        ],
        vec![
            Effect::deal_damage(EffectValue::X, target()),
            Effect::gain_life(EffectValue::X),
        ],
    )
}

fn alchemists_retrieval() -> CardDefinition {
    cleave(
        "vow.alchemists_retrieval",
        "edbf9d4f-6027-40b8-81c1-7f001a9119dd",
        "Alchemist's Retrieval",
        "{U}",
        CardType::Instant,
        "{1}{U}",
        "Return target nonland permanent [you control] to its owner's hand.",
        vec![Effect::return_to_hand(ObjectSelector::Target(
            TargetSpec::permanent_you_control(CardPredicate::nonland()),
        ))],
        vec![Effect::return_to_hand(ObjectSelector::Target(
            TargetSpec::permanent(CardPredicate::nonland()),
        ))],
    )
}

fn lunar_rejection() -> CardDefinition {
    let bounce = |predicate| {
        vec![
            Effect::return_to_hand(ObjectSelector::Target(TargetSpec::permanent(predicate))),
            Effect::draw_cards(EffectValue::Fixed(1)),
        ]
    };
    cleave(
        "vow.lunar_rejection",
        "0f66511c-355f-4e8a-96fc-3afc7a315231",
        "Lunar Rejection",
        "{1}{U}",
        CardType::Instant,
        "{3}{U}",
        "Return target [Wolf or Werewolf] creature to its owner's hand.\nDraw a card.",
        bounce(CardPredicate {
            any_of: wolf_or_werewolf().any_of,
            ..CardPredicate::creature()
        }),
        bounce(CardPredicate::creature()),
    )
}

fn wash_away() -> CardDefinition {
    let counter = |not_cast_from_owners_hand| {
        vec![Effect::Counter {
            what: ObjectSelector::Target(
                ObjectClause {
                    not_cast_from_owners_hand,
                    ..ObjectClause::spell_matching(CardPredicate::default())
                }
                .into(),
            ),
            exile_if: None,
        }]
    };
    cleave(
        "vow.wash_away",
        "43411ade-be80-4535-8baa-7055e78496df",
        "Wash Away",
        "{U}",
        CardType::Instant,
        "{1}{U}{U}",
        "Counter target spell [that wasn't cast from its owner's hand].",
        counter(true),
        counter(false),
    )
}

fn winged_portent() -> CardDefinition {
    let draw = |predicate| {
        vec![Effect::draw_cards(
            ObjectSelector::each_you_control(predicate).count(),
        )]
    };
    cleave(
        "vow.winged_portent",
        "3494a4fc-37e5-4095-a3bb-5cd9280f4c77",
        "Winged Portent",
        "{1}{U}{U}",
        CardType::Instant,
        "{4}{G}{U}",
        "Draw a card for each creature you control [with flying].",
        draw(CardPredicate {
            keyword: Some(Keyword::Flying),
            ..CardPredicate::creature()
        }),
        draw(CardPredicate::creature()),
    )
}

fn dread_fugue() -> CardDefinition {
    let discard = |predicate| {
        vec![Effect::RevealHandDiscardChosen {
            target: TargetSpec::player(),
            predicate,
            optional: false,
        }]
    };
    cleave(
        "vow.dread_fugue",
        "0ad4c472-b8ce-4ae0-a6f0-726ea74722c5",
        "Dread Fugue",
        "{B}",
        CardType::Sorcery,
        "{2}{B}",
        "Target player reveals their hand. You choose a nonland card from it [with mana value 2 or less]. That player discards that card.",
        discard(CardPredicate {
            max_mana_value: Some(2),
            ..CardPredicate::nonland()
        }),
        discard(CardPredicate::nonland()),
    )
}

fn parasitic_grasp() -> CardDefinition {
    let drain = |predicate| {
        vec![
            Effect::deal_damage(3, ObjectSelector::Target(TargetSpec::permanent(predicate))),
            Effect::gain_life(3),
        ]
    };
    cleave(
        "vow.parasitic_grasp",
        "0713adf7-1770-4d5b-80f7-d6cbd24f7890",
        "Parasitic Grasp",
        "{1}{B}",
        CardType::Instant,
        "{1}{B}{B}",
        "Parasitic Grasp deals 3 damage to target [Human] creature. You gain 3 life.",
        drain(CardPredicate {
            subtype: Some("Human".into()),
            ..CardPredicate::creature()
        }),
        drain(CardPredicate::creature()),
    )
}

fn path_of_peril() -> CardDefinition {
    let destroy = |predicate| {
        vec![Effect::destroy(ObjectSelector::each(
            ObjectClause::permanent(predicate),
        ))]
    };
    cleave(
        "vow.path_of_peril",
        "f0c5449a-d63b-4b22-9432-8f0365c3c4d9",
        "Path of Peril",
        "{1}{B}{B}",
        CardType::Sorcery,
        "{4}{W}{B}",
        "Destroy all creatures [with mana value 2 or less].",
        destroy(CardPredicate {
            max_mana_value: Some(2),
            ..CardPredicate::creature()
        }),
        destroy(CardPredicate::creature()),
    )
}

fn dig_up() -> CardDefinition {
    cleave(
        "vow.dig_up",
        "8f14c947-2452-4fd6-8f1a-391cf5898100",
        "Dig Up",
        "{G}",
        CardType::Sorcery,
        "{1}{B}{B}{G}",
        "Search your library for a [basic land] card, [reveal it,] put it into your hand, then shuffle.",
        vec![Effect::search_library(
            CardPredicate::basic_land(),
            1.into(),
            vec![Effect::return_to_hand(ObjectSelector::Selected)],
        )],
        vec![Effect::search_for_card(ZoneType::Hand)],
    )
}

fn hullbreaker_horror() -> CardDefinition {
    single_faced(
        "vow.hullbreaker_horror",
        "4b546bcf-2e86-42af-bf32-81c7fd36ef8c",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash]),
            statics: vec![StaticAbility::CantBeCountered],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::default()),
                intervening_if: None,
                program: TriggerProgram::Modes(Modes {
                    min: 0,
                    up_to: Some(1.into()),
                    unchosen: false,
                    unchosen_this_turn: false,
                    allow_repeat: false,
                    when_kicked: None,
                    costs: Vec::new(),
                    modes: vec![
                        vec![Effect::return_to_hand(ObjectSelector::Target(
                            ObjectClause {
                                whose: Whose::controlled_by(Actor::Opponent),
                                ..ObjectClause::spell_matching(CardPredicate::default())
                            }.into(),
                        ))],
                        vec![Effect::return_to_hand(ObjectSelector::Target(
                            TargetSpec::permanent(CardPredicate::nonland()),
                        ))],
                    ],
                }),
            }],
            ..creature(
                "Hullbreaker Horror",
                "{5}{U}{U}",
                &["Kraken", "Horror"],
                7,
                8,
                "Flash\nThis spell can't be countered.\nWhenever you cast a spell, choose up to one —\n• Return target spell you don't control to its owner's hand.\n• Return target nonland permanent to its owner's hand.",
            )
        },
    )
}

fn reckless_impulse() -> CardDefinition {
    single_faced(
        "vow.reckless_impulse",
        "6943c07f-ab0d-4f5a-bbe9-c0a83dc98546",
        PrintedCharacteristics {
            name: "Reckless Impulse".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: Effect::exile_top_to_play(2, PlayDuration::ThroughYourNextTurn),
            text_box: "Exile the top two cards of your library. Until the end of your next turn, you may play those cards.".into(),
            ..Default::default()
        },
    )
}

// ---------------------------------------------------------------------------
// The Cemetery cycle and Jacob Hauken: cards exiled with a permanent (CR 607.2a)
// ---------------------------------------------------------------------------

/// "Exile a card from a graveyard" (with `except`, "another card"), linked to
/// the ability's permanent, then `then`.
fn exile_from_a_graveyard(except: Option<Except>, then: Vec<Effect>) -> Effect {
    let mut effects = vec![Effect::exile_linked(
        ObjectSelector::Selected,
        LinkedExile::WithSource,
    )];
    effects.extend(then);
    Effect::select_cards(
        ObjectSelector::Each {
            clause: ObjectClause::graveyard_card_by(Actor::AnyPlayer, CardPredicate::default()),
            controller: None,
            except,
            max_mana_value: None,
            exact_mana_value: None,
        },
        CardPredicate::default(),
        1,
        1.into(),
        effects,
        Vec::new(),
    )
}

/// "Whenever this creature enters or attacks, [effects]."
fn enters_or_attacks(effects: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::AnyOf(vec![
            TriggerCondition::EntersTheBattlefield {
                subject: TriggerSubject::This,
                per: managym_state::ability::Per::Object,
            },
            TriggerCondition::attacks(TriggerSubject::This, Per::Object),
        ]),
        intervening_if: None,
        program: effects.into(),
    }
}

/// "Whenever [who] plays a land or casts a spell, if it shares a card type
/// with the exiled card, [effects]."
fn plays_sharing_exiled_type(who: Actor, effects: Vec<Effect>) -> Ability {
    let shares =
        CardPredicate::default().with_source(SourceRelation::SharesCardTypeWithExiledWithSource);
    Ability::Triggered {
        condition: TriggerCondition::AnyOf(vec![
            TriggerCondition::plays_land(who, shares.clone()),
            TriggerCondition::casts(who, shares),
        ]),
        intervening_if: None,
        program: effects.into(),
    }
}

fn cemetery_protector() -> CardDefinition {
    single_faced(
        "vow.cemetery_protector",
        "c00731eb-69fe-42f3-9919-66a4cdec00f7",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![
                Ability::enters(vec![exile_from_a_graveyard(None, Vec::new())]),
                plays_sharing_exiled_type(
                    Actor::You,
                    vec![Effect::create_tokens("token.human", 1)],
                ),
            ],
            ..creature(
                "Cemetery Protector",
                "{2}{W}{W}",
                &["Human", "Soldier"],
                3,
                4,
                "Flash\nWhen this creature enters, exile a card from a graveyard.\nWhenever you play a land or cast a spell, if it shares a card type with the exiled card, create a 1/1 white Human creature token.",
            )
        },
    )
}

fn cemetery_illuminator() -> CardDefinition {
    single_faced(
        "vow.cemetery_illuminator",
        "5f619464-dc3b-4265-b4e4-2578034bf5bf",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![enters_or_attacks(vec![exile_from_a_graveyard(None, Vec::new())])],
            statics: vec![
                StaticAbility::LookAtLibraryTop,
                StaticAbility::PlayPermission(Arc::new(StaticPlay { limit: PlayLimit::OnceEachTurn, ..StaticPlay::new(PlayScope::LibraryTop { owner: Actor::You }, PlayTerms { predicate: CardPredicate::default()
                        .with_source(SourceRelation::SharesCardTypeWithExiledWithSource), ..PlayTerms::default() }) })),
            ],
            ..creature(
                "Cemetery Illuminator",
                "{1}{U}{U}",
                &["Spirit"],
                2,
                3,
                "Flying\nWhenever this creature enters or attacks, exile a card from a graveyard.\nYou may look at the top card of your library any time.\nOnce each turn, you may cast a spell from the top of your library if it shares a card type with a card exiled with this creature.",
            )
        },
    )
}

fn cemetery_desecrator() -> CardDefinition {
    let exiled_mana_value = EffectValue::Property {
        of: Box::new(ObjectSelector::Moved),
        property: ObjectProperty::ManaValue,
        aggregate: Aggregate::Sum,
    };
    let when_you_do = Effect::WhenYouDo {
        x: Some(Box::new(exiled_mana_value)),
        program: TriggerProgram::Modes(Modes {
            min: 0,
            up_to: None,
            unchosen: false,
            unchosen_this_turn: false,
            allow_repeat: false,
            when_kicked: None,
            costs: Vec::new(),
            modes: vec![
                vec![Effect::remove_counters(
                    ObjectSelector::Target(TargetSpec::permanent(CardPredicate::default())),
                    EffectValue::X,
                    false,
                )],
                vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature_opponent_controls()),
                    Modification::ModifyPt {
                        power: EffectValue::X.negated(),
                        toughness: EffectValue::X.negated(),
                    },
                )],
            ],
        }),
    };
    let exile = exile_from_a_graveyard(
        Some(Except::This),
        vec![Effect::if_you_do(vec![when_you_do])],
    );
    single_faced(
        "vow.cemetery_desecrator",
        "48da33b1-d59c-43f1-8e55-480096b674e5",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::AnyOf(vec![
                    TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This, per: managym_state::ability::Per::Object, },
                    TriggerCondition::dies(TriggerSubject::This),
                ]),
                intervening_if: None,
                program: vec![exile].into(),
            }],
            ..creature(
                "Cemetery Desecrator",
                "{4}{B}{B}",
                &["Zombie"],
                4,
                4,
                "Menace\nWhen this creature enters or dies, exile another card from a graveyard. When you do, choose one —\n• Remove X counters from target permanent, where X is the mana value of the exiled card.\n• Target creature an opponent controls gets -X/-X until end of turn, where X is the mana value of the exiled card.",
            )
        },
    )
}

fn cemetery_gatekeeper() -> CardDefinition {
    single_faced(
        "vow.cemetery_gatekeeper",
        "457086c4-1b4e-4f79-8f2a-10b16174c8bb",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::FirstStrike]),
            abilities: vec![
                Ability::enters(vec![exile_from_a_graveyard(None, Vec::new())]),
                plays_sharing_exiled_type(
                    Actor::AnyPlayer,
                    vec![Effect::DealDamageToPlayer {
                        player: PlayerSelector::TriggeringPlayer,
                        amount: 2.into(),
                        by: None,
                    }],
                ),
            ],
            ..creature(
                "Cemetery Gatekeeper",
                "{1}{R}",
                &["Vampire"],
                2,
                1,
                "First strike\nWhen this creature enters, exile a card from a graveyard.\nWhenever a player plays a land or casts a spell, if it shares a card type with the exiled card, this creature deals 2 damage to that player.",
            )
        },
    )
}

fn cemetery_prowler() -> CardDefinition {
    single_faced(
        "vow.cemetery_prowler",
        "b124ccc4-76e3-41a4-92b2-8f1d06ea9cb8",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![enters_or_attacks(vec![exile_from_a_graveyard(None, Vec::new())])],
            statics: vec![CostModification::reduce(
                CostSubject::spells(CardPredicate::default()),
                EffectValue::SharedCardTypesWithExiledWithSource,
            ).into()],
            ..creature(
                "Cemetery Prowler",
                "{1}{G}{G}",
                &["Wolf"],
                3,
                4,
                "Vigilance\nWhenever this creature enters or attacks, exile a card from a graveyard.\nSpells you cast cost {1} less to cast for each card type they share with cards exiled with this creature.",
            )
        },
    )
}

fn jacob_hauken_inspector() -> CardDefinition {
    let jacob = "{T}: Draw a card, then exile a card from your hand face down. You may look at that card for as long as it remains exiled. You may pay {4}{U}{U}. If you do, transform Jacob Hauken.";
    let insight = "At the beginning of your upkeep, exile the top card of your library face down. You may look at that card for as long as it remains exiled.\nOnce during each of your turns, you may play a land or cast a spell from among the cards exiled with this permanent without paying its mana cost.";
    let mut activation = vec![
        Effect::draw_cards(1.into()),
        Effect::select_cards(
            ObjectSelector::Zone(ZoneType::Hand),
            CardPredicate::default(),
            1,
            1.into(),
            Effect::exile_face_down_to_look_at(ObjectSelector::Selected, ExileViewer::You),
            Vec::new(),
        ),
    ];
    activation.push(Effect::OptionalPayment {
        cost: PaymentCost::Mana(ManaCost::parse("{4}{U}{U}")),
        if_paid: vec![Effect::transform_this()],
        if_declined: Vec::new(),
    });
    CardDefinition {
        key: "vow.jacob_hauken_inspector",
        scryfall_id: "6b4529c3-8edb-4909-b910-806450a39d2e",
        printed: PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: activation,
                ..Default::default()
            }],
            ..creature(
                "Jacob Hauken, Inspector",
                "{1}{U}",
                &["Human", "Advisor"],
                0,
                2,
                jacob,
            )
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Hauken's Insight".into(),
            types: CardTypes::new([CardType::Enchantment]),
            supertypes: vec!["Legendary".into()],
            color_override: Some(Colors::from_iter([Color::Blue])),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                program: Effect::exile_face_down_to_look_at(
                    ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(1))),
                    ExileViewer::You,
                )
                .into(),
            }],
            statics: vec![StaticAbility::PlayPermission(Arc::new(StaticPlay {
                limit: PlayLimit::OnceEachTurn,
                ..StaticPlay::new(
                    PlayScope::ExiledWithSource,
                    PlayTerms {
                        play_lands: true,
                        own_turn_only: true,
                        cost: PlayCost::WithoutPayingManaCost,
                        ..PlayTerms::default()
                    },
                )
            }))],
            text_box: insight.into(),
            ..Default::default()
        })),
    }
}

// ---------------------------------------------------------------------------
// Draw and token-creation replacements (CR 614.1a, 121.2)
// ---------------------------------------------------------------------------

fn eruth_tormented_prophet() -> CardDefinition {
    let text_box = "If you would draw a card, exile the top two cards of your library instead. You may play those cards this turn.";
    single_faced(
        "vow.eruth_tormented_prophet",
        "9f764077-df2d-4ac7-b507-2c8e08386d49",
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            replacement_effects: vec![ReplacementEffect::DrawInstead {
                who: Actor::You,
                except_first_in_draw_step: false,
                effects: Effect::exile_top_to_play(2, PlayDuration::ThisTurn),
            }],
            ..creature(
                "Eruth, Tormented Prophet",
                "{1}{U}{R}",
                &["Human", "Wizard"],
                2,
                4,
                text_box,
            )
        },
    )
}

fn kaya_geist_hunter() -> CardDefinition {
    let text_box = "+1: Creatures you control gain deathtouch until end of turn. Put a +1/+1 counter on up to one target creature token you control.\n−2: Until end of turn, if one or more tokens would be created under your control, twice that many of those tokens are created instead.\n−6: Exile all cards from all graveyards, then create a 1/1 white Spirit creature token with flying for each card exiled this way.";
    let loyalty = ActivatedAbilityDefinition::loyalty;
    let creature_token = TargetSpec::permanent_you_control(CardPredicate {
        token: true,
        ..CardPredicate::creature()
    });
    single_faced(
        "vow.kaya_geist_hunter",
        "a98a208c-ee2b-4672-a43b-f4a708585b1a",
        PrintedCharacteristics {
            name: "Kaya, Geist Hunter".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}{B}")),
            types: CardTypes::new([CardType::Planeswalker]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Kaya".into()],
            loyalty: Some(3),
            activated_abilities: vec![
                loyalty(
                    1,
                    vec![
                        Effect::until_end_of_turn(
                            ObjectSelector::each_you_control(CardPredicate::creature()),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Deathtouch])),
                        ),
                        Effect::TargetClause {
                            requirement: TargetRequirement::up_to(1, creature_token.clone()),
                            effects: vec![Effect::put_counters(
                                ObjectSelector::Target(creature_token),
                                CounterKind::PlusOnePlusOne,
                                1,
                            )],
                        },
                    ],
                ),
                loyalty(
                    -2,
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::you(),
                        Modification::replacement(ReplacementEffect::MultiplyTokens {
                            multiplier: 2,
                        }),
                    )],
                ),
                loyalty(
                    -6,
                    vec![
                        Effect::exile(ObjectSelector::graveyard(
                            Actor::AnyPlayer,
                            CardPredicate::default(),
                        )),
                        Effect::create_tokens("token.flying_spirit", ObjectSelector::Moved.count()),
                    ],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

// ---------------------------------------------------------------------------
// Extra turns, hand size, number choice and repeated processes
// ---------------------------------------------------------------------------

fn alchemists_gambit() -> CardDefinition {
    let gambit = |lose: bool| {
        let mut during = vec![Effect::until_end_of_turn(
            ObjectSelector::you(),
            Modification::DamageCantBePrevented,
        )];
        if lose {
            during.push(Effect::CreateDelayedTrigger {
                intervening_if: None,
                x: None,
                event: DelayedEvent::EndStep { your_turn: true },
                frequency: DelayedFrequency::Once,
                expiry: DelayedExpiry::ThisTurn,
                remember: None,
                program: vec![Effect::LoseGame].into(),
            });
        }
        vec![
            Effect::TakeExtraTurn { during },
            Effect::exile(ObjectSelector::This),
        ]
    };
    cleave(
        "vow.alchemists_gambit",
        "a8fbf5d3-4677-4bf0-891f-57d6dcddaff7",
        "Alchemist's Gambit",
        "{1}{R}{R}",
        CardType::Sorcery,
        "{4}{U}{U}{R}",
        "Take an extra turn after this one. During that turn, damage can't be prevented. [At the beginning of that turn's end step, you lose the game.]\nExile Alchemist's Gambit.",
        gambit(true),
        gambit(false),
    )
}

fn inspired_idea() -> CardDefinition {
    let draw = || Effect::draw_cards(EffectValue::Fixed(3));
    cleave(
        "vow.inspired_idea",
        "2fe4ee8e-579d-4bfa-8c19-bfdb1c0b7177",
        "Inspired Idea",
        "{2}{U}",
        CardType::Sorcery,
        "{3}{U}{U}",
        "Draw three cards. [Your maximum hand size is reduced by three for the rest of the game.]",
        vec![
            draw(),
            Effect::indefinitely(
                ObjectSelector::you(),
                Modification::MaxHandSize(MaxHandSize::Adjust(-3)),
            ),
        ],
        vec![draw()],
    )
}

fn by_invitation_only() -> CardDefinition {
    single_faced(
        "vow.by_invitation_only",
        "46764e49-64da-4a94-b61c-75e006b2c5a9",
        PrintedCharacteristics {
            name: "By Invitation Only".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::ChooseValue {
                kind: EntryChoiceKind::Number { min: 0, max: 13 },
                effects: vec![Effect::each_player_sacrifices(
                    CardPredicate::creature(),
                    EffectValue::ChosenNumber,
                    Vec::new(),
                )],
            }],
            text_box: "Choose a number between 0 and 13. Each player sacrifices that many creatures of their choice.".into(),
            ..Default::default()
        },
    )
}

fn cultivator_colossus() -> CardDefinition {
    let text_box = "Trample\nCultivator Colossus's power and toughness are each equal to the number of lands you control.\nWhen this creature enters, you may put a land card from your hand onto the battlefield tapped. If you do, draw a card and repeat this process.";
    let lands = ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Land)).count();
    // "Repeat this process" reads whether this pass put a land: the
    // selection's movement becomes the loop's.
    let put_land = Effect::select_cards(
        ObjectSelector::Zone(ZoneType::Hand),
        CardPredicate::card_type(CardType::Land),
        0,
        EffectValue::Fixed(1),
        vec![
            Effect::put_onto_battlefield(ObjectSelector::Selected, true),
            Effect::if_you_do(vec![Effect::draw_cards(EffectValue::Fixed(1))]),
        ],
        Vec::new(),
    );
    single_faced(
        "vow.cultivator_colossus",
        "62dffe04-c431-440d-a8da-33c74b4bb683",
        PrintedCharacteristics {
            name: "Cultivator Colossus".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Plant".into(), "Beast".into()],
            keywords: Keywords::of(&[Keyword::Trample]),
            statics: vec![StaticAbility::cda(vec![Modification::SetBasePt {
                power: Some(lands.clone()),
                toughness: Some(lands),
            }])],
            abilities: vec![Ability::enters(vec![Effect::RepeatWhile {
                effects: vec![put_land],
                condition: Condition::Moved,
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

// ---------------------------------------------------------------------------
// Counters as permissions, paid-exile copies and attachment pairs
// ---------------------------------------------------------------------------

fn toxrill_the_corrosive() -> CardDefinition {
    let text_box = "At the beginning of each end step, put a slime counter on each creature you don't control.\nCreatures you don't control get -1/-1 for each slime counter on them.\nWhenever a creature you don't control with a slime counter on it dies, create a 1/1 black Slug creature token.\n{U}{B}, Sacrifice a Slug: Draw a card.";
    let shrink = || {
        ObjectSelector::Affected
            .property(ObjectProperty::Counters(CounterKind::Slime), Aggregate::Sum)
            .negated()
    };
    let slimed = CardPredicate {
        with_counter: Some(CounterKind::Slime),
        ..CardPredicate::creature()
    };
    single_faced(
        "vow.toxrill_the_corrosive",
        "84e64f38-b1f3-47cd-8cfb-a4861369aca3",
        PrintedCharacteristics {
            name: "Toxrill, the Corrosive".into(),
            mana_cost: Some(ManaCost::parse("{5}{B}{B}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Slug".into(), "Horror".into()],
            power: Some(7),
            toughness: Some(7),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::End, Actor::AnyPlayer),
                    intervening_if: None,
                    program: vec![Effect::put_counters(
                        ObjectSelector::each(ObjectClause::permanent_opponent_controls(
                            CardPredicate::creature(),
                        )),
                        CounterKind::Slime,
                        1,
                    )]
                    .into(),
                },
                // "Dies" reads the creature as it last existed (CR 603.10a),
                // so the counters that killed it still count.
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::matching(
                        Actor::Opponent,
                        slimed,
                        false,
                    )),
                    intervening_if: None,
                    program: vec![Effect::create_tokens("token.slug_1_1_b", 1)].into(),
                },
            ],
            statics: vec![StaticAbility::continuous(
                StaticScope::opponents_control(CardPredicate::creature()),
                None,
                vec![Modification::ModifyPt {
                    power: shrink(),
                    toughness: shrink(),
                }],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{U}{B}"),
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    count: 1,
                    predicate: CardPredicate::subtype("Slug"),
                    another: false,
                    attached_to_source: false,
                })],
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn grolnok_the_omnivore() -> CardDefinition {
    let text_box = "Whenever a Frog you control attacks, mill three cards.\nWhenever a permanent card is put into your graveyard from your library, exile it with a croak counter on it.\nYou may play lands and cast spells from among cards you own in exile with croak counters on them.";
    single_faced(
        "vow.grolnok_the_omnivore",
        "7aaba76b-9cec-4c2b-b0eb-8f44201f6422",
        PrintedCharacteristics {
            name: "Grolnok, the Omnivore".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Frog".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::attacks(
                        TriggerSubject::you_control(CardPredicate::subtype("Frog")),
                        Per::Object,
                    ),
                    intervening_if: None,
                    program: vec![Effect::MillCards {
                        count: EffectValue::Fixed(3),
                        target: None,
                        player: None,
                    }]
                    .into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::FromZone {
                        zone: ZoneType::Library,
                        condition: Box::new(TriggerCondition::PutIntoGraveyard {
                            whose: Actor::You,
                            predicate: CardPredicate::permanent(),
                            except_from: None,
                            per: managym_state::ability::Per::Object,
                        }),
                    },
                    intervening_if: None,
                    program: vec![Effect::Move {
                        what: ObjectSelector::Triggering,
                        to: ZoneType::Exile,
                        tapped: false,
                        transformed: false,
                        attacking: false,
                        under: None,
                        with_counter: Some(CounterKind::Croak.into()),
                        entry_modifications: Vec::new(),
                        linked: None,
                        library_end: None,
                        unrevealed: false,
                        face_down: false,
                        attacking_player: None,
                        attach_to: None,
                    }]
                    .into(),
                },
            ],
            statics: vec![StaticAbility::PlayPermission(Arc::new(StaticPlay::new(
                PlayScope::ExiledWithCounter {
                    counter: CounterKind::Croak,
                    owner: Actor::You,
                },
                PlayTerms {
                    play_lands: true,
                    own_turn_only: false,
                    spending: None,
                    ..PlayTerms::default()
                },
            )))],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn dollhouse_of_horrors() -> CardDefinition {
    let text_box = "{1}, {T}, Exile a creature card from your graveyard: Create a token that's a copy of the exiled card, except it's a 0/0 Construct artifact in addition to its other types and it has \"This token gets +1/+1 for each Construct you control.\" It gains haste until end of turn. Activate only as a sorcery.";
    let constructs =
        || ObjectSelector::each_you_control(CardPredicate::subtype("Construct")).count();
    single_faced(
        "vow.dollhouse_of_horrors",
        "396abc9e-a738-430d-85cc-448ace2548f9",
        PrintedCharacteristics {
            name: "Dollhouse of Horrors".into(),
            mana_cost: Some(ManaCost::parse("{5}")),
            types: CardTypes::new([CardType::Artifact]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::Exile {
                        what: ObjectSelector::graveyard(Actor::You, CardPredicate::creature()),
                    },
                ],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![
                    // "The exiled card" is the card the cost exiled, in exile
                    // (CR 400.7j); its copiable values are its card's (CR 707.2).
                    Effect::CreateTokenCopy {
                        count: 1.into(),
                        of: ObjectSelector::Paid(How::Exiled),
                        exceptions: vec![
                            CopyException::SetBasePt {
                                power: Some(0.into()),
                                toughness: Some(0.into()),
                            },
                            CopyException::AddTypes(vec![CardType::Artifact]),
                            CopyException::AddSubtypes(vec!["Construct".into()]),
                            CopyException::GrantStatic(Box::new(StaticAbility::continuous(
                                StaticScope::This,
                                None,
                                vec![Modification::ModifyPt {
                                    power: constructs(),
                                    toughness: constructs(),
                                }],
                            ))),
                        ],
                        tapped: false,
                        tapped_and_attacking: false,
                    },
                    Effect::until_end_of_turn(
                        ObjectSelector::CreatedThisWay,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                    ),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

/// Bride's Gown and Groom's Finery: "+2/+0. It gets an additional +0/+2 and
/// has [keyword] as long as an Equipment named [partner] is attached to a
/// creature you control." Equip {2}.
fn wedding_attire(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    mana_cost: &str,
    partner: &str,
    keyword: Keyword,
) -> CardDefinition {
    let keyword_text = match keyword {
        Keyword::FirstStrike => "first strike",
        _ => "deathtouch",
    };
    let text_box = format!("Equipped creature gets +2/+0. It gets an additional +0/+2 and has {keyword_text} as long as an Equipment named {partner} is attached to a creature you control.\nEquip {{2}} ({{2}}: Attach to target creature you control. Equip only as a sorcery.)");
    single_faced(
        key,
        scryfall_id,
        PrintedCharacteristics {
            name: name.into(),
            mana_cost: Some(ManaCost::parse(mana_cost)),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::Attached,
                    None,
                    vec![Modification::ModifyPt {
                        power: 2.into(),
                        toughness: 0.into(),
                    }],
                ),
                StaticAbility::continuous(
                    StaticScope::Attached,
                    Some(Condition::AttachedTo {
                        attachment: Box::new(ObjectSelector::each(ObjectClause::permanent(
                            CardPredicate {
                                named: Some(partner.into()),
                                ..CardPredicate::subtype("Equipment")
                            },
                        ))),
                        host: Whose::controlled_by(Actor::You),
                        predicate: CardPredicate::creature(),
                    }),
                    vec![
                        Modification::ModifyPt {
                            power: 0.into(),
                            toughness: 2.into(),
                        },
                        Modification::AddKeywords(Keywords::of(&[keyword])),
                    ],
                ),
            ],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn brides_gown() -> CardDefinition {
    wedding_attire(
        "vow.brides_gown",
        "b3e5dbbe-ca99-41a5-901d-511b9f3ccea6",
        "Bride's Gown",
        "{1}{W}",
        "Groom's Finery",
        Keyword::FirstStrike,
    )
}

fn grooms_finery() -> CardDefinition {
    wedding_attire(
        "vow.grooms_finery",
        "43bc65cf-4444-4db3-9bb3-a7d91e560470",
        "Groom's Finery",
        "{1}{B}",
        "Bride's Gown",
        Keyword::Deathtouch,
    )
}

fn chandra_dressed_to_kill() -> CardDefinition {
    let text_box = "+1: Add {R}. Chandra deals 1 damage to up to one target player or planeswalker.\n+1: Exile the top card of your library. If it's red, you may cast it this turn.\n−7: Exile the top five cards of your library. You may cast red spells from among them this turn. You get an emblem with \"Whenever you cast a red spell, this emblem deals X damage to any target, where X is the amount of mana spent to cast that spell.\"";
    let loyalty = ActivatedAbilityDefinition::loyalty;
    let red = || CardPredicate {
        colors_any: vec![Color::Red],
        ..Default::default()
    };
    let top = |count| ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(count)));
    let cast_this_turn = |what, spells: Option<CardPredicate>| Effect::GrantPlay {
        what,
        until: PlayDuration::ThisTurn,
        terms: Box::new(PlayTerms {
            predicate: spells.unwrap_or_default(),
            ..PlayTerms::default()
        }),
    };
    single_faced(
        "vow.chandra_dressed_to_kill",
        "681f7c73-92c6-47ba-af56-3ff032ac12da",
        PrintedCharacteristics {
            name: "Chandra, Dressed to Kill".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{R}")),
            types: CardTypes::new([CardType::Planeswalker]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Chandra".into()],
            loyalty: Some(3),
            // A loyalty ability is never a mana ability (CR 605.1a): the
            // first +1 uses the stack and its target is chosen as activated.
            activated_abilities: vec![
                loyalty(
                    1,
                    vec![
                        Effect::add_mana(Mana::parse("R")),
                        Effect::TargetClause {
                            requirement: TargetRequirement::up_to(
                                1,
                                TargetSpec::player_or_planeswalker(),
                            ),
                            effects: vec![Effect::deal_damage(
                                1,
                                ObjectSelector::Target(TargetSpec::player_or_planeswalker()),
                            )],
                        },
                    ],
                ),
                // "If it's red" reads the exiled card (its front face).
                loyalty(
                    1,
                    vec![
                        Effect::exile(top(1)),
                        cast_this_turn(
                            ObjectSelector::Matching {
                                of: Box::new(ObjectSelector::Moved),
                                predicate: red(),
                            },
                            None,
                        ),
                    ],
                ),
                // "Red spells from among them" reads the spell being cast.
                loyalty(
                    -7,
                    vec![
                        Effect::exile(top(5)),
                        cast_this_turn(ObjectSelector::Moved, Some(red())),
                        Effect::CreateEmblem {
                            key: "emblem.chandra_dressed_to_kill".into(),
                        },
                    ],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn foreboding_statue() -> CardDefinition {
    let text_box = "{T}: Add one mana of any color. Put an omen counter on this creature.\nAt the beginning of your end step, if there are three or more omen counters on this creature, untap it, then transform it.";
    let back_text = "At the beginning of your first main phase, add one mana of any color.";
    CardDefinition {
        key: "vow.foreboding_statue",
        scryfall_id: "a27b9d82-f613-4789-9e8b-f37db5597027",
        printed: PrintedCharacteristics {
            name: "Foreboding Statue".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Construct".into()],
            power: Some(1),
            toughness: Some(2),
            // The counter is part of the mana ability's effect, so it
            // resolves at once, off the stack (CR 605.1a, 605.3b).
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![
                    Effect::any_color_mana(),
                    Effect::put_counters(ObjectSelector::This, CounterKind::Omen, 1),
                ],
                ..Default::default()
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: Some(Condition::at_least(
                    ObjectSelector::This
                        .property(ObjectProperty::Counters(CounterKind::Omen), Aggregate::Sum),
                    3,
                )),
                program: vec![
                    Effect::untap(ObjectSelector::This),
                    Effect::transform_this(),
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Forsaken Thresher".into(),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Construct".into()],
            power: Some(5),
            toughness: Some(5),
            color_override: Some(Colors::default()),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::FirstMain, Actor::You),
                intervening_if: None,
                program: vec![Effect::any_color_mana()].into(),
            }],
            text_box: back_text.into(),
            ..Default::default()
        })),
    }
}

fn investigators_journal() -> CardDefinition {
    let text_box = "This artifact enters with a number of suspect counters on it equal to the greatest number of creatures a player controls.\n{2}, {T}, Remove a suspect counter from this artifact: Draw a card.\n{2}, Sacrifice this artifact: Draw a card.";
    let creatures = |clause| ObjectSelector::each(clause).count();
    single_faced(
        "vow.investigators_journal",
        "f8a606e5-7a90-4a89-b51a-7f4e68705f97",
        PrintedCharacteristics {
            name: "Investigator's Journal".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Book".into(), "Clue".into()],
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                tapped_if: None,
                on: EntryScope::This,
                kind: CounterKind::Suspect,
                count: creatures(ObjectClause::creature_you_control())
                    .floor_at(creatures(ObjectClause::creature_opponent_controls())),
                condition: None,
            }],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{2}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::remove_counters(CounterKind::Suspect, 1),
                    ],
                    effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{2}"),
                    costs: vec![PaymentCost::source(How::Sacrificed)],
                    effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn creepy_puppeteer() -> CardDefinition {
    let text_box = "Haste\nWhenever this creature attacks, if you attacked with exactly one other creature this combat, you may have that creature's base power and toughness become 4/3 until end of turn.";
    single_faced(
        "vow.creepy_puppeteer",
        "0bd17b9f-fd93-47d4-9cc4-cd333d0004f5",
        PrintedCharacteristics {
            name: "Creepy Puppeteer".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Rogue".into()],
            power: Some(4),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Haste]),
            // An exactly-two attack remembers the other declared attacker,
            // not one put onto the battlefield attacking later (CR 508.4).
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Attacks {
                    subject: TriggerSubject::This,
                    per: Per::Object,
                    attackers: AttackSize::Exact(2),
                    attacked: Actor::AnyPlayer,
                    attacked_kind: AttackedKind::PlayerOrPlaneswalker,
                    nth: None,
                },
                intervening_if: None,
                program: vec![Effect::select_cards(
                    ObjectSelector::Remembered,
                    CardPredicate::creature(),
                    0,
                    1.into(),
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::Selected,
                        Modification::SetBasePt {
                            power: Some(4.into()),
                            toughness: Some(3.into()),
                        },
                    )],
                    vec![],
                )]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

// ---------------------------------------------------------------------------
// Rares composed from shared rules types
// ---------------------------------------------------------------------------

/// "You may [then]": an optional instruction with nothing to pay.
fn you_may(then: Vec<Effect>) -> Effect {
    Effect::OptionalPayment {
        cost: PaymentCost::Mana(ManaCost::default()),
        if_paid: then,
        if_declined: Vec::new(),
    }
}

fn sorcery(
    name: &str,
    mana_cost: &str,
    spell_effects: Vec<Effect>,
    text_box: &str,
) -> PrintedCharacteristics {
    PrintedCharacteristics {
        name: name.into(),
        mana_cost: Some(ManaCost::parse(mana_cost)),
        types: CardTypes::new([CardType::Sorcery]),
        spell_effects,
        text_box: text_box.into(),
        ..Default::default()
    }
}

fn wedding_announcement() -> CardDefinition {
    let text_box = "At the beginning of your end step, put an invitation counter on this enchantment. If you attacked with two or more creatures this turn, draw a card. Otherwise, create a 1/1 white Human creature token. Then if this enchantment has three or more invitation counters on it, transform it.";
    CardDefinition {
        key: "vow.wedding_announcement",
        scryfall_id: "2c3ddb1f-a1de-4fea-9042-5e9caa16ceb2",
        printed: PrintedCharacteristics {
            name: "Wedding Announcement".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: None,
                program: vec![
                    Effect::put_counters(ObjectSelector::This, CounterKind::Invitation, 1),
                    Effect::If {
                        condition: Condition::at_least(
                            EffectValue::player(
                                PlayerSelector::You,
                                PlayerQuantity::CreaturesAttackedThisTurn,
                            ),
                            2,
                        ),
                        then: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                        otherwise: vec![Effect::create_tokens("token.human", 1)],
                    },
                    Effect::If {
                        condition: Condition::at_least(
                            ObjectSelector::This.property(
                                ObjectProperty::Counters(CounterKind::Invitation),
                                Aggregate::Sum,
                            ),
                            3,
                        ),
                        then: vec![Effect::transform_this()],
                        otherwise: Vec::new(),
                    },
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Wedding Festivity".into(),
            types: CardTypes::new([CardType::Enchantment]),
            color_override: Some(Colors::from_iter([Color::White])),
            statics: vec![StaticAbility::continuous(
                StaticScope::you_control(CardPredicate::creature()),
                None,
                vec![Modification::pump(1, 1)],
            )],
            text_box: "Creatures you control get +1/+1.".into(),
            ..Default::default()
        })),
    }
}

fn biolume_egg() -> CardDefinition {
    let text_box = "Defender\nWhen this creature enters, scry 2.\nWhen you sacrifice this creature, return it to the battlefield transformed under its owner's control at the beginning of the next end step.";
    // The delayed trigger remembers the card in the graveyard: once it
    // leaves, it is a new object and does not return (CR 400.7).
    let return_transformed = Effect::Move {
        unrevealed: false,
        face_down: false,
        library_end: None,
        what: ObjectSelector::Remembered,
        to: ZoneType::Battlefield,
        tapped: false,
        transformed: true,
        attacking: false,
        under: Some(PlayerSelector::Owner),
        with_counter: None,
        entry_modifications: Vec::new(),
        linked: None,
        attacking_player: None,
        attach_to: None,
    };
    CardDefinition {
        key: "vow.biolume_egg",
        scryfall_id: "57039230-bf5a-4489-9dc1-37e27b17bd84",
        printed: PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Defender]),
            abilities: vec![
                Ability::enters(vec![Effect::Scry { count: 2 }]),
                Ability::Triggered {
                    condition: TriggerCondition::Sacrificed {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    program: vec![Effect::at_next_end_step(
                        ObjectSelector::This,
                        vec![return_transformed],
                    )]
                    .into(),
                },
            ],
            ..creature("Biolume Egg", "{2}{U}", &["Serpent", "Egg"], 0, 4, text_box)
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    predicate: CardPredicate::subtype("Island"),
                    another: false,
                    count: 2,
                    attached_to_source: false,
                })],
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::Restriction(Restriction::CantBeBlocked),
                )],
                ..Default::default()
            }],
            ..back_face(
                "Biolume Serpent",
                &[Color::Blue],
                &["Serpent"],
                4,
                4,
                "Sacrifice two Islands: This creature can't be blocked this turn.",
            )
        })),
    }
}

fn consuming_tide() -> CardDefinition {
    let text_box = "Each player chooses a nonland permanent they control. Return all nonland permanents not chosen this way to their owners' hands. Then you draw a card for each opponent who has more cards in their hand than you.";
    // With one opponent, "for each opponent who has more cards" is one
    // card when that opponent has more.
    single_faced(
        "vow.consuming_tide",
        "5865f0f1-28a6-49ac-b61e-135845075d1f",
        sorcery(
            "Consuming Tide",
            "{2}{U}{U}",
            vec![
                Effect::EachPlayerChooses {
                    from: ObjectSelector::each(ObjectClause::permanent(CardPredicate::nonland())),
                    own: true,
                    starting_with_you: false,
                    chooser: None,
                    per_chooser: false,
                    min: 1.into(),
                    max: Some(1.into()),
                    max_total_power: None,
                    effects: vec![Effect::return_to_hand(ObjectSelector::Unselected)],
                },
                Effect::If {
                    condition: Condition::compare(
                        EffectValue::player(
                            PlayerSelector::EachOpponent,
                            PlayerQuantity::CardsInHand,
                        ),
                        CompareOp::Gt,
                        EffectValue::player(PlayerSelector::You, PlayerQuantity::CardsInHand),
                    ),
                    then: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    otherwise: Vec::new(),
                },
            ],
            text_box,
        ),
    )
}

fn witness_the_future() -> CardDefinition {
    let text_box = "Target player shuffles up to four target cards from their graveyard into their library. You look at the top four cards of your library, then put one of those cards into your hand and the rest on the bottom of your library in a random order.";
    single_faced(
        "vow.witness_the_future",
        "d0b3683f-a68b-458c-8f70-bba0f8779b8a",
        sorcery(
            "Witness the Future",
            "{2}{U}",
            vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::player()),
                    effects: Vec::new(),
                },
                Effect::TargetClause {
                    requirement: TargetRequirement {
                        relation: Some(TargetRelation::OwnedByEarlier(0)),
                        ..TargetRequirement::up_to(
                            4,
                            TargetSpec::graveyard_card(CardPredicate::default()),
                        )
                    },
                    effects: vec![Effect::ShuffleIntoLibrary {
                        player: PlayerSelector::TargetClause(0),
                        what: ObjectSelector::ClauseTarget(1),
                    }],
                },
                Effect::look_at_top(
                    4,
                    CardPredicate::default(),
                    1,
                    1,
                    Effect::put_in_hand_unrevealed(ObjectSelector::Selected),
                    LibraryEnd::BottomRandom,
                ),
            ],
            text_box,
        ),
    )
}

fn demonic_bargain() -> CardDefinition {
    single_faced(
        "vow.demonic_bargain",
        "80c3741e-cf04-4aa2-a6a9-ce19f043b22c",
        sorcery(
            "Demonic Bargain",
            "{2}{B}",
            vec![
                Effect::exile(ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(13)))),
                Effect::search_for_card(ZoneType::Hand),
            ],
            "Exile the top thirteen cards of your library, then search your library for a card. Put that card into your hand, then shuffle.",
        ),
    )
}

fn dreadfeast_demon() -> CardDefinition {
    let text_box = "Flying\nAt the beginning of your end step, sacrifice a non-Demon creature. If you do, create a token that's a copy of this creature.";
    single_faced(
        "vow.dreadfeast_demon",
        "269199ea-2106-4299-ade0-10cce1320434",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: None,
                program: vec![
                    Effect::sacrifice(
                        CardPredicate::creature().and_not(CardPredicate::subtype("Demon")),
                    ),
                    Effect::if_you_do(vec![Effect::create_token_copies(ObjectSelector::This, 1)]),
                ]
                .into(),
            }],
            ..creature("Dreadfeast Demon", "{5}{B}{B}", &["Demon"], 6, 6, text_box)
        },
    )
}

fn edgars_awakening() -> CardDefinition {
    let text_box = "Return target creature card from your graveyard to the battlefield.\nWhen you discard this card, you may pay {B}. When you do, return target creature card from your graveyard to your hand.";
    let creature_card = || TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    single_faced(
        "vow.edgars_awakening",
        "96ff9de6-f9ae-4b1c-9fd1-4ba9663922af",
        PrintedCharacteristics {
            targeting: vec![TargetRequirement::one(creature_card())],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Discards {
                    who: Actor::You,
                    per: Per::Object,
                    card: TriggerSubject::This,
                },
                intervening_if: None,
                program: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::parse("{B}")),
                    if_paid: vec![Effect::WhenYouDo {
                        x: None,
                        program: vec![Effect::return_to_hand(ObjectSelector::Target(
                            creature_card(),
                        ))]
                        .into(),
                    }],
                    if_declined: Vec::new(),
                }]
                .into(),
            }],
            ..sorcery(
                "Edgar's Awakening",
                "{3}{B}{B}",
                vec![Effect::put_onto_battlefield(
                    ObjectSelector::Target(creature_card()),
                    false,
                )],
                text_box,
            )
        },
    )
}

fn sorin_the_mirthless() -> CardDefinition {
    let text_box = "+1: Look at the top card of your library. You may reveal that card and put it into your hand. If you do, you lose life equal to its mana value.\n−2: Create a 2/3 black Vampire creature token with flying and lifelink.\n−7: Sorin deals 13 damage to any target. You gain 13 life.";
    let loyalty = ActivatedAbilityDefinition::loyalty;
    // Looking is private; only a card Sorin's controller takes is revealed.
    let look = Effect::select_cards(
        ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(1))),
        CardPredicate::default(),
        0,
        EffectValue::Fixed(1),
        vec![
            Effect::Reveal {
                what: ObjectSelector::Selected,
            },
            Effect::move_to(ObjectSelector::Selected, ZoneType::Hand),
            Effect::LoseLife {
                player: PlayerSelector::You,
                amount: ObjectSelector::Moved.property(ObjectProperty::ManaValue, Aggregate::Sum),
            },
        ],
        Vec::new(),
    );
    single_faced(
        "vow.sorin_the_mirthless",
        "112394a6-7819-43b4-adad-f6900aff2936",
        PrintedCharacteristics {
            name: "Sorin the Mirthless".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}")),
            types: CardTypes::new([CardType::Planeswalker]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Sorin".into()],
            loyalty: Some(4),
            activated_abilities: vec![
                loyalty(1, vec![look]),
                loyalty(
                    -2,
                    vec![Effect::create_tokens(
                        "token.vampire_2_3_b_flying_lifelink",
                        1,
                    )],
                ),
                loyalty(
                    -7,
                    vec![
                        Effect::deal_damage(13, ObjectSelector::Target(TargetSpec::any_target())),
                        Effect::gain_life(13),
                    ],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn change_of_fortune() -> CardDefinition {
    single_faced(
        "vow.change_of_fortune",
        "31e09ecd-a8fc-45a6-a997-49b0fc5c88b9",
        sorcery(
            "Change of Fortune",
            "{3}{R}",
            vec![
                Effect::DiscardHand {
                    who: PlayerSelector::You,
                },
                Effect::draw_cards(EffectValue::this_turn_count(
                    PlayerSelector::You,
                    TurnCount::CardsDiscarded,
                )),
            ],
            "Discard your hand, then draw a card for each card you've discarded this turn.",
        ),
    )
}

fn honeymoon_hearse() -> CardDefinition {
    let text_box = "Trample\nTap two untapped creatures you control: This Vehicle becomes an artifact creature until end of turn.";
    single_faced(
        "vow.honeymoon_hearse",
        "04e491a1-b195-45bb-bf06-345eaee30b81",
        PrintedCharacteristics {
            name: "Honeymoon Hearse".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Vehicle".into()],
            power: Some(5),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Trample]),
            // Not crew: tapping creatures for this cost doesn't crew it.
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::tap(CardPredicate::creature(), 2)],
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

fn manaform_hellkite() -> CardDefinition {
    let text_box = "Flying\nWhenever you cast a noncreature spell, create an X/X red Dragon Illusion creature token with flying and haste, where X is the amount of mana spent to cast that spell. Exile that token at the beginning of the next end step.";
    let spent = || ObjectSelector::Triggering.property(ObjectProperty::ManaSpent, Aggregate::Sum);
    single_faced(
        "vow.manaform_hellkite",
        "52e59170-aa80-45e1-ad0d-ce4818e78d2a",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                intervening_if: None,
                program: vec![
                    Effect::create_sized_token(
                        "token.dragon_illusion_x_r_flying_haste",
                        spent(),
                        spent(),
                    ),
                    Effect::at_next_end_step(
                        ObjectSelector::CreatedThisWay,
                        vec![Effect::move_to(ObjectSelector::Remembered, ZoneType::Exile)],
                    ),
                ]
                .into(),
            }],
            ..creature(
                "Manaform Hellkite",
                "{2}{R}{R}",
                &["Dragon"],
                4,
                4,
                text_box,
            )
        },
    )
}

fn stensia_uprising() -> CardDefinition {
    let text_box = "At the beginning of your end step, create a 1/1 red Human creature token. Then if you control exactly thirteen permanents, you may sacrifice this enchantment. When you do, it deals 7 damage to any target.";
    single_faced(
        "vow.stensia_uprising",
        "832a58cd-804d-4c1a-b24e-478357873b93",
        PrintedCharacteristics {
            name: "Stensia Uprising".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: None,
                program: vec![
                    Effect::create_tokens("token.human_1_1_r", 1),
                    Effect::If {
                        condition: Condition::compare(
                            ObjectSelector::each_you_control(CardPredicate::permanent()).count(),
                            CompareOp::Eq,
                            13,
                        ),
                        then: vec![you_may(vec![
                            Effect::sacrifice_this(),
                            Effect::if_you_do(vec![Effect::WhenYouDo {
                                x: None,
                                program: vec![Effect::deal_damage(
                                    7,
                                    ObjectSelector::Target(TargetSpec::any_target()),
                                )]
                                .into(),
                            }]),
                        ])],
                        otherwise: Vec::new(),
                    },
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn glorious_sunrise() -> CardDefinition {
    let text_box = "At the beginning of combat on your turn, choose one —\n• Creatures you control get +1/+1 and gain trample until end of turn.\n• Target land gains \"{T}: Add {G}{G}{G}\" until end of turn.\n• Draw a card if you control a creature with power 3 or greater.\n• You gain 3 life.";
    let land = TargetSpec::permanent(CardPredicate::card_type(CardType::Land));
    single_faced(
        "vow.glorious_sunrise",
        "952bd18f-29f0-422e-a28e-4fc7ce21b9c9",
        PrintedCharacteristics {
            name: "Glorious Sunrise".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: TriggerProgram::Modes(Modes {
                    min: 0,
                    up_to: None,
                    unchosen: false,
                    unchosen_this_turn: false,
                    allow_repeat: false,
                    when_kicked: None,
                    costs: Vec::new(),
                    modes: vec![
                        Effect::pump_and_grant_until_end_of_turn(
                            ObjectSelector::each_you_control(CardPredicate::creature()),
                            1,
                            1,
                            Keyword::Trample,
                        ),
                        vec![Effect::until_end_of_turn(
                            ObjectSelector::Target(land),
                            Modification::GrantActivated(Box::new(ActivatedAbilityDefinition {
                                costs: vec![PaymentCost::source(How::Tapped)],
                                effects: vec![Effect::add_mana(Mana::parse("GGG"))],
                                ..Default::default()
                            })),
                        )],
                        vec![Effect::If {
                            condition: you_control_at_least(
                                1,
                                CardPredicate {
                                    min_power: Some(3),
                                    ..CardPredicate::creature()
                                },
                            ),
                            then: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                            otherwise: Vec::new(),
                        }],
                        vec![Effect::gain_life(3)],
                    ],
                }),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn ancient_lumberknot() -> CardDefinition {
    let text_box = "Each creature you control with toughness greater than its power assigns combat damage equal to its toughness rather than its power.";
    single_faced(
        "vow.ancient_lumberknot",
        "22264087-bac4-4746-b6ce-0d44cce163e6",
        PrintedCharacteristics {
            statics: vec![StaticAbility::CombatRule {
                scope: StaticScope::you_control(CardPredicate::creature()),
                rule: CombatRule::AssignDamageWithToughnessWhenGreater,
                condition: None,
            }],
            ..creature(
                "Ancient Lumberknot",
                "{2}{B}{G}",
                &["Treefolk"],
                1,
                4,
                text_box,
            )
        },
    )
}

fn wandering_mind() -> CardDefinition {
    let text_box = "Flying\nWhen this creature enters, look at the top six cards of your library. You may reveal a noncreature, nonland card from among them and put it into your hand. Put the rest on the bottom of your library in a random order.";
    single_faced(
        "vow.wandering_mind",
        "4b9a1096-6313-4245-be18-1588c219b842",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![Effect::look_at_top(
                6,
                CardPredicate::noncreature().and_not(CardPredicate::card_type(CardType::Land)),
                0,
                1,
                Effect::move_to(ObjectSelector::Selected, ZoneType::Hand),
                LibraryEnd::BottomRandom,
            )])],
            ..creature("Wandering Mind", "{1}{U}{R}", &["Horror"], 2, 1, text_box)
        },
    )
}

fn boarded_window() -> CardDefinition {
    let text_box = "Creatures attacking you get -1/-0.\nAt the beginning of each end step, if you were dealt 4 or more damage this turn, exile this artifact.";
    single_faced(
        "vow.boarded_window",
        "f02cf94c-94d3-4c4c-a7ae-b4d48ef5b14e",
        PrintedCharacteristics {
            name: "Boarded Window".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            statics: vec![StaticAbility::continuous(
                StaticScope::AttackingYou(CardPredicate::creature()),
                None,
                vec![Modification::pump(-1, 0)],
            )],
            abilities: vec![Ability::Triggered {
                intervening_if: Some(Condition::this_turn_at_least(
                    PlayerSelector::You,
                    TurnCount::DamageTaken,
                    4,
                )),
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::AnyPlayer),
                program: vec![Effect::exile(ObjectSelector::This)].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn screaming_swarm() -> CardDefinition {
    let text_box = "Flying\nWhenever you attack with one or more creatures, target player mills that many cards. (To mill a card, a player puts the top card of their library into their graveyard.)\n{2}{U}: Put this card from your graveyard into your library second from the top.";
    single_faced(
        "vow.screaming_swarm",
        "3c9faf98-11bb-4407-aec9-d0d43dbaba34",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(
                    TriggerSubject::you_control(CardPredicate::creature()),
                    Per::Batch,
                ),
                intervening_if: None,
                program: vec![Effect::MillCards {
                    count: EffectValue::TriggeringAmount,
                    target: Some(TargetSpec::player()),
                    player: None,
                }]
                .into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{U}"),
                zone: ActivationZone::Graveyard,
                effects: vec![Effect::put_in_library(
                    ObjectSelector::This,
                    LibraryEnd::FromTop(2),
                )],
                ..Default::default()
            }],
            ..creature(
                "Screaming Swarm",
                "{5}{U}",
                &["Bird", "Horror"],
                4,
                4,
                text_box,
            )
        },
    )
}

fn cartographers_survey() -> CardDefinition {
    let text_box = "Look at the top seven cards of your library. Put up to two land cards from among them onto the battlefield tapped. Put the rest on the bottom of your library in a random order.";
    single_faced(
        "vow.cartographers_survey",
        "b9a41cfc-f329-4e69-a785-835f69c7d2ba",
        PrintedCharacteristics {
            name: "Cartographer's Survey".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::look_at_top(
                7,
                CardPredicate::card_type(CardType::Land),
                0,
                2,
                Effect::put_onto_battlefield(ObjectSelector::Selected, true),
                LibraryEnd::BottomRandom,
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

// ---------------------------------------------------------------------------
// Commons: white, blue, black and artifacts
// ---------------------------------------------------------------------------

fn arm_the_cathars() -> CardDefinition {
    let text_box = "Until end of turn, target creature gets +3/+3, up to one other target creature gets +2/+2, and up to one other target creature gets +1/+1. Those creatures gain vigilance until end of turn.";
    let other = || TargetRequirement {
        relation: Some(TargetRelation::DistinctFromEarlier),
        ..TargetRequirement::up_to(1, TargetSpec::creature())
    };
    single_faced(
        "vow.arm_the_cathars",
        "2004a20c-e434-4691-8ef2-740846ce6a51",
        PrintedCharacteristics {
            name: "Arm the Cathars".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            targeting: vec![
                TargetRequirement::one(TargetSpec::creature()),
                other(),
                other(),
            ],
            spell_effects: vec![
                Effect::until_end_of_turn(
                    ObjectSelector::ClauseTarget(0),
                    Modification::pump(3, 3),
                ),
                Effect::until_end_of_turn(
                    ObjectSelector::ClauseTarget(1),
                    Modification::pump(2, 2),
                ),
                Effect::until_end_of_turn(
                    ObjectSelector::ClauseTarget(2),
                    Modification::pump(1, 1),
                ),
                Effect::until_end_of_turn(
                    ObjectSelector::AllTargets,
                    Modification::AddKeywords(Keywords::of(&[Keyword::Vigilance])),
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn piercing_light() -> CardDefinition {
    let text_box = "Piercing Light deals 2 damage to target attacking or blocking creature. Scry 1. (Look at the top card of your library. You may put that card on the bottom.)";
    single_faced(
        "vow.piercing_light",
        "54cc4e2b-1497-4788-afb4-9e42b7683b5a",
        PrintedCharacteristics {
            name: "Piercing Light".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::deal_damage(
                    2,
                    ObjectSelector::Target(TargetSpec::permanent(CardPredicate {
                        in_combat: true,
                        ..CardPredicate::creature()
                    })),
                ),
                Effect::Scry { count: 1 },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn sanctify() -> CardDefinition {
    single_faced(
        "vow.sanctify",
        "880e071a-6d6c-41c4-b2eb-c9e6626d0c7f",
        PrintedCharacteristics {
            name: "Sanctify".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::destroy(ObjectSelector::Target(TargetSpec::permanent(
                    CardPredicate {
                        card_types_any: vec![CardType::Artifact, CardType::Enchantment],
                        ..Default::default()
                    },
                ))),
                Effect::gain_life(3),
            ],
            text_box: "Destroy target artifact or enchantment. You gain 3 life.".into(),
            ..Default::default()
        },
    )
}

fn dreadlight_monstrosity() -> CardDefinition {
    let text_box = "Ward {2} (Whenever this creature becomes the target of a spell or ability an opponent controls, counter it unless that player pays {2}.)\n{3}{U}{U}: This creature can't be blocked this turn. Activate only if you own a card in exile.";
    let own_exiled = ObjectSelector::each(ObjectClause {
        whose: Whose::owned_by(Actor::You),
        ..ObjectClause::new(
            managym_state::zone::ZoneSet::single(ZoneType::Exile),
            CardPredicate::default(),
        )
    });
    single_faced(
        "vow.dreadlight_monstrosity",
        "16345278-7565-406b-a958-835081082bc8",
        PrintedCharacteristics {
            statics: vec![StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse(
                "{2}",
            )))],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{U}{U}"),
                restrictions: ActivationRestrictions {
                    condition: Some(Condition::compare(own_exiled.count(), CompareOp::Ge, 1)),
                    ..Default::default()
                },
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::Restriction(Restriction::CantBeBlocked),
                )],
                ..Default::default()
            }],
            ..creature(
                "Dreadlight Monstrosity",
                "{4}{U}{U}",
                &["Crab", "Horror"],
                5,
                5,
                text_box,
            )
        },
    )
}

fn scattered_thoughts() -> CardDefinition {
    let text_box = "Look at the top four cards of your library. Put two of those cards into your hand and the rest into your graveyard.";
    let rest = Effect::move_to(ObjectSelector::Unselected, ZoneType::Graveyard);
    single_faced(
        "vow.scattered_thoughts",
        "dc5c6675-6e0f-427d-9399-a6e7fc6215f1",
        PrintedCharacteristics {
            name: "Scattered Thoughts".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::select_cards(
                ObjectSelector::LibraryTop(Box::new(4.into())),
                CardPredicate::default(),
                2,
                2.into(),
                vec![
                    Effect::put_in_hand_unrevealed(ObjectSelector::Selected),
                    rest.clone(),
                ],
                vec![rest],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn serpentine_ambush() -> CardDefinition {
    let text_box = "Until end of turn, target creature becomes a blue Serpent with base power and toughness 5/5.";
    let target = || ObjectSelector::Target(TargetSpec::creature());
    single_faced(
        "vow.serpentine_ambush",
        "b8214b1c-29f8-4986-89ac-2d7fc929edf3",
        PrintedCharacteristics {
            name: "Serpentine Ambush".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Instant]),
            // Layers 4, 5 and 7b. It keeps its card types and other
            // non-creature subtypes (CR 205.1b).
            spell_effects: vec![
                Effect::until_end_of_turn(
                    target(),
                    Modification::SetCreatureTypes(vec!["Serpent".into()]),
                ),
                Effect::until_end_of_turn(
                    target(),
                    Modification::SetColors([Color::Blue].into_iter().collect()),
                ),
                Effect::until_end_of_turn(
                    target(),
                    Modification::SetBasePt {
                        power: Some(EffectValue::Fixed(5)),
                        toughness: Some(EffectValue::Fixed(5)),
                    },
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn thirst_for_discovery() -> CardDefinition {
    single_faced(
        "vow.thirst_for_discovery",
        "1ea179e9-9c0d-46c1-9ee8-60be68e1f79c",
        PrintedCharacteristics {
            name: "Thirst for Discovery".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::draw_cards(3.into()),
                Effect::OptionalPayment {
                    cost: PaymentCost::DiscardMatching(Box::new(CardPredicate::basic_land())),
                    if_paid: vec![],
                    if_declined: vec![Effect::Discard {
                        what: ObjectSelector::you(),
                        count: 2.into(),
                    }],
                },
            ],
            text_box:
                "Draw three cards. Then discard two cards unless you discard a basic land card."
                    .into(),
            ..Default::default()
        },
    )
}

fn bleed_dry() -> CardDefinition {
    let text_box = "Target creature gets -13/-13 until end of turn. If that creature would die this turn, exile it instead.";
    let target = || ObjectSelector::Target(TargetSpec::creature());
    single_faced(
        "vow.bleed_dry",
        "3db65755-f104-4de9-bcc9-0a4a7bc66b51",
        PrintedCharacteristics {
            name: "Bleed Dry".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::until_end_of_turn(target(), Modification::pump(-13, -13)),
                Effect::until_end_of_turn(
                    target(),
                    Modification::replacement(ReplacementEffect::exile_this_instead_of_dying()),
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn courier_bat() -> CardDefinition {
    let text_box = "Flying\nWhen this creature enters, if you gained life this turn, return up to one target creature card from your graveyard to your hand.";
    let returned = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    single_faced(
        "vow.courier_bat",
        "4d9a8dc7-1ee9-4731-bd72-3d02f4e7c6c4",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: managym_state::ability::Per::Object,
                },
                intervening_if: Some(Condition::this_turn_at_least(
                    PlayerSelector::You,
                    TurnCount::LifeGained,
                    1,
                )),
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, returned.clone()),
                    effects: vec![Effect::return_to_hand(ObjectSelector::Target(returned))],
                }]
                .into(),
            }],
            ..creature("Courier Bat", "{2}{B}", &["Bat"], 2, 2, text_box)
        },
    )
}

fn persistent_specimen() -> CardDefinition {
    single_faced(
        "vow.persistent_specimen",
        "f7baf973-3202-4fea-8861-a4a5ec228640",
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{2}{B}"),
                effects: vec![Effect::put_onto_battlefield(ObjectSelector::This, true)],
                ..Default::default()
            }],
            ..creature(
                "Persistent Specimen",
                "{B}",
                &["Skeleton"],
                1,
                1,
                "{2}{B}: Return this card from your graveyard to the battlefield tapped.",
            )
        },
    )
}

fn honored_heirloom() -> CardDefinition {
    single_faced(
        "vow.honored_heirloom",
        "d3390e4d-9137-40ff-b998-bdb19c90b7d5",
        PrintedCharacteristics {
            name: "Honored Heirloom".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::any_color_mana()],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{2}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::exile(ObjectSelector::Target(
                        TargetSpec::graveyard_card(CardPredicate::default()),
                    ))],
                    ..Default::default()
                },
            ],
            text_box:
                "{T}: Add one mana of any color.\n{2}, {T}: Exile target card from a graveyard."
                    .into(),
            ..Default::default()
        },
    )
}

fn lantern_of_the_lost() -> CardDefinition {
    let text_box = "When this artifact enters, exile target card from a graveyard.\n{1}, {T}, Exile this artifact: Exile all cards from all graveyards, then draw a card.";
    single_faced(
        "vow.lantern_of_the_lost",
        "c2303f11-2c82-44d5-893a-8e71dece7746",
        PrintedCharacteristics {
            name: "Lantern of the Lost".into(),
            mana_cost: Some(ManaCost::parse("{1}")),
            types: CardTypes::new([CardType::Artifact]),
            abilities: vec![Ability::enters(vec![Effect::exile(
                ObjectSelector::Target(TargetSpec::graveyard_card(CardPredicate::default())),
            )])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Exiled),
                ],
                effects: vec![
                    Effect::exile(ObjectSelector::graveyard(
                        Actor::AnyPlayer,
                        CardPredicate::default(),
                    )),
                    Effect::draw_cards(1.into()),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

// ---------------------------------------------------------------------------
// Commons: red, green and multicolor
// ---------------------------------------------------------------------------

fn ancestral_anger() -> CardDefinition {
    let text_box = "Target creature gains trample and gets +X/+0 until end of turn, where X is 1 plus the number of cards named Ancestral Anger in your graveyard.\nDraw a card.";
    let target = || ObjectSelector::Target(TargetSpec::creature());
    // Counted as it resolves: this spell is on the stack, not in the graveyard.
    let copies = ObjectSelector::graveyard(
        Actor::You,
        CardPredicate {
            named: Some("Ancestral Anger".into()),
            ..Default::default()
        },
    )
    .count();
    single_faced(
        "vow.ancestral_anger",
        "5dee47ab-d603-4346-97f4-a25dc3f47765",
        PrintedCharacteristics {
            name: "Ancestral Anger".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::until_end_of_turn(
                    target(),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                ),
                Effect::until_end_of_turn(
                    target(),
                    Modification::ModifyPt {
                        power: EffectValue::Fixed(1).plus(copies),
                        toughness: EffectValue::Fixed(0),
                    },
                ),
                Effect::draw_cards(1.into()),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn daybreak_combatants() -> CardDefinition {
    let text_box = "Haste (This creature can attack and {T} as soon as it comes under your control.)\nWhen this creature enters, target creature gets +2/+0 until end of turn.";
    single_faced(
        "vow.daybreak_combatants",
        "8697a861-0f67-4ed3-bed8-f264fc78565e",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Haste]),
            abilities: vec![Ability::enters(vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                Modification::pump(2, 0),
            )])],
            ..creature(
                "Daybreak Combatants",
                "{2}{R}",
                &["Human", "Warrior"],
                2,
                2,
                text_box,
            )
        },
    )
}

fn end_the_festivities() -> CardDefinition {
    let text_box = "End the Festivities deals 1 damage to each opponent and each creature and planeswalker they control.";
    single_faced(
        "vow.end_the_festivities",
        "bec748e6-7245-4a71-aeee-cefed8346948",
        PrintedCharacteristics {
            name: "End the Festivities".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            // One damage event to the players and permanents (CR 120.2).
            spell_effects: vec![Effect::Simultaneously {
                effects: vec![
                    Effect::DealDamageToPlayer {
                        player: PlayerSelector::EachOpponent,
                        amount: EffectValue::Fixed(1),
                        by: None,
                    },
                    Effect::deal_damage(
                        1,
                        ObjectSelector::each(ObjectClause::permanent_opponent_controls(
                            CardPredicate::creature_or_planeswalker(),
                        )),
                    ),
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn flame_blessed_bolt() -> CardDefinition {
    let text_box = "Flame-Blessed Bolt deals 2 damage to target creature or planeswalker. If that creature or planeswalker would die this turn, exile it instead.";
    let target = || {
        ObjectSelector::Target(TargetSpec::permanent(
            CardPredicate::creature_or_planeswalker(),
        ))
    };
    single_faced(
        "vow.flame_blessed_bolt",
        "b1771a8f-7bea-4bb0-9949-566ee6613b93",
        PrintedCharacteristics {
            name: "Flame-Blessed Bolt".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::deal_damage(2, target()),
                Effect::until_end_of_turn(
                    target(),
                    Modification::replacement(ReplacementEffect::exile_this_instead_of_dying()),
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn frenzied_devils() -> CardDefinition {
    single_faced(
        "vow.frenzied_devils",
        "b7912206-6de3-4085-b5f6-a2e90ea55b90",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Haste]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                intervening_if: None,
                program: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(2, 2),
                )].into(),
            }],
            ..creature(
                "Frenzied Devils",
                "{4}{R}",
                &["Devil"],
                3,
                3,
                "Haste\nWhenever you cast a noncreature spell, this creature gets +2/+2 until end of turn.",
            )
        },
    )
}

fn kessig_flamebreather() -> CardDefinition {
    single_faced(
        "vow.kessig_flamebreather",
        "303ad78a-b02a-44dc-afe6-7f95781a5062",
        PrintedCharacteristics {
            abilities: vec![noncreature_spell_pings(1)],
            ..creature(
                "Kessig Flamebreather",
                "{1}{R}",
                &["Human", "Shaman"],
                1,
                3,
                "Whenever you cast a noncreature spell, this creature deals 1 damage to each opponent.",
            )
        },
    )
}

fn pyre_spawn() -> CardDefinition {
    single_faced(
        "vow.pyre_spawn",
        "80255777-de00-4ffa-a8a0-f522bf4198fb",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: None,
                program: vec![Effect::deal_damage(
                    3,
                    ObjectSelector::Target(TargetSpec::any_target()),
                )]
                .into(),
            }],
            ..creature(
                "Pyre Spawn",
                "{4}{R}{R}",
                &["Elemental"],
                6,
                4,
                "When this creature dies, it deals 3 damage to any target.",
            )
        },
    )
}

fn bramble_wurm() -> CardDefinition {
    let text_box = "Reach, trample\nWhen this creature enters, you gain 5 life.\n{2}{G}, Exile this card from your graveyard: You gain 5 life.";
    single_faced(
        "vow.bramble_wurm",
        "8f16f137-4ceb-469c-a381-e575d58f456b",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Trample]),
            abilities: vec![Ability::enters(vec![Effect::gain_life(5)])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                mana_cost: ManaCost::parse("{2}{G}"),
                costs: vec![PaymentCost::source(How::Exiled)],
                effects: vec![Effect::gain_life(5)],
                ..Default::default()
            }],
            ..creature("Bramble Wurm", "{6}{G}", &["Wurm"], 7, 6, text_box)
        },
    )
}

fn crawling_infestation() -> CardDefinition {
    let text_box = "At the beginning of your upkeep, you may mill two cards. (You may put the top two cards of your library into your graveyard.)\nWhenever one or more creature cards are put into your graveyard from anywhere during your turn, create a 1/1 green Insect creature token. This ability triggers only once each turn.";
    single_faced(
        "vow.crawling_infestation",
        "0ab55dae-5393-4356-9f81-66d6ea5d23c0",
        PrintedCharacteristics {
            name: "Crawling Infestation".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                    intervening_if: None,
                    program: vec![Effect::choose_one(vec![
                        vec![Effect::MillCards {
                            count: EffectValue::Fixed(2),
                            target: None,
                            player: None,
                        }],
                        vec![],
                    ])]
                    .into(),
                },
                // A batch of creature cards is one event per card; triggering
                // once each turn makes "one or more" a single token.
                Ability::Triggered {
                    condition: TriggerCondition::OnceEachTurn {
                        condition: Box::new(TriggerCondition::ActiveIf {
                            active_if: Condition::YourTurn,
                            condition: Box::new(TriggerCondition::PutIntoGraveyard {
                                whose: Actor::You,
                                predicate: CardPredicate::creature(),
                                except_from: None,
                                per: managym_state::ability::Per::Object,
                            }),
                        }),
                    },
                    intervening_if: None,
                    program: vec![Effect::create_tokens("token.insect_1_1_g", 1)].into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn dawnhart_disciple() -> CardDefinition {
    single_faced(
        "vow.dawnhart_disciple",
        "c4bb669c-155e-4002-ba55-7e901760c0e8",
        PrintedCharacteristics {
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(CardPredicate::subtype("Human")),
                vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(1, 1),
                )],
            )],
            ..creature(
                "Dawnhart Disciple",
                "{1}{G}",
                &["Human", "Warlock"],
                2,
                2,
                "Whenever another Human you control enters, this creature gets +1/+1 until end of turn.",
            )
        },
    )
}

fn massive_might() -> CardDefinition {
    single_faced(
        "vow.massive_might",
        "3a5cd50b-4825-4d85-b0f9-e2a51d2a7df1",
        PrintedCharacteristics {
            name: "Massive Might".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: Effect::pump_and_grant_until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                2,
                2,
                Keyword::Trample,
            ),
            text_box: "Target creature gets +2/+2 and gains trample until end of turn.".into(),
            ..Default::default()
        },
    )
}

fn reclusive_taxidermist() -> CardDefinition {
    let text_box = "This creature gets +3/+2 as long as there are four or more creature cards in your graveyard.\n{T}: Add one mana of any color.";
    let creature_cards = ObjectSelector::graveyard(Actor::You, CardPredicate::creature()).count();
    single_faced(
        "vow.reclusive_taxidermist",
        "10edf37a-ee35-491d-b83a-39035f7df65a",
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                Some(Condition::at_least(creature_cards, 4)),
                vec![Modification::pump(3, 2)],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::any_color_mana()],
                ..Default::default()
            }],
            ..creature(
                "Reclusive Taxidermist",
                "{1}{G}",
                &["Human", "Druid"],
                1,
                2,
                text_box,
            )
        },
    )
}

fn retrieve() -> CardDefinition {
    let text_box = "Return up to one target creature card and up to one target noncreature permanent card from your graveyard to your hand. Exile Retrieve.";
    let card =
        |predicate| TargetRequirement::up_to(1, TargetSpec::graveyard_card_you_own(predicate));
    single_faced(
        "vow.retrieve",
        "9e997f78-22a2-4b66-ac10-1adc9a72ce3b",
        PrintedCharacteristics {
            name: "Retrieve".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            targeting: vec![
                card(CardPredicate::creature()),
                card(CardPredicate::permanent().and_not(CardPredicate::creature())),
            ],
            spell_effects: vec![
                Effect::return_to_hand(ObjectSelector::AllTargets),
                Effect::exile(ObjectSelector::This),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn spiked_ripsaw() -> CardDefinition {
    let text_box = "Equipped creature gets +3/+3.\nWhenever equipped creature attacks, you may sacrifice a Forest. If you do, that creature gains trample until end of turn.\nEquip {3} ({3}: Attach to target creature you control. Equip only as a sorcery.)";
    single_faced(
        "vow.spiked_ripsaw",
        "241e95ec-b630-4492-be1d-f66aa19889e5",
        PrintedCharacteristics {
            name: "Spiked Ripsaw".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::pump(3, 3)],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::Attached, Per::Object),
                intervening_if: None,
                program: vec![
                    Effect::may_sacrifice(CardPredicate::subtype("Forest"), false),
                    Effect::if_you_do(vec![Effect::until_end_of_turn(
                        ObjectSelector::Triggering,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                    )]),
                ]
                .into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{3}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn spore_crawler() -> CardDefinition {
    single_faced(
        "vow.spore_crawler",
        "628dbc4c-3640-44a9-8439-873103989409",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: None,
                program: vec![Effect::draw_cards(1.into())].into(),
            }],
            ..creature(
                "Spore Crawler",
                "{2}{G}",
                &["Fungus"],
                3,
                2,
                "When this creature dies, draw a card.",
            )
        },
    )
}

fn toxic_scorpion() -> CardDefinition {
    let text_box = "Deathtouch\nWhen this creature enters, another target creature you control gains deathtouch until end of turn.";
    single_faced(
        "vow.toxic_scorpion",
        "4cfca481-cf2d-435d-b4b6-07b1fe2a8e5d",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::another(TargetSpec::creature_you_control()),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature_you_control()),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Deathtouch])),
                )],
            }])],
            ..creature("Toxic Scorpion", "{1}{G}", &["Scorpion"], 1, 1, text_box)
        },
    )
}

fn witchs_web() -> CardDefinition {
    let target = ObjectSelector::Target(TargetSpec::creature());
    let mut effects =
        Effect::pump_and_grant_until_end_of_turn(target.clone(), 3, 3, Keyword::Reach);
    effects.push(Effect::untap(target));
    single_faced(
        "vow.witchs_web",
        "0d021207-76be-4bc9-bb71-df991a04d8d8",
        PrintedCharacteristics {
            name: "Witch's Web".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: effects,
            text_box: "Target creature gets +3/+3 and gains reach until end of turn. Untap it."
                .into(),
            ..Default::default()
        },
    )
}

fn vilespawn_spider() -> CardDefinition {
    let text_box = "Reach\nAt the beginning of your upkeep, mill a card. (Put the top card of your library into your graveyard.)\n{2}{G}{U}, {T}, Sacrifice this creature: Create a 1/1 green Insect creature token for each creature card in your graveyard. Activate only as a sorcery.";
    single_faced(
        "vow.vilespawn_spider",
        "6ad9ae64-6526-4747-9b0c-77d113f58c33",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Reach]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                program: vec![Effect::MillCards {
                    count: EffectValue::Fixed(1),
                    target: None,
                    player: None,
                }]
                .into(),
            }],
            // Counted as it resolves, after the sacrifice put this card into
            // the graveyard.
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{G}{U}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                ],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::create_tokens(
                    "token.insect_1_1_g",
                    ObjectSelector::graveyard(Actor::You, CardPredicate::creature()).count(),
                )],
                ..Default::default()
            }],
            ..creature("Vilespawn Spider", "{G}{U}", &["Spider"], 2, 3, text_box)
        },
    )
}
