//! Secrets of Strixhaven.
use super::enters_prepared;
use managym_cards_shared::{
    lightning_bolt_printed, seething_song_printed, swords_to_plowshares_printed,
};
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, BoundController, CompareOp, Condition, Effect, EffectValue,
        LibraryEnd, Modes, ObjectClause, ObjectProperty, ObjectSelector, PaymentCost, Per,
        PlayerQuantity, PlayerSelector, SpellTargetFilter, SpellTargetQuantifier,
        TargetRequirement, TargetSpec, TriggerCondition, TriggerProgram, TriggerSubject, TurnCount,
        TurnStep, Whose,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, ActivationZone, AdditionalCost,
        CardDefinition, CardType, CardTypes, EntryScope, InsetSpell, Keyword, Keywords,
        ManaAbility, PrintedCharacteristics, ReplacementEffect, Restriction, StaticAbility,
        StaticContinuous, StaticScope, TapCost,
    },
    cost_modification::{CostModification, CostSubject, CostTarget},
    effect::Modification,
    mana::{Mana, ManaCost},
    payment::{How, Toward},
    permanent::CounterKind,
    permission::PlayDuration,
    predicate::CardPredicate,
    zone::ZoneType,
};
pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        moment_of_reckoning(),
        embrace_the_paradox(),
        stress_dream(),
        visionarys_dance(),
        borrowed_knowledge(),
        steal_the_show(),
        colossus_of_the_blood_age(),
        mind_roots(),
        planar_engineering(),
        pox_plague(),
        end_of_the_hunt(),
        erode(),
        dinas_guidance(),
        flow_state(),
        divergent_equation(),
        mind_into_matter(),
        page_loose_leaf(),
        practiced_offense(),
        run_behind(),
        stirring_honormancer(),
        zimones_experiment(),
        glorious_decay(),
        proctors_gaze(),
        traumatic_critique(),
        cost_of_brilliance(),
        dissection_practice(),
        homesickness(),
        render_speechless(),
        vibrant_outburst(),
        imperious_inkmage(),
        muses_encouragement(),
        wild_hypothesis(),
        lorehold_charm(),
        prismari_charm(),
        quandrix_charm(),
        witherbloom_charm(),
        silverquill_charm(),
        artistic_process(),
        heated_argument(),
        splatter_technique(),
        geometers_arthropod(),
        paradox_surveyor(),
        matterbending_mage(),
        mathemagics(),
        brush_off(),
        ajanis_response(),
        fix_whats_broken(),
        vicious_rivalry(),
        orysa_tide_choreographer(),
        witherbloom_the_balancer(),
        group_project(),
        molten_note(),
        pterafractyl(),
        slumbering_trudge(),
        soaring_stoneglider(),
        biblioplex_tomekeeper(),
        harmonized_trio(),
        joined_researchers(),
        abigale_poet_laureate(),
        emeritus_of_abundance(),
        emeritus_of_truce(),
        emeritus_of_conflict(),
        encouraging_aviator(),
        scathing_shadelock(),
        tam_observant_sequencer(),
        skycoach_waypoint(),
        adventurous_eater(),
        vastlands_scavenger(),
        pigment_wrangler(),
        jadzi_steward_of_fate(),
        elite_interceptor(),
        blazing_firesinger(),
        campus_composer(),
        cheerful_osteomancer(),
        goblin_glasswright(),
        honorbound_page(),
        infirmary_healer(),
        landscape_painter(),
        maelstrom_artisan(),
        quill_blade_laureate(),
        skycoach_conductor(),
        spellbook_seeker(),
        strife_scholar(),
        studious_first_year(),
        sanar_unfinished_genius(),
        arcane_omens(),
        archaic_s_agony(),
        magmablood_archaic(),
        rancorous_archaic(),
        snarl_song(),
        sundering_archaic(),
        together_as_one(),
        transcendent_archaic(),
        wildgrowth_archaic(),
        emeritus_of_ideation(),
        emeritus_of_woe(),
        grave_researcher(),
        kirol_history_buff(),
        leech_collector(),
        lluwen_exchange_student(),
        scheming_silvertongue(),
        spiritcall_enthusiast(),
        ambitious_augmenter(),
        berta_wise_extrapolator(),
        cuboid_colony(),
        fractal_tender(),
        hungry_graffalon(),
        pensive_professor(),
        tester_of_the_tangential(),
        textbook_tabulator(),
        topiary_lecturer(),
        colorstorm_stallion(),
        deluge_virtuoso(),
        elemental_mascot(),
        exhibition_tidecaller(),
        expressive_firedancer(),
        molten_core_maestro(),
        muse_seeker(),
        spectacular_skywhale(),
        tackle_artist(),
        thunderdrum_soloist(),
        efflorescence(),
        follow_the_lumarets(),
        foolish_fate(),
        lumaret_s_favor(),
        moseo_vein_s_new_dean(),
        old_growth_educator(),
        poisoner_s_apprentice(),
        tenured_concocter(),
        thornfist_striker(),
        tragedy_feaster(),
        ulna_alley_shopkeep(),
        withering_curse(),
        conciliator_s_duelist(),
        forum_necroscribe(),
        graduation_day(),
        informed_inkwright(),
        inkling_mascot(),
        inkshape_demonstrator(),
        lecturing_scornmage(),
        melancholic_poet(),
        rehearsed_debater(),
        scolding_administrator(),
        snooping_page(),
        stirring_hopesinger(),
    ]
}

fn skycoach_waypoint() -> CardDefinition {
    let text = "{T}: Add {C}.\n{3}, {T}: Target creature becomes prepared. (Only creatures with prepare spells can become prepared.)";
    CardDefinition {
        key: "sos.skycoach_waypoint",
        scryfall_id: "6747657b-5ce4-4dbd-b924-ca1f7119faf7",
        printed: PrintedCharacteristics {
            name: "Skycoach Waypoint".into(),
            types: CardTypes::new([CardType::Land]),
            text_box: text.into(),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("C"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                mana_cost: ManaCost::parse("{3}"),
                effects: vec![Effect::Prepare {
                    what: ObjectSelector::Target(TargetSpec::creature()),
                }],
                ..Default::default()
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn adventurous_eater() -> CardDefinition {
    let text = "This creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "sos.adventurous_eater",
        scryfall_id: "d40cc7da-c731-418e-8547-7033d1939450",
        printed: PrintedCharacteristics {
            name: "Adventurous Eater".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            text_box: text.into(),
            subtypes: vec!["Human".into(), "Warlock".into()],
            power: Some(3),
            toughness: Some(2),
            ..enters_prepared(have_a_bite())
        },
        ..Default::default()
    }
}

fn blazing_firesinger() -> CardDefinition {
    let text = "This creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "sos.blazing_firesinger",
        scryfall_id: "3ba971e7-0b7a-4750-896f-7cf063e66b2a",
        printed: PrintedCharacteristics {
            name: "Blazing Firesinger".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            text_box: text.into(),
            subtypes: vec!["Dwarf".into(), "Bard".into()],
            power: Some(2),
            toughness: Some(3),
            ..enters_prepared(seething_song_printed())
        },
        ..Default::default()
    }
}

fn campus_composer() -> CardDefinition {
    let text = "Ward {2}\nThis creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "sos.campus_composer",
        scryfall_id: "fac8ac39-ecb4-4142-bf37-131c65660a9b",
        printed: PrintedCharacteristics {
            name: "Campus Composer".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            text_box: text.into(),
            subtypes: vec!["Merfolk".into(), "Bard".into()],
            power: Some(3),
            toughness: Some(4),
            statics: vec![StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse(
                "{2}",
            )))],
            ..enters_prepared(aqueous_aria())
        },
        ..Default::default()
    }
}

fn cheerful_osteomancer() -> CardDefinition {
    let text = "This creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "sos.cheerful_osteomancer",
        scryfall_id: "3c34660c-25e3-4ff5-9b2b-5554ded2bcc3",
        printed: PrintedCharacteristics {
            name: "Cheerful Osteomancer".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            text_box: text.into(),
            subtypes: vec!["Orc".into(), "Warlock".into()],
            power: Some(4),
            toughness: Some(2),
            ..enters_prepared(raise_dead())
        },
        ..Default::default()
    }
}

fn goblin_glasswright() -> CardDefinition {
    let text = "This creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "sos.goblin_glasswright",
        scryfall_id: "c85c5f06-dd31-4e2c-97be-2f64d65069ea",
        printed: PrintedCharacteristics {
            name: "Goblin Glasswright".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            text_box: text.into(),
            subtypes: vec!["Goblin".into(), "Sorcerer".into()],
            power: Some(2),
            toughness: Some(2),
            ..enters_prepared(craft_with_pride())
        },
        ..Default::default()
    }
}

fn honorbound_page() -> CardDefinition {
    let text = "First strike\nThis creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "sos.honorbound_page",
        scryfall_id: "79a70863-860f-4a7b-9cb2-d3546b689d44",
        printed: PrintedCharacteristics {
            name: "Honorbound Page".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            text_box: text.into(),
            subtypes: vec!["Cat".into(), "Cleric".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::FirstStrike]),
            ..enters_prepared(forum_s_favor())
        },
        ..Default::default()
    }
}

fn infirmary_healer() -> CardDefinition {
    let text = "This creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "sos.infirmary_healer",
        scryfall_id: "911442e3-3003-4683-a766-e791e9553667",
        printed: PrintedCharacteristics {
            name: "Infirmary Healer".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            text_box: text.into(),
            subtypes: vec!["Cat".into(), "Cleric".into()],
            power: Some(2),
            toughness: Some(3),
            ..enters_prepared(stream_of_life())
        },
        ..Default::default()
    }
}

fn landscape_painter() -> CardDefinition {
    let text = "This creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "sos.landscape_painter",
        scryfall_id: "c0bd30c4-3cdf-4eda-8be5-0fb5e5ddddbf",
        printed: PrintedCharacteristics {
            name: "Landscape Painter".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            text_box: text.into(),
            subtypes: vec!["Merfolk".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(1),
            ..enters_prepared(vibrant_idea())
        },
        ..Default::default()
    }
}

fn maelstrom_artisan() -> CardDefinition {
    let text = "Haste\nThis creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "sos.maelstrom_artisan",
        scryfall_id: "5c88391d-271f-4021-a5d9-158ebc1e6357",
        printed: PrintedCharacteristics {
            name: "Maelstrom Artisan".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{R}")),
            text_box: text.into(),
            subtypes: vec!["Minotaur".into(), "Sorcerer".into()],
            power: Some(3),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Haste]),
            ..enters_prepared(rocket_volley())
        },
        ..Default::default()
    }
}

fn quill_blade_laureate() -> CardDefinition {
    let text = "Double strike\nThis creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "sos.quill_blade_laureate",
        scryfall_id: "62a47835-5719-48c4-a740-a0c5f00dce11",
        printed: PrintedCharacteristics {
            name: "Quill-Blade Laureate".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            text_box: text.into(),
            subtypes: vec!["Human".into(), "Cleric".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::DoubleStrike]),
            ..enters_prepared(twofold_intent())
        },
        ..Default::default()
    }
}

fn skycoach_conductor() -> CardDefinition {
    let text = "Flash\nFlying, vigilance\nThis creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "sos.skycoach_conductor",
        scryfall_id: "4ecbca71-9a1d-44c5-b709-d6f565941d5e",
        printed: PrintedCharacteristics {
            name: "Skycoach Conductor".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            text_box: text.into(),
            subtypes: vec!["Bird".into(), "Pilot".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance, Keyword::Flash]),
            ..enters_prepared(all_aboard())
        },
        ..Default::default()
    }
}

fn spellbook_seeker() -> CardDefinition {
    let text = "Flying\nThis creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "sos.spellbook_seeker",
        scryfall_id: "cc44eaa4-59a4-419e-b1d1-d92f354ff588",
        printed: PrintedCharacteristics {
            name: "Spellbook Seeker".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            text_box: text.into(),
            subtypes: vec!["Bird".into(), "Wizard".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            ..enters_prepared(careful_study())
        },
        ..Default::default()
    }
}

fn strife_scholar() -> CardDefinition {
    let text = "Ward—Pay 2 life.\nThis creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "sos.strife_scholar",
        scryfall_id: "8de79312-2046-425e-9919-49afe19be81b",
        printed: PrintedCharacteristics {
            name: "Strife Scholar".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            text_box: text.into(),
            subtypes: vec!["Orc".into(), "Sorcerer".into()],
            power: Some(3),
            toughness: Some(2),
            statics: vec![StaticAbility::Ward(PaymentCost::Life(2))],
            ..enters_prepared(awaken_the_ages())
        },
        ..Default::default()
    }
}

fn studious_first_year() -> CardDefinition {
    let text = "This creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "sos.studious_first_year",
        scryfall_id: "24f888dd-785c-4089-a89c-03f9080130ed",
        printed: PrintedCharacteristics {
            name: "Studious First-Year".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            text_box: text.into(),
            subtypes: vec!["Bear".into(), "Wizard".into()],
            power: Some(1),
            toughness: Some(1),
            ..enters_prepared(rampant_growth())
        },
        ..Default::default()
    }
}

fn have_a_bite() -> PrintedCharacteristics {
    let text = "Put a +1/+1 counter on target creature. You gain 1 life.";
    PrintedCharacteristics {
        name: "Have a Bite".into(),
        mana_cost: Some(ManaCost::parse("{B}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: text.into(),
        spell_effects: vec![
            Effect::put_counters(
                ObjectSelector::Target(TargetSpec::creature()),
                CounterKind::PlusOnePlusOne,
                1,
            ),
            Effect::gain_life(1),
        ],
        ..Default::default()
    }
}

fn aqueous_aria() -> PrintedCharacteristics {
    let text = "Create a 3/3 blue and red Elemental creature token with flying.";
    PrintedCharacteristics {
        name: "Aqueous Aria".into(),
        mana_cost: Some(ManaCost::parse("{4}{U}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: text.into(),
        spell_effects: vec![Effect::create_tokens("token.blue_red_elemental", 1)],
        ..Default::default()
    }
}

fn raise_dead() -> PrintedCharacteristics {
    let text = "Return target creature card from your graveyard to your hand.";
    PrintedCharacteristics {
        name: "Raise Dead".into(),
        mana_cost: Some(ManaCost::parse("{B}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: text.into(),
        spell_effects: vec![Effect::return_to_hand(ObjectSelector::Target(
            TargetSpec::graveyard_card_you_own(CardPredicate::creature()),
        ))],
        ..Default::default()
    }
}

fn craft_with_pride() -> PrintedCharacteristics {
    let text = "Create a Treasure token. (It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")";
    PrintedCharacteristics {
        name: "Craft with Pride".into(),
        mana_cost: Some(ManaCost::parse("{R}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: text.into(),
        spell_effects: vec![Effect::create_tokens("token.treasure", 1)],
        ..Default::default()
    }
}

fn forum_s_favor() -> PrintedCharacteristics {
    let text = "Target creature gets +1/+0 and gains flying until end of turn.";
    PrintedCharacteristics {
        name: "Forum's Favor".into(),
        mana_cost: Some(ManaCost::parse("{W}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: text.into(),
        spell_effects: vec![
            Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                Modification::pump(1, 0),
            ),
            Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
            ),
        ],
        ..Default::default()
    }
}

fn stream_of_life() -> PrintedCharacteristics {
    let text = "Target player gains X life.";
    PrintedCharacteristics {
        name: "Stream of Life".into(),
        mana_cost: Some(ManaCost::parse("{X}{G}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: text.into(),
        spell_effects: vec![Effect::ForPlayer {
            player: PlayerSelector::Target(Box::new(TargetSpec::player())),
            effects: vec![Effect::gain_life(EffectValue::X)],
        }],
        ..Default::default()
    }
}

fn vibrant_idea() -> PrintedCharacteristics {
    let text = "Draw two cards.";
    PrintedCharacteristics {
        name: "Vibrant Idea".into(),
        mana_cost: Some(ManaCost::parse("{4}{U}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: text.into(),
        spell_effects: vec![Effect::draw_cards(2.into())],
        ..Default::default()
    }
}

fn rocket_volley() -> PrintedCharacteristics {
    let text = "Destroy target nonbasic land.";
    PrintedCharacteristics {
        name: "Rocket Volley".into(),
        mana_cost: Some(ManaCost::parse("{1}{R}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: text.into(),
        spell_effects: vec![Effect::destroy(ObjectSelector::Target(
            TargetSpec::permanent(CardPredicate::nonbasic_land()),
        ))],
        ..Default::default()
    }
}

fn twofold_intent() -> PrintedCharacteristics {
    PrintedCharacteristics {
        name: "Twofold Intent".into(),
        mana_cost: Some(ManaCost::parse("{1}{W}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: "Target creature gets +1/+0 and gains double strike until end of turn.".into(),
        spell_effects: vec![
            Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                Modification::pump(1, 0),
            ),
            Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                Modification::AddKeywords(Keywords::of(&[Keyword::DoubleStrike])),
            ),
        ],
        ..Default::default()
    }
}

fn all_aboard() -> PrintedCharacteristics {
    let text = "Exile target non-Pilot creature you control, then return that card to the battlefield under its owner's control.";
    PrintedCharacteristics {
        name: "All Aboard".into(),
        mana_cost: Some(ManaCost::parse("{U}")),
        types: CardTypes::new([CardType::Instant]),
        text_box: text.into(),
        spell_effects: vec![
            Effect::move_to(
                ObjectSelector::Target(TargetSpec::permanent_you_control(
                    CardPredicate::creature().and_not(CardPredicate::subtype("Pilot")),
                )),
                ZoneType::Exile,
            ),
            Effect::Move {
                unrevealed: false,
                face_down: false,
                what: ObjectSelector::Moved,
                to: ZoneType::Battlefield,
                under: Some(PlayerSelector::Owner),
                tapped: false,
                transformed: false,
                attacking: false,
                with_counter: None,
                entry_modifications: Vec::new(),
                linked: None,
                attacking_player: None,
                attach_to: None,
                library_end: None,
            },
        ],
        ..Default::default()
    }
}

fn careful_study() -> PrintedCharacteristics {
    let text = "Draw two cards, then discard two cards.";
    PrintedCharacteristics {
        name: "Careful Study".into(),
        mana_cost: Some(ManaCost::parse("{U}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: text.into(),
        spell_effects: vec![
            Effect::draw_cards(2.into()),
            Effect::Discard {
                what: ObjectSelector::you(),
                count: 2.into(),
            },
        ],
        ..Default::default()
    }
}

fn awaken_the_ages() -> PrintedCharacteristics {
    let text = "Create two 2/2 red and white Spirit creature tokens.";
    PrintedCharacteristics {
        name: "Awaken the Ages".into(),
        mana_cost: Some(ManaCost::parse("{5}{R}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: text.into(),
        spell_effects: vec![Effect::create_tokens("token.red_white_spirit", 2)],
        ..Default::default()
    }
}

fn rampant_growth() -> PrintedCharacteristics {
    let text = "Search your library for a basic land card, put that card onto the battlefield tapped, then shuffle.";
    PrintedCharacteristics {
        name: "Rampant Growth".into(),
        mana_cost: Some(ManaCost::parse("{1}{G}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: text.into(),
        spell_effects: vec![Effect::search_library(
            CardPredicate::basic_land(),
            1.into(),
            vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
        )],
        ..Default::default()
    }
}

fn elite_interceptor() -> CardDefinition {
    use managym_state::ability::TargetRequirement;
    let text = "This creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    let creature = ObjectSelector::Target(TargetSpec::creature());
    let rejoinder = PrintedCharacteristics {
        name: "Rejoinder".into(),
        mana_cost: Some(ManaCost::parse("{1}{W}")),
        types: CardTypes::new([CardType::Sorcery]),
        targeting: vec![TargetRequirement::one(TargetSpec::creature())],
        spell_effects: vec![
            Effect::choose_one(vec![
                vec![Effect::Tap {
                    what: creature.clone(),
                }],
                vec![Effect::Untap { what: creature }],
                vec![],
            ]),
            Effect::draw_cards(1.into()),
        ],
        text_box: "You may tap or untap target creature.\nDraw a card.".into(),
        ..Default::default()
    };
    CardDefinition {
        key: "sos.elite_interceptor",
        scryfall_id: "2970683e-e69c-42cb-a067-34abd56fb42b",
        printed: PrintedCharacteristics {
            name: "Elite Interceptor".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            subtypes: vec!["Human".into(), "Wizard".into()],
            power: Some(1),
            toughness: Some(2),
            text_box: text.into(),
            ..enters_prepared(rejoinder)
        },
        ..Default::default()
    }
}

fn jadzi_steward_of_fate() -> CardDefinition {
    let text = "Jadzi enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)\nWhen Jadzi enters, draw two cards, then discard two cards.";
    let spell_text = "Create X 0/0 green and blue Fractal creature tokens, then put X +1/+1 counters on each Fractal you control.";
    CardDefinition {
        key: "sos.jadzi_steward_of_fate",
        scryfall_id: "a95b6baf-01e6-49c3-9a26-394b127d53c3",
        printed: PrintedCharacteristics {
            name: "Jadzi, Steward of Fate".into(),
            supertypes: vec!["Legendary".into()],
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            subtypes: vec!["Human".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(4),
            abilities: vec![Ability::enters(vec![
                Effect::draw_cards(2.into()),
                Effect::Discard {
                    what: ObjectSelector::you(),
                    count: 2.into(),
                },
            ])],
            text_box: text.into(),
            ..enters_prepared(PrintedCharacteristics {
                name: "Oracle's Gift".into(),
                mana_cost: Some(ManaCost::parse("{X}{X}{U}")),
                types: CardTypes::new([CardType::Sorcery]),
                text_box: spell_text.into(),
                spell_effects: vec![
                    Effect::create_tokens("token.fractal", EffectValue::X),
                    Effect::put_counters(
                        ObjectSelector::each_you_control(CardPredicate::subtype("Fractal")),
                        CounterKind::PlusOnePlusOne,
                        EffectValue::X,
                    ),
                ],
                ..Default::default()
            })
        },
        ..Default::default()
    }
}

fn pigment_wrangler() -> CardDefinition {
    let text = "Flying\nThis creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    let spell_text = "When you next cast an instant or sorcery spell this turn, copy that spell. You may choose new targets for the copy.";
    CardDefinition {
        key: "sos.pigment_wrangler",
        scryfall_id: "c2faf4cf-c4b6-4721-ac06-0e045dd9704a",
        printed: PrintedCharacteristics {
            name: "Pigment Wrangler".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}")),
            subtypes: vec!["Orc".into(), "Sorcerer".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),

            text_box: text.into(),
            ..enters_prepared(PrintedCharacteristics {
                name: "Striking Palette".into(),
                mana_cost: Some(ManaCost::parse("{R}")),
                types: CardTypes::new([CardType::Sorcery]),
                text_box: spell_text.into(),
                spell_effects: vec![Effect::copy_next_spell_this_turn(
                    CardPredicate::instant_or_sorcery(),
                )],
                ..Default::default()
            })
        },
        ..Default::default()
    }
}

fn vastlands_scavenger() -> CardDefinition {
    let text = "Deathtouch\nThis creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    let spell_text =
        "Mill seven cards. Then put a creature card from among them onto the battlefield.";
    CardDefinition {
        key: "sos.vastlands_scavenger",
        scryfall_id: "476b6a4d-cc05-4e98-8a45-a5c6582ec514",
        printed: PrintedCharacteristics {
            name: "Vastlands Scavenger".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}{G}")),
            subtypes: vec!["Bear".into(), "Druid".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Deathtouch]),

            text_box: text.into(),
            ..enters_prepared(PrintedCharacteristics {
                name: "Bind to Life".into(),
                mana_cost: Some(ManaCost::parse("{4}{G}")),
                types: CardTypes::new([CardType::Instant]),
                text_box: spell_text.into(),
                spell_effects: vec![
                    Effect::MillCards {
                        count: 7.into(),
                        target: None,
                        player: None,
                    },
                    Effect::select_cards(
                        ObjectSelector::CardsThisWay,
                        CardPredicate::creature(),
                        0,
                        1.into(),
                        vec![Effect::put_onto_battlefield(
                            ObjectSelector::Selected,
                            false,
                        )],
                        vec![],
                    ),
                ],
                ..Default::default()
            })
        },
        ..Default::default()
    }
}

fn abigale_poet_laureate() -> CardDefinition {
    let text = "Flying\nWhenever you cast a creature spell, Abigale becomes prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    let spell_text = "Put a +1/+1 counter on target creature.";
    CardDefinition {
        key: "sos.abigale_poet_laureate",
        scryfall_id: "77285d12-e658-4eb3-ba13-ff202afab9c8",
        printed: PrintedCharacteristics {
            name: "Abigale, Poet Laureate".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Bird".into(), "Bard".into()],
            power: Some(2),
            toughness: Some(3),
            text_box: text.into(),
            supertypes: vec!["Legendary".into()],
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Casts {
                    owner: Default::default(),
                    who: Actor::You,
                    predicate: CardPredicate::creature(),
                    targets: managym_state::ability::SpellTargetFilter::Any,
                    nth: None,
                    cast_from: None,
                    cast_outside_hand: false,
                },
                intervening_if: None,
                program: vec![Effect::Prepare {
                    what: ObjectSelector::This,
                }]
                .into(),
            }],
            inset: Some(InsetSpell::Prepared(
                (PrintedCharacteristics {
                    name: "Heroic Stanza".into(),
                    mana_cost: Some(ManaCost::parse("{1}{W/B}")),
                    types: CardTypes::new([CardType::Sorcery]),
                    text_box: spell_text.into(),
                    spell_effects: vec![Effect::put_counters(
                        ObjectSelector::Target(TargetSpec::creature()),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                    ..Default::default()
                })
                .into(),
            )),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn emeritus_of_abundance() -> CardDefinition {
    let text = "Vigilance\nThis creature enters prepared.\nWhenever this creature attacks, if you control eight or more lands, this creature becomes prepared.";
    let spell_text = "Return target card from your graveyard to your hand.";
    CardDefinition {
        key: "sos.emeritus_of_abundance",
        scryfall_id: "ac095763-6f4e-4d4e-9c99-414646368f8d",
        printed: PrintedCharacteristics {
            name: "Emeritus of Abundance".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Druid".into()],
            power: Some(3),
            toughness: Some(4),
            text_box: text.into(),
            replacement_effects: vec![ReplacementEffect::EntersPrepared],
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: Some(Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Land))
                        .count(),
                    8,
                )),
                program: vec![Effect::Prepare {
                    what: ObjectSelector::This,
                }]
                .into(),
            }],
            inset: Some(InsetSpell::Prepared(
                (PrintedCharacteristics {
                    name: "Regrowth".into(),
                    mana_cost: Some(ManaCost::parse("{1}{G}")),
                    types: CardTypes::new([CardType::Sorcery]),
                    text_box: spell_text.into(),
                    spell_effects: vec![Effect::return_to_hand(ObjectSelector::Target(
                        TargetSpec::graveyard_card_you_own(Default::default()),
                    ))],
                    ..Default::default()
                })
                .into(),
            )),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn emeritus_of_conflict() -> CardDefinition {
    let text = "First strike\nWhenever you cast your third spell each turn, this creature becomes prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    CardDefinition {
        key: "sos.emeritus_of_conflict",
        scryfall_id: "f58dba4f-1abb-47a3-a684-29c32bab95c0",
        printed: PrintedCharacteristics {
            name: "Emeritus of Conflict".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(2),
            text_box: text.into(),
            keywords: Keywords::of(&[Keyword::FirstStrike]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Casts {
                    owner: Default::default(),
                    who: Actor::You,
                    predicate: Default::default(),
                    targets: managym_state::ability::SpellTargetFilter::Any,
                    nth: Some(3),
                    cast_from: None,
                    cast_outside_hand: false,
                },
                intervening_if: None,
                program: vec![Effect::Prepare {
                    what: ObjectSelector::This,
                }]
                .into(),
            }],
            inset: Some(InsetSpell::Prepared(lightning_bolt_printed().into())),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn encouraging_aviator() -> CardDefinition {
    let text = "Flying\nWhenever this creature attacks, it becomes prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    let spell_text = "Target creature gains flying until end of turn.";
    CardDefinition {
        key: "sos.encouraging_aviator",
        scryfall_id: "72654b84-9902-41db-92ab-a3499c31221c",
        printed: PrintedCharacteristics {
            name: "Encouraging Aviator".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Bird".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(3),
            text_box: text.into(),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::Prepare {
                    what: ObjectSelector::This,
                }]
                .into(),
            }],
            inset: Some(InsetSpell::Prepared(
                (PrintedCharacteristics {
                    name: "Jump".into(),
                    mana_cost: Some(ManaCost::parse("{U}")),
                    types: CardTypes::new([CardType::Instant]),
                    text_box: spell_text.into(),
                    spell_effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::creature()),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                    )],
                    ..Default::default()
                })
                .into(),
            )),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn scathing_shadelock() -> CardDefinition {
    let text = "At the beginning of your first main phase, this creature becomes prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    let spell_text =
        "Target creature you control gets +2/+0 and gains deathtouch until end of turn.";
    CardDefinition {
        key: "sos.scathing_shadelock",
        scryfall_id: "03e664cd-c3a6-4263-b2d8-dd99058fb8ec",
        printed: PrintedCharacteristics {
            name: "Scathing Shadelock".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Snake".into(), "Warlock".into()],
            power: Some(4),
            toughness: Some(6),
            text_box: text.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::FirstMain, Actor::You),
                intervening_if: None,
                program: vec![Effect::Prepare {
                    what: ObjectSelector::This,
                }]
                .into(),
            }],
            inset: Some(InsetSpell::Prepared(
                (PrintedCharacteristics {
                    name: "Venomous Words".into(),
                    mana_cost: Some(ManaCost::parse("{B}")),
                    types: CardTypes::new([CardType::Sorcery]),
                    text_box: spell_text.into(),
                    spell_effects: vec![
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(TargetSpec::creature_you_control()),
                            Modification::pump(2, 0),
                        ),
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(TargetSpec::creature_you_control()),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Deathtouch])),
                        ),
                    ],
                    ..Default::default()
                })
                .into(),
            )),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tam_observant_sequencer() -> CardDefinition {
    let text = "Landfall — Whenever a land you control enters, Tam becomes prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    let spell_text = "You draw a card and gain 1 life.";
    CardDefinition {
        key: "sos.tam_observant_sequencer",
        scryfall_id: "7120e71b-2976-451b-89a7-a1665dc6fb6b",
        printed: PrintedCharacteristics {
            name: "Tam, Observant Sequencer".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Gorgon".into(), "Wizard".into()],
            power: Some(4),
            toughness: Some(3),
            text_box: text.into(),
            supertypes: vec!["Legendary".into()],
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate {
                    card_type: Some(CardType::Land),
                    ..Default::default()
                }),
                vec![Effect::Prepare {
                    what: ObjectSelector::This,
                }],
            )],
            inset: Some(InsetSpell::Prepared(
                (PrintedCharacteristics {
                    name: "Deep Sight".into(),
                    mana_cost: Some(ManaCost::parse("{G}{U}")),
                    types: CardTypes::new([CardType::Sorcery]),
                    text_box: spell_text.into(),
                    spell_effects: vec![Effect::draw_cards(1.into()), Effect::gain_life(1)],
                    ..Default::default()
                })
                .into(),
            )),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn biblioplex_tomekeeper() -> CardDefinition {
    let text = "When this creature enters, choose up to one —\n• Target creature becomes prepared. (Only creatures with prepare spells can become prepared.)\n• Target creature becomes unprepared.";
    CardDefinition {
        key: "sos.biblioplex_tomekeeper",
        scryfall_id: "bf2efdd9-d2b4-4bea-a5b9-dbb2eee4dfba",
        printed: PrintedCharacteristics {
            name: "Biblioplex Tomekeeper".into(),
            mana_cost: Some(ManaCost::parse("{4}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Construct".into()],
            power: Some(3),
            toughness: Some(4),
            text_box: text.into(),
            abilities: vec![Ability::enters(TriggerProgram::Modes(Modes {
                min: 0,
                up_to: Some(1.into()),
                unchosen: false,
                unchosen_this_turn: false,
                allow_repeat: false,
                when_kicked: None,
                costs: Vec::new(),
                modes: vec![
                    vec![Effect::Prepare {
                        what: ObjectSelector::Target(TargetSpec::creature()),
                    }],
                    vec![Effect::Unprepare {
                        what: ObjectSelector::Target(TargetSpec::creature()),
                    }],
                ],
            }))],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn emeritus_of_truce() -> CardDefinition {
    CardDefinition {
        key: "sos.emeritus_of_truce",
        scryfall_id: "9869a753-5e41-4098-ab41-e75b4396ec50",
        printed: PrintedCharacteristics {
            name: "Emeritus of Truce".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Cat".into(), "Cleric".into()],
            power: Some(3),
            toughness: Some(3),
            text_box: "When this creature enters, target player creates a 1/1 white and black Inkling creature token with flying. Then if an opponent controls more creatures than you, this creature becomes prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)".into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: Per::Object,
                },
                intervening_if: None,
                program: vec![
                    Effect::ForPlayer {
                        player: PlayerSelector::Target(Box::new(TargetSpec::player())),
                        effects: vec![Effect::create_tokens("token.inkling", 1)],
                    },
                    Effect::If {
                        condition: Condition::compare(
                            ObjectSelector::each(ObjectClause::creature_opponent_controls())
                                .count(),
                            CompareOp::Gt,
                            ObjectSelector::each_you_control(CardPredicate::creature()).count(),
                        ),
                        then: vec![Effect::Prepare { what: ObjectSelector::This }],
                        otherwise: vec![],
                    },
                ].into(),
            }],
            inset: Some(InsetSpell::Prepared(
                swords_to_plowshares_printed().into(),
            )),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sanar_unfinished_genius() -> CardDefinition {
    let text_box = "Sanar enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)\n{T}: Create a Treasure token. Activate only if you've cast an instant or sorcery spell this turn.";
    let instant_or_sorcery = CardPredicate {
        card_types_any: vec![CardType::Instant, CardType::Sorcery],
        ..Default::default()
    };
    let wild_idea = PrintedCharacteristics {
        name: "Wild Idea".into(),
        mana_cost: Some(ManaCost::parse("{3}{U}{R}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: "Search your library for an instant or sorcery card, reveal it, put it into your hand, then shuffle.".into(),
        spell_effects: vec![Effect::search_library(
            instant_or_sorcery.clone(),
            EffectValue::Fixed(1),
            vec![Effect::return_to_hand(ObjectSelector::Selected)],
        )],
        ..Default::default()
    };
    CardDefinition {
        key: "sos.sanar_unfinished_genius",
        scryfall_id: "173157aa-712d-44f2-89ba-dd2511a07f26",
        printed: PrintedCharacteristics {
            name: "Sanar, Unfinished Genius".into(),
            mana_cost: Some(ManaCost::parse("{U}{R}")),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Goblin".into(), "Sorcerer".into()],
            power: Some(0),
            toughness: Some(4),
            text_box: text_box.into(),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                restrictions: ActivationRestrictions {
                    condition: Some(Condition::CastThisTurn(instant_or_sorcery)),
                    ..Default::default()
                },
                effects: vec![Effect::create_tokens("token.treasure", 1)],
                ..Default::default()
            }],
            ..enters_prepared(wild_idea)
        },
        ..Default::default()
    }
}

fn joined_researchers() -> CardDefinition {
    let text = "First strike\nAt the beginning of each end step, if an opponent has more cards in hand than you, this creature becomes prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    let draw = Effect::draw_cards(EffectValue::Fixed(3));
    let spell = PrintedCharacteristics {
        name: "Secret Rendezvous".into(),
        mana_cost: Some(ManaCost::parse("{1}{W}{W}")),
        types: CardTypes::new([CardType::Sorcery]),
        text_box: "You and target opponent each draw three cards.".into(),
        spell_effects: vec![
            draw.clone(),
            Effect::ForPlayer {
                player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                effects: vec![draw],
            },
        ],
        ..Default::default()
    };
    CardDefinition {
        key: "sos.joined_researchers",
        scryfall_id: "1ebaafe0-3a9a-424c-8698-d26e7be45343",
        printed: PrintedCharacteristics {
            name: "Joined Researchers".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Cleric".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(2),
            text_box: text.into(),
            keywords: Keywords::of(&[Keyword::FirstStrike]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::AnyPlayer),
                intervening_if: Some(Condition::compare(
                    EffectValue::player(PlayerSelector::EachOpponent, PlayerQuantity::CardsInHand),
                    CompareOp::Gt,
                    EffectValue::player(PlayerSelector::You, PlayerQuantity::CardsInHand),
                )),
                program: vec![Effect::Prepare {
                    what: ObjectSelector::This,
                }]
                .into(),
            }],
            inset: Some(InsetSpell::Prepared(spell.into())),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn harmonized_trio() -> CardDefinition {
    let text = "{T}, Tap two untapped creatures you control: This creature becomes prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    let put_on_top = Effect::select_cards(
        ObjectSelector::Zone(ZoneType::Hand),
        CardPredicate::default(),
        1,
        EffectValue::Fixed(1),
        vec![Effect::put_in_library(
            ObjectSelector::Selected,
            LibraryEnd::Top,
        )],
        vec![],
    );
    let spell = PrintedCharacteristics {
        name: "Brainstorm".into(),
        mana_cost: Some(ManaCost::parse("{U}")),
        types: CardTypes::new([CardType::Instant]),
        text_box: "Draw three cards, then put two cards from your hand on top of your library in any order.".into(),
        spell_effects: vec![Effect::draw_cards(EffectValue::Fixed(3)), put_on_top.clone(), put_on_top],
        ..Default::default()
    };
    CardDefinition {
        key: "sos.harmonized_trio",
        scryfall_id: "617208ff-dd9b-44fd-a740-d3188081e5cc",
        printed: PrintedCharacteristics {
            name: "Harmonized Trio".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Merfolk".into(), "Bard".into(), "Wizard".into()],
            power: Some(1),
            toughness: Some(1),
            text_box: text.into(),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::tap(CardPredicate::creature(), 2),
                ],
                effects: vec![Effect::Prepare {
                    what: ObjectSelector::This,
                }],
                ..Default::default()
            }],
            inset: Some(InsetSpell::Prepared(spell.into())),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn converge_entry_counters() -> ReplacementEffect {
    ReplacementEffect::EntersWithCounters {
        tapped_if: None,
        on: EntryScope::This,
        kind: CounterKind::PlusOnePlusOne,
        count: EffectValue::ColorsSpentToCast,
        condition: None,
    }
}

fn arcane_omens() -> CardDefinition {
    let text = "Converge — Target player discards X cards, where X is the number of colors of mana spent to cast this spell.";
    CardDefinition {
        key: "sos.arcane_omens",
        scryfall_id: "d357d997-9d4e-4ade-81f2-37629853f13a",
        printed: PrintedCharacteristics {
            name: "Arcane Omens".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: text.into(),
            spell_effects: vec![Effect::Discard {
                what: ObjectSelector::Target(TargetSpec::player()),
                count: EffectValue::ColorsSpentToCast,
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn archaic_s_agony() -> CardDefinition {
    let text = "Converge — Archaic's Agony deals X damage to target creature, where X is the number of colors of mana spent to cast this spell. Exile cards from the top of your library equal to the excess damage dealt to that creature this way. You may play those cards until the end of your next turn.";
    let mut spell_effects = vec![Effect::deal_damage(
        EffectValue::ColorsSpentToCast,
        ObjectSelector::Target(TargetSpec::creature()),
    )];
    spell_effects.extend(Effect::exile_top_to_play(
        EffectValue::ExcessDamage,
        PlayDuration::ThroughYourNextTurn,
    ));
    CardDefinition {
        key: "sos.archaic_s_agony",
        scryfall_id: "8d99f8b2-5c1c-4059-bf68-c6b2e9e5b275",
        printed: PrintedCharacteristics {
            name: "Archaic's Agony".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: text.into(),
            spell_effects,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn magmablood_archaic() -> CardDefinition {
    let text = "Reach, trample\nConverge — This creature enters with a +1/+1 counter on it for each color of mana spent to cast it.\nWhenever you cast an instant or sorcery spell, creatures you control get +1/+0 until end of turn for each color of mana spent to cast that spell.";
    CardDefinition {
        key: "sos.magmablood_archaic",
        scryfall_id: "4d611278-9948-4345-b4dd-aa6eaf21b233",
        printed: PrintedCharacteristics {
            name: "Magmablood Archaic".into(),
            mana_cost: Some(ManaCost::parse("{2/R}{2/R}{2/R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Avatar".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Trample]),
            text_box: text.into(),
            replacement_effects: vec![converge_entry_counters()],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::instant_or_sorcery()),
                intervening_if: None,
                program: vec![Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate::creature()),
                    Modification::ModifyPt {
                        power: ObjectSelector::Triggering
                            .property(ObjectProperty::ColorsSpent, Aggregate::Sum),
                        toughness: 0.into(),
                    },
                )]
                .into(),
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rancorous_archaic() -> CardDefinition {
    let text = "Reach, trample\nConverge — This creature enters with a +1/+1 counter on it for each color of mana spent to cast it.";
    CardDefinition {
        key: "sos.rancorous_archaic",
        scryfall_id: "2565e16a-ed31-4867-adb8-f1633d580397",
        printed: PrintedCharacteristics {
            name: "Rancorous Archaic".into(),
            mana_cost: Some(ManaCost::parse("{5}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Avatar".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Trample]),
            text_box: text.into(),
            replacement_effects: vec![converge_entry_counters()],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn snarl_song() -> CardDefinition {
    let text = "Converge — Create two 0/0 green and blue Fractal creature tokens. Put X +1/+1 counters on each of them and you gain X life, where X is the number of colors of mana spent to cast this spell.";
    CardDefinition {
        key: "sos.snarl_song",
        scryfall_id: "fc4c7fa2-aebb-4636-9afd-f1010c923316",
        printed: PrintedCharacteristics {
            name: "Snarl Song".into(),
            mana_cost: Some(ManaCost::parse("{5}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: text.into(),
            spell_effects: vec![
                Effect::create_tokens("token.fractal", 2),
                Effect::put_counters(
                    ObjectSelector::CreatedThisWay,
                    CounterKind::PlusOnePlusOne,
                    EffectValue::ColorsSpentToCast,
                ),
                Effect::GainLife {
                    amount: EffectValue::ColorsSpentToCast,
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sundering_archaic() -> CardDefinition {
    let text = "Converge — When this creature enters, exile target nonland permanent an opponent controls with mana value less than or equal to the number of colors of mana spent to cast this creature.\n{2}: Put target card from a graveyard on the bottom of its owner's library.";
    let target = TargetSpec::permanent_opponent_controls(CardPredicate::nonland());
    CardDefinition {
        key: "sos.sundering_archaic",
        scryfall_id: "c35b57e4-2358-46c0-8f09-cd27c10eaf2d",
        printed: PrintedCharacteristics {
            name: "Sundering Archaic".into(),
            mana_cost: Some(ManaCost::parse("{6}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Avatar".into()],
            power: Some(3),
            toughness: Some(3),
            text_box: text.into(),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    max_mana_value: Some(Box::new(EffectValue::ColorsSpentToCast)),
                    ..TargetRequirement::one(target.clone())
                },
                effects: vec![Effect::exile(ObjectSelector::Target(target))],
            }])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                effects: vec![Effect::put_in_library(
                    ObjectSelector::Target(TargetSpec::graveyard_card(CardPredicate::default())),
                    LibraryEnd::Bottom,
                )],
                ..Default::default()
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn together_as_one() -> CardDefinition {
    let text = "Converge — Target player draws X cards, Together as One deals X damage to any target, and you gain X life, where X is the number of colors of mana spent to cast this spell.";
    CardDefinition {
        key: "sos.together_as_one",
        scryfall_id: "ac2a8a66-e38c-42ab-83e1-d2d99ee48861",
        printed: PrintedCharacteristics {
            name: "Together as One".into(),
            mana_cost: Some(ManaCost::parse("{6}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: text.into(),
            targeting: vec![
                TargetRequirement::one(TargetSpec::player()),
                TargetRequirement::one(TargetSpec::any_target()),
            ],
            spell_effects: vec![
                Effect::DrawCards {
                    who: PlayerSelector::TargetClause(0),
                    count: EffectValue::ColorsSpentToCast,
                },
                Effect::deal_damage(
                    EffectValue::ColorsSpentToCast,
                    ObjectSelector::ClauseTarget(1),
                ),
                Effect::GainLife {
                    amount: EffectValue::ColorsSpentToCast,
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn transcendent_archaic() -> CardDefinition {
    let text = "Vigilance\nConverge — When this creature enters, you may draw X cards, where X is the number of colors of mana spent to cast this spell. If you draw one or more cards this way, discard two cards.";
    CardDefinition {
        key: "sos.transcendent_archaic",
        scryfall_id: "1624c680-502b-474a-b9b2-888fe3ca008c",
        printed: PrintedCharacteristics {
            name: "Transcendent Archaic".into(),
            mana_cost: Some(ManaCost::parse("{7}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Avatar".into()],
            power: Some(6),
            toughness: Some(6),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            text_box: text.into(),
            abilities: vec![Ability::enters(vec![Effect::choose_one(vec![
                vec![
                    Effect::draw_cards(EffectValue::ColorsSpentToCast),
                    Effect::If {
                        condition: Condition::at_least(EffectValue::CardsDrawnThisWay, 1),
                        then: vec![Effect::Discard {
                            what: ObjectSelector::you(),
                            count: 2.into(),
                        }],
                        otherwise: vec![],
                    },
                ],
                vec![],
            ])])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wildgrowth_archaic() -> CardDefinition {
    let text = "Reach, trample\nConverge — This creature enters with a +1/+1 counter on it for each color of mana spent to cast it.\nWhenever you cast a creature spell, that creature enters with X additional +1/+1 counters on it, where X is the number of colors of mana spent to cast it.";
    CardDefinition {
        key: "sos.wildgrowth_archaic",
        scryfall_id: "0e6e2188-7203-4d10-a838-27233f283cd5",
        printed: PrintedCharacteristics {
            name: "Wildgrowth Archaic".into(),
            mana_cost: Some(ManaCost::parse("{2/G}{2/G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Avatar".into()],
            power: Some(0),
            toughness: Some(0),
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Trample]),
            text_box: text.into(),
            replacement_effects: vec![converge_entry_counters()],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::creature()),
                intervening_if: None,
                program: vec![Effect::AddSpellEntryCounters {
                    spell: ObjectSelector::Triggering,
                    kind: CounterKind::PlusOnePlusOne,
                    amount: ObjectSelector::Triggering
                        .property(ObjectProperty::ColorsSpent, Aggregate::Sum),
                }]
                .into(),
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn emeritus_of_ideation() -> CardDefinition {
    let text = "Flying, ward {2}\nThis creature enters prepared.\nWhenever this creature attacks, you may exile eight cards from your graveyard. If you do, this creature becomes prepared.";
    let spell_text = "Target player draws three cards.";
    CardDefinition {
        key: "sos.emeritus_of_ideation",
        scryfall_id: "ef371352-ec8f-4da4-9085-67195068fb79",
        printed: PrintedCharacteristics {
            name: "Emeritus of Ideation".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}{U}")),
            subtypes: vec!["Human".into(), "Wizard".into()],
            power: Some(5),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse(
                "{2}",
            )))],
            text_box: text.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::OptionalPayment {
                    cost: PaymentCost::ExileFromGraveyard {
                        predicate: CardPredicate::default(),
                        count: 8,
                    },
                    if_paid: vec![Effect::Prepare {
                        what: ObjectSelector::This,
                    }],
                    if_declined: vec![],
                }]
                .into(),
            }],
            ..enters_prepared(PrintedCharacteristics {
                name: "Ancestral Recall".into(),
                mana_cost: Some(ManaCost::parse("{U}")),
                types: CardTypes::new([CardType::Instant]),
                text_box: spell_text.into(),
                spell_effects: vec![Effect::DrawCards {
                    who: PlayerSelector::Target(Box::new(TargetSpec::player())),
                    count: 3.into(),
                }],
                ..Default::default()
            })
        },
        ..Default::default()
    }
}

fn emeritus_of_woe() -> CardDefinition {
    let text = "This creature enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)\nAt the beginning of your end step, if two or more creatures died this turn, this creature becomes prepared.";
    let spell_text = "Search your library for a card, put that card into your hand, then shuffle.";
    CardDefinition {
        key: "sos.emeritus_of_woe",
        scryfall_id: "7eb9e83d-515d-4911-a06b-9982200277b2",
        printed: PrintedCharacteristics {
            name: "Emeritus of Woe".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            subtypes: vec!["Vampire".into(), "Warlock".into()],
            power: Some(5),
            toughness: Some(4),
            text_box: text.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: Some(Condition::this_turn_at_least(
                    PlayerSelector::EachPlayer,
                    TurnCount::CreaturesDied,
                    2,
                )),
                program: vec![Effect::Prepare {
                    what: ObjectSelector::This,
                }]
                .into(),
            }],
            ..enters_prepared(PrintedCharacteristics {
                name: "Demonic Tutor".into(),
                mana_cost: Some(ManaCost::parse("{1}{B}")),
                types: CardTypes::new([CardType::Sorcery]),
                text_box: spell_text.into(),
                spell_effects: vec![Effect::search_for_card(ZoneType::Hand)],
                ..Default::default()
            })
        },
        ..Default::default()
    }
}

fn grave_researcher() -> CardDefinition {
    let text = "At the beginning of your upkeep, surveil 1. Then if there are three or more creature cards in your graveyard, this creature becomes prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    let spell_text = "Put target creature card from a graveyard onto the battlefield under your control. You lose life equal to that card's mana value.";
    let reanimate_target = TargetSpec::graveyard_card(CardPredicate::creature());
    CardDefinition {
        key: "sos.grave_researcher",
        scryfall_id: "8b1e10e8-ea14-4761-910b-4072e2a18456",
        printed: PrintedCharacteristics {
            name: "Grave Researcher".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Troll".into(), "Warlock".into()],
            power: Some(3),
            toughness: Some(3),
            text_box: text.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                program: vec![
                    Effect::surveil(1),
                    Effect::If {
                        condition: Condition::at_least(
                            ObjectSelector::graveyard(Actor::You, CardPredicate::creature())
                                .count(),
                            3,
                        ),
                        then: vec![Effect::Prepare {
                            what: ObjectSelector::This,
                        }],
                        otherwise: vec![],
                    },
                ]
                .into(),
            }],
            inset: Some(InsetSpell::Prepared(
                (PrintedCharacteristics {
                    name: "Reanimate".into(),
                    mana_cost: Some(ManaCost::parse("{B}")),
                    types: CardTypes::new([CardType::Sorcery]),
                    text_box: spell_text.into(),
                    spell_effects: vec![
                        Effect::put_onto_battlefield(
                            ObjectSelector::Target(reanimate_target.clone()),
                            false,
                        ),
                        Effect::LoseLife {
                            player: PlayerSelector::You,
                            amount: ObjectSelector::Target(reanimate_target)
                                .property(ObjectProperty::ManaValue, Aggregate::Sum),
                        },
                    ],
                    ..Default::default()
                })
                .into(),
            )),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn kirol_history_buff() -> CardDefinition {
    let text = "Whenever one or more cards leave your graveyard, Kirol becomes prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    let spell_text =
        "Mill a card. Put two +1/+1 counters on target creature. It gains trample until end of turn.";
    CardDefinition {
        key: "sos.kirol_history_buff",
        scryfall_id: "676ba521-66e4-42cf-a315-70d03cb7334e",
        printed: PrintedCharacteristics {
            name: "Kirol, History Buff".into(),
            supertypes: vec!["Legendary".into()],
            mana_cost: Some(ManaCost::parse("{R}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into(), "Cleric".into()],
            power: Some(2),
            toughness: Some(3),
            text_box: text.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::LeavesGraveyard {
                    whose: Actor::You,
                    predicate: CardPredicate::default(),
                    per: Per::Batch,
                },
                intervening_if: None,
                program: vec![Effect::Prepare {
                    what: ObjectSelector::This,
                }]
                .into(),
            }],
            inset: Some(InsetSpell::Prepared(
                (PrintedCharacteristics {
                    name: "Pack a Punch".into(),
                    mana_cost: Some(ManaCost::parse("{1}{R}{W}")),
                    types: CardTypes::new([CardType::Sorcery]),
                    text_box: spell_text.into(),
                    spell_effects: vec![
                        Effect::MillCards {
                            count: 1.into(),
                            target: None,
                            player: None,
                        },
                        Effect::put_counters(
                            ObjectSelector::Target(TargetSpec::creature()),
                            CounterKind::PlusOnePlusOne,
                            2,
                        ),
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(TargetSpec::creature()),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                        ),
                    ],
                    ..Default::default()
                })
                .into(),
            )),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn leech_collector() -> CardDefinition {
    let text = "Whenever you gain life for the first time each turn, this creature becomes prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    let spell_text = "Each opponent loses 2 life.";
    CardDefinition {
        key: "sos.leech_collector",
        scryfall_id: "c715fe4c-c0e7-4342-811f-b74687851097",
        printed: PrintedCharacteristics {
            name: "Leech Collector".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Warlock".into()],
            power: Some(2),
            toughness: Some(2),
            text_box: text.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::GainsLife {
                    who: Actor::You,
                    nth: Some(1),
                },
                intervening_if: None,
                program: vec![Effect::Prepare {
                    what: ObjectSelector::This,
                }]
                .into(),
            }],
            inset: Some(InsetSpell::Prepared(
                (PrintedCharacteristics {
                    name: "Bloodletting".into(),
                    mana_cost: Some(ManaCost::parse("{B}")),
                    types: CardTypes::new([CardType::Sorcery]),
                    text_box: spell_text.into(),
                    spell_effects: vec![Effect::LoseLife {
                        player: PlayerSelector::EachOpponent,
                        amount: 2.into(),
                    }],
                    ..Default::default()
                })
                .into(),
            )),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn lluwen_exchange_student() -> CardDefinition {
    let text = "Lluwen enters prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)\nExile a creature card from your graveyard: Lluwen becomes prepared. Activate only as a sorcery.";
    let spell_text = "Create a 1/1 black and green Pest creature token with \"Whenever this token attacks, you gain 1 life.\"";
    CardDefinition {
        key: "sos.lluwen_exchange_student",
        scryfall_id: "a0bcb638-c3c8-4973-9537-5c471f43f34f",
        printed: PrintedCharacteristics {
            name: "Lluwen, Exchange Student".into(),
            supertypes: vec!["Legendary".into()],
            mana_cost: Some(ManaCost::parse("{2}{B}{G}")),
            subtypes: vec!["Elf".into(), "Druid".into()],
            power: Some(3),
            toughness: Some(4),
            text_box: text.into(),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::ExileFromGraveyard {
                    predicate: CardPredicate::creature(),
                    count: 1,
                }],
                effects: vec![Effect::Prepare {
                    what: ObjectSelector::This,
                }],
                restrictions: ActivationRestrictions {
                    sorcery_timing: true,
                    ..Default::default()
                },
                ..Default::default()
            }],
            ..enters_prepared(PrintedCharacteristics {
                name: "Pest Friend".into(),
                mana_cost: Some(ManaCost::parse("{B/G}")),
                types: CardTypes::new([CardType::Sorcery]),
                text_box: spell_text.into(),
                spell_effects: vec![Effect::create_tokens("token.black_green_pest_attack", 1)],
                ..Default::default()
            })
        },
        ..Default::default()
    }
}

fn scheming_silvertongue() -> CardDefinition {
    let text = "Flying, lifelink\nAt the beginning of your second main phase, if you gained 2 or more life this turn, this creature becomes prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    let spell_text = "Target player draws two cards and loses 2 life.";
    let player = PlayerSelector::Target(Box::new(TargetSpec::player()));
    CardDefinition {
        key: "sos.scheming_silvertongue",
        scryfall_id: "fe85a124-0d8b-4a29-8df1-65888a39147f",
        printed: PrintedCharacteristics {
            name: "Scheming Silvertongue".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into(), "Warlock".into()],
            power: Some(1),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Lifelink]),
            text_box: text.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::SecondMain, Actor::You),
                intervening_if: Some(Condition::this_turn_at_least(
                    PlayerSelector::You,
                    TurnCount::LifeGained,
                    2,
                )),
                program: vec![Effect::Prepare {
                    what: ObjectSelector::This,
                }]
                .into(),
            }],
            inset: Some(InsetSpell::Prepared(
                (PrintedCharacteristics {
                    name: "Sign in Blood".into(),
                    mana_cost: Some(ManaCost::parse("{B}{B}")),
                    types: CardTypes::new([CardType::Sorcery]),
                    text_box: spell_text.into(),
                    spell_effects: vec![
                        Effect::DrawCards {
                            who: player.clone(),
                            count: 2.into(),
                        },
                        Effect::LoseLife {
                            player,
                            amount: 2.into(),
                        },
                    ],
                    ..Default::default()
                })
                .into(),
            )),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spiritcall_enthusiast() -> CardDefinition {
    let text = "Whenever one or more tokens you control enter, this creature becomes prepared. (While it's prepared, you may cast a copy of its spell. Doing so unprepares it.)";
    let spell_text = "One or two target creatures each get +2/+2 until end of turn.";
    CardDefinition {
        key: "sos.spiritcall_enthusiast",
        scryfall_id: "c0b85569-2cb3-4b64-b0fe-418195c4dab0",
        printed: PrintedCharacteristics {
            name: "Spiritcall Enthusiast".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Cat".into(), "Cleric".into()],
            power: Some(3),
            toughness: Some(3),
            text_box: text.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::you_control(CardPredicate::token()),
                    per: Per::Batch,
                },
                intervening_if: None,
                program: vec![Effect::Prepare {
                    what: ObjectSelector::This,
                }]
                .into(),
            }],
            inset: Some(InsetSpell::Prepared(
                (PrintedCharacteristics {
                    name: "Scrollboost".into(),
                    mana_cost: Some(ManaCost::parse("{1}{W}")),
                    types: CardTypes::new([CardType::Sorcery]),
                    text_box: spell_text.into(),
                    spell_effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement {
                            max: 2,
                            ..TargetRequirement::one(TargetSpec::creature())
                        },
                        effects: vec![Effect::until_end_of_turn(
                            ObjectSelector::Targets(TargetSpec::creature()),
                            Modification::pump(2, 2),
                        )],
                    }],
                    ..Default::default()
                })
                .into(),
            )),
            ..Default::default()
        },
        ..Default::default()
    }
}

const INCREMENT_TEXT: &str = "Increment (Whenever you cast a spell, if the amount of mana you spent is greater than this creature's power or toughness, put a +1/+1 counter on this creature.)";

fn increment() -> Ability {
    let spent = ObjectSelector::Triggering.property(ObjectProperty::ManaSpent, Aggregate::Sum);
    Ability::Triggered {
        condition: TriggerCondition::casts(Actor::You, CardPredicate::default()),
        intervening_if: Some(Condition::AllOf(vec![
            Condition::SourceMatches(CardPredicate::creature()),
            Condition::AnyOf(vec![
                Condition::Compare {
                    left: Box::new(spent.clone()),
                    op: CompareOp::Gt,
                    right: Box::new(
                        ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
                    ),
                },
                Condition::Compare {
                    left: Box::new(spent),
                    op: CompareOp::Gt,
                    right: Box::new(
                        ObjectSelector::This.property(ObjectProperty::Toughness, Aggregate::Sum),
                    ),
                },
            ]),
        ])),
        program: vec![Effect::put_counters(
            ObjectSelector::This,
            CounterKind::PlusOnePlusOne,
            1,
        )]
        .into(),
    }
}

fn ambitious_augmenter() -> CardDefinition {
    let text = format!(
        "{INCREMENT_TEXT}\nWhen this creature dies, if it had one or more counters on it, create a 0/0 green and blue Fractal creature token, then put this creature's counters on that token."
    );
    CardDefinition {
        key: "sos.ambitious_augmenter",
        scryfall_id: "85629088-2007-4db5-9397-bac12a3d7498",
        printed: PrintedCharacteristics {
            name: "Ambitious Augmenter".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Turtle".into(), "Wizard".into()],
            power: Some(1),
            toughness: Some(1),
            text_box: text.into(),
            abilities: vec![
                increment(),
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::This),
                    intervening_if: Some(Condition::TriggeringHadCounters),
                    program: vec![
                        Effect::create_tokens("token.fractal", 1),
                        Effect::PutCountersFrom {
                            from: ObjectSelector::This,
                            on: ObjectSelector::CreatedThisWay,
                        },
                    ]
                    .into(),
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn berta_wise_extrapolator() -> CardDefinition {
    let text = format!(
        "{INCREMENT_TEXT}\nWhenever one or more +1/+1 counters are put on Berta, add one mana of any color.\n{{X}}, {{T}}: Create a 0/0 green and blue Fractal creature token and put X +1/+1 counters on it."
    );
    CardDefinition {
        key: "sos.berta_wise_extrapolator",
        scryfall_id: "75f89c36-c81d-4580-9a5c-218fed0c5c9a",
        printed: PrintedCharacteristics {
            name: "Berta, Wise Extrapolator".into(),
            supertypes: vec!["Legendary".into()],
            mana_cost: Some(ManaCost::parse("{2}{G}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Frog".into(), "Druid".into()],
            power: Some(1),
            toughness: Some(4),
            text_box: text.into(),
            abilities: vec![
                increment(),
                Ability::Triggered {
                    condition: TriggerCondition::PutsCountersOn {
                        players: false,
                        who: Actor::AnyPlayer,
                        kind: Some(CounterKind::PlusOnePlusOne),
                        subject: TriggerSubject::This,
                        per: Per::Object,
                    },
                    intervening_if: None,
                    program: vec![Effect::any_color_mana()].into(),
                },
            ],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{X}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![
                    Effect::create_tokens("token.fractal", 1),
                    Effect::put_counters(
                        ObjectSelector::CreatedThisWay,
                        CounterKind::PlusOnePlusOne,
                        EffectValue::X,
                    ),
                ],
                ..Default::default()
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cuboid_colony() -> CardDefinition {
    let text = format!("Flash\nFlying, trample\n{INCREMENT_TEXT}");
    CardDefinition {
        key: "sos.cuboid_colony",
        scryfall_id: "6384d135-7780-4d75-9e95-71bce506948e",
        printed: PrintedCharacteristics {
            name: "Cuboid Colony".into(),
            mana_cost: Some(ManaCost::parse("{G}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Insect".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flash, Keyword::Flying, Keyword::Trample]),
            text_box: text.into(),
            abilities: vec![increment()],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fractal_tender() -> CardDefinition {
    let text = format!(
        "Ward {{2}}\n{INCREMENT_TEXT}\nAt the beginning of each end step, if you put a counter on this creature this turn, create a 0/0 green and blue Fractal creature token and put three +1/+1 counters on it."
    );
    CardDefinition {
        key: "sos.fractal_tender",
        scryfall_id: "ea7f5262-4ddb-410a-be72-4bac6af9b4ec",
        printed: PrintedCharacteristics {
            name: "Fractal Tender".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Wizard".into()],
            power: Some(3),
            toughness: Some(3),
            text_box: text.into(),
            statics: vec![StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse(
                "{2}",
            )))],
            abilities: vec![
                increment(),
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::End, Actor::AnyPlayer),
                    intervening_if: Some(Condition::PutCounterOnSourceThisTurn { kind: None }),
                    program: vec![
                        Effect::create_tokens("token.fractal", 1),
                        Effect::put_counters(
                            ObjectSelector::CreatedThisWay,
                            CounterKind::PlusOnePlusOne,
                            3,
                        ),
                    ]
                    .into(),
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn hungry_graffalon() -> CardDefinition {
    let text = format!("Reach\n{INCREMENT_TEXT}");
    CardDefinition {
        key: "sos.hungry_graffalon",
        scryfall_id: "030b1272-5990-4bc9-8fc1-82cc05602060",
        printed: PrintedCharacteristics {
            name: "Hungry Graffalon".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Giraffe".into()],
            power: Some(3),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Reach]),
            text_box: text.into(),
            abilities: vec![increment()],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn pensive_professor() -> CardDefinition {
    let text = format!(
        "{INCREMENT_TEXT}\nWhenever one or more +1/+1 counters are put on this creature, draw a card."
    );
    CardDefinition {
        key: "sos.pensive_professor",
        scryfall_id: "66d47940-84f9-4479-8562-45e5148435d4",
        printed: PrintedCharacteristics {
            name: "Pensive Professor".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Wizard".into()],
            power: Some(0),
            toughness: Some(2),
            text_box: text.into(),
            abilities: vec![
                increment(),
                Ability::Triggered {
                    condition: TriggerCondition::PutsCountersOn {
                        players: false,
                        who: Actor::AnyPlayer,
                        kind: Some(CounterKind::PlusOnePlusOne),
                        subject: TriggerSubject::This,
                        per: Per::Object,
                    },
                    intervening_if: None,
                    program: vec![Effect::draw_cards(1.into())].into(),
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tester_of_the_tangential() -> CardDefinition {
    let text = format!(
        "{INCREMENT_TEXT}\nAt the beginning of combat on your turn, you may pay {{X}}. When you do, move X +1/+1 counters from this creature onto another target creature."
    );
    CardDefinition {
        key: "sos.tester_of_the_tangential",
        scryfall_id: "bbd708ec-eef4-4f45-99dd-60e1cec4b991",
        printed: PrintedCharacteristics {
            name: "Tester of the Tangential".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Djinn".into(), "Wizard".into()],
            power: Some(1),
            toughness: Some(1),
            text_box: text.into(),
            abilities: vec![
                increment(),
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                    intervening_if: None,
                    program: vec![Effect::OptionalManaPaymentX {
                        min: 0,
                        max: None,
                        if_paid: vec![Effect::WhenYouDo {
                            x: None,
                            program: vec![Effect::another_target(
                                TargetSpec::creature(),
                                |target| {
                                    vec![Effect::MoveCounters {
                                        from: ObjectSelector::This,
                                        to: ObjectSelector::Target(target),
                                        kind: CounterKind::PlusOnePlusOne,
                                        count: EffectValue::X,
                                    }]
                                },
                            )]
                            .into(),
                        }],
                    }]
                    .into(),
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn textbook_tabulator() -> CardDefinition {
    let text = format!(
        "{INCREMENT_TEXT}\nWhen this creature enters, surveil 2. (Look at the top two cards of your library, then put any number of them into your graveyard and the rest on top of your library in any order.)"
    );
    CardDefinition {
        key: "sos.textbook_tabulator",
        scryfall_id: "56f54fee-b48d-4582-8982-ca4c7b8ef553",
        printed: PrintedCharacteristics {
            name: "Textbook Tabulator".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Frog".into(), "Wizard".into()],
            power: Some(0),
            toughness: Some(3),
            text_box: text.into(),
            abilities: vec![increment(), Ability::enters(vec![Effect::surveil(2)])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn topiary_lecturer() -> CardDefinition {
    let text =
        format!("{INCREMENT_TEXT}\n{{T}}: Add an amount of {{G}} equal to this creature's power.");
    CardDefinition {
        key: "sos.topiary_lecturer",
        scryfall_id: "4f16a1c2-0a80-45e4-b025-3aa0c0b03812",
        printed: PrintedCharacteristics {
            name: "Topiary Lecturer".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Druid".into()],
            power: Some(1),
            toughness: Some(2),
            text_box: text.into(),
            abilities: vec![increment()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::AddMana {
                    mana: Mana::parse("G"),
                    amount: ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
                    until_end_of_combat: false,
                }],
                ..Default::default()
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn opus_five_or_more() -> Condition {
    Condition::Compare {
        left: Box::new(
            ObjectSelector::Triggering.property(ObjectProperty::ManaSpent, Aggregate::Sum),
        ),
        op: CompareOp::Ge,
        right: Box::new(5.into()),
    }
}

fn opus(program: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::casts(Actor::You, CardPredicate::instant_or_sorcery()),
        intervening_if: None,
        program: program.into(),
    }
}

fn gained_life_this_turn() -> Condition {
    Condition::this_turn_at_least(PlayerSelector::You, TurnCount::LifeGained, 1)
}

fn colorstorm_stallion() -> CardDefinition {
    let text = "Ward {1}, haste\nOpus — Whenever you cast an instant or sorcery spell, this creature gets +1/+1 until end of turn. If five or more mana was spent to cast that spell, create a token that's a copy of this creature.";
    CardDefinition {
        key: "sos.colorstorm_stallion",
        scryfall_id: "f5b54d46-2caf-4d1b-8be1-dbd9e9dce058",
        printed: PrintedCharacteristics {
            name: "Colorstorm Stallion".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elemental".into(), "Horse".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Haste]),
            text_box: text.into(),
            statics: vec![StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse(
                "{1}",
            )))],
            abilities: vec![opus(vec![
                Effect::until_end_of_turn(ObjectSelector::This, Modification::pump(1, 1)),
                Effect::If {
                    condition: opus_five_or_more(),
                    then: vec![Effect::CreateTokenCopy {
                        count: 1.into(),
                        of: ObjectSelector::This,
                        exceptions: Vec::new(),
                        tapped: false,
                        tapped_and_attacking: false,
                    }],
                    otherwise: Vec::new(),
                },
            ])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn deluge_virtuoso() -> CardDefinition {
    let text = "When this creature enters, tap target creature an opponent controls and put a stun counter on it. (If a permanent with a stun counter would become untapped, remove one from it instead.)\nOpus — Whenever you cast an instant or sorcery spell, this creature gets +1/+1 until end of turn. If five or more mana was spent to cast that spell, this creature gets +2/+2 until end of turn instead.";
    let foe = ObjectSelector::Target(TargetSpec::creature_opponent_controls());
    CardDefinition {
        key: "sos.deluge_virtuoso",
        scryfall_id: "2e3b16ed-8727-48fd-8b1f-c0cbd329385e",
        printed: PrintedCharacteristics {
            name: "Deluge Virtuoso".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(2),
            text_box: text.into(),
            abilities: vec![
                Ability::enters(vec![
                    Effect::tap(foe.clone()),
                    Effect::put_counters(foe, CounterKind::Stun, 1),
                ]),
                opus(vec![Effect::If {
                    condition: opus_five_or_more(),
                    then: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::pump(2, 2),
                    )],
                    otherwise: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::pump(1, 1),
                    )],
                }]),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn elemental_mascot() -> CardDefinition {
    let text = "Flying, vigilance\nOpus — Whenever you cast an instant or sorcery spell, this creature gets +1/+0 until end of turn. If five or more mana was spent to cast that spell, exile the top card of your library. You may play that card until the end of your next turn.";
    CardDefinition {
        key: "sos.elemental_mascot",
        scryfall_id: "c507eb1c-48e9-4d28-bb2d-71f2a9df9ab0",
        printed: PrintedCharacteristics {
            name: "Elemental Mascot".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elemental".into(), "Bird".into()],
            power: Some(1),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            text_box: text.into(),
            abilities: vec![opus(vec![
                Effect::until_end_of_turn(ObjectSelector::This, Modification::pump(1, 0)),
                Effect::If {
                    condition: opus_five_or_more(),
                    then: Effect::exile_top_to_play(1, PlayDuration::ThroughYourNextTurn),
                    otherwise: Vec::new(),
                },
            ])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn exhibition_tidecaller() -> CardDefinition {
    let text = "Opus — Whenever you cast an instant or sorcery spell, target player mills three cards. If five or more mana was spent to cast that spell, that player mills ten cards instead.";
    CardDefinition {
        key: "sos.exhibition_tidecaller",
        scryfall_id: "a58c364e-d0c5-41b9-8c8b-2e5a99468cc7",
        printed: PrintedCharacteristics {
            name: "Exhibition Tidecaller".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Djinn".into(), "Wizard".into()],
            power: Some(0),
            toughness: Some(2),
            text_box: text.into(),
            abilities: vec![opus(vec![Effect::If {
                condition: opus_five_or_more(),
                then: vec![Effect::MillCards {
                    count: 10.into(),
                    target: Some(TargetSpec::player()),
                    player: None,
                }],
                otherwise: vec![Effect::MillCards {
                    count: 3.into(),
                    target: Some(TargetSpec::player()),
                    player: None,
                }],
            }])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn expressive_firedancer() -> CardDefinition {
    let text = "Opus — Whenever you cast an instant or sorcery spell, this creature gets +1/+1 until end of turn. If five or more mana was spent to cast that spell, this creature also gains double strike until end of turn.";
    CardDefinition {
        key: "sos.expressive_firedancer",
        scryfall_id: "259b8c45-6241-4206-a34e-34c7f401f47b",
        printed: PrintedCharacteristics {
            name: "Expressive Firedancer".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Sorcerer".into()],
            power: Some(2),
            toughness: Some(2),
            text_box: text.into(),
            abilities: vec![opus(vec![
                Effect::until_end_of_turn(ObjectSelector::This, Modification::pump(1, 1)),
                Effect::If {
                    condition: opus_five_or_more(),
                    then: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::AddKeywords(Keywords::of(&[Keyword::DoubleStrike])),
                    )],
                    otherwise: Vec::new(),
                },
            ])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn molten_core_maestro() -> CardDefinition {
    let text = "Menace\nOpus — Whenever you cast an instant or sorcery spell, put a +1/+1 counter on this creature. If five or more mana was spent to cast that spell, add an amount of {R} equal to this creature's power.";
    CardDefinition {
        key: "sos.molten_core_maestro",
        scryfall_id: "326dfe32-3674-4a11-acd8-5ba62371235a",
        printed: PrintedCharacteristics {
            name: "Molten-Core Maestro".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Bard".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Menace]),
            text_box: text.into(),
            abilities: vec![opus(vec![
                Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                Effect::If {
                    condition: opus_five_or_more(),
                    then: vec![Effect::AddMana {
                        mana: Mana::parse("R"),
                        amount: ObjectSelector::This
                            .property(ObjectProperty::Power, Aggregate::Sum),
                        until_end_of_combat: false,
                    }],
                    otherwise: Vec::new(),
                },
            ])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn muse_seeker() -> CardDefinition {
    let text = "Opus — Whenever you cast an instant or sorcery spell, draw a card. Then discard a card unless five or more mana was spent to cast that spell.";
    CardDefinition {
        key: "sos.muse_seeker",
        scryfall_id: "71cb4a6b-b500-4b28-bcdb-ec4188242f39",
        printed: PrintedCharacteristics {
            name: "Muse Seeker".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Wizard".into()],
            power: Some(1),
            toughness: Some(2),
            text_box: text.into(),
            abilities: vec![opus(vec![
                Effect::draw_cards(1.into()),
                Effect::If {
                    condition: Condition::not(opus_five_or_more()),
                    then: vec![Effect::discard()],
                    otherwise: Vec::new(),
                },
            ])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spectacular_skywhale() -> CardDefinition {
    let text = "Flying\nOpus — Whenever you cast an instant or sorcery spell, this creature gets +3/+0 until end of turn. If five or more mana was spent to cast that spell, put three +1/+1 counters on this creature instead.";
    CardDefinition {
        key: "sos.spectacular_skywhale",
        scryfall_id: "c90366d5-b4ba-4772-a3c5-f138bbe7f305",
        printed: PrintedCharacteristics {
            name: "Spectacular Skywhale".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elemental".into(), "Whale".into()],
            power: Some(1),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flying]),
            text_box: text.into(),
            abilities: vec![opus(vec![Effect::If {
                condition: opus_five_or_more(),
                then: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    3,
                )],
                otherwise: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(3, 0),
                )],
            }])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tackle_artist() -> CardDefinition {
    let text = "Trample\nOpus — Whenever you cast an instant or sorcery spell, put a +1/+1 counter on this creature. If five or more mana was spent to cast that spell, put two +1/+1 counters on this creature instead.";
    CardDefinition {
        key: "sos.tackle_artist",
        scryfall_id: "b87e2474-98c1-4c1a-91ed-340b72d31653",
        printed: PrintedCharacteristics {
            name: "Tackle Artist".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Orc".into(), "Sorcerer".into()],
            power: Some(4),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Trample]),
            text_box: text.into(),
            abilities: vec![opus(vec![Effect::If {
                condition: opus_five_or_more(),
                then: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    2,
                )],
                otherwise: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            }])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn thunderdrum_soloist() -> CardDefinition {
    let text = "Reach\nOpus — Whenever you cast an instant or sorcery spell, this creature deals 1 damage to each opponent. If five or more mana was spent to cast that spell, this creature deals 3 damage to each opponent instead.";
    CardDefinition {
        key: "sos.thunderdrum_soloist",
        scryfall_id: "590d1d95-ed13-4121-899f-f5a2d8a6617a",
        printed: PrintedCharacteristics {
            name: "Thunderdrum Soloist".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Dwarf".into(), "Bard".into()],
            power: Some(1),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Reach]),
            text_box: text.into(),
            abilities: vec![opus(vec![Effect::If {
                condition: opus_five_or_more(),
                then: vec![Effect::DealDamageToPlayer {
                    by: None,
                    player: PlayerSelector::EachOpponent,
                    amount: 3.into(),
                }],
                otherwise: vec![Effect::DealDamageToPlayer {
                    by: None,
                    player: PlayerSelector::EachOpponent,
                    amount: 1.into(),
                }],
            }])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn efflorescence() -> CardDefinition {
    let text = "Put two +1/+1 counters on target creature.\nInfusion — If you gained life this turn, that creature also gains trample and indestructible until end of turn.";
    let target = ObjectSelector::Target(TargetSpec::creature());
    CardDefinition {
        key: "sos.efflorescence",
        scryfall_id: "79b9ace7-eceb-4f97-9ee7-d5ee3e0b3515",
        printed: PrintedCharacteristics {
            name: "Efflorescence".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: text.into(),
            spell_effects: vec![
                Effect::put_counters(target.clone(), CounterKind::PlusOnePlusOne, 2),
                Effect::If {
                    condition: gained_life_this_turn(),
                    then: vec![Effect::until_end_of_turn(
                        target,
                        Modification::AddKeywords(Keywords::of(&[
                            Keyword::Trample,
                            Keyword::Indestructible,
                        ])),
                    )],
                    otherwise: Vec::new(),
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn follow_the_lumarets() -> CardDefinition {
    let text = "Infusion — Look at the top four cards of your library. You may reveal a creature or land card from among them and put it into your hand. If you gained life this turn, you may instead reveal two creature and/or land cards from among them and put them into your hand. Put the rest on the bottom of your library in a random order.";
    let creature_or_land = CardPredicate {
        card_types_any: vec![CardType::Creature, CardType::Land],
        ..Default::default()
    };
    let rest = Effect::put_in_library(ObjectSelector::Unselected, LibraryEnd::BottomRandom);
    let look = |max: i32| {
        Effect::select_cards(
            ObjectSelector::LibraryTop(Box::new(4.into())),
            creature_or_land.clone(),
            0,
            EffectValue::Fixed(max),
            vec![
                Effect::Reveal {
                    what: ObjectSelector::Selected,
                },
                Effect::return_to_hand(ObjectSelector::Selected),
                rest.clone(),
            ],
            vec![rest.clone()],
        )
    };
    CardDefinition {
        key: "sos.follow_the_lumarets",
        scryfall_id: "f9488480-2b6c-40bc-a93e-29fb1292a2e4",
        printed: PrintedCharacteristics {
            name: "Follow the Lumarets".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: text.into(),
            spell_effects: vec![Effect::If {
                condition: gained_life_this_turn(),
                then: vec![look(2)],
                otherwise: vec![look(1)],
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn foolish_fate() -> CardDefinition {
    let text = "Destroy target creature.\nInfusion — If you gained life this turn, that creature's controller loses 3 life.";
    CardDefinition {
        key: "sos.foolish_fate",
        scryfall_id: "d278f4c9-d20b-4a76-8c5c-4d3e985948b9",
        printed: PrintedCharacteristics {
            name: "Foolish Fate".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: text.into(),
            spell_effects: vec![
                Effect::destroy(ObjectSelector::Target(TargetSpec::creature())),
                Effect::If {
                    condition: gained_life_this_turn(),
                    then: vec![Effect::LoseLife {
                        player: PlayerSelector::TargetController,
                        amount: 3.into(),
                    }],
                    otherwise: Vec::new(),
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn lumaret_s_favor() -> CardDefinition {
    let text = "Infusion — When you cast this spell, copy it if you gained life this turn. You may choose new targets for the copy.\nTarget creature gets +2/+4 until end of turn.";
    CardDefinition {
        key: "sos.lumaret_s_favor",
        scryfall_id: "c5e7c856-8b71-44e6-8998-0b0b3ff0ef99",
        printed: PrintedCharacteristics {
            name: "Lumaret's Favor".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: text.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::YouCastThis,
                intervening_if: None,
                program: vec![Effect::If {
                    condition: gained_life_this_turn(),
                    then: vec![Effect::CopyTriggeringObject],
                    otherwise: Vec::new(),
                }]
                .into(),
            }],
            spell_effects: vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                Modification::pump(2, 4),
            )],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn moseo_vein_s_new_dean() -> CardDefinition {
    let text = "Flying\nWhen Moseo enters, create a 1/1 black and green Pest creature token with \"Whenever this token attacks, you gain 1 life.\"\nInfusion — At the beginning of your end step, if you gained life this turn, return up to one target creature card with mana value X or less from your graveyard to the battlefield, where X is the amount of life you gained this turn.";
    let target = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    CardDefinition {
        key: "sos.moseo_vein_s_new_dean",
        scryfall_id: "6877180c-22a1-4c4d-9178-316f4c34661b",
        printed: PrintedCharacteristics {
            name: "Moseo, Vein's New Dean".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Bird".into(), "Skeleton".into(), "Warlock".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flying]),
            text_box: text.into(),
            abilities: vec![
                Ability::enters(vec![Effect::create_tokens(
                    "token.black_green_pest_attack",
                    1,
                )]),
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                    intervening_if: Some(gained_life_this_turn()),
                    program: vec![Effect::TargetClause {
                        requirement: TargetRequirement {
                            max_mana_value: Some(Box::new(EffectValue::this_turn_count(
                                PlayerSelector::You,
                                TurnCount::LifeGained,
                            ))),
                            ..TargetRequirement::up_to(1, target.clone())
                        },
                        effects: vec![Effect::put_onto_battlefield(
                            ObjectSelector::Target(target),
                            false,
                        )],
                    }]
                    .into(),
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn old_growth_educator() -> CardDefinition {
    let text = "Reach, vigilance\nInfusion — When this creature enters, put two +1/+1 counters on it if you gained life this turn.";
    CardDefinition {
        key: "sos.old_growth_educator",
        scryfall_id: "eb7e858a-9b85-49b2-a379-ee656b64935a",
        printed: PrintedCharacteristics {
            name: "Old-Growth Educator".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Treefolk".into(), "Druid".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Vigilance]),
            text_box: text.into(),
            abilities: vec![Ability::enters(vec![Effect::If {
                condition: gained_life_this_turn(),
                then: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    2,
                )],
                otherwise: Vec::new(),
            }])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn poisoner_s_apprentice() -> CardDefinition {
    let text = "Infusion — When this creature enters, target creature an opponent controls gets -4/-4 until end of turn if you gained life this turn.";
    CardDefinition {
        key: "sos.poisoner_s_apprentice",
        scryfall_id: "3755a2e9-af55-4625-a006-2a86c7893a96",
        printed: PrintedCharacteristics {
            name: "Poisoner's Apprentice".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Orc".into(), "Warlock".into()],
            power: Some(2),
            toughness: Some(2),
            text_box: text.into(),
            abilities: vec![Ability::enters(vec![Effect::If {
                condition: gained_life_this_turn(),
                then: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature_opponent_controls()),
                    Modification::pump(-4, -4),
                )],
                otherwise: Vec::new(),
            }])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tenured_concocter() -> CardDefinition {
    let text = "Vigilance\nWhenever this creature becomes the target of a spell or ability an opponent controls, you may draw a card.\nInfusion — This creature gets +2/+0 as long as you gained life this turn.";
    CardDefinition {
        key: "sos.tenured_concocter",
        scryfall_id: "376c8b7d-1c90-47e1-bd01-e4c67f3fc4fc",
        printed: PrintedCharacteristics {
            name: "Tenured Concocter".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Troll".into(), "Druid".into()],
            power: Some(4),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            text_box: text.into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::BecomesTargeted {
                    subject: TriggerSubject::This,
                    by: Actor::Opponent,
                    spell: None,
                    players: false,
                    abilities_only: false,
                },
                intervening_if: None,
                program: vec![Effect::choose_one(vec![
                    vec![Effect::draw_cards(1.into())],
                    vec![],
                ])]
                .into(),
            }],
            statics: vec![StaticAbility::Continuous(StaticContinuous {
                scope: StaticScope::This,
                condition: Some(gained_life_this_turn()),
                characteristic_defining: false,
                modifications: vec![Modification::pump(2, 0)],
            })],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn thornfist_striker() -> CardDefinition {
    let text = "Ward {1} (Whenever this creature becomes the target of a spell or ability an opponent controls, counter it unless that player pays {1}.)\nInfusion — Creatures you control get +1/+0 and have trample as long as you gained life this turn.";
    CardDefinition {
        key: "sos.thornfist_striker",
        scryfall_id: "f6cb838e-a06a-46ae-a30f-e5192178c1cc",
        printed: PrintedCharacteristics {
            name: "Thornfist Striker".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Druid".into()],
            power: Some(3),
            toughness: Some(3),
            text_box: text.into(),
            statics: vec![
                StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse("{1}"))),
                StaticAbility::Continuous(StaticContinuous {
                    scope: StaticScope::matching(
                        Whose::controlled_by(Actor::You),
                        CardPredicate::creature(),
                        false,
                    ),
                    condition: Some(gained_life_this_turn()),
                    characteristic_defining: false,
                    modifications: vec![
                        Modification::pump(1, 0),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                    ],
                }),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tragedy_feaster() -> CardDefinition {
    let text = "Trample\nWard—Discard a card.\nInfusion — At the beginning of your end step, sacrifice a permanent unless you gained life this turn.";
    CardDefinition {
        key: "sos.tragedy_feaster",
        scryfall_id: "b93cbaad-8ed8-4a1d-b95a-20a616dfedc9",
        printed: PrintedCharacteristics {
            name: "Tragedy Feaster".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Demon".into()],
            power: Some(7),
            toughness: Some(6),
            keywords: Keywords::of(&[Keyword::Trample]),
            text_box: text.into(),
            statics: vec![StaticAbility::Ward(PaymentCost::Discard)],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: None,
                program: vec![Effect::If {
                    condition: Condition::not(gained_life_this_turn()),
                    then: vec![Effect::sacrifice(CardPredicate::default())],
                    otherwise: Vec::new(),
                }]
                .into(),
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ulna_alley_shopkeep() -> CardDefinition {
    let text = "Menace (This creature can't be blocked except by two or more creatures.)\nInfusion — This creature gets +2/+0 as long as you gained life this turn.";
    CardDefinition {
        key: "sos.ulna_alley_shopkeep",
        scryfall_id: "c25e1ae5-f17c-4eee-98f1-5681981af31c",
        printed: PrintedCharacteristics {
            name: "Ulna Alley Shopkeep".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Warlock".into()],
            power: Some(2),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Menace]),
            text_box: text.into(),
            statics: vec![StaticAbility::Continuous(StaticContinuous {
                scope: StaticScope::This,
                condition: Some(gained_life_this_turn()),
                characteristic_defining: false,
                modifications: vec![Modification::pump(2, 0)],
            })],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn withering_curse() -> CardDefinition {
    let text = "All creatures get -2/-2 until end of turn.\nInfusion — If you gained life this turn, destroy all creatures instead.";
    CardDefinition {
        key: "sos.withering_curse",
        scryfall_id: "50aaf618-dddb-4cbe-8231-d634b4498563",
        printed: PrintedCharacteristics {
            name: "Withering Curse".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: text.into(),
            spell_effects: vec![Effect::If {
                condition: gained_life_this_turn(),
                then: vec![Effect::destroy(ObjectSelector::each(
                    ObjectClause::creature(),
                ))],
                otherwise: vec![Effect::until_end_of_turn(
                    ObjectSelector::each(ObjectClause::creature()),
                    Modification::pump(-2, -2),
                )],
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn repartee(program: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::Casts {
            who: Actor::You,
            predicate: CardPredicate::instant_or_sorcery(),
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
            owner: Default::default(),
            cast_from: None,
            cast_outside_hand: false,
        },
        intervening_if: None,
        program: program.into(),
    }
}

fn plus_counter(on: ObjectSelector) -> Effect {
    Effect::put_counters(on, CounterKind::PlusOnePlusOne, 1)
}

fn conciliator_s_duelist() -> CardDefinition {
    let text = "When this creature enters, draw a card. Each player loses 1 life.
Repartee — Whenever you cast an instant or sorcery spell that targets a creature, exile up to one target creature. Return that card to the battlefield under its owner's control at the beginning of the next end step.";
    CardDefinition {
        key: "sos.conciliator_s_duelist",
        scryfall_id: "b654da8c-8e93-4d2b-9b10-4b55241bcfbc",
        printed: PrintedCharacteristics {
            name: "Conciliator's Duelist".into(),
            mana_cost: Some(ManaCost::parse("{W}{W}{B}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Kor".into(), "Warlock".into()],
            power: Some(4),
            toughness: Some(3),
            text_box: text.into(),
            abilities: vec![
                Ability::enters(vec![
                    Effect::draw_cards(1.into()),
                    Effect::LoseLife {
                        player: PlayerSelector::EachPlayer,
                        amount: 1.into(),
                    },
                ]),
                repartee(vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, TargetSpec::creature()),
                    effects: vec![
                        Effect::exile(ObjectSelector::Target(TargetSpec::creature())),
                        Effect::at_next_end_step(
                            ObjectSelector::Moved,
                            vec![Effect::return_to_owner(
                                ObjectSelector::Remembered,
                                false,
                                None,
                            )],
                        ),
                    ],
                }]),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn forum_necroscribe() -> CardDefinition {
    let text = "Ward—Discard a card.
Repartee — Whenever you cast an instant or sorcery spell that targets a creature, return target creature card from your graveyard to the battlefield.";
    CardDefinition {
        key: "sos.forum_necroscribe",
        scryfall_id: "67504a12-7414-4209-bf1c-624b4db19d52",
        printed: PrintedCharacteristics {
            name: "Forum Necroscribe".into(),
            mana_cost: Some(ManaCost::parse("{5}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Troll".into(), "Warlock".into()],
            power: Some(5),
            toughness: Some(4),
            text_box: text.into(),
            statics: vec![StaticAbility::Ward(PaymentCost::Discard)],
            abilities: vec![repartee(vec![Effect::put_onto_battlefield(
                ObjectSelector::Target(TargetSpec::graveyard_card_you_own(
                    CardPredicate::creature(),
                )),
                false,
            )])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn graduation_day() -> CardDefinition {
    let text = "Repartee — Whenever you cast an instant or sorcery spell that targets a creature, put a +1/+1 counter on target creature you control.";
    CardDefinition {
        key: "sos.graduation_day",
        scryfall_id: "db1cea01-123e-4b23-8b98-f94cabce3912",
        printed: PrintedCharacteristics {
            name: "Graduation Day".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            text_box: text.into(),
            abilities: vec![repartee(vec![plus_counter(ObjectSelector::Target(
                TargetSpec::creature_you_control(),
            ))])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn informed_inkwright() -> CardDefinition {
    let text = "Vigilance
Repartee — Whenever you cast an instant or sorcery spell that targets a creature, create a 1/1 white and black Inkling creature token with flying.";
    CardDefinition {
        key: "sos.informed_inkwright",
        scryfall_id: "5defb2d1-d0fb-4e7f-a5c7-3df99fe675d6",
        printed: PrintedCharacteristics {
            name: "Informed Inkwright".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            text_box: text.into(),
            abilities: vec![repartee(vec![Effect::create_tokens("token.inkling", 1)])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn inkling_mascot() -> CardDefinition {
    let text = "Repartee — Whenever you cast an instant or sorcery spell that targets a creature, this creature gains flying until end of turn. Surveil 1. (Look at the top card of your library. You may put it into your graveyard.)";
    CardDefinition {
        key: "sos.inkling_mascot",
        scryfall_id: "6d4a2f39-0e1e-4076-815a-2676a09a1aab",
        printed: PrintedCharacteristics {
            name: "Inkling Mascot".into(),
            mana_cost: Some(ManaCost::parse("{W}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Inkling".into(), "Cat".into()],
            power: Some(2),
            toughness: Some(2),
            text_box: text.into(),
            abilities: vec![repartee(vec![
                Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                ),
                Effect::surveil(1),
            ])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn inkshape_demonstrator() -> CardDefinition {
    let text = "Ward {2}
Repartee — Whenever you cast an instant or sorcery spell that targets a creature, this creature gets +1/+0 and gains lifelink until end of turn.";
    CardDefinition {
        key: "sos.inkshape_demonstrator",
        scryfall_id: "bcfac992-9984-4529-b9ff-a42d58832b34",
        printed: PrintedCharacteristics {
            name: "Inkshape Demonstrator".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elephant".into(), "Cleric".into()],
            power: Some(3),
            toughness: Some(4),
            text_box: text.into(),
            statics: vec![StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse(
                "{2}",
            )))],
            abilities: vec![repartee(Effect::pump_and_grant_until_end_of_turn(
                ObjectSelector::This,
                1,
                0,
                Keyword::Lifelink,
            ))],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn lecturing_scornmage() -> CardDefinition {
    let text = "Repartee — Whenever you cast an instant or sorcery spell that targets a creature, put a +1/+1 counter on this creature.";
    CardDefinition {
        key: "sos.lecturing_scornmage",
        scryfall_id: "ad07091e-8c24-43af-8ce8-031847bcaf30",
        printed: PrintedCharacteristics {
            name: "Lecturing Scornmage".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Warlock".into()],
            power: Some(1),
            toughness: Some(1),
            text_box: text.into(),
            abilities: vec![repartee(vec![plus_counter(ObjectSelector::This)])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn melancholic_poet() -> CardDefinition {
    let text = "Repartee — Whenever you cast an instant or sorcery spell that targets a creature, each opponent loses 1 life and you gain 1 life.";
    CardDefinition {
        key: "sos.melancholic_poet",
        scryfall_id: "d8309815-7035-47a5-acf2-2b2ac1e65037",
        printed: PrintedCharacteristics {
            name: "Melancholic Poet".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Bard".into()],
            power: Some(2),
            toughness: Some(2),
            text_box: text.into(),
            abilities: vec![repartee(vec![
                Effect::LoseLife {
                    player: PlayerSelector::EachOpponent,
                    amount: 1.into(),
                },
                Effect::gain_life(1),
            ])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rehearsed_debater() -> CardDefinition {
    let text = "Vigilance
Repartee — Whenever you cast an instant or sorcery spell that targets a creature, this creature gets +1/+1 until end of turn.";
    CardDefinition {
        key: "sos.rehearsed_debater",
        scryfall_id: "fc6a1425-6733-42a2-94d9-605966398092",
        printed: PrintedCharacteristics {
            name: "Rehearsed Debater".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Djinn".into(), "Bard".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            text_box: text.into(),
            abilities: vec![repartee(vec![Effect::until_end_of_turn(
                ObjectSelector::This,
                Modification::pump(1, 1),
            )])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn scolding_administrator() -> CardDefinition {
    let text = "Menace
Repartee — Whenever you cast an instant or sorcery spell that targets a creature, put a +1/+1 counter on this creature.
When this creature dies, if it had counters on it, put those counters on up to one target creature.";
    CardDefinition {
        key: "sos.scolding_administrator",
        scryfall_id: "69757177-aefa-44a6-81db-5ae9b5d2f117",
        printed: PrintedCharacteristics {
            name: "Scolding Administrator".into(),
            mana_cost: Some(ManaCost::parse("{W}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Dwarf".into(), "Cleric".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Menace]),
            text_box: text.into(),
            abilities: vec![
                repartee(vec![plus_counter(ObjectSelector::This)]),
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::This),
                    intervening_if: Some(Condition::TriggeringHadCounters),
                    program: vec![Effect::TargetClause {
                        requirement: TargetRequirement::up_to(1, TargetSpec::creature()),
                        effects: vec![Effect::PutCountersFrom {
                            from: ObjectSelector::This,
                            on: ObjectSelector::Target(TargetSpec::creature()),
                        }],
                    }]
                    .into(),
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn snooping_page() -> CardDefinition {
    let text = "Repartee — Whenever you cast an instant or sorcery spell that targets a creature, this creature can't be blocked this turn.
Whenever this creature deals combat damage to a player, you draw a card and lose 1 life.";
    CardDefinition {
        key: "sos.snooping_page",
        scryfall_id: "73d06987-8686-461b-b260-9a4fee6a3b32",
        printed: PrintedCharacteristics {
            name: "Snooping Page".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Cleric".into()],
            power: Some(2),
            toughness: Some(3),
            text_box: text.into(),
            abilities: vec![
                repartee(vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::Restriction(Restriction::CantBeBlocked),
                )]),
                Ability::Triggered {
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
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn stirring_hopesinger() -> CardDefinition {
    let text = "Flying, lifelink
Repartee — Whenever you cast an instant or sorcery spell that targets a creature, put a +1/+1 counter on each creature you control.";
    CardDefinition {
        key: "sos.stirring_hopesinger",
        scryfall_id: "21375667-b318-47f8-a482-9c8c2b5b14c0",
        printed: PrintedCharacteristics {
            name: "Stirring Hopesinger".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Bird".into(), "Bard".into()],
            power: Some(1),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Lifelink]),
            text_box: text.into(),
            abilities: vec![repartee(vec![plus_counter(
                ObjectSelector::each_you_control(CardPredicate::creature()),
            )])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn moment_of_reckoning() -> CardDefinition {
    let destroy = TargetSpec::permanent(CardPredicate::nonland());
    let return_card = TargetSpec::graveyard_card_you_own(
        CardPredicate::permanent().and_not(CardPredicate::land()),
    );
    CardDefinition {
        key: "sos.moment_of_reckoning",
        scryfall_id: "577d9dc8-7720-4dc9-b650-64b4729b309b",
        printed: PrintedCharacteristics {
            name: "Moment of Reckoning".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}{W}{B}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Choose up to four. You may choose the same mode more than once.\n• Destroy target nonland permanent.\n• Return target nonland permanent card from your graveyard to the battlefield.".into(),
            spell_effects: vec![Effect::Modal(Modes {
                up_to: Some(EffectValue::Fixed(4)),
                allow_repeat: true,
                modes: vec![
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(destroy.clone()),
                        effects: vec![Effect::destroy(ObjectSelector::Target(destroy))],
                    }],
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(return_card.clone()),
                        effects: vec![Effect::put_onto_battlefield(
                            ObjectSelector::Target(return_card),
                            false,
                        )],
                    }],
                ],
                ..Default::default()
            })],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn x_in_mana_cost() -> CardPredicate {
    CardPredicate {
        has_x_in_mana_cost: true,
        ..Default::default()
    }
}

fn geometers_arthropod() -> CardDefinition {
    let rest = Effect::put_in_library(ObjectSelector::Unselected, LibraryEnd::BottomRandom);
    CardDefinition {
        key: "sos.geometers_arthropod",
        scryfall_id: "ec0f3613-1edc-40e8-8f26-2e5ef13be55e",
        printed: PrintedCharacteristics {
            name: "Geometer's Arthropod".into(),
            mana_cost: Some(ManaCost::parse("{G}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Fractal".into(), "Crab".into()],
            power: Some(1),
            toughness: Some(4),
            text_box: "Whenever you cast a spell with {X} in its mana cost, look at the top X cards of your library. Put one of them into your hand and the rest on the bottom of your library in a random order.".into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, x_in_mana_cost()),
                intervening_if: None,
                program: vec![Effect::select_cards(
                    ObjectSelector::LibraryTop(Box::new(ObjectSelector::Triggering.property(
                        ObjectProperty::AnnouncedX,
                        Aggregate::Sum,
                    ))),
                    CardPredicate::default(),
                    1,
                    1.into(),
                    vec![Effect::put_in_hand_unrevealed(ObjectSelector::Selected), rest.clone()],
                    vec![rest],
                )].into(),
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn paradox_surveyor() -> CardDefinition {
    let rest = Effect::put_in_library(ObjectSelector::Unselected, LibraryEnd::BottomRandom);
    CardDefinition {
        key: "sos.paradox_surveyor",
        scryfall_id: "d7cb1af2-0302-46ff-8303-ae9d07541a01",
        printed: PrintedCharacteristics {
            name: "Paradox Surveyor".into(),
            mana_cost: Some(ManaCost::parse("{G}{G/U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Druid".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Reach]),
            text_box: "Reach\nWhen this creature enters, look at the top five cards of your library. You may reveal a land card or a card with {X} in its mana cost from among them and put it into your hand. Put the rest on the bottom of your library in a random order.".into(),
            abilities: vec![Ability::enters(vec![Effect::select_cards(
                ObjectSelector::LibraryTop(Box::new(5.into())),
                CardPredicate {
                    any_of: vec![CardPredicate::card_type(CardType::Land), x_in_mana_cost()],
                    ..Default::default()
                },
                0,
                1.into(),
                vec![
                    Effect::Reveal { what: ObjectSelector::Selected },
                    Effect::return_to_hand(ObjectSelector::Selected),
                    rest.clone(),
                ],
                vec![rest],
            )])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn matterbending_mage() -> CardDefinition {
    let creature = TargetSpec::permanent(CardPredicate::creature());
    CardDefinition {
        key: "sos.matterbending_mage",
        scryfall_id: "460c6afd-cddf-4fea-925f-b27517ff250a",
        printed: PrintedCharacteristics {
            name: "Matterbending Mage".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(2),
            text_box: "When this creature enters, return up to one other target creature to its owner's hand.\nWhenever you cast a spell with {X} in its mana cost, this creature can't be blocked this turn.".into(),
            abilities: vec![
                Ability::enters(vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        another: true,
                        ..TargetRequirement::up_to(1, creature.clone())
                    },
                    effects: vec![Effect::return_to_hand(ObjectSelector::Target(creature))],
                }]),
                Ability::Triggered {
                    condition: TriggerCondition::casts(Actor::You, x_in_mana_cost()),
                    intervening_if: None,
                    program: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::Restriction(Restriction::CantBeBlocked),
                    )].into(),
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mathemagics() -> CardDefinition {
    CardDefinition {
        key: "sos.mathemagics",
        scryfall_id: "cd3cc172-5609-4bc8-9d84-50680fed6df9",
        printed: PrintedCharacteristics {
            name: "Mathemagics".into(),
            mana_cost: Some(ManaCost::parse("{X}{X}{U}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Target player draws 2ˣ cards. (2⁰ = 1, 2¹ = 2, 2² = 4, 2³ = 8, 2⁴ = 16, 2⁵ = 32, and so on.)".into(),
            spell_effects: vec![Effect::DrawCards {
                who: PlayerSelector::Target(Box::new(TargetSpec::player())),
                count: EffectValue::Fixed(2).pow(EffectValue::X),
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn brush_off() -> CardDefinition {
    CardDefinition {
        key: "sos.brush_off",
        scryfall_id: "151eab82-d20f-433b-b3bb-1d44e2871d5c",
        printed: PrintedCharacteristics {
            name: "Brush Off".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{U}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "This spell costs {1}{U} less to cast if it targets an instant or sorcery spell.\nCounter target spell.".into(),
            statics: vec![CostModification::reduce(CostSubject::This, ManaCost::parse("{1}{U}"))
                .if_targets(CostTarget::Matching {
                    predicate: CardPredicate::instant_or_sorcery(),
                    per_counter: None,
                })
                .into()],
            spell_effects: vec![Effect::Counter {
                what: ObjectSelector::Target(TargetSpec::spell()),
                exile_if: None,
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ajanis_response() -> CardDefinition {
    CardDefinition {
        key: "sos.ajanis_response",
        scryfall_id: "9cd1417a-badc-4abd-a8ca-5b31f85c1072",
        printed: PrintedCharacteristics {
            name: "Ajani's Response".into(),
            mana_cost: Some(ManaCost::parse("{4}{W}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "This spell costs {3} less to cast if it targets a tapped creature.\nDestroy target creature.".into(),
            statics: vec![CostModification::reduce(CostSubject::This, 3)
                .if_targets(CostTarget::Matching {
                    predicate: CardPredicate {
                        card_type: Some(CardType::Creature),
                        tapped: true,
                        ..Default::default()
                    },
                    per_counter: None,
                })
                .into()],
            spell_effects: vec![Effect::destroy(ObjectSelector::Target(TargetSpec::creature()))],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn artifact_or_creature() -> CardPredicate {
    CardPredicate {
        card_types_any: vec![CardType::Artifact, CardType::Creature],
        ..Default::default()
    }
}

fn fix_whats_broken() -> CardDefinition {
    CardDefinition {
        key: "sos.fix_whats_broken",
        scryfall_id: "c0cd1d71-8e4a-4e00-80cd-83aec231fa57",
        printed: PrintedCharacteristics {
            name: "Fix What's Broken".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "As an additional cost to cast this spell, pay X life.\nReturn each artifact and creature card with mana value X from your graveyard to the battlefield.".into(),
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::LifeValue(Box::new(EffectValue::X)))],
            spell_effects: vec![Effect::move_to(
                ObjectSelector::Each {
                    clause: ObjectClause::graveyard_card_you_own(artifact_or_creature()),
                    exact_mana_value: Some(Box::new(EffectValue::X)),
                    controller: None,
                    except: None,
                    max_mana_value: None,
                },
                ZoneType::Battlefield,
            )],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn vicious_rivalry() -> CardDefinition {
    CardDefinition {
        key: "sos.vicious_rivalry",
        scryfall_id: "6fa9cd18-3181-4373-ab65-49bf9de9487f",
        printed: PrintedCharacteristics {
            name: "Vicious Rivalry".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "As an additional cost to cast this spell, pay X life.\nDestroy all artifacts and creatures with mana value X or less.".into(),
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::LifeValue(Box::new(EffectValue::X)))],
            spell_effects: vec![Effect::destroy(ObjectSelector::Each {
                clause: ObjectClause::permanent(artifact_or_creature()),
                controller: None,
                except: None,
                max_mana_value: Some(Box::new(EffectValue::X)),
                exact_mana_value: None,
            })],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn orysa_tide_choreographer() -> CardDefinition {
    let toughness = ObjectSelector::each_you_control(CardPredicate::creature())
        .property(ObjectProperty::Toughness, Aggregate::Sum);
    CardDefinition {
        key: "sos.orysa_tide_choreographer",
        scryfall_id: "010ed379-63f5-452c-9cd4-00d51647c0e3",
        printed: PrintedCharacteristics {
            name: "Orysa, Tide Choreographer".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Merfolk".into(), "Bard".into()],
            power: Some(2),
            toughness: Some(2),
            text_box: "This spell costs {3} less to cast if creatures you control have total toughness 10 or greater.\nWhen Orysa enters, draw two cards.".into(),
            statics: vec![CostModification::reduce(CostSubject::This, 3)
                .when(Condition::at_least(toughness, 10))
                .into()],
            abilities: vec![Ability::enters(vec![Effect::draw_cards(2.into())])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn witherbloom_the_balancer() -> CardDefinition {
    let creatures = ObjectSelector::each_you_control(CardPredicate::creature()).count();
    CardDefinition {
        key: "sos.witherbloom_the_balancer",
        scryfall_id: "ed7b2361-97c6-49e2-bf0b-4770f4ffe2f0",
        printed: PrintedCharacteristics {
            name: "Witherbloom, the Balancer".into(),
            mana_cost: Some(ManaCost::parse("{6}{B}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Elder".into(), "Dragon".into()],
            power: Some(5),
            toughness: Some(5),
            text_box: "Affinity for creatures (This spell costs {1} less to cast for each creature you control.)\nFlying, deathtouch\nInstant and sorcery spells you cast have affinity for creatures.".into(),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Deathtouch]),
            statics: vec![
                CostModification::reduce(CostSubject::This, creatures.clone()).into(),
                CostModification::reduce(
                    CostSubject::spells(CardPredicate::instant_or_sorcery()),
                    creatures,
                )
                .into(),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn group_project() -> CardDefinition {
    CardDefinition {
        key: "sos.group_project",
        scryfall_id: "e8abc1eb-6225-4b18-8502-b5324b818aed",
        printed: PrintedCharacteristics {
            name: "Group Project".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Create a 2/2 red and white Spirit creature token.\nFlashback—Tap three untapped creatures you control. (You may cast this card from your graveyard for its flashback cost. Then exile it.)".into(),
            spell_effects: vec![Effect::create_tokens("token.red_white_spirit", 1)],
            statics: vec![StaticAbility::flashback_with_extra(
                ManaCost::parse("{0}"),
                vec![PaymentCost::Tap(
                    TapCost {
                        predicate: CardPredicate::creature(),
                        count: 3,
                    },
                    Toward::Printed,
                )],
            )],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn molten_note() -> CardDefinition {
    CardDefinition {
        key: "sos.molten_note",
        scryfall_id: "506f69aa-7dc4-4dd7-990a-7371fc1762c0",
        printed: PrintedCharacteristics {
            name: "Molten Note".into(),
            mana_cost: Some(ManaCost::parse("{X}{R}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Molten Note deals damage to target creature equal to the amount of mana spent to cast this spell. Untap all creatures you control.\nFlashback {6}{R}{W} (You may cast this card from your graveyard for its flashback cost. Then exile it.)".into(),
            spell_effects: vec![
                Effect::deal_damage(
                    EffectValue::ManaSpentToCast { color: None },
                    ObjectSelector::Target(TargetSpec::creature()),
                ),
                Effect::Untap {
                    what: ObjectSelector::each_you_control(CardPredicate::creature()),
                },
            ],
            statics: vec![StaticAbility::flashback(ManaCost::parse("{6}{R}{W}"))],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn pterafractyl() -> CardDefinition {
    CardDefinition {
        key: "sos.pterafractyl",
        scryfall_id: "ecd33152-e290-4505-addd-a8d08cefdddd",
        printed: PrintedCharacteristics {
            name: "Pterafractyl".into(),
            mana_cost: Some(ManaCost::parse("{X}{G}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Dinosaur".into(), "Fractal".into()],
            power: Some(1),
            toughness: Some(0),
            keywords: Keywords::of(&[Keyword::Flying]),
            text_box: "Flying\nThis creature enters with X +1/+1 counters on it.\nWhen this creature enters, you gain 2 life.".into(),
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                tapped_if: None,
                on: EntryScope::This,
                kind: CounterKind::PlusOnePlusOne,
                count: EffectValue::X,
                condition: None,
            }],
            abilities: vec![Ability::when_enters(TriggerSubject::This, vec![Effect::gain_life(2)])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn soaring_stoneglider() -> CardDefinition {
    CardDefinition {
        key: "sos.soaring_stoneglider",
        scryfall_id: "2fbe446b-60fd-43da-8358-985392293af8",
        printed: PrintedCharacteristics {
            name: "Soaring Stoneglider".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elephant".into(), "Cleric".into()],
            power: Some(4),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            text_box: "As an additional cost to cast this spell, exile two cards from your graveyard or pay {1}{W}.\nFlying, vigilance".into(),
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::AnyOf(vec![
                PaymentCost::ExileFromGraveyard {
                    predicate: CardPredicate::default(),
                    count: 2,
                },
                PaymentCost::Mana(ManaCost::parse("{1}{W}")),
            ]))],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn slumbering_trudge() -> CardDefinition {
    CardDefinition {
        key: "sos.slumbering_trudge",
        scryfall_id: "3a925370-58ac-4181-9acc-db7b0e0abf17",
        printed: PrintedCharacteristics {
            name: "Slumbering Trudge".into(),
            mana_cost: Some(ManaCost::parse("{X}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Plant".into(), "Beast".into()],
            power: Some(6),
            toughness: Some(6),
            text_box: "This creature enters with a number of stun counters on it equal to three minus X. If X is 2 or less, it enters tapped. (If a permanent with a stun counter would become untapped, remove one from it instead.)".into(),
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                on: EntryScope::This,
                kind: CounterKind::Stun,
                count: EffectValue::Fixed(3).minus(EffectValue::X),
                tapped_if: Some(Box::new(Condition::Compare {
                    left: Box::new(EffectValue::X),
                    op: CompareOp::Le,
                    right: Box::new(2.into()),
                })),
                condition: None,
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn embrace_the_paradox() -> CardDefinition {
    CardDefinition {
        key: "sos.embrace_the_paradox",
        scryfall_id: "c0cf5e0f-3668-46f2-850d-d91a538e8ead",
        printed: PrintedCharacteristics {
            name: "Embrace the Paradox".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}{U}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "Draw three cards. You may put a land card from your hand onto the battlefield tapped.".into(),
            spell_effects: vec![
                Effect::draw_cards(3.into()),
                Effect::select_cards(
                    ObjectSelector::Zone(ZoneType::Hand),
                    CardPredicate::land(),
                    0,
                    1.into(),
                    vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                    vec![],
                ),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn stress_dream() -> CardDefinition {
    CardDefinition {
        key: "sos.stress_dream",
        scryfall_id: "1ec40a1b-51e7-4a35-966c-ab2a10f21a80",
        printed: PrintedCharacteristics {
            name: "Stress Dream".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}{R}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "Stress Dream deals 5 damage to up to one target creature. Look at the top two cards of your library. Put one of those cards into your hand and the other on the bottom of your library.".into(),
            targeting: vec![TargetRequirement::up_to(1, TargetSpec::creature())],
            spell_effects: vec![
                Effect::DealDamage {
                    amount: 5.into(),
                    what: ObjectSelector::Target(TargetSpec::creature()),
                    by: None,
                },
                Effect::look_at_top(
                    2,
                    CardPredicate::default(),
                    1,
                    1,
                    Effect::put_in_hand_unrevealed(ObjectSelector::Selected),
                    LibraryEnd::Bottom,
                ),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn visionarys_dance() -> CardDefinition {
    CardDefinition {
        key: "sos.visionarys_dance",
        scryfall_id: "846a0e79-a530-429e-8f7f-4b87f1b0156e",
        printed: PrintedCharacteristics {
            name: "Visionary's Dance".into(),
            mana_cost: Some(ManaCost::parse("{5}{U}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Create two 3/3 blue and red Elemental creature tokens with flying.\n{2}, Discard this card: Look at the top two cards of your library. Put one of them into your hand and the other into your graveyard.".into(),
            spell_effects: vec![Effect::create_tokens("token.blue_red_elemental", 2)],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Hand,
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![PaymentCost::source(How::Discarded)],
                effects: vec![Effect::select_cards(
                    ObjectSelector::LibraryTop(Box::new(2.into())),
                    CardPredicate::default(),
                    1,
                    1.into(),
                    vec![
                        Effect::put_in_hand_unrevealed(ObjectSelector::Selected),
                        Effect::move_to(ObjectSelector::Unselected, ZoneType::Graveyard),
                    ],
                    vec![],
                )],
                ..Default::default()
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn borrowed_knowledge() -> CardDefinition {
    let discard = Effect::DiscardHand {
        who: PlayerSelector::You,
    };
    CardDefinition {
        key: "sos.borrowed_knowledge",
        scryfall_id: "a3226e14-554d-47c9-b8b6-dfeb53cc41ba",
        printed: PrintedCharacteristics {
            name: "Borrowed Knowledge".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Choose one —\n• Discard your hand, then draw cards equal to the number of cards in target opponent's hand.\n• Discard your hand, then draw cards equal to the number of cards discarded this way.".into(),
            spell_effects: vec![Effect::choose_one(vec![
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::opponent()),
                    effects: vec![
                        discard.clone(),
                        Effect::draw_cards(EffectValue::player(
                            PlayerSelector::TargetClause(0),
                            PlayerQuantity::CardsInHand,
                        )),
                    ],
                }],
                vec![discard, Effect::draw_cards(ObjectSelector::CardsThisWay.count())],
            ])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn steal_the_show() -> CardDefinition {
    let damage_target = TargetSpec::permanent(CardPredicate {
        card_types_any: vec![CardType::Creature, CardType::Planeswalker],
        ..Default::default()
    });
    CardDefinition {
        key: "sos.steal_the_show",
        scryfall_id: "7ac6649f-980e-4404-9c05-458c30578ecc",
        printed: PrintedCharacteristics {
            name: "Steal the Show".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Choose one or both —\n• Target player discards any number of cards, then draws that many cards.\n• Steal the Show deals damage equal to the number of instant and sorcery cards in your graveyard to target creature or planeswalker.".into(),
            spell_effects: vec![Effect::Modal(Modes {
                min: 1,
                up_to: Some(2.into()),
                modes: vec![
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(TargetSpec::player()),
                        effects: vec![Effect::ForPlayer {
                            player: PlayerSelector::TargetClause(0),
                            effects: vec![Effect::select_cards(
                                ObjectSelector::Zone(ZoneType::Hand),
                                CardPredicate::default(),
                                0,
                                EffectValue::player(PlayerSelector::You, PlayerQuantity::CardsInHand),
                                vec![
                                    Effect::Discard {
                                        what: ObjectSelector::Selected,
                                        count: ObjectSelector::Selected.count(),
                                    },
                                    Effect::draw_cards(ObjectSelector::CardsThisWay.count()),
                                ],
                                vec![],
                            )],
                        }],
                    }],
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(damage_target.clone()),
                        effects: vec![Effect::deal_damage(
                            ObjectSelector::graveyard(Actor::You, CardPredicate::instant_or_sorcery()).count(),
                            ObjectSelector::Target(damage_target),
                        )],
                    }],
                ],
                ..Default::default()
            })],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn colossus_of_the_blood_age() -> CardDefinition {
    CardDefinition {
        key: "sos.colossus_of_the_blood_age",
        scryfall_id: "bfa7f0a4-6b65-4e53-ba00-848df260d8e3",
        printed: PrintedCharacteristics {
            name: "Colossus of the Blood Age".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}{W}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Construct".into()],
            power: Some(6),
            toughness: Some(6),
            text_box: "When this creature enters, it deals 3 damage to each opponent and you gain 3 life.\nWhen this creature dies, discard any number of cards, then draw that many cards plus one.".into(),
            abilities: vec![
                Ability::enters(vec![
                    Effect::DealDamageToPlayer {
                        by: None,
                        player: PlayerSelector::EachOpponent,
                        amount: 3.into(),
                    },
                    Effect::gain_life(3),
                ]),
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::This),
                    intervening_if: None,
                    program: vec![Effect::select_cards(
                        ObjectSelector::Zone(ZoneType::Hand),
                        CardPredicate::default(),
                        0,
                        EffectValue::player(PlayerSelector::You, PlayerQuantity::CardsInHand),
                        vec![
                            Effect::Discard {
                                what: ObjectSelector::Selected,
                                count: ObjectSelector::Selected.count(),
                            },
                            Effect::draw_cards(ObjectSelector::CardsThisWay.count().plus(1)),
                        ],
                        vec![Effect::draw_cards(1.into())],
                    )]
                    .into(),
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mind_roots() -> CardDefinition {
    CardDefinition {
        key: "sos.mind_roots",
        scryfall_id: "9d5fdbda-ebbe-45d6-a668-5ddee057a063",
        printed: PrintedCharacteristics {
            name: "Mind Roots".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Target player discards two cards. Put up to one land card discarded this way onto the battlefield tapped under your control.".into(),
            spell_effects: vec![Effect::TargetClause {
                requirement: TargetRequirement::one(TargetSpec::player()),
                effects: vec![
                    Effect::Discard {
                        what: ObjectSelector::Target(TargetSpec::player()),
                        count: 2.into(),
                    },
                    // The discard can be redirected to a public zone (CR 400.7j).
                    Effect::select_cards(
                        ObjectSelector::CardsThisWay,
                        CardPredicate::card_type(CardType::Land),
                        0,
                        1.into(),
                        vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                        vec![],
                    ),
                ],
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn planar_engineering() -> CardDefinition {
    CardDefinition {
        key: "sos.planar_engineering",
        scryfall_id: "c83b96a3-ddfd-4d11-8a85-5bf62087cbb9",
        printed: PrintedCharacteristics {
            name: "Planar Engineering".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Sacrifice two lands. Search your library for four basic land cards, put them onto the battlefield tapped, then shuffle.".into(),
            spell_effects: vec![
                Effect::EachPlayerChooses {
                    from: ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Land)),
                    own: true,
                    starting_with_you: false,
                    chooser: Some(PlayerSelector::You),
                    per_chooser: false,
                    min: 2.into(),
                    max: Some(2.into()),
                    max_total_power: None,
                    effects: vec![Effect::Sacrifice {
                        who: PlayerSelector::You,
                        what: ObjectSelector::Selected,
                        optional: false,
                        exploit: false,
                    }],
                },
                Effect::search_library(
                    CardPredicate::basic_land(),
                    4.into(),
                    vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                ),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn pox_plague() -> CardDefinition {
    let permanents = CardPredicate::default();
    let choose_half = |from, count: EffectValue, effect| {
        let half = count.div_down(2);
        Effect::EachPlayerChooses {
            from,
            own: true,
            starting_with_you: false,
            chooser: None,
            per_chooser: true,
            min: half.clone(),
            max: Some(half),
            max_total_power: None,
            effects: vec![effect],
        }
    };
    CardDefinition {
        key: "sos.pox_plague",
        scryfall_id: "9c99c17b-ad3a-4859-97e8-469718b81cd9",
        printed: PrintedCharacteristics {
            name: "Pox Plague".into(),
            mana_cost: Some(ManaCost::parse("{B}{B}{B}{B}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Each player loses half their life, then discards half the cards in their hand, then sacrifices half the permanents they control of their choice. Round down each time.".into(),
            spell_effects: vec![
                Effect::ForPlayer {
                    player: PlayerSelector::EachPlayer,
                    effects: vec![Effect::LoseLife {
                        player: PlayerSelector::You,
                        amount: EffectValue::player(PlayerSelector::You, PlayerQuantity::LifeTotal)
                            .div_down(2),
                    }],
                },
                choose_half(
                    ObjectSelector::Zone(ZoneType::Hand),
                    EffectValue::player(PlayerSelector::You, PlayerQuantity::CardsInHand),
                    Effect::Discard {
                        what: ObjectSelector::Selected,
                        count: ObjectSelector::Selected.count(),
                    },
                ),
                choose_half(
                    ObjectSelector::each(ObjectClause::permanent(permanents.clone())),
                    ObjectSelector::each_you_control(permanents).count(),
                    Effect::Sacrifice {
                        who: PlayerSelector::EachPlayer,
                        what: ObjectSelector::Selected,
                        optional: false,
                        exploit: false,
                    },
                ),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn end_of_the_hunt() -> CardDefinition {
    let eligible = CardPredicate::creature_or_planeswalker();
    let greatest = ObjectSelector::each_you_control(eligible.clone())
        .property(ObjectProperty::ManaValue, Aggregate::Max);
    CardDefinition {
        key: "sos.end_of_the_hunt",
        scryfall_id: "0809b51a-6a05-4f18-9bf4-1b8382da648f",
        printed: PrintedCharacteristics {
            name: "End of the Hunt".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Target opponent exiles a creature or planeswalker they control with the greatest mana value among creatures and planeswalkers they control.".into(),
            spell_effects: vec![Effect::ForPlayer {
                player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                effects: vec![Effect::select_cards(
                    ObjectSelector::Each {
                        clause: ObjectClause::permanent_you_control(eligible),
                        controller: None,
                        except: None,
                        max_mana_value: None,
                        exact_mana_value: Some(Box::new(greatest)),
                    },
                    CardPredicate::default(),
                    1,
                    1.into(),
                    vec![Effect::exile(ObjectSelector::Selected)],
                    vec![],
                )],
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn erode() -> CardDefinition {
    CardDefinition {
        key: "sos.erode",
        scryfall_id: "32e670da-7563-4f6a-a7db-4c126a440eb8",
        printed: PrintedCharacteristics {
            name: "Erode".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "Destroy target creature or planeswalker. Its controller may search their library for a basic land card, put it onto the battlefield tapped, then shuffle.".into(),
            spell_effects: vec![
                Effect::destroy(ObjectSelector::Target(TargetSpec::permanent(
                    CardPredicate::creature_or_planeswalker(),
                ))),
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
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dinas_guidance() -> CardDefinition {
    CardDefinition {
        key: "sos.dinas_guidance",
        scryfall_id: "775c1e50-08a4-413f-ab0f-f1c2a79cfe94",
        printed: PrintedCharacteristics {
            name: "Dina's Guidance".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}{G}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "Search your library for a creature card, reveal it, put it into your hand or graveyard, then shuffle.".into(),
            spell_effects: vec![Effect::search_library(
                CardPredicate::creature(),
                1.into(),
                vec![
                    Effect::Reveal { what: ObjectSelector::Selected },
                    Effect::Modal(Modes {
                        modes: [ZoneType::Hand, ZoneType::Graveyard]
                            .map(|zone| vec![Effect::move_to(ObjectSelector::Selected, zone)])
                            .into(),
                        ..Default::default()
                    }),
                ],
            )],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn flow_state() -> CardDefinition {
    let has_in_graveyard = |card_type| {
        Condition::at_least(
            ObjectSelector::graveyard(Actor::You, CardPredicate::card_type(card_type)).count(),
            1,
        )
    };
    let take = |count| {
        Effect::look_at_top(
            3,
            CardPredicate::default(),
            count,
            count,
            Effect::put_in_hand_unrevealed(ObjectSelector::Selected),
            LibraryEnd::Bottom,
        )
    };
    CardDefinition {
        key: "sos.flow_state",
        scryfall_id: "47d6093b-b1b6-4956-8bfd-02cce899f832",
        printed: PrintedCharacteristics {
            name: "Flow State".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Look at the top three cards of your library. Put one of them into your hand and the rest on the bottom of your library in any order. If there is an instant card and a sorcery card in your graveyard, instead put two of them into your hand and the rest on the bottom of your library in any order.".into(),
            spell_effects: vec![Effect::If {
                condition: Condition::AllOf(vec![
                    has_in_graveyard(CardType::Instant),
                    has_in_graveyard(CardType::Sorcery),
                ]),
                then: vec![take(2)],
                otherwise: vec![take(1)],
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn divergent_equation() -> CardDefinition {
    let target = TargetSpec::graveyard_card_you_own(CardPredicate::instant_or_sorcery());
    CardDefinition {
        key: "sos.divergent_equation",
        scryfall_id: "26295e25-f1bf-4665-ba00-dad35c49bbc2",
        printed: PrintedCharacteristics {
            name: "Divergent Equation".into(),
            mana_cost: Some(ManaCost::parse("{X}{X}{U}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "Return up to X target instant and/or sorcery cards from your graveyard to your hand.\nExile Divergent Equation.".into(),
            targeting: vec![TargetRequirement {
                max_x: true,
                ..TargetRequirement::up_to(1, target.clone())
            }],
            spell_effects: vec![
                Effect::move_to(ObjectSelector::Targets(target), ZoneType::Hand),
                Effect::exile(ObjectSelector::This),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mind_into_matter() -> CardDefinition {
    CardDefinition {
        key: "sos.mind_into_matter",
        scryfall_id: "0a7f0fdf-1d4b-4458-a19c-274611e8a59a",
        printed: PrintedCharacteristics {
            name: "Mind into Matter".into(),
            mana_cost: Some(ManaCost::parse("{X}{G}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Draw X cards. Then you may put a permanent card with mana value X or less from your hand onto the battlefield tapped.".into(),
            spell_effects: vec![
                Effect::draw_cards(EffectValue::X),
                Effect::SelectCards {
                    from: ObjectSelector::Zone(ZoneType::Hand),
                    predicate: CardPredicate::permanent(),
                    min: 0,
                    max: 1.into(),
                    max_mana_value: Some(Box::new(EffectValue::X)),
                    effects: vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                    if_declined: vec![],
                    may: false,
                    distinct_names: false,
                    random: false,
                    max_total_mana_value: None,
                    slots: vec![],
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn page_loose_leaf() -> CardDefinition {
    CardDefinition {
        key: "sos.page_loose_leaf",
        scryfall_id: "8c6fecfd-8241-4cf0-b1eb-19472b99e0ed",
        printed: PrintedCharacteristics {
            name: "Page, Loose Leaf".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Construct".into()],
            power: Some(0),
            toughness: Some(2),
            text_box: "{T}: Add {C}.\nGrandeur — Discard another card named Page, Loose Leaf: Reveal cards from the top of your library until you reveal an instant or sorcery card. Put that card into your hand and the rest on the bottom of your library in a random order.".into(),
            mana_abilities: vec![ManaAbility { mana: Mana::parse("C") }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::DiscardMatching(Box::new(CardPredicate::namesake()))],
                effects: vec![Effect::reveal_until_to(
                    CardPredicate::instant_or_sorcery(),
                    ZoneType::Hand,
                )],
                ..Default::default()
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn practiced_offense() -> CardDefinition {
    let creature = TargetSpec::creature();
    let target = ObjectSelector::Target(creature.clone());
    CardDefinition {
        key: "sos.practiced_offense",
        scryfall_id: "79c7cf94-c0a1-432d-90d7-7f0599c2e7a8",
        printed: PrintedCharacteristics {
            name: "Practiced Offense".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Put a +1/+1 counter on each creature target player controls. Target creature gains your choice of double strike or lifelink until end of turn.\nFlashback {1}{W} (You may cast this card from your graveyard for its flashback cost. Then exile it.)".into(),
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::player()),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::each_controlled_by(BoundController::TargetPlayer, CardPredicate::creature()),
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::one(creature),
                    effects: vec![Effect::If {
                        condition: Condition::at_least(target.clone().count(), 1),
                        then: vec![Effect::choose_one(
                            [Keyword::DoubleStrike, Keyword::Lifelink].map(|keyword| vec![
                                Effect::until_end_of_turn(target.clone(), Modification::AddKeywords(Keywords::of(&[keyword]))),
                            ]).into(),
                        )],
                        otherwise: vec![],
                    }],
                },
            ],
            statics: vec![StaticAbility::flashback(ManaCost::parse("{1}{W}"))],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn run_behind() -> CardDefinition {
    let creature = TargetSpec::creature();
    CardDefinition {
        key: "sos.run_behind",
        scryfall_id: "40ecc34b-4cd0-4998-bbf4-7faa6fd3d7e0",
        printed: PrintedCharacteristics {
            name: "Run Behind".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "This spell costs {1} less to cast if it targets an attacking creature.\nTarget creature's owner puts it on their choice of the top or bottom of their library.".into(),
            targeting: vec![TargetRequirement::one(creature.clone())],
            spell_effects: vec![Effect::OwnerPutsIntoLibrary {
                if_top: vec![],
                target: creature,
                top: true,
            }],
            statics: vec![CostModification::reduce(CostSubject::This, 1)
                .if_targets(CostTarget::Matching {
                    predicate: CardPredicate {
                        attacking: true,
                        ..CardPredicate::creature()
                    },
                    per_counter: None,
                })
                .into()],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn stirring_honormancer() -> CardDefinition {
    CardDefinition {
        key: "sos.stirring_honormancer",
        scryfall_id: "ee84b04d-78fc-416f-9166-72e5417c3e17",
        printed: PrintedCharacteristics {
            name: "Stirring Honormancer".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{W/B}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Rhino".into(), "Bard".into()],
            power: Some(4),
            toughness: Some(5),
            text_box: "When this creature enters, look at the top X cards of your library, where X is the number of creatures you control. Put one of those cards into your hand and the rest into your graveyard.".into(),
            abilities: vec![Ability::enters(vec![Effect::select_cards(
                ObjectSelector::LibraryTop(Box::new(
                    ObjectSelector::each_you_control(CardPredicate::creature()).count(),
                )),
                CardPredicate::default(),
                1,
                1.into(),
                vec![
                    Effect::put_in_hand_unrevealed(ObjectSelector::Selected),
                    Effect::move_to(ObjectSelector::Unselected, ZoneType::Graveyard),
                ],
                vec![],
            )])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn zimones_experiment() -> CardDefinition {
    let land = CardPredicate::card_type(CardType::Land);
    let creature = CardPredicate::creature();
    let rest = Effect::put_in_library(ObjectSelector::Unselected, LibraryEnd::BottomRandom);
    CardDefinition {
        key: "sos.zimones_experiment",
        scryfall_id: "a6597852-4267-4ea6-a391-f927e4833be2",
        printed: PrintedCharacteristics {
            name: "Zimone's Experiment".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Look at the top five cards of your library. You may reveal up to two creature and/or land cards from among them, then put the rest on the bottom of your library in a random order. Put all land cards revealed this way onto the battlefield tapped and put all creature cards revealed this way into your hand.".into(),
            spell_effects: vec![Effect::select_cards(
                ObjectSelector::LibraryTop(Box::new(5.into())),
                CardPredicate {
                    any_of: vec![land.clone(), creature.clone()],
                    ..Default::default()
                },
                0,
                2.into(),
                vec![
                    Effect::Reveal { what: ObjectSelector::Selected },
                    rest.clone(),
                    Effect::put_onto_battlefield(ObjectSelector::Selected.matching(land), true),
                    Effect::return_to_hand(ObjectSelector::Selected.matching(creature)),
                ],
                vec![rest],
            )],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn glorious_decay() -> CardDefinition {
    let artifact = TargetSpec::permanent(CardPredicate::card_type(CardType::Artifact));
    let flyer = TargetSpec::permanent(CardPredicate {
        keyword: Some(Keyword::Flying),
        ..CardPredicate::creature()
    });
    let grave_card = TargetSpec::graveyard_card(CardPredicate::default());
    CardDefinition {
        key: "sos.glorious_decay",
        scryfall_id: "a335f396-1004-4fee-842a-a35ff6ba17f2",
        printed: PrintedCharacteristics {
            name: "Glorious Decay".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "Choose one —\n• Destroy target artifact.\n• Glorious Decay deals 4 damage to target creature with flying.\n• Exile target card from a graveyard. Draw a card.".into(),
            spell_effects: vec![Effect::Modal(Modes {
                modes: vec![
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(artifact),
                        effects: vec![Effect::destroy(ObjectSelector::ClauseTarget(0))],
                    }],
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(flyer),
                        effects: vec![Effect::deal_damage(4, ObjectSelector::ClauseTarget(0))],
                    }],
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(grave_card),
                        effects: vec![
                            Effect::exile(ObjectSelector::ClauseTarget(0)),
                            Effect::draw_cards(1.into()),
                        ],
                    }],
                ],
                ..Default::default()
            })],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn proctors_gaze() -> CardDefinition {
    let target = TargetSpec::permanent(CardPredicate::nonland());
    CardDefinition {
        key: "sos.proctors_gaze",
        scryfall_id: "b127d543-0a90-4af6-9410-94d5cd30389e",
        printed: PrintedCharacteristics {
            name: "Proctor's Gaze".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}{U}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "Return up to one target nonland permanent to its owner's hand. Search your library for a basic land card, put it onto the battlefield tapped, then shuffle.".into(),
            targeting: vec![TargetRequirement::up_to(1, target.clone())],
            spell_effects: vec![
                Effect::return_to_hand(ObjectSelector::Target(target)),
                Effect::search_library(
                    CardPredicate::basic_land(),
                    1.into(),
                    vec![Effect::put_onto_battlefield(ObjectSelector::Selected, true)],
                ),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn traumatic_critique() -> CardDefinition {
    CardDefinition {
        key: "sos.traumatic_critique",
        scryfall_id: "2a812fa7-4599-4e25-97db-20ffc6bc0b26",
        printed: PrintedCharacteristics {
            name: "Traumatic Critique".into(),
            mana_cost: Some(ManaCost::parse("{X}{U}{R}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "Traumatic Critique deals X damage to any target. Draw two cards, then discard a card.".into(),
            spell_effects: vec![
                Effect::deal_damage(EffectValue::X, ObjectSelector::Target(TargetSpec::any_target())),
                Effect::draw_cards(2.into()),
                Effect::Discard {
                    what: ObjectSelector::you(),
                    count: 1.into(),
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cost_of_brilliance() -> CardDefinition {
    CardDefinition {
        key: "sos.cost_of_brilliance",
        scryfall_id: "3a46816b-9f75-4c72-9ec6-cded6a4a0d01",
        printed: PrintedCharacteristics {
            name: "Cost of Brilliance".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Target player draws two cards and loses 2 life. Put a +1/+1 counter on up to one target creature.".into(),
            targeting: vec![
                TargetRequirement::one(TargetSpec::player()),
                TargetRequirement::up_to(1, TargetSpec::creature()),
            ],
            spell_effects: vec![
                Effect::DrawCards {
                    who: PlayerSelector::TargetClause(0),
                    count: 2.into(),
                },
                Effect::LoseLife {
                    player: PlayerSelector::TargetClause(0),
                    amount: 2.into(),
                },
                Effect::put_counters(ObjectSelector::ClauseTarget(1), CounterKind::PlusOnePlusOne, 1),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dissection_practice() -> CardDefinition {
    CardDefinition {
        key: "sos.dissection_practice",
        scryfall_id: "ddbf1242-6832-475e-9a77-65dd9b4bb32a",
        printed: PrintedCharacteristics {
            name: "Dissection Practice".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "Target opponent loses 1 life and you gain 1 life.\nUp to one target creature gets +1/+1 until end of turn.\nUp to one target creature gets -1/-1 until end of turn.".into(),
            targeting: vec![
                TargetRequirement::one(TargetSpec::opponent()),
                TargetRequirement::up_to(1, TargetSpec::creature()),
                TargetRequirement::up_to(1, TargetSpec::creature()),
            ],
            spell_effects: vec![
                Effect::LoseLife {
                    player: PlayerSelector::TargetClause(0),
                    amount: 1.into(),
                },
                Effect::GainLife { amount: 1.into() },
                Effect::until_end_of_turn(ObjectSelector::ClauseTarget(1), Modification::pump(1, 1)),
                Effect::until_end_of_turn(ObjectSelector::ClauseTarget(2), Modification::pump(-1, -1)),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn homesickness() -> CardDefinition {
    let creatures = ObjectSelector::ClauseTarget(1);
    CardDefinition {
        key: "sos.homesickness",
        scryfall_id: "6e4a1f82-b0b1-4608-91f8-130bee731435",
        printed: PrintedCharacteristics {
            name: "Homesickness".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}{U}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "Target player draws two cards. Tap up to two target creatures. Put a stun counter on each of them. (If a permanent with a stun counter would become untapped, remove one from it instead.)".into(),
            targeting: vec![
                TargetRequirement::one(TargetSpec::player()),
                TargetRequirement::up_to(2, TargetSpec::creature()),
            ],
            spell_effects: vec![
                Effect::DrawCards {
                    who: PlayerSelector::TargetClause(0),
                    count: 2.into(),
                },
                Effect::tap(creatures.clone()),
                Effect::put_counters(creatures, CounterKind::Stun, 1),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn render_speechless() -> CardDefinition {
    CardDefinition {
        key: "sos.render_speechless",
        scryfall_id: "25bbb1c7-14e8-444f-ab98-e95f50927460",
        printed: PrintedCharacteristics {
            name: "Render Speechless".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Target opponent reveals their hand. You choose a nonland card from it. That player discards that card.\nPut two +1/+1 counters on up to one target creature.".into(),
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::opponent()),
                    effects: vec![Effect::RevealHandDiscardChosen {
                        target: TargetSpec::opponent(),
                        predicate: CardPredicate::nonland(),
                        optional: false,
                    }],
                },
                Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, TargetSpec::creature()),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::Target(TargetSpec::creature()),
                        CounterKind::PlusOnePlusOne,
                        2,
                    )],
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn vibrant_outburst() -> CardDefinition {
    CardDefinition {
        key: "sos.vibrant_outburst",
        scryfall_id: "f9ba68ef-6efc-4249-8b74-e33f47173902",
        printed: PrintedCharacteristics {
            name: "Vibrant Outburst".into(),
            mana_cost: Some(ManaCost::parse("{U}{R}")),
            types: CardTypes::new([CardType::Instant]),
            text_box:
                "Vibrant Outburst deals 3 damage to any target. Tap up to one target creature."
                    .into(),
            targeting: vec![
                TargetRequirement::one(TargetSpec::any_target()),
                TargetRequirement::up_to(1, TargetSpec::creature()),
            ],
            spell_effects: vec![
                Effect::DealDamage {
                    amount: 3.into(),
                    what: ObjectSelector::ClauseTarget(0),
                    by: None,
                },
                Effect::tap(ObjectSelector::ClauseTarget(1)),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn imperious_inkmage() -> CardDefinition {
    CardDefinition {
        key: "sos.imperious_inkmage",
        scryfall_id: "d5df1c3f-2536-4476-b8cd-34b026c38366",
        printed: PrintedCharacteristics {
            name: "Imperious Inkmage".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}{B}")),
            types: CardTypes::new([CardType::Creature]),
            text_box: "Vigilance\nWhen this creature enters, surveil 2. (Look at the top two cards of your library, then put any number of them into your graveyard and the rest on top of your library in any order.)".into(),
            subtypes: vec!["Orc".into(), "Warlock".into()],
power: Some(3),
toughness: Some(3),
keywords: Keywords::of(&[Keyword::Vigilance]),
abilities: vec![Ability::enters(vec![Effect::surveil(2)])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn muses_encouragement() -> CardDefinition {
    CardDefinition {
        key: "sos.muses_encouragement",
        scryfall_id: "c59e0004-1d6a-42a1-8ce4-31da2af2e1bf",
        printed: PrintedCharacteristics {
            name: "Muse's Encouragement".into(),
            mana_cost: Some(ManaCost::parse("{4}{U}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "Create a 3/3 blue and red Elemental creature token with flying.\nSurveil 2. (Look at the top two cards of your library, then put any number of them into your graveyard and the rest on top of your library in any order.)".into(),
            spell_effects: vec![
Effect::create_tokens("token.blue_red_elemental", 1),
Effect::surveil(2),
],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wild_hypothesis() -> CardDefinition {
    CardDefinition {
        key: "sos.wild_hypothesis",
        scryfall_id: "04fdfabc-c247-4384-a5bb-f49035f8aae0",
        printed: PrintedCharacteristics {
            name: "Wild Hypothesis".into(),
            mana_cost: Some(ManaCost::parse("{X}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Create a 0/0 green and blue Fractal creature token. Put X +1/+1 counters on it.\nSurveil 2. (Look at the top two cards of your library, then put any number of them into your graveyard and the rest on top of your library in any order.)".into(),
            spell_effects: vec![
Effect::create_tokens("token.fractal", 1),
Effect::put_counters(ObjectSelector::CreatedThisWay, CounterKind::PlusOnePlusOne, EffectValue::X),
Effect::surveil(2),
],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn lorehold_charm() -> CardDefinition {
    let nontoken_artifact =
        CardPredicate::card_type(CardType::Artifact).and_not(CardPredicate::token());
    let grave_card = TargetSpec::graveyard_card_you_own(CardPredicate {
        max_mana_value: Some(2),
        ..artifact_or_creature()
    });
    let creatures = ObjectSelector::each_you_control(CardPredicate::creature());
    CardDefinition {
        key: "sos.lorehold_charm",
        scryfall_id: "5fe70295-e550-4577-a341-dab6c25aabfd",
        printed: PrintedCharacteristics {
            name: "Lorehold Charm".into(),
            mana_cost: Some(ManaCost::parse("{R}{W}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "Choose one —\n• Each opponent sacrifices a nontoken artifact of their choice.\n• Return target artifact or creature card with mana value 2 or less from your graveyard to the battlefield.\n• Creatures you control get +1/+1 and gain trample until end of turn.".into(),
            spell_effects: vec![Effect::choose_one(vec![
                vec![Effect::EachPlayerChooses {
                    from: ObjectSelector::each(ObjectClause::permanent(nontoken_artifact)),
                    own: true,
                    starting_with_you: false,
                    chooser: Some(PlayerSelector::EachOpponent),
                    per_chooser: false,
                    min: 1.into(),
                    max: Some(1.into()),
                    max_total_power: None,
                    effects: vec![Effect::Sacrifice {
                        who: PlayerSelector::EachOpponent,
                        what: ObjectSelector::Selected,
                        optional: false,
                        exploit: false,
                    }],
                }],
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(grave_card),
                    effects: vec![Effect::move_to(ObjectSelector::ClauseTarget(0), ZoneType::Battlefield)],
                }],
                Effect::pump_and_grant_until_end_of_turn(creatures, 1, 1, Keyword::Trample),
            ])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn prismari_charm() -> CardDefinition {
    let damage = TargetSpec::any_target();
    CardDefinition {
        key: "sos.prismari_charm",
        scryfall_id: "8f6c2a5e-fe13-407c-aadd-c9caf2884ff1",
        printed: PrintedCharacteristics {
            name: "Prismari Charm".into(),
            mana_cost: Some(ManaCost::parse("{U}{R}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "Choose one —\n• Surveil 2, then draw a card.\n• Prismari Charm deals 1 damage to each of one or two targets.\n• Return target nonland permanent to its owner's hand.".into(),
            spell_effects: vec![Effect::choose_one(vec![
                vec![Effect::surveil(2), Effect::draw_cards(1.into())],
                vec![Effect::TargetClause {
                    requirement: TargetRequirement { max: 2, ..TargetRequirement::one(damage.clone()) },
                    effects: vec![Effect::deal_damage(1, ObjectSelector::Targets(damage))],
                }],
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::permanent(CardPredicate::nonland())),
                    effects: vec![Effect::return_to_hand(ObjectSelector::ClauseTarget(0))],
                }],
            ])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn quandrix_charm() -> CardDefinition {
    CardDefinition {
        key: "sos.quandrix_charm",
        scryfall_id: "318486e0-f255-40f5-8150-dc272eec9d7d",
        printed: PrintedCharacteristics {
            name: "Quandrix Charm".into(),
            mana_cost: Some(ManaCost::parse("{G}{U}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "Choose one —\n• Counter target spell unless its controller pays {2}.\n• Destroy target enchantment.\n• Target creature has base power and toughness 5/5 until end of turn.".into(),
            spell_effects: vec![Effect::choose_one(vec![
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::spell()),
                    effects: vec![Effect::CounterUnlessPays {
                        x: None,
                        cost: PaymentCost::Mana(ManaCost::parse("{2}")),
                        exile_if: None,
                    }],
                }],
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::permanent(CardPredicate::card_type(CardType::Enchantment))),
                    effects: vec![Effect::destroy(ObjectSelector::ClauseTarget(0))],
                }],
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature()),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::ClauseTarget(0),
                        Modification::SetBasePt { power: Some(5.into()), toughness: Some(5.into()) },
                    )],
                }],
            ])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn artistic_process() -> CardDefinition {
    CardDefinition {
        key: "sos.artistic_process",
        scryfall_id: "bce9d933-be58-4301-beb4-07b04d0b69f0",
        printed: PrintedCharacteristics {
            name: "Artistic Process".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Choose one —\n• Artistic Process deals 6 damage to target creature.\n• Artistic Process deals 2 damage to each creature you don't control.\n• Create a 3/3 blue and red Elemental creature token with flying. It gains haste until end of turn.".into(),
            spell_effects: vec![Effect::choose_one(vec![
                vec![Effect::deal_damage(6, ObjectSelector::Target(TargetSpec::creature()))],
                vec![Effect::deal_damage(2, ObjectSelector::each(
                    ObjectClause::permanent_opponent_controls(CardPredicate::creature()),
                ))],
                vec![
                    Effect::create_tokens("token.blue_red_elemental", 1),
                    Effect::until_end_of_turn(
                        ObjectSelector::CreatedThisWay,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                    ),
                ],
            ])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn silverquill_charm() -> CardDefinition {
    CardDefinition {
        key: "sos.silverquill_charm",
        scryfall_id: "3eb73579-f1c6-4762-81d2-9568ab501fac",
        printed: PrintedCharacteristics {
            name: "Silverquill Charm".into(),
            mana_cost: Some(ManaCost::parse("{W}{B}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "Choose one —\n• Put two +1/+1 counters on target creature.\n• Exile target creature with power 2 or less.\n• Each opponent loses 3 life and you gain 3 life.".into(),
            spell_effects: vec![Effect::choose_one(vec![
                vec![Effect::put_counters(
                    ObjectSelector::Target(TargetSpec::creature()),
                    CounterKind::PlusOnePlusOne,
                    2,
                )],
                vec![Effect::move_to(
                    ObjectSelector::Target(TargetSpec::permanent(CardPredicate {
                        max_power: Some(2),
                        ..CardPredicate::creature()
                    })),
                    ZoneType::Exile,
                )],
                vec![
                    Effect::LoseLife { player: PlayerSelector::EachOpponent, amount: 3.into() },
                    Effect::GainLife { amount: 3.into() },
                ],
            ])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn witherbloom_charm() -> CardDefinition {
    CardDefinition {
        key: "sos.witherbloom_charm",
        scryfall_id: "254437f7-7a8a-4b11-9cea-e8e7ea23c59e",
        printed: PrintedCharacteristics {
            name: "Witherbloom Charm".into(),
            mana_cost: Some(ManaCost::parse("{B}{G}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "Choose one —\n• You may sacrifice a permanent. If you do, draw two cards.\n• You gain 5 life.\n• Destroy target nonland permanent with mana value 2 or less.".into(),
            spell_effects: vec![Effect::choose_one(vec![
                vec![
                    Effect::may_sacrifice(CardPredicate::default(), false),
                    Effect::if_you_do(vec![Effect::draw_cards(2.into())]),
                ],
                vec![Effect::GainLife { amount: 5.into() }],
                vec![Effect::destroy(ObjectSelector::Target(TargetSpec::permanent(CardPredicate {
                    max_mana_value: Some(2),
                    ..CardPredicate::nonland()
                })))],
            ])],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn heated_argument() -> CardDefinition {
    CardDefinition {
        key: "sos.heated_argument",
        scryfall_id: "0038d212-3d95-4f98-8c2e-7b2404d0ced7",
        printed: PrintedCharacteristics {
            name: "Heated Argument".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}")),
            types: CardTypes::new([CardType::Instant]),
            text_box: "Heated Argument deals 6 damage to target creature. You may exile a card from your graveyard. If you do, Heated Argument also deals 2 damage to that creature's controller.".into(),
            spell_effects: vec![
                Effect::deal_damage(6, ObjectSelector::Target(TargetSpec::creature())),
                Effect::OptionalPayment {
                    cost: PaymentCost::ExileFromGraveyard {
                        predicate: CardPredicate::default(),
                        count: 1,
                    },
                    if_paid: vec![Effect::DealDamageToPlayer {
                        by: None,
                        player: PlayerSelector::TargetController,
                        amount: 2.into(),
                    }],
                    if_declined: vec![],
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn splatter_technique() -> CardDefinition {
    CardDefinition {
        key: "sos.splatter_technique",
        scryfall_id: "969b6657-c3b9-47e1-a42e-95bbcccf452d",
        printed: PrintedCharacteristics {
            name: "Splatter Technique".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{U}{R}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: "Choose one —\n• Draw four cards.\n• Splatter Technique deals 4 damage to each creature and planeswalker.".into(),
            spell_effects: vec![Effect::choose_one(vec![
                vec![Effect::draw_cards(4.into())],
                vec![Effect::deal_damage(
                    4,
                    ObjectSelector::each(ObjectClause::permanent(
                        CardPredicate::creature_or_planeswalker(),
                    )),
                )],
            ])],
            ..Default::default()
        },
        ..Default::default()
    }
}
