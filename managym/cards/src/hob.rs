//! The Hobbit cards, expressed in the engine's shared rules vocabulary.
use managym_state::ability::{CastFrom, CastWindow};
use managym_state::permission::{LeaveStack, PlayDuration, PlayTerms};
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, AttackSize, CompareOp, Condition, DelayedEvent, DelayedExpiry,
        DelayedFrequency, Effect, EffectValue, LibraryEnd, LinkedExile, Modes, ObjectProperty,
        ObjectSelector, PaymentCost, Per, PlayerSelector, Scope, TargetRequirement, TargetSpec,
        TriggerCondition, TriggerSubject, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, AdditionalTriggers, BlockRestriction, CardDefinition, CardType,
        CardTypes, EntryChoiceKind, InsetSpell, Keyword, Keywords, PrintedCharacteristics,
        ReplacementEffect, Restriction, SacrificeCost, StaticAbility, StaticContinuous,
        StaticRestriction, StaticScope, TargetCostReduction,
    },
    effect::Modification,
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
        most_decrepit_old_bird(),
        my_precious(),
        thranduil_sindarin_liege(),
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
                scope: StaticScope::OtherYouControl(CardPredicate::subtype("Bear")),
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
                effects: vec![Effect::TargetClause {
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
                }],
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
            statics: vec![StaticAbility::SpellsFromOutsideHandCostLess(1)],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                effects: vec![Effect::MayCast(CastWindow {
                    predicate: CardPredicate {card_types_any: vec![CardType::Artifact, CardType::Instant, CardType::Sorcery], ..Default::default()},
                    leave_stack: LeaveStack::ExileInsteadOfGraveyard,
                    ..CastWindow::new(CastFrom::Graveyard)
                })]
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
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                intervening_if: None,
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
            }],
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
                    add_type: None,
                    linked: None,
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
            ObjectSelector::each(
                Scope::controlled_by(Actor::Opponent),
                CardPredicate::creature(),
            ),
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
                effects: vec![Effect::add_mana(Mana::parse("RR"))],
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
                scope: StaticScope::YouControl(CardPredicate::creature()),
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
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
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
                scope: StaticScope::OtherYouControl(CardPredicate::subtype("Elf")),
                condition: None,
                characteristic_defining: false,
                modifications: vec![Modification::ModifyPt {
                    power: EffectValue::Fixed(1),
                    toughness: EffectValue::Fixed(1),
                }],
            })],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::you_control(CardPredicate {
                        card_type: Some(CardType::Land),
                        ..Default::default()
                    }),
                },
                intervening_if: None,
                effects: vec![Effect::create_tokens("token.elf", 1)],
            }],
            inset: Some(InsetSpell::Adventure(inset.into())),
            ..Default::default()
        },
        ..Default::default()
    }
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
            statics: vec![StaticAbility::SpellsCostLess(
                managym_state::card::SpellCostReduction {
                    first_on_own_turn: false,
                    predicate: spells(),
                    condition: Condition::Always,
                    generic: ObjectSelector::Attached
                        .matching(CardPredicate::creature())
                        .property(ObjectProperty::Power, Aggregate::Sum)
                        .non_negative(),
                },
            )],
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
        additional_costs: vec![managym_state::card::AdditionalCost::Pay(
            managym_state::ability::PaymentCost::Sacrifice(managym_state::card::SacrificeCost {
                count: 1,
                predicate: CardPredicate::creature(),
                another: false,
            }),
        )],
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
                add_type: None,
                linked: None,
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
                effects: vec![
                    Effect::until_end_of_turn(ObjectSelector::This, Modification::pump(1, 1)),
                    Effect::DealDamageToPlayer {
                        by: None,
                        player: PlayerSelector::EachOpponent,
                        amount: EffectValue::Fixed(1),
                    },
                ],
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
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::you_control(CardPredicate::subtype("Mountain")),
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
            }],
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
                effects: vec![
                    Effect::Reveal {
                        what: ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(13))),
                    },
                    Effect::SelectCards {
                        may: false,
                        distinct_names: false,
                        random: true,
                        from: ObjectSelector::CardsThisWay,
                        predicate: CardPredicate::creature(),
                        max_mana_value: None,
                        min: 1,
                        max: EffectValue::Fixed(1),
                        effects: vec![
                            Effect::put_onto_battlefield(ObjectSelector::Selected, false),
                            rest.clone(),
                        ],
                        if_declined: vec![rest],
                    },
                ],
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
                effects: vec![Effect::RevealUntil {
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
                }],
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
                            Effect::ShuffleLibrary,
                            Effect::put_in_library(ObjectSelector::Selected, LibraryEnd::Top),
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
                        event: DelayedEvent::Whenever(Box::new(TriggerCondition::attacks(
                            TriggerSubject::you_control(CardPredicate::creature()),
                            Per::Batch,
                        ))),
                        frequency: DelayedFrequency::EachMatch,
                        expiry: DelayedExpiry::ThisTurn,
                        remember: None,
                        effects: vec![Effect::until_end_of_turn(
                            creature_you_control,
                            Modification::ModifyPt {
                                power: plains(),
                                toughness: plains(),
                            },
                        )],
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
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            mana_cost: Some(ManaCost::parse(cost)),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes.iter().map(|subtype| (*subtype).into()).collect(),
            power: Some(power),
            toughness: Some(toughness),
            ..printed
        },
        ..Default::default()
    }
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
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            mana_cost: Some(ManaCost::parse(cost)),
            types: CardTypes::new([CardType::Instant]),
            spell_effects,
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn creatures_you_control() -> ObjectSelector {
    ObjectSelector::each_you_control(CardPredicate::creature())
}

fn landfall(effects: Vec<Effect>) -> Ability {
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
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::ModifyPt {
                        power: others(),
                        toughness: others(),
                    },
                )],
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
                    cost: PaymentCost::Mana(ManaCost::parse("{4}")),
                    exile: false,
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
            abilities: vec![landfall(vec![Effect::TriggerModes(Modes {
                modes: vec![
                    vec![Effect::tap(ObjectSelector::Target(
                        TargetSpec::creature_opponent_controls(),
                    ))],
                    vec![Effect::untap(ObjectSelector::Target(
                        TargetSpec::creature_you_control(),
                    ))],
                ],
                ..Default::default()
            })])],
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
                    Modification::CantBeBlocked,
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
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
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
    card.printed.statics = vec![StaticAbility::CostsLessIfTargets(TargetCostReduction {
        per_counter: None,
        predicate: CardPredicate {
            attacking: true,
            card_type: Some(CardType::Creature),
            ..CardPredicate::nontoken()
        },
        generic: 1,
    })];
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
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature_opponent_controls()),
                    Modification::pump(-1, -1),
                )],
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
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            name: name.into(),
            mana_cost: Some(ManaCost::parse(cost)),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: names(supertypes),
            subtypes: names(subtypes),
            ..printed
        },
        ..Default::default()
    }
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
                effects: vec![Effect::TriggerModes(Modes {
                    modes: vec![
                        vec![plus_one_counter(ObjectSelector::Target(wolf))],
                        vec![Effect::create_tokens("token.treasure", 1)],
                    ],
                    ..Default::default()
                })],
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
            statics: vec![StaticAbility::costs_less(
                ObjectSelector::each_you_control(elf()).count(),
            )],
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
                        condition: Condition::TargetMatches(CardPredicate::subtype("Bear")),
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
                },
                intervening_if: None,
                effects: vec![Effect::draw_cards(1.into())],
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
        vec![Effect::TargetCreaturesDealPowerDamageToLastTarget],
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
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(attacker),
                    Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike])),
                )],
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
                effects: vec![Effect::ChooseValue {
                    kind: EntryChoiceKind::CreatureType,
                    effects: vec![Effect::create_tokens(
                        "token.treasure",
                        ObjectSelector::each_you_control(chosen).count(),
                    )],
                }],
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

const STORIED: &str = "Storied (If you control three or more artifacts, legendaries, and/or Sagas, you have an enduring story for the rest of the game.)";

/// A legendary storied Dwarf (CR 702.195) with the rest of its printed text.
#[allow(clippy::too_many_arguments)]
fn storied_dwarf(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    cost: &str,
    subtypes: &[&str],
    power_toughness: (i32, i32),
    text: &str,
    printed: PrintedCharacteristics,
) -> CardDefinition {
    let mut keywords = printed.keywords;
    keywords.insert(Keyword::Storied);
    hob_creature(
        key,
        scryfall_id,
        name,
        cost,
        subtypes,
        power_toughness,
        PrintedCharacteristics {
            supertypes: vec!["Legendary".into()],
            keywords,
            text_box: text.into(),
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
            statics: vec![StaticAbility::EquipTargetingThisCostsLess(2)],
            text_box:
                "Equip abilities you activate that target this creature cost {2} less to activate."
                    .into(),
            ..Default::default()
        },
    )
}

fn kili_the_resourceful() -> CardDefinition {
    let text = format!(
        "{STORIED}\nAs long as you have an enduring story, you may pay {{0}} rather than pay the equip cost of the first equip ability you activate each turn.\nWhenever another Dwarf or Equipment you control enters, draw a card. This ability triggers only once each turn."
    );
    storied_dwarf(
        "hob.kili_the_resourceful",
        "1805532f-6d99-47d0-9529-5f5831a7fdc8",
        "Kíli the Resourceful",
        "{1}{W}",
        &["Dwarf", "Scout"],
        (1, 2),
        &text,
        PrintedCharacteristics {
            statics: vec![StaticAbility::FirstEquipZeroCost {
                condition: Some(Condition::HasEnduringStory),
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::another_you_control(CardPredicate {
                            subtypes_any: vec!["Dwarf".into(), "Equipment".into()],
                            ..Default::default()
                        }),
                    }),
                },
                intervening_if: None,
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
            }],
            ..Default::default()
        },
    )
}

fn elrond_moon_reader() -> CardDefinition {
    let text_box = "Whenever you activate an ability of a creature, draw a card. This ability triggers only once each turn.\n{5}{U}{U}: Exile up to two other target nonland permanents you control. Return those cards to the battlefield under their owner's control at the beginning of the next end step.";
    let yours = TargetSpec::permanent_you_control(CardPredicate::nonland());
    CardDefinition {
        key: "hob.elrond_moon_reader",
        scryfall_id: "fbcb310c-be73-46f8-8e65-8632454ccc6e",
        printed: PrintedCharacteristics {
            name: "Elrond, Moon-Reader".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Elf".into(), "Noble".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::ActivatesAbility {
                        who: Actor::You,
                        source: CardPredicate::creature(),
                    }),
                },
                intervening_if: None,
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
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
        ..Default::default()
    }
}

fn great_fierce_bee() -> CardDefinition {
    let text_box = "Flying\nWhenever one or more other creatures die, scry 1. (Look at the top card of your library. You may put that card on the bottom.)";
    CardDefinition {
        key: "hob.great_fierce_bee",
        scryfall_id: "9d9ef88f-d208-4788-9553-cd672b3be1fe",
        printed: PrintedCharacteristics {
            name: "Great Fierce Bee".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Insect".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::another(CardPredicate::creature()),
                    per: Per::Batch,
                },
                intervening_if: None,
                effects: vec![Effect::Scry { count: 1 }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn desert_were_worm() -> CardDefinition {
    let text_box = "This creature gets +2/+0 for each Mountain you control.\nWhenever you attack with creatures with total power 12 or greater for the first time each turn, untap all attacking creatures. After this phase, there is an additional combat phase.";
    let mountains = ObjectSelector::each_you_control(CardPredicate::subtype("Mountain")).count();
    CardDefinition {
        key: "hob.desert_were_worm",
        scryfall_id: "fc12c22a-11ff-4fb0-bc42-dd8490b8efb7",
        printed: PrintedCharacteristics {
            name: "Desert Were-Worm".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Dragon".into(), "Wurm".into()],
            power: Some(0),
            toughness: Some(5),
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
                effects: vec![
                    Effect::Untap {
                        what: ObjectSelector::each(
                            Scope::BATTLEFIELD,
                            CardPredicate {
                                attacking: true,
                                ..CardPredicate::creature()
                            },
                        ),
                    },
                    Effect::AdditionalCombatPhase { attackers: None },
                ],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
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
    CardDefinition {
        key: "hob.the_great_goblin",
        scryfall_id: "78d8f53e-537d-4eaa-99e3-cac57fa53d22",
        printed: PrintedCharacteristics {
            name: "The Great Goblin".into(),
            mana_cost: Some(ManaCost::parse("{1}{B/R}{B/R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Goblin".into(), "Noble".into()],
            power: Some(3),
            toughness: Some(2),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::PutsCountersOn {
                        who: Actor::You,
                        kind: None,
                        subject: TriggerSubject::you_control(goblin_orc_or_army()),
                    },
                    intervening_if: None,
                    effects: vec![Effect::deal_damage(
                        2,
                        ObjectSelector::Target(TargetSpec::opponent()),
                    )],
                },
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::another_you_control(
                        goblin_orc_or_army(),
                    )),
                    intervening_if: None,
                    effects: Effect::exile_top_to_play(1, PlayDuration::ThroughYourNextTurn),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ori_keeper_of_songs() -> CardDefinition {
    let text = format!(
        "{STORIED}\nAs long as you have an enduring story, Ori gets +1/+0 and has vigilance."
    );
    storied_dwarf(
        "hob.ori_keeper_of_songs",
        "c5727af5-a487-4b16-8278-81c3c928c417",
        "Ori, Keeper of Songs",
        "{2}{W}",
        &["Dwarf", "Bard"],
        (3, 3),
        &text,
        PrintedCharacteristics {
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
    let text = format!(
        "{STORIED}\nBombur doesn't untap during your untap step unless you have an enduring story."
    );
    storied_dwarf(
        "hob.bombur_gentle_dreamer",
        "63c317e7-432c-4817-8db4-3670a1d84be3",
        "Bombur, Gentle Dreamer",
        "{2}{R}",
        &["Dwarf", "Bard"],
        (5, 3),
        &text,
        PrintedCharacteristics {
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
    let text = format!("{STORIED}\nAs long as you have an enduring story, Óin gets +1/+0 and has haste.\n{{1}}, {{T}}, Discard a card: Draw a card.");
    storied_dwarf(
        "hob.oin_the_brave",
        "9984b9ef-e81c-48f4-aa33-0504171a2d3c",
        "Óin the Brave",
        "{1}{R}",
        &["Dwarf", "Warrior"],
        (1, 3),
        &text,
        PrintedCharacteristics {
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
    let text = format!("{STORIED}\nAs long as you have an enduring story, creatures you control get +1/+1.\nWhenever Fíli or another nontoken Dwarf you control enters, create a 2/2 red Dwarf creature token.");
    storied_dwarf(
        "hob.fili_the_pathfinder",
        "b02142f3-5e55-40dc-a02c-9113fb7d763c",
        "Fíli the Pathfinder",
        "{3}{W}",
        &["Dwarf", "Scout"],
        (2, 2),
        &text,
        PrintedCharacteristics {
            statics: vec![with_enduring_story(
                StaticScope::YouControl(CardPredicate::creature()),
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
    let text = format!("Trample\n{STORIED}\nAs long as you have an enduring story, artifacts and creatures you control have ward {{1}}.");
    storied_dwarf(
        "hob.thorin_oakenshield",
        "c7e18609-d1ed-4829-be11-f2ce2cfcbc49",
        "Thorin Oakenshield",
        "{R}{W}",
        &["Dwarf", "Noble"],
        (3, 2),
        &text,
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            statics: vec![with_enduring_story(
                StaticScope::YouControl(CardPredicate {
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
    let text = format!("{STORIED}\nWhenever Balin or another Dwarf you control enters, you may discard your hand. Draw X cards, where X is the number of cards discarded this way. If you have an enduring story, Balin deals X damage to each opponent.");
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
        &text,
        PrintedCharacteristics {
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
                    count: ObjectSelector::each(
                        Scope::controlled_by(Actor::Opponent),
                        CardPredicate::card_type(CardType::Artifact),
                    )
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
                    effects: vec![
                        Effect::draw_cards(1.into()),
                        Effect::LoseLife {
                            player: PlayerSelector::You,
                            amount: 1.into(),
                        },
                    ],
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
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::another_you_control(CardPredicate::subtype("Elf")),
                },
                intervening_if: None,
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(1, 1),
                )],
            }],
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
    let text = format!("Vigilance\n{STORIED}\nAs long as you have an enduring story, creatures can't attack you unless their controller pays {{1}} for each of those creatures.");
    storied_dwarf(
        "hob.dain_lord_of_the_iron_hills",
        "99d27749-d16c-45e9-accc-6a01351c17f9",
        "Dáin, Lord of the Iron Hills",
        "{1}{W}",
        &["Dwarf", "Noble"],
        (2, 2),
        &text,
        PrintedCharacteristics {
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
    let text = format!("{STORIED}\nWhenever Bifur enters or attacks, put a +1/+1 counter on target creature.\nAs long as you have an enduring story, if a triggered ability of a Dwarf you control triggers, that ability triggers an additional time.");
    storied_dwarf(
        "hob.bifur_melodic_rider",
        "ee88cc80-8fbf-451c-b2b8-09158426c26a",
        "Bifur, Melodic Rider",
        "{4}{R/W}{R/W}",
        &["Dwarf", "Bard"],
        (4, 5),
        &text,
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::AnyOf(vec![
                    TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                ]),
                intervening_if: None,
                effects: vec![Effect::put_counters(
                    ObjectSelector::Target(TargetSpec::creature()),
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            }],
            statics: vec![StaticAbility::TriggersAdditionalTime(AdditionalTriggers {
                predicate: dwarf(),
                condition: Some(Condition::HasEnduringStory),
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
                effects: vec![Effect::TriggerModes(Modes {
                    min: 0,
                    up_to: None,
                    unchosen: true,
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
                })],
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
                        Modification::CantBeBlocked,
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
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Draws {
                    who: Actor::You,
                    nth: Some(2),
                },
                intervening_if: None,
                effects: vec![Effect::MillCards {
                    count: 3.into(),
                    target: Some(TargetSpec::player()),
                    player: None,
                }],
            }],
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
                    effects: vec![Effect::MillCards {
                        count: EffectValue::TriggeringAmount,
                        target: None,
                        player: Some(PlayerSelector::TriggeringPlayer),
                    }],
                },
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::This),
                    intervening_if: None,
                    effects: vec![Effect::draw_cards(threshold_graveyards())],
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
                effects: vec![Effect::create_tokens("token.treasure", 1)],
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
