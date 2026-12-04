//! The Hobbit cards, expressed in the engine's shared rules vocabulary.
use managym_state::ability::{CastFrom, CastWindow};
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, CompareOp, Condition, DelayedEvent, DelayedExpiry,
        DelayedFrequency, Effect, EffectValue, LibraryEnd, LinkedExile, ObjectProperty,
        ObjectSelector, PaymentCost, Per, PlayWindow, PlayerSelector, Scope, TargetRequirement,
        TargetSpec, TriggerCondition, TriggerSubject, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, ActivationZone, CardDefinition, CardType, CardTypes,
        InsetSpell, Keyword, Keywords, PrintedCharacteristics, StaticAbility, StaticContinuous,
        StaticScope,
    },
    effect::Modification,
    mana::{Mana, ManaCost},
    payment::How,
    permanent::CounterKind,
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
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
                    requirement: TargetRequirement::up_to(1, TargetSpec::CreatureYouControl),
                    effects: vec![
                        Effect::put_counters(
                            ObjectSelector::Target(TargetSpec::CreatureYouControl),
                            CounterKind::Trample,
                            1,
                        ),
                        Effect::indefinitely(
                            ObjectSelector::Target(TargetSpec::CreatureYouControl),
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
                        ObjectSelector::Target(TargetSpec::Creature),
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
                    exile_instead_of_graveyard: true,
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
            ObjectSelector::Target(TargetSpec::PermanentYouControl {
                predicate: CardPredicate {
                    card_types_any: vec![CardType::Artifact, CardType::Creature],
                    ..Default::default()
                },
            }),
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
                ..TargetRequirement::up_to(2, TargetSpec::Creature)
            },
            effects: vec![Effect::tap(ObjectSelector::Targets(TargetSpec::Creature))],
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
    let controlled = TargetSpec::PermanentYouControl {
        predicate: CardPredicate {
            card_types_any: vec![CardType::Creature, CardType::Land],
            ..Default::default()
        },
    };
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
                requirement: TargetRequirement::up_to(1, TargetSpec::Creature),
                effects: vec![Effect::put_counters(
                    ObjectSelector::Target(TargetSpec::Creature),
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            },
            Effect::TargetClause {
                requirement: TargetRequirement::one(TargetSpec::Player),
                effects: vec![Effect::ForPlayer {
                    player: PlayerSelector::Target(Box::new(TargetSpec::Player)),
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
            ObjectSelector::each(Scope::OpponentsControl, CardPredicate::creature()),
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
        Effect::SelectCards {
            may: false,
            distinct_names: false,
            random: false,
            from: ObjectSelector::CardsThisWay,
            max_mana_value: None,
            min,
            max: EffectValue::Fixed(max),
            predicate,
            effects: vec![Effect::return_to_hand(ObjectSelector::Selected)],
            if_declined: vec![],
        },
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
            activated_abilities: vec![managym_state::card::ActivatedAbilityDefinition {
                restrictions: managym_state::card::ActivationRestrictions::sorcery(),
                mana_cost: ManaCost::parse("{2}"),
                effects: vec![Effect::AttachSourceTo {
                    what: ObjectSelector::Target(TargetSpec::CreatureYouControl),
                }],
                ..Default::default()
            }],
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
            activated_abilities: vec![managym_state::card::ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Life(2)],
                restrictions: managym_state::card::ActivationRestrictions::sorcery(),
                mana_cost: ManaCost::parse("{2}"),
                effects: vec![Effect::AttachSourceTo {
                    what: ObjectSelector::Target(TargetSpec::CreatureYouControl),
                }],
                ..Default::default()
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
                until: PlayWindow::WhileExiled,
                play_lands: true,
                flashback: false,
                spending: None,
                condition: Some(controls_a_wizard()),
                spells: None,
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

/// "Search your hand and/or library for a Dragon card ... If you search your
/// library this way, shuffle" (CR 701.23). Searching the library offers its
/// Dragons first; declining them still lets the player take one from hand,
/// a zone they already see, so this one decision covers every line of the
/// merged search. The hand-only mode leaves the library unsearched and
/// unshuffled.
fn search_hand_for(predicate: CardPredicate, effects: Vec<Effect>) -> Effect {
    Effect::SelectCards {
        may: false,
        distinct_names: false,
        random: false,
        from: ObjectSelector::Zone(ZoneType::Hand),
        predicate,
        max_mana_value: None,
        min: 0,
        max: EffectValue::Fixed(1),
        effects,
        if_declined: Vec::new(),
    }
}

fn last_light_of_durins_day() -> CardDefinition {
    let text_box = "Whenever a Mountain you control enters, put a quest counter on this enchantment. If it has six or more quest counters on it, sacrifice it. If you do, search your hand and/or library for a Dragon card and put it onto the battlefield. If you search your library this way, shuffle.\nMountaincycling {2} ({2}, Discard this card: Search your library for a Mountain card, reveal it, put it into your hand, then shuffle.)";
    let dragon = CardPredicate::subtype("Dragon");
    let onto_battlefield = || {
        vec![Effect::put_onto_battlefield(
            ObjectSelector::Selected,
            false,
        )]
    };
    let from_hand = || search_hand_for(dragon.clone(), onto_battlefield());
    let mut from_library = Effect::search_library(dragon.clone(), 1.into(), onto_battlefield());
    if let Effect::SelectCards { if_declined, .. } = &mut from_library {
        if_declined.insert(0, from_hand());
    }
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
                                vec![from_hand()],
                            ])]),
                        ],
                        otherwise: vec![],
                    },
                ],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Hand,
                costs: vec![PaymentCost::source(How::Discarded)],
                cycling: true,
                mana_cost: ManaCost::parse("{2}"),
                effects: vec![Effect::search_library(
                    CardPredicate::subtype("Mountain"),
                    1.into(),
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
                condition: TriggerCondition::Dies {
                    subject: TriggerSubject::This,
                },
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
                Effect::SelectCards {
                    may: false,
                    distinct_names: false,
                    random: false,
                    from: ObjectSelector::LibraryTop(Box::new(EffectValue::Fixed(20))),
                    predicate: CardPredicate::card_type(CardType::Land),
                    max_mana_value: None,
                    min: 0,
                    max: EffectValue::Fixed(20),
                    effects: vec![
                        Effect::put_onto_battlefield(ObjectSelector::Selected, true),
                        Effect::ShuffleLibrary,
                    ],
                    if_declined: vec![Effect::ShuffleLibrary],
                },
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
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::you_control(CardPredicate::card_type(
                            CardType::Land,
                        )),
                    },
                    intervening_if: None,
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::pump(2, 2),
                    )],
                },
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
                    condition: Box::new(TriggerCondition::Dies {
                        subject: TriggerSubject::you_control(
                            CardPredicate::creature().and_not(CardPredicate::token()),
                        ),
                    }),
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
                    vec![Effect::SelectCards {
                        may: false,
                        distinct_names: false,
                        random: false,
                        from: ObjectSelector::Zone(ZoneType::Library),
                        predicate: CardPredicate::basic_land(),
                        max_mana_value: None,
                        min: 0,
                        max: EffectValue::Fixed(1),
                        effects: vec![
                            Effect::Reveal {
                                what: ObjectSelector::Selected,
                            },
                            Effect::ShuffleLibrary,
                            Effect::put_in_library(ObjectSelector::Selected, LibraryEnd::Top),
                        ],
                        if_declined: vec![Effect::ShuffleLibrary],
                    }],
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
        vec![Effect::SelectCards {
            may: false,
            distinct_names: false,
            random: false,
            from: ObjectSelector::ExiledWithSource,
            predicate: CardPredicate::default(),
            max_mana_value: None,
            min: 1,
            max: EffectValue::Fixed(1),
            effects: vec![Effect::return_to_hand(ObjectSelector::Selected)],
            if_declined: vec![],
        }]
    };
    let plains = || ObjectSelector::each_you_control(CardPredicate::subtype("Plains")).count();
    let creature_you_control = ObjectSelector::Target(TargetSpec::CreatureYouControl);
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
                // "That land" is the search's move, read in the selection's
                // scope; the shuffle moves nothing. Beholding with no land
                // found would untap nothing, so it is not offered.
                effects: vec![Effect::SelectCards {
                    may: false,
                    distinct_names: false,
                    random: false,
                    from: ObjectSelector::Zone(ZoneType::Library),
                    predicate: CardPredicate::basic_land(),
                    max_mana_value: None,
                    min: 0,
                    max: EffectValue::Fixed(1),
                    effects: vec![
                        Effect::put_onto_battlefield(ObjectSelector::Selected, true),
                        Effect::ShuffleLibrary,
                        Effect::OptionalPayment {
                            cost: PaymentCost::Behold(CardPredicate::subtype("Elf")),
                            if_paid: vec![Effect::untap(ObjectSelector::Moved)],
                            if_declined: vec![],
                        },
                    ],
                    if_declined: vec![Effect::ShuffleLibrary],
                }],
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
                ActivatedAbilityDefinition {
                    zone: ActivationZone::Hand,
                    costs: vec![PaymentCost::source(How::Discarded)],
                    cycling: true,
                    mana_cost: ManaCost::parse("{4}"),
                    effects: vec![Effect::search_library(
                        CardPredicate::subtype("Halfling"),
                        EffectValue::Fixed(1),
                        vec![Effect::return_to_hand(ObjectSelector::Selected)],
                    )],
                    ..Default::default()
                },
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}
