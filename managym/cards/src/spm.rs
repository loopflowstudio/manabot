//! Marvel’s Spider-Man.
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, CompareOp, Condition, Effect, LibraryEnd, ObjectClause,
        ObjectProperty, ObjectSelector, PaymentCost, PlayerSelector, StackAbilityKind,
        TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, AdditionalCost, CardDefinition,
        CardType, CardTypes, Keyword, Keywords, EntryScope, PrintedCharacteristics,
        ReplacementEffect, StaticAbility,
    },
    effect::Modification,
    mana::{Color, Mana, ManaCost},
    payment::{How, Toward},
    permanent::CounterKind,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        supportive_parents(),
        spider_man_web_slinger(),
        spider_sense(),
        scarlet_spider_ben_reilly(),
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
                condition: TriggerCondition::LeavesTheBattlefield { subject: TriggerSubject::This },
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

fn ominous_asylum() -> CardDefinition {
    CardDefinition {
        key: "spm.ominous_asylum",
        scryfall_id: "4329f94a-9110-4f07-b4a6-f1ccae97ccc9",
        printed: PrintedCharacteristics {
            name: "Ominous Asylum".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(["B", "R"].map(Mana::parse))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::Surveil { count: 1 }],
                    ..Default::default()
                },
            ],
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            text_box: "This land enters tapped.\n{T}: Add {B} or {R}.\n{4}, {T}: Surveil 1. (Look at the top card of your library. You may put it into your graveyard.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn savage_mansion() -> CardDefinition {
    CardDefinition {
        key: "spm.savage_mansion",
        scryfall_id: "855f59a5-17a8-4aca-8a4d-f98111eba14c",
        printed: PrintedCharacteristics {
            name: "Savage Mansion".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(["R", "G"].map(Mana::parse))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::Surveil { count: 1 }],
                    ..Default::default()
                },
            ],
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            text_box: "This land enters tapped.\n{T}: Add {R} or {G}.\n{4}, {T}: Surveil 1. (Look at the top card of your library. You may put it into your graveyard.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sinister_hideout() -> CardDefinition {
    CardDefinition {
        key: "spm.sinister_hideout",
        scryfall_id: "23190d7e-5165-49bd-b307-bf81877d228d",
        printed: PrintedCharacteristics {
            name: "Sinister Hideout".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(["U", "B"].map(Mana::parse))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::Surveil { count: 1 }],
                    ..Default::default()
                },
            ],
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            text_box: "This land enters tapped.\n{T}: Add {U} or {B}.\n{4}, {T}: Surveil 1. (Look at the top card of your library. You may put it into your graveyard.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn suburban_sanctuary() -> CardDefinition {
    CardDefinition {
        key: "spm.suburban_sanctuary",
        scryfall_id: "467df77a-a99c-4cfd-9af4-502eaa2eb2e3",
        printed: PrintedCharacteristics {
            name: "Suburban Sanctuary".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(["G", "W"].map(Mana::parse))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::Surveil { count: 1 }],
                    ..Default::default()
                },
            ],
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            text_box: "This land enters tapped.\n{T}: Add {G} or {W}.\n{4}, {T}: Surveil 1. (Look at the top card of your library. You may put it into your graveyard.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn university_campus() -> CardDefinition {
    CardDefinition {
        key: "spm.university_campus",
        scryfall_id: "2752f21c-f535-4772-a8b3-e97e1339e9c9",
        printed: PrintedCharacteristics {
            name: "University Campus".into(),
            types: CardTypes::new([CardType::Land]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(["W", "U"].map(Mana::parse))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::Surveil { count: 1 }],
                    ..Default::default()
                },
            ],
            replacement_effects: vec![ReplacementEffect::enters_tapped()],
            text_box: "This land enters tapped.\n{T}: Add {W} or {U}.\n{4}, {T}: Surveil 1. (Look at the top card of your library. You may put it into your graveyard.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn combatant() -> TargetSpec {
    TargetSpec::permanent(CardPredicate {
        in_combat: true,
        ..CardPredicate::creature()
    })
}
