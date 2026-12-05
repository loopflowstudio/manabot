//! Final Fantasy.
use managym_state::ability::{Aggregate, CompareOp, ObjectProperty, PlayerQuantity};
use managym_state::payment::How;
use managym_state::{
    ability::{
        Ability, Actor, Condition, DelayedEvent, DelayedExpiry, DelayedFrequency, Effect,
        EffectValue, Except, ObjectSelector, PaymentCost, Per, PlayerSelector, Scope,
        TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject, TurnOccurrence, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, CardDefinition, CardType, CardTypes,
        Keyword, Keywords, MeldResultDefinition, PrintedCharacteristics, SpellCostReduction,
        StaticAbility, StaticKeywordGrant, StaticScope,
    },
    effect::Modification,
    mana::{Color, Colors, Mana, ManaCost, ManaRestriction, SpendPredicate},
    permanent::CounterKind,
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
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
        balthier_and_fran(),
        cargo_ship(),
        freya_crescent(),
        blitzball(),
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
            SpendPredicate::CastSpell(CardPredicate::card_type(CardType::Artifact)),
            SpendPredicate::ActivateCardType(CardType::Artifact),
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
            SpendPredicate::CastSubtype("Equipment".into()),
            SpendPredicate::ActivateEquip,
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
                StaticScope::YouControl(CardPredicate::subtype("Vehicle")),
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
                effects: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::parse("{1}{R}{G}")),
                    if_paid: vec![Effect::AdditionalCombatPhase { attackers: None }],
                    if_declined: Vec::new(),
                }],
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
                effects: vec![
                    Effect::exile(ObjectSelector::Target(TargetSpec::creature_you_control())),
                    Effect::return_to_owner(ObjectSelector::Moved, false, None),
                    Effect::If {
                        condition: Condition::FirstOfTurn(TurnOccurrence::EndStep),
                        then: vec![Effect::AdditionalEndStep],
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
                effects: vec![
                    Effect::untap(ObjectSelector::Triggering),
                    Effect::AdditionalCombatPhase { attackers: None },
                ],
            }],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{3}"))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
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
                }],
                ..Default::default()
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::noncreature()),
                intervening_if: None,
                effects: vec![
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 1),
                    Effect::DealDamageToPlayer {
                        by: None,
                        player: PlayerSelector::EachOpponent,
                        amount: EffectValue::Fixed(1),
                    },
                ],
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
                effects: vec![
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
                            Effect::TransformSource,
                        ],
                        otherwise: vec![],
                    },
                ],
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
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Each {
                        of: Scope::BATTLEFIELD,
                        predicate: CardPredicate {
                            attacking: true,
                            ..CardPredicate::creature()
                        },
                        except: Some(Except::This),
                        max_mana_value: None,
                        exact_mana_value: None,
                    },
                    Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
                )],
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
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1)), Effect::LoseLife { player: PlayerSelector::You, amount: EffectValue::Fixed(1) }],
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
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                    },
                    intervening_if: None,
                    effects: vec![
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
                    ],
                },
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::FirstMain, Actor::You),
                    intervening_if: Some(Condition::OwnsMeldPair {
                        partner: FANG.into(),
                    }),
                    effects: vec![Effect::OptionalPayment {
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
                    }],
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
            effects: vec![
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
            ],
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
                Effect::Surveil { count: 2 },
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
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::you_control(CardPredicate {
                        card_type: Some(CardType::Land),
                        ..Default::default()
                    }),
                },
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
                StaticAbility::SpellsCostLess(SpellCostReduction {
                    predicate: CardPredicate {
                        colors_any: vec![Color::Red],
                        ..Default::default()
                    },
                    condition: Condition::Always,
                    generic: 1.into(),
                }),
                StaticAbility::KeywordGrant(StaticKeywordGrant {
                    scope: StaticScope::YouControl(CardPredicate::creature()),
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
                        x: None,
                        remember: Some(ObjectSelector::CreatedThisWay),
                        event: DelayedEvent::EndStep { your_turn: false },
                        frequency: DelayedFrequency::Once,
                        expiry: DelayedExpiry::Never,
                        effects: vec![Effect::Sacrifice {
                            who: PlayerSelector::You,
                            what: ObjectSelector::Remembered,
                            optional: false,
                            exploit: false,
                        }],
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
