//! Final Fantasy.
use managym_state::ability::{
    Aggregate, CompareOp, Modes, ObjectProperty, PlayerQuantity, TargetsTogether,
};
use managym_state::cost_modification::{CostModification, CostSubject};
use managym_state::payment::How;
use managym_state::{
    ability::{
        Ability, Actor, Condition, DelayedEvent, DelayedExpiry, DelayedFrequency, Effect,
        EffectValue, Except, LibraryEnd, ObjectSelector, PaymentCost, Per, PlayerSelector, Scope,
        TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject, TurnOccurrence, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, CardDefinition, CardType, CardTypes,
        EntryChoiceKind, Keyword, Keywords, ManaAbility, MeldResultDefinition,
        PrintedCharacteristics, ReplacementEffect, SacrificeCost, StaticAbility,
        StaticKeywordGrant, StaticScope,
    },
    effect::{EffectDuration, Modification},
    mana::{Color, Colors, Mana, ManaCost, ManaRestriction, SpendPredicate},
    permanent::CounterKind,
    permission::PlayDuration,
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
        coeurl(),
        the_crystals_chosen(),
        dwarven_castle_guard(),
        moogles_valor(),
        ultima(),
        dragoons_wyvern(),
        magic_damper(),
        hecteyes(),
        malboro(),
        overkill(),
        sephiroths_intervention(),
        shinra_reinforcements(),
        undercity_dire_rat(),
        hill_gigas(),
        sabotender(),
        balamb_t_rexaur(),
        blitzball_shot(),
        goobbue_gardener(),
        a_realm_reborn(),
        instant_ramen(),
        iron_giant(),
        pupu_ufo(),
        ring_of_the_lucii(),
        adventurers_inn(),
        capital_city(),
        crossroads_village(),
        baron_airship_kingdom(),
        gohn_town_of_ruin(),
        gongaga_reactor_town(),
        guadosalam_farplane_gateway(),
        insomnia_crown_city(),
        rabanastre_royal_city(),
        sharlayan_nation_of_scholars(),
        treno_dark_city(),
        vector_imperial_capital(),
        windurst_federation_center(),
        memories_returning(),
        choco_seeker_of_paradise(),
        delivery_moogle(),
        opera_love_song(),
        the_gold_saucer(),
        zodiark_umbral_god(),
        swallowed_by_leviathan(),
        garnet_princess_of_alexandria(),
        stiltzkin_moogle_merchant(),
        elixir(),
        qutrub_forayer(),
        light_of_judgment(),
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
                CostModification::reduce(
                    CostSubject::spells(CardPredicate {
                        colors_any: vec![Color::Red],
                        ..Default::default()
                    }),
                    1,
                )
                .into(),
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

/// A card of exactly these types.
fn typed_card<const N: usize>(
    key: &'static str,
    scryfall_id: &'static str,
    types: [CardType; N],
    printed: PrintedCharacteristics,
) -> CardDefinition {
    CardDefinition {
        key,
        scryfall_id,
        printed: PrintedCharacteristics {
            types: CardTypes::new(types),
            ..printed
        },
        ..Default::default()
    }
}

fn subtypes(names: &[&str]) -> Vec<String> {
    names.iter().map(|&name| name.into()).collect()
}

fn dies_trigger(effects: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::dies(TriggerSubject::This),
        intervening_if: None,
        effects,
    }
}

fn each_opponent(effects: Vec<Effect>) -> Effect {
    Effect::ForPlayer {
        player: PlayerSelector::EachOpponent,
        effects,
    }
}

fn coeurl() -> CardDefinition {
    typed_card(
        "fin.coeurl",
        "7604b534-5480-42fa-bc36-bbae730f8582",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Coeurl".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            subtypes: subtypes(&["Cat", "Beast"]),
            power: Some(2),
            toughness: Some(2),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                mana_cost: ManaCost::parse("{1}{W}"),
                effects: vec![Effect::tap(ObjectSelector::Target(TargetSpec::permanent(
                    CardPredicate::creature()
                        .and_not(CardPredicate::card_type(CardType::Enchantment)),
                )))],
                ..Default::default()
            }],
            text_box: "{1}{W}, {T}: Tap target nonenchantment creature.".into(),
            ..Default::default()
        },
    )
}

fn the_crystals_chosen() -> CardDefinition {
    let text_box = "Create four 1/1 colorless Hero creature tokens. Then put a +1/+1 counter on each creature you control.";
    typed_card(
        "fin.the_crystals_chosen",
        "d4df4373-0ee6-44e3-81c6-0881c070014c",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "The Crystal's Chosen".into(),
            mana_cost: Some(ManaCost::parse("{5}{W}{W}")),
            spell_effects: vec![
                Effect::create_tokens("token.hero", 4),
                Effect::put_counters(
                    ObjectSelector::each_you_control(CardPredicate::creature()),
                    CounterKind::PlusOnePlusOne,
                    1,
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn dwarven_castle_guard() -> CardDefinition {
    typed_card(
        "fin.dwarven_castle_guard",
        "e17c0d27-e88d-4ba9-acbb-3f916cee3d7e",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Dwarven Castle Guard".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            subtypes: subtypes(&["Dwarf", "Soldier"]),
            power: Some(2),
            toughness: Some(1),
            abilities: vec![dies_trigger(vec![Effect::create_tokens("token.hero", 1)])],
            text_box: "When this creature dies, create a 1/1 colorless Hero creature token.".into(),
            ..Default::default()
        },
    )
}

fn moogles_valor() -> CardDefinition {
    let text_box = "For each creature you control, create a 1/2 white Moogle creature token with lifelink. Then creatures you control gain indestructible until end of turn.";
    let yours = || ObjectSelector::each_you_control(CardPredicate::creature());
    typed_card(
        "fin.moogles_valor",
        "caa838a7-60a9-4791-af5b-194f7574c4c8",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Moogles' Valor".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}{W}")),
            spell_effects: vec![
                Effect::create_tokens("token.moogle", yours().count()),
                Effect::until_end_of_turn(
                    yours(),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn ultima() -> CardDefinition {
    let text_box = "Destroy all artifacts and creatures. End the turn. (Exile all spells and abilities from the stack, including this card. The player whose turn it is discards down to their maximum hand size. Damage wears off, and \"this turn\" and \"until end of turn\" effects end.)";
    typed_card(
        "fin.ultima",
        "39504a0e-f63f-4907-afd7-c4492f6b8a3b",
        [CardType::Sorcery],
        PrintedCharacteristics {
            name: "Ultima".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}{W}")),
            spell_effects: vec![
                Effect::destroy(ObjectSelector::each(
                    Scope::BATTLEFIELD,
                    CardPredicate {
                        card_types_any: vec![CardType::Artifact, CardType::Creature],
                        ..Default::default()
                    },
                )),
                Effect::EndTheTurn,
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn dragoons_wyvern() -> CardDefinition {
    let text_box = "Flying\nWhen this creature enters, create a 1/1 colorless Hero creature token.";
    typed_card(
        "fin.dragoons_wyvern",
        "d92bce20-308e-4841-aaf8-8e20698292e7",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Dragoon's Wyvern".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            subtypes: subtypes(&["Drake"]),
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.hero",
                1,
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn magic_damper() -> CardDefinition {
    let text_box =
        "Target creature you control gets +1/+1 and gains hexproof until end of turn. Untap it.";
    let target = || ObjectSelector::Target(TargetSpec::creature_you_control());
    let mut spell_effects =
        Effect::pump_and_grant_until_end_of_turn(target(), 1, 1, Keyword::Hexproof);
    spell_effects.push(Effect::untap(target()));
    typed_card(
        "fin.magic_damper",
        "44921b2e-5938-4f63-92b9-0b719a2f8c68",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Magic Damper".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            spell_effects,
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn hecteyes() -> CardDefinition {
    typed_card(
        "fin.hecteyes",
        "8680d052-c07b-4d9b-bda9-b5f69f44f424",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Hecteyes".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            subtypes: subtypes(&["Ooze", "Horror"]),
            power: Some(1),
            toughness: Some(1),
            abilities: vec![Ability::enters(vec![each_opponent(
                vec![Effect::discard()],
            )])],
            text_box: "When this creature enters, each opponent discards a card.".into(),
            ..Default::default()
        },
    )
}

fn malboro() -> CardDefinition {
    let text_box = "Bad Breath — When this creature enters, each opponent discards a card, loses 2 life, and exiles the top three cards of their library.\nSwampcycling {2} ({2}, Discard this card: Search your library for a Swamp card, reveal it, put it into your hand, then shuffle.)";
    typed_card(
        "fin.malboro",
        "e46d8048-03ce-4e07-ba24-f41ba6140a4e",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Malboro".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}{B}")),
            subtypes: subtypes(&["Plant", "Horror"]),
            power: Some(4),
            toughness: Some(4),
            abilities: vec![Ability::enters(vec![
                each_opponent(vec![Effect::discard()]),
                Effect::LoseLife {
                    player: PlayerSelector::EachOpponent,
                    amount: 2.into(),
                },
                each_opponent(vec![Effect::exile(ObjectSelector::LibraryTop(Box::new(
                    EffectValue::Fixed(3),
                )))]),
            ])],
            activated_abilities: vec![ActivatedAbilityDefinition::typecycling(
                ManaCost::parse("{2}"),
                CardPredicate::subtype("Swamp"),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn overkill() -> CardDefinition {
    typed_card(
        "fin.overkill",
        "ae075e71-d33d-4d6c-b4a5-0b47dd6fd196",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Overkill".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            spell_effects: vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                Modification::pump(0, -9999),
            )],
            text_box: "Target creature gets -0/-9999 until end of turn.".into(),
            ..Default::default()
        },
    )
}

fn sephiroths_intervention() -> CardDefinition {
    typed_card(
        "fin.sephiroths_intervention",
        "cf7df82f-937a-443f-813f-2bcc6944c5c0",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Sephiroth's Intervention".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            spell_effects: vec![
                Effect::destroy(ObjectSelector::Target(TargetSpec::creature())),
                Effect::gain_life(2),
            ],
            text_box: "Destroy target creature. You gain 2 life.".into(),
            ..Default::default()
        },
    )
}

fn shinra_reinforcements() -> CardDefinition {
    let text_box = "When this creature enters, mill three cards and you gain 3 life. (To mill three cards, put the top three cards of your library into your graveyard.)";
    typed_card(
        "fin.shinra_reinforcements",
        "7367b257-1a8c-4593-a307-7116e36e0342",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Shinra Reinforcements".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            subtypes: subtypes(&["Human", "Soldier"]),
            power: Some(2),
            toughness: Some(3),
            abilities: vec![Ability::enters(vec![
                Effect::MillCards {
                    count: EffectValue::Fixed(3),
                    target: None,
                    player: None,
                },
                Effect::gain_life(3),
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn undercity_dire_rat() -> CardDefinition {
    let text_box = "Rat Tail — When this creature dies, create a Treasure token. (It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")";
    typed_card(
        "fin.undercity_dire_rat",
        "274788f4-fbf3-4a15-bdc0-f513a2fde30d",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Undercity Dire Rat".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            subtypes: subtypes(&["Rat"]),
            power: Some(2),
            toughness: Some(2),
            abilities: vec![dies_trigger(vec![Effect::create_tokens(
                "token.treasure",
                1,
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn hill_gigas() -> CardDefinition {
    let text_box = "Trample, haste\nMountaincycling {2} ({2}, Discard this card: Search your library for a Mountain card, reveal it, put it into your hand, then shuffle.)";
    typed_card(
        "fin.hill_gigas",
        "2a8b3e1e-5c10-4360-ac1c-83b2e026278c",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Hill Gigas".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}{R}")),
            subtypes: subtypes(&["Giant"]),
            power: Some(5),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Trample, Keyword::Haste]),
            activated_abilities: vec![ActivatedAbilityDefinition::typecycling(
                ManaCost::parse("{2}"),
                CardPredicate::subtype("Mountain"),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn sabotender() -> CardDefinition {
    let text_box = "Reach\nLandfall — Whenever a land you control enters, this creature deals 1 damage to each opponent.";
    typed_card(
        "fin.sabotender",
        "12df1295-8b08-4c8e-bac9-55b4f514c0be",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Sabotender".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            subtypes: subtypes(&["Plant"]),
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Reach]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::card_type(CardType::Land)),
                vec![Effect::DealDamageToPlayer {
                    player: PlayerSelector::EachOpponent,
                    amount: 1.into(),
                    by: None,
                }],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn balamb_t_rexaur() -> CardDefinition {
    let text_box = "Trample\nWhen this creature enters, you gain 3 life.\nForestcycling {2} ({2}, Discard this card: Search your library for a Forest card, reveal it, put it into your hand, then shuffle.)";
    typed_card(
        "fin.balamb_t_rexaur",
        "e5857b1b-73bc-458e-b26b-7ed8bef785f3",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Balamb T-Rexaur".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}{G}")),
            subtypes: subtypes(&["Dinosaur"]),
            power: Some(6),
            toughness: Some(6),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![Ability::enters(vec![Effect::gain_life(3)])],
            activated_abilities: vec![ActivatedAbilityDefinition::typecycling(
                ManaCost::parse("{2}"),
                CardPredicate::subtype("Forest"),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn blitzball_shot() -> CardDefinition {
    typed_card(
        "fin.blitzball_shot",
        "ec8ab637-3d7d-4712-9f83-8920f808f715",
        [CardType::Instant],
        PrintedCharacteristics {
            name: "Blitzball Shot".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            spell_effects: Effect::pump_and_grant_until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                3,
                3,
                Keyword::Trample,
            ),
            text_box: "Target creature gets +3/+3 and gains trample until end of turn.".into(),
            ..Default::default()
        },
    )
}

fn goobbue_gardener() -> CardDefinition {
    typed_card(
        "fin.goobbue_gardener",
        "b7c3544a-5dd5-423e-8a40-ac4803db8adc",
        [CardType::Creature],
        PrintedCharacteristics {
            name: "Goobbue Gardener".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            subtypes: subtypes(&["Plant", "Beast"]),
            power: Some(1),
            toughness: Some(3),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("G"),
            }],
            text_box: "{T}: Add {G}.".into(),
            ..Default::default()
        },
    )
}

fn a_realm_reborn() -> CardDefinition {
    let tap_any_color = ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::any_color_mana()],
        ..Default::default()
    };
    typed_card(
        "fin.a_realm_reborn",
        "d1af74e4-38d5-44b5-85e1-4d13f6970453",
        [CardType::Enchantment],
        PrintedCharacteristics {
            name: "A Realm Reborn".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}{G}")),
            statics: vec![StaticAbility::continuous(
                StaticScope::OtherYouControl(CardPredicate::permanent()),
                None,
                vec![Modification::GrantActivated(Box::new(tap_any_color))],
            )],
            text_box: "Other permanents you control have \"{T}: Add one mana of any color.\""
                .into(),
            ..Default::default()
        },
    )
}

fn tap_source() -> Vec<PaymentCost> {
    vec![PaymentCost::source(How::Tapped)]
}

fn instant_ramen() -> CardDefinition {
    let text_box = "Flash\nWhen this artifact enters, draw a card.\n{2}, {T}, Sacrifice this artifact: You gain 3 life.";
    typed_card(
        "fin.instant_ramen",
        "ef7011f4-fc08-4b15-973d-d15357cbe744",
        [CardType::Artifact],
        PrintedCharacteristics {
            name: "Instant Ramen".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            subtypes: subtypes(&["Food"]),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::enters(vec![Effect::draw_cards(1.into())])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                ],
                effects: vec![Effect::gain_life(3)],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn iron_giant() -> CardDefinition {
    typed_card(
        "fin.iron_giant",
        "e48cf6d5-4d32-4b66-80be-3495ecd3e906",
        [CardType::Artifact, CardType::Creature],
        PrintedCharacteristics {
            name: "Iron Giant".into(),
            mana_cost: Some(ManaCost::parse("{7}")),
            subtypes: subtypes(&["Demon"]),
            keywords: Keywords::of(&[Keyword::Reach, Keyword::Vigilance, Keyword::Trample]),
            power: Some(6),
            toughness: Some(6),
            text_box: "Reach, vigilance, trample".into(),
            ..Default::default()
        },
    )
}

fn pupu_ufo() -> CardDefinition {
    let text_box = "Flying\n{T}: You may put a land card from your hand onto the battlefield.\n{3}: Until end of turn, this creature's base power becomes equal to the number of Towns you control.";
    typed_card(
        "fin.pupu_ufo",
        "989b52f7-d8a5-4488-9a5d-f14a1d48686d",
        [CardType::Artifact, CardType::Creature],
        PrintedCharacteristics {
            name: "PuPu UFO".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            subtypes: subtypes(&["Construct", "Alien"]),
            keywords: Keywords::of(&[Keyword::Flying]),
            power: Some(0),
            toughness: Some(4),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: tap_source(),
                    effects: vec![Effect::select_cards(
                        ObjectSelector::Zone(ZoneType::Hand),
                        CardPredicate::card_type(CardType::Land),
                        0,
                        1.into(),
                        vec![Effect::put_onto_battlefield(
                            ObjectSelector::Selected,
                            false,
                        )],
                        vec![],
                    )],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{3}"),
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::SetBasePt {
                            power: Some(
                                ObjectSelector::each_you_control(CardPredicate::subtype("Town"))
                                    .count(),
                            ),
                            toughness: None,
                        },
                    )],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn ring_of_the_lucii() -> CardDefinition {
    let text_box = "{T}: Add {C}{C}.\n{2}, {T}, Pay 1 life: Tap target nonland permanent.";
    typed_card(
        "fin.ring_of_the_lucii",
        "75761f1e-9449-4c58-8265-8abac71dafc1",
        [CardType::Artifact],
        PrintedCharacteristics {
            name: "Ring of the Lucii".into(),
            mana_cost: Some(ManaCost::parse("{4}")),
            supertypes: vec!["legendary".into()],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("CC"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![PaymentCost::source(How::Tapped), PaymentCost::Life(1)],
                effects: vec![Effect::tap(ObjectSelector::Target(TargetSpec::permanent(
                    CardPredicate::nonland(),
                )))],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

/// A `Land — Town`.
fn town(
    key: &'static str,
    scryfall_id: &'static str,
    printed: PrintedCharacteristics,
) -> CardDefinition {
    let printed = PrintedCharacteristics {
        subtypes: subtypes(&["Town"]),
        ..printed
    };
    typed_card(key, scryfall_id, [CardType::Land], printed)
}

fn adventurers_inn() -> CardDefinition {
    town(
        "fin.adventurers_inn",
        "f0da2ee1-986e-4cbf-92eb-d96fdb572ca5",
        PrintedCharacteristics {
            name: "Adventurer's Inn".into(),
            abilities: vec![Ability::enters(vec![Effect::gain_life(2)])],
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("C"),
            }],
            text_box: "When this land enters, you gain 2 life.\n{T}: Add {C}.".into(),
            ..Default::default()
        },
    )
}

fn capital_city() -> CardDefinition {
    let text_box = "{T}: Add {C}.\n{1}, {T}: Add one mana of any color.\nCycling {2} ({2}, Discard this card: Draw a card.)";
    town(
        "fin.capital_city",
        "f73ce8ec-c916-48eb-ae20-c0d6d03d7145",
        PrintedCharacteristics {
            name: "Capital City".into(),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("C"),
            }],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{1}"),
                    costs: tap_source(),
                    effects: vec![Effect::any_color_mana()],
                    ..Default::default()
                },
                ActivatedAbilityDefinition::cycling(ManaCost::parse("{2}")),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn crossroads_village() -> CardDefinition {
    let text_box = "This land enters tapped. As it enters, choose a color.\n{T}: Add one mana of the chosen color.";
    town(
        "fin.crossroads_village",
        "64db46d4-f91f-49cc-971c-b8e19f0c4ea9",
        PrintedCharacteristics {
            name: "Crossroads Village".into(),
            replacement_effects: vec![
                ReplacementEffect::EntersTapped,
                ReplacementEffect::AsEntersChoose {
                    kind: EntryChoiceKind::Color,
                    look_at_opponent_hand: false,
                },
            ],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: tap_source(),
                effects: vec![Effect::AddOneColorManaValue {
                    amount: 1.into(),
                    chosen_color: true,
                    restriction: None,
                    creature_purposes: vec![],
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

/// The FIN tapped dual Towns: "This land enters tapped. {T}: Add {C1} or {C2}."
fn fin_tapped_dual_town(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    colors: [&str; 2],
) -> CardDefinition {
    let [first, second] = colors;
    town(
        key,
        scryfall_id,
        PrintedCharacteristics {
            name: name.into(),
            replacement_effects: vec![ReplacementEffect::EntersTapped],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: tap_source(),
                effects: vec![Effect::mana_choice(colors.map(Mana::parse))],
                ..Default::default()
            }],
            text_box: format!("This land enters tapped.\n{{T}}: Add {{{first}}} or {{{second}}}.")
                .into(),
            ..Default::default()
        },
    )
}

fn baron_airship_kingdom() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.baron_airship_kingdom",
        "6e4bf840-802d-47d5-bffd-8ba495e19cf6",
        "Baron, Airship Kingdom",
        ["U", "R"],
    )
}

fn gohn_town_of_ruin() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.gohn_town_of_ruin",
        "99582781-613e-4a33-aec7-7569b4a961aa",
        "Gohn, Town of Ruin",
        ["B", "G"],
    )
}

fn gongaga_reactor_town() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.gongaga_reactor_town",
        "7beccfa6-3e4b-4460-954e-870cb39e462d",
        "Gongaga, Reactor Town",
        ["R", "G"],
    )
}

fn guadosalam_farplane_gateway() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.guadosalam_farplane_gateway",
        "dfcbc131-fd50-4908-b539-c8e52bb70c58",
        "Guadosalam, Farplane Gateway",
        ["G", "U"],
    )
}

fn insomnia_crown_city() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.insomnia_crown_city",
        "07fca511-a65c-4779-82c0-9215b0dcd068",
        "Insomnia, Crown City",
        ["W", "B"],
    )
}

fn rabanastre_royal_city() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.rabanastre_royal_city",
        "c44c9bbe-f4c6-41cf-b3c3-b943f4011bc1",
        "Rabanastre, Royal City",
        ["R", "W"],
    )
}

fn sharlayan_nation_of_scholars() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.sharlayan_nation_of_scholars",
        "7a745b5e-cdb8-4d05-ac5c-87be69536da6",
        "Sharlayan, Nation of Scholars",
        ["W", "U"],
    )
}

fn treno_dark_city() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.treno_dark_city",
        "f6285535-bc44-4274-a886-b14d7c7aaba8",
        "Treno, Dark City",
        ["U", "B"],
    )
}

fn vector_imperial_capital() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.vector_imperial_capital",
        "10e5648e-4884-41e3-95f8-c76f6bca01e2",
        "Vector, Imperial Capital",
        ["B", "R"],
    )
}

fn windurst_federation_center() -> CardDefinition {
    fin_tapped_dual_town(
        "fin.windurst_federation_center",
        "c74024bd-b383-468d-9cf5-d112a29f6457",
        "Windurst, Federation Center",
        ["G", "W"],
    )
}

fn memories_returning() -> CardDefinition {
    let text_box = "Reveal the top five cards of your library. Put one of them into your hand. Then choose an opponent. They put one on the bottom of your library. Then you put one into your hand. Then they put one on the bottom of your library. Put the other into your hand.\nFlashback {7}{U}{U}";
    let to_hand = || Effect::move_to(ObjectSelector::Selected, ZoneType::Hand);
    let to_bottom = || Effect::put_in_library(ObjectSelector::Selected, LibraryEnd::Bottom);
    let opponent_buries = |then: Effect| Effect::OpponentChoosesRevealed {
        from: ObjectSelector::Unselected,
        count: 1,
        effects: vec![to_bottom(), then],
    };
    let take_one = |from: ObjectSelector, then: Effect| {
        Effect::select_cards(
            from,
            CardPredicate::default(),
            1,
            1.into(),
            vec![to_hand(), then],
            Vec::new(),
        )
    };
    let last = opponent_buries(Effect::move_to(ObjectSelector::Unselected, ZoneType::Hand));
    let second = opponent_buries(take_one(ObjectSelector::Unselected, last));
    CardDefinition {
        key: "fin.memories_returning",
        scryfall_id: "a753abfc-35d3-4faf-ab35-3b51aa778174",
        printed: PrintedCharacteristics {
            name: "Memories Returning".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}{U}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::Reveal {
                    what: ObjectSelector::LibraryTop(Box::new(5.into())),
                },
                take_one(ObjectSelector::LibraryTop(Box::new(5.into())), second),
            ],
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{7}{U}{U}"),
                extra: Vec::new(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn choco_seeker_of_paradise() -> CardDefinition {
    let text_box = "Whenever one or more Birds you control attack, look at that many cards from the top of your library. You may put one of them into your hand. Then put any number of land cards from among them onto the battlefield tapped and the rest into your graveyard.\nLandfall — Whenever a land you control enters, Choco gets +1/+0 until end of turn.";
    let rest = || Effect::move_to(ObjectSelector::Unselected, ZoneType::Graveyard);
    let lands = Effect::select_cards(
        ObjectSelector::Unselected,
        CardPredicate {
            card_type: Some(CardType::Land),
            ..Default::default()
        },
        0,
        ObjectSelector::Unselected.count(),
        vec![
            Effect::put_onto_battlefield(ObjectSelector::Selected, true),
            rest(),
        ],
        vec![rest()],
    );
    CardDefinition {
        key: "fin.choco_seeker_of_paradise",
        scryfall_id: "409c305a-52dc-4538-8e72-efcd568eaf49",
        printed: PrintedCharacteristics {
            name: "Choco, Seeker of Paradise".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}{W}{U}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Bird".into()],
            power: Some(3),
            toughness: Some(5),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::attacks(
                        TriggerSubject::you_control(CardPredicate::subtype("Bird")),
                        Per::Batch,
                    ),
                    intervening_if: None,
                    effects: vec![Effect::select_cards(
                        ObjectSelector::LibraryTop(Box::new(EffectValue::TriggeringAmount)),
                        CardPredicate::default(),
                        0,
                        1.into(),
                        vec![
                            Effect::put_in_hand_unrevealed(ObjectSelector::Selected),
                            lands.clone(),
                        ],
                        vec![lands],
                    )],
                },
                Ability::Triggered {
                    condition: TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::you_control(CardPredicate {
                            card_type: Some(CardType::Land),
                            ..Default::default()
                        }),
                    },
                    intervening_if: None,
                    effects: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::ModifyPt {
                            power: EffectValue::Fixed(1),
                            toughness: EffectValue::Fixed(0),
                        },
                    )],
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn delivery_moogle() -> CardDefinition {
    let text_box = "Flying\nWhen this creature enters, search your library and/or graveyard for an artifact card with mana value 2 or less, reveal it, and put it into your hand. If you search your library this way, shuffle.";
    let small_artifact = CardPredicate {
        card_type: Some(CardType::Artifact),
        max_mana_value: Some(2),
        ..Default::default()
    };
    let take = || {
        vec![
            Effect::Reveal {
                what: ObjectSelector::Selected,
            },
            Effect::move_to(ObjectSelector::Selected, ZoneType::Hand),
        ]
    };
    let graveyard = |min| {
        Effect::select_cards(
            ObjectSelector::Zone(ZoneType::Graveyard),
            small_artifact.clone(),
            min,
            1.into(),
            take(),
            Vec::new(),
        )
    };
    // A library search may fail to find (CR 701.23b) and then also look
    // through the graveyard; searching only the public graveyard must find.
    let library_then_graveyard = Effect::select_cards(
        ObjectSelector::Zone(ZoneType::Library),
        small_artifact.clone(),
        0,
        1.into(),
        [take(), vec![Effect::ShuffleLibrary]].concat(),
        vec![graveyard(0), Effect::ShuffleLibrary],
    );
    CardDefinition {
        key: "fin.delivery_moogle",
        scryfall_id: "f58840dc-c641-4092-8b67-9c0d449af715",
        printed: PrintedCharacteristics {
            name: "Delivery Moogle".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Moogle".into()],
            power: Some(3),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                },
                intervening_if: None,
                effects: vec![Effect::choose_one(vec![
                    vec![graveyard(1)],
                    vec![library_then_graveyard],
                ])],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn opera_love_song() -> CardDefinition {
    let text_box = "Choose one —\n• Exile the top two cards of your library. You may play those cards until your next end step.\n• One or two target creatures each get +2/+0 until end of turn.";
    let creature = TargetSpec::creature();
    CardDefinition {
        key: "fin.opera_love_song",
        scryfall_id: "0343916d-1b65-4e95-aef1-e72dbcebf0c4",
        printed: PrintedCharacteristics {
            name: "Opera Love Song".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::choose_one(vec![
                Effect::exile_top_to_play(2, PlayDuration::UntilYourNextEndStep),
                vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        max: 2,
                        ..TargetRequirement::one(creature.clone())
                    },
                    effects: vec![Effect::ForEachTarget {
                        effects: vec![Effect::until_end_of_turn(
                            ObjectSelector::Target(creature),
                            Modification::pump(2, 0),
                        )],
                    }],
                }],
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn the_gold_saucer() -> CardDefinition {
    let text_box = "{T}: Add {C}.\n{2}, {T}: Flip a coin. If you win the flip, create a Treasure token.\n{3}, {T}, Sacrifice two artifacts: Draw a card.";
    town(
        "fin.the_gold_saucer",
        "5363c881-443d-43df-afd8-f81e1a1741a2",
        PrintedCharacteristics {
            name: "The Gold Saucer".into(),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("C"),
            }],
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{2}"),
                    costs: tap_source(),
                    effects: vec![
                        Effect::FlipCoin,
                        Effect::If {
                            condition: Condition::WonFlip,
                            then: vec![Effect::create_tokens("token.treasure", 1)],
                            otherwise: Vec::new(),
                        },
                    ],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{3}"),
                    costs: vec![
                        PaymentCost::source(How::Tapped),
                        PaymentCost::Sacrifice(SacrificeCost {
                            predicate: CardPredicate::card_type(CardType::Artifact),
                            another: false,
                            count: 2,
                        }),
                    ],
                    effects: vec![Effect::draw_cards(1.into())],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
    )
}

fn zodiark_umbral_god() -> CardDefinition {
    let text_box = "Indestructible\nWhen Zodiark enters, each player sacrifices half the non-God creatures they control of their choice, rounded down.\nWhenever a player sacrifices another creature, put a +1/+1 counter on Zodiark.";
    let non_god = CardPredicate::creature().and_not(CardPredicate::subtype("God"));
    let half = ObjectSelector::each(Scope::controlled_by(Actor::You), non_god.clone())
        .count()
        .div_down(2);
    CardDefinition {
        key: "fin.zodiark_umbral_god",
        scryfall_id: "9ba292d5-5139-42ea-950d-0a638445277f",
        printed: PrintedCharacteristics {
            name: "Zodiark, Umbral God".into(),
            mana_cost: Some(ManaCost::parse("{B}{B}{B}{B}{B}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["God".into()],
            power: Some(5),
            toughness: Some(5),
            keywords: Keywords::of(&[Keyword::Indestructible]),
            abilities: vec![
                Ability::enters(vec![Effect::EachPlayerChooses {
                    from: ObjectSelector::each(Scope::BATTLEFIELD, non_god),
                    own: true,
                    starting_with_you: false,
                    per_chooser: true,
                    min: half.clone(),
                    max: Some(half),
                    max_total_power: None,
                    effects: vec![Effect::Sacrifice {
                        who: PlayerSelector::EachPlayer,
                        what: ObjectSelector::Selected,
                        optional: false,
                        exploit: false,
                    }],
                }]),
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::Sacrificed {
                        subject: TriggerSubject::another(CardPredicate::creature()),
                    },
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

fn swallowed_by_leviathan() -> CardDefinition {
    let text_box = "Choose target spell. Surveil 2, then counter the chosen spell unless its controller pays {1} for each card in your graveyard. (To surveil 2, look at the top two cards of your library, then put any number of them into your graveyard and the rest on top of your library in any order.)";
    CardDefinition {
        key: "fin.swallowed_by_leviathan",
        scryfall_id: "2270642d-fe2a-4265-aff0-a24a43ebe0a1",
        printed: PrintedCharacteristics {
            name: "Swallowed by Leviathan".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::Surveil { count: 2 },
                Effect::CounterUnlessPays {
                    cost: PaymentCost::Mana(ManaCost::parse("{X}")),
                    x: Some(Box::new(
                        ObjectSelector::graveyard(Actor::You, CardPredicate::default()).count(),
                    )),
                    exile_if: None,
                },
            ],
            targeting: vec![TargetRequirement::one(TargetSpec::spell())],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn garnet_princess_of_alexandria() -> CardDefinition {
    let text_box = "Lifelink\nWhenever Garnet attacks, you may remove a lore counter from each of any number of Sagas you control. Put a +1/+1 counter on Garnet for each lore counter removed this way.";
    let sagas = ObjectSelector::each_you_control(CardPredicate {
        with_counter: Some(CounterKind::Lore),
        ..CardPredicate::subtype("Saga")
    });
    CardDefinition {
        key: "fin.garnet_princess_of_alexandria",
        scryfall_id: "b883df14-8d7b-4f6a-9a6a-2f71f5b6ddda",
        printed: PrintedCharacteristics {
            name: "Garnet, Princess of Alexandria".into(),
            mana_cost: Some(ManaCost::parse("{G}{W}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Noble".into(), "Cleric".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Lifelink]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                effects: vec![Effect::select_cards(
                    sagas.clone(),
                    CardPredicate::default(),
                    0,
                    sagas.count(),
                    vec![
                        Effect::remove_counter(ObjectSelector::Selected, CounterKind::Lore),
                        Effect::put_counters(
                            ObjectSelector::This,
                            CounterKind::PlusOnePlusOne,
                            EffectValue::CountersRemovedThisWay,
                        ),
                    ],
                    vec![],
                )],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn stiltzkin_moogle_merchant() -> CardDefinition {
    let text_box = "Lifelink\n{2}, {T}: Target opponent gains control of another target permanent you control. If they do, you draw a card.";
    let permanent = TargetSpec::permanent_you_control(CardPredicate::default());
    CardDefinition {
        key: "fin.stiltzkin_moogle_merchant",
        scryfall_id: "06a972a4-0c1b-4f12-a5a5-fdea47c4cd35",
        printed: PrintedCharacteristics {
            name: "Stiltzkin, Moogle Merchant".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Moogle".into()],
            power: Some(1),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Lifelink]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: tap_source(),
                effects: vec![
                    Effect::TargetClause {
                        requirement: TargetRequirement::one(TargetSpec::opponent()),
                        effects: vec![],
                    },
                    Effect::TargetClause {
                        requirement: TargetRequirement::another(permanent.clone()),
                        effects: vec![
                            Effect::GainControl {
                                player: PlayerSelector::TargetClause(0),
                                what: ObjectSelector::Target(permanent),
                                duration: EffectDuration::Indefinite,
                            },
                            Effect::if_you_do(vec![Effect::draw_cards(1.into())]),
                        ],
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

fn elixir() -> CardDefinition {
    let text_box = "This artifact enters tapped.\n{5}, {T}, Exile this artifact: Shuffle all nonland cards from your graveyard into your library. You gain life equal to the number of cards shuffled into your library this way.";
    CardDefinition {
        key: "fin.elixir",
        scryfall_id: "a4b05d37-df62-475c-8371-735ed2fa1b05",
        printed: PrintedCharacteristics {
            name: "Elixir".into(),
            mana_cost: Some(ManaCost::parse("{1}")),
            types: CardTypes::new([CardType::Artifact]),
            replacement_effects: vec![ReplacementEffect::EntersTapped],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Exiled),
                ],
                effects: vec![
                    Effect::ShuffleIntoLibrary {
                        player: PlayerSelector::You,
                        what: ObjectSelector::graveyard(Actor::You, CardPredicate::nonland()),
                    },
                    Effect::gain_life(EffectValue::Objects {
                        of: Box::new(ObjectSelector::Moved),
                        in_zone: Some(ZoneType::Library),
                    }),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn qutrub_forayer() -> CardDefinition {
    let text_box = "When this creature enters, choose one —\n• Destroy target creature that was dealt damage this turn.\n• Exile up to two target cards from a single graveyard.";
    let damaged = TargetSpec::permanent(CardPredicate {
        dealt_damage_this_turn: true,
        ..CardPredicate::creature()
    });
    let grave_card = TargetSpec::graveyard_card(CardPredicate::default());
    CardDefinition {
        key: "fin.qutrub_forayer",
        scryfall_id: "7475ecf6-23f5-45af-9ef0-ac7923bbc9cb",
        printed: PrintedCharacteristics {
            name: "Qutrub Forayer".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Zombie".into(), "Horror".into()],
            power: Some(3),
            toughness: Some(2),
            abilities: vec![Ability::enters(vec![Effect::TriggerModes(Modes {
                modes: vec![
                    vec![Effect::destroy(ObjectSelector::Target(damaged))],
                    vec![Effect::TargetClause {
                        requirement: TargetRequirement {
                            together: Some(TargetsTogether::SameGraveyard),
                            ..TargetRequirement::up_to(2, grave_card.clone())
                        },
                        effects: vec![Effect::exile(ObjectSelector::Targets(grave_card))],
                    }],
                ],
                min: 1,
                up_to: Some(1.into()),
                unchosen: false,
            })])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn light_of_judgment() -> CardDefinition {
    let text_box = "Light of Judgment deals 6 damage to target creature. Destroy up to one Equipment attached to that creature.";
    let creature = ObjectSelector::Target(TargetSpec::creature());
    CardDefinition {
        key: "fin.light_of_judgment",
        scryfall_id: "98bb716d-ca66-445f-9cb3-0fc656c8ebff",
        printed: PrintedCharacteristics {
            name: "Light of Judgment".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::deal_damage(6, creature.clone()),
                Effect::select_cards(
                    ObjectSelector::AttachedTo(Box::new(creature)),
                    CardPredicate::subtype("Equipment"),
                    0,
                    1.into(),
                    vec![Effect::destroy(ObjectSelector::Selected)],
                    vec![],
                ),
            ],
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
