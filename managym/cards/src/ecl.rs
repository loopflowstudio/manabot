//! Lorwyn Eclipsed.
use managym_state::card::{ManaPaymentAssist, ManaPaymentAssists};
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, Condition, DamageKind, DamageRecipientFilter, DelayedEvent,
        DelayedExpiry, DelayedFrequency, Effect, EffectValue, Modes, ObjectClause, ObjectProperty,
        ObjectSelector, PaymentCost, PlayerSelector, TargetRequirement, TargetSpec,
        TriggerCondition, TriggerSubject, TurnStep, WhenKicked, Whose,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, ActivationZone, AdditionalCost,
        AlternativeCost, CardDefinition, CardType, CardTypes, DamageRecipient, DamageSource,
        DamageTransform, EntryChoiceKind, EntryCopyScope, EntryScope, Keyword, Keywords,
        PrintedCharacteristics, ReplacementEffect, Restriction, StaticAbility, StaticKeywordGrant,
        StaticRestriction, StaticScope, TapCost, TriggeredManaAbility, TriggeredManaOutput,
    },
    cost_modification::{CostModification, CostSubject},
    effect::{CopyException, Modification},
    mana::{Mana, ManaCost, ManaRestriction},
    payment::{How, Toward},
    permanent::CounterKind,
    permission::PlayDuration,
    predicate::{CardPredicate, CounterPresence, SourceRelation},
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        appeal_to_eirdu(),
        catharsis(),
        deceit(),
        emptiness(),
        vibrance(),
        wistfulness(),
        pucas_eye(),
        shimmerwilds_growth(),
        explosive_prodigy(),
        glister_bairn(),
        kithkeeper(),
        luminollusk(),
        prismabasher(),
        prismatic_undercurrents(),
        rime_chill(),
        shimmercreep(),
        shinestriker(),
        squawkroaster(),
        wildvine_pummeler(),
        blighted_blackthorn(),
        gutsplitter_gang(),
        dream_seizer(),
        scuzzback_scrounger(),
        sting_slinger(),
        cinder_strike(),
        pyrrhic_strike(),
        bogslithers_embrace(),
        wild_unraveling(),
        chaos_spewer(),
        requiting_hex(),
        gristle_glutton(),
        dose_of_dawnglow(),
        sourbread_auntie(),
        boggart_mischief(),
        burning_curiosity(),
        high_perfect_morcant(),
        shadow_urchin(),
        evershrikes_gift(),
        spiral_into_solitude(),
        warren_torchmaster(),
        rhys_the_evermore(),
        retched_wretch(),
        bile_vial_boggart(),
        blight_rot(),
        darkness_descends(),
        kinsbaile_aspirant(),
        champion_of_the_clachan(),
        champion_of_the_path(),
        champion_of_the_weird(),
        champions_of_the_perfect(),
        champions_of_the_shoal(),
        kindle_the_inner_flame(),
        silvergill_mentor(),
        mudbutton_cursetosser(),
        lys_alana_dignitary(),
        soulbright_seeker(),
        changeling_wayfinder(),
        chitinous_graspling(),
        chomping_changeling(),
        feisty_spikeling(),
        flock_impostor(),
        mischievous_sneakling(),
        rooftop_percher(),
        firdoch_core(),
        clachan_festival(),
        morcants_eyes(),
        bitterbloom_bearer(),
        dawns_light_archer(),
        thoughtweft_lieutenant(),
        abigale_eloquent_first_year(),
        barbed_bloodletter(),
        brambleback_brute(),
        bristlebane_battler(),
        burdened_stoneback(),
        creakwood_safewright(),
        encumbered_reejerey(),
        flitterwing_nuisance(),
        glen_elendra_guardian(),
        gnarlbark_elm(),
        heirloom_auntie(),
        hovel_hurler(),
        loch_mare(),
        moonlit_lamenter(),
        nightmare_sower(),
        reaping_willow(),
        reluctant_dounguard(),
        slumbering_walker(),
        disruptor_of_currents(),
        lofty_dreams(),
        merrow_skyswimmer(),
        protective_response(),
        sun_dappled_celebrant(),
        unexpected_assistance(),
        selfless_safewright(),
        harmonized_crescendo(),
        bloodline_bidding(),
        collective_inferno(),
        flamebraider(),
        lavaleaper(),
        mistmeadow_council(),
        sapling_nursery(),
        sunderflock(),
        gangly_stompling(),
        prideful_feastling(),
        sizzling_changeling(),
        stalactite_dagger(),
        glamer_gifter(),
        omni_changeling(),
        adept_watershaper(),
        illusion_spinners(),
        chronicle_of_victory(),
        boldwyr_aggressor(),
        boneclub_berserker(),
        deepchannel_duelist(),
        gallant_fowlknight(),
        morcants_loyalist(),
        gravelgill_scoundrel(),
        meanders_guide(),
        hexing_squelcher(),
        wanderbrine_trapper(),
    ]
}

fn appeal_to_eirdu() -> CardDefinition {
    let text_box = "Convoke (Your creatures can help cast this spell. Each creature you tap while casting this spell pays for {1} or one mana of that creature's color.)\nOne or two target creatures each get +2/+1 until end of turn.";
    CardDefinition {
        key: "ecl.appeal_to_eirdu",
        scryfall_id: "68ce9752-21f9-48e9-bf48-7f76f1cecbc5",
        printed: PrintedCharacteristics {
            name: "Appeal to Eirdu".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Instant]),
            mana_assists: ManaPaymentAssists::new([ManaPaymentAssist::Convoke]),
            spell_effects: vec![Effect::ForEachTarget {
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::Target(TargetSpec::creature()),
                    Modification::pump(2, 1),
                )],
            }],
            targeting: vec![TargetRequirement {
                max: 2,
                ..TargetRequirement::one(TargetSpec::creature())
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// "Blight N" as an instruction: the resolving player chooses a creature they
/// control and puts N -1/-1 counters on it (CR 701.68a).
fn blight(count: i32) -> Effect {
    Effect::PutCounters {
        on: ObjectSelector::chosen(CardPredicate::creature()),
        kind: CounterKind::MinusOneMinusOne,
        amount: EffectValue::Fixed(count),
    }
}

/// "You may blight N. If you do, [effects]."
fn may_blight(count: u16, if_paid: Vec<Effect>, if_declined: Vec<Effect>) -> Effect {
    Effect::OptionalPayment {
        cost: PaymentCost::Blight(count),
        if_paid,
        if_declined,
    }
}

fn first_main_trigger(program: Vec<Effect>) -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::beginning_of(TurnStep::FirstMain, Actor::You),
        intervening_if: None,
        program: program.into(),
    }
}

fn blighted_blackthorn() -> CardDefinition {
    let text_box = "Whenever this creature enters or attacks, you may blight 2. If you do, you draw a card and lose 1 life. (To blight 2, put two -1/-1 counters on a creature you control.)";
    CardDefinition {
        key: "ecl.blighted_blackthorn",
        scryfall_id: "3515531a-45d6-4fe0-96a3-7ca1ce545068",
        printed: PrintedCharacteristics {
            name: "Blighted Blackthorn".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Treefolk".into(), "Warlock".into()],
            power: Some(3),
            toughness: Some(7),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::AnyOf(vec![
                    TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                        per: managym_state::ability::Per::Object,
                    },
                    TriggerCondition::attacks(
                        TriggerSubject::This,
                        managym_state::ability::Per::Object,
                    ),
                ]),
                intervening_if: None,
                program: vec![may_blight(
                    2,
                    vec![
                        Effect::draw_cards(EffectValue::Fixed(1)),
                        Effect::LoseLife {
                            player: PlayerSelector::You,
                            amount: EffectValue::Fixed(1),
                        },
                    ],
                    vec![],
                )]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gutsplitter_gang() -> CardDefinition {
    let text_box = "At the beginning of your first main phase, you may blight 2. If you don't, you lose 3 life. (To blight 2, put two -1/-1 counters on a creature you control.)";
    CardDefinition {
        key: "ecl.gutsplitter_gang",
        scryfall_id: "9ff74349-693d-4373-a194-9796316dd1f1",
        printed: PrintedCharacteristics {
            name: "Gutsplitter Gang".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Berserker".into()],
            power: Some(6),
            toughness: Some(6),
            abilities: vec![first_main_trigger(vec![may_blight(
                2,
                vec![],
                vec![Effect::LoseLife {
                    player: PlayerSelector::You,
                    amount: EffectValue::Fixed(3),
                }],
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dream_seizer() -> CardDefinition {
    let text_box = "Flying\nWhen this creature enters, you may blight 1. If you do, each opponent discards a card. (To blight 1, put a -1/-1 counter on a creature you control.)";
    CardDefinition {
        key: "ecl.dream_seizer",
        scryfall_id: "3573f425-9251-4c17-9619-15278ce5d8fb",
        printed: PrintedCharacteristics {
            name: "Dream Seizer".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Faerie".into(), "Rogue".into()],
            power: Some(3),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::enters(vec![may_blight(
                1,
                vec![Effect::ForPlayer {
                    player: PlayerSelector::EachOpponent,
                    effects: vec![Effect::discard()],
                }],
                vec![],
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn scuzzback_scrounger() -> CardDefinition {
    let text_box = "At the beginning of your first main phase, you may blight 1. If you do, create a Treasure token. (To blight 1, put a -1/-1 counter on a creature you control. A Treasure token is an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")";
    CardDefinition {
        key: "ecl.scuzzback_scrounger",
        scryfall_id: "0ea4a895-19c0-47af-ad9c-5db88ea9ae05",
        printed: PrintedCharacteristics {
            name: "Scuzzback Scrounger".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Warrior".into()],
            power: Some(3),
            toughness: Some(2),
            abilities: vec![first_main_trigger(vec![may_blight(
                1,
                vec![Effect::create_tokens("token.treasure", 1)],
                vec![],
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sting_slinger() -> CardDefinition {
    let text_box = "{1}{R}, {T}, Blight 1: This creature deals 2 damage to each opponent. (To blight 1, put a -1/-1 counter on a creature you control.)";
    CardDefinition {
        key: "ecl.sting_slinger",
        scryfall_id: "386c5f73-fb8f-46c8-ad45-56e2c19b7d1f",
        printed: PrintedCharacteristics {
            name: "Sting-Slinger".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Warrior".into()],
            power: Some(3),
            toughness: Some(3),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{R}"),
                costs: vec![PaymentCost::source(How::Tapped), PaymentCost::Blight(1)],
                effects: vec![Effect::deal_damage(
                    2,
                    ObjectSelector::Players(PlayerSelector::EachOpponent),
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cinder_strike() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, you may blight 1. (You may put a -1/-1 counter on a creature you control.)\nCinder Strike deals 2 damage to target creature. It deals 4 damage to that creature instead if this spell's additional cost was paid.";
    let target = || ObjectSelector::Target(TargetSpec::creature());
    CardDefinition {
        key: "ecl.cinder_strike",
        scryfall_id: "6fb6faa4-236c-4cae-9140-0981c44d2392",
        printed: PrintedCharacteristics {
            name: "Cinder Strike".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            additional_costs: vec![AdditionalCost::Optional(PaymentCost::Blight(1))],
            spell_effects: vec![Effect::If {
                condition: Condition::Kicked,
                then: vec![Effect::deal_damage(4, target())],
                otherwise: vec![Effect::deal_damage(2, target())],
            }],
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn pyrrhic_strike() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, you may blight 2. (You may put two -1/-1 counters on a creature you control.)\nChoose one. If this spell's additional cost was paid, choose both instead.\n• Destroy target artifact or enchantment.\n• Destroy target creature with mana value 3 or greater.";
    let rock = || {
        TargetSpec::permanent(CardPredicate {
            card_types_any: vec![CardType::Artifact, CardType::Enchantment],
            ..Default::default()
        })
    };
    let big = || {
        TargetSpec::permanent(CardPredicate {
            min_mana_value: Some(3),
            ..CardPredicate::creature()
        })
    };
    let destroy = |spec: fn() -> TargetSpec| Effect::TargetClause {
        requirement: TargetRequirement::one(spec()),
        effects: vec![Effect::destroy(ObjectSelector::Target(spec()))],
    };
    CardDefinition {
        key: "ecl.pyrrhic_strike",
        scryfall_id: "cce5b16d-07fb-4e64-8ec9-b8b29ba86cff",
        printed: PrintedCharacteristics {
            name: "Pyrrhic Strike".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Instant]),
            additional_costs: vec![AdditionalCost::Optional(PaymentCost::Blight(2))],
            spell_effects: vec![Effect::Modal(Modes {
                modes: vec![vec![destroy(rock)], vec![destroy(big)]],
                when_kicked: Some(WhenKicked::ChooseAll),
                ..Default::default()
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bogslithers_embrace() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, blight 1 or pay {3}. (To blight 1, put a -1/-1 counter on a creature you control.)\nExile target creature.";
    CardDefinition {
        key: "ecl.bogslithers_embrace",
        scryfall_id: "4beca2e7-9c6d-493b-b15f-69e483a8dfff",
        printed: PrintedCharacteristics {
            name: "Bogslither's Embrace".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::AnyOf(vec![
                PaymentCost::Blight(1),
                PaymentCost::Mana(ManaCost::parse("{3}")),
            ]))],
            spell_effects: vec![Effect::exile(
                ObjectSelector::Target(TargetSpec::creature()),
            )],
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn wild_unraveling() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, blight 2 or pay {1}. (To blight 2, put two -1/-1 counters on a creature you control.)\nCounter target spell.";
    CardDefinition {
        key: "ecl.wild_unraveling",
        scryfall_id: "01522fec-9136-4fa6-91a3-370a8bb08b42",
        printed: PrintedCharacteristics {
            name: "Wild Unraveling".into(),
            mana_cost: Some(ManaCost::parse("{U}{U}")),
            types: CardTypes::new([CardType::Instant]),
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::AnyOf(vec![
                PaymentCost::Blight(2),
                PaymentCost::Mana(ManaCost::parse("{1}")),
            ]))],
            spell_effects: vec![Effect::Counter {
                what: ObjectSelector::Target(TargetSpec::spell()),
                exile_if: None,
            }],
            targeting: vec![TargetRequirement::one(TargetSpec::spell())],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn chaos_spewer() -> CardDefinition {
    let text_box = "When this creature enters, you may pay {2}. If you don't, blight 2. (To blight 2, put two -1/-1 counters on a creature you control.)";
    CardDefinition {
        key: "ecl.chaos_spewer",
        scryfall_id: "b5918fa5-1d13-447b-8838-633b6b61e791",
        printed: PrintedCharacteristics {
            name: "Chaos Spewer".into(),
            mana_cost: Some(ManaCost::parse("{2}{B/R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Warlock".into()],
            power: Some(5),
            toughness: Some(4),
            abilities: vec![Ability::enters(vec![Effect::OptionalPayment {
                cost: PaymentCost::Mana(ManaCost::parse("{2}")),
                if_paid: vec![],
                if_declined: vec![blight(2)],
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn requiting_hex() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, you may blight 1. (You may put a -1/-1 counter on a creature you control.)\nDestroy target creature with mana value 2 or less. If this spell's additional cost was paid, you gain 2 life.";
    let spec = || {
        TargetSpec::permanent(CardPredicate {
            max_mana_value: Some(2),
            ..CardPredicate::creature()
        })
    };
    CardDefinition {
        key: "ecl.requiting_hex",
        scryfall_id: "f21b0fb7-91b6-403f-a81a-562665961276",
        printed: PrintedCharacteristics {
            name: "Requiting Hex".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Instant]),
            additional_costs: vec![AdditionalCost::Optional(PaymentCost::Blight(1))],
            spell_effects: vec![
                Effect::destroy(ObjectSelector::Target(spec())),
                Effect::If {
                    condition: Condition::Kicked,
                    then: vec![Effect::gain_life(2)],
                    otherwise: vec![],
                },
            ],
            targeting: vec![TargetRequirement::one(spec())],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gristle_glutton() -> CardDefinition {
    let text_box = "{T}, Blight 1: Discard a card. If you do, draw a card. (To blight 1, put a -1/-1 counter on a creature you control.)";
    CardDefinition {
        key: "ecl.gristle_glutton",
        scryfall_id: "a4164af6-356e-4de2-8377-dbe70434a996",
        printed: PrintedCharacteristics {
            name: "Gristle Glutton".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Scout".into()],
            power: Some(1),
            toughness: Some(3),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped), PaymentCost::Blight(1)],
                effects: vec![
                    Effect::Discard {
                        what: ObjectSelector::you(),
                        count: 1.into(),
                    },
                    Effect::If {
                        condition: managym_state::ability::Condition::CardsThisWayMatch(
                            CardPredicate::default(),
                        ),
                        then: vec![Effect::draw_cards(EffectValue::Fixed(1))],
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

fn dose_of_dawnglow() -> CardDefinition {
    let text_box = "Return target creature card from your graveyard to the battlefield. Then if it isn't your main phase, blight 2. (Put two -1/-1 counters on a creature you control.)";
    let spec = TargetSpec::graveyard_card_you_own(CardPredicate::creature());
    CardDefinition {
        key: "ecl.dose_of_dawnglow",
        scryfall_id: "47414323-ca30-45b7-a0b2-6668312bee04",
        printed: PrintedCharacteristics {
            name: "Dose of Dawnglow".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![
                Effect::put_onto_battlefield(ObjectSelector::Target(spec.clone()), false),
                Effect::If {
                    condition: Condition::not(Condition::AllOf(vec![
                        Condition::YourTurn,
                        Condition::DuringMainPhase,
                    ])),
                    then: vec![blight(2)],
                    otherwise: vec![],
                },
            ],
            targeting: vec![TargetRequirement::one(spec)],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sourbread_auntie() -> CardDefinition {
    let text_box = "When this creature enters, you may blight 2. If you do, create two 1/1 black and red Goblin creature tokens. (To blight 2, put two -1/-1 counters on a creature you control.)";
    CardDefinition {
        key: "ecl.sourbread_auntie",
        scryfall_id: "32fd226f-d1c6-432c-b846-9482f1944363",
        printed: PrintedCharacteristics {
            name: "Sourbread Auntie".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Warrior".into()],
            power: Some(4),
            toughness: Some(3),
            abilities: vec![Ability::enters(vec![may_blight(
                2,
                vec![Effect::create_tokens("token.goblin_1_1_br", 2)],
                vec![],
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn boggart_mischief() -> CardDefinition {
    let text_box = "When this enchantment enters, you may blight 1. If you do, create two 1/1 black and red Goblin creature tokens. (To blight 1, put a -1/-1 counter on a creature you control.)\nWhenever a Goblin creature you control dies, each opponent loses 1 life and you gain 1 life.";
    CardDefinition {
        key: "ecl.boggart_mischief",
        scryfall_id: "aaeb9c9c-0f15-49dc-ae6d-2a958680f327",
        printed: PrintedCharacteristics {
            name: "Boggart Mischief".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Kindred, CardType::Enchantment]),
            subtypes: vec!["Goblin".into()],
            abilities: vec![
                Ability::enters(vec![may_blight(
                    1,
                    vec![Effect::create_tokens("token.goblin_1_1_br", 2)],
                    vec![],
                )]),
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::you_control(CardPredicate {
                        subtype: Some("Goblin".into()),
                        ..CardPredicate::creature()
                    })),
                    intervening_if: None,
                    program: vec![
                        Effect::LoseLife {
                            player: PlayerSelector::EachOpponent,
                            amount: EffectValue::Fixed(1),
                        },
                        Effect::gain_life(1),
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

fn burning_curiosity() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, you may blight 1. (You may put a -1/-1 counter on a creature you control.)\nExile the top two cards of your library. If this spell's additional cost was paid, exile the top three cards instead. Until the end of your next turn, you may play those cards.";
    let exile = |count| Effect::exile_top_to_play(count, PlayDuration::ThroughYourNextTurn);
    CardDefinition {
        key: "ecl.burning_curiosity",
        scryfall_id: "689ed288-6228-4d7e-b198-56a12b8be299",
        printed: PrintedCharacteristics {
            name: "Burning Curiosity".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            additional_costs: vec![AdditionalCost::Optional(PaymentCost::Blight(1))],
            spell_effects: vec![Effect::If {
                condition: Condition::Kicked,
                then: exile(3),
                otherwise: exile(2),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn high_perfect_morcant() -> CardDefinition {
    let text_box = "Whenever High Perfect Morcant or another Elf you control enters, each opponent blights 1. (They each put a -1/-1 counter on a creature they control.)\nTap three untapped Elves you control: Proliferate. Activate only as a sorcery. (Choose any number of permanents and/or players, then give each another counter of each kind already there.)";
    let elf = || CardPredicate::subtype("Elf");
    CardDefinition {
        key: "ecl.high_perfect_morcant",
        scryfall_id: "dfe7b8bf-c150-4be0-aef4-e8bb6f09787a",
        printed: PrintedCharacteristics {
            name: "High Perfect Morcant".into(),
            supertypes: vec!["Legendary".into()],
            mana_cost: Some(ManaCost::parse("{2}{B}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Noble".into()],
            power: Some(4),
            toughness: Some(4),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(elf()),
                vec![Effect::ForPlayer {
                    player: PlayerSelector::EachOpponent,
                    effects: vec![blight(1)],
                }],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Tap(
                    TapCost {
                        predicate: elf(),
                        count: 3,
                        another: false,
                    },
                    Toward::Printed,
                )],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::Proliferate],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn shadow_urchin() -> CardDefinition {
    let text_box = "Whenever this creature attacks, blight 1. (Put a -1/-1 counter on a creature you control.)\nWhenever a creature you control with one or more counters on it dies, exile that many cards from the top of your library. Until your next end step, you may play those cards.";
    CardDefinition {
        key: "ecl.shadow_urchin",
        scryfall_id: "4e54c39b-6149-467b-a9a8-7ad09ca0cbd4",
        printed: PrintedCharacteristics {
            name: "Shadow Urchin".into(),
            mana_cost: Some(ManaCost::parse("{2}{B/R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Ouphe".into()],
            power: Some(3),
            toughness: Some(4),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::attacks(
                        TriggerSubject::This,
                        managym_state::ability::Per::Object,
                    ),
                    intervening_if: None,
                    program: vec![blight(1)].into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::dies(TriggerSubject::you_control(
                        CardPredicate::creature().and_not(CardPredicate {
                            counters: CounterPresence::Absent,
                            ..Default::default()
                        }),
                    )),
                    intervening_if: None,
                    program: Effect::exile_top_to_play(
                        ObjectSelector::Triggering
                            .property(ObjectProperty::TotalCounters, Aggregate::Sum),
                        PlayDuration::UntilYourNextEndStep,
                    )
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn evershrikes_gift() -> CardDefinition {
    let text_box = "Enchant creature\nEnchanted creature gets +1/+0 and has flying.\n{1}{W}, Blight 2: Return this card from your graveyard to your hand. Activate only as a sorcery. (To blight 2, put two -1/-1 counters on a creature you control.)";
    CardDefinition {
        key: "ecl.evershrikes_gift",
        scryfall_id: "231e46b6-b91a-4582-8894-e7de1c50213f",
        printed: PrintedCharacteristics {
            name: "Evershrike's Gift".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(TargetSpec::creature())],
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::Attached,
                    None,
                    vec![Modification::pump(1, 0)],
                ),
                StaticAbility::KeywordGrant(StaticKeywordGrant {
                    scope: StaticScope::Attached,
                    condition: None,
                    keywords: Keywords::of(&[Keyword::Flying]),
                }),
            ],
            activated_abilities: vec![ActivatedAbilityDefinition {
                zone: ActivationZone::Graveyard,
                restrictions: ActivationRestrictions::sorcery(),
                mana_cost: ManaCost::parse("{1}{W}"),
                costs: vec![PaymentCost::Blight(2)],
                effects: vec![Effect::return_to_hand(ObjectSelector::This)],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn spiral_into_solitude() -> CardDefinition {
    let text_box = "Enchant creature\nEnchanted creature can't attack or block.\n{1}{W}, Blight 1, Sacrifice this Aura: Exile enchanted creature. (To blight 1, put a -1/-1 counter on a creature you control.)";
    CardDefinition {
        key: "ecl.spiral_into_solitude",
        scryfall_id: "e7a12664-a930-4159-8311-19862488fb05",
        printed: PrintedCharacteristics {
            name: "Spiral into Solitude".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(TargetSpec::creature())],
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                scope: StaticScope::Attached,
                kind: Restriction::CantAttackOrBlock,
                unless: None,
            })],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{W}"),
                costs: vec![PaymentCost::Blight(1), PaymentCost::source(How::Sacrificed)],
                effects: vec![Effect::exile(ObjectSelector::Attached)],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn warren_torchmaster() -> CardDefinition {
    let text_box = "At the beginning of combat on your turn, you may blight 1. When you do, target creature gains haste until end of turn. (To blight 1, put a -1/-1 counter on a creature you control.)";
    CardDefinition {
        key: "ecl.warren_torchmaster",
        scryfall_id: "8f067a14-6667-4acf-b33d-e1149188a84d",
        printed: PrintedCharacteristics {
            name: "Warren Torchmaster".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Warrior".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![may_blight(
                    1,
                    vec![Effect::WhenYouDo {
                        x: None,
                        program: vec![Effect::until_end_of_turn(
                            ObjectSelector::Target(TargetSpec::creature()),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                        )]
                        .into(),
                    }],
                    vec![],
                )]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rhys_the_evermore() -> CardDefinition {
    let text_box = "Flash\nWhen Rhys enters, another target creature you control gains persist until end of turn. (When it dies, if it had no -1/-1 counters on it, return it to the battlefield under its owner's control with a -1/-1 counter on it.)\n{W}, {T}: Remove any number of counters from target creature you control. Activate only as a sorcery.";
    let spec = || TargetSpec::permanent_you_control(CardPredicate::creature());
    CardDefinition {
        key: "ecl.rhys_the_evermore",
        scryfall_id: "a7072412-4aa2-40ef-a267-bd717551a42b",
        printed: PrintedCharacteristics {
            name: "Rhys, the Evermore".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Warrior".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::enters(vec![Effect::another_target(
                spec(),
                |spec| {
                    vec![Effect::until_end_of_turn(
                        ObjectSelector::Target(spec),
                        Modification::GrantTriggered(Box::new(Ability::persist())),
                    )]
                },
            )])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                mana_cost: ManaCost::parse("{W}"),
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(spec()),
                    effects: vec![Effect::remove_counters(
                        ObjectSelector::Target(spec()),
                        ObjectSelector::Target(spec())
                            .property(ObjectProperty::TotalCounters, Aggregate::Sum),
                        true,
                    )],
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn retched_wretch() -> CardDefinition {
    let text_box = "When this creature dies, if it had a -1/-1 counter on it, return it to the battlefield under its owner's control and it loses all abilities.";
    CardDefinition {
        key: "ecl.retched_wretch",
        scryfall_id: "c7a4d7f1-976a-4a28-97a9-ff089a241c9d",
        printed: PrintedCharacteristics {
            name: "Retched Wretch".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into()],
            power: Some(4),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: Some(Condition::at_least(
                    ObjectSelector::This.property(
                        ObjectProperty::Counters(CounterKind::MinusOneMinusOne),
                        Aggregate::Sum,
                    ),
                    1,
                )),
                program: vec![
                    Effect::return_to_owner(ObjectSelector::This, false, None),
                    Effect::indefinitely(ObjectSelector::Moved, Modification::LoseAllAbilities),
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bile_vial_boggart() -> CardDefinition {
    let text_box = "When this creature dies, put a -1/-1 counter on up to one target creature.";
    CardDefinition {
        key: "ecl.bile_vial_boggart",
        scryfall_id: "2c0fcf98-1f3c-4cff-9234-7f3d0c8b22e9",
        printed: PrintedCharacteristics {
            name: "Bile-Vial Boggart".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Assassin".into()],
            power: Some(1),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, TargetSpec::creature()),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::Target(TargetSpec::creature()),
                        CounterKind::MinusOneMinusOne,
                        1,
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

fn blight_rot() -> CardDefinition {
    let text_box = "Put four -1/-1 counters on target creature.";
    CardDefinition {
        key: "ecl.blight_rot",
        scryfall_id: "5201bdeb-ba47-459b-ac0d-603367914578",
        printed: PrintedCharacteristics {
            name: "Blight Rot".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Instant]),
            targeting: vec![TargetRequirement::one(TargetSpec::creature())],
            spell_effects: vec![Effect::put_counters(
                ObjectSelector::Target(TargetSpec::creature()),
                CounterKind::MinusOneMinusOne,
                4,
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn darkness_descends() -> CardDefinition {
    let text_box = "Put two -1/-1 counters on each creature.";
    CardDefinition {
        key: "ecl.darkness_descends",
        scryfall_id: "c8aa3895-df83-4f8e-9e23-1a665614b662",
        printed: PrintedCharacteristics {
            name: "Darkness Descends".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![Effect::put_counters(
                ObjectSelector::each(ObjectClause::creature()),
                CounterKind::MinusOneMinusOne,
                2,
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// "As an additional cost to cast this spell, behold [a/an subtype] or pay {2}."
fn behold_or_pay_two(subtype: &str) -> AdditionalCost {
    AdditionalCost::Pay(PaymentCost::AnyOf(vec![
        PaymentCost::behold(CardPredicate::subtype(subtype)),
        PaymentCost::Mana(ManaCost::parse("{2}")),
    ]))
}

/// The five Champions: "As an additional cost to cast this spell, behold a
/// [subtype] and exile it." and "When this creature leaves the battlefield,
/// return the exiled card to its owner's hand."
fn champion(
    key: &'static str,
    scryfall_id: &'static str,
    name: &str,
    mana_cost: &str,
    subtypes: &[&str],
    (power, toughness): (i32, i32),
    behold: &str,
    mut printed: PrintedCharacteristics,
    text_box: &str,
) -> CardDefinition {
    printed.name = name.into();
    printed.mana_cost = Some(ManaCost::parse(mana_cost));
    printed.types = CardTypes::new([CardType::Creature]);
    printed.subtypes = subtypes.iter().map(|subtype| (*subtype).into()).collect();
    printed.power = Some(power);
    printed.toughness = Some(toughness);
    printed.additional_costs = vec![AdditionalCost::Pay(PaymentCost::behold_and_exile(
        CardPredicate::subtype(behold),
    ))];
    printed.abilities.push(Ability::Triggered {
        condition: TriggerCondition::LeavesTheBattlefield {
            subject: TriggerSubject::This,
            to: None,
        },
        intervening_if: None,
        program: vec![Effect::return_to_hand(ObjectSelector::ExiledWithSource)].into(),
    });
    printed.text_box = text_box.into();
    CardDefinition {
        key,
        scryfall_id,
        printed,
        ..Default::default()
    }
}

fn champion_of_the_clachan() -> CardDefinition {
    let kithkeeper = CardPredicate::subtype("Kithkin");
    champion(
        "ecl.champion_of_the_clachan",
        "46ce3474-381c-433b-acd8-4e628d0048d2",
        "Champion of the Clachan",
        "{3}{W}",
        &["Kithkin", "Knight"],
        (4, 5),
        "Kithkin",
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash]),
            statics: vec![StaticAbility::continuous(
                StaticScope::other_you_control(kithkeeper),
                None,
                vec![Modification::pump(1, 1)],
            )],
            ..Default::default()
        },
        "Flash\nAs an additional cost to cast this spell, behold a Kithkin and exile it. (Exile a Kithkin you control or a Kithkin card from your hand.)\nOther Kithkin you control get +1/+1.\nWhen this creature leaves the battlefield, return the exiled card to its owner's hand.",
    )
}

fn champion_of_the_path() -> CardDefinition {
    champion(
        "ecl.champion_of_the_path",
        "e369cd31-3e22-47eb-bf6a-00d823651710",
        "Champion of the Path",
        "{3}{R}",
        &["Elemental", "Sorcerer"],
        (7, 3),
        "Elemental",
        PrintedCharacteristics {
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(CardPredicate::subtype("Elemental")),
                vec![Effect::DealDamage {
                    amount: ObjectSelector::Triggering
                        .property(ObjectProperty::Power, Aggregate::Sum),
                    what: ObjectSelector::Players(PlayerSelector::EachOpponent),
                    // The entering Elemental, not Champion of the Path, is the source.
                    by: Some(ObjectSelector::Triggering),
                }],
            )],
            ..Default::default()
        },
        "As an additional cost to cast this spell, behold an Elemental and exile it. (Exile an Elemental you control or an Elemental card from your hand.)\nWhenever another Elemental you control enters, it deals damage equal to its power to each opponent.\nWhen this creature leaves the battlefield, return the exiled card to its owner's hand.",
    )
}

fn champion_of_the_weird() -> CardDefinition {
    champion(
        "ecl.champion_of_the_weird",
        "e600dd01-65ac-489c-a52a-decbc3a9a4f3",
        "Champion of the Weird",
        "{3}{B}",
        &["Goblin", "Berserker"],
        (5, 5),
        "Goblin",
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Life(1), PaymentCost::Blight(2)],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::ForPlayer {
                    player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                    effects: vec![blight(2)],
                }],
                ..Default::default()
            }],
            ..Default::default()
        },
        "As an additional cost to cast this spell, behold a Goblin and exile it. (Exile a Goblin you control or a Goblin card from your hand.)\nPay 1 life, Blight 2: Target opponent blights 2. Activate only as a sorcery.\nWhen this creature leaves the battlefield, return the exiled card to its owner's hand.",
    )
}

fn champions_of_the_perfect() -> CardDefinition {
    champion(
        "ecl.champions_of_the_perfect",
        "4f359211-8be5-4818-b73c-14f24b7ddb21",
        "Champions of the Perfect",
        "{3}{G}",
        &["Elf", "Warrior"],
        (6, 6),
        "Elf",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::creature()),
                intervening_if: None,
                program: vec![Effect::draw_cards(EffectValue::Fixed(1))].into(),
            }],
            ..Default::default()
        },
        "As an additional cost to cast this spell, behold an Elf and exile it. (Exile an Elf you control or an Elf card from your hand.)\nWhenever you cast a creature spell, draw a card.\nWhen this creature leaves the battlefield, return the exiled card to its owner's hand.",
    )
}

fn champions_of_the_shoal() -> CardDefinition {
    let target = || ObjectSelector::Target(TargetSpec::creature());
    champion(
        "ecl.champions_of_the_shoal",
        "e1acdd9c-4a6d-4373-950c-f5539b54679f",
        "Champions of the Shoal",
        "{3}{U}",
        &["Merfolk", "Soldier"],
        (4, 6),
        "Merfolk",
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::AnyOf(vec![
                    TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                        per: managym_state::ability::Per::Object,
                    },
                    TriggerCondition::BecomesTapped {
                        subject: TriggerSubject::This,
                        toward: None,
                        per: managym_state::ability::Per::Object,
                        first_this_turn: false,
                    },
                ]),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, TargetSpec::creature()),
                    effects: vec![
                        Effect::tap(target()),
                        Effect::put_counters(target(), CounterKind::Stun, 1),
                    ],
                }]
                .into(),
            }],
            ..Default::default()
        },
        "As an additional cost to cast this spell, behold a Merfolk and exile it. (Exile a Merfolk you control or a Merfolk card from your hand.)\nWhenever this creature enters or becomes tapped, tap up to one target creature and put a stun counter on it.\nWhen this creature leaves the battlefield, return the exiled card to its owner's hand.",
    )
}

fn kindle_the_inner_flame() -> CardDefinition {
    let text_box = "Create a token that's a copy of target creature you control, except it has haste and \"At the beginning of the end step, sacrifice this token.\"\nFlashback—{1}{R}, Behold three Elementals. (You may cast this card from your graveyard for its flashback cost. Then exile it. To behold an Elemental, choose an Elemental you control or reveal an Elemental card from your hand.)";
    CardDefinition {
        key: "ecl.kindle_the_inner_flame",
        scryfall_id: "9a2adcea-f6b1-4611-b8b8-f19fdee2c571",
        printed: PrintedCharacteristics {
            name: "Kindle the Inner Flame".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Kindred, CardType::Sorcery]),
            subtypes: vec!["Elemental".into()],
            statics: vec![StaticAbility::flashback_with_extra(
                ManaCost::parse("{1}{R}"),
                vec![PaymentCost::behold_n(
                    CardPredicate::subtype("Elemental"),
                    3,
                )],
            )],
            spell_effects: vec![Effect::CreateTokenCopy {
                count: 1.into(),
                of: ObjectSelector::Target(TargetSpec::creature_you_control()),
                exceptions: vec![
                    managym_state::effect::CopyException::AddKeywords(Keywords::of(&[
                        Keyword::Haste,
                    ])),
                    managym_state::effect::CopyException::GrantTriggered(Box::new(
                        Ability::Triggered {
                            condition: TriggerCondition::beginning_of(
                                TurnStep::End,
                                Actor::AnyPlayer,
                            ),
                            intervening_if: None,
                            program: vec![Effect::sacrifice_this()].into(),
                        },
                    )),
                ],
                tapped: false,
                tapped_and_attacking: false,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn kinsbaile_aspirant() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, behold a Kithkin or pay {2}. (To behold a Kithkin, choose a Kithkin you control or reveal a Kithkin card from your hand.)\nWhenever another creature you control enters, this creature gets +1/+1 until end of turn.";
    CardDefinition {
        key: "ecl.kinsbaile_aspirant",
        scryfall_id: "56dfdab1-ea3f-4663-a855-a9e72505f85e",
        printed: PrintedCharacteristics {
            name: "Kinsbaile Aspirant".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Kithkin".into(), "Citizen".into()],
            power: Some(2),
            toughness: Some(1),
            additional_costs: vec![behold_or_pay_two("Kithkin")],
            abilities: vec![Ability::when_enters(
                TriggerSubject::another_you_control(CardPredicate::creature()),
                vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::pump(1, 1),
                )],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn silvergill_mentor() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, behold a Merfolk or pay {2}. (To behold a Merfolk, choose a Merfolk you control or reveal a Merfolk card from your hand.)\nWhen this creature enters, create a 1/1 white and blue Merfolk creature token.";
    CardDefinition {
        key: "ecl.silvergill_mentor",
        scryfall_id: "3841d32f-4e41-409a-b1ec-3db9390d61a1",
        printed: PrintedCharacteristics {
            name: "Silvergill Mentor".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Merfolk".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(1),
            additional_costs: vec![behold_or_pay_two("Merfolk")],
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.merfolk_1_1_wu",
                1,
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mudbutton_cursetosser() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, behold a Goblin or pay {2}. (To behold a Goblin, choose a Goblin you control or reveal a Goblin card from your hand.)\nThis creature can't block.\nWhen this creature dies, destroy target creature an opponent controls with power 2 or less.";
    let target = || {
        TargetSpec::permanent_opponent_controls(CardPredicate {
            max_power: Some(2),
            ..CardPredicate::creature()
        })
    };
    CardDefinition {
        key: "ecl.mudbutton_cursetosser",
        scryfall_id: "35bc841a-9a21-4c17-a60a-a3ee01472fcb",
        printed: PrintedCharacteristics {
            name: "Mudbutton Cursetosser".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Warlock".into()],
            power: Some(2),
            toughness: Some(1),
            additional_costs: vec![behold_or_pay_two("Goblin")],
            statics: vec![StaticAbility::restriction(
                StaticScope::This,
                Restriction::CantBlock,
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(target()),
                    effects: vec![Effect::destroy(ObjectSelector::Target(target()))],
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn lys_alana_dignitary() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, behold an Elf or pay {2}. (To behold an Elf, choose an Elf you control or reveal an Elf card from your hand.)\n{T}: Add {G}{G}. Activate only if there is an Elf card in your graveyard.";
    CardDefinition {
        key: "ecl.lys_alana_dignitary",
        scryfall_id: "94e8d6a9-7aa3-4e93-8e4d-e50da7ff09d2",
        printed: PrintedCharacteristics {
            name: "Lys Alana Dignitary".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Advisor".into()],
            power: Some(2),
            toughness: Some(3),
            additional_costs: vec![behold_or_pay_two("Elf")],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                restrictions: ActivationRestrictions {
                    condition: Some(Condition::at_least(
                        ObjectSelector::graveyard(Actor::You, CardPredicate::subtype("Elf"))
                            .count(),
                        1,
                    )),
                    ..Default::default()
                },
                effects: vec![Effect::add_mana(Mana::parse("GG"))],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn soulbright_seeker() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, behold an Elemental or pay {2}. (To behold an Elemental, choose an Elemental you control or reveal an Elemental card from your hand.)\n{R}: Target creature you control gains trample until end of turn. If this is the third time this ability has resolved this turn, add {R}{R}{R}{R}.";
    CardDefinition {
        key: "ecl.soulbright_seeker",
        scryfall_id: "895ac890-608a-47de-8bc8-9337fd2064e8",
        printed: PrintedCharacteristics {
            name: "Soulbright Seeker".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elemental".into(), "Sorcerer".into()],
            power: Some(2),
            toughness: Some(1),
            additional_costs: vec![behold_or_pay_two("Elemental")],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{R}"),
                effects: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(TargetSpec::creature_you_control()),
                    effects: vec![
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(TargetSpec::creature_you_control()),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                        ),
                        Effect::OnNthResolutionThisTurn {
                            n: 3,
                            effect: Box::new(Effect::AddMana {
                                mana: Mana::parse("R"),
                                amount: EffectValue::Fixed(4),
                                until_end_of_combat: false,
                            }),
                        },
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

/// A Shapeshifter creature with changeling and the given extra printed parts.
fn changeling_creature(
    (key, id, name): (&'static str, &'static str, &str),
    cost: &str,
    (power, toughness): (i32, i32),
    extra_keywords: &[Keyword],
    abilities: Vec<Ability>,
    text: &str,
) -> CardDefinition {
    let mut keywords = vec![Keyword::Changeling];
    keywords.extend_from_slice(extra_keywords);
    CardDefinition {
        key,
        scryfall_id: id.into(),
        printed: PrintedCharacteristics {
            name: name.into(),
            mana_cost: Some(ManaCost::parse(cost)),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Shapeshifter".into()],
            power: Some(power),
            toughness: Some(toughness),
            keywords: Keywords::of(&keywords),
            abilities,
            text_box: format!("Changeling (This card is every creature type.){text}").into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn changeling_wayfinder() -> CardDefinition {
    changeling_creature(
        ("ecl.changeling_wayfinder", "6c6061aa-a4da-4115-85b6-d0aa22f2386c", "Changeling Wayfinder"),
        "{3}",
        (1, 2),
        &[],
        vec![Ability::enters(vec![Effect::OptionalPayment {
            cost: PaymentCost::Mana(ManaCost::default()),
            if_paid: vec![Effect::search_library(
                CardPredicate::basic_land(),
                1.into(),
                vec![Effect::return_to_hand(ObjectSelector::Selected)],
            )],
            if_declined: vec![],
        }])],
        "\nWhen this creature enters, you may search your library for a basic land card, reveal it, put it into your hand, then shuffle.",
    )
}

fn chitinous_graspling() -> CardDefinition {
    changeling_creature(
        (
            "ecl.chitinous_graspling",
            "a9767360-d536-4902-9d2d-1f3474ce89d6",
            "Chitinous Graspling",
        ),
        "{3}{G/U}",
        (3, 4),
        &[Keyword::Reach],
        vec![],
        "\nReach",
    )
}

fn chomping_changeling() -> CardDefinition {
    let target = TargetSpec::permanent(CardPredicate {
        card_types_any: vec![CardType::Artifact, CardType::Enchantment],
        ..Default::default()
    });
    changeling_creature(
        (
            "ecl.chomping_changeling",
            "e187dcc6-19ad-4cf6-94b4-daf07f5144e5",
            "Chomping Changeling",
        ),
        "{2}{G}",
        (1, 2),
        &[],
        vec![Ability::enters(vec![Effect::TargetClause {
            requirement: TargetRequirement::up_to(1, target.clone()),
            effects: vec![Effect::destroy(ObjectSelector::Target(target))],
        }])],
        "\nWhen this creature enters, destroy up to one target artifact or enchantment.",
    )
}

fn feisty_spikeling() -> CardDefinition {
    let mut card = changeling_creature(
        (
            "ecl.feisty_spikeling",
            "f69f3a27-ecda-4d27-82fe-612ed57dbb28",
            "Feisty Spikeling",
        ),
        "{1}{R/W}",
        (2, 1),
        &[],
        vec![],
        "\nDuring your turn, this creature has first strike.",
    );
    card.printed.statics.push(StaticAbility::continuous(
        StaticScope::This,
        Some(Condition::YourTurn),
        vec![Modification::AddKeywords(Keywords::of(&[
            Keyword::FirstStrike,
        ]))],
    ));
    card
}

fn flock_impostor() -> CardDefinition {
    let target = TargetSpec::creature_you_control();
    changeling_creature(
        ("ecl.flock_impostor", "d32d0336-5140-41f9-bc67-f3d743b9231d", "Flock Impostor"),
        "{2}{W}",
        (2, 2),
        &[Keyword::Flash, Keyword::Flying],
        vec![Ability::enters(vec![Effect::TargetClause {
            requirement: TargetRequirement {
                another: true,
                ..TargetRequirement::up_to(1, target.clone())
            },
            effects: vec![Effect::return_to_hand(ObjectSelector::Target(target))],
        }])],
        "\nFlash\nFlying\nWhen this creature enters, return up to one other target creature you control to its owner's hand.",
    )
}

fn mischievous_sneakling() -> CardDefinition {
    changeling_creature(
        (
            "ecl.mischievous_sneakling",
            "3b66fa00-2fa6-4060-9e7f-8e3fde6deb73",
            "Mischievous Sneakling",
        ),
        "{1}{U/B}",
        (2, 2),
        &[Keyword::Flash],
        vec![],
        "\nFlash",
    )
}

fn rooftop_percher() -> CardDefinition {
    let cards = TargetSpec::graveyard_card(CardPredicate::default());
    changeling_creature(
        ("ecl.rooftop_percher", "2d89595c-1542-41fe-8d23-997522922698", "Rooftop Percher"),
        "{5}",
        (3, 3),
        &[Keyword::Flying],
        vec![Ability::enters(vec![
            Effect::TargetClause {
                requirement: TargetRequirement::up_to(2, cards.clone()),
                effects: vec![Effect::exile(ObjectSelector::Targets(cards))],
            },
            Effect::gain_life(3),
        ])],
        "\nFlying\nWhen this creature enters, exile up to two target cards from graveyards. You gain 3 life.",
    )
}

fn firdoch_core() -> CardDefinition {
    let animate = |modification| Effect::until_end_of_turn(ObjectSelector::This, modification);
    CardDefinition {
        key: "ecl.firdoch_core",
        scryfall_id: "8e45cd37-bf97-4742-978d-96f96ed653cd",
        printed: PrintedCharacteristics {
            name: "Firdoch Core".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Kindred, CardType::Artifact]),
            subtypes: vec!["Shapeshifter".into()],
            keywords: Keywords::of(&[Keyword::Changeling]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(["W", "U", "B", "R", "G"].map(Mana::parse))],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{4}"),
                    effects: vec![
                        animate(Modification::AddTypes(vec![CardType::Creature])),
                        animate(Modification::base_pt(Some(4), Some(4))),
                    ],
                    ..Default::default()
                },
            ],
            text_box: "Changeling (This card is every creature type.)\n{T}: Add one mana of any color.\n{4}: This artifact becomes a 4/4 artifact creature until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn clachan_festival() -> CardDefinition {
    CardDefinition {
        key: "ecl.clachan_festival",
        scryfall_id: "324b5234-ffbf-4801-a475-8f693679ae2f",
        printed: PrintedCharacteristics {
            name: "Clachan Festival".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Kindred, CardType::Enchantment]),
            subtypes: vec!["Kithkin".into()],
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.kithkin_1_1_gw",
                2,
            )])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}{W}"),
                effects: vec![Effect::create_tokens("token.kithkin_1_1_gw", 1)],
                ..Default::default()
            }],
            text_box: "When this enchantment enters, create two 1/1 green and white Kithkin creature tokens.\n{4}{W}: Create a 1/1 green and white Kithkin creature token.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn morcants_eyes() -> CardDefinition {
    CardDefinition {
        key: "ecl.morcants_eyes",
        scryfall_id: "a730b254-ff7c-4f89-a559-b44ad7fd6c6c",
        printed: PrintedCharacteristics {
            name: "Morcant's Eyes".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Kindred, CardType::Enchantment]),
            subtypes: vec!["Elf".into()],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                program: vec![Effect::surveil(1)].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{4}{G}{G}"),
                costs: vec![PaymentCost::source(How::Sacrificed)],
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::create_tokens(
                    "token.elf_2_2_bg",
                    ObjectSelector::graveyard(Actor::You, CardPredicate::subtype("Elf")).count(),
                )],
                ..Default::default()
            }],
            text_box: "At the beginning of your upkeep, surveil 1. (Look at the top card of your library. You may put it into your graveyard.)\n{4}{G}{G}, Sacrifice this enchantment: Create X 2/2 black and green Elf creature tokens, where X is the number of Elf cards in your graveyard. Activate only as a sorcery.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Vivid: the number of colors among permanents you control.
fn vivid() -> EffectValue {
    ObjectSelector::each_you_control(CardPredicate::default())
        .property(ObjectProperty::Colors, Aggregate::Distinct)
}

fn vivid_creature(
    (key, id, name): (&'static str, &'static str, &str),
    cost: &str,
    subtypes: &[&str],
    (power, toughness): (Option<i32>, i32),
    keywords: &[Keyword],
    body: PrintedCharacteristics,
    text_box: &str,
) -> CardDefinition {
    CardDefinition {
        key,
        scryfall_id: id.into(),
        printed: PrintedCharacteristics {
            name: name.into(),
            mana_cost: Some(ManaCost::parse(cost)),
            types: CardTypes::new([CardType::Creature]),
            subtypes: subtypes.iter().map(|s| (*s).into()).collect(),
            power,
            toughness: Some(toughness),
            keywords: Keywords::of(keywords),
            text_box: text_box.into(),
            ..body
        },
        ..Default::default()
    }
}

fn vivid_enters(effects: Vec<Effect>) -> PrintedCharacteristics {
    PrintedCharacteristics {
        abilities: vec![Ability::enters(effects)],
        ..Default::default()
    }
}

fn explosive_prodigy() -> CardDefinition {
    let spec = TargetSpec::creature_opponent_controls();
    vivid_creature(
        ("ecl.explosive_prodigy", "5515ea5e-ce28-4938-a31e-5e48522a5f93", "Explosive Prodigy"),
        "{1}{R}",
        &["Elemental", "Sorcerer"],
        (Some(1), 1),
        &[],
        vivid_enters(vec![Effect::TargetClause {
            requirement: TargetRequirement::one(spec.clone()),
            effects: vec![Effect::deal_damage(vivid(), ObjectSelector::Target(spec))],
        }]),
        "Vivid — When this creature enters, it deals X damage to target creature an opponent controls, where X is the number of colors among permanents you control.",
    )
}

fn glister_bairn() -> CardDefinition {
    vivid_creature(
        ("ecl.glister_bairn", "dcccdd98-a1ba-41f4-a9ae-84d263da0af9", "Glister Bairn"),
        "{2}{G/U}{G/U}{G/U}",
        &["Ouphe"],
        (Some(1), 4),
        &[],
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Combat, Actor::You),
                intervening_if: None,
                program: vec![Effect::another_target(
                    TargetSpec::creature_you_control(),
                    |spec| {
                        vec![Effect::until_end_of_turn(
                            ObjectSelector::Target(spec),
                            Modification::ModifyPt {
                                power: vivid(),
                                toughness: vivid(),
                            },
                        )]
                    },
                )]
                .into(),
            }],
            ..Default::default()
        },
        "Vivid — At the beginning of combat on your turn, another target creature you control gets +X/+X until end of turn, where X is the number of colors among permanents you control.",
    )
}

fn kithkeeper() -> CardDefinition {
    vivid_creature(
        ("ecl.kithkeeper", "ef29eff7-72be-46e6-9275-0f0a44d29233", "Kithkeeper"),
        "{6}{W}",
        &["Elemental"],
        (Some(3), 3),
        &[],
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.kithkin_1_1_gw",
                vivid(),
            )])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::tap(CardPredicate::creature(), 3)],
                effects: vec![
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::pump(3, 0),
                    ),
                    Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                    ),
                ],
                ..Default::default()
            }],
            ..Default::default()
        },
        "Vivid — When this creature enters, create X 1/1 green and white Kithkin creature tokens, where X is the number of colors among permanents you control.\nTap three untapped creatures you control: This creature gets +3/+0 and gains flying until end of turn.",
    )
}

fn luminollusk() -> CardDefinition {
    vivid_creature(
        ("ecl.luminollusk", "3d591e66-4bf9-47e7-bcef-57769ec3edc6", "Luminollusk"),
        "{3}{G}",
        &["Elemental"],
        (Some(2), 4),
        &[Keyword::Deathtouch],
        vivid_enters(vec![Effect::gain_life(vivid())]),
        "Deathtouch\nVivid — When this creature enters, you gain life equal to the number of colors among permanents you control.",
    )
}

fn prismabasher() -> CardDefinition {
    let spec = TargetSpec::creature_you_control();
    vivid_creature(
        ("ecl.prismabasher", "65c057a7-70af-4464-bd8d-1e7e158d1ae7", "Prismabasher"),
        "{4}{G}{G}",
        &["Elemental"],
        (Some(6), 6),
        &[Keyword::Trample],
        vivid_enters(vec![Effect::TargetClause {
            requirement: TargetRequirement {
                min: 0,
                max: 5,
                max_value: Some(Box::new(vivid())),
                ..TargetRequirement::one(spec.clone())
            },
            effects: vec![Effect::until_end_of_turn(
                ObjectSelector::Targets(spec),
                Modification::ModifyPt {
                    power: vivid(),
                    toughness: vivid(),
                },
            )],
        }]),
        "Trample\nVivid — When this creature enters, up to X target creatures you control get +X/+X until end of turn, where X is the number of colors among permanents you control.",
    )
}

fn prismatic_undercurrents() -> CardDefinition {
    CardDefinition {
        key: "ecl.prismatic_undercurrents",
        scryfall_id: "bb7490f2-1425-495f-b7d4-2f1e0df7490e".into(),
        printed: PrintedCharacteristics {
            name: "Prismatic Undercurrents".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::enters(vec![Effect::search_library(
                CardPredicate::basic_land(),
                vivid(),
                vec![Effect::return_to_hand(ObjectSelector::Selected)],
            )])],
            statics: vec![StaticAbility::controller_has(
                Modification::AdditionalLandPlay,
            )],
            text_box: "Vivid — When this enchantment enters, search your library for up to X basic land cards, where X is the number of colors among permanents you control. Reveal those cards, put them into your hand, then shuffle.\nYou may play an additional land on each of your turns.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn rime_chill() -> CardDefinition {
    let spec = TargetSpec::creature();
    CardDefinition {
        key: "ecl.rime_chill",
        scryfall_id: "a9a425f4-2103-4f96-88a0-91fe554037d7".into(),
        printed: PrintedCharacteristics {
            name: "Rime Chill".into(),
            mana_cost: Some(ManaCost::parse("{6}{U}")),
            types: CardTypes::new([CardType::Instant]),
            statics: vec![managym_state::cost_modification::CostModification::reduce(
                managym_state::cost_modification::CostSubject::This,
                vivid(),
            )
            .into()],
            spell_effects: vec![
                Effect::TargetClause {
                    requirement: TargetRequirement::up_to(2, spec.clone()),
                    effects: vec![
                        Effect::tap(ObjectSelector::Targets(spec.clone())),
                        Effect::put_counters(
                            ObjectSelector::Targets(spec),
                            CounterKind::Stun,
                            1,
                        ),
                    ],
                },
                Effect::draw_cards(EffectValue::Fixed(1)),
            ],
            text_box: "Vivid — This spell costs {1} less to cast for each color among permanents you control.\nTap up to two target creatures. Put a stun counter on each of them. (If a permanent with a stun counter would become untapped, remove one from it instead.)\nDraw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn shimmercreep() -> CardDefinition {
    vivid_creature(
        ("ecl.shimmercreep", "f7c02899-5f0f-4b38-bbbc-fbc8c46419a6", "Shimmercreep"),
        "{4}{B}",
        &["Elemental"],
        (Some(3), 5),
        &[Keyword::Menace],
        vivid_enters(vec![
            Effect::LoseLife {
                player: PlayerSelector::EachOpponent,
                amount: vivid(),
            },
            Effect::gain_life(vivid()),
        ]),
        "Menace (This creature can't be blocked except by two or more creatures.)\nVivid — When this creature enters, each opponent loses X life and you gain X life, where X is the number of colors among permanents you control.",
    )
}

fn shinestriker() -> CardDefinition {
    vivid_creature(
        ("ecl.shinestriker", "214e78f9-5364-49ab-b17e-0c76549c583e", "Shinestriker"),
        "{4}{U}{U}",
        &["Elemental"],
        (Some(3), 3),
        &[Keyword::Flying],
        vivid_enters(vec![Effect::draw_cards(vivid())]),
        "Flying\nVivid — When this creature enters, draw cards equal to the number of colors among permanents you control.",
    )
}

fn squawkroaster() -> CardDefinition {
    vivid_creature(
        ("ecl.squawkroaster", "4112f960-70af-4e2d-bcd4-9e9cf7aac4fb", "Squawkroaster"),
        "{3}{R}",
        &["Elemental"],
        (None, 4),
        &[Keyword::DoubleStrike],
        PrintedCharacteristics {
            statics: vec![StaticAbility::cda(vec![Modification::SetBasePt {
                power: Some(vivid()),
                toughness: None,
            }])],
            ..Default::default()
        },
        "Double strike\nVivid — Squawkroaster's power is equal to the number of colors among permanents you control.",
    )
}

fn wildvine_pummeler() -> CardDefinition {
    vivid_creature(
        ("ecl.wildvine_pummeler", "11bad5c7-fe9a-4d89-a531-8d4f03d5a0e4", "Wildvine Pummeler"),
        "{6}{G}",
        &["Giant", "Berserker"],
        (Some(6), 5),
        &[Keyword::Reach, Keyword::Trample],
        PrintedCharacteristics {
            statics: vec![managym_state::cost_modification::CostModification::reduce(
                managym_state::cost_modification::CostSubject::This,
                vivid(),
            )
            .into()],
            ..Default::default()
        },
        "Vivid — This spell costs {1} less to cast for each color among permanents you control.\nReach, trample",
    )
}

fn bitterbloom_bearer() -> CardDefinition {
    CardDefinition {
        key: "ecl.bitterbloom_bearer",
        scryfall_id: "7127164d-f2a3-4d79-b6db-93507ff5ab47",
        printed: PrintedCharacteristics {
            name: "Bitterbloom Bearer".into(),
            mana_cost: Some(ManaCost::parse("{B}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Faerie".into(), "Rogue".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flash, Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                program: vec![
                    Effect::LoseLife {
                        player: PlayerSelector::You,
                        amount: 1.into(),
                    },
                    Effect::create_tokens("token.faerie_1_1_ub_flying", 1),
                ]
                .into(),
            }],
            text_box: "Flash\nFlying\nAt the beginning of your upkeep, you lose 1 life and create a 1/1 blue and black Faerie creature token with flying.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dawns_light_archer() -> CardDefinition {
    CardDefinition {
        key: "ecl.dawns_light_archer",
        scryfall_id: "76e80656-6bcb-4d99-8bd2-ca5f75f40daf",
        printed: PrintedCharacteristics {
            name: "Dawn's Light Archer".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Archer".into()],
            power: Some(4),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flash, Keyword::Reach]),
            text_box: "Flash\nReach".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn thoughtweft_lieutenant() -> CardDefinition {
    let target = TargetSpec::creature_you_control();
    CardDefinition {
        key: "ecl.thoughtweft_lieutenant",
        scryfall_id: "2c54ec67-9317-455e-a045-fa4ed9cb676f",
        printed: PrintedCharacteristics {
            name: "Thoughtweft Lieutenant".into(),
            mana_cost: Some(ManaCost::parse("{G}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Kithkin".into(), "Soldier".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::subtype("Kithkin")),
                vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(target.clone()),
                    effects: vec![
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(target.clone()),
                            Modification::pump(1, 1),
                        ),
                        Effect::until_end_of_turn(
                            ObjectSelector::Target(target),
                            Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                        ),
                    ],
                }],
            )],
            text_box: "Whenever this creature or another Kithkin you control enters, target creature you control gets +1/+1 and gains trample until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// An Elemental Incarnation: two colored ETB triggers that each need two mana
/// of one color spent to cast it (CR 603.4), plus evoke (CR 702.74a).
struct Incarnation {
    key: &'static str,
    scryfall_id: &'static str,
    name: &'static str,
    cost: &'static str,
    evoke: &'static str,
    power: i32,
    toughness: i32,
    first: (managym_state::mana::Color, Vec<Effect>),
    second: (managym_state::mana::Color, Vec<Effect>),
    text_box: &'static str,
}

impl Incarnation {
    fn build(self) -> CardDefinition {
        let trigger =
            |(color, effects): (managym_state::mana::Color, Vec<Effect>)| Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: managym_state::ability::Per::Object,
                },
                intervening_if: Some(Condition::at_least(
                    EffectValue::ManaSpentToCast { color: Some(color) },
                    2,
                )),
                program: effects.into(),
            };
        CardDefinition {
            key: self.key,
            scryfall_id: self.scryfall_id,
            printed: PrintedCharacteristics {
                name: self.name.into(),
                mana_cost: Some(ManaCost::parse(self.cost)),
                types: CardTypes::new([CardType::Creature]),
                subtypes: vec!["Elemental".into(), "Incarnation".into()],
                power: Some(self.power),
                toughness: Some(self.toughness),
                alternative_costs: vec![AlternativeCost::Evoke(ManaCost::parse(self.evoke))],
                abilities: vec![trigger(self.first), trigger(self.second), Ability::evoke()],
                text_box: self.text_box.into(),
                ..Default::default()
            },
            ..Default::default()
        }
    }
}

fn targeted(
    spec: TargetSpec,
    min: usize,
    effects: impl FnOnce(ObjectSelector) -> Vec<Effect>,
) -> Effect {
    let requirement = if min == 0 {
        TargetRequirement::up_to(1, spec.clone())
    } else {
        TargetRequirement::one(spec.clone())
    };
    Effect::TargetClause {
        requirement,
        effects: effects(ObjectSelector::Target(spec)),
    }
}

fn catharsis() -> CardDefinition {
    use managym_state::mana::Color;
    let creatures = ObjectSelector::each_you_control(CardPredicate::creature());
    Incarnation {
        key: "ecl.catharsis",
        scryfall_id: "affb4500-2704-49fc-bbb4-02ed4bfb3b76",
        name: "Catharsis",
        cost: "{4}{R/W}{R/W}",
        evoke: "{R/W}{R/W}",
        power: 3,
        toughness: 4,
        first: (Color::White, vec![Effect::create_tokens("token.kithkin_1_1_gw", 2)]),
        second: (
            Color::Red,
            vec![
                Effect::until_end_of_turn(creatures.clone(), Modification::pump(1, 1)),
                Effect::until_end_of_turn(
                    creatures,
                    Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
                ),
            ],
        ),
        text_box: "When this creature enters, if {W}{W} was spent to cast it, create two 1/1 green and white Kithkin creature tokens.\nWhen this creature enters, if {R}{R} was spent to cast it, creatures you control get +1/+1 and gain haste until end of turn.\nEvoke {R/W}{R/W} (You may cast this spell for its evoke cost. If you do, it's sacrificed when it enters.)",
    }
    .build()
}

fn deceit() -> CardDefinition {
    use managym_state::mana::Color;
    Incarnation {
        key: "ecl.deceit",
        scryfall_id: "bd82c9e4-9871-4e6d-b691-ee00b4b9a3c6",
        name: "Deceit",
        cost: "{4}{U/B}{U/B}",
        evoke: "{U/B}{U/B}",
        power: 5,
        toughness: 5,
        first: (
            Color::Blue,
            vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    another: true,
                    ..TargetRequirement::up_to(
                        1,
                        TargetSpec::permanent(CardPredicate::nonland()),
                    )
                },
                effects: vec![Effect::return_to_hand(ObjectSelector::Target(
                    TargetSpec::permanent(CardPredicate::nonland()),
                ))],
            }],
        ),
        second: (
            Color::Black,
            vec![Effect::RevealHandDiscardChosen {
                player: PlayerSelector::Target(Box::new(TargetSpec::opponent())),
                predicate: CardPredicate::nonland(),
                optional: false,
            }],
        ),
        text_box: "When this creature enters, if {U}{U} was spent to cast it, return up to one other target nonland permanent to its owner's hand.\nWhen this creature enters, if {B}{B} was spent to cast it, target opponent reveals their hand. You choose a nonland card from it. That player discards that card.\nEvoke {U/B}{U/B}",
    }
    .build()
}

fn emptiness() -> CardDefinition {
    use managym_state::mana::Color;
    let fallen = TargetSpec::graveyard_card_you_own(CardPredicate {
        max_mana_value: Some(3),
        ..CardPredicate::creature()
    });
    Incarnation {
        key: "ecl.emptiness",
        scryfall_id: "c6409eca-bef6-4f3a-8bbb-d69ec5dbfc13",
        name: "Emptiness",
        cost: "{4}{W/B}{W/B}",
        evoke: "{W/B}{W/B}",
        power: 3,
        toughness: 5,
        first: (
            Color::White,
            vec![targeted(fallen, 1, |card| vec![Effect::put_onto_battlefield(card, false)])],
        ),
        second: (
            Color::Black,
            vec![targeted(TargetSpec::creature(), 0, |creature| {
                vec![Effect::put_counters(creature, CounterKind::MinusOneMinusOne, 3)]
            })],
        ),
        text_box: "When this creature enters, if {W}{W} was spent to cast it, return target creature card with mana value 3 or less from your graveyard to the battlefield.\nWhen this creature enters, if {B}{B} was spent to cast it, put three -1/-1 counters on up to one target creature.\nEvoke {W/B}{W/B}",
    }
    .build()
}

fn vibrance() -> CardDefinition {
    use managym_state::mana::Color;
    Incarnation {
        key: "ecl.vibrance",
        scryfall_id: "b9f71c3b-0840-475f-9c17-fdacbc7f3213",
        name: "Vibrance",
        cost: "{3}{R/G}{R/G}",
        evoke: "{R/G}{R/G}",
        power: 4,
        toughness: 4,
        first: (
            Color::Red,
            vec![targeted(TargetSpec::any_target(), 1, |target| {
                vec![Effect::deal_damage(3, target)]
            })],
        ),
        second: (
            Color::Green,
            vec![
                Effect::search_library(
                    CardPredicate::land(),
                    1.into(),
                    vec![Effect::return_to_hand(ObjectSelector::Selected)],
                ),
                Effect::gain_life(2),
            ],
        ),
        text_box: "When this creature enters, if {R}{R} was spent to cast it, this creature deals 3 damage to any target.\nWhen this creature enters, if {G}{G} was spent to cast it, search your library for a land card, reveal it, put it into your hand, then shuffle. You gain 2 life.\nEvoke {R/G}{R/G}",
    }
    .build()
}

fn wistfulness() -> CardDefinition {
    use managym_state::mana::Color;
    let relic = TargetSpec::permanent_opponent_controls(CardPredicate {
        card_types_any: vec![CardType::Artifact, CardType::Enchantment],
        ..CardPredicate::default()
    });
    Incarnation {
        key: "ecl.wistfulness",
        scryfall_id: "db9aa986-ac2a-44bb-a88b-04c5d0d502b2",
        name: "Wistfulness",
        cost: "{3}{G/U}{G/U}",
        evoke: "{G/U}{G/U}",
        power: 6,
        toughness: 5,
        first: (
            Color::Green,
            vec![targeted(relic, 1, |target| vec![Effect::exile(target)])],
        ),
        second: (
            Color::Blue,
            vec![Effect::draw_cards(2.into()), Effect::discard()],
        ),
        text_box: "When this creature enters, if {G}{G} was spent to cast it, exile target artifact or enchantment an opponent controls.\nWhen this creature enters, if {U}{U} was spent to cast it, draw two cards, then discard a card.\nEvoke {G/U}{G/U} (You may cast this spell for its evoke cost. If you do, it's sacrificed when it enters.)",
    }
    .build()
}

// ---------------------------------------------------------------------------
// Shrunken creatures: enter with -1/-1 counters and spend counters for effects.

/// "This creature enters with N -1/-1 counters on it."
fn enters_with_minus_counters(count: i32) -> ReplacementEffect {
    ReplacementEffect::EntersWithCounters {
        on: EntryScope::This,
        kind: CounterKind::MinusOneMinusOne,
        count: count.into(),
        condition: None,
    }
}

/// "Remove N counters from this creature" as a cost (any kind).
fn remove_own_counters(count: u16) -> PaymentCost {
    PaymentCost::RemoveCounters {
        from: ObjectSelector::This,
        kind: None,
        count,
    }
}

/// "while this creature has a -1/-1 counter on it".
fn has_minus_counter() -> Condition {
    Condition::at_least(
        ObjectSelector::This.property(
            ObjectProperty::Counters(CounterKind::MinusOneMinusOne),
            Aggregate::Sum,
        ),
        1,
    )
}

/// "Remove a -1/-1 counter from this creature."
fn remove_minus_counter() -> Effect {
    Effect::remove_counter(ObjectSelector::This, CounterKind::MinusOneMinusOne)
}

/// A creature card with one printed body and its Oracle text.
fn lorwyn_creature(
    (key, scryfall_id, name): (&'static str, &'static str, &str),
    mana_cost: &str,
    subtypes: &[&str],
    (power, toughness): (i32, i32),
    mut printed: PrintedCharacteristics,
    text_box: &str,
) -> CardDefinition {
    printed.name = name.into();
    printed.mana_cost = Some(ManaCost::parse(mana_cost));
    printed.types = CardTypes::new([CardType::Creature]);
    printed.subtypes = subtypes.iter().map(|subtype| (*subtype).into()).collect();
    printed.power = Some(power);
    printed.toughness = Some(toughness);
    printed.text_box = text_box.into();
    CardDefinition {
        key,
        scryfall_id,
        printed,
        ..Default::default()
    }
}

/// A shrunken creature with an activated ability that spends counters.
fn counter_spender(
    id: (&'static str, &'static str, &str),
    mana_cost: &str,
    subtypes: &[&str],
    stats: (i32, i32),
    minus_counters: i32,
    keywords: &[Keyword],
    abilities: Vec<ActivatedAbilityDefinition>,
    text_box: &str,
) -> CardDefinition {
    lorwyn_creature(
        id,
        mana_cost,
        subtypes,
        stats,
        PrintedCharacteristics {
            keywords: Keywords::of(keywords),
            replacement_effects: vec![enters_with_minus_counters(minus_counters)],
            activated_abilities: abilities,
            ..Default::default()
        },
        text_box,
    )
}

/// "{cost}, Remove N counters from this creature: [effects]" (sorcery speed
/// when `sorcery`).
fn spend_counters(
    mana_cost: &str,
    counters: u16,
    sorcery: bool,
    effects: Vec<Effect>,
) -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse(mana_cost),
        costs: vec![remove_own_counters(counters)],
        restrictions: if sorcery {
            ActivationRestrictions::sorcery()
        } else {
            ActivationRestrictions::default()
        },
        effects,
        ..Default::default()
    }
}

/// "Whenever another creature you control enters while this creature has a
/// -1/-1 counter on it, remove a -1/-1 counter from this creature."
fn unburden_on_ally_entry() -> Ability {
    Ability::Triggered {
        condition: TriggerCondition::EntersTheBattlefield {
            subject: TriggerSubject::another_you_control(CardPredicate::creature()),
            per: managym_state::ability::Per::Object,
        },
        intervening_if: Some(has_minus_counter()),
        program: vec![remove_minus_counter()].into(),
    }
}

fn abigale_eloquent_first_year() -> CardDefinition {
    let target = || ObjectSelector::Targets(TargetSpec::creature());
    let mut card = lorwyn_creature(
        (
            "ecl.abigale_eloquent_first_year",
            "bf708169-a307-494b-b8d8-baae53b2e2f2",
            "Abigale, Eloquent First-Year",
        ),
        "{W/B}{W/B}",
        &["Bird", "Bard"],
        (1, 1),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying, Keyword::FirstStrike, Keyword::Lifelink]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    another: true,
                    ..TargetRequirement::up_to(1, TargetSpec::creature())
                },
                effects: vec![
                    Effect::indefinitely(target(), Modification::LoseAllAbilities),
                    Effect::put_counters(target(), CounterKind::Flying, 1),
                    Effect::put_counters(target(), CounterKind::FirstStrike, 1),
                    Effect::put_counters(target(), CounterKind::Lifelink, 1),
                ],
            }])],
            ..Default::default()
        },
        "Flying, first strike, lifelink\nWhen Abigale enters, up to one other target creature loses all abilities. Put a flying counter, a first strike counter, and a lifelink counter on that creature.",
    );
    card.printed.supertypes = vec!["Legendary".into()];
    card
}

fn barbed_bloodletter() -> CardDefinition {
    let target = || TargetSpec::creature_you_control();
    CardDefinition {
        key: "ecl.barbed_bloodletter",
        scryfall_id: "8ff1a13c-e338-42e9-8eb3-b303fabd67de",
        printed: PrintedCharacteristics {
            name: "Barbed Bloodletter".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::enters(vec![
                Effect::attach(ObjectSelector::Target(target())),
                Effect::until_end_of_turn(
                    ObjectSelector::Target(target()),
                    Modification::AddKeywords(Keywords::of(&[Keyword::Wither])),
                ),
            ])],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::pump(1, 2)],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))],
            text_box: "Flash\nWhen this Equipment enters, attach it to target creature you control. That creature gains wither until end of turn. (It deals damage to creatures in the form of -1/-1 counters.)\nEquipped creature gets +1/+2.\nEquip {2}".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn brambleback_brute() -> CardDefinition {
    counter_spender(
        ("ecl.brambleback_brute", "5ebb8365-c6e1-46e8-a242-6aa27b21e68a", "Brambleback Brute"),
        "{2}{R}",
        &["Giant", "Warrior"],
        (4, 5),
        2,
        &[],
        vec![spend_counters(
            "{1}{R}",
            1,
            true,
            vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                Modification::Restriction(Restriction::CantBlock),
            )],
        )],
        "This creature enters with two -1/-1 counters on it.\n{1}{R}, Remove a counter from this creature: Target creature can't block this turn. Activate only as a sorcery.",
    )
}

fn bristlebane_battler() -> CardDefinition {
    lorwyn_creature(
        ("ecl.bristlebane_battler", "c857fa32-1b5d-4139-8809-b4d0df44b472", "Bristlebane Battler"),
        "{1}{G}",
        &["Kithkin", "Soldier"],
        (6, 6),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Trample]),
            statics: vec![StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse("{2}")))],
            replacement_effects: vec![enters_with_minus_counters(5)],
            abilities: vec![unburden_on_ally_entry()],
            ..Default::default()
        },
        "Trample, ward {2}\nThis creature enters with five -1/-1 counters on it.\nWhenever another creature you control enters while this creature has a -1/-1 counter on it, remove a -1/-1 counter from this creature.",
    )
}

fn burdened_stoneback() -> CardDefinition {
    counter_spender(
        ("ecl.burdened_stoneback", "3278b8d0-3d2b-4d3d-bbf1-fd9b714b53ed", "Burdened Stoneback"),
        "{1}{W}",
        &["Giant", "Warrior"],
        (4, 4),
        2,
        &[],
        vec![spend_counters(
            "{1}{W}",
            1,
            true,
            vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
            )],
        )],
        "This creature enters with two -1/-1 counters on it.\n{1}{W}, Remove a counter from this creature: Target creature gains indestructible until end of turn. Activate only as a sorcery. (Damage and effects that say \"destroy\" don't destroy it. If its toughness is 0 or less, it still dies.)",
    )
}

fn creakwood_safewright() -> CardDefinition {
    lorwyn_creature(
        ("ecl.creakwood_safewright", "3bcc24cf-776a-4182-bf77-a611ad90b28f", "Creakwood Safewright"),
        "{1}{B}",
        &["Elf", "Warrior"],
        (5, 5),
        PrintedCharacteristics {
            replacement_effects: vec![enters_with_minus_counters(3)],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: Some(Condition::AllOf(vec![
                    Condition::at_least(
                        ObjectSelector::graveyard(Actor::You, CardPredicate::subtype("Elf")).count(),
                        1,
                    ),
                    has_minus_counter(),
                ])),
                program: vec![remove_minus_counter()].into(),
            }],
            ..Default::default()
        },
        "This creature enters with three -1/-1 counters on it.\nAt the beginning of your end step, if there is an Elf card in your graveyard and this creature has a -1/-1 counter on it, remove a -1/-1 counter from this creature.",
    )
}

fn encumbered_reejerey() -> CardDefinition {
    lorwyn_creature(
        ("ecl.encumbered_reejerey", "15ff6797-f59c-4333-98ea-5711150fd5b8", "Encumbered Reejerey"),
        "{1}{W}",
        &["Merfolk", "Soldier"],
        (5, 4),
        PrintedCharacteristics {
            replacement_effects: vec![enters_with_minus_counters(3)],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::BecomesTapped {
                    subject: TriggerSubject::This,
                    toward: None,
                    per: managym_state::ability::Per::Object,
                    first_this_turn: false,
                },
                intervening_if: Some(has_minus_counter()),
                program: vec![remove_minus_counter()].into(),
            }],
            ..Default::default()
        },
        "This creature enters with three -1/-1 counters on it.\nWhenever this creature becomes tapped while it has a -1/-1 counter on it, remove a -1/-1 counter from it.",
    )
}

fn flitterwing_nuisance() -> CardDefinition {
    // "Whenever a creature you control deals combat damage to a player or
    // planeswalker this turn": one watcher per kind of recipient.
    let watch = |to: DamageRecipientFilter| Effect::CreateDelayedTrigger {
        intervening_if: None,
        x: None,
        event: DelayedEvent::Whenever(Box::new(TriggerCondition::DealsDamage {
            kind: DamageKind::Combat,
            source: TriggerSubject::you_control(CardPredicate::creature()),
            to,
            per: managym_state::ability::Per::Object,
            min_amount: None,
        })),
        frequency: DelayedFrequency::EachMatch,
        expiry: DelayedExpiry::ThisTurn,
        remember: None,
        program: vec![Effect::draw_cards(1.into())].into(),
    };
    counter_spender(
        ("ecl.flitterwing_nuisance", "ad0f6536-5295-4835-8883-35d711dfe6de", "Flitterwing Nuisance"),
        "{U}",
        &["Faerie", "Rogue"],
        (2, 2),
        1,
        &[Keyword::Flying],
        vec![spend_counters(
            "{2}{U}",
            1,
            false,
            vec![
                watch(DamageRecipientFilter::Player(Actor::AnyPlayer)),
                watch(DamageRecipientFilter::Permanent(Box::new(TriggerSubject::any(
                    CardPredicate::card_type(CardType::Planeswalker),
                )))),
            ],
        )],
        "Flying\nThis creature enters with a -1/-1 counter on it.\n{2}{U}, Remove a counter from this creature: Whenever a creature you control deals combat damage to a player or planeswalker this turn, draw a card.",
    )
}

fn glen_elendra_guardian() -> CardDefinition {
    let spell = || TargetSpec::spell_matching(CardPredicate::noncreature());
    counter_spender(
        ("ecl.glen_elendra_guardian", "388d2e4a-0aa5-4b82-a86c-4777ca60161c", "Glen Elendra Guardian"),
        "{2}{U}",
        &["Faerie", "Wizard"],
        (3, 4),
        1,
        &[Keyword::Flash, Keyword::Flying],
        vec![spend_counters(
            "{1}{U}",
            1,
            false,
            vec![
                Effect::Counter {
                    what: ObjectSelector::Target(spell()),
                    exile_if: None,
                },
                Effect::ForPlayer {
                    player: PlayerSelector::TargetController,
                    effects: vec![Effect::draw_cards(1.into())],
                },
            ],
        )],
        "Flash\nFlying\nThis creature enters with a -1/-1 counter on it.\n{1}{U}, Remove a counter from this creature: Counter target noncreature spell. Its controller draws a card.",
    )
}

fn gnarlbark_elm() -> CardDefinition {
    counter_spender(
        ("ecl.gnarlbark_elm", "1e9d65b6-22ff-49f2-8b2a-aeaef91088d3", "Gnarlbark Elm"),
        "{2}{B}",
        &["Treefolk", "Warlock"],
        (3, 4),
        2,
        &[],
        vec![spend_counters(
            "{2}{B}",
            2,
            true,
            vec![Effect::until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                Modification::pump(-2, -2),
            )],
        )],
        "This creature enters with two -1/-1 counters on it.\n{2}{B}, Remove two counters from this creature: Target creature gets -2/-2 until end of turn. Activate only as a sorcery.",
    )
}

fn heirloom_auntie() -> CardDefinition {
    lorwyn_creature(
        ("ecl.heirloom_auntie", "cac251b2-d2cc-45b6-9ca8-678e0eab56ea", "Heirloom Auntie"),
        "{2}{B}",
        &["Goblin", "Warlock"],
        (4, 4),
        PrintedCharacteristics {
            replacement_effects: vec![enters_with_minus_counters(2)],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::another_you_control(
                    CardPredicate::creature(),
                )),
                intervening_if: None,
                program: vec![Effect::surveil(1), remove_minus_counter()].into(),
            }],
            ..Default::default()
        },
        "This creature enters with two -1/-1 counters on it.\nWhenever another creature you control dies, surveil 1, then remove a -1/-1 counter from this creature. (To surveil 1, look at the top card of your library. You may put it into your graveyard.)",
    )
}

fn hovel_hurler() -> CardDefinition {
    let other = || TargetSpec::creature_you_control();
    counter_spender(
        ("ecl.hovel_hurler", "adc6a4c5-4e92-43ee-8d0c-204042965eb7", "Hovel Hurler"),
        "{3}{R/W}{R/W}",
        &["Giant", "Warrior"],
        (6, 7),
        2,
        &[],
        vec![spend_counters(
            "{R/W}{R/W}",
            1,
            true,
            vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    another: true,
                    ..TargetRequirement::one(other())
                },
                effects: vec![
                    Effect::until_end_of_turn(
                        ObjectSelector::Target(other()),
                        Modification::pump(1, 0),
                    ),
                    Effect::until_end_of_turn(
                        ObjectSelector::Target(other()),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
                    ),
                ],
            }],
        )],
        "This creature enters with two -1/-1 counters on it.\n{R/W}{R/W}, Remove a counter from this creature: Another target creature you control gets +1/+0 and gains flying until end of turn. Activate only as a sorcery.",
    )
}

fn loch_mare() -> CardDefinition {
    let target = || ObjectSelector::Target(TargetSpec::creature());
    counter_spender(
        ("ecl.loch_mare", "ad6c4baf-a803-45e4-81ac-708a41631a28", "Loch Mare"),
        "{1}{U}",
        &["Horse", "Serpent"],
        (4, 5),
        3,
        &[],
        vec![
            spend_counters("{1}{U}", 1, false, vec![Effect::draw_cards(1.into())]),
            spend_counters(
                "{2}{U}",
                2,
                false,
                vec![
                    Effect::tap(target()),
                    Effect::put_counters(target(), CounterKind::Stun, 1),
                ],
            ),
        ],
        "This creature enters with three -1/-1 counters on it.\n{1}{U}, Remove a counter from this creature: Draw a card.\n{2}{U}, Remove two counters from this creature: Tap target creature. Put a stun counter on it. (If a permanent with a stun counter would become untapped, remove one from it instead.)",
    )
}

fn moonlit_lamenter() -> CardDefinition {
    counter_spender(
        ("ecl.moonlit_lamenter", "fb8fc509-cff6-470f-abf6-b07f6c3f94e1", "Moonlit Lamenter"),
        "{2}{W}",
        &["Treefolk", "Cleric"],
        (2, 5),
        1,
        &[],
        vec![spend_counters("{1}{W}", 1, true, vec![Effect::draw_cards(1.into())])],
        "This creature enters with a -1/-1 counter on it.\n{1}{W}, Remove a counter from this creature: Draw a card. Activate only as a sorcery.",
    )
}

fn nightmare_sower() -> CardDefinition {
    lorwyn_creature(
        ("ecl.nightmare_sower", "35dfa0f9-faf3-4a85-b02d-0c5830783511", "Nightmare Sower"),
        "{3}{B}",
        &["Faerie", "Assassin"],
        (2, 3),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying, Keyword::Lifelink]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::ActiveIf {
                    active_if: Condition::not(Condition::YourTurn),
                    condition: Box::new(TriggerCondition::casts(
                        Actor::You,
                        CardPredicate::default(),
                    )),
                },
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::up_to(1, TargetSpec::creature()),
                    effects: vec![Effect::put_counters(
                        ObjectSelector::Targets(TargetSpec::creature()),
                        CounterKind::MinusOneMinusOne,
                        1,
                    )],
                }]
                .into(),
            }],
            ..Default::default()
        },
        "Flying, lifelink\nWhenever you cast a spell during an opponent's turn, put a -1/-1 counter on up to one target creature.",
    )
}

fn reaping_willow() -> CardDefinition {
    counter_spender(
        ("ecl.reaping_willow", "97c33cc2-3573-410a-908b-c0392fff524b", "Reaping Willow"),
        "{1}{W/B}{W/B}{W/B}",
        &["Treefolk", "Cleric"],
        (3, 6),
        2,
        &[Keyword::Lifelink],
        vec![spend_counters(
            "{1}{W/B}",
            2,
            true,
            vec![Effect::return_to_owner(
                ObjectSelector::Target(TargetSpec::graveyard_card_you_own(
                    CardPredicate {
                        max_mana_value: Some(3),
                        ..CardPredicate::creature()
                    },
                )),
                false,
                None,
            )],
        )],
        "Lifelink\nThis creature enters with two -1/-1 counters on it.\n{1}{W/B}, Remove two counters from this creature: Return target creature card with mana value 3 or less from your graveyard to the battlefield. Activate only as a sorcery.",
    )
}

fn reluctant_dounguard() -> CardDefinition {
    lorwyn_creature(
        ("ecl.reluctant_dounguard", "dbce93c0-5efc-4b60-9cef-9d9b374d397b", "Reluctant Dounguard"),
        "{2}{W}",
        &["Kithkin", "Soldier"],
        (4, 4),
        PrintedCharacteristics {
            replacement_effects: vec![enters_with_minus_counters(2)],
            abilities: vec![unburden_on_ally_entry()],
            ..Default::default()
        },
        "This creature enters with two -1/-1 counters on it.\nWhenever another creature you control enters while this creature has a -1/-1 counter on it, remove a -1/-1 counter from this creature.",
    )
}

fn slumbering_walker() -> CardDefinition {
    let back = TargetSpec::graveyard_card_you_own(CardPredicate {
        max_power: Some(2),
        ..CardPredicate::creature()
    });
    lorwyn_creature(
        ("ecl.slumbering_walker", "81e82915-e734-4754-829f-f5da6a7c550d", "Slumbering Walker"),
        "{3}{W}{W}",
        &["Giant", "Warrior"],
        (4, 7),
        PrintedCharacteristics {
            replacement_effects: vec![enters_with_minus_counters(2)],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: None,
                program: vec![Effect::OptionalPayment {
                    cost: remove_own_counters(1),
                    if_paid: vec![Effect::WhenYouDo {
                        x: None,
                        program: vec![Effect::return_to_owner(
                            ObjectSelector::Target(back),
                            false,
                            None,
                        )]
                        .into(),
                    }],
                    if_declined: vec![],
                }]
                .into(),
            }],
            ..Default::default()
        },
        "This creature enters with two -1/-1 counters on it.\nAt the beginning of your end step, you may remove a counter from this creature. When you do, return target creature card with power 2 or less from your graveyard to the battlefield.",
    )
}

fn pucas_eye() -> CardDefinition {
    let text_box = "When this artifact enters, draw a card, then choose a color. This artifact becomes the chosen color.\n{3}, {T}: Draw a card. Activate only if there are five colors among permanents you control.";
    CardDefinition {
        key: "ecl.pucas_eye",
        scryfall_id: "c3a5ca02-3829-4c42-b0dc-98b660f8a8f0",
        printed: PrintedCharacteristics {
            name: "Puca's Eye".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact]),
            abilities: vec![Ability::enters(vec![
                Effect::draw_cards(EffectValue::Fixed(1)),
                Effect::ChooseValue {
                    kind: EntryChoiceKind::Color,
                    effects: vec![Effect::indefinitely(
                        ObjectSelector::This,
                        Modification::SetChosenColor,
                    )],
                },
            ])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                restrictions: ActivationRestrictions {
                    condition: Some(Condition::at_least(vivid(), 5)),
                    ..Default::default()
                },
                effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn shimmerwilds_growth() -> CardDefinition {
    let text_box = "Enchant land\nAs this Aura enters, choose a color.\nEnchanted land is the chosen color.\nWhenever enchanted land is tapped for mana, its controller adds an additional one mana of the chosen color.";
    CardDefinition {
        key: "ecl.shimmerwilds_growth",
        scryfall_id: "c122719c-f0d1-4170-a0d1-d62172df1d21",
        printed: PrintedCharacteristics {
            name: "Shimmerwilds Growth".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            spell_effects: vec![Effect::enchant(
                TargetSpec::permanent(CardPredicate::land()),
            )],
            replacement_effects: vec![ReplacementEffect::AsEntersChoose {
                kind: EntryChoiceKind::Color,
                look_at_opponent_hand: false,
            }],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::SetChosenColor],
            )],
            triggered_mana_abilities: vec![TriggeredManaAbility {
                who: Actor::AnyPlayer,
                enchanted: true,
                predicate: CardPredicate::default(),
                output: TriggeredManaOutput::ChosenColor,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn convoke_creature(
    id: (&'static str, &'static str, &str),
    mana_cost: &str,
    subtypes: &[&str],
    stats: (i32, i32),
    keywords: &[Keyword],
    abilities: Vec<Ability>,
    text_box: &str,
) -> CardDefinition {
    lorwyn_creature(
        id,
        mana_cost,
        subtypes,
        stats,
        PrintedCharacteristics {
            keywords: Keywords::of(keywords),
            mana_assists: ManaPaymentAssists::new([ManaPaymentAssist::Convoke]),
            abilities,
            ..Default::default()
        },
        text_box,
    )
}

fn disruptor_of_currents() -> CardDefinition {
    convoke_creature(
        ("ecl.disruptor_of_currents", "4c6dbbaa-6844-4d7c-abbb-472a83bb99ab", "Disruptor of Currents"),
        "{3}{U}{U}",
        &["Merfolk", "Wizard"],
        (3, 3),
        &[Keyword::Flash],
        vec![Ability::enters(vec![Effect::TargetClause {
            requirement: TargetRequirement {
                min: 0,
                another: true,
                ..TargetRequirement::one(TargetSpec::permanent(CardPredicate::nonland()))
            },
            effects: vec![Effect::return_to_hand(ObjectSelector::Target(
                TargetSpec::permanent(CardPredicate::nonland()),
            ))],
        }])],
        "Flash\nConvoke (Your creatures can help cast this spell. Each creature you tap while casting this spell pays for {1} or one mana of that creature's color.)\nWhen this creature enters, return up to one other target nonland permanent to its owner's hand.",
    )
}

fn lofty_dreams() -> CardDefinition {
    CardDefinition {
        key: "ecl.lofty_dreams",
        scryfall_id: "a2908ed1-517e-4f1a-94e5-b06fb033c1a6",
        printed: PrintedCharacteristics {
            name: "Lofty Dreams".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            subtypes: vec!["Aura".into()],
            mana_assists: ManaPaymentAssists::new([ManaPaymentAssist::Convoke]),
            spell_effects: vec![Effect::enchant(TargetSpec::creature())],
            abilities: vec![Ability::enters(vec![Effect::draw_cards(EffectValue::Fixed(1))])],
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::Attached,
                    None,
                    vec![Modification::pump(2, 2)],
                ),
                StaticAbility::KeywordGrant(StaticKeywordGrant {
                    scope: StaticScope::Attached,
                    condition: None,
                    keywords: Keywords::of(&[Keyword::Flying]),
                }),
            ],
            text_box: "Convoke (Your creatures can help cast this spell. Each creature you tap while casting this spell pays for {1} or one mana of that creature's color.)\nEnchant creature\nWhen this Aura enters, draw a card.\nEnchanted creature gets +2/+2 and has flying.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn merrow_skyswimmer() -> CardDefinition {
    convoke_creature(
        ("ecl.merrow_skyswimmer", "075b419a-fd44-4a9a-8c40-474562b7e11a", "Merrow Skyswimmer"),
        "{3}{W/U}{W/U}",
        &["Merfolk", "Soldier"],
        (2, 2),
        &[Keyword::Flying, Keyword::Vigilance],
        vec![Ability::enters(vec![Effect::create_tokens(
            "token.merfolk_1_1_wu",
            1,
        )])],
        "Convoke (Your creatures can help cast this spell. Each creature you tap while casting this spell pays for {1} or one mana of that creature's color.)\nFlying, vigilance\nWhen this creature enters, create a 1/1 white and blue Merfolk creature token.",
    )
}

fn protective_response() -> CardDefinition {
    let target = TargetSpec::permanent(CardPredicate {
        in_combat: true,
        ..CardPredicate::creature()
    });
    CardDefinition {
        key: "ecl.protective_response",
        scryfall_id: "113975e1-7712-4760-96ad-405f8b4e41e3",
        printed: PrintedCharacteristics {
            name: "Protective Response".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Instant]),
            mana_assists: ManaPaymentAssists::new([ManaPaymentAssist::Convoke]),
            spell_effects: vec![Effect::Destroy {
                what: ObjectSelector::Target(target.clone()),
            }],
            targeting: vec![TargetRequirement::one(target)],
            text_box: "Convoke (Your creatures can help cast this spell. Each creature you tap while casting this spell pays for {1} or one mana of that creature's color.)\nDestroy target attacking or blocking creature.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sun_dappled_celebrant() -> CardDefinition {
    convoke_creature(
        ("ecl.sun_dappled_celebrant", "91c715a5-6643-4064-a8a8-3e05dce15979", "Sun-Dappled Celebrant"),
        "{4}{W}{W}",
        &["Treefolk", "Cleric"],
        (5, 6),
        &[Keyword::Vigilance],
        vec![],
        "Convoke (Your creatures can help cast this spell. Each creature you tap while casting this spell pays for {1} or one mana of that creature's color.)\nVigilance",
    )
}

fn unexpected_assistance() -> CardDefinition {
    CardDefinition {
        key: "ecl.unexpected_assistance",
        scryfall_id: "7b540a5f-7f1b-421a-864f-5af469556fc6",
        printed: PrintedCharacteristics {
            name: "Unexpected Assistance".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}{U}")),
            types: CardTypes::new([CardType::Instant]),
            mana_assists: ManaPaymentAssists::new([ManaPaymentAssist::Convoke]),
            spell_effects: vec![
                Effect::draw_cards(EffectValue::Fixed(3)),
                Effect::discard(),
            ],
            text_box: "Convoke (Your creatures can help cast this spell. Each creature you tap while casting this spell pays for {1} or one mana of that creature's color.)\nDraw three cards, then discard a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn selfless_safewright() -> CardDefinition {
    let chosen = CardPredicate::default().with_source(SourceRelation::ChosenSubtype);
    convoke_creature(
        ("ecl.selfless_safewright", "ac95b1c3-9eb2-4f80-bb32-72b36817d622", "Selfless Safewright"),
        "{3}{G}{G}",
        &["Elf", "Warrior"],
        (4, 2),
        &[Keyword::Flash],
        vec![Ability::enters(vec![Effect::ChooseValue {
            kind: EntryChoiceKind::CreatureType,
            effects: vec![Effect::until_end_of_turn(
                ObjectSelector::each_other_you_control(chosen),
                Modification::AddKeywords(Keywords::of(&[
                    Keyword::Hexproof,
                    Keyword::Indestructible,
                ])),
            )],
        }])],
        "Flash\nConvoke (Your creatures can help cast this spell. Each creature you tap while casting this spell pays for {1} or one mana of that creature's color.)\nWhen this creature enters, choose a creature type. Other permanents you control of that type gain hexproof and indestructible until end of turn.",
    )
}

fn convoke_spell(
    id: (&'static str, &'static str, &str),
    mana_cost: &str,
    card_type: CardType,
    printed: PrintedCharacteristics,
    text_box: &str,
) -> CardDefinition {
    CardDefinition {
        key: id.0,
        scryfall_id: id.1,
        printed: PrintedCharacteristics {
            name: id.2.into(),
            mana_cost: Some(ManaCost::parse(mana_cost)),
            types: CardTypes::new([card_type]),
            mana_assists: ManaPaymentAssists::new([ManaPaymentAssist::Convoke]),
            text_box: text_box.into(),
            ..printed
        },
        ..Default::default()
    }
}

fn chosen_type() -> CardPredicate {
    CardPredicate::default().with_source(SourceRelation::ChosenSubtype)
}

fn harmonized_crescendo() -> CardDefinition {
    convoke_spell(
        ("ecl.harmonized_crescendo", "2715e0c0-9913-4bea-9a42-ad1164f6130a", "Harmonized Crescendo"),
        "{4}{U}{U}",
        CardType::Instant,
        PrintedCharacteristics {
            spell_effects: vec![Effect::ChooseValue {
                kind: EntryChoiceKind::CreatureType,
                effects: vec![Effect::draw_cards(
                    ObjectSelector::each_you_control(chosen_type()).count(),
                )],
            }],
            ..Default::default()
        },
        "Convoke (Your creatures can help cast this spell. Each creature you tap while casting this spell pays for {1} or one mana of that creature's color.)\nChoose a creature type. Draw a card for each permanent you control of that type.",
    )
}

fn bloodline_bidding() -> CardDefinition {
    convoke_spell(
        ("ecl.bloodline_bidding", "877d9b75-ad2f-45a6-94d8-68e80d7db789", "Bloodline Bidding"),
        "{6}{B}{B}",
        CardType::Sorcery,
        PrintedCharacteristics {
            spell_effects: vec![Effect::ChooseValue {
                kind: EntryChoiceKind::CreatureType,
                effects: vec![Effect::put_onto_battlefield(
                    ObjectSelector::graveyard(
                        Actor::You,
                        CardPredicate::creature().with_source(SourceRelation::ChosenSubtype),
                    ),
                    false,
                )],
            }],
            ..Default::default()
        },
        "Convoke (Your creatures can help cast this spell. Each creature you tap while casting this spell pays for {1} or one mana of that creature's color.)\nChoose a creature type. Return all creature cards of the chosen type from your graveyard to the battlefield.",
    )
}

fn collective_inferno() -> CardDefinition {
    convoke_spell(
        ("ecl.collective_inferno", "1ec084cc-997d-4079-b445-8f701ec3c277", "Collective Inferno"),
        "{3}{R}{R}",
        CardType::Enchantment,
        PrintedCharacteristics {
            replacement_effects: vec![
                ReplacementEffect::AsEntersChoose {
                    kind: EntryChoiceKind::CreatureType,
                    look_at_opponent_hand: false,
                },
                ReplacementEffect::ModifyDamage {
                    source: DamageSource::matching(Whose::controlled_by(Actor::You), chosen_type()),
                    recipient: DamageRecipient::any(),
                    combat: None,
                    transform: DamageTransform::Double,
                },
            ],
            ..Default::default()
        },
        "Convoke (Your creatures can help cast this spell. Each creature you tap while casting this spell pays for {1} or one mana of that creature's color.)\nAs this enchantment enters, choose a creature type.\nDouble all damage that sources you control of the chosen type would deal.",
    )
}

fn two_mana_in_any_combination(spend: &ManaRestriction) -> Effect {
    Effect::mana_choice(
        (0..5)
            .flat_map(|first| {
                (first..5).map(move |second| {
                    let mut amounts = [0; 6];
                    amounts[first] += 1;
                    amounts[second] += 1;
                    amounts
                })
            })
            .map(|amounts| Mana::restricted_to(spend.clone(), amounts)),
    )
}

fn flamebraider() -> CardDefinition {
    let restriction = ManaRestriction::only(["Elemental"], ["Elemental"]);
    lorwyn_creature(
        ("ecl.flamebraider", "b8aa428c-5a77-444f-b75e-a113e46fe4e0", "Flamebraider"),
        "{1}{R}",
        &["Elemental", "Bard"],
        (2, 2),
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![two_mana_in_any_combination(&restriction)],
                ..Default::default()
            }],
            ..Default::default()
        },
        "{T}: Add two mana in any combination of colors. Spend this mana only to cast Elemental spells or activate abilities of Elemental sources.",
    )
}

fn lavaleaper() -> CardDefinition {
    lorwyn_creature(
        ("ecl.lavaleaper", "82902488-d178-4752-bcfb-dd3050654d23", "Lavaleaper"),
        "{3}{R}",
        &["Elemental"],
        (4, 4),
        PrintedCharacteristics {
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::all(CardPredicate::creature()),
                condition: None,
                keywords: Keywords::of(&[Keyword::Haste]),
            })],
            triggered_mana_abilities: vec![TriggeredManaAbility {
                who: Actor::AnyPlayer,
                enchanted: false,
                predicate: CardPredicate::basic_land(),
                output: TriggeredManaOutput::OneProducedType,
            }],
            ..Default::default()
        },
        "All creatures have haste.\nWhenever a player taps a basic land for mana, that player adds one mana of any type that land produced.",
    )
}

fn mistmeadow_council() -> CardDefinition {
    lorwyn_creature(
        ("ecl.mistmeadow_council", "d4a7c9bc-81c8-4c31-96a9-eb6ba7715e7f", "Mistmeadow Council"),
        "{4}{G}",
        &["Kithkin", "Advisor"],
        (4, 3),
        PrintedCharacteristics {
            statics: vec![CostModification::reduce(CostSubject::This, 1)
                .when(Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate::subtype("Kithkin")).count(),
                    1,
                ))
                .into()],
            abilities: vec![Ability::enters(vec![Effect::draw_cards(EffectValue::Fixed(1))])],
            ..Default::default()
        },
        "This spell costs {1} less to cast if you control a Kithkin.\nWhen this creature enters, draw a card.",
    )
}

fn sapling_nursery() -> CardDefinition {
    let indestructible = Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible]));
    CardDefinition {
        key: "ecl.sapling_nursery",
        scryfall_id: "3199bea9-fef7-45fe-8777-2103d84a9347",
        printed: PrintedCharacteristics {
            name: "Sapling Nursery".into(),
            mana_cost: Some(ManaCost::parse("{6}{G}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            statics: vec![CostModification::reduce(
                CostSubject::This,
                ObjectSelector::each_you_control(CardPredicate::subtype("Forest")).count(),
            )
            .into()],
            abilities: vec![Ability::when_enters(
                TriggerSubject::you_control(CardPredicate::land()),
                vec![Effect::create_tokens("token.treefolk_3_4_g_reach", 1)],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}{G}"),
                costs: vec![PaymentCost::source(How::Exiled)],
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(
                        CardPredicate {
                            subtypes_any: vec!["Treefolk".into(), "Forest".into()],
                            ..Default::default()
                        },
                    ),
                    indestructible,
                )],
                ..Default::default()
            }],
            text_box: "Affinity for Forests (This spell costs {1} less to cast for each Forest you control.)\nLandfall — Whenever a land you control enters, create a 3/4 green Treefolk creature token with reach.\n{1}{G}, Exile this enchantment: Treefolk and Forests you control gain indestructible until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn sunderflock() -> CardDefinition {
    let greatest = ObjectSelector::each_you_control(CardPredicate::subtype("Elemental"))
        .property(ObjectProperty::ManaValue, Aggregate::Max);
    lorwyn_creature(
        ("ecl.sunderflock", "e5b6221e-cb22-45e4-bb98-2b960afc614c", "Sunderflock"),
        "{7}{U}{U}",
        &["Elemental"],
        (5, 5),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![CostModification::reduce(CostSubject::This, greatest).into()],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::WasCast {
                    condition: Box::new(TriggerCondition::EntersTheBattlefield {
                        subject: TriggerSubject::This,
                        per: managym_state::ability::Per::Object,
                    }),
                },
                intervening_if: None,
                program: vec![Effect::return_to_hand(ObjectSelector::each(
                    ObjectClause::permanent(
                        CardPredicate::creature().and_not(CardPredicate::subtype("Elemental")),
                    ),
                ))]
                .into(),
            }],
            ..Default::default()
        },
        "This spell costs {X} less to cast, where X is the greatest mana value among Elementals you control.\nFlying\nWhen this creature enters, if you cast it, return all non-Elemental creatures to their owners' hands.",
    )
}

fn merfolk() -> CardPredicate {
    CardPredicate::subtype("Merfolk")
}

fn gangly_stompling() -> CardDefinition {
    changeling_creature(
        (
            "ecl.gangly_stompling",
            "502000a7-a3c1-4259-aea5-ff01724396a1",
            "Gangly Stompling",
        ),
        "{2}{R/G}",
        (4, 2),
        &[Keyword::Trample],
        vec![],
        "\nTrample",
    )
}

fn prideful_feastling() -> CardDefinition {
    changeling_creature(
        (
            "ecl.prideful_feastling",
            "7578cb61-f606-4559-a10a-343a583228ab",
            "Prideful Feastling",
        ),
        "{2}{W/B}",
        (2, 3),
        &[Keyword::Lifelink],
        vec![],
        "\nLifelink",
    )
}

fn sizzling_changeling() -> CardDefinition {
    changeling_creature(
        ("ecl.sizzling_changeling", "e58f0722-9ad1-4952-9aee-ea8137c58911", "Sizzling Changeling"),
        "{2}{R}",
        (3, 2),
        &[],
        vec![Ability::Triggered {
            condition: TriggerCondition::dies(TriggerSubject::This),
            intervening_if: None,
            program: Effect::exile_top_to_play(1, PlayDuration::ThroughYourNextTurn).into(),
        }],
        "\nWhen this creature dies, exile the top card of your library. Until the end of your next turn, you may play that card.",
    )
}

fn stalactite_dagger() -> CardDefinition {
    CardDefinition {
        key: "ecl.stalactite_dagger",
        scryfall_id: "6954df09-95f3-46cf-9ba8-2a1aea653d8f",
        printed: PrintedCharacteristics {
            name: "Stalactite Dagger".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Equipment".into()],
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.shapeshifter_1_1_changeling",
                1,
            )])],
            statics: vec![StaticAbility::continuous(
                StaticScope::Attached,
                None,
                vec![Modification::pump(1, 1), Modification::AllCreatureTypes],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition::equip(ManaCost::parse("{2}"))],
            text_box: "When this Equipment enters, create a 1/1 colorless Shapeshifter creature token with changeling. (It's every creature type.)\nEquipped creature gets +1/+1 and is all creature types.\nEquip {2}".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn glamer_gifter() -> CardDefinition {
    let target = TargetSpec::creature();
    lorwyn_creature(
        ("ecl.glamer_gifter", "bd764dd4-2395-4138-ac29-260eac1aeaae", "Glamer Gifter"),
        "{1}{U}",
        &["Faerie", "Wizard"],
        (1, 2),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flash, Keyword::Flying]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    another: true,
                    ..TargetRequirement::up_to(1, target.clone())
                },
                effects: vec![
                    Effect::until_end_of_turn(
                        ObjectSelector::Target(target.clone()),
                        Modification::base_pt(Some(4), Some(4)),
                    ),
                    Effect::until_end_of_turn(
                        ObjectSelector::Target(target),
                        Modification::AllCreatureTypes,
                    ),
                ],
            }])],
            ..Default::default()
        },
        "Flash\nFlying\nWhen this creature enters, choose up to one other target creature. Until end of turn, that creature has base power and toughness 4/4 and gains all creature types.",
    )
}

fn omni_changeling() -> CardDefinition {
    lorwyn_creature(
        ("ecl.omni_changeling", "f29ce8f9-42a3-43fa-8197-666cc26e2c76", "Omni-Changeling"),
        "{3}{U}{U}",
        &["Shapeshifter"],
        (0, 0),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Changeling]),
            mana_assists: ManaPaymentAssists::new([ManaPaymentAssist::Convoke]),
            replacement_effects: vec![ReplacementEffect::EntersAsCopy {
                on: EntryCopyScope::This(ObjectClause::permanent(CardPredicate::creature())),
                exceptions: vec![CopyException::AddKeywords(Keywords::of(&[Keyword::Changeling]))],
                additional_counters: None,
                then: Vec::new(),
            }],
            ..Default::default()
        },
        "Changeling (This card is every creature type.)\nConvoke (Your creatures can help cast this spell. Each creature you tap while casting this spell pays for {1} or one mana of that creature's color.)\nYou may have this creature enter as a copy of any creature on the battlefield, except it has changeling.",
    )
}

fn adept_watershaper() -> CardDefinition {
    lorwyn_creature(
        (
            "ecl.adept_watershaper",
            "6e53f246-8347-4632-9d5b-4aeb12f7b762",
            "Adept Watershaper",
        ),
        "{2}{W}",
        &["Merfolk", "Cleric"],
        (3, 4),
        PrintedCharacteristics {
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::other_you_control(CardPredicate {
                    tapped: true,
                    ..CardPredicate::creature()
                }),
                condition: None,
                keywords: Keywords::of(&[Keyword::Indestructible]),
            })],
            ..Default::default()
        },
        "Other tapped creatures you control have indestructible.",
    )
}

fn illusion_spinners() -> CardDefinition {
    lorwyn_creature(
        ("ecl.illusion_spinners", "eb4229a9-8df4-4adc-9d3e-acd2221fa3e9", "Illusion Spinners"),
        "{4}{U}",
        &["Faerie", "Wizard"],
        (4, 3),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![
                StaticAbility::FlashIf(Condition::at_least(
                    ObjectSelector::each_you_control(CardPredicate::subtype("Faerie")).count(),
                    1,
                )),
                StaticAbility::KeywordGrant(StaticKeywordGrant {
                    scope: StaticScope::This,
                    condition: Some(Condition::not(Condition::SourceTapped)),
                    keywords: Keywords::of(&[Keyword::Hexproof]),
                }),
            ],
            ..Default::default()
        },
        "You may cast this spell as though it had flash if you control a Faerie.\nFlying\nThis creature has hexproof as long as it's untapped. (It can't be the target of spells or abilities your opponents control.)",
    )
}

fn chronicle_of_victory() -> CardDefinition {
    CardDefinition {
        key: "ecl.chronicle_of_victory",
        scryfall_id: "b3c2d68d-690b-41e7-99ed-2d20c7e0a9b4",
        printed: PrintedCharacteristics {
            name: "Chronicle of Victory".into(),
            mana_cost: Some(ManaCost::parse("{6}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Artifact]),
            replacement_effects: vec![ReplacementEffect::AsEntersChoose {
                kind: EntryChoiceKind::CreatureType,
                look_at_opponent_hand: false,
            }],
            statics: vec![
                StaticAbility::continuous(
                    StaticScope::Matching {
                        whose: Whose::controlled_by(Actor::You),
                        predicate: Box::new(CardPredicate::creature().with_source(SourceRelation::ChosenSubtype)),
                        another: false,
                    },
                    None,
                    vec![
                        Modification::pump(2, 2),
                        Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike, Keyword::Trample])),
                    ],
                ),
            ],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, chosen_type()),
                intervening_if: None,
                program: vec![Effect::draw_cards(EffectValue::Fixed(1))].into(),
            }],
            text_box: "As Chronicle of Victory enters, choose a creature type.\nCreatures you control of the chosen type get +2/+2 and have first strike and trample.\nWhenever you cast a spell of the chosen type, draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn boldwyr_aggressor() -> CardDefinition {
    lorwyn_creature(
        (
            "ecl.boldwyr_aggressor",
            "76bbccd2-8a90-49a7-921a-6565b495efdf",
            "Boldwyr Aggressor",
        ),
        "{3}{R}{R}",
        &["Giant", "Warrior"],
        (2, 5),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::DoubleStrike]),
            statics: vec![StaticAbility::KeywordGrant(StaticKeywordGrant {
                scope: StaticScope::other_you_control(CardPredicate::subtype("Giant")),
                condition: None,
                keywords: Keywords::of(&[Keyword::DoubleStrike]),
            })],
            ..Default::default()
        },
        "Double strike\nOther Giants you control have double strike.",
    )
}

fn boneclub_berserker() -> CardDefinition {
    lorwyn_creature(
        (
            "ecl.boneclub_berserker",
            "b3dbbe30-3d6e-46f8-92c1-caee995cba1a",
            "Boneclub Berserker",
        ),
        "{3}{R}",
        &["Goblin", "Berserker"],
        (2, 4),
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                None,
                vec![Modification::ModifyPt {
                    power: ObjectSelector::each_other_you_control(CardPredicate::subtype("Goblin"))
                        .count()
                        .times(2),
                    toughness: EffectValue::Fixed(0),
                }],
            )],
            ..Default::default()
        },
        "This creature gets +2/+0 for each other Goblin you control.",
    )
}

fn deepchannel_duelist() -> CardDefinition {
    let target = TargetSpec::permanent_you_control(merfolk());
    lorwyn_creature(
        ("ecl.deepchannel_duelist", "1b742172-7118-45e7-9945-62bd77d94e85", "Deepchannel Duelist"),
        "{W}{U}",
        &["Merfolk", "Soldier"],
        (2, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement::one(target.clone()),
                    effects: vec![Effect::untap(ObjectSelector::Target(target))],
                }]
                .into(),
            }],
            statics: vec![StaticAbility::continuous(
                StaticScope::other_you_control(merfolk()),
                None,
                vec![Modification::pump(1, 1)],
            )],
            ..Default::default()
        },
        "At the beginning of your end step, untap target Merfolk you control.\nOther Merfolk you control get +1/+1.",
    )
}

fn gallant_fowlknight() -> CardDefinition {
    lorwyn_creature(
        ("ecl.gallant_fowlknight", "fb6096ba-8083-4207-9a3f-c1e4ff095204", "Gallant Fowlknight"),
        "{3}{W}",
        &["Kithkin", "Knight"],
        (3, 4),
        PrintedCharacteristics {
            abilities: vec![Ability::enters(vec![
                Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate::creature()),
                    Modification::pump(1, 0),
                ),
                Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate {
                        subtype: Some("Kithkin".into()),
                        ..CardPredicate::creature()
                    }),
                    Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike])),
                ),
            ])],
            ..Default::default()
        },
        "When this creature enters, creatures you control get +1/+0 until end of turn. Kithkin creatures you control also gain first strike until end of turn.",
    )
}

fn morcants_loyalist() -> CardDefinition {
    let elf = TargetSpec::graveyard_card_you_own(CardPredicate::subtype("Elf"));
    lorwyn_creature(
        ("ecl.morcants_loyalist", "175c6b1c-8790-41a2-ae15-5031206c410f", "Morcant's Loyalist"),
        "{1}{B}{G}",
        &["Elf", "Warrior"],
        (3, 2),
        PrintedCharacteristics {
            statics: vec![StaticAbility::continuous(
                StaticScope::other_you_control(CardPredicate::subtype("Elf")),
                None,
                vec![Modification::pump(1, 1)],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        another: true,
                        ..TargetRequirement::one(elf.clone())
                    },
                    effects: vec![Effect::return_to_hand(ObjectSelector::Target(elf))],
                }]
                .into(),
            }],
            ..Default::default()
        },
        "Other Elves you control get +1/+1.\nWhen this creature dies, return another target Elf card from your graveyard to your hand.",
    )
}

fn gravelgill_scoundrel() -> CardDefinition {
    lorwyn_creature(
        ("ecl.gravelgill_scoundrel", "320bc30c-7a8a-411a-9f36-9c69126e131b", "Gravelgill Scoundrel"),
        "{1}{U}",
        &["Merfolk", "Rogue"],
        (1, 3),
        PrintedCharacteristics {
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, managym_state::ability::Per::Object),
                intervening_if: None,
                program: vec![Effect::OptionalPayment {
                    cost: PaymentCost::tap_other(CardPredicate::creature(), 1),
                    if_paid: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::Restriction(Restriction::CantBeBlocked),
                    )],
                    if_declined: vec![],
                }]
                .into(),
            }],
            ..Default::default()
        },
        "Vigilance\nWhenever this creature attacks, you may tap another untapped creature you control. If you do, this creature can't be blocked this turn.",
    )
}

fn meanders_guide() -> CardDefinition {
    let back = TargetSpec::graveyard_card_you_own(CardPredicate {
        max_mana_value: Some(3),
        ..CardPredicate::creature()
    });
    lorwyn_creature(
        ("ecl.meanders_guide", "8c41a0ad-138e-4eef-8f7f-35017e3b086f", "Meanders Guide"),
        "{2}{W}",
        &["Merfolk", "Scout"],
        (3, 2),
        PrintedCharacteristics {
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, managym_state::ability::Per::Object),
                intervening_if: None,
                program: vec![Effect::OptionalPayment {
                    cost: PaymentCost::tap_other(merfolk(), 1),
                    if_paid: vec![Effect::WhenYouDo {
                        x: None,
                        program: vec![Effect::put_onto_battlefield(ObjectSelector::Target(back), false)]
                            .into(),
                    }],
                    if_declined: vec![],
                }]
                .into(),
            }],
            ..Default::default()
        },
        "Whenever this creature attacks, you may tap another untapped Merfolk you control. When you do, return target creature card with mana value 3 or less from your graveyard to the battlefield.",
    )
}

fn hexing_squelcher() -> CardDefinition {
    lorwyn_creature(
        ("ecl.hexing_squelcher", "674960ce-ff33-4d5e-a24a-a4582b2e9809", "Hexing Squelcher"),
        "{1}{R}",
        &["Goblin", "Sorcerer"],
        (2, 2),
        PrintedCharacteristics {
            statics: vec![
                StaticAbility::CantBeCountered,
                StaticAbility::Ward(PaymentCost::Life(2)),
                StaticAbility::SpellsCantBeCountered(CardPredicate::default()),
                StaticAbility::continuous(
                    StaticScope::other_you_control(CardPredicate::creature()),
                    None,
                    vec![Modification::GrantStatic(Box::new(StaticAbility::Ward(PaymentCost::Life(2))))],
                ),
            ],
            ..Default::default()
        },
        "This spell can't be countered.\nWard\u{2014}Pay 2 life.\nSpells you control can't be countered.\nOther creatures you control have \"Ward\u{2014}Pay 2 life.\"",
    )
}

fn wanderbrine_trapper() -> CardDefinition {
    lorwyn_creature(
        ("ecl.wanderbrine_trapper", "f4c134ed-adbf-4e88-80e0-75c176ce94c3", "Wanderbrine Trapper"),
        "{W}",
        &["Merfolk", "Scout"],
        (2, 1),
        PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{1}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::tap_other(CardPredicate::creature(), 1),
                ],
                effects: vec![Effect::tap(ObjectSelector::Target(TargetSpec::creature_opponent_controls()))],
                ..Default::default()
            }],
            ..Default::default()
        },
        "{1}, {T}, Tap another untapped creature you control: Tap target creature an opponent controls.",
    )
}
