//! Innistrad.
use managym_cards_shared::werewolf_upkeeps;
use managym_state::ability::{
    Ability, Actor, Aggregate, CompareOp, Condition, Effect, EffectValue, ObjectProperty,
    ObjectSelector, PaymentCost, Per, PlayerSelector, Scope, TargetSpec, TriggerCondition,
    TriggerSubject, TurnStep,
};
use managym_state::card::{
    ActivatedAbilityDefinition, AdditionalCost, BlockRestriction, CardDefinition, CardType,
    CardTypes, Keyword, Keywords, PrintedCharacteristics, ReplacementEffect, Restriction,
    SacrificeCost, SpellCostReduction, StaticAbility, StaticRestriction, StaticScope,
};
use managym_state::effect::{EffectDuration, Modification};
use managym_state::mana::{Color, ManaCost};
use managym_state::permanent::CounterKind;
use managym_state::predicate::CardPredicate;

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        tribute_to_hunger(),
        blasphemous_act(),
        mentor_of_the_meek(),
        typhoid_rats(),
        stromkirk_noble(),
        vampire_interloper(),
        diregraf_ghoul(),
        altar_s_reap(),
        heartless_summoning(),
        olivia_voldaren(),
        essence_of_the_wild(),
        delver_of_secrets(),
        village_ironsmith(),
        instigator_gang(),
    ]
}

fn essence_of_the_wild() -> CardDefinition {
    CardDefinition {
        key: "isd.essence_of_the_wild",
        scryfall_id: "dec48cba-1b5d-44e7-9e25-16922dedb67d",
        printed: PrintedCharacteristics {
            name: "Essence of the Wild".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Avatar".into()],
            power: Some(6),
            toughness: Some(6),
            replacement_effects: vec![ReplacementEffect::EntersAsCopy {
                on: managym_state::card::EntryCopyScope::OtherYouControl(Box::new(
                    CardPredicate::creature(),
                )),
                exceptions: vec![],
                additional_counters: None,
            }],
            text_box: "Creatures you control enter as a copy of this creature.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn olivia_voldaren() -> CardDefinition {
    let text_box = "Flying\n{1}{R}: Olivia Voldaren deals 1 damage to another target creature. That creature becomes a Vampire in addition to its other types. Put a +1/+1 counter on Olivia Voldaren.\n{3}{B}{B}: Gain control of target Vampire for as long as you control Olivia Voldaren.";
    CardDefinition {
        key: "isd.olivia_voldaren",
        scryfall_id: "ed750692-ba6a-4a89-ad6d-92fda7edc2cb",
        printed: PrintedCharacteristics {
            name: "Olivia Voldaren".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Vampire".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{1}{R}"),
                    effects: vec![Effect::another_target(TargetSpec::Creature, |spec| {
                        let target = ObjectSelector::Target(spec);
                        vec![
                            Effect::deal_damage(1, target.clone()),
                            Effect::indefinitely(
                                target,
                                Modification::AddSubtypes(vec!["Vampire".into()]),
                            ),
                            Effect::PutCounters {
                                on: ObjectSelector::This,
                                kind: CounterKind::PlusOnePlusOne,
                                amount: 1.into(),
                            },
                        ]
                    })],
                    ..Default::default()
                },
                ActivatedAbilityDefinition {
                    mana_cost: ManaCost::parse("{3}{B}{B}"),
                    effects: vec![Effect::GainControl {
                        player: PlayerSelector::You,
                        what: ObjectSelector::Target(TargetSpec::Permanent {
                            predicate: CardPredicate {
                                subtype: Some("Vampire".into()),
                                ..Default::default()
                            },
                        }),
                        duration: EffectDuration::WhileYouControlSource,
                    }],
                    ..Default::default()
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mentor_of_the_meek() -> CardDefinition {
    let text_box = "Whenever another creature you control with power 2 or less enters, you may pay {1}. If you do, draw a card.";
    CardDefinition {
        key: "isd.mentor_of_the_meek",
        scryfall_id: "bd8f179a-f6ab-4d4c-8195-ed077a7770d3",
        printed: PrintedCharacteristics {
            name: "Mentor of the Meek".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::another_you_control(CardPredicate {
                        max_power: Some(2),
                        ..CardPredicate::creature()
                    }),
                },
                effects: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::parse("{1}")),
                    if_paid: vec![Effect::DrawCards {
                        count: EffectValue::Fixed(1),
                    }],
                    if_declined: vec![],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn typhoid_rats() -> CardDefinition {
    let text_box =
        "Deathtouch (Any amount of damage this deals to a creature is enough to destroy it.)";

    CardDefinition {
        key: "isd.typhoid_rats",
        scryfall_id: "4490ce65-c73a-4809-abd1-ccc3175bd2a4",
        printed: PrintedCharacteristics {
            name: "Typhoid Rats".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Rat".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Deathtouch]),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn blasphemous_act() -> CardDefinition {
    let text_box = "This spell costs {1} less to cast for each creature on the battlefield.\nBlasphemous Act deals 13 damage to each creature.";
    CardDefinition {
        key: "isd.blasphemous_act",
        scryfall_id: "509ce648-fb76-486d-8b39-183e368b7cb7",
        printed: PrintedCharacteristics {
            name: "Blasphemous Act".into(),
            mana_cost: Some(ManaCost::parse("{8}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            statics: vec![StaticAbility::CostsLessPerPermanentOnBattlefield(
                CardPredicate::creature(),
            )],
            spell_effects: vec![Effect::deal_damage(
                13,
                ObjectSelector::each(Scope::Battlefield, CardPredicate::creature()),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn diregraf_ghoul() -> CardDefinition {
    CardDefinition {
        key: "isd.diregraf_ghoul",
        scryfall_id: "4ed5790a-3354-49c2-89b6-3fc0de8dcc7c",
        printed: PrintedCharacteristics {
            name: "Diregraf Ghoul".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Zombie".into()],
            power: Some(2),
            toughness: Some(2),
            replacement_effects: vec![ReplacementEffect::EntersTapped],
            text_box: "This creature enters tapped.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn stromkirk_noble() -> CardDefinition {
    let text_box = "This creature can't be blocked by Humans.\nWhenever this creature deals combat damage to a player, put a +1/+1 counter on it.";
    CardDefinition {
        key: "isd.stromkirk_noble",
        scryfall_id: "9c16cf74-f9e0-4d80-9a29-b91dec0b6b38",
        printed: PrintedCharacteristics {
            name: "Stromkirk Noble".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into(), "Noble".into()],
            power: Some(1),
            toughness: Some(1),
            statics: vec![StaticAbility::BlockRestriction(
                BlockRestriction::CantBeBlockedBy(CardPredicate::subtype("Human")),
            )],
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::This,
                    to: Some(Actor::AnyPlayer),
                    per: Per::Object,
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

fn vampire_interloper() -> CardDefinition {
    let text_box = "Flying\nThis creature can't block.";
    CardDefinition {
        key: "isd.vampire_interloper",
        scryfall_id: "48105c2e-ee36-4117-b56b-3440298da995",
        printed: PrintedCharacteristics {
            name: "Vampire Interloper".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into(), "Scout".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flying]),
            statics: vec![StaticAbility::Restriction(StaticRestriction {
                kind: Restriction::CantBlock,
                scope: StaticScope::This,
                unless: None,
            })],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tribute_to_hunger() -> CardDefinition {
    let text_box = "Target opponent sacrifices a creature of their choice. You gain life equal to that creature's toughness.";
    CardDefinition {
        key: "isd.tribute_to_hunger",
        scryfall_id: "f77e0f88-2285-4b59-9165-9948c75d77a3",
        printed: PrintedCharacteristics {
            name: "Tribute to Hunger".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Instant]),

            spell_effects: vec![
                Effect::ForPlayer {
                    player: PlayerSelector::Target(Box::new(TargetSpec::Opponent)),
                    effects: vec![Effect::sacrifice(CardPredicate::creature())],
                },
                Effect::gain_life(
                    ObjectSelector::Moved.property(ObjectProperty::Toughness, Aggregate::Sum),
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn altar_s_reap() -> CardDefinition {
    CardDefinition {
        key: "isd.altar_s_reap",
        scryfall_id: "4dc2eec4-7e68-45d5-8736-6b32a47c671b",
        printed: PrintedCharacteristics {
            name: "Altar's Reap".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Instant]),

            additional_costs: vec![AdditionalCost::Sacrifice(Box::new(SacrificeCost {
                predicate: CardPredicate::creature(),
                another: false,
                or_mana: None,
                count: 1,
            }))],
            spell_effects: vec![Effect::DrawCards { count: 2.into() }],
            text_box:
                "As an additional cost to cast this spell, sacrifice a creature.\nDraw two cards."
                    .into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn heartless_summoning() -> CardDefinition {
    let text_box =
        "Creature spells you cast cost {2} less to cast.\nCreatures you control get -1/-1.";
    CardDefinition {
        key: "isd.heartless_summoning",
        scryfall_id: "14f8f638-b7fc-4e38-8623-ce7d2ebc82e6",
        printed: PrintedCharacteristics {
            name: "Heartless Summoning".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            statics: vec![
                StaticAbility::SpellsCostLess(SpellCostReduction {
                    first_on_own_turn: false,
                    predicate: CardPredicate::creature(),
                    condition: Condition::Always,
                    generic: 2.into(),
                }),
                StaticAbility::continuous(
                    StaticScope::YouControl(CardPredicate::creature()),
                    None,
                    vec![Modification::pump(-1, -1)],
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn delver_of_secrets() -> CardDefinition {
    let top = ObjectSelector::LibraryTop(Box::new(1.into()));
    CardDefinition {
        key: "isd.delver_of_secrets",
        scryfall_id: "11bf83bb-c95b-4b4f-9a56-ce7a1816307a",
        printed: PrintedCharacteristics {
            name: "Delver of Secrets".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Wizard".into()],
            power: Some(1),
            toughness: Some(1),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                effects: vec![Effect::SelectCards {
                    from: top.clone(),
                    predicate: CardPredicate::default(),
                    max_mana_value: None,
                    min: 0,
                    max: 1.into(),
                    effects: vec![
                        Effect::Reveal { what: top },
                        Effect::If {
                            condition: Condition::compare(
                                EffectValue::Objects {
                                    of: Box::new(ObjectSelector::Selected),
                                    predicate: Some(CardPredicate::instant_or_sorcery()),
                                    in_zone: None,
                                },
                                CompareOp::Eq,
                                1,
                            ),
                            then: vec![Effect::TransformSource],
                            otherwise: vec![],
                        },
                    ],
                    if_declined: vec![],
                }],
            }],
            text_box: "At the beginning of your upkeep, look at the top card of your library. You may reveal that card. If an instant or sorcery card is revealed this way, transform this creature.".into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Insectile Aberration".into(),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Insect".into()],
            power: Some(3),
            toughness: Some(2),
            color_override: Some([Color::Blue].into()),
            keywords: Keywords::of(&[Keyword::Flying]),
            text_box: "Flying".into(),
            ..Default::default()
        })),
        ..Default::default()
    }
}

fn village_ironsmith() -> CardDefinition {
    let [(front_upkeep, front_text), (back_upkeep, back_text)] = werewolf_upkeeps();
    CardDefinition {
        key: "isd.village_ironsmith",
        scryfall_id: "cd5435d0-789f-4c42-8efc-165c072404a2",
        printed: PrintedCharacteristics {
            name: "Village Ironsmith".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Werewolf".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::FirstStrike]),
            abilities: vec![front_upkeep],
            text_box: format!("First strike\n{front_text}").into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Ironfang".into(),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Werewolf".into()],
            power: Some(3),
            toughness: Some(1),
            color_override: Some([Color::Red].into()),
            keywords: Keywords::of(&[Keyword::FirstStrike]),
            abilities: vec![back_upkeep],
            text_box: format!("First strike\n{back_text}").into(),
            ..Default::default()
        })),
        ..Default::default()
    }
}

fn instigator_gang() -> CardDefinition {
    let [(front_upkeep, front_text), (back_upkeep, back_text)] = werewolf_upkeeps();
    let boost_attackers = |power| {
        StaticAbility::continuous(
            StaticScope::YouControl(CardPredicate {
                attacking: true,
                ..CardPredicate::creature()
            }),
            None,
            vec![Modification::pump(power, 0)],
        )
    };
    CardDefinition {
        key: "isd.instigator_gang",
        scryfall_id: "bb90a6f1-c7f2-4c2e-ab1e-59c5c7937841",
        printed: PrintedCharacteristics {
            name: "Instigator Gang".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Werewolf".into()],
            power: Some(2),
            toughness: Some(3),
            statics: vec![boost_attackers(1)],
            abilities: vec![front_upkeep],
            text_box: format!("Attacking creatures you control get +1/+0.\n{front_text}").into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Wildblood Pack".into(),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Werewolf".into()],
            power: Some(5),
            toughness: Some(5),
            color_override: Some([Color::Red].into()),
            keywords: Keywords::of(&[Keyword::Trample]),
            statics: vec![boost_attackers(3)],
            abilities: vec![back_upkeep],
            text_box: format!("Trample\nAttacking creatures you control get +3/+0.\n{back_text}")
                .into(),
            ..Default::default()
        })),
        ..Default::default()
    }
}
