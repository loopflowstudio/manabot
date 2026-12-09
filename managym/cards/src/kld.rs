//! Kaladesh.
use managym_state::ability::{
    Ability, Actor, Aggregate, Condition, Effect, ObjectClause, ObjectProperty, ObjectSelector,
    PaymentCost, PlayerSelector, TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject,
};
use managym_state::ability::{CastFrom, CastWindow};
use managym_state::card::{
    ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, EntryScope, Keyword, Keywords,
    PrintedCharacteristics, ReplacementEffect, Restriction,
};
use managym_state::effect::Modification;
use managym_state::mana::{Mana, ManaCost};
use managym_state::payment::How;
use managym_state::cost_modification::{CostModification, CostSubject};
use managym_state::predicate::CardPredicate;

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        chandra_torch_of_defiance(),
        blossoming_defense(),
        cultivators_caravan(),
        dramatic_reversal(),
        fumigate(),
        noxious_gearhulk(),
        cloudblazer(),
        brazen_scourge(),
        authority_of_the_consuls(),
        veteran_motorist(),
        smugglers_copter(),
        gearseeker_serpent(),
    ]
}

fn cultivators_caravan() -> CardDefinition {
    let text_box = "{T}: Add one mana of any color.\nCrew 3 (Tap any number of creatures you control with total power 3 or more: This Vehicle becomes an artifact creature until end of turn.)";
    CardDefinition {
        key: "kld.cultivators_caravan",
        scryfall_id: "b46b3726-4bc8-4e3a-bc6d-402c81663712",
        printed: PrintedCharacteristics {
            name: "Cultivator's Caravan".into(),
            mana_cost: Some(ManaCost::parse("{3}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Vehicle".into()],
            power: Some(5),
            toughness: Some(5),
            activated_abilities: vec![
                ActivatedAbilityDefinition {
                    costs: vec![PaymentCost::source(How::Tapped)],
                    effects: vec![Effect::mana_choice(
                        ["W", "U", "B", "R", "G"].map(Mana::parse),
                    )],
                    ..Default::default()
                },
                ActivatedAbilityDefinition::crew(3),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dramatic_reversal() -> CardDefinition {
    let text_box = "Untap all nonland permanents you control.";
    CardDefinition {
        key: "kld.dramatic_reversal",
        scryfall_id: "dcb59045-2743-48ae-8063-727e551b1c41",
        printed: PrintedCharacteristics {
            name: "Dramatic Reversal".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::untap(ObjectSelector::each_you_control(
                CardPredicate::nonland(),
            ))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn fumigate() -> CardDefinition {
    let text_box = "Destroy all creatures. You gain 1 life for each creature destroyed this way.";
    CardDefinition {
        key: "kld.fumigate",
        scryfall_id: "f00f27a7-9e92-4fbf-baa8-f47a5eee48a6",
        printed: PrintedCharacteristics {
            name: "Fumigate".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}{W}")),
            types: CardTypes::new([CardType::Sorcery]),
            text_box: text_box.into(),
            spell_effects: vec![
                Effect::destroy(ObjectSelector::each(ObjectClause::creature())),
                Effect::gain_life(ObjectSelector::Moved.count()),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn noxious_gearhulk() -> CardDefinition {
    let text_box = "Menace (This creature can't be blocked except by two or more creatures.)\nWhen this creature enters, you may destroy another target creature. If a creature is destroyed this way, you gain life equal to its toughness.";
    CardDefinition {
        key: "kld.noxious_gearhulk",
        scryfall_id: "9f86e5fe-8723-4494-b4cc-b7ac3a047bd1",
        printed: PrintedCharacteristics {
            name: "Noxious Gearhulk".into(),
            mana_cost: Some(ManaCost::parse("{4}{B}{B}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Construct".into()],
            power: Some(5),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Menace]),
            abilities: vec![Ability::enters(vec![Effect::TargetClause {
                requirement: TargetRequirement::another(TargetSpec::creature()),
                effects: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::default()),
                    if_paid: vec![
                        Effect::destroy(ObjectSelector::Target(TargetSpec::creature())),
                        // Its last known toughness, only if it was destroyed.
                        Effect::If {
                            condition: Condition::Moved,
                            then: vec![Effect::gain_life(
                                ObjectSelector::Target(TargetSpec::creature())
                                    .property(ObjectProperty::Toughness, Aggregate::Sum),
                            )],
                            otherwise: vec![],
                        },
                    ],
                    if_declined: vec![],
                }],
            }])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn authority_of_the_consuls() -> CardDefinition {
    CardDefinition {
        key: "kld.authority_of_the_consuls",
        scryfall_id: "324b2f55-1e09-490e-8f7e-bfde85a91ac4",
        printed: PrintedCharacteristics {
            name: "Authority of the Consuls".into(),
            mana_cost: Some(ManaCost::parse("{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            replacement_effects: vec![ReplacementEffect::EntersTapped {
                on: EntryScope::opponents_control(CardPredicate::creature()),
            }],
            abilities: vec![Ability::when_enters(
                TriggerSubject::matching(Actor::Opponent, CardPredicate::creature(), false),
                vec![Effect::gain_life(1)],
            )],
            text_box: "Creatures your opponents control enter tapped.\nWhenever a creature an opponent controls enters, you gain 1 life.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn brazen_scourge() -> CardDefinition {
    let text_box =
        "Haste (This creature can attack and {T} as soon as it comes under your control.)";
    CardDefinition {
        key: "kld.brazen_scourge",
        scryfall_id: "68c6fbdb-7b5c-4ad0-88f5-4779deae16ce",
        printed: PrintedCharacteristics {
            name: "Brazen Scourge".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Gremlin".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Haste]),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn cloudblazer() -> CardDefinition {
    let text_box = "Flying\nWhen this creature enters, you gain 2 life and draw two cards.";
    CardDefinition {
        key: "kld.cloudblazer",
        scryfall_id: "3cb12355-abd8-4bf3-aac1-f710ac162585",
        printed: PrintedCharacteristics {
            name: "Cloudblazer".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Scout".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::gain_life(2), Effect::draw_cards(2.into())],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn chandra_torch_of_defiance() -> CardDefinition {
    let text_box = "+1: Exile the top card of your library. You may cast that card. If you don't, Chandra deals 2 damage to each opponent.\n+1: Add {R}{R}.\n−3: Chandra deals 4 damage to target creature.\n−7: You get an emblem with \"Whenever you cast a spell, this emblem deals 5 damage to any target.\"";
    let loyalty = ActivatedAbilityDefinition::loyalty;
    CardDefinition {
        key: "kld.chandra_torch_of_defiance",
        scryfall_id: "ff8086cd-b868-4f4e-823e-2635ad7ebc07",
        printed: PrintedCharacteristics {
            name: "Chandra, Torch of Defiance".into(),
            types: CardTypes::new([CardType::Planeswalker]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Chandra".into()],
            mana_cost: Some(ManaCost::parse("{2}{R}{R}")),
            loyalty: Some(4),
            text_box: text_box.into(),
            activated_abilities: vec![
                loyalty(
                    1,
                    vec![
                        Effect::exile(ObjectSelector::LibraryTop(Box::new(1.into()))),
                        Effect::MayCast(CastWindow {
                            if_none_cast: vec![Effect::deal_damage(
                                2,
                                ObjectSelector::Players(PlayerSelector::EachOpponent),
                            )],
                            ..CastWindow::new(CastFrom::Objects(ObjectSelector::Moved))
                        }),
                    ],
                ),
                loyalty(1, vec![Effect::add_mana(Mana::parse("RR"))]),
                loyalty(
                    -3,
                    vec![Effect::deal_damage(
                        4,
                        ObjectSelector::Target(TargetSpec::creature()),
                    )],
                ),
                loyalty(
                    -7,
                    vec![Effect::CreateEmblem {
                        key: "emblem.chandra_torch_of_defiance".into(),
                    }],
                ),
            ],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn veteran_motorist() -> CardDefinition {
    CardDefinition {
        key: "kld.veteran_motorist",
        scryfall_id: "3f5be9c1-cb28-42bd-b159-5548124ba8d1",
        printed: PrintedCharacteristics {
            name: "Veteran Motorist".into(),
            mana_cost: Some(ManaCost::parse("{R}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Dwarf".into(), "Pilot".into()],
            power: Some(3),
            toughness: Some(1),
            abilities: vec![
                Ability::when_enters(TriggerSubject::This, vec![Effect::Scry { count: 2 }]),
                Ability::Triggered {
                    condition: TriggerCondition::crews(TriggerSubject::This),
                    intervening_if: None,
                    program: vec![Effect::until_end_of_turn(
                        ObjectSelector::Triggering,
                        Modification::pump(1, 1),
                    )].into(),
                },
            ],
            text_box: "When this creature enters, scry 2.\nWhenever this creature crews a Vehicle, that Vehicle gets +1/+1 until end of turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn smugglers_copter() -> CardDefinition {
    use managym_state::ability::{Condition, EffectValue, Per};
    let text_box = "Flying\nWhenever this Vehicle attacks or blocks, you may draw a card. If you do, discard a card.\nCrew 1 (Tap any number of creatures you control with total power 1 or more: This Vehicle becomes an artifact creature until end of turn.)";
    CardDefinition {
        key: "kld.smugglers_copter",
        scryfall_id: "7832abb5-5107-4603-904e-491b221bd3e3",
        printed: PrintedCharacteristics {
            name: "Smuggler's Copter".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact]),
            subtypes: vec!["Vehicle".into()],
            power: Some(3),
            toughness: Some(3),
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
                program: vec![Effect::choose_one(vec![
                    vec![
                        Effect::draw_cards(1.into()),
                        // "If you do" reads the draw that happened.
                        Effect::If {
                            condition: Condition::at_least(EffectValue::CardsDrawnThisWay, 1),
                            then: vec![Effect::discard()],
                            otherwise: vec![],
                        },
                    ],
                    vec![],
                ])]
                .into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition::crew(1)],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn gearseeker_serpent() -> CardDefinition {
    CardDefinition {
        key: "kld.gearseeker_serpent",
        scryfall_id: "d32d8327-6ec2-4d43-b254-b04407612715",
        printed: PrintedCharacteristics {
            name: "Gearseeker Serpent".into(),
            mana_cost: Some(ManaCost::parse("{5}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Serpent".into()],
            power: Some(5),
            toughness: Some(6),
            statics: vec![CostModification::reduce(
                CostSubject::This,
                ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Artifact))
                    .count(),
            )
            .into()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}{U}"),
                effects: vec![Effect::until_end_of_turn(
                    ObjectSelector::This,
                    Modification::Restriction(Restriction::CantBeBlocked),
                )],
                ..Default::default()
            }],
            text_box: "Affinity for artifacts (This spell costs {1} less to cast for each artifact you control.)\n{5}{U}: This creature can't be blocked this turn.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn blossoming_defense() -> CardDefinition {
    let target = || ObjectSelector::Target(TargetSpec::creature_you_control());
    CardDefinition {
        key: "kld.blossoming_defense",
        scryfall_id: "5c026c39-b09c-408a-844f-fb5eb785862a",
        printed: PrintedCharacteristics {
            name: "Blossoming Defense".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: Effect::pump_and_grant_until_end_of_turn(
                target(),
                2,
                2,
                Keyword::Hexproof,
            ),
            text_box: "Target creature you control gets +2/+2 and gains hexproof until end of turn. (It can't be the target of spells or abilities your opponents control.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
