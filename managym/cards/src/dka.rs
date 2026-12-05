//! Dark Ascension.
use managym_cards_shared::werewolf_upkeeps;
use managym_state::ability::{
    Ability, Actor, CompareOp, Condition, Effect, EffectValue, ObjectSelector, Per, PlayerSelector,
    TargetRelation, TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject,
};
use managym_state::card::{
    CardDefinition, CardType, CardTypes, Keyword, Keywords, PrintedCharacteristics, StaticAbility,
};
use managym_state::cost_modification::{
    CastOrigin, CostChange, CostModification, CostSubject, ManaAmount,
};
use managym_state::mana::{Color, ManaCost};
use managym_state::permanent::CounterKind;
use managym_state::predicate::CardPredicate;
use managym_state::zone::ZoneType;

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        predator_ooze(),
        drogskol_reaver(),
        huntmaster_of_the_fells(),
        afflicted_deserter(),
        thalia_guardian_of_thraben(),
    ]
}

fn predator_ooze() -> CardDefinition {
    let grow = |condition| Ability::Triggered {
        condition,
        intervening_if: None,
        effects: vec![Effect::put_counters(
            ObjectSelector::This,
            CounterKind::PlusOnePlusOne,
            1,
        )],
    };
    let text_box = "Indestructible (Damage and effects that say \"destroy\" don't destroy this creature.)\nWhenever this creature attacks, put a +1/+1 counter on it.\nWhenever a creature dealt damage by this creature this turn dies, put a +1/+1 counter on this creature.";
    CardDefinition {
        key: "dka.predator_ooze",
        scryfall_id: "73c71457-f7c9-4ab4-b89d-e235e3f15e16",
        printed: PrintedCharacteristics {
            name: "Predator Ooze".into(),
            mana_cost: Some(ManaCost::parse("{G}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Ooze".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Indestructible]),
            abilities: vec![
                grow(TriggerCondition::attacks(TriggerSubject::This, Per::Object)),
                grow(TriggerCondition::dies(
                    TriggerSubject::CreatureDamagedByThis,
                )),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn drogskol_reaver() -> CardDefinition {
    CardDefinition {
        key: "dka.drogskol_reaver",
        scryfall_id: "af2d9e0b-6433-40a2-9847-9fa4e3c008c4",
        printed: PrintedCharacteristics {
            name: "Drogskol Reaver".into(),
            mana_cost: Some(ManaCost::parse("{5}{W}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Spirit".into()],
            keywords: Keywords::of(&[Keyword::Flying, Keyword::DoubleStrike, Keyword::Lifelink]),
            power: Some(3),
            toughness: Some(5),
            abilities: vec![Ability::when_you_gain_life(Effect::draw_cards(EffectValue::Fixed(1)))],
            text_box: "Flying\nDouble strike (This creature deals both first-strike and regular combat damage.)\nLifelink (Damage dealt by this creature also causes you to gain that much life.)\nWhenever you gain life, draw a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn huntmaster_of_the_fells() -> CardDefinition {
    let [(front_upkeep, front_text), (back_upkeep, back_text)] = werewolf_upkeeps();
    CardDefinition {
        key: "dka.huntmaster_of_the_fells",
        scryfall_id: "aae6fb12-b252-453b-bca7-1ea2a0d6c8dc",
        printed: PrintedCharacteristics {
            name: "Huntmaster of the Fells".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Werewolf".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::Transforms {
                        subject: TriggerSubject::This,
                        into: Some(CardPredicate {
                            named: Some("Huntmaster of the Fells".into()),
                            ..Default::default()
                        }),
                        or_enters: true,
                    },
                    intervening_if: None,
                    effects: vec![Effect::create_tokens("token.wolf", 1), Effect::gain_life(2)],
                },
                front_upkeep,
            ],
            text_box: format!("Whenever this creature enters or transforms into Huntmaster of the Fells, create a 2/2 green Wolf creature token and you gain 2 life.\n{front_text}").into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Ravager of the Fells".into(),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Werewolf".into()],
            power: Some(4),
            toughness: Some(4),
            color_override: Some([Color::Red, Color::Green].into()),
            keywords: Keywords::of(&[Keyword::Trample]),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::Transforms {
                        subject: TriggerSubject::This,
                        into: Some(CardPredicate {
                            named: Some("Ravager of the Fells".into()),
                            ..Default::default()
                        }),
                        or_enters: false,
                    },
                    intervening_if: None,
                    effects: vec![
                        Effect::TargetClause {
                            requirement: TargetRequirement::one(TargetSpec::opponent_or_planeswalker()),
                            effects: vec![],
                        },
                        Effect::TargetClause {
                            requirement: TargetRequirement {
                                relation: Some(TargetRelation::SameControllerAs(0)),
                                ..TargetRequirement::up_to(1, TargetSpec::creature())
                            },
                            effects: vec![],
                        },
                        Effect::deal_damage(2, ObjectSelector::AllTargets),
                    ],
                },
                back_upkeep,
            ],
            text_box: format!("Trample\nWhenever this creature transforms into Ravager of the Fells, it deals 2 damage to target opponent or planeswalker and 2 damage to up to one target creature that player or that planeswalker's controller controls.\n{back_text}").into(),
            ..Default::default()
        })),
        ..Default::default()
    }
}

fn afflicted_deserter() -> CardDefinition {
    let [(front_upkeep, front_text), (back_upkeep, back_text)] = werewolf_upkeeps();
    let artifact = TargetSpec::permanent(CardPredicate::card_type(CardType::Artifact));
    CardDefinition {
        key: "dka.afflicted_deserter",
        scryfall_id: "a2c044c0-3625-4bdf-9445-b462394cecae",
        printed: PrintedCharacteristics {
            name: "Afflicted Deserter".into(),
            mana_cost: Some(ManaCost::parse("{3}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Werewolf".into()],
            power: Some(3),
            toughness: Some(2),
            abilities: vec![front_upkeep],
            text_box: front_text.into(),
            ..Default::default()
        },
        back_face: Some(Box::new(PrintedCharacteristics {
            name: "Werewolf Ransacker".into(),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Werewolf".into()],
            power: Some(5),
            toughness: Some(4),
            color_override: Some([Color::Red].into()),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::Transforms {
                        subject: TriggerSubject::This,
                        into: Some(CardPredicate {
                            named: Some("Werewolf Ransacker".into()),
                            ..Default::default()
                        }),
                        or_enters: false,
                    },
                    intervening_if: None,
                    effects: vec![Effect::TargetClause {
                        requirement: TargetRequirement::one(artifact.clone()),
                        effects: vec![Effect::choose_one(vec![
                            vec![
                                Effect::destroy(ObjectSelector::Target(artifact)),
                                Effect::If {
                                    condition: Condition::compare(
                                        EffectValue::Objects {
                                            of: Box::new(ObjectSelector::Moved),
                                            in_zone: Some(ZoneType::Graveyard),
                                        },
                                        CompareOp::Gt,
                                        0,
                                    ),
                                    then: vec![Effect::DealDamageToPlayer {
                                        by: None,
                                        player: PlayerSelector::TargetController,
                                        amount: 3.into(),
                                    }],
                                    otherwise: vec![],
                                },
                            ],
                            vec![],
                        ])],
                    }],
                },
                back_upkeep,
            ],
            text_box: format!("Whenever this creature transforms into Werewolf Ransacker, you may destroy target artifact. If that artifact is put into a graveyard this way, this creature deals 3 damage to that artifact's controller.\n{back_text}").into(),
            ..Default::default()
        })),
        ..Default::default()
    }
}

fn thalia_guardian_of_thraben() -> CardDefinition {
    CardDefinition {
        key: "dka.thalia_guardian_of_thraben",
        scryfall_id: "824423ff-6441-4be6-b754-810adf9ca6a2",
        printed: PrintedCharacteristics {
            name: "Thalia, Guardian of Thraben".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(2),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::FirstStrike]),
            statics: vec![StaticAbility::CostModification(std::sync::Arc::new(
                CostModification {
                    subject: CostSubject::Spells {
                        predicate: CardPredicate::noncreature(),
                        origin: CastOrigin::Any,
                    },
                    who: Actor::AnyPlayer,
                    target: None,
                    condition: None,
                    change: CostChange::Increase(ManaAmount::Mana(ManaCost::parse("{1}"))),
                },
            ))],
            text_box: "First strike\nNoncreature spells cost {1} more to cast.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
