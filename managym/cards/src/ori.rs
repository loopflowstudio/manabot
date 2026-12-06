//! Magic Origins.
use managym_state::ability::Modes;
use managym_state::ability::PaymentCost;
use managym_state::ability::TriggerProgram;
use managym_state::ability::{
    Ability, Actor, CompareOp, Condition, Effect, EffectValue, ObjectSelector, Per, TargetSpec,
    TriggerCondition, TriggerSubject, TurnStep,
};
use managym_state::card::{
    ActivatedAbilityDefinition, AdditionalCost, CardDefinition, CardType, CardTypes, Keyword,
    Keywords, PrintedCharacteristics, StaticAbility, StaticScope,
};
use managym_state::effect::Modification;
use managym_state::mana::{Color, Mana, ManaCost, SpendEffect};
use managym_state::payment::How;
use managym_state::predicate::CardPredicate;
use std::sync::Arc;

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        dwynen_gilt_leaf_daen(),
        joraga_invocation(),
        dwynens_elite(),
        boggart_brute(),
        demonic_pact(),
        harbinger_of_the_tides(),
        elemental_bond(),
        pyromancers_goggles(),
        skyraker_giant(),
        sphinx_s_tutelage(),
    ]
}

fn sphinx_s_tutelage() -> CardDefinition {
    CardDefinition {
        key: "ori.sphinx_s_tutelage",
        scryfall_id: "4d90c3b0-f958-4a15-94a1-9bf1b0a9ac2a",
        printed: PrintedCharacteristics {
            name: "Sphinx's Tutelage".into(),
            mana_cost: Some(ManaCost::parse("{2}{U}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::Draws {
                    who: Actor::You,
                    nth: None,
                },
                intervening_if: None,
                program: vec![Effect::RepeatWhile {
                    effects: vec![Effect::MillCards {
                        count: EffectValue::Fixed(2),
                        target: Some(TargetSpec::opponent()),
                        player: None,
                    }],
                    condition: Condition::ObjectsShareColor {
                        of: Box::new(ObjectSelector::Matching {
                            of: Box::new(ObjectSelector::CardsThisWay),
                            predicate: CardPredicate::nonland(),
                        }),
                    },
                }].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}{U}"),
                effects: vec![Effect::draw_cards(1.into()), Effect::discard()],
                ..Default::default()
            }],
            text_box: "Whenever you draw a card, target opponent mills two cards. If two nonland cards that share a color were milled this way, repeat this process.\n{5}{U}: Draw a card, then discard a card.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn boggart_brute() -> CardDefinition {
    let text_box = "Menace (This creature can't be blocked except by two or more creatures.)";

    CardDefinition {
        key: "ori.boggart_brute",
        scryfall_id: "9d735ebf-61a4-4507-9399-6d32c8903ded",
        printed: PrintedCharacteristics {
            name: "Boggart Brute".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Warrior".into()],
            power: Some(3),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Menace]),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn elemental_bond() -> CardDefinition {
    let text_box = "Whenever a creature you control with power 3 or greater enters, draw a card.";
    CardDefinition {
        key: "ori.elemental_bond",
        scryfall_id: "554a8769-c840-4c9d-9959-b075c174457b",
        printed: PrintedCharacteristics {
            name: "Elemental Bond".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::another_you_control(CardPredicate {
                        min_power: Some(3),
                        ..CardPredicate::creature()
                    }),
                    per: managym_state::ability::Per::Object,
                },
                program: vec![Effect::draw_cards(EffectValue::Fixed(1))].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn pyromancers_goggles() -> CardDefinition {
    let text_box = "{T}: Add {R}. When that mana is spent to cast a red instant or sorcery spell, copy that spell and you may choose new targets for the copy.";
    let effect = SpendEffect::CopySpell {
        spell: Arc::new(CardPredicate {
            colors_any: vec![Color::Red],
            ..CardPredicate::instant_or_sorcery()
        }),
    };
    CardDefinition {
        key: "ori.pyromancers_goggles",
        scryfall_id: "1163ce9f-cf22-422e-a4b5-0240b88e2816",
        printed: PrintedCharacteristics {
            name: "Pyromancer's Goggles".into(),
            mana_cost: Some(ManaCost::parse("{5}")),
            types: CardTypes::new([CardType::Artifact]),
            supertypes: vec!["Legendary".into()],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::add_mana(Mana::of_class(
                    effect.into(),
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

fn demonic_pact() -> CardDefinition {
    CardDefinition {
        key: "ori.demonic_pact",
        scryfall_id: "82c04014-91f9-4197-b4b4-f62c4739a5c2",
        printed: PrintedCharacteristics {
            name: "Demonic Pact".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            text_box: "At the beginning of your upkeep, choose one that hasn't been chosen —\n• This enchantment deals 4 damage to any target and you gain 4 life.\n• Target opponent discards two cards.\n• Draw two cards.\n• You lose the game.".into(),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::beginning_of(TurnStep::Upkeep, Actor::You),
                intervening_if: None,
                program: TriggerProgram::Modes(Modes {
                    min: 0,
                    up_to: None,
                    unchosen: true,
                    when_kicked: None,
                    modes: vec![
                        vec![Effect::deal_damage(4, ObjectSelector::Target(TargetSpec::any_target())), Effect::gain_life(4)],
                        vec![Effect::Discard { what: ObjectSelector::Target(TargetSpec::opponent()), count: 2 }],
                        vec![Effect::draw_cards(EffectValue::Fixed(2))],
                        vec![Effect::LoseGame],
                    ],
                }),
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dwynens_elite() -> CardDefinition {
    let text_box = "When this creature enters, if you control another Elf, create a 1/1 green Elf Warrior creature token.";
    CardDefinition {
        key: "ori.dwynens_elite",
        scryfall_id: "c203722b-3f16-4b6c-9b2e-18169d3f80c9",
        printed: PrintedCharacteristics {
            name: "Dwynen's Elite".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Elf".into(), "Warrior".into()],
            power: Some(2),
            toughness: Some(2),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: managym_state::ability::Per::Object,
                },
                intervening_if: Some(Condition::compare(
                    ObjectSelector::each_other_you_control(CardPredicate::subtype("Elf")).count(),
                    CompareOp::Ge,
                    1,
                )),
                program: vec![Effect::create_tokens("token.elf_warrior_1_1_g", 1)].into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn skyraker_giant() -> CardDefinition {
    let text_box = "Reach (This creature can block creatures with flying.)";
    CardDefinition {
        key: "ori.skyraker_giant",
        scryfall_id: "c5f0d87a-8f37-4598-9106-c3545dadf6fd",
        printed: PrintedCharacteristics {
            name: "Skyraker Giant".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Giant".into()],
            power: Some(4),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Reach]),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn harbinger_of_the_tides() -> CardDefinition {
    let text = "You may cast this spell as though it had flash if you pay {2} more to cast it. (You may cast it any time you could cast an instant.)\nWhen this creature enters, you may return target tapped creature an opponent controls to its owner's hand.";
    let target = TargetSpec::permanent_opponent_controls(CardPredicate {
        tapped: true,
        ..CardPredicate::creature()
    });
    CardDefinition {
        key: "ori.harbinger_of_the_tides",
        scryfall_id: "94ca53de-cffb-4740-b318-a4ebfb3a31af",
        printed: PrintedCharacteristics {
            name: "Harbinger of the Tides".into(),
            mana_cost: Some(ManaCost::parse("{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Merfolk".into(), "Wizard".into()],
            power: Some(2),
            toughness: Some(2),
            text_box: text.into(),
            additional_costs: vec![AdditionalCost::FlashSurcharge(ManaCost::parse("{2}"))],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: managym_state::ability::Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: managym_state::ability::TargetRequirement::one(target.clone()),
                    effects: vec![Effect::select_cards(
                        ObjectSelector::Target(target),
                        CardPredicate::default(),
                        0,
                        EffectValue::Fixed(1),
                        vec![Effect::return_to_hand(ObjectSelector::Selected)],
                        vec![],
                    )],
                }]
                .into(),
            }],
            ..Default::default()
        },
        ..Default::default()
    }
}

fn joraga_invocation() -> CardDefinition {
    let text_box = "Each creature you control gets +3/+3 until end of turn and must be blocked this turn if able.";
    CardDefinition {
        key: "ori.joraga_invocation",
        scryfall_id: "65c89431-0881-4aa6-ac15-d4c13b075273",
        printed: PrintedCharacteristics {
            name: "Joraga Invocation".into(),
            mana_cost: Some(ManaCost::parse("{4}{G}{G}")),
            types: CardTypes::new([CardType::Sorcery]),
            spell_effects: vec![
                Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate::creature()),
                    Modification::pump(3, 3),
                ),
                Effect::until_end_of_turn(
                    ObjectSelector::each_you_control(CardPredicate::creature()),
                    Modification::MustBeBlocked,
                ),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn dwynen_gilt_leaf_daen() -> CardDefinition {
    let elf = CardPredicate::subtype("Elf");
    let text_box = "Reach (This creature can block creatures with flying.)\nOther Elf creatures you control get +1/+1.\nWhenever Dwynen attacks, you gain 1 life for each attacking Elf you control.";
    CardDefinition {
        key: "ori.dwynen_gilt_leaf_daen",
        scryfall_id: "91c143a9-c642-425a-a469-a9d158e43c21",
        printed: PrintedCharacteristics {
            name: "Dwynen, Gilt-Leaf Daen".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Elf".into(), "Warrior".into()],
            power: Some(3),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Reach]),
            statics: vec![StaticAbility::continuous(
                StaticScope::other_you_control(CardPredicate {
                    card_type: Some(CardType::Creature),
                    ..elf.clone()
                }),
                None,
                vec![Modification::pump(1, 1)],
            )],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                intervening_if: None,
                program: vec![Effect::gain_life(
                    ObjectSelector::each_you_control(CardPredicate {
                        attacking: true,
                        ..elf
                    })
                    .count(),
                )]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
