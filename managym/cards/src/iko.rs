//! Ikoria: Lair of Behemoths.
use managym_state::payment::How;
use managym_state::{
    ability::{
        Ability, Actor, Effect, EffectValue, LibraryEnd, ObjectSelector, PaymentCost, TargetSpec,
        TriggerCondition, TriggerSubject,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, CardDefinition, CardType, CardTypes,
        Keyword, Keywords, PrintedCharacteristics, SacrificeCost, StaticAbility, StaticScope,
        TriggeredManaAbility, TriggeredManaOutput,
    },
    effect::Modification,
    mana::ManaCost,
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        voracious_greatshark(),
        aegis_turtle(),
        bastion_of_remembrance(),
        drannith_magistrate(),
        weaponize_the_monsters(),
        fiend_artisan(),
        kinnan_bonder_prodigy(),
    ]
}

fn kinnan_bonder_prodigy() -> CardDefinition {
    let text_box = "Whenever you tap a nonland permanent for mana, add one mana of any type that permanent produced.\n{5}{G}{U}: Look at the top five cards of your library. You may put a non-Human creature card from among them onto the battlefield. Put the rest on the bottom of your library in a random order.";
    CardDefinition {
        key: "iko.kinnan_bonder_prodigy",
        scryfall_id: "63cda4a0-0dff-4edb-ae67-a2b7e2971350",
        printed: PrintedCharacteristics {
            name: "Kinnan, Bonder Prodigy".into(),
            mana_cost: Some(ManaCost::parse("{G}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Druid".into()],
            power: Some(2),
            toughness: Some(2),
            triggered_mana_abilities: vec![TriggeredManaAbility {
                who: Actor::You,
                enchanted: false,
                predicate: CardPredicate::nonland(),
                output: TriggeredManaOutput::OneProducedType,
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{5}{G}{U}"),
                effects: vec![Effect::SelectCards {
                    may: false,
                    distinct_names: false,
                    random: false,
                    from: ObjectSelector::LibraryTop(Box::new(5.into())),
                    predicate: CardPredicate::creature().and_not(CardPredicate::subtype("Human")),
                    max_total_mana_value: None,
                    exact_mana_value: None,
                    slots: Vec::new(),
                    max_mana_value: None,
                    min: 0,
                    max: 1.into(),
                    effects: vec![
                        Effect::put_onto_battlefield(ObjectSelector::Selected, false),
                        Effect::put_in_library(
                            ObjectSelector::Unselected,
                            LibraryEnd::BottomRandom,
                        ),
                    ],
                    if_declined: vec![Effect::put_in_library(
                        ObjectSelector::Unselected,
                        LibraryEnd::BottomRandom,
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

fn fiend_artisan() -> CardDefinition {
    let text_box = "This creature gets +1/+1 for each creature card in your graveyard.\n{X}{B/G}, {T}, Sacrifice another creature: Search your library for a creature card with mana value X or less, put it onto the battlefield, then shuffle. Activate only as a sorcery.";
    let bonus = ObjectSelector::graveyard(Actor::You, CardPredicate::creature()).count();
    CardDefinition {
        key: "iko.fiend_artisan",
        scryfall_id: "6cd9d800-6d31-42e2-87d2-772db0ff95ed",
        printed: PrintedCharacteristics {
            name: "Fiend Artisan".into(),
            mana_cost: Some(ManaCost::parse("{B/G}{B/G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Nightmare".into()],
            power: Some(1),
            toughness: Some(1),
            statics: vec![StaticAbility::continuous(
                StaticScope::This,
                None,
                vec![Modification::ModifyPt {
                    power: bonus.clone(),
                    toughness: bonus,
                }],
            )],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::Sacrifice(SacrificeCost {
                        count: 1,
                        predicate: CardPredicate::creature(),
                        another: true,
                        attached_to_source: false,
                    }),
                ],
                mana_cost: ManaCost::parse("{X}{B/G}"),
                restrictions: ActivationRestrictions::sorcery(),
                effects: vec![Effect::SelectCards {
                    from: ObjectSelector::Zone(ZoneType::Library),
                    predicate: CardPredicate::creature(),
                    max_total_mana_value: None,
                    exact_mana_value: None,
                    slots: Vec::new(),
                    max_mana_value: Some(Box::new(EffectValue::X)),
                    min: 0,
                    max: 1.into(),
                    may: false,
                    distinct_names: false,
                    random: false,
                    effects: vec![
                        Effect::put_onto_battlefield(ObjectSelector::Selected, false),
                        Effect::ShuffleLibrary,
                    ],
                    if_declined: vec![Effect::ShuffleLibrary],
                }],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bastion_of_remembrance() -> CardDefinition {
    let text_box = "When this enchantment enters, create a 1/1 white Human Soldier creature token.\nWhenever a creature you control dies, each opponent loses 1 life and you gain 1 life.";

    CardDefinition {
        key: "iko.bastion_of_remembrance",
        scryfall_id: "2dd354dd-939e-4b1a-8ed6-fe89a7fd64bf",
        printed: PrintedCharacteristics {
            name: "Bastion of Remembrance".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            abilities: vec![
                Ability::enters(vec![Effect::create_tokens("token.human_soldier", 1)]),
                Ability::Triggered {
                    intervening_if: None,
                    condition: TriggerCondition::dies(TriggerSubject::you_control(CardPredicate {
                        card_type: Some(CardType::Creature),
                        ..Default::default()
                    })),
                    program: vec![Effect::DrainLife {
                        amount: EffectValue::Fixed(1),
                    }]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn weaponize_the_monsters() -> CardDefinition {
    let text_box = "{2}, Sacrifice a creature: This enchantment deals 2 damage to any target.";

    CardDefinition {
        key: "iko.weaponize_the_monsters",
        scryfall_id: "68bba622-a0ab-4c0e-88b1-9120690ea5a0",
        printed: PrintedCharacteristics {
            name: "Weaponize the Monsters".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Enchantment]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    count: 1,
                    predicate: CardPredicate {
                        card_type: Some(CardType::Creature),
                        ..Default::default()
                    },
                    another: false,
                    attached_to_source: false,
                })],
                mana_cost: ManaCost::parse("{2}"),
                effects: vec![Effect::deal_damage(
                    2,
                    ObjectSelector::Target(TargetSpec::any_target()),
                )],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn drannith_magistrate() -> CardDefinition {
    let text_box = "Your opponents can't cast spells from anywhere other than their hands.";
    CardDefinition {
        key: "iko.drannith_magistrate",
        scryfall_id: "98b0a4a8-9319-451b-9b79-b0bca7a41e91",
        printed: PrintedCharacteristics {
            name: "Drannith Magistrate".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Wizard".into()],
            power: Some(1),
            toughness: Some(3),
            statics: vec![StaticAbility::PlayerHas {
                who: Actor::Opponent,
                modification: Box::new(Modification::CastOnlyFromHand),
                condition: None,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn aegis_turtle() -> CardDefinition {
    CardDefinition {
        key: "iko.aegis_turtle",
        scryfall_id: "e433e7f0-7417-4dfe-a7a4-3f222b0a835f",
        printed: PrintedCharacteristics {
            name: "Aegis Turtle".into(),
            mana_cost: Some(ManaCost::parse("{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Turtle".into()],
            power: Some(0),
            toughness: Some(5),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn voracious_greatshark() -> CardDefinition {
    let text_box = "Flash (You may cast this spell any time you could cast an instant.)\nWhen this creature enters, counter target artifact or creature spell.";
    CardDefinition {
        key: "iko.voracious_greatshark",
        scryfall_id: "1400155f-8911-45fd-aab2-998c8a28292c",
        printed: PrintedCharacteristics {
            name: "Voracious Greatshark".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Shark".into()],
            power: Some(5),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::Counter {
                    what: ObjectSelector::Target(TargetSpec::spell_matching(CardPredicate {
                        card_types_any: vec![CardType::Artifact, CardType::Creature],
                        ..Default::default()
                    })),
                    exile_if: None,
                }],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
