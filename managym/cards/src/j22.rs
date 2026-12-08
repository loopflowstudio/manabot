//! Jumpstart 2022.
use managym_state::ability::PaymentCost;
use managym_state::payment::How;
use managym_state::{
    ability::{
        Ability, Actor, Effect, EffectValue, ObjectSelector, Per, TargetSpec, TriggerCondition,
        TriggerSubject, TurnStep,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, CardDefinition, CardType, CardTypes,
        Keyword, Keywords, PrintedCharacteristics,
    },
    effect::Modification,
    mana::ManaCost,
    permanent::CounterKind,
    predicate::CardPredicate,
    zone::ZoneType,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        ashcoat_of_the_shadow_swarm(),
        deadly_plot(),
        lita_mechanical_engineer(),
        mild_mannered_librarian(),
    ]
}

fn ashcoat_of_the_shadow_swarm() -> CardDefinition {
    let rats = || CardPredicate::subtype("Rat");
    let text_box = "Whenever Ashcoat attacks or blocks, other Rats you control get +X/+X until end of turn, where X is the number of Rats you control.\nAt the beginning of your end step, you may mill four cards. If you do, return up to two Rat creature cards from your graveyard to your hand.";
    CardDefinition {
        key: "j22.ashcoat_of_the_shadow_swarm",
        scryfall_id: "2fce5989-a2a0-4825-b90a-a1f78659b6e0",
        printed: PrintedCharacteristics {
            name: "Ashcoat of the Shadow Swarm".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            supertypes: vec!["Legendary".into()],
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Rat".into(), "Warlock".into()],
            power: Some(3),
            toughness: Some(4),
            abilities: vec![
                Ability::Triggered {
                    condition: TriggerCondition::AnyOf(vec![
                        TriggerCondition::attacks(TriggerSubject::This, Per::Object),
                        TriggerCondition::Blocks {
                            subject: TriggerSubject::This,
                            attacker: None,
                        },
                    ]),
                    intervening_if: None,
                    program: vec![Effect::until_end_of_turn(
                        ObjectSelector::each_other_you_control(rats()),
                        Modification::ModifyPt {
                            power: ObjectSelector::each_you_control(rats()).count(),
                            toughness: ObjectSelector::each_you_control(rats()).count(),
                        },
                    )]
                    .into(),
                },
                Ability::Triggered {
                    condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                    intervening_if: None,
                    program: vec![Effect::choose_one(vec![
                        vec![
                            Effect::MillCards {
                                count: 4.into(),
                                target: None,
                                player: None,
                            },
                            Effect::SelectCards {
                                from: ObjectSelector::Zone(ZoneType::Graveyard),
                                predicate: CardPredicate {
                                    subtype: Some("Rat".into()),
                                    ..CardPredicate::creature()
                                },
                                min: 0,
                                max: 2.into(),
                                max_total_mana_value: None,
                                slots: Vec::new(),
                                max_mana_value: None,
                                may: false,
                                distinct_names: false,
                                random: false,
                                effects: vec![Effect::return_to_hand(ObjectSelector::Selected)],
                                if_declined: vec![],
                            },
                        ],
                        vec![],
                    ])]
                    .into(),
                },
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn lita_mechanical_engineer() -> CardDefinition {
    let text_box = "Vigilance\nAt the beginning of your end step, untap each other artifact creature you control.\n{3}{W}, {T}: Create a 5/5 colorless Vehicle artifact token named Zeppelin with flying and crew 3. (It has \"Tap any number of creatures you control with total power 3 or more: This token becomes an artifact creature until end of turn.\")";
    CardDefinition {
        key: "j22.lita_mechanical_engineer",
        scryfall_id: "f3a5a044-d474-43f4-95a9-e67808908e6c",
        printed: PrintedCharacteristics {
            name: "Lita, Mechanical Engineer".into(),
            mana_cost: Some(ManaCost::parse("{2}{W}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Artificer".into()],
            power: Some(3),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Vigilance]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::beginning_of(TurnStep::End, Actor::You),
                program: vec![Effect::untap(ObjectSelector::each_other_you_control(
                    CardPredicate {
                        card_type: Some(CardType::Creature),
                        card_types_any: vec![CardType::Artifact],
                        ..Default::default()
                    },
                ))]
                .into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{W}"),
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::create_tokens("token.zeppelin", 1)],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn deadly_plot() -> CardDefinition {
    let text_box = "Choose one —\n• Destroy target creature or planeswalker.\n• Return target Zombie creature card from your graveyard to the battlefield tapped.";
    CardDefinition {
        key: "j22.deadly_plot",
        scryfall_id: "9c78da23-e7ec-4a3d-9f79-09fb86993b26",
        printed: PrintedCharacteristics {
            name: "Deadly Plot".into(),
            mana_cost: Some(ManaCost::parse("{3}{B}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::choose_one(vec![
                vec![Effect::destroy(ObjectSelector::Target(
                    TargetSpec::permanent(CardPredicate {
                        card_types_any: vec![CardType::Creature, CardType::Planeswalker],
                        ..Default::default()
                    }),
                ))],
                vec![Effect::put_onto_battlefield(
                    ObjectSelector::Target(TargetSpec::graveyard_card_you_own(CardPredicate {
                        subtype: Some("Zombie".into()),
                        ..CardPredicate::creature()
                    })),
                    true,
                )],
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mild_mannered_librarian() -> CardDefinition {
    let text_box = "{3}{G}: This creature becomes a Werewolf. Put two +1/+1 counters on it and you draw a card. Activate only once.";
    CardDefinition {
        key: "j22.mild_mannered_librarian",
        scryfall_id: "3eee6f29-ef06-47f6-99af-fb0ff88f09d0",
        printed: PrintedCharacteristics {
            name: "Mild-Mannered Librarian".into(),
            mana_cost: Some(ManaCost::parse("{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into()],
            power: Some(1),
            toughness: Some(1),
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{3}{G}"),
                restrictions: ActivationRestrictions {
                    once_only: true,
                    ..Default::default()
                },
                effects: vec![
                    // "Becomes a Werewolf" replaces its creature types (CR 205.1b).
                    Effect::indefinitely(
                        ObjectSelector::This,
                        Modification::SetCreatureTypes(vec!["Werewolf".into()]),
                    ),
                    Effect::put_counters(ObjectSelector::This, CounterKind::PlusOnePlusOne, 2),
                    Effect::draw_cards(EffectValue::Fixed(1)),
                ],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
