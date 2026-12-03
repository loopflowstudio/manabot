//! Adventures in the Forgotten Realms.
use managym_state::{
    ability::{
        Ability, Effect, EffectValue, ObjectSelector, PaymentCost, TargetSpec, TriggerSubject,
    },
    card::{
        ActivatedAbilityDefinition, ActivationRestrictions, AdditionalCost, CardDefinition,
        CardType, CardTypes, PrintedCharacteristics, SacrificeCost,
    },
    effect::Modification,
    mana::ManaCost,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        vampire_spawn(),
        deadly_dispute(),
        power_word_kill(),
        minsc_beloved_ranger(),
    ]
}

fn deadly_dispute() -> CardDefinition {
    let text_box = "As an additional cost to cast this spell, sacrifice an artifact or creature.\nDraw two cards and create a Treasure token. (It's an artifact with \"{T}, Sacrifice this token: Add one mana of any color.\")";

    CardDefinition {
        key: "afr.deadly_dispute",
        scryfall_id: "7373fe95-ad1c-44b9-8c7f-464ce8cbffc6",
        printed: PrintedCharacteristics {
            name: "Deadly Dispute".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Instant]),
            additional_costs: vec![AdditionalCost::Pay(PaymentCost::Sacrifice(SacrificeCost {
                count: 1,
                predicate: CardPredicate {
                    card_types_any: vec![CardType::Artifact, CardType::Creature],
                    ..Default::default()
                },
                another: false,
            }))],
            spell_effects: vec![
                Effect::draw_cards(EffectValue::Fixed(2)),
                Effect::create_tokens("token.treasure", 1),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn power_word_kill() -> CardDefinition {
    let text_box = "Destroy target non-Angel, non-Demon, non-Devil, non-Dragon creature.";

    CardDefinition {
        key: "afr.power_word_kill",
        scryfall_id: "395b6ce4-143f-4eed-b565-98aa3d6208ef",
        printed: PrintedCharacteristics {
            name: "Power Word Kill".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::destroy(ObjectSelector::Target(
                TargetSpec::Permanent {
                    predicate: CardPredicate {
                        none_of: vec![
                            CardPredicate::subtype("Angel"),
                            CardPredicate::subtype("Demon"),
                            CardPredicate::subtype("Devil"),
                            CardPredicate::subtype("Dragon"),
                        ],
                        card_type: Some(CardType::Creature),
                        ..Default::default()
                    },
                },
            ))],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn vampire_spawn() -> CardDefinition {
    let text_box = "When this creature enters, each opponent loses 2 life and you gain 2 life.";
    CardDefinition {
        key: "afr.vampire_spawn",
        scryfall_id: "b8975c72-b2ec-4c5f-86a4-4e1e3bb41c15",
        printed: PrintedCharacteristics {
            name: "Vampire Spawn".into(),
            mana_cost: Some(ManaCost::parse("{2}{B}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Vampire".into()],
            power: Some(2),
            toughness: Some(3),
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::DrainLife {
                    amount: EffectValue::Fixed(2),
                }],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn minsc_beloved_ranger() -> CardDefinition {
    CardDefinition {
        key: "afr.minsc_beloved_ranger",
        scryfall_id: "72405607-a60e-42af-b523-64008d3f89b9",
        printed: PrintedCharacteristics {
            name: "Minsc, Beloved Ranger".into(),
            mana_cost: Some(ManaCost::parse("{R}{G}{W}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Ranger".into()],
            power: Some(3),
            toughness: Some(3),

            abilities: vec![Ability::enters(vec![Effect::create_tokens("token.boo", 1)])],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{X}"),
                restrictions: ActivationRestrictions {
                    sorcery_timing: true,
                    ..Default::default()
                },
                effects: vec![
                    Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::CreatureYouControl),
                        Modification::SetBasePt {
                            power: Some(EffectValue::X),
                            toughness: Some(EffectValue::X),
                        },
                    ),
                    Effect::until_end_of_turn(
                        ObjectSelector::Target(TargetSpec::CreatureYouControl),
                        Modification::AddSubtypes(vec!["Giant".into()]),
                    ),
                ],
                ..Default::default()
            }],
            text_box: "When Minsc enters, create Boo, a legendary 1/1 red Hamster creature token with trample and haste.\n{X}: Until end of turn, target creature you control has base power and toughness X/X and becomes a Giant in addition to its other types. Activate only as a sorcery.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
