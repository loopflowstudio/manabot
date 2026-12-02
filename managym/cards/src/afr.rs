//! Adventures in the Forgotten Realms.
use managym_state::{
    ability::{Ability, Effect, EffectValue, ObjectSelector, TargetSpec, TriggerSubject},
    card::{
        AdditionalCost, CardDefinition, CardType, CardTypes, PrintedCharacteristics, SacrificeCost,
    },
    mana::ManaCost,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![vampire_spawn(), deadly_dispute(), power_word_kill()]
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
            additional_costs: vec![AdditionalCost::Sacrifice(Box::new(SacrificeCost {
                predicate: CardPredicate {
                    card_types_any: vec![CardType::Artifact, CardType::Creature],
                    ..Default::default()
                },
                another: false,
                or_mana: None,
            }))],
            spell_effects: vec![
                Effect::DrawCards {
                    count: EffectValue::Fixed(2),
                },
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
