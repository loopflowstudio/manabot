//! Darksteel.
use managym_state::{
    ability::{
        Ability, Aggregate, Effect, ObjectProperty, ObjectSelector, PaymentCost, TargetRequirement,
        TargetSpec, TriggerCondition, TriggerSubject,
    },
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, EntryScope,
        GraveyardMover, Keyword, Keywords, PrintedCharacteristics, Redirect, ReplacementEffect,
        SacrificeCost,
    },
    mana::ManaCost,
    permanent::CounterKind,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![darksteel_colossus(), arcbound_ravager()]
}

fn arcbound_ravager() -> CardDefinition {
    let target = TargetSpec::permanent(CardPredicate {
        card_type: Some(CardType::Artifact),
        card_types_any: vec![CardType::Creature],
        ..Default::default()
    });
    let text_box = "Sacrifice an artifact: Put a +1/+1 counter on this creature.\nModular 1 (This creature enters with a +1/+1 counter on it. When it dies, you may put its +1/+1 counters on target artifact creature.)";
    CardDefinition {
        key: "dst.arcbound_ravager",
        scryfall_id: "72c1a731-7854-42b1-8719-ac3c2a269c1f",
        printed: PrintedCharacteristics {
            name: "Arcbound Ravager".into(),
            mana_cost: Some(ManaCost::parse("{2}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Beast".into()],
            power: Some(0),
            toughness: Some(0),
            replacement_effects: vec![ReplacementEffect::EntersWithCounters {
                tapped_if: None,
                on: EntryScope::This,
                kind: CounterKind::PlusOnePlusOne,
                count: 1.into(),
                condition: None,
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    count: 1,
                    predicate: CardPredicate::card_type(CardType::Artifact),
                    another: false,
                    attached_to_source: false,
                })],
                effects: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
                ..Default::default()
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::This),
                intervening_if: None,
                program: vec![Effect::TargetClause {
                    requirement: TargetRequirement {
                        min: 0,
                        ..TargetRequirement::one(target.clone())
                    },
                    effects: vec![Effect::put_counters(
                        ObjectSelector::Target(target),
                        CounterKind::PlusOnePlusOne,
                        ObjectSelector::Triggering.property(
                            ObjectProperty::Counters(CounterKind::PlusOnePlusOne),
                            Aggregate::Sum,
                        ),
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

fn darksteel_colossus() -> CardDefinition {
    let text_box = "Trample (This creature can deal excess combat damage to the player or planeswalker it's attacking.)\nIndestructible (Damage and effects that say \"destroy\" don't destroy this creature.)\nIf Darksteel Colossus would be put into a graveyard from anywhere, reveal Darksteel Colossus and shuffle it into its owner's library instead.";
    CardDefinition {
        key: "dst.darksteel_colossus",
        scryfall_id: "cbc27b24-f085-48b0-8757-cd11fbf25b91",
        printed: PrintedCharacteristics {
            name: "Darksteel Colossus".into(),
            mana_cost: Some(ManaCost::parse("{11}")),
            types: CardTypes::new([CardType::Artifact, CardType::Creature]),
            subtypes: vec!["Golem".into()],
            power: Some(11),
            toughness: Some(11),
            keywords: Keywords::of(&[Keyword::Trample, Keyword::Indestructible]),
            replacement_effects: vec![ReplacementEffect::GraveyardInstead {
                what: GraveyardMover::This,
                to: Redirect::OwnerLibrary {
                    end: None,
                    reveal: true,
                },
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
