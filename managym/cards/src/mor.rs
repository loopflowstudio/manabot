//! Morningtide.
use managym_state::cost_modification::{CastOrigin, CostModification, CostSubject};
use managym_state::{
    ability::{
        Ability, Actor, Aggregate, CompareOp, Condition, Effect, ObjectProperty, ObjectSelector,
        PaymentCost, TargetSpec, TriggerCondition,
    },
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, Keyword, Keywords,
        PrintedCharacteristics, SourceQuality, StaticAbility,
    },
    effect::Modification,
    mana::{Color, ManaCost},
    permanent::CounterKind,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        ballyrush_banneret(),
        taurean_mauler(),
        kindled_fury(),
        negate(),
        chameleon_colossus(),
    ]
}

fn negate() -> CardDefinition {
    CardDefinition {
        key: "mor.negate",
        scryfall_id: "5a501252-e722-4ebf-bcf7-f53a42745fa7",
        printed: PrintedCharacteristics {
            name: "Negate".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Counter {
                what: ObjectSelector::Target(TargetSpec::spell_matching(
                    CardPredicate::noncreature(),
                )),
                exile_if: None,
            }],
            text_box: "Counter target noncreature spell.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn kindled_fury() -> CardDefinition {
    let text_box = "Target creature gets +1/+0 and gains first strike until end of turn. (It deals combat damage before creatures without first strike.)";
    CardDefinition {
        key: "mor.kindled_fury",
        scryfall_id: "993956c9-30d8-41ee-84c2-c06d0512aea4",
        printed: PrintedCharacteristics {
            name: "Kindled Fury".into(),
            mana_cost: Some(ManaCost::parse("{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: Effect::pump_and_grant_until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                1,
                0,
                Keyword::FirstStrike,
            ),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn ballyrush_banneret() -> CardDefinition {
    CardDefinition {
        key: "mor.ballyrush_banneret",
        scryfall_id: "a029814e-d84d-43e5-b483-e918871b3333",
        printed: PrintedCharacteristics {
            name: "Ballyrush Banneret".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Kithkin".into(), "Soldier".into()],
            power: Some(2),
            toughness: Some(1),
            statics: vec![StaticAbility::CostModification(std::sync::Arc::new(
                CostModification::reduce(
                    CostSubject::Spells {
                        predicate: CardPredicate {
                            subtypes_any: vec!["Kithkin".into(), "Soldier".into()],
                            ..Default::default()
                        },
                        origin: CastOrigin::Any,
                    },
                    1,
                ),
            ))],
            text_box: "Kithkin spells and Soldier spells you cast cost {1} less to cast.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn taurean_mauler() -> CardDefinition {
    let text_box = "Changeling (This card is every creature type.)\nWhenever an opponent casts a spell, you may put a +1/+1 counter on this creature.";
    CardDefinition {
        key: "mor.taurean_mauler",
        scryfall_id: "d50b5df1-b658-4df0-900e-79c44599b93e",
        printed: PrintedCharacteristics {
            name: "Taurean Mauler".into(),
            mana_cost: Some(ManaCost::parse("{2}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Shapeshifter".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Changeling]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::Opponent, CardPredicate::default()),
                intervening_if: None,
                effects: vec![Effect::OptionalPayment {
                    cost: PaymentCost::Mana(ManaCost::default()),
                    if_paid: vec![Effect::put_counters(
                        ObjectSelector::This,
                        CounterKind::PlusOnePlusOne,
                        1,
                    )],
                    if_declined: vec![],
                }],
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn chameleon_colossus() -> CardDefinition {
    CardDefinition {
        key: "mor.chameleon_colossus",
        scryfall_id: "5459f1e6-7019-427d-9e2d-e494b3cd52d2",
        printed: PrintedCharacteristics {
            name: "Chameleon Colossus".into(),
            mana_cost: Some(ManaCost::parse("{2}{G}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Shapeshifter".into()],
            power: Some(4),
            toughness: Some(4),

            keywords: Keywords::of(&[Keyword::Changeling]),
            statics: vec![StaticAbility::Protection(SourceQuality::Color(Color::Black))],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}{G}{G}"),
                effects: vec![Effect::If {
                    // CR 107.1b floors the bonus, not the creature's power.
                    condition: Condition::compare(ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum), CompareOp::Gt, 0),
                    then: vec![Effect::until_end_of_turn(
                        ObjectSelector::This,
                        Modification::ModifyPt {
                            power: ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
                            toughness: ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
                        },
                    )],
                    otherwise: vec![],
                }],
                ..Default::default()
            }],
            text_box: "Changeling (This card is every creature type.)\nProtection from black\n{2}{G}{G}: This creature gets +X/+X until end of turn, where X is its power.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
