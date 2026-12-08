//! Battle for Zendikar.
use managym_state::{
    ability::{Ability, Effect, EffectValue, ObjectSelector, PaymentCost, TargetSpec},
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, Keyword, Keywords,
        ManaAbility, PrintedCharacteristics, SacrificeCost,
    },
    mana::{Mana, ManaCost},
    payment::How,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        sure_strike(),
        felidar_cub(),
        hedron_archive(),
        vampiric_rites(),
        stasis_snare(),
        void_winnower(),
    ]
}

fn felidar_cub() -> CardDefinition {
    let text_box = "Sacrifice this creature: Destroy target enchantment.";
    CardDefinition {
        key: "bfz.felidar_cub",
        scryfall_id: "ea76a183-e15c-4968-b29d-91c074aa8681",
        printed: PrintedCharacteristics {
            name: "Felidar Cub".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Cat".into(), "Beast".into()],
            power: Some(2),
            toughness: Some(2),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Sacrificed)],
                effects: vec![Effect::destroy(ObjectSelector::Target(
                    TargetSpec::permanent(CardPredicate {
                        card_type: Some(CardType::Enchantment),
                        ..Default::default()
                    }),
                ))],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn hedron_archive() -> CardDefinition {
    let text_box = "{T}: Add {C}{C}.\n{2}, {T}, Sacrifice this artifact: Draw two cards.";
    CardDefinition {
        key: "bfz.hedron_archive",
        scryfall_id: "2519149c-f8a3-413f-b7b2-cd596970be4c",
        printed: PrintedCharacteristics {
            name: "Hedron Archive".into(),
            mana_cost: Some(ManaCost::parse("{4}")),
            types: CardTypes::new([CardType::Artifact]),
            mana_abilities: vec![ManaAbility {
                mana: Mana::parse("CC"),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                mana_cost: ManaCost::parse("{2}"),
                costs: vec![
                    PaymentCost::source(How::Tapped),
                    PaymentCost::source(How::Sacrificed),
                ],
                effects: vec![Effect::draw_cards(EffectValue::Fixed(2))],
                ..Default::default()
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn vampiric_rites() -> CardDefinition {
    let text_box = "{1}{B}, Sacrifice a creature: You gain 1 life and draw a card.";
    CardDefinition {
        key: "bfz.vampiric_rites",
        scryfall_id: "3416309a-5824-48f5-876e-00e0f180acf9",
        printed: PrintedCharacteristics {
            name: "Vampiric Rites".into(),
            mana_cost: Some(ManaCost::parse("{B}")),
            types: CardTypes::new([CardType::Enchantment]),
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::Sacrifice(SacrificeCost {
                    count: 1,
                    predicate: CardPredicate::creature(),
                    another: false,
                    attached_to_source: false,
                })],
                mana_cost: ManaCost::parse("{1}{B}"),
                effects: vec![
                    Effect::gain_life(1),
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

fn sure_strike() -> CardDefinition {
    let text_box = "Target creature gets +3/+0 and gains first strike until end of turn. (It deals combat damage before creatures without first strike.)";
    CardDefinition {
        key: "bfz.sure_strike",
        scryfall_id: "074dd176-4608-42ca-8fc3-c7040cd7b32e",
        printed: PrintedCharacteristics {
            name: "Sure Strike".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: Effect::pump_and_grant_until_end_of_turn(
                ObjectSelector::Target(TargetSpec::creature()),
                3,
                0,
                Keyword::FirstStrike,
            ),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn stasis_snare() -> CardDefinition {
    let text_box = "Flash (You may cast this spell any time you could cast an instant.)\nWhen this enchantment enters, exile target creature an opponent controls until this enchantment leaves the battlefield.";
    CardDefinition {
        key: "bfz.stasis_snare",
        scryfall_id: "ff820544-f4a3-40c4-a48e-84b5e2d06caa",
        printed: PrintedCharacteristics {
            name: "Stasis Snare".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::enters(vec![Effect::exile_until_source_leaves(
                TargetSpec::creature_opponent_controls(),
                1,
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn void_winnower() -> CardDefinition {
    use managym_state::{
        ability::Actor,
        card::{Restriction, StaticAbility, StaticRestriction, StaticScope},
        effect::Modification,
    };
    let even = CardPredicate {
        even_mana_value: true,
        ..Default::default()
    };
    let text_box = "Your opponents can't cast spells with even mana values. (Zero is even.)\nYour opponents can't block with creatures with even mana values.";
    CardDefinition {
        key: "bfz.void_winnower",
        scryfall_id: "8cbedb0a-34ca-4d42-bb43-cbea0f3c6d02",
        printed: PrintedCharacteristics {
            name: "Void Winnower".into(),
            mana_cost: Some(ManaCost::parse("{9}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Eldrazi".into()],
            power: Some(11),
            toughness: Some(9),
            statics: vec![
                StaticAbility::PlayerHas {
                    who: Actor::Opponent,
                    modification: Box::new(Modification::CantCast(Box::new(even.clone()))),
                    condition: None,
                },
                StaticAbility::Restriction(StaticRestriction {
                    scope: StaticScope::opponents_control(CardPredicate {
                        card_type: Some(CardType::Creature),
                        ..even
                    }),
                    kind: Restriction::CantBlock,
                    unless: None,
                }),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
