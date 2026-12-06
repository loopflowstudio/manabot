//! Dominaria United.
use managym_state::ability::{
    Ability, Actor, Aggregate, Condition, Effect, EffectValue, ObjectProperty, ObjectSelector,
    PaymentCost, PlayerSelector, TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject,
};
use managym_state::card::{
    CardDefinition, CardType, CardTypes, Keyword, Keywords, PrintedCharacteristics, StaticAbility,
};
use managym_state::cost_modification::{CostModification, CostSubject};
use managym_state::effect::Modification;
use managym_state::mana::ManaCost;
use managym_state::predicate::CardPredicate;

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        bite_down(),
        garna_bloodfist_of_keld(),
        tolarian_terror(),
        micromancer(),
        pilfer(),
        balmor_battlemage_captain(),
        magnigoth_sentry(),
        resolute_reinforcements(),
        prayer_of_binding(),
        take_up_the_shield(),
    ]
}

fn garna_bloodfist_of_keld() -> CardDefinition {
    let text_box = "Whenever another creature you control dies, draw a card if it was attacking. Otherwise, Garna deals 1 damage to each opponent.";
    CardDefinition {
        key: "dmu.garna_bloodfist_of_keld",
        scryfall_id: "294c5f08-08e7-458f-8838-ff321dc5d9f2",
        printed: PrintedCharacteristics {
            name: "Garna, Bloodfist of Keld".into(),
            mana_cost: Some(ManaCost::parse("{1}{B}{R}{R}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Berserker".into()],
            power: Some(4),
            toughness: Some(3),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::dies(TriggerSubject::another_you_control(
                    CardPredicate::creature(),
                )),
                intervening_if: None,
                // Whether it was attacking is its last known information
                // (CR 603.10a), read as the ability resolves.
                program: vec![Effect::If {
                    condition: Condition::TriggeringMatches(CardPredicate {
                        attacking: true,
                        ..CardPredicate::default()
                    }),
                    then: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                    otherwise: vec![Effect::DealDamageToPlayer {
                        by: None,
                        player: PlayerSelector::EachOpponent,
                        amount: EffectValue::Fixed(1),
                    }],
                }]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn tolarian_terror() -> CardDefinition {
    let text_box = "This spell costs {1} less to cast for each instant and sorcery card in your graveyard.\nWard {2} (Whenever this creature becomes the target of a spell or ability an opponent controls, counter it unless that player pays {2}.)";
    CardDefinition {
        key: "dmu.tolarian_terror",
        scryfall_id: "42f01cba-43d4-46ad-b7a5-d7631b0e1347",
        printed: PrintedCharacteristics {
            name: "Tolarian Terror".into(),
            mana_cost: Some(ManaCost::parse("{6}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Serpent".into()],
            power: Some(5),
            toughness: Some(5),
            statics: vec![
                CostModification::reduce(
                    CostSubject::This,
                    ObjectSelector::graveyard(Actor::You, CardPredicate::instant_or_sorcery())
                        .count(),
                )
                .into(),
                StaticAbility::Ward(PaymentCost::Mana(ManaCost::parse("{2}"))),
            ],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn bite_down() -> CardDefinition {
    let text_box = "Target creature you control deals damage equal to its power to target creature or planeswalker you don't control.";
    CardDefinition {
        key: "dmu.bite_down",
        scryfall_id: "0eacd3de-b803-4322-8d88-d533761aa748",
        printed: PrintedCharacteristics {
            name: "Bite Down".into(),
            mana_cost: Some(ManaCost::parse("{1}{G}")),
            types: CardTypes::new([CardType::Instant]),
            targeting: vec![
                TargetRequirement::one(TargetSpec::creature_you_control()),
                TargetRequirement::one(TargetSpec::permanent_opponent_controls(CardPredicate {
                    card_types_any: vec![CardType::Creature, CardType::Planeswalker],
                    ..Default::default()
                })),
            ],
            spell_effects: vec![Effect::DealDamage {
                amount: ObjectSelector::Affected.property(ObjectProperty::Power, Aggregate::Sum),
                what: ObjectSelector::ClauseTarget(1),
                by: Some(ObjectSelector::ClauseTarget(0)),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn resolute_reinforcements() -> CardDefinition {
    let text_box = "Flash (You may cast this spell any time you could cast an instant.)\nWhen this creature enters, create a 1/1 white Soldier creature token.";
    CardDefinition {
        key: "dmu.resolute_reinforcements",
        scryfall_id: "3e11ad33-b9d7-43ef-840a-61955683b599",
        printed: PrintedCharacteristics {
            name: "Resolute Reinforcements".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Soldier".into()],
            power: Some(1),
            toughness: Some(1),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::create_tokens("token.soldier_1_1_w", 1)],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn magnigoth_sentry() -> CardDefinition {
    let text_box = "Reach (This creature can block creatures with flying.)";
    CardDefinition {
        key: "dmu.magnigoth_sentry",
        scryfall_id: "d939d4bc-b7e8-4ee8-b904-68f0bff0fde1",
        printed: PrintedCharacteristics {
            name: "Magnigoth Sentry".into(),
            mana_cost: Some(ManaCost::parse("{3}{G}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Treefolk".into()],
            power: Some(4),
            toughness: Some(4),
            keywords: Keywords::of(&[Keyword::Reach]),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn balmor_battlemage_captain() -> CardDefinition {
    let text_box = "Flying\nWhenever you cast an instant or sorcery spell, creatures you control get +1/+0 and gain trample until end of turn.";
    CardDefinition {
        key: "dmu.balmor_battlemage_captain",
        scryfall_id: "959ba62e-bb3a-49ad-8b1b-e787e413e5d4",
        printed: PrintedCharacteristics {
            name: "Balmor, Battlemage Captain".into(),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Bird".into(), "Wizard".into()],
            types: CardTypes::new([CardType::Creature]),
            mana_cost: Some(ManaCost::parse("{U}{R}")),
            power: Some(1),
            toughness: Some(3),
            keywords: Keywords::of(&[Keyword::Flying]),
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate::instant_or_sorcery()),
                intervening_if: None,
                program: vec![
                    Effect::until_end_of_turn(
                        ObjectSelector::each_you_control(CardPredicate::creature()),
                        Modification::pump(1, 0),
                    ),
                    Effect::until_end_of_turn(
                        ObjectSelector::each_you_control(CardPredicate::creature()),
                        Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
                    ),
                ]
                .into(),
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn pilfer() -> CardDefinition {
    let text_box = "Target opponent reveals their hand. You choose a nonland card from it. That player discards that card.";
    CardDefinition {
        key: "dmu.pilfer",
        scryfall_id: "6d872c10-4126-4130-a74a-1331ed418ca8",
        printed: PrintedCharacteristics {
            spell_effects: vec![Effect::RevealHandDiscardChosen {
                target: TargetSpec::opponent(),
                predicate: CardPredicate::nonland(),
                optional: false,
            }],
            name: "Pilfer".into(),
            types: CardTypes::new([CardType::Sorcery]),
            mana_cost: Some(ManaCost::parse("{1}{B}")),
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn micromancer() -> CardDefinition {
    let text_box = "When this creature enters, you may search your library for an instant or sorcery card with mana value 1, reveal it, put it into your hand, then shuffle.";
    CardDefinition {
        key: "dmu.micromancer",
        scryfall_id: "b21203c8-a935-4ce0-a742-148587e32145",
        printed: PrintedCharacteristics {
            name: "Micromancer".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Human".into(), "Wizard".into()],
            power: Some(3),
            toughness: Some(3),
            abilities: vec![Ability::when_enters(
                TriggerSubject::This,
                vec![Effect::choose_one(vec![
                    vec![Effect::search_library(
                        CardPredicate {
                            min_mana_value: Some(1),
                            max_mana_value: Some(1),
                            ..CardPredicate::instant_or_sorcery()
                        },
                        1.into(),
                        vec![Effect::return_to_hand(ObjectSelector::Selected)],
                    )],
                    vec![],
                ])],
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn prayer_of_binding() -> CardDefinition {
    let text_box = "Flash\nWhen this enchantment enters, exile up to one target nonland permanent an opponent controls until this enchantment leaves the battlefield. You gain 2 life.";
    CardDefinition {
        key: "dmu.prayer_of_binding",
        scryfall_id: "322f90b6-6b49-458d-9d5b-b601bfdd0af8",
        printed: PrintedCharacteristics {
            name: "Prayer of Binding".into(),
            mana_cost: Some(ManaCost::parse("{3}{W}")),
            types: CardTypes::new([CardType::Enchantment]),
            keywords: Keywords::of(&[Keyword::Flash]),
            abilities: vec![Ability::enters(vec![
                Effect::exile_until_source_leaves(
                    TargetSpec::permanent_opponent_controls(CardPredicate::nonland()),
                    0,
                ),
                Effect::gain_life(2),
            ])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn take_up_the_shield() -> CardDefinition {
    let creature = TargetSpec::creature();
    CardDefinition {
        key: "dmu.take_up_the_shield",
        scryfall_id: "851e842e-a497-4c36-90ee-8d64f806c378",
        printed: PrintedCharacteristics {
            name: "Take Up the Shield".into(),
            mana_cost: Some(ManaCost::parse("{1}{W}")),
            types: CardTypes::new([CardType::Instant]),
            targeting: vec![TargetRequirement::one(creature.clone())],
            spell_effects: vec![
                Effect::put_counters(
                    ObjectSelector::Target(creature.clone()),
                    managym_state::permanent::CounterKind::PlusOnePlusOne,
                    1,
                ),
                Effect::until_end_of_turn(
                    ObjectSelector::Target(creature),
                    Modification::AddKeywords(Keywords::of(&[
                        Keyword::Lifelink,
                        Keyword::Indestructible,
                    ])),
                ),
            ],
            text_box: "Put a +1/+1 counter on target creature. It gains lifelink and indestructible until end of turn. (Damage and effects that say \"destroy\" don't destroy it.)".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
