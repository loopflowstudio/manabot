//! Commander 2019.
use managym_state::{
    ability::{Ability, Actor, Effect, ObjectClause, ObjectSelector, TriggerCondition},
    card::{
        CardDefinition, CardType, CardTypes, Keyword, Keywords, PrintedCharacteristics,
        StaticAbility,
    },
    effect::Modification,
    mana::{Color, ManaCost},
    permanent::CounterKind,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![dockside_extortionist(), k_rrik_son_of_yawgmoth()]
}

fn dockside_extortionist() -> CardDefinition {
    let text_box = "When this creature enters, create X Treasure tokens, where X is the number of artifacts and enchantments your opponents control. (Treasure tokens are artifacts with \"{T}, Sacrifice this token: Add one mana of any color.\")";
    let artifacts_and_enchantments = CardPredicate {
        card_types_any: vec![CardType::Artifact, CardType::Enchantment],
        ..Default::default()
    };
    CardDefinition {
        key: "c19.dockside_extortionist",
        scryfall_id: "571bc9eb-8d13-4008-86b5-2e348a326d58",
        printed: PrintedCharacteristics {
            name: "Dockside Extortionist".into(),
            mana_cost: Some(ManaCost::parse("{1}{R}")),
            types: CardTypes::new([CardType::Creature]),
            subtypes: vec!["Goblin".into(), "Pirate".into()],
            power: Some(1),
            toughness: Some(2),
            abilities: vec![Ability::enters(vec![Effect::create_tokens(
                "token.treasure",
                ObjectSelector::each(ObjectClause::permanent_opponent_controls(
                    artifacts_and_enchantments,
                ))
                .count(),
            )])],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn k_rrik_son_of_yawgmoth() -> CardDefinition {
    CardDefinition {
        key: "c19.k_rrik_son_of_yawgmoth",
        scryfall_id: "3592fbe4-8588-486e-99ba-c327b0b6ba24",
        printed: PrintedCharacteristics {
            name: "K'rrik, Son of Yawgmoth".into(),
            mana_cost: Some(ManaCost::parse("{4}{B/P}{B/P}{B/P}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Phyrexian".into(), "Horror".into(), "Minion".into()],
            power: Some(2),
            toughness: Some(2),
            keywords: Keywords::of(&[Keyword::Lifelink]),
            statics: vec![StaticAbility::controller_has(Modification::PayLifeForMana(Color::Black))],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(Actor::You, CardPredicate {
                    colors_any: vec![Color::Black],
                    ..Default::default()
                }),
                intervening_if: None,
                program: vec![Effect::put_counters(
                    ObjectSelector::This,
                    CounterKind::PlusOnePlusOne,
                    1,
                )].into(),
            }],
            text_box: "({B/P} can be paid with either {B} or 2 life.)\nLifelink\nFor each {B} in a cost, you may pay 2 life rather than pay that mana.\nWhenever you cast a black spell, put a +1/+1 counter on K'rrik.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
