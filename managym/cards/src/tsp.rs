//! Time Spiral.
use managym_state::ability::PaymentCost;
use managym_state::payment::How;
use managym_state::{
    ability::{Ability, Actor, Effect, EffectValue, ObjectSelector, TargetSpec, TriggerCondition},
    card::{
        ActivatedAbilityDefinition, CardDefinition, CardType, CardTypes, EntryChoiceKind,
        PrintedCharacteristics, ReplacementEffect, StaticAbility,
    },
    mana::ManaCost,
    predicate::{CardPredicate, SourceRelation},
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![
        mystical_teachings(),
        cancel(),
        think_twice(),
        paradise_plume(),
    ]
}

fn cancel() -> CardDefinition {
    CardDefinition {
        key: "tsp.cancel",
        scryfall_id: "b4e175f7-f649-451b-9ee5-ad1140b2e8a7",
        printed: PrintedCharacteristics {
            name: "Cancel".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}{U}")),
            types: CardTypes::new([CardType::Instant]),
            spell_effects: vec![Effect::Counter {
                what: ObjectSelector::Target(TargetSpec::spell()),
                exile_if: None,
            }],
            text_box: "Counter target spell.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn think_twice() -> CardDefinition {
    let rules_text = "Draw a card.\nFlashback {2}{U} (You may cast this card from your graveyard for its flashback cost. Then exile it.)";
    CardDefinition {
        key: "tsp.think_twice",
        scryfall_id: "352d99db-de6d-4405-90ec-b144abbaa5a4",
        printed: PrintedCharacteristics {
            name: "Think Twice".into(),
            mana_cost: Some(ManaCost::parse("{1}{U}")),
            types: CardTypes::new([CardType::Instant]),
            statics: vec![StaticAbility::Flashback {
                mana: ManaCost::parse("{2}{U}"),
                extra: Vec::new(),
            }],
            spell_effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
            text_box: rules_text.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn mystical_teachings() -> CardDefinition {
    use managym_state::card::Keyword;
    CardDefinition {
key: "tsp.mystical_teachings",
scryfall_id: "a057e5f3-b6bd-4995-b990-714201f36989",
printed: PrintedCharacteristics {
name: "Mystical Teachings".into(),
mana_cost: Some(ManaCost::parse("{3}{U}")),
types: CardTypes::new([CardType::Instant]),
statics: vec![StaticAbility::Flashback { mana: ManaCost::parse("{5}{B}"), extra: Vec::new() }],
spell_effects: vec![Effect::search_library(CardPredicate { any_of: vec![
CardPredicate {card_type: Some(CardType::Instant), ..Default::default()},
CardPredicate {keyword: Some(Keyword::Flash), ..Default::default()}
], ..Default::default()}, 1.into(), vec![Effect::return_to_hand(ObjectSelector::Selected)])],
text_box: "Search your library for an instant card or a card with flash, reveal it, put it into your hand, then shuffle.\nFlashback {5}{B} (You may cast this card from your graveyard for its flashback cost. Then exile it.)".into(),
..Default::default()
},
..Default::default()
}
}

fn paradise_plume() -> CardDefinition {
    CardDefinition {
        key: "tsp.paradise_plume",
        scryfall_id: "1205ac7e-4d4e-4849-b3ae-1e4e0558fd96",
        printed: PrintedCharacteristics {
            name: "Paradise Plume".into(),
            mana_cost: Some(ManaCost::parse("{4}")),
            types: CardTypes::new([CardType::Artifact]),

            replacement_effects: vec![ReplacementEffect::AsEntersChoose {
                kind: EntryChoiceKind::Color,
                look_at_opponent_hand: false,
            }],
            abilities: vec![Ability::Triggered {
                condition: TriggerCondition::casts(
                    Actor::AnyPlayer,
                    CardPredicate::default().with_source(SourceRelation::ChosenColor),
                ),
                intervening_if: None,
                program: vec![Effect::choose_one(vec![vec![Effect::gain_life(1)], vec![]])].into(),
            }],
            activated_abilities: vec![ActivatedAbilityDefinition {
                costs: vec![PaymentCost::source(How::Tapped)],
                effects: vec![Effect::AddOneColorManaValue {
                    amount: 1.into(),
                    chosen_color: true,
                    restriction: None,
                    creature_purposes: vec![],
                }],
                ..Default::default()
            }],
            text_box: "As this artifact enters, choose a color.\nWhenever a player casts a spell of the chosen color, you may gain 1 life.\n{T}: Add one mana of the chosen color.".into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
