//! Commander Legends.
use managym_state::ability::{CastFrom, CastWindow};
use managym_state::{
    ability::{
        Ability, Aggregate, Effect, EffectValue, HistoryTurn, ObjectSelector, PlayerSelector,
        Scope, TriggerCondition, TurnCount,
    },
    card::{
        CardDefinition, CardType, CardTypes, PrintedCharacteristics, ReplacementEffect,
        StateBasedAction, StaticAbility, StaticScope,
    },
    effect::CopyException,
    mana::ManaCost,
    predicate::CardPredicate,
};

pub(super) fn cards() -> Vec<CardDefinition> {
    vec![sakashima_of_a_thousand_faces(), volcanic_torrent()]
}

/// Partner has no rules effect outside Commander and is not modeled.
fn sakashima_of_a_thousand_faces() -> CardDefinition {
    let text_box = "You may have Sakashima enter as a copy of another creature you control, except it has Sakashima's other abilities.\nThe \"legend rule\" doesn't apply to permanents you control.\nPartner (You can have two commanders if both have partner.)";
    let no_legend_rule = StaticAbility::StateBasedActionDoesntApply {
        action: StateBasedAction::LegendRule,
        scope: StaticScope::YouControl(CardPredicate::default()),
    };
    CardDefinition {
        key: "cmr.sakashima_of_a_thousand_faces",
        scryfall_id: "714c3a1f-7b30-4ed8-8f38-6176758741fb",
        printed: PrintedCharacteristics {
            name: "Sakashima of a Thousand Faces".into(),
            mana_cost: Some(ManaCost::parse("{3}{U}")),
            types: CardTypes::new([CardType::Creature]),
            supertypes: vec!["Legendary".into()],
            subtypes: vec!["Human".into(), "Rogue".into()],
            power: Some(3),
            toughness: Some(1),
            statics: vec![no_legend_rule.clone()],
            replacement_effects: vec![ReplacementEffect::EntersAsCopy {
                on: managym_state::card::EntryCopyScope::This {
                    scope: Scope::YouControl,
                    predicate: CardPredicate::creature(),
                },
                exceptions: vec![CopyException::GrantStatic(Box::new(no_legend_rule))],
                additional_counters: None,
            }],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}

fn volcanic_torrent() -> CardDefinition {
    let text_box = "Cascade (When you cast this spell, exile cards from the top of your library until you exile a nonland card that costs less. You may cast it without paying its mana cost. Put the exiled cards on the bottom in a random order.)\nVolcanic Torrent deals X damage to each creature and planeswalker your opponents control, where X is the number of spells you've cast this turn.";
    CardDefinition {
        key: "cmr.volcanic_torrent",
        scryfall_id: "eb586da6-670d-4c50-9d9b-f320f1c288d7",
        printed: PrintedCharacteristics {
            name: "Volcanic Torrent".into(),
            mana_cost: Some(ManaCost::parse("{4}{R}")),
            types: CardTypes::new([CardType::Sorcery]),
            abilities: vec![Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::YouCastThis,
                effects: vec![Effect::MayCast(CastWindow::new(CastFrom::Cascade).free())],
            }],
            spell_effects: vec![Effect::deal_damage(
                EffectValue::TurnHistory {
                    who: PlayerSelector::You,
                    count: TurnCount::SpellsCast,
                    turn: HistoryTurn::ThisTurn,
                    aggregate: Aggregate::Sum,
                },
                ObjectSelector::each(
                    Scope::OpponentsControl,
                    CardPredicate {
                        card_types_any: vec![CardType::Creature, CardType::Planeswalker],
                        ..Default::default()
                    },
                ),
            )],
            text_box: text_box.into(),
            ..Default::default()
        },
        ..Default::default()
    }
}
