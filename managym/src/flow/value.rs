//! Evaluation of numeric card expressions. Each environment supplies the
//! reads it can answer, while arithmetic and composition have one meaning.

use super::game::Game;
use crate::state::{
    ability::{
        Aggregate, ArithmeticOp, EffectValue, ObjectProperty, ObjectSelector, PlayerQuantity,
        PlayerSelector,
    },
    game_object::PlayerId,
    predicate::CardPredicate,
    zone::ZoneType,
};

/// An unsupported read is `None`. A supported read with no objects or players
/// is zero, including when the source or target no longer exists.
pub(super) trait ValueEnv {
    fn property(
        &self,
        of: &ObjectSelector,
        property: ObjectProperty,
        aggregate: Aggregate,
    ) -> Option<i32>;
    fn objects(
        &self,
        of: &ObjectSelector,
        predicate: Option<&CardPredicate>,
        zone: Option<ZoneType>,
    ) -> Option<i32>;
    fn player(&self, who: &PlayerSelector, quantity: PlayerQuantity) -> Option<i32>;
    fn atom(&self, value: &EffectValue) -> Option<i32>;
}

pub(super) fn evaluate_value(env: &impl ValueEnv, value: &EffectValue) -> i32 {
    let result = read_value(env, value);
    debug_assert!(result.is_some(), "unavailable value read: {value:?}");
    result.unwrap_or(0)
}

fn read_value(env: &impl ValueEnv, value: &EffectValue) -> Option<i32> {
    match value {
        EffectValue::Fixed(value) => Some(*value),
        EffectValue::Arithmetic { op, left, right } => {
            let left = read_value(env, left)?;
            let right = read_value(env, right)?;
            Some(arithmetic(*op, left, right))
        }
        EffectValue::Scaled {
            factor,
            divisor,
            value,
        } => Some(EffectValue::scale(
            read_value(env, value)?,
            *factor,
            *divisor,
        )),
        EffectValue::Property {
            of,
            property,
            aggregate,
        } => env.property(of, *property, *aggregate),
        EffectValue::Objects {
            of,
            predicate,
            in_zone,
        } => env.objects(of, predicate.as_ref(), *in_zone),
        EffectValue::Player { who, quantity } => env.player(who, *quantity),
        _ => env.atom(value),
    }
}

fn arithmetic(op: ArithmeticOp, left: i32, right: i32) -> i32 {
    let (left, right) = (i64::from(left), i64::from(right));
    let amount = match op {
        ArithmeticOp::Add => left + right,
        ArithmeticOp::Sub => left - right,
        ArithmeticOp::Mul => left * right,
        ArithmeticOp::DivDown if right > 0 => left.div_euclid(right),
        ArithmeticOp::DivUp if right > 0 => (left + right - 1).div_euclid(right),
        ArithmeticOp::DivDown | ArithmeticOp::DivUp => 0,
        ArithmeticOp::Min => left.min(right),
        ArithmeticOp::Max => left.max(right),
    };
    amount.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

impl Game {
    pub(super) fn board_players(
        &self,
        who: &PlayerSelector,
        controller: PlayerId,
    ) -> Option<[Option<PlayerId>; 2]> {
        Some(match who {
            PlayerSelector::You => [Some(controller), None],
            PlayerSelector::EachOpponent => [Some(PlayerId(1 - controller.0)), None],
            PlayerSelector::EachPlayer => {
                [Some(self.active_player()), Some(self.non_active_player())]
            }
            _ => return None,
        })
    }

    pub(super) fn player_quantity(&self, player: PlayerId, quantity: PlayerQuantity) -> i32 {
        let history = &self.state.turn.history[player.0];
        match quantity {
            PlayerQuantity::LifeTotal => self.state.players[player.0].life,
            PlayerQuantity::StartingLife => self.state.players[player.0].starting_life,
            PlayerQuantity::LifeGainedThisTurn => history.life_gained as i32,
            PlayerQuantity::LifeLostThisTurn => history.life_lost as i32,
            PlayerQuantity::LoyaltyActivationsThisTurn => {
                history.loyalty_abilities_activated as i32
            }
            PlayerQuantity::CardsDrawnThisTurn => history.cards_drawn as i32,
            PlayerQuantity::PermanentsSacrificedThisTurn => history.permanents_sacrificed as i32,
            PlayerQuantity::SpellsCastThisTurn => {
                self.state.turn.spells_cast[player.0].len() as i32
            }
            PlayerQuantity::CardsInHand => self.state.zones.size(ZoneType::Hand, player) as i32,
        }
    }

    pub(super) fn creatures_died_this_turn(&self) -> i32 {
        self.state
            .turn
            .history
            .iter()
            .map(|history| history.creatures_died as i32)
            .sum()
    }
}

/// A chain of Matching selectors filters one underlying selection.
pub(super) fn selector_base(mut selector: &ObjectSelector) -> &ObjectSelector {
    while let ObjectSelector::Matching { of, .. } = selector {
        selector = of;
    }
    selector
}

pub(super) fn matches_selection(
    mut selector: &ObjectSelector,
    matches: &impl Fn(&CardPredicate) -> bool,
) -> bool {
    while let ObjectSelector::Matching { of, predicate } = selector {
        if !matches(predicate) {
            return false;
        }
        selector = of;
    }
    true
}

/// Bind source properties whose last known information is already final.
/// Other reads in the same expression keep their delayed timing.
pub(super) fn bind_departed_source(value: &mut EffectValue, env: &impl ValueEnv) {
    match value {
        EffectValue::Property { of, .. } if **of == ObjectSelector::This => {
            *value = EffectValue::Fixed(evaluate_value(env, value));
        }
        EffectValue::DeathCountersMinus { .. } | EffectValue::SourcePower => {
            *value = EffectValue::Fixed(evaluate_value(env, value));
        }
        EffectValue::Arithmetic { left, right, .. } => {
            bind_departed_source(left, env);
            bind_departed_source(right, env);
            if matches!(
                (left.as_ref(), right.as_ref()),
                (EffectValue::Fixed(_), EffectValue::Fixed(_))
            ) {
                *value = EffectValue::Fixed(evaluate_value(env, value));
            }
        }
        EffectValue::Scaled { value: inner, .. } => {
            bind_departed_source(inner, env);
            if matches!(inner.as_ref(), EffectValue::Fixed(_)) {
                *value = EffectValue::Fixed(evaluate_value(env, value));
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::ability::PropertyValue;
    use crate::state::{
        card::{Keyword, Keywords},
        subtype::SubtypeCategory,
    };

    #[test]
    fn effect_value_arithmetic_rounds_signed_values_and_saturates() {
        use ArithmeticOp::*;
        for (op, left, right, expected) in [
            (Add, i32::MAX, 1, i32::MAX),
            (Sub, 0, i32::MIN, i32::MAX),
            (Mul, i32::MIN, 2, i32::MIN),
            (DivDown, 5, 2, 2),
            (DivDown, -5, 2, -3),
            (DivUp, 5, 2, 3),
            (DivUp, -5, 2, -2),
            (DivDown, 5, 0, 0),
            (DivUp, 5, -2, 0),
            (Min, 13, 10, 10),
            (Max, -5, 0, 0),
        ] {
            assert_eq!(arithmetic(op, left, right), expected, "{op:?}");
        }
    }

    #[test]
    fn effect_value_aggregates_numbers_keywords_and_creature_types() {
        for (aggregate, expected) in [
            (Aggregate::Sum, -3),
            (Aggregate::Min, -4),
            (Aggregate::Max, 5),
            (Aggregate::Distinct, 2),
            (Aggregate::MostCommon, 2),
        ] {
            let numbers = [-4, 5, -4].into_iter().map(PropertyValue::Number);
            assert_eq!(aggregate.properties(numbers), expected, "{aggregate:?}");
            assert_eq!(aggregate.properties(std::iter::empty()), 0);
        }

        let keywords = || {
            [
                Keywords::of(&[Keyword::Flying, Keyword::Reach]),
                Keywords::of(&[Keyword::Flying, Keyword::Vigilance]),
            ]
            .into_iter()
            .map(PropertyValue::keywords)
        };
        assert_eq!(Aggregate::Distinct.properties(keywords()), 3);
        assert_eq!(Aggregate::MostCommon.properties(keywords()), 2);

        let creature_types = || {
            [
                PropertyValue::subtypes(
                    SubtypeCategory::Creature,
                    &["Wizard".into(), "Human".into()],
                    false,
                ),
                PropertyValue::subtypes(SubtypeCategory::Creature, &["Wizard".into()], false),
                PropertyValue::subtypes(SubtypeCategory::Creature, &[], true),
            ]
            .into_iter()
        };
        assert_eq!(Aggregate::MostCommon.properties(creature_types()), 3);
        assert_eq!(
            Aggregate::Distinct.properties(creature_types()),
            crate::state::subtype::creature_type_names().len() as i32
        );
    }
}
