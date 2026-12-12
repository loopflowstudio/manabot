//! Evaluation of numeric card expressions. Each environment supplies the
//! reads it can answer, while arithmetic and composition have one meaning.

use super::game::Game;
use crate::state::{
    ability::{
        Aggregate, ArithmeticOp, EffectValue, ObjectProperty, ObjectSelector, PlayerQuantity,
        PlayerSelector, ValueNeeds,
    },
    game_object::{PlayerId, Target},
    mana::Colors,
    predicate::CardPredicate,
    zone::ZoneType,
};

/// An event can bind a triggering context without naming a target.
#[derive(Clone, Copy)]
pub(crate) struct TriggeringContext(pub Option<Target>);

/// An unsupported read is `None`. A supported read with no objects or players
/// is zero, including when the source or target no longer exists.
pub(super) trait ValueEnv {
    fn bindings(&self) -> ValueNeeds;
    fn property(
        &self,
        of: &ObjectSelector,
        property: ObjectProperty,
        aggregate: Aggregate,
    ) -> Option<i32>;
    fn objects(&self, of: &ObjectSelector, zone: Option<ZoneType>) -> Option<i32>;
    // Player quantities and turn records come from the game in every context.
    // The environment supplies the players its bindings select.
    fn game(&self) -> &Game;
    fn players(&self, who: &PlayerSelector) -> Option<impl Iterator<Item = PlayerId>>;
    fn player_quantity(&self, player: PlayerId, quantity: PlayerQuantity) -> i32 {
        self.game().player_quantity(player, quantity)
    }
    fn distinct_permanent_names(&self, predicate: &CardPredicate) -> usize;
    fn most_permanents_sharing_name(&self, predicate: &CardPredicate) -> usize;
    fn entered_permanents(&self, predicate: &CardPredicate, another: bool) -> usize;
    fn attacked_creatures(&self, predicate: &CardPredicate) -> usize;
    fn atom(&self, value: &EffectValue) -> Option<i32>;
}

impl Game {
    /// Devotion (CR 700.5): the symbols of `colors` in the mana costs of the
    /// player's permanents, read from their copiable faces. Back faces,
    /// face-down permanents and tokens that aren't copies have no mana cost.
    fn devotion(&self, player: PlayerId, colors: &Colors) -> i32 {
        self.iter_battlefield_permanents(player)
            .map(|id| self.live_permanent(id).object)
            .filter(|&object| !self.state[object].is_face_down())
            .filter_map(|object| self.copiable_printed(object).mana_cost.as_ref())
            .map(|cost| cost.symbols_of(colors) as i32)
            .sum()
    }
}

/// Recognize a color count over the controller's entire battlefield.
pub(super) fn color_count_predicate(
    of: &ObjectSelector,
    property: ObjectProperty,
    aggregate: Aggregate,
) -> Option<&CardPredicate> {
    if property != ObjectProperty::Colors || aggregate != Aggregate::Distinct {
        return None;
    }
    of.as_each_you_control()
        .filter(|predicate| **predicate == CardPredicate::default())
}

pub(super) fn evaluate_value(env: &impl ValueEnv, value: &EffectValue) -> i32 {
    let result = read_value(env, value);
    debug_assert!(result.is_some(), "unavailable value read: {value:?}");
    result.unwrap_or(0)
}

pub(super) fn read_value(env: &impl ValueEnv, value: &EffectValue) -> Option<i32> {
    if !value.needs().fits(env.bindings()) {
        return None;
    }
    read_bound_value(env, value)
}

fn read_bound_value(env: &impl ValueEnv, value: &EffectValue) -> Option<i32> {
    match value {
        EffectValue::Fixed(value) => Some(*value),
        EffectValue::Arithmetic { op, left, right } => {
            let left = read_bound_value(env, left)?;
            let right = read_bound_value(env, right)?;
            Some(arithmetic(*op, left, right))
        }
        EffectValue::Property {
            of,
            property,
            aggregate,
        } => env.property(of, *property, *aggregate),
        EffectValue::Objects { of, in_zone } => env.objects(of, *in_zone),
        EffectValue::GraveyardsAtLeast { cards } => {
            let game = env.game();
            Some(
                game.state
                    .players
                    .iter()
                    .enumerate()
                    .filter(|(seat, _)| {
                        game.state
                            .zones
                            .zone_objects(ZoneType::Graveyard, PlayerId(*seat))
                            .len()
                            >= usize::from(*cards)
                    })
                    .count() as i32,
            )
        }
        EffectValue::Devotion { who, colors } => Some(
            env.players(who)?
                .map(|player| env.game().devotion(player, colors))
                .sum(),
        ),
        EffectValue::Player { who, quantity } => Some(
            env.players(who)?
                .map(|player| env.player_quantity(player, *quantity))
                .sum(),
        ),
        EffectValue::TurnHistory {
            who,
            count,
            turn,
            aggregate,
        } => {
            let turn_state = &env.game().state.turn;
            Some(
                aggregate.evaluate(
                    env.players(who)?
                        .map(|player| turn_state.count(player, *turn, *count) as i32),
                ),
            )
        }
        EffectValue::MostPermanentsSharingName(predicate) => {
            Some(env.most_permanents_sharing_name(predicate) as i32)
        }
        EffectValue::DistinctPermanentNames(predicate) => {
            Some(env.distinct_permanent_names(predicate) as i32)
        }
        EffectValue::PermanentsEnteredThisTurn { predicate, another } => {
            Some(env.entered_permanents(predicate, *another) as i32)
        }
        EffectValue::AttackedThisTurn(predicate) => Some(env.attacked_creatures(predicate) as i32),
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
        ArithmeticOp::Rem if right > 0 => left.rem_euclid(right),
        ArithmeticOp::DivDown | ArithmeticOp::DivUp | ArithmeticOp::Rem => 0,
        ArithmeticOp::Min => left.min(right),
        ArithmeticOp::Max => left.max(right),
        ArithmeticOp::Pow if right < 0 => 0,
        ArithmeticOp::Pow => left.saturating_pow(right as u32),
    };
    amount.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

impl Game {
    pub(super) fn player_quantity(&self, player: PlayerId, quantity: PlayerQuantity) -> i32 {
        match quantity {
            PlayerQuantity::LifeTotal => self.state.players[player.0].life,
            PlayerQuantity::Speed => self.state.players[player.0].speed as i32,
            PlayerQuantity::StartingLife => self.state.players[player.0].starting_life,
            PlayerQuantity::CardsInHand => self.hand_size(player),
            PlayerQuantity::CardsInLibrary => {
                self.state.zones.size(ZoneType::Library, player) as i32
            }
            PlayerQuantity::CardsInGraveyard => {
                self.state.zones.size(ZoneType::Graveyard, player) as i32
            }
            PlayerQuantity::ExtraTurnsBegun => {
                i32::from(self.state.turn.extra_turns_begun[player.0])
            }
            PlayerQuantity::TurnsTaken => self.state.turn.own_turn_round(player.0) as i32,
        }
    }
}

pub(super) fn matches_mana_value(
    exact: Option<i32>,
    max: Option<i32>,
    read: impl FnOnce() -> i32,
) -> bool {
    if exact.is_none() && max.is_none() {
        return true;
    }
    let value = read();
    exact.is_none_or(|exact| value == exact) && max.is_none_or(|max| value <= max)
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
    while let ObjectSelector::Matching { of, predicate, .. } = selector {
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
        EffectValue::Arithmetic { op, left, right } => {
            bind_departed_source(left, env);
            bind_departed_source(right, env);
            if let (EffectValue::Fixed(l), EffectValue::Fixed(r)) = (&**left, &**right) {
                *value = EffectValue::Fixed(arithmetic(*op, *l, *r));
            }
        }
        _ => {}
    }
}

#[cfg(test)]
pub(super) fn assert_read_availability(env: &impl ValueEnv, bindings: ValueNeeds) {
    use crate::agent::ability_description::value_tests::effect_value_witnesses;

    let each_with_bound = ObjectSelector::Each {
        clause: Box::new(crate::state::ability::ObjectClause::permanent(
            CardPredicate::default(),
        )),
        controller: None,
        except: None,
        max_mana_value: Some(Box::new(ObjectSelector::Affected.count())),
        exact_mana_value: None,
        max_toughness: None,
    };
    let extra = [
        ObjectSelector::Affected.count(),
        ObjectSelector::Attached.property(ObjectProperty::Power, Aggregate::Sum),
        ObjectSelector::Triggering.count(),
        ObjectSelector::each_you_control(CardPredicate::namesake()).count(),
        each_with_bound.count(),
        EffectValue::player(
            PlayerSelector::TriggeringPlayer,
            PlayerQuantity::CardsInHand,
        ),
        ObjectSelector::Triggering
            .count()
            .times(ObjectSelector::Affected.count()),
    ];
    for value in effect_value_witnesses()
        .into_iter()
        .map(|(value, _, _)| value)
        .chain(extra)
    {
        assert_eq!(
            read_value(env, &value).is_some(),
            value.needs().fits(bindings),
            "{value:?} in {bindings:?}"
        );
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
            (Pow, 2, 0, 1),
            (Pow, 2, -1, 0),
            (Pow, 2, 5, 32),
            (Pow, 2, 31, i32::MAX),
            (Pow, -2, 63, i32::MIN),
            (Pow, -2, 65, i32::MIN),
            (Pow, -2, 64, i32::MAX),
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
            .map(|keywords| PropertyValue::keywords(keywords, None))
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
