//! Modifiers applied when announcing a spell or an activated ability.

use std::sync::Arc;

use crate::{
    ability::{
        Actor, Condition, EffectValue, ObjectProperty, ObjectSelector, PlayerQuantity,
        PlayerSelector, Whose,
    },
    card::StaticAbility,
    mana::ManaCost,
    predicate::CardPredicate,
    zone::ZoneType,
};

#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
pub struct CostModification {
    pub subject: CostSubject,
    #[author(default = Actor::You)]
    #[serde(skip_serializing_if = "Actor::is_you")]
    pub who: Actor,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target: Option<CostTarget>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub condition: Option<Condition>,
    pub change: CostChange,
}

impl CostModification {
    fn new(subject: CostSubject, change: CostChange) -> Self {
        Self {
            subject,
            who: Actor::You,
            target: None,
            condition: None,
            change,
        }
    }

    pub fn increase(subject: CostSubject, amount: impl Into<ManaAmount>) -> Self {
        Self::new(subject, CostChange::Increase(amount.into()))
    }

    pub fn reduce(subject: CostSubject, amount: impl Into<ManaAmount>) -> Self {
        Self::reduce_with_floor(subject, amount, 0)
    }

    /// The floor limits what this reduction can remove from the cost.
    pub fn reduce_with_floor(
        subject: CostSubject,
        amount: impl Into<ManaAmount>,
        minimum_mana: u8,
    ) -> Self {
        Self::new(
            subject,
            CostChange::Reduce {
                amount: amount.into(),
                minimum_mana,
            },
        )
    }

    pub fn alternative(subject: CostSubject, cost: ManaCost) -> Self {
        Self::new(subject, CostChange::Alternative(cost))
    }

    pub fn loyalty(subject: CostSubject, adjustment: i32) -> Self {
        Self::new(subject, CostChange::Loyalty(adjustment))
    }

    pub fn who(mut self, who: Actor) -> Self {
        self.who = who;
        self
    }

    pub fn when(mut self, condition: Condition) -> Self {
        self.condition = Some(condition);
        self
    }

    pub fn if_targets(mut self, target: CostTarget) -> Self {
        self.target = Some(target);
        self
    }

    /// Whether moving a card out of `from` and onto the stack (CR 601.2a)
    /// can change this modifier's condition or amount. Only fixed amounts,
    /// counts of permanents or of cards in other zones, unfiltered color
    /// counts among permanents, player quantities other than the moved-from
    /// zone's size (speed, life, turns) and max speed are known not to change;
    /// anything else (such as power/toughness, which CDAs like Maro can tie to
    /// hand size) may.
    pub fn reads_cast_move(&self, from: ZoneType) -> bool {
        let amount = match &self.change {
            CostChange::Increase(amount) | CostChange::Reduce { amount, .. } => match amount {
                ManaAmount::Generic(value) => value_reads_zones(value, [from, ZoneType::Stack]),
                ManaAmount::Mana(_) => false,
            },
            CostChange::Alternative(_) | CostChange::Loyalty(_) => false,
        };
        amount
            || self
                .condition
                .as_ref()
                .is_some_and(|condition| condition_reads_zones(condition, [from, ZoneType::Stack]))
    }
}

fn value_reads_zones(value: &EffectValue, zones: [ZoneType; 2]) -> bool {
    match value {
        EffectValue::Fixed(_) => false,
        EffectValue::PermanentsEnteredThisTurn { .. } | EffectValue::AttackedThisTurn(_) => false,
        EffectValue::DistinctPermanentNames(predicate)
        | EffectValue::MostPermanentsSharingName(predicate) => {
            predicate.source_relation.is_some() || zones.contains(&ZoneType::Battlefield)
        }
        EffectValue::Objects { of, in_zone: None } => match of.as_ref() {
            ObjectSelector::Each {
                clause,
                except: None,
                max_mana_value: None,
                exact_mana_value: None,
                ..
            } => zones.into_iter().any(|zone| clause.accepts_zone(zone)),
            _ => true,
        },
        EffectValue::Property {
            of,
            property: ObjectProperty::Colors,
            ..
        } => match of.as_ref() {
            ObjectSelector::Each {
                clause,
                except: None,
                max_mana_value: None,
                exact_mana_value: None,
                ..
            } if clause.predicate.is_default() && clause.any_of.is_empty() => {
                zones.into_iter().any(|zone| clause.accepts_zone(zone))
            }
            _ => true,
        },
        EffectValue::Arithmetic { left, right, .. } => {
            value_reads_zones(left, zones) || value_reads_zones(right, zones)
        }
        EffectValue::Player {
            who: PlayerSelector::You | PlayerSelector::EachOpponent | PlayerSelector::EachPlayer,
            quantity,
        } => match quantity {
            PlayerQuantity::CardsInHand => zones.contains(&ZoneType::Hand),
            PlayerQuantity::CardsInLibrary => zones.contains(&ZoneType::Library),
            PlayerQuantity::CardsInGraveyard => zones.contains(&ZoneType::Graveyard),
            PlayerQuantity::LifeTotal
            | PlayerQuantity::StartingLife
            | PlayerQuantity::TurnsTaken
            | PlayerQuantity::ExtraTurnsBegun
            | PlayerQuantity::Speed => false,
        },
        _ => true,
    }
}

fn condition_reads_zones(condition: &Condition, zones: [ZoneType; 2]) -> bool {
    match condition {
        Condition::Compare { left, right, .. } => {
            value_reads_zones(left, zones) || value_reads_zones(right, zones)
        }
        Condition::AllOf(items) | Condition::AnyOf(items) => items
            .iter()
            .any(|condition| condition_reads_zones(condition, zones)),
        Condition::Not(condition) => condition_reads_zones(condition, zones),
        Condition::HasMaxSpeed => false,
        _ => true,
    }
}

impl From<CostModification> for StaticAbility {
    fn from(modifier: CostModification) -> Self {
        Self::CostModification(Arc::new(modifier))
    }
}

#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
#[author(tag = "subject")]
pub enum CostSubject {
    /// The spell or activated ability with this text.
    This,
    Spells {
        predicate: CardPredicate,
        origin: CastOrigin,
    },
    Activated {
        source: CardPredicate,
        ability: Option<ActivatedKind>,
        /// "Other": not abilities of the permanent granting this modifier.
        #[serde(skip_serializing_if = "std::ops::Not::not")]
        other: bool,
    },
    /// "This Equipment's equip abilities": activations of this permanent's
    /// own abilities, only those of `ability` when given.
    ThisActivated { ability: Option<ActivatedKind> },
}

/// A keyword activated ability that cost effects name.
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
pub enum ActivatedKind {
    /// Equip (CR 702.6a).
    Equip,
    /// Power-up (CR 702.193a).
    PowerUp,
    /// Exhaust (CR 702.177a), mana abilities included.
    Exhaust,
}

impl CostSubject {
    pub fn spells(predicate: CardPredicate) -> Self {
        Self::Spells {
            predicate,
            origin: CastOrigin::Any,
        }
    }

    pub fn activated(source: CardPredicate) -> Self {
        Self::Activated {
            source,
            ability: None,
            other: false,
        }
    }

    pub fn equip() -> Self {
        Self::Activated {
            source: CardPredicate::default(),
            ability: Some(ActivatedKind::Equip),
            other: false,
        }
    }

    /// "Power-up abilities of other creatures you control."
    pub fn other_power_up(source: CardPredicate) -> Self {
        Self::Activated {
            source,
            ability: Some(ActivatedKind::PowerUp),
            other: true,
        }
    }
}

#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
pub enum CastOrigin {
    Any,
    OutsideHand,
    Graveyard,
}

// Cost modifications live in shared statics or ability lists. Keep the
// predicate inline so constructing a targeted modifier needs no extra box.
#[allow(clippy::large_enum_variant)]
#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
pub enum CostTarget {
    /// The permanent granting this modifier.
    This,
    Matching {
        predicate: CardPredicate,
        /// Controller and owner restrictions relative to the player who pays
        /// (the caster or activator) or, for a battlefield modifier, to its
        /// controller.
        #[serde(skip_serializing_if = "Whose::is_any")]
        whose: Whose,
        /// Earn the change once per unit of this property of the target
        /// ("for each color of the creature it targets"), not once (CR 601.2f).
        #[serde(skip_serializing_if = "Option::is_none")]
        per: Option<ObjectProperty>,
    },
}

#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
pub enum ManaAmount {
    Generic(EffectValue),
    Mana(ManaCost),
}

impl From<i32> for ManaAmount {
    fn from(amount: i32) -> Self {
        Self::Generic(amount.into())
    }
}

impl From<EffectValue> for ManaAmount {
    fn from(amount: EffectValue) -> Self {
        Self::Generic(amount)
    }
}

impl From<ManaCost> for ManaAmount {
    fn from(amount: ManaCost) -> Self {
        Self::Mana(amount)
    }
}

#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
    Clone,
    Debug,
    PartialEq,
    Eq,
    serde::Serialize,
    crate::walk::Walk,
)]
pub enum CostChange {
    Increase(ManaAmount),
    Reduce {
        amount: ManaAmount,
        #[serde(skip_serializing_if = "crate::is_zero")]
        minimum_mana: u8,
    },
    Alternative(ManaCost),
    Loyalty(i32),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ability::Aggregate;

    #[test]
    fn reads_cast_move_checks_power_and_toughness_but_not_vivid_colors() {
        let greatest_power = CostModification::reduce(
            CostSubject::This,
            ObjectSelector::each_you_control(CardPredicate::creature())
                .property(ObjectProperty::Power, Aggregate::Max)
                .non_negative(),
        );
        let greatest_toughness = CostModification::reduce(
            CostSubject::This,
            ObjectSelector::each_you_control(CardPredicate::creature())
                .property(ObjectProperty::Toughness, Aggregate::Max),
        );
        let vivid = CostModification::reduce(
            CostSubject::This,
            ObjectSelector::each_you_control(CardPredicate::default())
                .property(ObjectProperty::Colors, Aggregate::Distinct),
        );
        let filtered_colors = CostModification::reduce(
            CostSubject::This,
            ObjectSelector::each_you_control(CardPredicate {
                min_power: Some(4),
                ..CardPredicate::creature()
            })
            .property(ObjectProperty::Colors, Aggregate::Distinct),
        );

        assert!(greatest_power.reads_cast_move(ZoneType::Hand));
        assert!(greatest_toughness.reads_cast_move(ZoneType::Hand));
        assert!(!vivid.reads_cast_move(ZoneType::Hand));
        assert!(filtered_colors.reads_cast_move(ZoneType::Hand));
    }

    #[test]
    fn reads_cast_move_reads_only_the_moved_from_zone_size_and_not_speed() {
        let player = |quantity| {
            CostModification::reduce(
                CostSubject::This,
                EffectValue::Player {
                    who: PlayerSelector::You,
                    quantity,
                },
            )
        };
        for quantity in [
            PlayerQuantity::Speed,
            PlayerQuantity::LifeTotal,
            PlayerQuantity::StartingLife,
            PlayerQuantity::TurnsTaken,
            PlayerQuantity::ExtraTurnsBegun,
        ] {
            assert!(
                !player(quantity).reads_cast_move(ZoneType::Hand),
                "{quantity:?}"
            );
        }
        assert!(player(PlayerQuantity::CardsInHand).reads_cast_move(ZoneType::Hand));
        assert!(!player(PlayerQuantity::CardsInHand).reads_cast_move(ZoneType::Graveyard));
        assert!(player(PlayerQuantity::CardsInLibrary).reads_cast_move(ZoneType::Library));
        assert!(!player(PlayerQuantity::CardsInLibrary).reads_cast_move(ZoneType::Hand));

        let max_speed = CostModification::reduce(CostSubject::This, 1).when(Condition::HasMaxSpeed);
        assert!(!max_speed.reads_cast_move(ZoneType::Hand));
    }
}
