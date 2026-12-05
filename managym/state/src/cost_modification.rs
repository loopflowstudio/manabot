//! Modifiers applied when announcing a spell or an activated ability.

use crate::{
    ability::{Actor, Condition, EffectValue},
    mana::ManaCost,
    permanent::CounterKind,
    predicate::CardPredicate,
};

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct CostModification {
    pub subject: CostSubject,
    #[serde(skip_serializing_if = "Actor::is_you")]
    pub who: Actor,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target: Option<CostTarget>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub condition: Option<Condition>,
    pub change: CostChange,
}

impl CostModification {
    pub fn reduce(subject: CostSubject, amount: impl Into<EffectValue>) -> Self {
        Self {
            subject,
            who: Actor::You,
            target: None,
            condition: None,
            change: CostChange::Reduce {
                amount: ManaAmount::Generic(amount.into()),
                minimum_mana: 0,
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum CostSubject {
    /// The spell or activated ability with this text.
    This,
    Spells {
        predicate: CardPredicate,
        origin: CastOrigin,
    },
    Activated {
        source: CardPredicate,
        equip: bool,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub enum CastOrigin {
    #[default]
    Any,
    OutsideHand,
}

// Cost modifications live in shared statics or ability lists. Keep the
// predicate inline so constructing a targeted modifier needs no extra box.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum CostTarget {
    /// The permanent granting this modifier.
    This,
    Matching {
        predicate: CardPredicate,
        #[serde(skip_serializing_if = "Option::is_none")]
        per_counter: Option<CounterKind>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum ManaAmount {
    Generic(EffectValue),
    Mana(ManaCost),
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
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
