//! The engine's rules vocabulary and game-state types: what a card definition
//! is written in (`card`, `ability`, `effect`, `predicate`, `mana`) and what a
//! match holds (`permanent`, `zone`, `stack_object`, `game_object`). Card sets
//! (`managym-cards`) depend only on this crate, and the engine (`managym`)
//! re-exports it as `managym::state`, adding the players and decks it binds to
//! Python and the canonical match-state hash over its own flow state.
//!
//! Definition types derive `Walk` (`walk::Walk`) for exhaustive typed
//! traversal: a reader implements `walk::Visitor`, downcasts the nodes it
//! cares about and ignores the rest, so a new field or variant is visited
//! without touching the reader.

// Lets `#[derive(Walk)]` name this crate by one path inside and outside it.
extern crate self as managym_state;

pub mod ability;
#[cfg(feature = "authoring")]
pub mod authoring;
pub mod binding;
pub mod card;
pub mod catalog_bin;
pub mod collation;
pub mod cost_modification;
pub mod effect;
pub mod game_object;
pub mod mana;
pub mod payment;
pub mod permanent;
pub mod permission;
pub mod predicate;
pub mod stack_object;
pub mod subtype;
pub mod target;
pub mod walk;
pub mod zone;

/// Serde `skip_serializing_if` for counts whose default is omitted.
pub fn is_zero<T: Default + PartialEq>(value: &T) -> bool {
    *value == T::default()
}
