//! The Rust and Python entry point links the rules engine with its card sets.

use managym_cards as _;
pub use managym_engine::*;

#[cfg(feature = "python")]
#[path = "src/policy_input/mod.rs"]
mod policy_input;
#[cfg(feature = "python")]
#[path = "src/python/mod.rs"]
mod python;
