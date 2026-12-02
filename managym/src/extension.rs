//! The Rust and Python entry point links the rules engine with its card sets.

use managym_cards as _;
pub use managym_engine::*;

#[cfg(feature = "python")]
mod policy_input;
#[cfg(feature = "python")]
mod python;
