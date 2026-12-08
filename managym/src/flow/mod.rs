pub(crate) mod ability_coverage;
pub mod action;
mod block_requirements;
pub mod card_capture;
pub mod cast_permission;
pub mod combat;
pub mod combat_actions;
mod cost_modification;
pub mod damage;
mod day_night;
pub mod decision;
pub mod decision_group;
pub mod effects;
mod enduring_story;
pub mod event;
#[cfg(any(test, feature = "python"))]
#[doc(hidden)]
pub mod external_position;
pub mod functioning_abilities;
pub mod game;
pub(crate) mod history_reads;
pub mod identity;
pub mod interchangeable;
mod knowledge;
mod layers;
pub mod mana;
mod matching;
mod modes;
pub mod opening;
pub mod payment;
pub mod play;
pub mod presentation;
mod presentation_lines;
pub mod priority;
pub mod proposed_event;
pub mod resolution;
pub mod retarget;
pub mod sba;
pub mod scenario;
pub mod search;
pub(crate) mod selection_sampling;
pub mod setup;
mod speed;
pub mod stabilization;
pub mod state_edit;
pub mod statics;
pub mod statistics;
pub mod targeting;
pub mod tick;
pub mod trigger;
pub mod triggers;
pub mod turn;
mod value;
pub mod zones;

#[cfg(test)]
mod naming_tests;
#[cfg(test)]
mod step_skip_tests;
