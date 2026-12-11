pub mod agent;
pub mod allocator;
#[cfg(feature = "benchmark")]
pub mod benchmark_footprint;
#[cfg(feature = "benchmark")]
pub mod benchmark_layers;
#[cfg(feature = "benchmark")]
pub mod benchmark_payments;
#[cfg(feature = "benchmark")]
pub mod benchmark_search;
pub mod cards;
pub mod conformance;
pub mod decision;
pub mod decision_capture;
mod decision_context;
pub mod decision_view;
#[cfg(feature = "python")]
#[path = "python/deck_bindings.rs"]
pub mod deck_bindings;
pub mod experience;
pub mod flow;
pub mod format;
pub mod infra;
pub mod known_decklist;
pub mod match_fixtures;
mod permanent_details;
pub mod possible_worlds;
#[cfg(any(feature = "python", test))]
mod scene;
pub mod search_state;
pub mod state;
pub mod world;

pub use agent::env::Env;
pub use flow::game::Game;
#[cfg(feature = "python")]
#[doc(hidden)]
pub use scene::numeric::{ReadingScales, ScalarReading};
#[cfg(feature = "python")]
#[doc(hidden)]
pub use scene::packed::{PackedScenes, PackedScenesHandle};
#[cfg(feature = "python")]
#[doc(hidden)]
pub use scene::prepare::{Encoder as SceneEncoder, PreparedScene, SceneCatalog, ScenePreparer};
#[cfg(feature = "python")]
#[doc(hidden)]
pub use scene::slabs::{FloatSlab, Slabs};
#[cfg(feature = "python")]
#[doc(hidden)]
pub use scene::{Scene, SceneReadError};
pub use state::hash::MATCH_STATE_HASH_VERSION;
pub use state::player::PlayerConfig;
