// scenario.rs
// State-injection helpers for constructing specific game positions.
//
// FOR TEST AND MEASUREMENT HARNESSES ONLY — these methods mutate zones and
// player state directly, bypassing the rules engine (no events, no triggers,
// no costs). They mirror the Scenario helpers in managym/tests/rules/
// helpers.rs so Python harnesses (manabot/env/target_practice.py) can
// construct mid-game positions. Injection clears derived history: there is no authentic transition
// into an injected position. Never call these from gameplay code paths.

use std::{
    collections::BTreeMap,
    sync::{Arc, LazyLock},
};

use crate::{
    agent::action::{ActionSpaceKind, AgentError},
    cards::names::{NameCandidate, NameVocabulary},
    flow::{decision::Decision, game::Game, proposed_event::ZoneEntry},
    state::{
        game_object::{ObjectId, PermanentId, PlayerId},
        zone::ZoneType,
    },
};

/// The checked-in, provenance-bearing name fixture adds no playable definitions.
/// Shared by native, policy and Academy proofs; never installed by game setup.
pub(crate) fn naming_fixture_vocabulary() -> Arc<NameVocabulary> {
    #[derive(serde::Deserialize)]
    struct Entry {
        name: String,
    }
    #[derive(serde::Deserialize)]
    struct Fixture {
        names: Vec<Entry>,
    }
    static NAMES: LazyLock<Arc<NameVocabulary>> = LazyLock::new(|| {
        let fixture: Fixture =
            serde_json::from_str(include_str!("../../tests/fixtures/naming_vocabulary.json"))
                .expect("checked-in naming fixture");
        let mut entries: BTreeMap<_, _> = fixture
            .names
            .into_iter()
            .map(|entry| (entry.name, None))
            .collect();
        for entry in crate::cards::content_pack::default_content_pack()
            .name_candidates()
            .iter()
        {
            entries.insert(entry.name.clone(), entry.definition);
        }
        NameVocabulary::new(
            entries
                .into_iter()
                .map(|(name, definition)| NameCandidate { name, definition })
                .collect(),
        )
    });
    Arc::clone(&NAMES)
}

impl Game {
    /// Install an already allocated appearance without executing a zone move.
    pub(super) fn place_injected_permanent(
        &mut self,
        object: ObjectId,
        owner: PlayerId,
        controller: PlayerId,
        entry: ZoneEntry,
        turn: u32,
        sick: bool,
    ) -> PermanentId {
        self.state
            .place_object(object, owner, ZoneType::Battlefield);
        self.install_permanent(object, controller, entry, turn, sick)
    }

    /// Replace only a pending naming decision with the validated large fixture.
    /// This is an injected root, not a legal transition or production vocabulary.
    pub fn scenario_naming_vocabulary(&mut self) -> Result<Arc<NameVocabulary>, AgentError> {
        let Some(Decision::NameCard { names, scope, .. }) = self
            .state
            .suspended_decision_mut()
            .as_mut()
            .map(|pending| &mut pending.decision)
        else {
            return Err(AgentError(
                "scenario_naming_vocabulary requires a naming decision".into(),
            ));
        };
        let fixture = naming_fixture_vocabulary();
        *names = Arc::clone(&fixture);
        *scope = fixture.root();
        self.policy_history = Default::default();
        self.decision_memory = Default::default();
        self.publish_action_space(
            self.suspended_decision_action_space()
                .expect("naming decision"),
        );
        Ok(fixture)
    }

    /// Set a player's life total directly.
    pub fn scenario_set_life(&mut self, player: PlayerId, life: i32) {
        self.policy_history = Default::default();
        self.decision_memory = Default::default();
        if let Some(slot) = self.state.life_mut(player) {
            *slot = life;
        }
    }

    /// Make it day or night (CR 732.2); daybound and nightbound permanents
    /// turn over as through the rules.
    pub fn scenario_set_day_night(&mut self, to: crate::state::ability::DayNight) {
        self.policy_history = Default::default();
        self.decision_memory = Default::default();
        self.set_day_night(to);
    }

    /// Direct placement bypasses the knowledge hooks of ordinary zone moves;
    /// drop every fact about `player`'s hidden zones it could falsify.
    fn scenario_forget_knowledge(&mut self, player: PlayerId) {
        self.state.known_library_mut(player).forget_order();
        self.state.known_hand_mut(player).clear();
    }

    /// Move every card in `player`'s hand to the bottom of their library.
    pub fn scenario_clear_hand(&mut self, player: PlayerId) {
        self.scenario_forget_knowledge(player);
        self.policy_history = Default::default();
        self.decision_memory = Default::default();
        let hand: Vec<ObjectId> = self
            .state
            .zones
            .zone_objects(ZoneType::Hand, player)
            .to_vec();
        for object in hand {
            self.state.place_object(object, player, ZoneType::Library);
            // move_object pushes to the top (end); rotate to the bottom so the
            // cleared hand is not immediately drawn back.
            let appearance = self.latest_appearance(object).expect("placed library card");
            self.reposition_library_object(player, appearance, 0);
        }
    }

    /// Move one card named `name`, owned by `player`, from their library
    /// (preferred) or graveyard into their hand.
    pub fn scenario_force_card_in_hand(
        &mut self,
        player: PlayerId,
        name: &str,
    ) -> Result<(), AgentError> {
        for zone in [ZoneType::Library, ZoneType::Graveyard] {
            let found = self
                .state
                .zones
                .zone_objects(zone, player)
                .iter()
                .copied()
                .find(|object| self.state[*object].name == name);
            if let Some(object) = found {
                self.scenario_forget_knowledge(player);
                self.policy_history = Default::default();
                self.decision_memory = Default::default();
                self.state.place_object(object, player, ZoneType::Hand);
                return Ok(());
            }
        }
        Err(AgentError(format!(
            "scenario_force_card_in_hand: no '{name}' in library/graveyard of player {}",
            player.0
        )))
    }

    /// Put a card named `name`, owned by `player`, onto the battlefield as a
    /// new permanent (no ETB triggers fire). With `ready`, the permanent is
    /// untapped and not summoning-sick — a creature that has "survived a
    /// turn" and may attack or tap immediately.
    pub fn scenario_force_battlefield(
        &mut self,
        player: PlayerId,
        name: &str,
        ready: bool,
    ) -> Result<PermanentId, AgentError> {
        let found = [ZoneType::Library, ZoneType::Hand, ZoneType::Graveyard]
            .into_iter()
            .find_map(|zone| {
                self.state
                    .zones
                    .zone_objects(zone, player)
                    .iter()
                    .copied()
                    .find(|object| self.state[*object].name == name)
            });
        let Some(object_id) = found else {
            return Err(AgentError(format!(
                "scenario_force_battlefield: no '{name}' outside battlefield for player {}",
                player.0
            )));
        };

        self.scenario_forget_knowledge(player);
        self.policy_history = Default::default();
        self.decision_memory = Default::default();
        Ok(self.place_injected_permanent(
            object_id,
            player,
            player,
            ZoneEntry::default(),
            0,
            !ready,
        ))
    }

    /// Recompute the current priority action space after state injection.
    ///
    /// Injection leaves `current_action_space` stale (it was computed before
    /// hands/battlefield changed). Only priority spaces can be refreshed;
    /// call this once, after all injections, while the game is at a priority
    /// decision (e.g. immediately after reset, at the first main phase).
    pub fn scenario_refresh_priority(&mut self) -> Result<(), AgentError> {
        let Some(space) = self.action_space() else {
            return Err(AgentError(
                "scenario_refresh_priority: no active action space".to_string(),
            ));
        };
        if space.kind != ActionSpaceKind::Priority {
            return Err(AgentError(format!(
                "scenario_refresh_priority: current action space is {:?}, not Priority",
                space.kind
            )));
        }
        let player = space
            .actions
            .first()
            .map(|action| action.player())
            .ok_or_else(|| {
                AgentError("scenario_refresh_priority: priority space has no player".to_string())
            })?;
        self.clear_staged_announced_actions();
        self.refresh_control();
        self.sync_enduring_story();
        self.sync_start_your_engines();
        self.refresh_visible_cards();
        self.publish_action_space(self.priority_action_space(player));
        Ok(())
    }
}
