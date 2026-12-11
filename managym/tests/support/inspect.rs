// inspect.rs
// Read a scenario: turn structure, life and zones, cards and permanents,
// offered actions, and the observation/command contract checks.

use managym::{
    agent::{
        action::{Action, ActionSpace, ActionSpaceKind, ActionType},
        observation::{Observation, PermanentData},
    },
    cards::tokens::{name_value, TokenKind},
    flow::event::GameEvent,
    flow::turn::{PhaseKind, StepKind},
    state::{
        card::Keywords,
        effect::Modification,
        game_object::{Object, ObjectId, PermanentId, PlayerId},
        permanent::{CounterKind, Permanent},
        stack_object::{ActivatedAbilityOnStack, SpellOnStack, StackObject},
        target::Target,
        zone::ZoneType,
    },
};
use managym_engine as managym;

use crate::game::Scenario;

// ---------------------------------------------------------------------------
// Game state
// ---------------------------------------------------------------------------

impl Scenario {
    pub fn drain_events(&mut self) -> Vec<GameEvent> {
        self.game.take_observation_events()
    }

    pub fn action_space(&self) -> &ActionSpace {
        self.game
            .action_space()
            .expect("scenario should have an active action space")
    }

    pub fn action_index_by_type(&self, action_type: ActionType) -> Option<usize> {
        self.action_space()
            .actions
            .iter()
            .position(|action| action.action_type() == action_type)
    }

    pub fn current_step(&self) -> StepKind {
        self.game.state.turn.current_step_kind()
    }

    pub fn current_phase(&self) -> PhaseKind {
        self.game.state.turn.current_phase_kind()
    }

    pub fn active_player(&self) -> usize {
        self.game.active_player().0
    }

    pub fn life(&self, player: usize) -> i32 {
        self.game.state.players[player].life
    }

    pub fn zone_size(&self, player: usize, zone: ZoneType) -> usize {
        self.game.state.zones.size(zone, PlayerId(player))
    }

    pub fn battlefield_permanents_named(&self, player: usize, card_name: &str) -> Vec<PermanentId> {
        self.game
            .state
            .zones
            .zone_objects(ZoneType::Battlefield, PlayerId(player))
            .iter()
            .filter_map(|object_id| {
                let object = &self.game.state[*object_id];
                if object.name != card_name {
                    return None;
                }
                self.game.state.permanent_of(*object_id)
            })
            .collect()
    }

    /// Number of untapped battlefield permanents with the given name.
    pub fn untapped_permanents_named(&self, player: usize, card_name: &str) -> usize {
        self.battlefield_permanents_named(player, card_name)
            .into_iter()
            .filter(|id| {
                self.game.state.permanents[*id]
                    .as_ref()
                    .is_some_and(|permanent| !permanent.tapped)
            })
            .count()
    }

    pub fn assert_life(&self, player: usize, expected: i32) {
        assert_eq!(
            self.life(player),
            expected,
            "unexpected life for player {player}"
        );
    }

    pub fn assert_zone_size(&self, player: usize, zone: ZoneType, expected: usize) {
        assert_eq!(
            self.zone_size(player, zone),
            expected,
            "unexpected zone size for player {player} in {zone:?}"
        );
    }

    pub fn assert_action_available(&self, action_type: ActionType) {
        assert!(
            self.action_index_by_type(action_type).is_some(),
            "expected action {action_type:?} in {:?}",
            self.action_space().actions
        );
    }

    pub fn assert_action_not_available(&self, action_type: ActionType) {
        assert!(
            self.action_index_by_type(action_type).is_none(),
            "did not expect action {action_type:?} in {:?}",
            self.action_space().actions
        );
    }

    pub fn assert_game_over(&self) {
        assert!(self.game.is_game_over(), "game should be over");
    }

    pub fn assert_winner(&self, player: usize) {
        assert_eq!(self.game.winner_index(), Some(player));
    }
}

// ---------------------------------------------------------------------------
// Finding cards
// ---------------------------------------------------------------------------

/// The first copy owned by `player` in any zone, in card-id order.
pub fn owned_card(s: &Scenario, player: usize, name: &str) -> ObjectId {
    s.game()
        .state
        .latest_objects()
        .find(|(_, object)| object.owner == PlayerId(player) && object.name == name)
        .unwrap_or_else(|| panic!("card {name} not found for player {player}"))
        .0
}

/// The first library copy owned by `player`, in card-id order.
pub fn library_card(s: &Scenario, player: usize, name: &str) -> ObjectId {
    s.game()
        .state
        .latest_objects()
        .find_map(|(i, c)| {
            (c.name == name
                && c.owner == PlayerId(player)
                && s.game().state.zones.zone_of(i) == Some(ZoneType::Library))
            .then_some(i)
        })
        .unwrap_or_else(|| panic!("no {name}"))
}

/// The first hand or library copy owned by `player`, in card-id order.
pub fn find_owned_card(s: &Scenario, player: usize, card_name: &str) -> ObjectId {
    s.game()
        .state
        .latest_objects()
        .find_map(|(index, object)| {
            (object.owner == PlayerId(player)
                && object.name == card_name
                && matches!(
                    s.game().state.zones.zone_of(index),
                    Some(ZoneType::Hand) | Some(ZoneType::Library)
                ))
            .then_some(index)
        })
        .unwrap_or_else(|| panic!("card {card_name} not found for player {player}"))
}

/// The first copy owned by `player` in any zone but the battlefield.
pub fn find_owned_card_off_battlefield(s: &Scenario, player: usize, name: &str) -> ObjectId {
    let game = s.game();
    for (index, object) in game.state.latest_objects() {
        if object.owner != PlayerId(player) || object.name != name {
            continue;
        }
        let object_id = index;
        if game.state.zones.zone_of(object_id) != Some(ZoneType::Battlefield) {
            return object_id;
        }
    }
    panic!("no off-battlefield {name} found for player {player}");
}

pub fn hand(s: &Scenario, player: usize) -> Vec<ObjectId> {
    s.game()
        .state
        .zones
        .zone_objects(ZoneType::Hand, PlayerId(player))
        .to_vec()
}

/// The library, bottom first.
pub fn library(s: &Scenario, player: usize) -> Vec<ObjectId> {
    s.game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(player))
        .to_vec()
}

pub fn library_top(s: &Scenario, player: usize) -> ObjectId {
    *library(s, player)
        .last()
        .expect("library should be nonempty")
}

pub fn stack_spell_card(s: &Scenario, name: &str) -> ObjectId {
    s.game()
        .state
        .stack_objects
        .iter()
        .find_map(|object| match object {
            StackObject::Spell(spell) if s.game().state[spell.object].name == name => {
                Some(spell.object)
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("no {name} spell on the stack"))
}

// ---------------------------------------------------------------------------
// Permanents
// ---------------------------------------------------------------------------

/// The topmost spell on the stack, with the receipt of what paid for it.
pub fn top_spell(s: &Scenario) -> &SpellOnStack {
    s.game()
        .state
        .stack_objects
        .iter()
        .rev()
        .find_map(|object| match object {
            StackObject::Spell(spell) => Some(spell),
            _ => None,
        })
        .unwrap_or_else(|| panic!("a spell is on the stack: {:?}", s.action_space()))
}

/// The topmost activated ability on the stack, with the receipt of what paid
/// for it.
pub fn top_activation(s: &Scenario) -> &ActivatedAbilityOnStack {
    s.game()
        .state
        .stack_objects
        .iter()
        .rev()
        .find_map(|object| match object {
            StackObject::ActivatedAbility(ability) => Some(ability),
            _ => None,
        })
        .unwrap_or_else(|| {
            panic!(
                "an activated ability is on the stack: {:?}",
                s.action_space()
            )
        })
}

/// Player 0's first battlefield permanent with this name.
pub fn permanent_named(s: &Scenario, name: &str) -> PermanentId {
    s.battlefield_permanents_named(0, name)[0]
}

pub fn permanent(s: &Scenario, id: PermanentId) -> &Permanent {
    s.game().state.permanents[id]
        .as_ref()
        .expect("permanent should exist")
}

pub fn card_of(s: &Scenario, id: PermanentId) -> ObjectId {
    permanent(s, id).object
}

pub fn counters(s: &Scenario, id: PermanentId) -> i32 {
    permanent(s, id).counter_count(CounterKind::PlusOnePlusOne)
}

pub fn counters_of(s: &Scenario, id: PermanentId, kind: CounterKind) -> i32 {
    permanent(s, id).counter_count(kind)
}

pub fn tapped(s: &Scenario, id: PermanentId) -> bool {
    permanent(s, id).tapped
}

/// Check that policy input can encode the suspended frame containing these tokens.
pub fn assert_execution_tokens(s: &Scenario, expected: &[(TokenKind, &str)]) {
    use managym::agent::{
        observation_encoder::ObservationEncoderConfig, observation_rows::InputRows,
        record_vocabulary::missing_program_tokens,
    };

    let observation = Observation::new(s.game(), []);
    InputRows::read(&observation, &ObservationEncoderConfig::default()).unwrap();
    let frame = observation
        .continuation
        .iter()
        .find(|frame| {
            expected.iter().all(|&(kind, name)| {
                frame
                    .effect_execution
                    .contains(&(kind as u16, name_value(name)))
            })
        })
        .unwrap_or_else(|| panic!("no suspended frame contains {expected:?}"));
    let missing = missing_program_tokens(&frame.effect_execution);
    assert!(missing.is_empty(), "unregistered tokens: {missing:?}");
}

/// A battlefield permanent's row as player 0 observes it, on either side.
pub fn observed(s: &Scenario, id: PermanentId) -> PermanentData {
    let permanent = s.game().state.permanents[id].as_ref().unwrap();
    let observation = Observation::for_player(s.game(), PlayerId(0));
    observation
        .agent_permanents
        .iter()
        .chain(&observation.opponent_permanents)
        .find(|p| p.id == permanent.id.0 as i32)
        .cloned()
        .unwrap()
}

pub fn keywords(s: &Scenario, id: PermanentId) -> Keywords {
    s.game().characteristics(id).keywords
}

/// The summed +power/+toughness of the permanent's `ModifyPt` records
/// (layer 7c effects from resolved spells and abilities).
pub fn pt_modifications(s: &Scenario, id: PermanentId) -> (i32, i32) {
    s.game()
        .effects_on(id)
        .filter_map(|effect| match effect.modification {
            Modification::ModifyPt { power, toughness } => Some((power, toughness)),
            _ => None,
        })
        .fold((0, 0), |(p, t), (dp, dt)| (p + dp, t + dt))
}

// ---------------------------------------------------------------------------
// Offered actions and the command contract
// ---------------------------------------------------------------------------

pub fn has_action(s: &Scenario, predicate: impl Fn(&Action) -> bool) -> bool {
    s.action_space().actions.iter().any(predicate)
}

/// Find an action matching `predicate`, or fall back to a surviving action
/// matching `same_kind` for which `object` was folded as an alias.
pub fn find_object_action_index(
    s: &Scenario,
    object: ObjectId,
    predicate: impl Fn(&Action) -> bool,
    same_kind: impl Fn(&Action) -> bool,
) -> Option<usize> {
    let actions = &s.action_space().actions;
    actions.iter().position(predicate).or_else(|| {
        s.game().action_aliases().iter().find_map(|&(idx, alias)| {
            (alias == object && actions.get(idx).is_some_and(&same_kind)).then_some(idx)
        })
    })
}

/// Whether the card behind `id` is offered as a spell to cast (directly or as a folded alias).
pub fn can_cast(s: &Scenario, id: ObjectId) -> bool {
    let id = now(s, id);
    find_object_action_index(
        s,
        id,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == id),
        |a| matches!(a, Action::CastSpell { .. }),
    )
    .is_some()
}

pub fn can_play_land(s: &Scenario, id: ObjectId) -> bool {
    let id = now(s, id);
    find_object_action_index(
        s,
        id,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == id),
        |a| matches!(a, Action::PlayLand { .. }),
    )
    .is_some()
}

pub fn can_activate(s: &Scenario, source: PermanentId) -> bool {
    let direct =
        |a: &Action| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == source);
    match s.game().state.permanents[source].as_ref().map(|p| p.object) {
        Some(obj) => find_object_action_index(s, obj, direct, |a| {
            matches!(a, Action::ActivateAbility { .. })
        })
        .is_some(),
        None => has_action(s, direct),
    }
}

/// Whether an ability of `source` that functions from its hand or graveyard
/// is offered (directly or as a folded alias).
pub fn can_activate_card(s: &Scenario, source: ObjectId) -> bool {
    let source = now(s, source);
    find_object_action_index(
        s,
        source,
        |a| matches!(a, Action::ActivateCardAbility { object, .. } if *object == source),
        |a| matches!(a, Action::ActivateCardAbility { .. }),
    )
    .is_some()
}

pub fn offered_targets(s: &Scenario) -> Vec<Target> {
    s.action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::ChooseTarget { target, .. } => Some(*target),
            _ => None,
        })
        .collect()
}

/// Every target offered directly or folded as an alias of an offered target.
pub fn offered_targets_with_aliases(s: &Scenario) -> Vec<Target> {
    let actions = &s.action_space().actions;
    let mut targets = offered_targets(s);
    for &(idx, alias) in s.game().action_aliases() {
        if matches!(actions.get(idx), Some(Action::ChooseTarget { .. })) {
            let target = s
                .game()
                .state
                .permanent_of(alias)
                .map(Target::Permanent)
                .unwrap_or(Target::GraveyardCard(alias));
            targets.push(target);
        }
    }
    targets
}

pub fn offered_cards(s: &Scenario) -> Vec<ObjectId> {
    s.action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::SelectCard { object, .. } => Some(*object),
            _ => None,
        })
        .collect()
}

/// Every card offered directly or folded as an alias of an offered selection.
pub fn offered_cards_with_aliases(s: &Scenario) -> Vec<ObjectId> {
    let actions = &s.action_space().actions;
    let mut cards = offered_cards(s);
    for &(idx, alias) in s.game().action_aliases() {
        if matches!(actions.get(idx), Some(Action::SelectCard { .. })) {
            cards.push(alias);
        }
    }
    cards
}

/// The object the card behind `object` is now. A zone change makes a new
/// object (CR 400.7), so a test that follows one card across zones asks
/// again here; a token or copy has no card and stays the object it was.
pub fn now(s: &Scenario, object: ObjectId) -> ObjectId {
    let state = &s.game().state;
    state
        .card_id(object)
        .map_or(object, |card| state.object_of(card))
}

/// Read the current appearance of the card behind `object`. Tokens and
/// copies keep their exact identity and must still be present.
pub fn current_object(s: &Scenario, object: ObjectId) -> &Object {
    s.game()
        .state
        .object(now(s, object))
        .expect("scenario object must be present")
}

/// The zone holding the card behind `object`, wherever it has moved since.
pub fn zone_of(s: &Scenario, object: ObjectId) -> Option<ZoneType> {
    s.game().state.zones.zone_of(now(s, object))
}

/// The permanent the card behind `object` is now, if it is on the battlefield.
pub fn permanent_of(s: &Scenario, object: ObjectId) -> Option<PermanentId> {
    s.game().state.permanent_of(now(s, object))
}

/// The labels of the current decision's offers, in offer order.
pub fn offer_labels(s: &Scenario) -> Vec<String> {
    s.game()
        .semantic_decision_frame()
        .unwrap()
        .offers
        .into_iter()
        .map(|offer| offer.label)
        .collect()
}

/// The current modal decision's offer labels, checked to be distinct,
/// non-empty descriptions rather than the bare action-type fallback.
pub fn mode_labels(s: &Scenario) -> Vec<String> {
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    let labels = offer_labels(s);
    let distinct: std::collections::BTreeSet<_> = labels.iter().collect();
    assert_eq!(distinct.len(), labels.len(), "{labels:?}");
    assert!(
        labels
            .iter()
            .all(|label| !label.is_empty() && label != "ChooseMode"),
        "{labels:?}"
    );
    labels
}

/// The shared focus and mode codes of an observed tap payment choice.
pub struct TapPaysChoice {
    pub focus: Vec<i32>,
    pub modes: Vec<usize>,
}

/// The public object id an observation uses for a permanent.
pub fn object_public_id(s: &Scenario, permanent: PermanentId) -> i32 {
    s.game().state[card_of(s, permanent)].id.0 as i32
}

/// Read the current tap-pays choice from its chooser's observation, checking
/// that every offer shares the choice's focus.
pub fn tap_pays_choice(s: &Scenario) -> TapPaysChoice {
    let space = s.action_space();
    assert_eq!(space.kind, ActionSpaceKind::Modal);
    let player = space.player.expect("a tap-pays choice has a chooser");
    let observation = Observation::for_player(s.game(), player);
    let observed_space = observation.action_space;
    let modes = observed_space
        .actions
        .iter()
        .map(|action| {
            assert_eq!(action.focus, observed_space.focus);
            action.mode_index.expect("a tap-pays offer has a mode")
        })
        .collect();
    TapPaysChoice {
        focus: observed_space.focus,
        modes,
    }
}

/// Exercise every offered atomic continuation through the real Command
/// authority, with an independent replay. An unoffered Command, and every
/// Command of the decision once one commits, is rejected and changes nothing.
/// Every legal action and a follow-up step run on exact forks that leave the
/// source untouched.
pub fn assert_choice_contract(s: &Scenario) {
    use managym::{decision::Command, search_state::witness};
    let root = witness(s.game());
    let frame = s.game().semantic_decision_frame().unwrap();
    assert_eq!(frame.offers.len(), s.action_space().actions.len());
    let commands: Vec<Command> = frame
        .offers
        .iter()
        .map(|offer| Command {
            command_id: format!("elemental-choice-{}", offer.id.0),
            expected_revision: frame.revision,
            offer_id: offer.id.0,
            object_preconditions: vec![],
        })
        .collect();
    // An offer the frame does not publish is rejected and changes nothing.
    let unoffered = Command {
        command_id: "elemental-choice-unoffered".to_string(),
        offer_id: commands.iter().map(|c| c.offer_id).max().unwrap() + 1,
        ..commands[0].clone()
    };
    let mut branch = s.game().clone();
    assert!(branch.execute_semantic_command(&unoffered).is_err());
    assert_eq!(witness(&branch), root);
    for command in &commands {
        let mut branch = s.game().clone();
        let mut replay = s.game().clone();
        branch.execute_semantic_command(command).unwrap();
        replay.execute_semantic_command(command).unwrap();
        assert_eq!(witness(&branch), witness(&replay));
        let after = witness(&branch);
        for stale in &commands {
            assert!(branch.execute_semantic_command(stale).is_err());
        }
        assert_eq!(witness(&branch), after);
    }
    for index in 0..s.action_space().actions.len() {
        let mut branch = s.game().clone();
        branch.step(index).unwrap();
        if !branch.action_space().unwrap().actions.is_empty() {
            branch.step(0).unwrap();
        }
    }
    assert_eq!(witness(s.game()), root);
}

/// An allocator-produced appearance that has never belonged to this game.
pub fn missing_object(s: &Scenario) -> ObjectId {
    let mut zones = managym::state::zone::ZoneManager::default();
    for _ in 0..s.game().state.objects.len() {
        zones.allocate();
    }
    zones.allocate()
}

/// The viewer-facing text of everything on the stack.
pub fn stack_text(s: &Scenario) -> String {
    managym::agent::observation::Observation::for_player(s.game(), PlayerId(0))
        .stack_objects
        .into_iter()
        .filter_map(|object| object.description)
        .collect::<Vec<_>>()
        .join("\n")
}
