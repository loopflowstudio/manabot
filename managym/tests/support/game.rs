// game.rs
// Build a test game: decks, the `Scenario` wrapper, and silent or
// trigger-firing placement of cards into hand, library, battlefield and
// graveyard.
//
// Placement helpers differ in two ways that tests rely on, so each variant has
// its own name: which copy they find (any zone, library only, hand or library,
// or off the battlefield), and whether they move through the game's zone-change
// authority (firing enter triggers) or edit the zone tables silently.

use std::{collections::BTreeMap, sync::Arc};

use managym::{
    flow::turn::StepKind,
    state::{
        ability::{Ability, ObjectSelector},
        card::{PrintedCharacteristics, SourceQuality, StaticAbility},
        effect::{Affected, EffectDuration, Modification},
        game_object::{Object, ObjectId, PermanentId, PlayerId},
        mana::Mana,
        permanent::{CounterKind, Permanent},
        player::{ManaPayment, PlayerConfig},
        predicate::CardPredicate,
        zone::ZoneType,
    },
    Game,
};
use managym_engine as managym;

#[cfg(feature = "fixtures")]
use managym::{agent::env::GameSnapshot, Env};

use crate::inspect::{
    card_of, find_owned_card, find_owned_card_off_battlefield, library_card, now, owned_card,
    permanent_named,
};

// ---------------------------------------------------------------------------
// Decks
// ---------------------------------------------------------------------------

pub fn deck(entries: &[(&str, usize)]) -> BTreeMap<String, usize> {
    entries
        .iter()
        .map(|(name, qty)| ((*name).to_string(), *qty))
        .collect()
}

/// The one-card deck: 24 basic lands and 16 copies of `card`.
pub fn deck_of(land: &str, card: &str) -> BTreeMap<String, usize> {
    deck(&[(land, 24), (card, 16)])
}

// ---------------------------------------------------------------------------
// Scenario
// ---------------------------------------------------------------------------

/// A two-player game driven by tests. Construction and setup live here;
/// directed play is in `play.rs` and reads are in `inspect.rs`.
#[derive(Clone)]
pub struct Scenario {
    pub(super) game: Game,
}

impl Scenario {
    /// Exercise a printed mana activation directly at priority in a rules fixture.
    pub fn allow_priority_floats(&mut self) {
        self.game.mana_floats = [managym::state::player::ManaFloats::All; 2];
        self.game.scenario_refresh_priority().unwrap();
    }

    pub fn new(
        player0_deck: BTreeMap<String, usize>,
        player1_deck: BTreeMap<String, usize>,
        seed: u64,
    ) -> Scenario {
        let mut scenario = Self::opening(player0_deck, player1_deck, seed);
        scenario.keep_opening_hands();
        scenario
    }

    fn keep_opening_hands(&mut self) {
        while self.game.state.opening().is_some() {
            let index = self
                .game
                .action_space()
                .unwrap()
                .actions
                .iter()
                .position(|a| matches!(a, managym::agent::action::Action::Decline { .. }))
                .unwrap_or(0);
            self.game.step(index).unwrap();
        }
    }

    pub fn opening(
        player0_deck: BTreeMap<String, usize>,
        player1_deck: BTreeMap<String, usize>,
        seed: u64,
    ) -> Self {
        let p0 = PlayerConfig::new("p0", player0_deck);
        let p1 = PlayerConfig::new("p1", player1_deck);
        Scenario {
            game: Game::new(vec![p0, p1], seed, false),
        }
    }

    pub fn with_sideboards(
        player0_deck: BTreeMap<String, usize>,
        player1_deck: BTreeMap<String, usize>,
        player0_sideboard: BTreeMap<String, usize>,
        player1_sideboard: BTreeMap<String, usize>,
        seed: u64,
    ) -> Self {
        let mut scenario = Self {
            game: Game::new(
                vec![
                    PlayerConfig::new("p0", player0_deck).with_sideboard(player0_sideboard),
                    PlayerConfig::new("p1", player1_deck).with_sideboard(player1_sideboard),
                ],
                seed,
                false,
            ),
        };
        scenario.keep_opening_hands();
        scenario
    }

    pub fn game(&self) -> &Game {
        &self.game
    }

    pub fn game_mut(&mut self) -> &mut Game {
        &mut self.game
    }

    /// Silently move the first owned card with this name, from any zone, into
    /// the hand. Calling it twice finds the same copy.
    pub fn force_card_in_hand(&mut self, player: usize, card_name: &str) {
        let object = owned_card(self, player, card_name);
        forget_injected_knowledge(self, object, ZoneType::Hand);
        self.game
            .state
            .place_object(object, PlayerId(player), ZoneType::Hand);
    }

    pub fn force_cards_in_hand(&mut self, player: usize, card_name: &str, count: usize) {
        for _ in 0..count {
            self.force_card_in_hand(player, card_name);
        }
    }

    /// Silently put a copy onto the battlefield without enter triggers. Prefers a
    /// copy not yet on the battlefield; returns an existing permanent only when
    /// every copy is already there.
    pub fn force_permanent_on_battlefield(
        &mut self,
        player: usize,
        card_name: &str,
    ) -> PermanentId {
        let mut chosen_card_id = None;
        let mut existing_battlefield_permanent = None;
        for (index, object) in self.game.state.latest_objects() {
            if object.owner != PlayerId(player) || object.name != card_name {
                continue;
            }
            let object_id = index;
            if self.game.state.zones.zone_of(object_id) == Some(ZoneType::Battlefield) {
                if let Some(permanent_id) = self.game.state.permanent_of(object_id) {
                    if existing_battlefield_permanent.is_none() {
                        existing_battlefield_permanent = Some(permanent_id);
                    }
                    continue;
                }
            }
            chosen_card_id = Some(object_id);
            break;
        }

        let Some(object_id) = chosen_card_id else {
            if let Some(permanent_id) = existing_battlefield_permanent {
                return permanent_id;
            }
            panic!("card {card_name} not found for player {player}");
        };

        if self.game.state.zones.zone_of(object_id) == Some(ZoneType::Battlefield) {
            if let Some(permanent_id) = self.game.state.permanent_of(object_id) {
                return permanent_id;
            }
        } else {
            forget_injected_knowledge(self, object_id, ZoneType::Battlefield);
            self.game
                .state
                .place_object(object_id, PlayerId(player), ZoneType::Battlefield);
        }

        let permanent_id = PermanentId(self.game.state.permanents.len());
        let permanent = Permanent::new(
            self.game.state.id_gen.next_id(),
            object_id,
            &self.game.state[object_id],
        );
        self.game.state.permanents.push(Some(permanent));
        if self.game.state.object_to_permanent.len() <= object_id.slot() {
            self.game
                .state
                .object_to_permanent
                .resize(object_id.slot() + 1, None);
        }
        self.game.state.object_to_permanent[(object_id).slot()] = Some(permanent_id);
        permanent_id
    }

    pub fn set_player_mana_pool(&mut self, player: usize, mana: &str) {
        self.game.state.players[player].mana_pool = Mana::parse(mana).into();
    }
}

#[cfg(feature = "fixtures")]
impl Scenario {
    /// Capture this constructed decision for exact native forks.
    pub fn snapshot(&self) -> GameSnapshot {
        let mut env = Env::new(1, false, false);
        env.reset(
            ["a", "b"]
                .map(|name| PlayerConfig::new(name, deck(&[("Island", 40)])))
                .to_vec(),
        )
        .unwrap();
        *env.fixture_game_mut() = self.game().clone();
        env.snapshot().unwrap()
    }

    /// Play from the current decision twice, restoring the snapshot after the
    /// first continuation so the restore must recover the suspended position.
    pub fn assert_exact_restore(&mut self, resume: impl Fn(&mut Self)) {
        let start = self.snapshot();
        resume(self);
        let end = self.snapshot();

        self.restore(&start);
        assert_eq!(self.snapshot().state_digest(), start.state_digest());
        resume(self);
        assert_eq!(self.snapshot().state_digest(), end.state_digest());
    }

    /// Restore this scenario to a captured native decision.
    pub fn restore(&mut self, snapshot: &GameSnapshot) {
        let mut env = snapshot.restore(Default::default()).unwrap();
        *self.game_mut() = env.fixture_game_mut().clone();
    }
}

// ---------------------------------------------------------------------------
// Prepared games
// ---------------------------------------------------------------------------

/// Both players hold 16 of each basic plus 4 of each named card (seed 161).
/// Advances to player 0's main phase, empties both hands, and gives each
/// player twenty generic and four of each colored mana.
pub fn five_color_setup(names: &[&str]) -> Scenario {
    let mut s = five_color_unfunded_setup(names);
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    s.set_player_mana_pool(1, "20WWWWUUUUBBBBRRRRGGGG");
    s
}

/// Retain an active-player priority window in each step with trivial skipping on.
pub fn combat_priority_setup(names: &[&str]) -> Scenario {
    let mut s = five_color_setup(names);
    s.game_mut().skip_trivial = true;
    s.force_permanent_on_battlefield(0, "Mountain");
    s.allow_priority_floats();
    s
}

/// Retain both players' response windows with native trivial skipping enabled.
pub fn response_priority_setup(names: &[&str]) -> Scenario {
    let mut s = combat_priority_setup(names);
    s.force_permanent_on_battlefield(1, "Mountain");
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s
}

/// [`five_color_setup`] without floating mana: tests pay costs from lands
/// they play.
pub fn five_color_unfunded_setup(names: &[&str]) -> Scenario {
    let counted: Vec<(&str, usize)> = names.iter().map(|name| (*name, 4)).collect();
    five_color_unfunded_setup_counts(&counted)
}

/// [`five_color_setup`] with an explicit library copy count per card, for
/// tests that need more than four copies of one name.
pub fn five_color_setup_counts(counts: &[(&str, usize)]) -> Scenario {
    let mut s = five_color_unfunded_setup_counts(counts);
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    s.set_player_mana_pool(1, "20WWWWUUUUBBBBRRRRGGGG");
    s
}

fn five_color_unfunded_setup_counts(counts: &[(&str, usize)]) -> Scenario {
    let mut deck: BTreeMap<String, usize> = ["Plains", "Island", "Swamp", "Mountain", "Forest"]
        .into_iter()
        .map(|name| (name.into(), 16))
        .collect();
    for (name, count) in counts {
        deck.insert((*name).into(), *count);
    }
    let mut s = Scenario::new(deck.clone(), deck, 161);
    s.advance_to_active_step(0, StepKind::Main);
    s.game_mut().scenario_clear_hand(PlayerId(0));
    s.game_mut().scenario_clear_hand(PlayerId(1));
    s
}

// ---------------------------------------------------------------------------
// Hand, library and graveyard
// ---------------------------------------------------------------------------

fn forget_injected_knowledge(s: &mut Scenario, object: ObjectId, to: ZoneType) {
    let owner = s.game.state[object].owner;
    let from = s.game.state.zones.zone_of(object);
    if from == Some(ZoneType::Library) || to == ZoneType::Library {
        s.game.state.players[owner.0].known_library.forget_order();
    }
    if from == Some(ZoneType::Hand) && to != ZoneType::Hand {
        s.game.state.players[owner.0].known_hand.clear();
    }
}

/// Move every card in a player's hand back to their library (test setup —
/// removes castable noise so `PriorityCastSpell` is unambiguous).
pub fn clear_hand(s: &mut Scenario, player: usize) {
    let hand: Vec<ObjectId> = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Hand, PlayerId(player))
        .to_vec();
    for object in hand {
        forget_injected_knowledge(s, object, ZoneType::Library);
        s.game_mut()
            .state
            .place_object(object, PlayerId(player), ZoneType::Library);
    }
}

/// Move player 0's library copy into the hand through the zone-change
/// authority and refresh priority.
pub fn move_to_hand(s: &mut Scenario, name: &str) -> ObjectId {
    let id = library_card(s, 0, name);
    let id = s.game_mut().move_object(id, ZoneType::Hand);
    s.game_mut().scenario_refresh_priority().unwrap();
    id
}

/// Put a fresh library copy into the hand — `force_card_in_hand` re-finds the
/// same copy when called twice. Copies are searched in card-id order.
pub fn force_new_card_in_hand(s: &mut Scenario, player: usize, card_name: &str) -> ObjectId {
    let object = s
        .game()
        .state
        .latest_objects()
        .find_map(|(index, object)| {
            (object.owner == PlayerId(player)
                && object.name == card_name
                && s.game().state.zones.zone_of(index) == Some(ZoneType::Library))
            .then_some(index)
        })
        .unwrap_or_else(|| panic!("no library copy of {card_name} for player {player}"));
    forget_injected_knowledge(s, object, ZoneType::Hand);
    s.game_mut()
        .state
        .place_object(object, PlayerId(player), ZoneType::Hand);
    object
}

/// Move a library card into the hand, searching in library order (avoids
/// colliding with same-named cards already on the battlefield or in hand).
pub fn force_from_library(s: &mut Scenario, player: usize, name: &str) -> ObjectId {
    let game = s.game();
    let object_id = game
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(player))
        .iter()
        .copied()
        .find(|object_id| game.state[object_id].name == name)
        .unwrap_or_else(|| panic!("no {name} in player {player}'s library"));
    forget_injected_knowledge(s, object_id, ZoneType::Hand);
    s.game_mut()
        .state
        .place_object(object_id, PlayerId(player), ZoneType::Hand);
    object_id
}

/// Arrange a known prefix on top of player 0's library without generating
/// unrelated zone-change events. Returns the pinned cards, first on top.
pub fn pin_top(s: &mut Scenario, names: &[&str]) -> Vec<ObjectId> {
    pin_library_top(s, 0, names)
}

/// [`pin_top`] for `player`'s library.
pub fn pin_library_top(s: &mut Scenario, player: usize, names: &[&str]) -> Vec<ObjectId> {
    let mut objects = Vec::new();
    for name in names {
        let next = s
            .game()
            .state
            .zones
            .zone_objects(ZoneType::Library, PlayerId(player))
            .iter()
            .copied()
            .find(|id| s.game().state[*id].name == *name && !objects.contains(id))
            .unwrap();
        objects.push(next);
    }
    s.game_mut().state.players[player]
        .known_library
        .forget_order();
    for object in objects.iter().rev() {
        s.game_mut().state.zones.reposition(
            ZoneType::Library,
            PlayerId(player),
            *object,
            usize::MAX,
        );
    }
    objects
}

/// Move the card behind `object` to `zone` through the zone-change authority,
/// wherever earlier moves left it, and return the object it becomes.
pub fn move_card(s: &mut Scenario, object: ObjectId, zone: ZoneType) -> ObjectId {
    let object = now(s, object);
    s.game_mut().move_object(object, zone)
}

/// Move player `player`'s library copy of `name` to `zone` through the
/// zone-change authority (firing any enter or leave triggers).
pub fn move_from_library(s: &mut Scenario, player: usize, name: &str, zone: ZoneType) -> ObjectId {
    let object = library_card(s, player, name);
    s.game_mut().move_object(object, zone)
}

/// Silently move an owned hand or library card into the graveyard (e.g.
/// planting a Lesson).
pub fn plant_in_graveyard(s: &mut Scenario, player: usize, card_name: &str) -> ObjectId {
    let object = find_owned_card(s, player, card_name);
    forget_injected_knowledge(s, object, ZoneType::Graveyard);
    s.game_mut()
        .state
        .place_object(object, PlayerId(player), ZoneType::Graveyard);
    object
}

// ---------------------------------------------------------------------------
// Battlefield
// ---------------------------------------------------------------------------

pub fn force_lands(s: &mut Scenario, player: usize, land: &str, count: usize) {
    for _ in 0..count {
        s.force_permanent_on_battlefield(player, land);
    }
}

/// Put player 0's library copy onto the battlefield through the zone-change
/// authority (enter triggers fire) and refresh priority.
pub fn enter_battlefield(s: &mut Scenario, name: &str) -> PermanentId {
    let id = library_card(s, 0, name);
    let id = s.game_mut().move_object(id, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.game().state.permanent_of(id).unwrap()
}

/// Install an isolated layer witness without registering a card in the world.
/// Keep the fixture permanent and its exact object identity.
pub fn layer_fixture(
    s: &mut Scenario,
    name: &str,
    definition: PrintedCharacteristics,
) -> PermanentId {
    let id = s.force_permanent_on_battlefield(0, name);
    let object_id = card_of(s, id);
    let old = &s.game().state[object_id];
    let object = Object::from_definition(
        old.id,
        old.owner,
        old.definition_id,
        Arc::new(definition),
        old.kind(),
    );
    s.game_mut().state[object_id] = object;
    id
}

/// Put an owned hand or library copy onto the battlefield through the
/// zone-change authority, without refreshing priority.
pub fn put_onto_battlefield(s: &mut Scenario, player: usize, name: &str) -> PermanentId {
    let object = find_owned_card(s, player, name);
    let object = s.game_mut().move_object(object, ZoneType::Battlefield);
    s.game().state.permanent_of(object).unwrap()
}

/// Move an off-battlefield copy onto the battlefield through the real
/// zone-change path so its enters-the-battlefield triggers fire.
pub fn enters_battlefield_with_triggers(
    s: &mut Scenario,
    player: usize,
    name: &str,
) -> PermanentId {
    let object_id = find_owned_card_off_battlefield(s, player, name);
    let object_id = s.game_mut().move_object(object_id, ZoneType::Battlefield);
    s.game()
        .state
        .permanent_of(object_id)
        .expect("permanent should exist")
}

pub fn clear_summoning_sickness(s: &mut Scenario, id: PermanentId) {
    s.game_mut().state.permanents[id]
        .as_mut()
        .expect("permanent")
        .without_continuous_control = false;
}

/// Clear summoning sickness on player 0's first permanent with this name and
/// refresh priority so its tap abilities are offered.
pub fn ready(s: &mut Scenario, name: &str) {
    let source = permanent_named(s, name);
    s.game_mut().state.permanents[source]
        .as_mut()
        .unwrap()
        .without_continuous_control = false;
    s.game_mut().scenario_refresh_priority().unwrap();
}

/// Earthbend's animation alone (no counters, no delayed return): the
/// permanent becomes a 0/0 creature with haste in addition to its types.
pub fn animate(s: &mut Scenario, id: PermanentId) {
    let controller = s.game().state.permanents[id].as_ref().unwrap().controller;
    s.game_mut().animate_permanent(id, None, controller);
}

/// Record an until-end-of-turn continuous effect on a permanent, as a
/// resolving spell of player 0 would.
pub fn until_end_of_turn(s: &mut Scenario, id: PermanentId, modification: Modification) {
    let affected = s
        .game()
        .affected_permanent(id)
        .expect("permanent on the battlefield");
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [affected],
        modification,
        EffectDuration::EndOfTurn,
    );
}

/// The rule granting its holder protection from `quality` (CR 702.16).
pub fn protection(quality: SourceQuality) -> Modification {
    Modification::GrantStatic(Box::new(StaticAbility::Protection(quality)))
}

/// Record a continuous effect on a player.
pub fn player_effect(
    s: &mut Scenario,
    player: usize,
    modification: Modification,
    duration: EffectDuration,
) {
    s.game_mut().apply_continuous(
        None,
        PlayerId(player),
        [Affected::Player(PlayerId(player))],
        modification,
        duration,
    );
}

/// Set a permanent's counters of one kind, without events (scenario setup).
pub fn set_counters(s: &mut Scenario, id: PermanentId, kind: CounterKind, count: i32) {
    let current = s.game().state.permanents[id]
        .as_ref()
        .expect("permanent on the battlefield")
        .counter_count(kind);
    s.game_mut()
        .state
        .change_counters(id, kind, count - current);
}

pub fn controlled_permanents_named(name: &str) -> ObjectSelector {
    ObjectSelector::each_you_control(CardPredicate {
        named: Some(name.into()),
        ..Default::default()
    })
}

pub fn inject_ability(s: &mut Scenario, object_id: ObjectId, ability: Ability) {
    s.game_mut().state[object_id].abilities.push(ability);
}

/// The UR Lessons list both players use for Gran-Gran, Proft's Eidetic Memory
/// and Combustion Technique tests.
pub fn ur_lessons_deck() -> BTreeMap<String, usize> {
    [
        ("Island", 16),
        ("Mountain", 8),
        ("Gran-Gran", 3),
        ("Proft's Eidetic Memory", 3),
        ("Combustion Technique", 4),
        ("Accumulate Wisdom", 4),
        ("Pop Quiz", 2),
        ("Otter-Penguin", 2),
        ("Water Tribe Rallier", 2),
        ("Lightning Bolt", 2),
    ]
    .into_iter()
    .map(|(name, n)| (name.into(), n))
    .collect()
}

/// Both players on `ur_lessons_deck` (seed 88), at player 0's main phase.
pub fn ur_lessons_setup() -> Scenario {
    let mut s = Scenario::new(ur_lessons_deck(), ur_lessons_deck(), 88);
    s.advance_to_active_step(0, StepKind::Main);
    s
}

/// Set a player's speed (CR 702.179b-c) through the engine's own write path.
pub fn set_speed(s: &mut Scenario, player: usize, speed: u8) {
    s.game_mut().set_player_speed(PlayerId(player), speed);
}

/// Exile from the top of the library until `keep` cards are left.
pub fn shorten_library(s: &mut Scenario, player: usize, keep: usize) {
    while s.zone_size(player, ZoneType::Library) > keep {
        let top = crate::inspect::library_top(s, player);
        move_card(s, top, ZoneType::Exile);
    }
    s.game_mut().scenario_refresh_priority().unwrap();
}
