//! Bounded public learning projection maintained at the authoritative event append.
//! Observation reads share the immutable suffix: no ledger replay, no permanent
//! slot reconstruction. Native zone moves expire links before recording arrivals.

use super::observation_layout::history;

use crate::{
    agent::observation::Observation,
    flow::{
        event::{DamageTarget, GameEvent},
        game::Game,
    },
    state::{
        game_object::{ObjectId, PlayerId, PublicId, Target},
        zone::ZoneType,
    },
};
use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
};

pub const HISTORY_DIM: usize = history::WIDTH;
/// The policy rows a window keeps; day/night rows sit between them.
pub const HISTORY_LIMIT: usize = 32;
pub type HistoryWindow = Arc<VecDeque<HistoryEvent>>;

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum HistoryReference {
    Unavailable,
    Player(PlayerId),
    Card {
        definition: Option<u32>,
        owner: PlayerId,
        zone: Option<ZoneType>,
        context_id: Option<i32>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[repr(u8)]
pub enum HistoryKind {
    Arrival,
    Damage,
    Life,
    Cast,
    Resolved,
    Countered,
    /// It became day (amount 0) or night (amount 1) (CR 732). A public
    /// change the policy reads from the present turn state instead, so the
    /// policy encoder skips it and it never displaces a policy row.
    DayNight,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct HistoryEvent {
    pub kind: HistoryKind,
    pub amount: i32,
    pub source: HistoryReference,
    pub target: HistoryReference,
}

impl HistoryEvent {
    /// Whether the policy encoder reads this row.
    pub fn policy_row(&self) -> bool {
        self.kind != HistoryKind::DayNight
    }
}

fn public(zone: ZoneType) -> bool {
    matches!(
        zone,
        ZoneType::Battlefield
            | ZoneType::Stack
            | ZoneType::Graveyard
            | ZoneType::Exile
            | ZoneType::Command
    )
}

fn object_reference(game: &Game, object: ObjectId) -> HistoryReference {
    let Some(zone) = game
        .state
        .zones
        .zone_of(object)
        .filter(|zone| public(*zone))
    else {
        return HistoryReference::Unavailable;
    };
    if game.is_face_down_in_exile(object) {
        return HistoryReference::Unavailable;
    }
    let data = &game.state[object];
    HistoryReference::Card {
        definition: data.definition_id.catalog_id().map(|id| id.0),
        owner: data.owner,
        zone: Some(zone),
        context_id: Some(game.observed_object_id(object).0 as i32),
    }
}

// Damage and counter-source payloads name a physical card, not the exact
// originating incarnation. A delayed effect must not route to a returned object.
// Retain only a definition currently public at emission; hidden sources and
// causal source zone/incarnation remain unavailable.
fn source_reference(game: &Game, source: Option<ObjectId>) -> HistoryReference {
    let mut reference = source
        .map(|object| object_reference(game, object))
        .unwrap_or(HistoryReference::Unavailable);
    if let HistoryReference::Card {
        zone, context_id, ..
    } = &mut reference
    {
        *zone = None;
        *context_id = None;
    }
    reference
}

fn target_reference(game: &Game, target: Target) -> HistoryReference {
    match target {
        Target::Player(player) => HistoryReference::Player(player),
        Target::StackSpell(object_id) => object_reference(game, object_id),
        Target::StackAbility(id) => game
            .stack_ability_source(id)
            .map(|object_id| object_reference(game, object_id))
            .unwrap_or(HistoryReference::Unavailable),
        Target::GraveyardCard(object) => object_reference(game, object),
        Target::Permanent(id) => game
            .permanent_object(id)
            .map(|exact| object_reference(game, exact))
            .unwrap_or(HistoryReference::Unavailable),
    }
}

/// A departed appearance keeps its historical definition and zone. Its live
/// object link cannot follow the physical card or its battlefield alias.
pub(crate) fn expire_links(game: &mut Game, id: PublicId, battlefield_alias: Option<PublicId>) {
    let matches = |reference: &HistoryReference| {
        matches!(reference, HistoryReference::Card { context_id: Some(context), .. }
            if *context == id.0 as i32 || battlefield_alias.is_some_and(|alias| *context == alias.0 as i32))
    };
    if game
        .policy_history
        .iter()
        .any(|row| matches(&row.source) || matches(&row.target))
    {
        for row in Arc::make_mut(&mut game.policy_history) {
            for reference in [&mut row.source, &mut row.target] {
                if matches(reference) {
                    if let HistoryReference::Card { context_id, .. } = reference {
                        *context_id = None;
                    }
                }
            }
        }
    }
}

/// Update the derived suffix at the same append that owns the committed ledger.
/// Work is bounded by 4*HISTORY_LIMIT reference comparisons plus the current
/// event's target count, independent of game length. Clones share
/// this copy-on-write projection; it never executes or reconstructs rules.
pub(crate) fn record(game: &mut Game, event: &GameEvent) {
    use HistoryKind::*;
    if let GameEvent::CardMoved {
        object_id: object,
        departed,
        ..
    } = event
    {
        let id = game.state[*object].id;
        let alias = departed
            .and_then(|id| game.object_lki(id))
            .map(|lki| lki.presentation_id);
        expire_links(game, id, alias);
    }
    let unknown = HistoryReference::Unavailable;
    let (kind, amount, source, targets) = match event {
        GameEvent::CardMoved {
            object_id: object,
            to,
            face_down,
            ..
        } if public(*to) => {
            // A face-down arrival is public, but not which card it was.
            let source = if *face_down {
                unknown.clone()
            } else {
                object_reference(game, *object)
            };
            (Arrival, 0, source, vec![unknown])
        }
        GameEvent::DamageDealt {
            source,
            target,
            amount,
            ..
        } => {
            let target = match target {
                DamageTarget::Player(id) => Target::Player(*id),
                DamageTarget::Permanent(id) => Target::Permanent(*id),
            };
            (
                Damage,
                *amount as i32,
                source_reference(game, *source),
                vec![target_reference(game, target)],
            )
        }
        GameEvent::LifeChanged {
            player, old, new, ..
        } => (
            Life,
            new - old,
            unknown,
            vec![HistoryReference::Player(*player)],
        ),
        GameEvent::SpellCast {
            object_id: object,
            targets,
            ..
        } => (
            Cast,
            0,
            object_reference(game, *object),
            if targets.is_empty() {
                vec![unknown]
            } else {
                targets
                    .iter()
                    .map(|target| target_reference(game, *target))
                    .collect()
            },
        ),
        GameEvent::SpellResolved { object_id: object } => {
            (Resolved, 0, object_reference(game, *object), vec![unknown])
        }
        GameEvent::SpellCountered {
            object_id: object,
            by,
        } => (
            Countered,
            0,
            source_reference(game, *by),
            vec![object_reference(game, *object)],
        ),
        GameEvent::DayNightChanged { to, .. } => (
            DayNight,
            match to {
                crate::state::ability::DayNight::Day => 0,
                crate::state::ability::DayNight::Night => 1,
            },
            unknown.clone(),
            vec![unknown],
        ),
        // The countered ability is gone; its source card stands for it.
        GameEvent::AbilityCountered {
            source_object, by, ..
        } => (
            Countered,
            0,
            source_reference(game, *by),
            vec![source_reference(game, Some(*source_object))],
        ),
        _ => return,
    };
    let history = Arc::make_mut(&mut game.policy_history);
    for target in targets {
        let event = HistoryEvent {
            kind,
            amount,
            source: source.clone(),
            target,
        };
        // Policy rows are bounded as if day/night rows were absent, and
        // day/night rows by the same limit, oldest first.
        let full = |history: &VecDeque<HistoryEvent>| {
            history
                .iter()
                .filter(|row| row.policy_row() == event.policy_row())
                .count()
                == HISTORY_LIMIT
        };
        if full(history) {
            let oldest = history
                .iter()
                .position(|row| row.policy_row() == event.policy_row())
                .expect("a full window holds a row of this class");
            if event.policy_row() {
                // Day/night rows before the oldest policy row go with it.
                history.drain(..=oldest);
            } else {
                history.remove(oldest);
            }
        }
        history.push_back(event);
    }
}

/// v1 rows: kind, signed amount; two references each containing definition+1,
/// owner role (0 unknown, 1 viewer, 2 opponent), zone+1, context index (-1 absent),
/// availability (0 unknown, 1 exact current object/player, 2 definition without a current link).
/// A context is the zero-based object-table index of the object's one row
/// (`object_to_index`): a card, a permanent or a stack row.
pub fn encode(
    obs: &Observation,
    capacity: usize,
    object_to_index: &HashMap<i32, i32>,
) -> Vec<[i64; HISTORY_DIM]> {
    encode_rows(obs, capacity, |id| {
        object_to_index.get(&id).map(|index| *index as usize)
    })
}

/// Rows whose object contexts `context` resolves from an object id.
pub(crate) fn encode_rows(
    obs: &Observation,
    capacity: usize,
    context: impl Fn(i32) -> Option<usize>,
) -> Vec<[i64; HISTORY_DIM]> {
    let reference = |value: &HistoryReference| -> [i64; 5] {
        let role = |owner: PlayerId| {
            if owner.0 as i32 == obs.turn.agent_player_id {
                1
            } else {
                2
            }
        };
        match value {
            HistoryReference::Unavailable => [0, 0, 0, -1, 0],
            HistoryReference::Player(player) => [0, role(*player), 0, role(*player) - 1, 1],
            HistoryReference::Card {
                definition,
                owner,
                zone,
                context_id,
            } => {
                let context = context_id.and_then(&context);
                [
                    definition.map_or(0, |id| (u64::from(id) + 1) as i64),
                    role(*owner),
                    zone.map(|zone| (zone as usize + 1) as i64).unwrap_or(0),
                    context.map(|v| v as i64).unwrap_or(-1),
                    if context.is_some() { 1 } else { 2 },
                ]
            }
        }
    };
    let policy_rows = obs.policy_history.iter().filter(|event| event.policy_row());
    policy_rows
        .clone()
        .skip(policy_rows.count().saturating_sub(capacity))
        .map(|event| {
            let mut row = [0; HISTORY_DIM];
            row[history::KIND] = event.kind as u8 as i64;
            row[history::AMOUNT] = event.amount as i64;
            row[history::SOURCE_DEFINITION..history::TARGET_DEFINITION]
                .copy_from_slice(&reference(&event.source));
            row[history::TARGET_DEFINITION..history::WIDTH]
                .copy_from_slice(&reference(&event.target));
            row
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{game_object::PublicId, player::PlayerConfig};

    /// The v11 encoder's valid history rows, at `capacity` rows.
    fn rows(obs: &Observation, capacity: usize) -> Vec<Vec<f32>> {
        let mut config = crate::agent::observation_encoder::ObservationEncoderConfig::default();
        config.layout.limits.events = capacity;
        config.layout.policy_history = true;
        crate::agent::observation_rows::InputRows::read(obs, &config)
            .unwrap()
            .seat("events", 0)
            .to_vec()
    }

    fn game() -> Game {
        Game::new(
            vec![
                PlayerConfig::new(
                    "a",
                    [("Mountain".into(), 20), ("Lightning Bolt".into(), 20)].into(),
                ),
                PlayerConfig::new(
                    "b",
                    [("Forest".into(), 20), ("Llanowar Elves".into(), 20)].into(),
                ),
            ],
            111,
            false,
        )
    }

    #[test]
    fn history_survives_drain_departure_reentry_and_hidden_reassignment() {
        let mut game = game();
        let objects: Vec<_> = game.state.zones.latest().collect();
        let (object, other) = (objects[0], objects[40]);
        let object = game.move_object(object, ZoneType::Stack);
        let other = game.move_object(other, ZoneType::Battlefield);
        let target = game.state.permanent_of(other).unwrap();
        game.emit(GameEvent::SpellCast {
            object_id: object,
            targets: vec![Target::Permanent(target)],
            caster: PlayerId(0),
            spend_before: 0,
            spend_after: 0,
        });
        let initial = Observation::for_player(&game, PlayerId(0));
        let cast = initial.policy_history.back().unwrap();
        assert!(matches!(
            cast.source,
            HistoryReference::Card {
                context_id: Some(_),
                ..
            }
        ));
        assert!(matches!(
            cast.target,
            HistoryReference::Card {
                context_id: Some(_),
                ..
            }
        ));
        let expected = rows(&initial, 32);
        game.take_observation_events();
        assert_eq!(
            expected,
            rows(&Observation::for_player(&game, PlayerId(0)), 32)
        );
        // Consistent presentation-ID renaming cannot alter learned rows.
        for object in game.state.objects.iter_mut() {
            object.id = PublicId(object.id.0 + 1000);
        }
        for row in Arc::make_mut(&mut game.policy_history) {
            for reference in [&mut row.source, &mut row.target] {
                if let HistoryReference::Card {
                    context_id: Some(id),
                    ..
                } = reference
                {
                    *id += 1000;
                }
            }
        }
        assert_eq!(
            expected,
            rows(&Observation::for_player(&game, PlayerId(0)), 32)
        );
        let object = game.move_object(object, ZoneType::Hand);
        let other = game.move_object(other, ZoneType::Graveyard);
        game.move_object(other, ZoneType::Battlefield);
        let projected = Observation::for_player(&game, PlayerId(0));
        let cast = projected
            .policy_history
            .iter()
            .find(|event| event.kind == HistoryKind::Cast)
            .unwrap();
        assert!(matches!(
            cast.source,
            HistoryReference::Card {
                context_id: None,
                ..
            }
        ));
        assert!(matches!(
            cast.target,
            HistoryReference::Card {
                context_id: None,
                ..
            }
        ));
        let before = rows(&projected, 32);
        // Future hidden placement cannot rewrite a previously public identity.
        game.state
            .place_object(object, PlayerId(0), ZoneType::Library);
        assert_eq!(
            before,
            rows(&Observation::for_player(&game, PlayerId(0)), 32)
        );
        assert!(self::game().policy_history.is_empty());
    }

    #[test]
    fn history_is_bounded_public_and_viewer_relative() {
        let mut game = game();
        // Private hand movements must not consume the public history budget.
        for index in 0..40 {
            game.emit(GameEvent::LifeChanged {
                player: PlayerId(1),
                old: 20,
                new: 20 - index,
                gain_ordinal: 0,
            });
            let object = game.state.zones.latest().nth(index as usize).unwrap();
            game.move_object(object, ZoneType::Hand);
        }
        let first = Observation::for_player(&game, PlayerId(0));
        let second = Observation::for_player(&game, PlayerId(1));
        assert_eq!(first.policy_history.len(), HISTORY_LIMIT);
        let a = rows(&first, 3);
        let b = rows(&second, 3);
        assert_eq!(
            a.iter().map(|row| row[1]).collect::<Vec<_>>(),
            vec![-37.0, -38.0, -39.0]
        );
        assert_eq!(a[0][8], 2.0);
        assert_eq!(b[0][8], 1.0);
        assert_eq!(a[0][10], 1.0);
        assert_eq!(b[0][10], 0.0);
        game.scenario_set_life(PlayerId(0), 12);
        assert!(game.policy_history.is_empty());
        assert_eq!(a[0][6], 0.0); // unavailable source
    }
    /// Day/night rows never reach the policy encoder or displace one of
    /// its rows, and are themselves bounded.
    #[test]
    fn day_night_rows_leave_policy_rows_unchanged() {
        use crate::state::ability::DayNight;
        let life = |game: &mut Game, new: i32| {
            game.emit(GameEvent::LifeChanged {
                player: PlayerId(1),
                old: 20,
                new,
                gain_ordinal: 0,
            });
        };
        let mut plain = game();
        let mut flipping = game();
        for index in 0..40 {
            life(&mut plain, index);
            life(&mut flipping, index);
            for to in [DayNight::Night, DayNight::Day] {
                flipping.emit(GameEvent::DayNightChanged { from: None, to });
            }
        }
        let policy = |game: &Game| rows(&Observation::for_player(game, PlayerId(0)), 32);
        assert_eq!(policy(&plain), policy(&flipping));
        let window = &flipping.policy_history;
        assert_eq!(
            window.iter().filter(|row| row.policy_row()).count(),
            HISTORY_LIMIT
        );
        assert_eq!(window.len(), 2 * HISTORY_LIMIT);
        assert_eq!(window.back().unwrap().kind, HistoryKind::DayNight);
    }

    #[test]
    fn observations_share_bounded_suffix_and_forks_isolate_it() {
        let mut game = game();
        game.create_token("token.ally", PlayerId(0));
        let token = game.state.zones.latest().last().unwrap();
        let permanent = game.state.permanent_of(token).unwrap();
        game.emit(GameEvent::DamageDealt {
            source: Some(token),
            target: DamageTarget::Permanent(permanent),
            amount: 1,
            combat: false,
        });
        let root = game.policy_history.clone();
        for _ in 0..2048 {
            game.emit(GameEvent::TurnStarted {
                player: PlayerId(0),
                turn_number: 1,
            });
        }
        assert!(game.state.events.len() > 2048);
        for _ in 0..8 {
            let obs = Observation::for_player(&game, PlayerId(0));
            // An observation is an O(1) shared-suffix read, regardless of ledger
            // length. No history-off encoding walks these rows.
            assert!(Arc::ptr_eq(&root, &obs.policy_history));
            assert_eq!(rows(&obs, 32).len(), 2);
        }
        assert!(matches!(
            root.back().unwrap().source,
            HistoryReference::Card {
                zone: None,
                context_id: None,
                ..
            }
        ));
        let target = &root.back().unwrap().target;
        assert!(matches!(
            target,
            HistoryReference::Card {
                context_id: Some(_),
                ..
            }
        ));
        let mut fork = game.clone();
        assert!(Arc::ptr_eq(&root, &fork.policy_history));
        fork.move_object(token, ZoneType::Graveyard);
        assert_ne!(fork.policy_history, root);
        assert!(Arc::ptr_eq(&root, &game.policy_history));
    }
    #[test]
    fn physical_card_slots_are_only_routing() {
        let root = |source: usize, destination: usize| {
            let mut game = game();
            let objects: Vec<_> = game.state.zones.latest().collect();
            let (source, destination) = (objects[source], objects[destination]);
            game.scenario_clear_hand(PlayerId(0));
            game.scenario_clear_hand(PlayerId(1));
            let source =
                game.push_spell_to_stack(source, PlayerId(0), vec![], vec![], Default::default());
            let destination = game.move_object(destination, ZoneType::Battlefield);
            let target = game.state.permanent_of(destination).unwrap();
            game.emit(GameEvent::SpellCast {
                object_id: source,
                targets: vec![Target::Permanent(target)],
                caster: PlayerId(0),
                spend_before: 0,
                spend_after: 0,
            });
            Observation::for_player(&game, PlayerId(0))
        };
        // Identical public definitions instantiated in different physical slots.
        let first = root(0, 40);
        let second = root(1, 41);
        let spell = |obs: &Observation| obs.stack_objects[0].spell.as_ref().unwrap().object_id;
        assert_ne!(spell(&first), spell(&second));
        assert_eq!(rows(&first, 32), rows(&second, 32));
    }
}
