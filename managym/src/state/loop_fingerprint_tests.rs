//! CR 104.4b loop fingerprint: what a repeating mandatory loop may vary
//! from cycle to cycle, and what it must not.

use std::collections::BTreeMap;

use crate::{
    flow::game::Game,
    state::{
        game_object::PublicId, permanent::CounterKind, player::PlayerConfig,
        stack_object::StackObject,
    },
};

fn game() -> Game {
    let deck = BTreeMap::from([
        ("Gray Ogre".into(), 12),
        ("Lightning Bolt".into(), 4),
        ("Mountain".into(), 24),
    ]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("p0", deck.clone()),
            PlayerConfig::new("p1", deck),
        ],
        1044,
        false,
    );
    game.keep_opening_hands();
    game
}

/// Poison is a total the watch tracks itself; other player counters are
/// used up by a chain and stay.
#[test]
fn poison_is_left_to_the_watch_and_other_player_counters_stay() {
    let mut game = game();
    let base = game.state.loop_fingerprint();
    game.state.players[1]
        .counters
        .change(CounterKind::Poison, 3);
    assert_eq!(game.state.loop_fingerprint(), base);
    game.state.players[1]
        .counters
        .change(CounterKind::Charge, 1);
    assert_ne!(game.state.loop_fingerprint(), base);
}

/// A stack object's id is its allocation order, renumbered each cycle.
#[test]
fn stack_object_ids_are_not_part_of_the_loop_state() {
    let mut game = game();
    let bolt = game
        .state
        .latest_objects()
        .find(|(_, object)| object.name == "Lightning Bolt")
        .unwrap()
        .0;
    let controller = game.state[bolt].owner;
    game.announce_spell_on_stack(controller, bolt, Default::default())
        .unwrap();
    let base = game.state.loop_fingerprint();
    let StackObject::Spell(spell) = &mut game.state.stack_objects[0] else {
        unreachable!("a spell was pushed");
    };
    spell.id = PublicId(spell.id.0 + 1_000);
    assert_eq!(game.state.loop_fingerprint(), base);
}

/// Only the count of an ability's uses saturates; which ability it is
/// stays exact however large its identities.
#[test]
fn ability_counts_saturate_but_their_sources_stay_distinct() {
    let mut game = game();
    // The last Ogres allocated, whose identities exceed the saturation.
    let ogres: Vec<_> = game
        .state
        .latest_objects()
        .filter(|(_, object)| object.name == "Gray Ogre")
        .map(|(id, object)| (id, object.definition_id))
        .collect();
    let [.., (first, definition), (second, _)] = ogres[..] else {
        unreachable!("the deck holds Ogres");
    };
    let fingerprint_with = |game: &mut Game, object, count| {
        game.state.turn.ability_resolutions_this_turn = Default::default();
        game.state.turn.ability_resolutions_this_turn.insert(
            crate::state::ability::AbilityKey::printed(object, definition, 0),
            count,
        );
        game.state.loop_fingerprint()
    };
    let many = fingerprint_with(&mut game, first, 20);
    assert_eq!(fingerprint_with(&mut game, first, 30), many);
    assert_ne!(fingerprint_with(&mut game, first, 3), many);
    assert_ne!(fingerprint_with(&mut game, second, 20), many);
}

/// Per-turn ability counts stay sorted by key, and a fork's counts never see
/// writes made after it was taken.
#[test]
fn turn_ability_counts_are_sorted_and_isolated_across_clones() {
    use crate::state::ability::AbilityKey;
    let game = game();
    let mut ids: Vec<_> = game
        .state
        .latest_objects()
        .map(|(id, object)| (id, object.definition_id))
        .take(3)
        .collect();
    ids.sort();
    let key = |n: usize| AbilityKey::printed(ids[n].0, ids[n].1, 0);
    let mut counts = crate::flow::turn::TurnAbilityCounts::default();
    assert_eq!(counts.increment(key(2)), 1);
    assert_eq!(counts.increment(key(0)), 1);
    assert_eq!(counts.increment(key(2)), 2);
    let sources: Vec<_> = counts.iter().map(|(k, c)| (k.source, c)).collect();
    assert_eq!(sources, [(ids[0].0, 1), (ids[2].0, 2)]);

    let fork = counts.clone();
    counts.increment(key(0));
    counts.increment(key(1));
    assert_eq!((fork.get(&key(0)), fork.get(&key(1))), (Some(1), None));
    assert_eq!(
        (counts.get(&key(0)), counts.get(&key(1))),
        (Some(2), Some(1))
    );
    assert_eq!(counts.range(key(1)..).count(), 2);
    counts.clear();
    assert!(counts.is_empty() && fork.len() == 2);
}

/// Search forks drop the parent's undrained projections, never its rules
/// state, and an exact clone keeps everything.
#[test]
fn forks_drop_projections_without_touching_the_parent() {
    use crate::decision::ObjectCandidateAddress;
    let mut game = game();
    let event = game.state.observation_events[0].clone();
    game.state.observation_events_mut().push(event);
    game.semantic_object_candidates.borrow_mut().insert(
        ObjectCandidateAddress {
            decision_fingerprint: "f".into(),
            offer_id: 0,
            role: 0,
            candidate_id: 0,
        },
        game.state.latest_objects().next().unwrap().0,
    );
    let events = game.state.observation_events.len();
    assert!(events > 1);

    for fork in [game.fork_observed(), game.fork_unobserved()] {
        assert!(fork.state.observation_events.is_empty());
        assert!(fork
            .semantic_object_candidates
            .borrow()
            .keys()
            .next()
            .is_none());
        assert_eq!(fork.state.loop_fingerprint(), game.state.loop_fingerprint());
    }
    let unobserved = game.fork_unobserved();
    assert!(!unobserved.record_viewer_history && unobserved.seen.is_none());
    assert!(game.fork_observed().record_viewer_history);

    let mut playout = game.clone();
    playout.enter_unobserved_playout();
    assert!(playout.state.observation_events.is_empty());
    assert!(playout
        .semantic_object_candidates
        .borrow()
        .keys()
        .next()
        .is_none());
    assert!(!playout.record_viewer_history && playout.seen.is_none());

    let exact = game.clone();
    assert_eq!(exact.state.observation_events.len(), events);
    assert!(exact
        .semantic_object_candidates
        .borrow()
        .keys()
        .next()
        .is_some());
    assert_eq!(game.state.observation_events.len(), events);
    assert!(game
        .semantic_object_candidates
        .borrow()
        .keys()
        .next()
        .is_some());
}
