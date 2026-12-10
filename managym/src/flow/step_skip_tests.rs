//! The step a priority pass leads to reads the same skip rule the turn
//! follows (CR 614.10, CR 500.11, CR 508.8).

use std::collections::BTreeMap;

use crate::{
    agent::action::Action,
    flow::{combat::AttackTarget, game::Game, turn::StepKind},
    state::{
        ability::{Actor, TurnStep},
        card::{ReplacementEffect, Skipped},
        effect::{Affected, EffectDuration, Modification},
        game_object::PlayerId,
        player::PlayerConfig,
    },
};

fn necrodominance_game() -> Game {
    let deck = BTreeMap::from([("Necrodominance".to_string(), 4), ("Swamp".to_string(), 36)]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("p0", deck.clone()),
            PlayerConfig::new("p1", deck),
        ],
        716,
        false,
    );
    game.keep_opening_hands();
    game.scenario_force_battlefield(PlayerId(0), "Necrodominance", true)
        .unwrap();
    game
}

/// Pass (or take the first offer) until `done` holds at a priority
/// decision on an empty stack.
fn pass_until(game: &mut Game, done: impl Fn(&Game) -> bool) {
    loop {
        let actions = &game.action_space().unwrap().actions;
        let pass = actions
            .iter()
            .position(|action| matches!(action, Action::PassPriority { .. }));
        if pass.is_some() && game.state.stack_objects.is_empty() && done(game) {
            return;
        }
        game.step(pass.unwrap_or(0)).unwrap();
    }
}

fn at(game: &Game, player: usize, step: StepKind) -> bool {
    game.active_player() == PlayerId(player) && game.state.turn.current_step_kind() == step
}

fn assert_passes_to(game: &mut Game, expected: StepKind) {
    let player = game.active_player();
    let current = game.visible_step();
    assert_eq!(game.step_after_passes(), expected);
    pass_until(game, |game| game.visible_step() != current);
    assert_eq!(game.active_player(), player);
    assert_eq!(game.visible_step(), expected);
}

#[test]
fn passing_in_upkeep_leads_past_a_skipped_draw_step() {
    let mut game = necrodominance_game();
    pass_until(&mut game, |game| at(game, 1, StepKind::Upkeep));
    assert_eq!(
        game.step_after_passes(),
        StepKind::Draw,
        "the opponent draws"
    );

    pass_until(&mut game, |game| at(game, 0, StepKind::Upkeep));
    assert_passes_to(&mut game, StepKind::Main);
}

#[test]
fn passing_in_the_main_phase_leads_past_skipped_combat() {
    let mut game = necrodominance_game();
    pass_until(&mut game, |game| at(game, 0, StepKind::Main));
    assert_eq!(game.step_after_passes(), StepKind::BeginningOfCombat);

    game.apply_continuous(
        None,
        PlayerId(0),
        [Affected::Player(PlayerId(0))],
        Modification::replacement(ReplacementEffect::Skip {
            who: Actor::You,
            what: Skipped::CombatPhases,
        }),
        EffectDuration::Indefinite,
    );
    assert_passes_to(&mut game, StepKind::PostcombatMain);
}

#[test]
fn passing_after_declaration_predicts_the_next_combat_step() {
    let mut empty = necrodominance_game();
    pass_until(&mut empty, |game| at(game, 0, StepKind::DeclareAttackers));

    let mut joined = empty.clone();
    let attacker = joined
        .create_token_attacking(
            "token.goblin_1_1_r",
            PlayerId(0),
            AttackTarget::Player(PlayerId(1)),
        )
        .unwrap();
    let mut removed = joined.clone();
    removed
        .state
        .combat
        .as_mut()
        .unwrap()
        .remove_from_combat(attacker);

    for (mut game, expected) in [
        (empty, StepKind::EndOfCombat),
        (joined, StepKind::DeclareBlockers),
        (removed, StepKind::DeclareBlockers),
    ] {
        assert_passes_to(&mut game, expected);
    }
}

#[test]
fn an_attackerless_declaration_keeps_derived_caches() {
    let mut game = necrodominance_game();
    pass_until(&mut game, |game| at(game, 0, StepKind::BeginningOfCombat));
    let board = game.layer_board();
    let index = game.trigger_index();

    pass_until(&mut game, |game| at(game, 0, StepKind::DeclareAttackers));
    assert!(game
        .state
        .combat
        .as_ref()
        .unwrap()
        .attack_targets
        .is_empty());
    assert!(std::sync::Arc::ptr_eq(&board, &game.layer_board()));
    assert!(std::sync::Arc::ptr_eq(&index, &game.trigger_index()));
}

/// CR 103.8a names whoever plays first, not a seat.
#[test]
fn the_starting_player_skips_the_first_draw_step_from_either_seat() {
    let deck = BTreeMap::from([("Swamp".to_string(), 40)]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("p0", deck.clone()),
            PlayerConfig::new("p1", deck),
        ],
        716,
        false,
    );
    game.keep_opening_hands();
    assert_eq!(game.step_after_passes(), StepKind::Main);

    let draw = Skipped::Step(TurnStep::Draw);
    for starting in [PlayerId(0), PlayerId(1)] {
        game.state.turn.active_player = starting;
        assert!(game.skips(starting, draw));
        assert!(!game.skips(PlayerId(1 - starting.0), draw));
    }
}
