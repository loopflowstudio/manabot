use managym::{
    agent::action::{ActionSpaceKind, ActionType},
    flow::turn::StepKind,
    state::game_object::PlayerId,
};

use crate::support::game::*;

/// CR 117.3a — The active player receives priority at the start of a main phase.
#[test]
fn cr_117_3a_active_player_gets_priority_first() {
    let mut s = Scenario::new(deck(&[("Mountain", 40)]), deck(&[("Mountain", 40)]), 21);

    s.advance_to_step(StepKind::Main);

    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
}

/// CR 117.4 — If all players pass in succession on an empty stack, the game advances.
#[test]
fn cr_117_4_all_passes_with_empty_stack_advances_step() {
    let mut s = Scenario::new(deck(&[("Mountain", 40)]), deck(&[("Mountain", 40)]), 22);

    s.advance_to_active_step(0, StepKind::Main);
    s.pass_priority();
    s.pass_priority();

    assert_eq!(s.current_step(), StepKind::BeginningOfCombat);
}

/// Negative: nonactive player does not get sorcery-speed actions on opponent's turn.
#[test]
fn cr_117_negative_nonactive_player_has_only_pass_priority() {
    let mut s = Scenario::new(deck(&[("Mountain", 40)]), deck(&[("Mountain", 40)]), 23);

    s.advance_to_active_step(0, StepKind::Main);
    s.pass_priority();

    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    s.assert_action_not_available(ActionType::PriorityPlayLand);
    s.assert_action_not_available(ActionType::PriorityCastSpell);
    s.assert_action_available(ActionType::PriorityPassPriority);
}

#[test]
fn cr_117_3b_active_player_gets_priority_after_opponent_copies_a_spell() {
    use crate::support::{
        inspect::now,
        play::{cast, cast_card, resolve_top},
    };
    use managym::state::stack_object::StackObject;

    let mut s = super::response_priority_setup(&["Opt", "Fork"]);
    let opt = cast(&mut s, "Opt");
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let fork = force_new_card_in_hand(&mut s, 1, "Fork");
    cast_card(&mut s, fork);
    resolve_top(&mut s);

    let [StackObject::Spell(original), StackObject::Spell(copy)] =
        s.game().state.stack_objects.as_slice()
    else {
        panic!("Opt and its copy should be on the stack");
    };
    assert_eq!(original.object, now(&s, opt));
    assert_eq!(s.game().state[copy.object].name, "Opt");
    assert_eq!(s.game().state.stack_objects[1].controller(), PlayerId(1));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
}
