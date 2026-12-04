#[test]
fn printed_creature_bear_cub() {
    crate::printed_creature_combat("Bear Cub", 2, 2, &[]);
}

#[test]
fn temporal_manipulation_takes_the_next_turn_and_newer_extra_turns_go_first() {
    use crate::support::{
        game::five_color_unfunded_setup,
        play::{activate, play_and_settle, settle},
    };
    use managym::{flow::zones::TransformCause, state::game_object::PlayerId};

    let mut s = five_color_unfunded_setup(&["Temporal Manipulation", "The Legend of Kuruk"]);
    let kuruk = s.force_permanent_on_battlefield(1, "The Legend of Kuruk");
    s.game_mut()
        .transform_permanent(kuruk, TransformCause::Instruction);
    s.set_player_mana_pool(0, "3UU");
    play_and_settle(&mut s, "Temporal Manipulation");
    assert_eq!(extra_turn_players(&s), [PlayerId(0)]);
    let turn = s.game().state.turn.turn_number;
    let assert_turn = |s: &mut crate::support::game::Scenario, offset, seat| {
        s.advance_until(
            |s| s.game().state.turn.turn_number == turn + offset,
            "the next turn begins".into(),
        );
        assert_eq!(s.active_player(), seat);
    };

    assert_turn(&mut s.clone(), 1, 0);

    s.pass_priority();
    s.set_player_mana_pool(1, "20");
    activate(&mut s, kuruk, 0);
    settle(&mut s);
    assert_eq!(extra_turn_players(&s), [PlayerId(0), PlayerId(1)]);
    assert_turn(&mut s, 1, 1);
    assert_turn(&mut s, 2, 0);
}

fn extra_turn_players(
    s: &crate::support::game::Scenario,
) -> Vec<managym::state::game_object::PlayerId> {
    s.game()
        .state
        .turn
        .extra_turns
        .iter()
        .map(|turn| turn.player)
        .collect()
}
