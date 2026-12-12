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

#[test]
fn sleight_of_hand_takes_one_of_the_top_two_and_bottoms_the_other() {
    use crate::support::{
        game::{five_color_setup, pin_top},
        inspect::library,
        play::{cast_owned, select_card, settle, spend_colorless},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Sleight of Hand", "Craw Wurm", "Gray Ogre"]);
    let top = pin_top(&mut s, &["Craw Wurm", "Gray Ogre"]);
    cast_owned(&mut s, "Sleight of Hand");
    spend_colorless(&mut s);
    s.pass_priority();
    s.pass_priority();
    select_card(&mut s, top[1]);
    settle(&mut s);
    let hand = crate::support::inspect::hand(&s, 0);
    assert!(hand.contains(&top[1]) || hand.iter().any(|h| s.game().state[*h].name == "Gray Ogre"));
    assert_eq!(
        *library(&s, 0).first().unwrap(),
        crate::support::inspect::now(&s, top[0])
    );
    assert_eq!(s.zone_size(0, ZoneType::Library), library(&s, 0).len());
}

/// Righteous Fury destroys only tapped creatures, on both sides, and gains 2
/// life for each one destroyed.
#[test]
fn righteous_fury_destroys_tapped_creatures_and_gains_two_life_each() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, settle},
    };

    let mut s = five_color_setup(&["Righteous Fury", "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let untapped = s.force_permanent_on_battlefield(1, "Gray Ogre");
    for id in [mine, theirs] {
        s.game_mut().state.permanents[id].as_mut().unwrap().tapped = true;
    }
    let life = s.life(0);
    cast(&mut s, "Righteous Fury");
    settle(&mut s);
    assert!(s.game().state.permanents[mine].is_none());
    assert!(s.game().state.permanents[theirs].is_none());
    assert!(s.game().state.permanents[untapped].is_some());
    s.assert_life(0, life + 4);
}
