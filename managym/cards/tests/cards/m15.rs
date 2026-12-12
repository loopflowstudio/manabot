//! Tests for cards filed in `src/m15.rs`, in card order.

use crate::support::inspect::permanent_of;
use crate::support::{
    game::five_color_setup,
    play::{activate, cast_owned, choose_mode, pass_until, settle, spend_colorless},
};
use managym::{
    agent::action::ActionSpaceKind,
    state::game_object::{PlayerId, Target},
};

#[test]
fn meteorite_deals_two_on_entry_and_taps_for_any_color() {
    let mut s = five_color_setup(&["Meteorite"]);
    s.allow_priority_floats();
    let object = cast_owned(&mut s, "Meteorite");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    s.assert_life(1, 18);
    let meteorite = permanent_of(&s, object).unwrap();
    s.set_player_mana_pool(0, "");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, meteorite, 0);
    choose_mode(&mut s, 2);
    assert_eq!(
        s.game().state.players[0].mana_pool,
        managym::state::mana::Mana::parse("B")
    );
}

#[test]
fn return_to_the_ranks_returns_x_cheap_creatures() {
    use crate::support::play::{cast_owned, choose_mode, settle, spend_colorless};
    let mut s = crate::support::game::five_color_setup(&[
        "Return to the Ranks",
        "Llanowar Elves",
        "Gray Ogre",
    ]);
    let elves = crate::support::game::plant_in_graveyard(&mut s, 0, "Llanowar Elves");
    cast_owned(&mut s, "Return to the Ranks");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(managym::state::game_object::Target::GraveyardCard(elves)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Llanowar Elves").len(), 1);
}
