use crate::support::{
    game::five_color_setup,
    inspect::{counters, permanent_named},
    play::{activate, enter_and_settle, settle},
};

#[test]
fn heroes_bane_adds_power_including_the_anthem() {
    let mut s = five_color_setup(&["Heroes' Bane", "Wilt-Leaf Liege"]);
    s.force_permanent_on_battlefield(0, "Wilt-Leaf Liege");
    enter_and_settle(&mut s, "Heroes' Bane");
    let hydra = permanent_named(&s, "Heroes' Bane");
    assert_eq!(counters(&s, hydra), 4);
    activate(&mut s, hydra, 0);
    settle(&mut s);
    assert_eq!(counters(&s, hydra), 9);
}

#[test]
fn heroes_bane_uses_its_power_once_on_resolution_and_floors_it_at_zero() {
    use crate::support::game::until_end_of_turn;
    use managym::state::effect::Modification;
    let mut s = five_color_setup(&["Heroes' Bane"]);
    enter_and_settle(&mut s, "Heroes' Bane");
    let hydra = permanent_named(&s, "Heroes' Bane");
    activate(&mut s, hydra, 0);
    for (change, added) in [(-5, 0), (2, 6)] {
        let mut branch = s.clone();
        until_end_of_turn(&mut branch, hydra, Modification::pump(change, 0));
        assert_eq!(branch.game().characteristics(hydra).power, 4 + change);
        settle(&mut branch);
        assert_eq!(counters(&branch, hydra), 4 + added);
    }
}
