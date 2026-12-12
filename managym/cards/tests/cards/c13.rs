//! Commander 2013 card behavior.

#[test]
fn foundations_permanent_angel_of_finality() {
    use crate::support::game::{five_color_setup, plant_in_graveyard};
    use crate::support::inspect::zone_of;
    use crate::support::play::{cast, pass_until, settle, spend_colorless};
    use managym::agent::action::ActionSpaceKind;
    use managym::state::game_object::{PlayerId, Target};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Angel of Finality", "Gray Ogre"]);
    let own = plant_in_graveyard(&mut s, 0, "Forest");
    let card = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let land = plant_in_graveyard(&mut s, 1, "Forest");
    cast(&mut s, "Angel of Finality");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    let mut self_target = s.clone();
    assert!(self_target.choose_target(Target::Player(PlayerId(0))));
    settle(&mut self_target);
    assert_eq!(zone_of(&self_target, own), Some(ZoneType::Exile));
    assert_eq!(zone_of(&self_target, card), Some(ZoneType::Graveyard));
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, own), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, land), Some(ZoneType::Exile));
}

/// Primal Vigor doubles tokens and +1/+1 counters for every player, not only
/// its controller (CR 614.1a).
#[test]
fn primal_vigor_doubles_tokens_for_any_player() {
    use crate::support::{game::five_color_setup, play::play_and_settle};
    let mut s = five_color_setup(&["Primal Vigor", "Dragon Fodder"]);
    s.force_permanent_on_battlefield(1, "Primal Vigor");
    play_and_settle(&mut s, "Dragon Fodder");
    crate::assert_creature_tokens(
        &s,
        "Goblin",
        4,
        (1, 1),
        &[managym::state::mana::Color::Red],
        &[],
    );
}

#[test]
fn primal_vigor_doubles_plus_one_counters_but_not_other_kinds() {
    use crate::support::{
        game::five_color_setup,
        inspect::counters_of,
        play::{activate, resolve_top},
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&["Primal Vigor", "Nesting Grounds", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Primal Vigor");
    let grounds = s.force_permanent_on_battlefield(0, "Nesting Grounds");
    let from = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let to = s.force_permanent_on_battlefield(0, "Gray Ogre");
    crate::support::game::set_counters(&mut s, from, CounterKind::PlusOnePlusOne, 1);
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, grounds, 0);
    use managym::agent::action::ActionSpaceKind;
    use managym::state::game_object::Target;
    for t in [from, to] {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Permanent(t)));
        }
    }
    resolve_top(&mut s);
    assert_eq!(counters_of(&s, from, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(counters_of(&s, to, CounterKind::PlusOnePlusOne), 2);
}

/// Each Primal Vigor doubles again: two make four times the tokens (CR 616.1).
#[test]
fn primal_vigor_stacks_multiplicatively() {
    use crate::support::{game::five_color_setup, play::play_and_settle};
    let mut s = five_color_setup(&["Primal Vigor", "Dragon Fodder"]);
    s.force_permanent_on_battlefield(1, "Primal Vigor");
    s.force_permanent_on_battlefield(0, "Primal Vigor");
    play_and_settle(&mut s, "Dragon Fodder");
    crate::assert_creature_tokens(
        &s,
        "Goblin",
        8,
        (1, 1),
        &[managym::state::mana::Color::Red],
        &[],
    );
}

/// A permanent that enters with +1/+1 counters enters with twice as many.
#[test]
fn primal_vigor_doubles_enters_with_counters() {
    use crate::support::{
        game::five_color_setup,
        inspect::counters_of,
        play::play_and_settle,
    };
    use managym::state::permanent::CounterKind;
    let mut s = five_color_setup(&["Primal Vigor", "Mossborn Hydra"]);
    s.force_permanent_on_battlefield(1, "Primal Vigor");
    play_and_settle(&mut s, "Mossborn Hydra");
    let hydra = s.battlefield_permanents_named(0, "Mossborn Hydra")[0];
    assert_eq!(counters_of(&s, hydra, CounterKind::PlusOnePlusOne), 2);
}
