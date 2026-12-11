//! Nemesis card behavior.

/// 2004-10-04 and 2007-05-01 rulings: putting the land is optional and is not
/// the turn's land play.
#[test]
fn terrain_generator_puts_a_basic_land_without_using_the_land_play() {
    use crate::support::{
        game::{clear_hand, five_color_setup, force_new_card_in_hand},
        inspect::can_play_land,
        play::{activate, choose, pass_until, select_card, settle, spend_colorless},
    };
    use managym::agent::action::{Action, ActionSpaceKind};

    for take in [true, false] {
        let mut s = five_color_setup(&["Terrain Generator"]);
        clear_hand(&mut s, 0);
        let generator = s.force_permanent_on_battlefield(0, "Terrain Generator");
        let forest = force_new_card_in_hand(&mut s, 0, "Forest");
        let island = force_new_card_in_hand(&mut s, 0, "Island");
        s.set_player_mana_pool(0, "2");
        activate(&mut s, generator, 0);
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        if take {
            select_card(&mut s, forest);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        settle(&mut s);
        let forests = s.battlefield_permanents_named(0, "Forest");
        assert_eq!(forests.len(), usize::from(take));
        assert!(forests
            .iter()
            .all(|&land| s.game().state.permanents[land].as_ref().unwrap().tapped));
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(can_play_land(&s, island));
    }
}

/// Daze may be cast by returning an Island instead of paying its mana cost.
#[test]
fn daze_returns_an_island_instead_of_paying_and_counters_unless_one_is_paid() {
    use crate::support::{
        game::five_color_setup,
        inspect::zone_of,
        play::{cast, settle, spend_colorless},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Craw Wurm", "Daze"]);
    let wurm = cast(&mut s, "Craw Wurm");
    spend_colorless(&mut s);
    s.force_card_in_hand(1, "Daze");
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    s.force_permanent_on_battlefield(1, "Island");
    let islands = s.battlefield_permanents_named(1, "Island").len();
    crate::support::play::cast_only(&mut s);
    let labels = crate::support::inspect::offer_labels(&s);
    let alternative = labels.iter().position(|l| l.contains("instead")).unwrap();
    s.step_action(alternative);
    assert!(s.choose_target(Target::StackSpell(wurm)));
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(1, "Island").len(),
        islands - 1
    );
    assert_eq!(zone_of(&s, wurm), Some(ZoneType::Graveyard));
}
