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
