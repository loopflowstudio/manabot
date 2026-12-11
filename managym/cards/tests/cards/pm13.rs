//! Magic 2013 promotional card behavior.

#[test]
fn cathedral_of_war_enters_tapped_and_exalts_a_lone_attacker() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, attack_with_group, enter_and_settle, pass_until, settle},
    };
    use managym::agent::action::ActionSpaceKind;

    for attackers in [1, 2] {
        let mut s = five_color_setup(&["Cathedral of War", "Gray Ogre", "Hill Giant"]);
        let mut entry = s.clone();
        enter_and_settle(&mut entry, "Cathedral of War");
        let land = entry.battlefield_permanents_named(0, "Cathedral of War")[0];
        assert!(entry.game().state.permanents[land].as_ref().unwrap().tapped);
        s.force_permanent_on_battlefield(0, "Cathedral of War");
        let ogres =
            ["Gray Ogre", "Hill Giant"].map(|name| s.force_permanent_on_battlefield(0, name));
        for ogre in ogres {
            clear_summoning_sickness(&mut s, ogre);
        }
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        if attackers == 1 {
            attack_with(&mut s, ogres[0]);
        } else {
            attack_with_group(&mut s, &ogres);
        }
        settle(&mut s);
        let expected = if attackers == 1 { (3, 3) } else { (2, 2) };
        assert_eq!(s.game().characteristics(ogres[0]).pt(), expected);
    }
}
