//! Commander 2014 behavior through ordinary activation and combat.

#[test]
fn jazal_goldmane_pumps_only_attackers_by_the_attacker_count_until_end_of_turn() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::keywords,
        play::{activate, settle, spend_colorless},
    };
    use managym::{flow::turn::StepKind, state::card::Keyword};

    let mut s = five_color_setup(&["Jazal Goldmane", "Gray Ogre"]);
    let jazal = s.force_permanent_on_battlefield(0, "Jazal Goldmane");
    assert!(keywords(&s, jazal).has(Keyword::FirstStrike));
    let ogres: Vec<_> = (0..3)
        .map(|_| {
            let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
            clear_summoning_sickness(&mut s, ogre);
            ogre
        })
        .collect();
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.declare_attack();
    s.decline_attack();
    s.set_player_mana_pool(0, "3WW");
    activate(&mut s, jazal, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    let attacking = |s: &crate::support::game::Scenario,
                     id: managym::state::game_object::PermanentId| {
        s.game().state.permanents[id].as_ref().unwrap().attacking
    };
    let attackers: Vec<_> = ogres.iter().filter(|&&o| attacking(&s, o)).collect();
    assert_eq!(attackers.len(), 2);
    for &ogre in &ogres {
        let bonus = if attacking(&s, ogre) { 2 } else { 0 };
        assert_eq!(s.game().characteristics(ogre).pt(), (2 + bonus, 2 + bonus));
    }
    s.advance_to_active_step(1, StepKind::Upkeep);
    for &ogre in &ogres {
        assert_eq!(s.game().characteristics(ogre).pt(), (2, 2));
    }
}
