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

#[test]
fn dualcaster_mage_copies_a_spell_on_the_stack() {
    use crate::support::play::{cast, cast_only, settle, spend_colorless};
    let mut s = crate::support::game::five_color_setup(&["Deduce", "Dualcaster Mage"]);
    cast(&mut s, "Deduce");
    spend_colorless(&mut s);
    s.force_card_in_hand(1, "Dualcaster Mage");
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    cast_only(&mut s);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
    assert_eq!(s.battlefield_permanents_named(1, "Clue Token").len(), 1);
}
