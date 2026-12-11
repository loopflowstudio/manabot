//! Legends card behavior.

#[test]
fn darkness_prevents_all_combat_damage_but_no_other() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{attack_with, bolt, cast, settle},
    };
    use managym::flow::turn::StepKind;

    let mut s = five_color_setup(&["Darkness", "Gray Ogre", "Hill Giant", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    clear_summoning_sickness(&mut s, ogre);
    cast(&mut s, "Darkness");
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 20);
    bolt(&mut s, giant);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Hill Giant").is_empty());
}
