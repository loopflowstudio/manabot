#[test]
fn cr_614_12_orb_of_dreams_does_not_tap_its_own_entry() {
    use crate::support::{
        game::five_color_setup,
        inspect::{permanent_of, tapped},
        play::{cast, settle, spend_colorless},
    };

    let mut s = five_color_setup(&["Orb of Dreams", "Gray Ogre"]);
    let orb = cast(&mut s, "Orb of Dreams");
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(!tapped(&s, permanent_of(&s, orb).unwrap()));
    let ogre = cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(tapped(&s, permanent_of(&s, ogre).unwrap()));
}

#[test]
fn umezawas_jitte_charges_on_combat_damage_and_spends_one_per_mode() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::{counters_of, permanent_of},
        play::{activate, attack_with, settle},
    };
    use managym::flow::turn::StepKind;
    use managym::state::{game_object::Target, permanent::CounterKind};

    let mut s = five_color_setup(&["Umezawa's Jitte", "Gray Ogre", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let jitte = s.force_permanent_on_battlefield(0, "Umezawa's Jitte");
    let bears = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, jitte, 3);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    assert_eq!(counters_of(&s, jitte, CounterKind::Charge), 2);

    let life = s.life(0);
    activate(&mut s, jitte, 2);
    settle(&mut s);
    assert_eq!(s.life(0), life + 2);
    assert_eq!(counters_of(&s, jitte, CounterKind::Charge), 1);

    activate(&mut s, jitte, 1);
    assert!(s.choose_target(Target::Permanent(bears)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(bears).pt(), (1, 1));
    assert_eq!(counters_of(&s, jitte, CounterKind::Charge), 0);
    assert!(permanent_of(&s, crate::support::inspect::card_of(&s, jitte)).is_some());
}
