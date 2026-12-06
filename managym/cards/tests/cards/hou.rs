//! Hour of Devastation card behavior.

#[test]
fn foundations_spell_abrade() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{card_of, zone_of};
    use crate::support::play::{cast, choose_mode, settle};
    use managym::state::game_object::Target;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Abrade", "Sol Ring", "Hill Giant"]);
    let subject = s.force_permanent_on_battlefield(1, "Sol Ring");
    let object = card_of(&s, subject);
    let creature = s.force_permanent_on_battlefield(1, "Hill Giant");
    let killed = card_of(&s, creature);
    cast(&mut s, "Abrade");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(subject)));
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
    cast(&mut s, "Abrade");
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(creature)));
    settle(&mut s);
    assert_eq!(zone_of(&s, killed), Some(ZoneType::Graveyard));
}

#[test]
fn foundations_permanent_firebrand_archer() {
    use crate::support::game::five_color_setup;
    use crate::support::play::play_and_settle;
    let mut s = five_color_setup(&[
        "Firebrand Archer",
        "Gray Ogre",
        "Sol Ring",
        "Scout's Warning",
    ]);
    s.force_permanent_on_battlefield(0, "Firebrand Archer");
    play_and_settle(&mut s, "Gray Ogre");
    s.assert_life(1, 20);
    play_and_settle(&mut s, "Sol Ring");
    s.assert_life(1, 19);
    play_and_settle(&mut s, "Scout's Warning");
    s.assert_life(1, 18);
    s.assert_life(0, 20);
}

#[test]
fn firebrand_archer_resolves_before_its_spell_or_after_it_is_countered() {
    use crate::support::{
        game::{force_new_card_in_hand, response_priority_setup},
        inspect::{now, top_spell, zone_of},
        play::{cast_card, resolve_top, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{game_object::Target, zone::ZoneType},
    };

    let mut s = response_priority_setup(&["Firebrand Archer", "Sol Ring", "Counterspell"]);
    s.force_permanent_on_battlefield(0, "Firebrand Archer");
    let ring = force_new_card_in_hand(&mut s, 0, "Sol Ring");
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    cast_card(&mut s, ring);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    let mut uncountered = s.clone();
    resolve_top(&mut uncountered);
    uncountered.assert_life(1, 19);
    assert_eq!(zone_of(&uncountered, ring), Some(ZoneType::Stack));

    s.pass_priority();
    cast_card(&mut s, counter);
    let target = Target::StackSpell(now(&s, ring));
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(target));
    }
    assert_eq!(top_spell(&s).targets, [target]);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, ring), Some(ZoneType::Graveyard));
    s.assert_life(1, 20);
    settle(&mut s);
    s.assert_life(1, 19);
}

#[test]
fn foundations_5e_crash_through() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{hand, keywords};
    use crate::support::play::{cast, settle};
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Crash Through", "Gray Ogre"]);
    let mut empty = s.clone();
    cast(&mut empty, "Crash Through");
    settle(&mut empty);
    assert_eq!(hand(&empty, 0).len(), 1);

    let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let before = hand(&s, 0).len();
    cast(&mut s, "Crash Through");
    settle(&mut s);
    assert!(keywords(&s, ours).has(Keyword::Trample));
    assert!(!keywords(&s, theirs).has(Keyword::Trample));
    let late = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(!keywords(&s, late).has(Keyword::Trample));
    assert_eq!(hand(&s, 0).len(), before + 1);
}
