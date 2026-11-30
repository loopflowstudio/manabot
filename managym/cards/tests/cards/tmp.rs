//! Tempest card behavior.

#[test]
fn goblin_bombardment_sacrifices_before_dealing_damage() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{card_of, zone_of},
        play::{activate, select_card, settle},
    };
    use managym::state::{
        game_object::{PlayerId, Target},
        zone::ZoneType,
    };

    let mut s = five_color_unfunded_setup(&["Goblin Bombardment", "Gray Ogre", "Hill Giant"]);
    let enchantment = s.force_permanent_on_battlefield(0, "Goblin Bombardment");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let fodder = card_of(&s, giant);
    activate(&mut s, enchantment, 0);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    select_card(&mut s, fodder);
    assert_eq!(zone_of(&s, fodder), Some(ZoneType::Graveyard));
    assert!(s.game().state.permanents[ogre].is_some());
    s.assert_life(1, 20);
    settle(&mut s);
    s.assert_life(1, 19);
}

#[test]
fn foundations_spell_overrun() {
    use crate::support::game::five_color_setup;
    use crate::support::play::{cast, settle};
    use managym::flow::turn::StepKind;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Overrun", "Hill Giant"]);
    let subject = s.force_permanent_on_battlefield(0, "Hill Giant");
    cast(&mut s, "Overrun");
    settle(&mut s);
    assert_eq!(s.game().characteristics(subject).pt(), (6, 6));
    assert!(s
        .game()
        .characteristics(subject)
        .keywords
        .has(Keyword::Trample));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(subject).pt(), (3, 3));
    assert!(!s
        .game()
        .characteristics(subject)
        .keywords
        .has(Keyword::Trample));
}
