//! Planar Chaos card behavior.
use crate::support::game::{five_color_setup, set_counters, until_end_of_turn, Scenario};
use crate::support::inspect::{card_of, zone_of};
use crate::support::play::{cast, settle};
use managym::state::{
    card::{Keyword, Keywords, ReplacementEffect},
    effect::Modification,
    game_object::{ObjectId, PermanentId, Target},
    permanent::CounterKind,
    zone::ZoneType,
};

fn pongify(s: &mut Scenario, victim: PermanentId) -> ObjectId {
    let card = card_of(s, victim);
    cast(s, "Pongify");
    assert!(s.choose_target(Target::Permanent(victim)));
    settle(s);
    card
}

fn facing_an_ogre() -> (Scenario, PermanentId) {
    let mut s = five_color_setup(&["Pongify", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    (s, ogre)
}

fn apes(s: &Scenario, player: usize) -> usize {
    s.battlefield_permanents_named(player, "Ape Token").len()
}

#[test]
fn pongify_gives_the_destroyed_creatures_controller_a_three_three_ape() {
    let (mut s, ogre) = facing_an_ogre();
    let card = pongify(&mut s, ogre);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    assert_eq!((apes(&s, 0), apes(&s, 1)), (0, 1));
    let ape = s.battlefield_permanents_named(1, "Ape Token")[0];
    let view = s.game().characteristics(ape);
    assert_eq!((view.power, view.toughness), (3, 3));
}

#[test]
fn pongify_ignores_regeneration() {
    let (mut s, ogre) = facing_an_ogre();
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::Replacement(Box::new(ReplacementEffect::Regenerate)),
    );
    let card = pongify(&mut s, ogre);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

#[test]
fn pongify_is_still_stopped_by_a_shield_counter() {
    let (mut s, ogre) = facing_an_ogre();
    set_counters(&mut s, ogre, CounterKind::Shield, 1);
    let card = pongify(&mut s, ogre);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
}

/// An illegal target stops the whole spell; a legal target that survives
/// still gets its controller an Ape.
#[test]
fn pongify_makes_an_ape_only_if_it_resolves() {
    let (mut s, ogre) = facing_an_ogre();
    cast(&mut s, "Pongify");
    assert!(s.choose_target(Target::Permanent(ogre)));
    let card = card_of(&s, ogre);
    crate::support::game::move_card(&mut s, card, ZoneType::Hand);
    settle(&mut s);
    assert_eq!((apes(&s, 0), apes(&s, 1)), (0, 0));

    let (mut s, ogre) = facing_an_ogre();
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
    );
    let card = pongify(&mut s, ogre);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    assert_eq!(apes(&s, 1), 1);
}

#[test]
fn magus_of_the_library_draws_only_with_exactly_seven_cards_in_hand() {
    use crate::support::{game::clear_hand, game::force_new_card_in_hand, inspect::can_activate};
    let mut s = five_color_setup(&["Magus of the Library", "Gray Ogre", "Craw Wurm"]);
    let magus = s.force_permanent_on_battlefield(0, "Magus of the Library");
    crate::support::game::clear_summoning_sickness(&mut s, magus);
    clear_hand(&mut s, 0);
    for _ in 0..4 {
        force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    }
    for _ in 0..2 {
        force_new_card_in_hand(&mut s, 0, "Craw Wurm");
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    let draw_offered = |s: &Scenario| {
        crate::support::inspect::offer_labels(s)
            .iter()
            .any(|label| label == "PriorityActivateAbility")
    };
    let _ = can_activate;
    assert!(!draw_offered(&s));
    force_new_card_in_hand(&mut s, 0, "Craw Wurm");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(draw_offered(&s));
}
