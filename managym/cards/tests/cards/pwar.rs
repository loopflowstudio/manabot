//! War of the Spark promo card behavior.
use crate::support::game::{five_color_setup, set_counters, until_end_of_turn, Scenario};
use crate::support::inspect::{counters_of, permanent_of, zone_of};
use crate::support::play::{activate, choose_mode, enter_and_settle, resolve_top, settle};
use managym::state::{
    card::{Keyword, Keywords},
    effect::Modification,
    game_object::{ObjectId, PermanentId},
    permanent::CounterKind,
    zone::ZoneType,
};

/// A Blast Zone that entered through the zone-change authority.
fn zone_board(names: &[&str]) -> (Scenario, PermanentId) {
    let mut all = vec!["Blast Zone"];
    all.extend(names);
    let mut s = five_color_setup(&all);
    let card = enter_and_settle(&mut s, "Blast Zone");
    let zone = permanent_of(&s, card).unwrap();
    (s, zone)
}

fn object(s: &mut Scenario, player: usize, name: &str) -> ObjectId {
    let id = s.force_permanent_on_battlefield(player, name);
    crate::support::inspect::card_of(s, id)
}

/// Pay {3}, tap and sacrifice the Zone, and resolve the sweep.
fn blow_up(s: &mut Scenario, zone: PermanentId) {
    s.set_player_mana_pool(0, "3");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(s, zone, 1);
    resolve_top(s);
    settle(s);
}

fn dead(s: &Scenario, card: ObjectId) -> bool {
    zone_of(s, crate::support::inspect::now(s, card)) != Some(ZoneType::Battlefield)
}

#[test]
fn blast_zone_enters_charged_and_destroys_its_mana_value_on_both_sides() {
    let (mut s, zone) = zone_board(&["Llanowar Elves", "Savannah Lions", "Gray Ogre"]);
    assert_eq!(counters_of(&s, zone, CounterKind::Charge), 1);
    let elves = object(&mut s, 0, "Llanowar Elves");
    let lions = object(&mut s, 1, "Savannah Lions");
    let ogre = object(&mut s, 1, "Gray Ogre");
    let forest = object(&mut s, 1, "Forest");
    blow_up(&mut s, zone);
    assert!(dead(&s, elves) && dead(&s, lions));
    assert!(!dead(&s, ogre) && !dead(&s, forest));
}

/// Oracle ruling (2025-07-25): {X}{X} means paying twice X, so X = 3 costs {6}.
#[test]
fn blast_zone_pays_twice_x_for_x_charge_counters() {
    let (mut s, zone) = zone_board(&[]);
    s.set_player_mana_pool(0, "6");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, zone, 0);
    choose_mode(&mut s, 3);
    resolve_top(&mut s);
    assert_eq!(counters_of(&s, zone, CounterKind::Charge), 4);
}

/// Oracle ruling (2025-07-25): X is 0 in a permanent's mana cost, so a
/// {X}{G} creature has mana value 1 however large it is.
#[test]
fn blast_zone_reads_x_as_zero_on_a_permanent() {
    let (mut s, zone) = zone_board(&["Wildwood Scourge"]);
    let scourge = object(&mut s, 1, "Wildwood Scourge");
    let id = permanent_of(&s, scourge).unwrap();
    set_counters(&mut s, id, CounterKind::PlusOnePlusOne, 2);
    blow_up(&mut s, zone);
    assert!(dead(&s, scourge));
}

/// Oracle ruling (2025-07-25): a token has mana value 0. Lands share that
/// value and are spared.
#[test]
fn blast_zone_at_zero_destroys_tokens_but_no_land() {
    let (mut s, zone) = zone_board(&["Dragon Fodder", "Llanowar Elves"]);
    crate::support::play::cast(&mut s, "Dragon Fodder");
    crate::support::play::spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Goblin Token").len(), 2);
    let elves = object(&mut s, 0, "Llanowar Elves");
    let forest = object(&mut s, 0, "Forest");
    set_counters(&mut s, zone, CounterKind::Charge, 0);
    blow_up(&mut s, zone);
    assert!(s.battlefield_permanents_named(0, "Goblin Token").is_empty());
    assert!(!dead(&s, elves) && !dead(&s, forest));
}

#[test]
fn blast_zone_spares_an_indestructible_permanent() {
    let (mut s, zone) = zone_board(&["Llanowar Elves"]);
    let elves = object(&mut s, 1, "Llanowar Elves");
    let id = permanent_of(&s, elves).unwrap();
    until_end_of_turn(
        &mut s,
        id,
        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
    );
    blow_up(&mut s, zone);
    assert!(!dead(&s, elves));
}
