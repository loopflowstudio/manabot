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
        inspect::zone_of,
        play::{cast_card, resolve_top, settle},
    };
    use managym::state::zone::ZoneType;

    let mut s = response_priority_setup(&["Firebrand Archer", "Sol Ring", "Counterspell"]);
    s.force_permanent_on_battlefield(0, "Firebrand Archer");
    let ring = force_new_card_in_hand(&mut s, 0, "Sol Ring");
    cast_card(&mut s, ring);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    let mut uncountered = s.clone();
    resolve_top(&mut uncountered);
    uncountered.assert_life(1, 19);
    assert_eq!(zone_of(&uncountered, ring), Some(ZoneType::Stack));

    crate::counter_pending_spell(&mut s, ring, 1);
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

/// 2017-04-18 and both 2017-07-14 rulings: Desert grants no ability of its
/// own, and Scavenger Grounds may sacrifice itself, then be exiled.
#[test]
fn scavenger_grounds_sacrifices_itself_and_exiles_itself() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        inspect::{card_of, now, zone_of},
        play::{activate, settle, spend_colorless},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Scavenger Grounds", "Gray Ogre"]);
    let grounds = s.force_permanent_on_battlefield(0, "Scavenger Grounds");
    let card = card_of(&s, grounds);
    assert_eq!(s.game().characteristics(grounds).subtypes.len(), 1);
    let ogres = [0, 1].map(|player| plant_in_graveyard(&mut s, player, "Gray Ogre"));
    s.set_player_mana_pool(0, "2");
    activate(&mut s, grounds, 0);
    spend_colorless(&mut s);
    crate::support::play::pay_rest(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Graveyard));
    settle(&mut s);
    for object in ogres.into_iter().chain([card]) {
        assert_eq!(zone_of(&s, now(&s, object)), Some(ZoneType::Exile));
    }
}

/// 2017-07-14 and 2017-04-18 rulings: only this land's creature cards return,
/// together, to their owners.
#[test]
fn endless_sands_returns_only_its_own_creature_cards() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, now, zone_of},
        play::{activate, settle, spend_colorless},
    };
    use managym::state::{game_object::Target, zone::ZoneType};

    let mut s = five_color_setup(&["Endless Sands", "Gray Ogre", "Hill Giant", "Mutavault"]);
    let sands = s.force_permanent_on_battlefield(0, "Endless Sands");
    let other = s.force_permanent_on_battlefield(0, "Endless Sands");
    let exile = |s: &mut crate::support::game::Scenario, land, creature| {
        s.set_player_mana_pool(0, "2");
        activate(s, land, 0);
        assert!(s.choose_target(Target::Permanent(creature)));
        spend_colorless(s);
        settle(s);
    };
    let untap = |s: &mut crate::support::game::Scenario,
                 land: managym::state::game_object::PermanentId| {
        s.game_mut().state.permanents[land].as_mut().unwrap().tapped = false;
    };
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let (ogre_card, giant_card) = (card_of(&s, ogre), card_of(&s, giant));
    exile(&mut s, sands, ogre);
    untap(&mut s, sands);
    let vault = s.force_permanent_on_battlefield(0, "Mutavault");
    let vault_card = card_of(&s, vault);
    s.set_player_mana_pool(0, "1");
    activate(&mut s, vault, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    exile(&mut s, sands, vault);
    exile(&mut s, other, giant);
    untap(&mut s, sands);

    s.set_player_mana_pool(0, "4");
    activate(&mut s, sands, 1);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, ogre_card)), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, now(&s, vault_card)), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, now(&s, giant_card)), Some(ZoneType::Exile));

    // The land that exiled the Giant leaves and returns as a new object.
    let land_card = card_of(&s, other);
    s.game_mut().move_object(land_card, ZoneType::Graveyard);
    let land_card = now(&s, land_card);
    s.game_mut().move_object(land_card, ZoneType::Battlefield);
    let other = s.game().state.permanent_of(now(&s, land_card)).unwrap();
    s.set_player_mana_pool(0, "4");
    activate(&mut s, other, 1);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, giant_card)), Some(ZoneType::Exile));
}
