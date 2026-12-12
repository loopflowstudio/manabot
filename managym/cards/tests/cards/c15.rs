//! Tests for cards filed in `src/c15.rs`, in card order.

use crate::support::{
    game::{five_color_setup, pin_top, until_end_of_turn},
    inspect::tapped,
    play::{cast, choose_mode, settle},
};
use managym::state::{effect::Modification, game_object::PlayerId, zone::ZoneType};

/// Dread Summons has each player mill X cards as one move, and its caster
/// creates a tapped Zombie for each creature card among them, whoever's
/// graveyard it went to.
#[test]
fn dread_summons_makes_a_zombie_for_each_creature_card_milled() {
    let mut s = five_color_setup(&["Dread Summons", "Gray Ogre"]);
    pin_top(&mut s, &["Gray Ogre", "Plains", "Gray Ogre"]);
    let opponent_creatures = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, PlayerId(1))
        .iter()
        .rev()
        .take(3)
        .filter(|object| s.game().state[**object].name == "Gray Ogre")
        .count();
    cast(&mut s, "Dread Summons");
    choose_mode(&mut s, 3);
    settle(&mut s);
    for player in [0, 1] {
        assert_eq!(
            s.game()
                .state
                .zones
                .size(ZoneType::Graveyard, PlayerId(player)),
            3 + usize::from(player == 0),
            "player {player} milled three; the spell is in its owner's graveyard"
        );
    }
    let zombies = s.battlefield_permanents_named(0, "Zombie Token");
    assert_eq!(zombies.len(), 2 + opponent_creatures);
    assert!(zombies.iter().all(|zombie| tapped(&s, *zombie)));
    assert!(s.battlefield_permanents_named(1, "Zombie Token").is_empty());
}

#[test]
fn dread_summons_counts_a_graveyard_trigger_but_not_a_replaced_mill() {
    use crate::support::{
        game::pin_library_top,
        inspect::zone_of,
        play::{resolve_top, spend_colorless},
    };

    let mut s = five_color_setup(&[
        "Dread Summons",
        "Disa the Restless",
        "Tarmogoyf",
        "Progenitus",
    ]);
    s.force_permanent_on_battlefield(0, "Disa the Restless");
    let goyf = pin_top(&mut s, &["Tarmogoyf"])[0];
    let progenitus = pin_library_top(&mut s, 1, &["Progenitus"])[0];
    cast(&mut s, "Dread Summons");
    choose_mode(&mut s, 1);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, goyf), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, progenitus), Some(ZoneType::Library));
    let zombies = s.battlefield_permanents_named(0, "Zombie Token");
    assert_eq!(zombies.len(), 1);
    assert!(tapped(&s, zombies[0]));
    settle(&mut s);
    assert_eq!(zone_of(&s, goyf), Some(ZoneType::Battlefield));
}

#[test]
fn command_beacon_sacrifice_ability_does_nothing_without_a_commander() {
    use crate::support::{
        game::five_color_setup,
        play::{activate, settle},
    };
    let mut s = five_color_setup(&["Command Beacon"]);
    let beacon = s.force_permanent_on_battlefield(0, "Command Beacon");
    activate(&mut s, beacon, 0);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Battlefield, 0);
}

/// Mizzix's Mastery exiles an instant or sorcery from the graveyard, offers
/// a free cast of its copy, and exiles itself instead of going to the
/// graveyard.
#[test]
fn mizzixs_mastery_casts_a_copy_of_the_exiled_card_and_exiles_itself() {
    use crate::support::game::{force_new_card_in_hand, plant_in_graveyard};
    use crate::support::inspect::{now, offered_cards, zone_of};
    use crate::support::play::{cast_card, select_card};
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&["Mizzix's Mastery", "Lightning Bolt"]);
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let mastery = force_new_card_in_hand(&mut s, 0, "Mizzix's Mastery");
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "3R");
    cast_card(&mut s, mastery);
    assert!(s.choose_target(Target::GraveyardCard(bolt)));
    for _ in 0..4 {
        if !offered_cards(&s).is_empty() {
            break;
        }
        s.pass_priority();
    }
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 1, "one copy of Lightning Bolt is offered");
    select_card(&mut s, offered[0]);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(s.life(1), 17, "the copy of Lightning Bolt dealt 3");
    assert_eq!(zone_of(&s, now(&s, bolt)), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, now(&s, mastery)), Some(ZoneType::Exile));
}

/// Mizzix's Mastery overloaded exiles every instant and sorcery in the
/// graveyard and offers a free copy of each.
#[test]
fn mizzixs_mastery_overload_copies_every_exiled_card() {
    use crate::support::game::{force_new_card_in_hand, plant_in_graveyard};
    use crate::support::inspect::{now, offered_cards, zone_of};
    use crate::support::play::{cast_profile, select_card, spend_colorless};
    use managym::state::card::{SpellProfile, TextSwap};
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&["Mizzix's Mastery", "Lightning Bolt"]);
    let bolts = [
        plant_in_graveyard(&mut s, 0, "Lightning Bolt"),
        plant_in_graveyard(&mut s, 0, "Lightning Bolt"),
    ];
    let mastery = force_new_card_in_hand(&mut s, 0, "Mizzix's Mastery");
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "5RRR");
    cast_profile(&mut s, mastery, SpellProfile::Swapped(TextSwap::Overload));
    spend_colorless(&mut s);
    for _ in 0..6 {
        if !offered_cards(&s).is_empty() {
            break;
        }
        s.pass_priority();
    }
    let mut cast_copies = 0;
    while !offered_cards(&s).is_empty() && cast_copies < 2 {
        let offered = offered_cards(&s);
        select_card(&mut s, offered[0]);
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        cast_copies += 1;
    }
    settle(&mut s);
    assert_eq!(cast_copies, 2, "both exiled Bolts are copied");
    assert_eq!(s.life(1), 14, "two copies of Lightning Bolt dealt 3 each");
    for bolt in bolts {
        assert_eq!(zone_of(&s, now(&s, bolt)), Some(ZoneType::Exile));
    }
    assert_eq!(zone_of(&s, now(&s, mastery)), Some(ZoneType::Exile));
}

/// Pathbreaker Ibex: attackers gain trample and +X/+X for the greatest power.
#[test]
fn pathbreaker_ibex_pumps_creatures_by_the_greatest_power_and_grants_trample() {
    use crate::support::{game::clear_summoning_sickness, inspect::keywords, play::attack_with};
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Pathbreaker Ibex", "Gray Ogre"]);
    let ibex = s.force_permanent_on_battlefield(0, "Pathbreaker Ibex");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ibex);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::DeclareAttackers);
    attack_with(&mut s, ibex);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ibex).power, 6, "3 + X(3)");
    assert_eq!(s.game().characteristics(ogre).power, 5, "2 + X(3)");
    assert!(keywords(&s, ogre).has(Keyword::Trample));
}

/// Pathbreaker Ibex: a negative greatest power adds nothing (CR 107.1b).
#[test]
fn pathbreaker_ibex_with_negative_greatest_power_adds_nothing() {
    use crate::support::{game::clear_summoning_sickness, play::attack_with};
    let mut s = five_color_setup(&["Pathbreaker Ibex"]);
    let ibex = s.force_permanent_on_battlefield(0, "Pathbreaker Ibex");
    clear_summoning_sickness(&mut s, ibex);
    until_end_of_turn(&mut s, ibex, Modification::pump(-5, 0));
    s.advance_to_active_step(0, managym::flow::turn::StepKind::DeclareAttackers);
    attack_with(&mut s, ibex);
    settle(&mut s);
    assert_eq!(s.game().characteristics(ibex).power, -2, "3 - 5, no bonus");
}

/// CR 707.12: a copy of a card that is not cast ceases to exist, leaving the
/// exiled original and Mizzix's Mastery as the only cards in exile.
#[test]
fn mizzixs_mastery_copy_that_is_not_cast_ceases_to_exist() {
    use crate::support::game::{force_new_card_in_hand, plant_in_graveyard};
    use crate::support::inspect::offered_cards;
    use crate::support::play::cast_card;
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&["Mizzix's Mastery", "Lightning Bolt"]);
    let bolt = plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    let mastery = force_new_card_in_hand(&mut s, 0, "Mizzix's Mastery");
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "3R");
    cast_card(&mut s, mastery);
    assert!(s.choose_target(Target::GraveyardCard(bolt)));
    for _ in 0..4 {
        if !offered_cards(&s).is_empty() {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(offered_cards(&s).len(), 1);
    settle(&mut s); // declines the offered cast
    assert_eq!(s.life(1), 20, "no copy was cast");
    s.assert_zone_size(0, ZoneType::Exile, 2);
    s.assert_zone_size(0, ZoneType::Stack, 0);
    s.assert_zone_size(0, ZoneType::Graveyard, 0);
}

/// Overloaded Mizzix's Mastery lets its controller cast the copies in either
/// order; here the copy offered second is cast first, aimed at a different
/// target than the other.
#[test]
fn mizzixs_mastery_copies_may_be_cast_in_either_order() {
    use crate::support::game::{force_new_card_in_hand, plant_in_graveyard};
    use crate::support::inspect::offered_cards;
    use crate::support::play::{cast_profile, select_card, spend_colorless};
    use managym::state::card::{SpellProfile, TextSwap};

    let mut s = five_color_setup(&["Mizzix's Mastery", "Lightning Bolt", "Shock"]);
    plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    plant_in_graveyard(&mut s, 0, "Shock");
    let mastery = force_new_card_in_hand(&mut s, 0, "Mizzix's Mastery");
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "5RRR");
    cast_profile(&mut s, mastery, SpellProfile::Swapped(TextSwap::Overload));
    spend_colorless(&mut s);
    for _ in 0..6 {
        if !offered_cards(&s).is_empty() {
            break;
        }
        s.pass_priority();
    }
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 2);
    select_card(&mut s, offered[1]);
    assert!(s.choose_target(managym::state::game_object::Target::Player(PlayerId(1))));
    let remaining = offered_cards(&s);
    assert_eq!(remaining.len(), 1, "the other copy is still offered");
    select_card(&mut s, remaining[0]);
    assert!(s.choose_target(managym::state::game_object::Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(
        s.life(1),
        20 - 3 - 2,
        "Lightning Bolt and Shock both resolved"
    );
}
