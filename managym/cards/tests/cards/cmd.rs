//! Tests for cards filed in `src/cmd.rs`, in card order.

use crate::support::{
    game::{five_color_setup, plant_in_graveyard},
    inspect::{counters, zone_of},
    play::{activate, settle},
};
use managym::state::{game_object::Target, zone::ZoneType};

/// Scavenging Ooze exiles a card from any graveyard; only a creature card
/// grows it and gains its controller a life.
#[test]
fn scavenging_ooze_grows_only_for_an_exiled_creature_card() {
    let mut s = five_color_setup(&["Scavenging Ooze", "Gray Ogre"]);
    let ooze = s.force_permanent_on_battlefield(0, "Scavenging Ooze");
    let ogre = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let plains = plant_in_graveyard(&mut s, 1, "Plains");
    for (card, grown) in [(plains, 0), (ogre, 1)] {
        activate(&mut s, ooze, 0);
        assert!(s.choose_target(Target::GraveyardCard(card)));
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
        assert_eq!(counters(&s, ooze), grown);
        s.assert_life(0, 20 + grown);
    }
}

#[test]
fn scavenging_ooze_cannot_grow_twice_from_the_same_card() {
    use crate::support::play::resolve_top;
    use managym::state::player::ManaPayment;

    let mut s = five_color_setup(&["Scavenging Ooze", "Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ooze = s.force_permanent_on_battlefield(0, "Scavenging Ooze");
    let ogre = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    for _ in 0..2 {
        activate(&mut s, ooze, 0);
        assert!(s.choose_target(Target::GraveyardCard(ogre)));
    }
    assert_eq!(s.game().state.stack_objects.len(), 2);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
    assert_eq!(counters(&s, ooze), 1);
    s.assert_life(0, 21);
    settle(&mut s);
    assert_eq!(counters(&s, ooze), 1);
    s.assert_life(0, 21);
}

#[test]
fn flusterstorm_each_copy_asks_for_its_own_payment() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{now, zone_of};
    use crate::support::play::{cast, choose, settle, spend_colorless};
    use managym::agent::action::Action;
    use managym::state::game_object::Target;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Flusterstorm", "Lightning Bolt"]);
    let bolt = cast(&mut s, "Lightning Bolt");
    s.choose_target(Target::Player(managym::state::game_object::PlayerId(1)));
    spend_colorless(&mut s);
    cast(&mut s, "Flusterstorm");
    let spell = now(&s, bolt);
    s.choose_target(Target::StackSpell(spell));
    spend_colorless(&mut s);
    // The storm trigger makes a copy, which keeps its target.
    pass_to_choice(&mut s);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    pass_to_choice(&mut s);
    pass_to_choice(&mut s);
    choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
    spend_colorless(&mut s);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Stack));
    pass_to_choice(&mut s);
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    settle(&mut s);
    s.assert_life(1, 20);
}

/// Pass priority until a resolving spell asks for something.
fn pass_to_choice(s: &mut crate::support::game::Scenario) {
    while s.action_space().kind == managym::agent::action::ActionSpaceKind::Priority
        && !s.game().state.stack_objects.is_empty()
    {
        s.pass_priority();
    }
}

/// Chaos Warp: the owner shuffles the permanent away and puts the revealed
/// top card onto the battlefield when it is a permanent card.
#[test]
fn chaos_warp_replaces_the_target_with_the_owners_top_permanent() {
    use crate::support::play::{cast, settle};
    let mut s = five_color_setup(&["Chaos Warp", "Gray Ogre", "Sol Ring"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = s.game().state.permanents[ogre].as_ref().unwrap().object;
    let library_before = s.zone_size(1, ZoneType::Library);
    let warp = cast(&mut s, "Chaos Warp");
    crate::support::play::spend_colorless(&mut s);
    settle(&mut s);
    assert_ne!(
        s.game().state.permanents[ogre].as_ref().map(|p| p.object),
        Some(ogre_card),
        "the targeted permanent left the battlefield"
    );
    assert_eq!(zone_of(&s, warp), Some(ZoneType::Graveyard));
    let entered = s.zone_size(1, ZoneType::Battlefield);
    assert!(entered <= 1, "at most the revealed permanent card entered");
    assert_eq!(
        s.zone_size(1, ZoneType::Library),
        library_before + 1 - entered,
        "the Ogre joined the library and the revealed card left only if it entered"
    );
}

/// Chaos Warp aimed at a token: the token ceases to exist in the library, so
/// the revealed card is the only one there. `top` is that card.
fn chaos_warp_a_token_over(top: &str) -> crate::support::game::Scenario {
    chaos_warp_a_token_over_with(top, false)
}

/// `lone`: first sacrifice Dragon Fodder's other token, so no creature is left
/// for an Aura to enchant.
fn chaos_warp_a_token_over_with(top: &str, lone: bool) -> crate::support::game::Scenario {
    use crate::support::{
        game::{force_new_card_in_hand, move_card, shorten_library},
        play::{cast_card, spend_colorless},
    };
    let mut s = five_color_setup(&["Chaos Warp", "Dragon Fodder", top]);
    s.set_player_mana_pool(0, "1R");
    let fodder = force_new_card_in_hand(&mut s, 0, "Dragon Fodder");
    cast_card(&mut s, fodder);
    settle(&mut s);
    let token = s.battlefield_permanents_named(0, "Goblin Token")[0];
    if lone {
        let other = s.battlefield_permanents_named(0, "Goblin Token")[1];
        let object = s.game().state.permanents[other].as_ref().unwrap().object;
        move_card(&mut s, object, ZoneType::Graveyard);
    }
    let revealed = force_new_card_in_hand(&mut s, 0, top);
    let warp = force_new_card_in_hand(&mut s, 0, "Chaos Warp");
    shorten_library(&mut s, 0, 0);
    move_card(&mut s, revealed, ZoneType::Library);
    s.set_player_mana_pool(0, "2R");
    cast_card(&mut s, warp);
    spend_colorless(&mut s);
    assert!(s.choose_target(Target::Permanent(token)));
    settle(&mut s);
    s
}

/// A shuffled-in token is the owner's, ceases to exist, and the revealed
/// permanent card then enters the battlefield (CR 111.7, CR 701.20).
#[test]
fn chaos_warp_reveals_the_top_card_after_the_token_is_shuffled_away() {
    let s = chaos_warp_a_token_over("Sol Ring");
    assert_eq!(s.battlefield_permanents_named(0, "Goblin Token").len(), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Sol Ring").len(), 1);
    assert_eq!(s.zone_size(0, ZoneType::Library), 0);
}

/// A revealed card that is not a permanent card stays on top of the library.
#[test]
fn chaos_warp_leaves_a_revealed_nonpermanent_card_on_top() {
    let s = chaos_warp_a_token_over("Lightning Bolt");
    assert_eq!(s.zone_size(0, ZoneType::Library), 1);
    assert!(s
        .battlefield_permanents_named(0, "Lightning Bolt")
        .is_empty());
}

/// A revealed permanent card that cannot enter (an Aura with nothing left to
/// enchant) stays on top of the library.
#[test]
fn chaos_warp_leaves_a_revealed_aura_with_nothing_to_enchant_on_top() {
    let s = chaos_warp_a_token_over_with("Pacifism", true);
    assert_eq!(s.zone_size(0, ZoneType::Library), 1);
    assert!(s.battlefield_permanents_named(0, "Pacifism").is_empty());
}

/// A Chaos Warp target that became illegal (hexproof) before resolution makes
/// the spell fizzle: no shuffle, no reveal (CR 608.2b).
#[test]
fn chaos_warp_fizzles_against_a_target_that_became_illegal() {
    use crate::support::{
        game::until_end_of_turn,
        inspect::{library, permanent_of},
        play::{cast, resolve_everything, spend_colorless},
    };
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
    };
    let mut s = five_color_setup(&["Chaos Warp", "Gray Ogre", "Sol Ring"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = s.game().state.permanents[ogre].as_ref().unwrap().object;
    cast(&mut s, "Chaos Warp");
    spend_colorless(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    let order = library(&s, 1);
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
    );
    resolve_everything(&mut s);
    assert_eq!(permanent_of(&s, ogre_card).map(|_| ()), Some(()));
    assert_eq!(library(&s, 1), order, "no shuffle and no reveal");
}
