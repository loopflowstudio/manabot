//! March of the Machine card behavior.

#[test]
fn foundations_5d_wary_thespian() {
    use crate::support::game::{five_color_setup, move_card, put_onto_battlefield};
    use crate::support::inspect::card_of;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Wary Thespian"]);
    let id = put_onto_battlefield(&mut s, 0, "Wary Thespian");
    crate::assert_surveil_one(&mut s);
    let card = card_of(&s, id);
    move_card(&mut s, card, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::assert_surveil_one(&mut s);
}

/// "Elspeth's Smite deals 3 damage to target attacking or blocking creature.
/// If that creature would die this turn, exile it instead." Only creatures
/// in combat are offered. A blocker it kills is exiled; an attacker that
/// survives it and then dies to combat damage is exiled; one that survives
/// the turn goes to the graveyard as usual.
#[test]
fn foundations_5g_elspeths_smite() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, move_card, Scenario},
        inspect::{card_of, offered_targets, permanent_of, zone_of},
        play::{attack_with, cast, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::turn::StepKind,
        state::{
            game_object::{PermanentId, Target},
            zone::ZoneType,
        },
    };
    // Player 0's `attacker` attacks; player 1's Gray Ogre blocks it when `block`.
    let combat =
        |attacker: &str, block: bool| -> (Scenario, PermanentId, PermanentId, PermanentId) {
            let mut s = five_color_setup(&["Elspeth's Smite", "Craw Wurm", "Gray Ogre"]);
            let attacking = s.force_permanent_on_battlefield(0, attacker);
            let idle = s.force_permanent_on_battlefield(0, "Gray Ogre");
            let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
            clear_summoning_sickness(&mut s, attacking);
            s.advance_to_active_step(0, StepKind::DeclareAttackers);
            attack_with(&mut s, attacking);
            s.advance_to_active_step(0, StepKind::DeclareBlockers);
            if block {
                s.declare_block();
            } else {
                s.decline_block();
            }
            assert_ne!(s.action_space().kind, ActionSpaceKind::DeclareBlocker);
            s.set_player_mana_pool(0, "W");
            cast(&mut s, "Elspeth's Smite");
            (s, attacking, idle, blocker)
        };

    let (mut s, attacking, idle, blocker) = combat("Gray Ogre", true);
    let offers = offered_targets(&s);
    assert!(offers.contains(&Target::Permanent(attacking)));
    assert!(offers.contains(&Target::Permanent(blocker)));
    assert!(!offers.contains(&Target::Permanent(idle)));
    let card = card_of(&s, blocker);
    assert!(s.choose_target(Target::Permanent(blocker)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));

    // The Wurm survives 3 damage, then dies to the Ogre's 2.
    let (mut s, wurm, _, _) = combat("Craw Wurm", true);
    let card = card_of(&s, wurm);
    assert!(s.choose_target(Target::Permanent(wurm)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));

    // A nonlethal hit also replaces a later non-damage death that turn.
    let (mut s, wurm, _, _) = combat("Craw Wurm", false);
    let card = card_of(&s, wurm);
    assert!(s.choose_target(Target::Permanent(wurm)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    let sacrificed = move_card(&mut s, card, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, sacrificed), Some(ZoneType::Exile));

    // Unblocked, it survives the turn and the replacement ends at cleanup.
    let (mut s, wurm, _, _) = combat("Craw Wurm", false);
    let card = card_of(&s, wurm);
    assert!(s.choose_target(Target::Permanent(wurm)));
    settle(&mut s);
    assert!(s.game().exiled_if_it_would_die(wurm));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!s
        .game()
        .exiled_if_it_would_die(permanent_of(&s, card).unwrap()));
    let card = move_card(&mut s, card, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

/// Cast "Temporal Cleansing" from a funded pool and resolve it to the owner's
/// choice of where `target` goes.
fn cleanse(
    s: &mut crate::support::game::Scenario,
    target: managym::state::game_object::PermanentId,
) {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, resolve_top},
    };
    use managym::state::game_object::Target;
    let spell = force_new_card_in_hand(s, 0, "Temporal Cleansing");
    s.set_player_mana_pool(0, "UUUU");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(s, spell);
    assert!(s.choose_target(Target::Permanent(target)));
    // A caster with an untapped creature is asked how to pay (convoke).
    if s.action_space().kind != managym::agent::action::ActionSpaceKind::Priority {
        crate::support::play::pay_rest(s);
    }
    resolve_top(s);
}

/// The owner chooses second from the top or the bottom; with an empty library
/// "second from the top" is simply the library's only position (CR 401.7).
#[test]
fn temporal_cleansing_puts_the_permanent_second_from_the_top_or_on_the_bottom() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{card_of, library, library_top, now, offered_targets},
        play::{cast_card, choose_mode},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };

    let mut s = five_color_unfunded_setup(&["Temporal Cleansing", "Gray Ogre"]);
    let land = s.force_permanent_on_battlefield(1, "Forest");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, ogre);

    let mut targeting = s.clone();
    let spell =
        crate::support::game::force_new_card_in_hand(&mut targeting, 0, "Temporal Cleansing");
    targeting.set_player_mana_pool(0, "UUUU");
    targeting.game_mut().scenario_refresh_priority().unwrap();
    targeting.game_mut().skip_trivial = false;
    cast_card(&mut targeting, spell);
    assert!(!offered_targets(&targeting).contains(&Target::Permanent(land)));

    let top = library_top(&s, 1);
    cleanse(&mut s, ogre);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let mut bottom = s.clone();
    choose_mode(&mut s, 0);
    choose_mode(&mut bottom, 1);
    let cards = library(&s, 1);
    assert_eq!(cards[cards.len() - 1], top);
    assert_eq!(cards[cards.len() - 2], now(&s, card));
    assert_eq!(library(&bottom, 1)[0], now(&bottom, card));

    let mut empty = five_color_unfunded_setup(&["Temporal Cleansing", "Gray Ogre"]);
    let ogre = empty.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&empty, ogre);
    for object in library(&empty, 1) {
        crate::support::game::move_card(&mut empty, object, ZoneType::Exile);
    }
    cleanse(&mut empty, ogre);
    choose_mode(&mut empty, 0);
    assert_eq!(library(&empty, 1), [now(&empty, card)]);
}

/// Ruling: the owner puts all of a melded permanent's cards in the chosen
/// place, in any order.
#[test]
fn temporal_cleansing_puts_both_halves_of_a_melded_permanent_together() {
    use crate::support::{
        game::five_color_setup,
        inspect::{library, library_top},
        play::choose_mode,
    };
    use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind};
    for mode in [0, 1] {
        let mut s = five_color_setup(&["Temporal Cleansing", "Graf Rats", "Midnight Scavengers"]);
        let (host, _) = crate::support::cards::meld_chittering_host(&mut s, 0);
        // A sorcery: finish this combat first.
        s.advance_to_step(StepKind::DeclareAttackers);
        while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
            s.decline_attack();
        }
        s.advance_to_active_step(0, StepKind::Main);
        let top = library_top(&s, 0);
        cleanse(&mut s, host);
        choose_mode(&mut s, mode);

        // The second prompt orders the two cards; both orders are available.
        let mut orders = Vec::new();
        for order in [0, 1] {
            let mut branch = s.clone();
            choose_mode(&mut branch, order);
            let cards = library(&branch, 0);
            let placed = if mode == 0 {
                assert_eq!(cards[cards.len() - 1], top);
                &cards[cards.len() - 3..cards.len() - 1]
            } else {
                &cards[..2]
            };
            let names: Vec<_> = placed
                .iter()
                .map(|&card| branch.game().state[card].name.to_string())
                .collect();
            orders.push(names);
        }
        assert_ne!(orders[0], orders[1]);
        orders[0].reverse();
        assert_eq!(orders[0], orders[1]);
        let mut names = orders.pop().unwrap();
        names.sort();
        assert_eq!(names, ["Graf Rats", "Midnight Scavengers"]);
    }
}
