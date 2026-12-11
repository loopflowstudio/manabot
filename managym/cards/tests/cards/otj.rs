//! Tests for cards filed in `data/otj.json`, in card order.

use crate::support::{
    game::{five_color_setup, five_color_unfunded_setup, force_new_card_in_hand, Scenario},
    inspect::{counters, now, offered_targets, zone_of},
    play::{cast, cast_card, castable, choose, settle, spend_colorless},
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    state::{
        game_object::{ObjectId, PlayerId, Target},
        zone::ZoneType,
    },
};

fn offered_modes(s: &Scenario) -> Vec<usize> {
    s.action_space()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::ChooseMode { mode, .. } => Some(*mode),
            _ => None,
        })
        .collect()
}

/// Choose `modes` in printed order, then decline any further one.
fn choose_modes(s: &mut Scenario, modes: &[usize]) {
    for &wanted in modes {
        assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
        choose(
            s,
            |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == wanted),
        );
    }
    if s.action_space().kind == ActionSpaceKind::Modal {
        choose(s, |a| matches!(a, Action::Decline { .. }));
    }
}

/// Answer each target request in turn.
fn target(s: &mut Scenario, targets: &[Target]) {
    for &wanted in targets {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(wanted), "{:?}", s.action_space());
        }
    }
}

fn pool(s: &Scenario, player: usize) -> u32 {
    u32::from(s.game().state.players[player].mana_pool.total())
}

fn in_hand(s: &mut Scenario, player: usize, name: &str) -> ObjectId {
    force_new_card_in_hand(s, player, name)
}

/// CR 702.172a, 700.2h: each chosen mode adds its own {1} to {W}, every mode
/// may be chosen once, and the modes resolve in printed order.
#[test]
fn requisition_raid_spree_pays_for_each_chosen_mode() {
    let mut s = five_color_unfunded_setup(&["Requisition Raid", "Sol Ring", "Bear Cub"]);
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    let bear = s.force_permanent_on_battlefield(0, "Bear Cub");
    s.set_player_mana_pool(0, "5W");
    let raid = cast(&mut s, "Requisition Raid");
    assert_eq!(
        offered_modes(&s),
        [0, 2],
        "no enchantment, so no second mode"
    );
    choose_modes(&mut s, &[0, 2]);
    target(
        &mut s,
        &[Target::Permanent(ring), Target::Player(PlayerId(0))],
    );
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[ring].is_none());
    assert_eq!(counters(&s, bear), 1);
    assert_eq!(zone_of(&s, raid), Some(ZoneType::Graveyard));
    assert_eq!(pool(&s, 0), 3, "{{W}} plus {{1}} for each of two modes");
}

/// A spree spell can't be cast without paying for at least one mode, and an
/// unaffordable second mode is never offered.
#[test]
fn requisition_raid_spree_needs_one_affordable_mode() {
    let mut s = five_color_unfunded_setup(&["Requisition Raid"]);
    let raid = in_hand(&mut s, 0, "Requisition Raid");
    s.set_player_mana_pool(0, "W");
    assert!(!castable(&mut s, raid));
    s.set_player_mana_pool(0, "1W");
    assert!(castable(&mut s, raid));
    cast_card(&mut s, raid);
    assert_eq!(offered_modes(&s), [2], "no artifact or enchantment");
    choose_modes(&mut s, &[2]);
    target(&mut s, &[Target::Player(PlayerId(0))]);
    settle(&mut s);
    assert_eq!(pool(&s, 0), 0);
}

/// WotC ruling: modes can be chosen only with legal targets, and a spell with
/// one legal target left does what it can.
#[test]
fn requisition_raid_spree_resolves_its_remaining_legal_targets() {
    let mut s = five_color_setup(&["Requisition Raid", "Sol Ring", "Bear Cub", "Disenchant"]);
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    let bear = s.force_permanent_on_battlefield(0, "Bear Cub");
    cast(&mut s, "Requisition Raid");
    choose_modes(&mut s, &[0, 2]);
    target(
        &mut s,
        &[Target::Permanent(ring), Target::Player(PlayerId(0))],
    );
    spend_colorless(&mut s);
    cast(&mut s, "Disenchant");
    target(&mut s, &[Target::Permanent(ring)]);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[ring].is_none());
    assert_eq!(counters(&s, bear), 1);
}

/// CR 118.9d, WotC ruling: a spree spell cast without paying its mana cost
/// still pays for the modes chosen.
#[test]
fn requisition_raid_spree_free_cast_pays_mode_costs() {
    let mut s = five_color_unfunded_setup(&["Requisition Raid", "Omniscience", "Sol Ring"]);
    s.force_permanent_on_battlefield(0, "Omniscience");
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    let raid = in_hand(&mut s, 0, "Requisition Raid");
    s.set_player_mana_pool(0, "");
    assert!(!castable(&mut s, raid), "a mode cost is still owed");
    s.set_player_mana_pool(0, "2");
    cast_card(&mut s, raid);
    choose_modes(&mut s, &[0, 2]);
    target(
        &mut s,
        &[Target::Permanent(ring), Target::Player(PlayerId(0))],
    );
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[ring].is_none());
    assert_eq!(pool(&s, 0), 0);
}

/// The copy mode takes a sorcery or an ability, not only an instant, and the
/// copy keeps nothing to pay.
#[test]
fn return_the_favor_spree_copies_a_sorcery() {
    let mut s = five_color_setup(&["Return the Favor", "Divination"]);
    let hand = s.zone_size(0, ZoneType::Hand);
    cast(&mut s, "Divination");
    spend_colorless(&mut s);
    let divination = s.game().state.stack_objects.last().unwrap().as_target();
    cast(&mut s, "Return the Favor");
    choose_modes(&mut s, &[0]);
    target(&mut s, &[divination]);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 4);
}

/// The second mode moves a single-target spell to another legal target, and
/// with both modes the copy is made first (CR 700.2, printed order).
#[test]
fn return_the_favor_spree_copies_and_redirects_a_bolt() {
    for modes in [&[1][..], &[0, 1][..]] {
        let mut s = five_color_setup(&["Return the Favor", "Lightning Bolt"]);
        let bolt = cast(&mut s, "Lightning Bolt");
        target(&mut s, &[Target::Player(PlayerId(0))]);
        spend_colorless(&mut s);
        let spell = Target::StackSpell(now(&s, bolt));
        cast(&mut s, "Return the Favor");
        assert_eq!(offered_modes(&s), [0, 1]);
        choose_modes(&mut s, modes);
        for _ in modes {
            assert!(offered_targets(&s).contains(&spell));
            assert!(s.choose_target(spell));
        }
        spend_colorless(&mut s);
        // Keep the copy's target, then move the original.
        for _ in 0..20 {
            if s.game().state.stack_objects.is_empty() {
                break;
            }
            let index = s
                .action_space()
                .actions
                .iter()
                .position(|a| {
                    matches!(
                        a,
                        Action::ChooseTarget {
                            target: Target::Player(PlayerId(1)),
                            ..
                        }
                    )
                })
                .unwrap_or(0);
            s.step_action(index);
        }
        let copies = modes.len() as i32 - 1;
        assert_eq!(s.life(0) + s.life(1), 40 - 3 * (1 + copies), "{modes:?}");
        assert_eq!(s.life(1), 20 - 3 * (1 + copies), "{modes:?}");
    }
}

/// CR 707.10: a copy of a spree spell has the same modes.
#[test]
fn return_the_favor_spree_copy_of_a_spree_spell_keeps_its_modes() {
    let mut s = five_color_setup(&["Return the Favor", "Requisition Raid", "Bear Cub"]);
    let bear = s.force_permanent_on_battlefield(0, "Bear Cub");
    cast(&mut s, "Requisition Raid");
    choose_modes(&mut s, &[2]);
    target(&mut s, &[Target::Player(PlayerId(0))]);
    spend_colorless(&mut s);
    let raid = s.game().state.stack_objects.last().unwrap().as_target();
    cast(&mut s, "Return the Favor");
    choose_modes(&mut s, &[0]);
    target(&mut s, &[raid]);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(counters(&s, bear), 2);
}
