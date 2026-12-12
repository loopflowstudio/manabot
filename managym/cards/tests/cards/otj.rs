//! Tests for cards filed in `data/otj.json`, in card order.

use crate::support::{
    game::{five_color_setup, five_color_unfunded_setup, force_new_card_in_hand, Scenario},
    inspect::{counters, now, offered_targets, top_spell, zone_of},
    play::{
        activate, cast, cast_card, cast_profile, cast_profiles, castable, choose, settle,
        spend_colorless,
    },
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    state::{
        card::{SpellProfile, TextSwap},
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

/// CR 601.2f, 202.3b: a tax applies to the overload cost and the spell's mana
/// value doesn't change.
#[test]
fn overload_cost_takes_taxes_without_changing_mana_value() {
    for (name, pool_before) in [("Cyclonic Rift", "7U"), ("Winds of Abandon", "5WW")] {
        let mut s = five_color_unfunded_setup(&[name, "Thalia, Guardian of Thraben"]);
        s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
        let card = in_hand(&mut s, 0, name);
        s.set_player_mana_pool(0, pool_before);
        cast_profile(&mut s, card, SpellProfile::Swapped(TextSwap::Overload));
        spend_colorless(&mut s);
        let spell = top_spell(&s).object;
        // {1}{U} and {1}{W}.
        assert_eq!(s.game().state[spell].mana_value_with_x(0), 2, "{name}");
        assert_eq!(pool(&s, 0), 0, "{name}");
    }
}

/// CR 118.9a, 702.96a: a free cast can't also pay the overload cost.
#[test]
fn a_free_cast_is_never_overloaded() {
    for name in ["Cyclonic Rift", "Winds of Abandon"] {
        let mut s = five_color_unfunded_setup(&[name, "Omniscience", "Bear Cub"]);
        s.force_permanent_on_battlefield(0, "Omniscience");
        s.force_permanent_on_battlefield(1, "Bear Cub");
        let card = in_hand(&mut s, 0, name);
        s.set_player_mana_pool(0, "");
        assert_eq!(cast_profiles(&mut s, card), [SpellProfile::Front], "{name}");
    }
}

/// An overloaded Winds of Abandon doesn't target, so hexproof doesn't help, and
/// a token that ceases to exist in exile was still exiled this way.
#[test]
fn winds_of_abandon_overload_counts_every_creature_it_exiled() {
    let mut s =
        five_color_unfunded_setup(&["Winds of Abandon", "The Terror of Serpent's Pass", "Forest"]);
    let terror = s.force_permanent_on_battlefield(1, "The Terror of Serpent's Pass");
    s.game_mut()
        .create_token("token.ally", PlayerId(1))
        .unwrap();
    let winds = in_hand(&mut s, 0, "Winds of Abandon");
    s.set_player_mana_pool(0, "4WW");
    cast_profile(&mut s, winds, SpellProfile::Swapped(TextSwap::Overload));
    spend_colorless(&mut s);
    for _ in 0..20 {
        if s.game().state.stack_objects.is_empty() {
            break;
        }
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, Action::SelectCard { .. }))
            .unwrap_or(0);
        s.step_action(index);
    }
    settle(&mut s);
    assert!(s.game().state.permanents[terror].is_none());
    // The creature and the token each count.
    assert_eq!(s.battlefield_permanents_named(1, "Forest").len(), 2);
}

/// CR 700.2h, 702.172a: no mode is paid twice, the mana value ignores paid
/// modes, and both modes resolve before anyone can respond.
#[test]
fn spree_modes_are_chosen_once_and_resolve_together() {
    let mut s = five_color_unfunded_setup(&["Requisition Raid", "Sol Ring", "Bear Cub"]);
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    let bear = s.force_permanent_on_battlefield(0, "Bear Cub");
    s.set_player_mana_pool(0, "5W");
    cast(&mut s, "Requisition Raid");
    choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 0, .. }));
    assert_eq!(offered_modes(&s), [2]);
    choose_modes(&mut s, &[2]);
    target(
        &mut s,
        &[Target::Permanent(ring), Target::Player(PlayerId(0))],
    );
    spend_colorless(&mut s);
    let spell = top_spell(&s).object;
    assert_eq!(s.game().state[spell].mana_value_with_x(0), 1);
    s.pass_priority();
    s.pass_priority();
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.game().state.permanents[ring].is_none());
    assert_eq!(counters(&s, bear), 1);
}

/// CR 608.2b: with every chosen mode's target illegal the spell doesn't resolve.
#[test]
fn spree_spell_with_no_legal_target_left_does_not_resolve() {
    let mut s = five_color_setup(&["Requisition Raid", "Sol Ring", "Disenchant"]);
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    let raid = cast(&mut s, "Requisition Raid");
    choose_modes(&mut s, &[0]);
    target(&mut s, &[Target::Permanent(ring)]);
    spend_colorless(&mut s);
    cast(&mut s, "Disenchant");
    target(&mut s, &[Target::Permanent(ring)]);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(zone_of(&s, raid), Some(ZoneType::Graveyard));
}

/// CR 115.7a: a spell with two targets doesn't have a single target, even after
/// one of them has become illegal.
#[test]
fn return_the_favor_cannot_redirect_a_spell_with_two_targets() {
    let mut s = five_color_setup(&[
        "Return the Favor",
        "Twin Bolt",
        "Bear Cub",
        "Lightning Bolt",
    ]);
    let bear = s.force_permanent_on_battlefield(1, "Bear Cub");
    cast(&mut s, "Twin Bolt");
    target(
        &mut s,
        &[Target::Player(PlayerId(1)), Target::Permanent(bear)],
    );
    spend_colorless(&mut s);
    cast(&mut s, "Lightning Bolt");
    target(&mut s, &[Target::Permanent(bear)]);
    spend_colorless(&mut s);
    s.pass_priority();
    s.pass_priority();
    assert!(s.game().state.permanents[bear].is_none());
    assert_eq!(s.game().state.stack_objects.len(), 1);
    cast(&mut s, "Return the Favor");
    assert_eq!(offered_modes(&s), [0], "only the copy mode");
}

/// CR 707.10: a copy of an activated ability keeps the costs already paid; the
/// sacrificed source isn't needed again.
#[test]
fn return_the_favor_copies_an_ability_without_paying_its_costs() {
    let mut s = five_color_setup(&["Return the Favor", "Fanatical Firebrand"]);
    let firebrand = s.force_permanent_on_battlefield(0, "Fanatical Firebrand");
    activate(&mut s, firebrand, 0);
    target(&mut s, &[Target::Player(PlayerId(1))]);
    assert!(s.game().state.permanents[firebrand].is_none());
    let ability = Target::StackAbility(s.game().state.stack_objects.last().unwrap().id());
    cast(&mut s, "Return the Favor");
    choose_modes(&mut s, &[0]);
    target(&mut s, &[ability]);
    spend_colorless(&mut s);
    for _ in 0..20 {
        if s.game().state.stack_objects.is_empty() {
            break;
        }
        // Decline to choose a new target for the copy.
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, Action::Decline { .. }))
            .unwrap_or(0);
        s.step_action(index);
    }
    s.assert_life(0, 20);
    s.assert_life(1, 18);
}

/// Final Showdown: the {3}{W}{W} mode destroys every creature.
#[test]
fn final_showdown_destroy_mode_wipes_every_creature() {
    let mut s = five_color_unfunded_setup(&["Final Showdown", "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "3WWW");
    cast(&mut s, "Final Showdown");
    choose_modes(&mut s, &[2]);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.game().state.permanents[mine].is_none());
    assert!(s.game().state.permanents[theirs].is_none());
}

/// Three Steps Ahead: the {2} mode draws two and discards one.
#[test]
fn three_steps_ahead_draw_mode_loots_two() {
    let mut s = five_color_unfunded_setup(&["Three Steps Ahead", "Forest"]);
    s.set_player_mana_pool(0, "U2");
    cast(&mut s, "Three Steps Ahead");
    let before = s.zone_size(0, ZoneType::Hand);
    choose_modes(&mut s, &[2]);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), before + 2 - 1);
}

/// Three Steps Ahead rulings: with its only targets illegal (the copy mode's
/// creature is gone) the whole spell is removed, so the untargeted draw mode
/// does nothing either.
#[test]
fn three_steps_ahead_with_every_target_illegal_does_nothing_even_for_the_untargeted_mode() {
    let mut s = five_color_unfunded_setup(&["Three Steps Ahead", "Lightning Bolt", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "U5R");
    let steps = cast(&mut s, "Three Steps Ahead");
    choose_modes(&mut s, &[1, 2]);
    target(&mut s, &[Target::Permanent(ogre)]);
    spend_colorless(&mut s);
    spend_colorless(&mut s);
    cast(&mut s, "Lightning Bolt");
    target(&mut s, &[Target::Permanent(ogre)]);
    spend_colorless(&mut s);
    let hand = s.zone_size(0, ZoneType::Hand);
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    assert_eq!(zone_of(&s, steps), Some(ZoneType::Graveyard));
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand,
        "nothing was drawn"
    );
}

/// Three Steps Ahead rulings: the token copies what the permanent is copying,
/// not its tapped state, counters or other non-copy effects, and its
/// enters-the-battlefield abilities trigger.
#[test]
fn three_steps_ahead_copies_what_the_target_copies_and_its_entry_trigger_fires() {
    use managym::state::permanent::CounterKind;
    let mut s = five_color_unfunded_setup(&["Three Steps Ahead", "Clone", "Wall of Omens"]);
    let wall = s.force_permanent_on_battlefield(0, "Wall of Omens");
    s.set_player_mana_pool(0, "3U");
    let clone = cast(&mut s, "Clone");
    crate::support::play::resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(wall)));
    settle(&mut s);
    let clone = crate::support::inspect::permanent_of(&s, clone).expect("Clone entered");
    assert_eq!(s.game().characteristics(clone).name, "Wall of Omens");
    {
        let p = s.game_mut().state.permanents[clone].as_mut().unwrap();
        p.tapped = true;
        p.change_counters(CounterKind::PlusOnePlusOne, 2);
    }
    s.set_player_mana_pool(0, "U3");
    cast(&mut s, "Three Steps Ahead");
    choose_modes(&mut s, &[1]);
    target(&mut s, &[Target::Permanent(clone)]);
    spend_colorless(&mut s);
    let hand = s.zone_size(0, ZoneType::Hand);
    settle(&mut s);
    let walls = s.battlefield_permanents_named(0, "Wall of Omens");
    let token = *walls
        .iter()
        .find(|&&id| id != wall && id != clone)
        .expect("a token copy entered as the Wall");
    assert!(!s.game().state.permanents[token].as_ref().unwrap().tapped);
    assert_eq!(counters(&s, token), 0);
    assert_eq!(s.game().characteristics(token).pt(), (0, 4));
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand + 1,
        "the token's enters trigger drew a card"
    );
}

/// Final Showdown rulings: the indestructible creature is chosen on
/// resolution (the spell has no targets), and the ability it gains after
/// "lose all abilities" is not lost.
#[test]
fn final_showdown_chooses_the_creature_on_resolution_and_keeps_the_later_ability() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_unfunded_setup(&["Final Showdown", "Serra Angel", "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let flier = s.force_permanent_on_battlefield(1, "Serra Angel");
    s.set_player_mana_pool(0, "WWW");
    cast(&mut s, "Final Showdown");
    choose_modes(&mut s, &[0, 1]);
    spend_colorless(&mut s);
    spend_colorless(&mut s);
    assert_ne!(
        s.action_space().kind,
        ActionSpaceKind::ChooseTarget,
        "no creature is targeted on cast"
    );
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    let ogre_card = crate::support::inspect::card_of(&s, mine);
    crate::support::play::select_card(&mut s, ogre_card);
    settle(&mut s);
    assert!(keywords(&s, mine).has(Keyword::Indestructible));
    assert!(!keywords(&s, flier).has(Keyword::Flying));
}
