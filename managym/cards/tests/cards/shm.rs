//! Tests for cards filed in `src/shm.rs`, in card order.

use crate::support::{
    game::{clear_summoning_sickness, five_color_setup},
    play::{activate, settle},
};

/// The first ability makes a green-white Elf Warrior; the second copies each
/// creature token its controller has, and only tokens.
#[test]
fn rhys_the_redeemed_makes_elf_warriors_and_copies_each_creature_token() {
    let mut s = five_color_setup(&["Rhys the Redeemed", "Gray Ogre"]);
    let rhys = s.force_permanent_on_battlefield(0, "Rhys the Redeemed");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, rhys);
    activate(&mut s, rhys, 0);
    settle(&mut s);
    let elves = s.battlefield_permanents_named(0, "Elf Warrior Token");
    assert_eq!(elves.len(), 1);
    let elf = s.game().state.permanents[elves[0]].as_ref().unwrap().object;
    let colors = s.game().characteristics(elves[0]).colors.len();
    assert!(!s.game().state[elf].is_card());
    assert_eq!(colors, 2);

    s.game_mut().state.permanents[rhys].as_mut().unwrap().tapped = false;
    activate(&mut s, rhys, 1);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Elf Warrior Token").len(),
        2
    );
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    assert_eq!(
        s.battlefield_permanents_named(0, "Rhys the Redeemed").len(),
        1
    );
}

#[test]
fn wilt_leaf_liege_enters_on_opposing_discard_and_both_anthems_apply() {
    use crate::support::{
        game::move_from_library,
        inspect::zone_of,
        play::{cast, pass_until, select_card},
    };
    use managym::{agent::action::ActionSpaceKind, state::zone::ZoneType};
    let mut s = five_color_setup(&[
        "Wilt-Leaf Liege",
        "Tinybones, Bauble Burglar",
        "Dryad Militant",
        "Seize the Spoils",
    ]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let tiny = s.force_permanent_on_battlefield(0, "Tinybones, Bauble Burglar");
    clear_summoning_sickness(&mut s, tiny);
    let dryad = s.force_permanent_on_battlefield(1, "Dryad Militant");
    let liege = move_from_library(&mut s, 1, "Wilt-Leaf Liege", ZoneType::Hand);
    activate(&mut s, tiny, 0);
    pass_until(&mut s, ActionSpaceKind::Discard);
    select_card(&mut s, liege);
    assert_eq!(zone_of(&s, liege), Some(ZoneType::Battlefield));
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "Tinybones triggered on the discard"
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, liege), Some(ZoneType::Battlefield));
    assert_eq!(s.game().characteristics(dryad).pt(), (4, 3));

    let mine = crate::support::game::move_to_hand(&mut s, "Wilt-Leaf Liege");
    cast(&mut s, "Seize the Spoils");
    select_card(&mut s, mine);
    settle(&mut s);
    assert_eq!(zone_of(&s, mine), Some(ZoneType::Graveyard));
}

#[test]
fn wilt_leaf_stays_in_the_graveyard_after_looting_or_cleanup() {
    use crate::support::{
        game::move_to_hand,
        inspect::zone_of,
        play::{cast, pass_until, select_card},
    };
    use managym::{agent::action::ActionSpaceKind, state::zone::ZoneType};
    for cleanup in [false, true] {
        let mut s = five_color_setup(&["Wilt-Leaf Liege", "Dreadwing Scavenger"]);
        let liege = move_to_hand(&mut s, "Wilt-Leaf Liege");
        if cleanup {
            for _ in 0..7 {
                move_to_hand(&mut s, "Forest");
            }
            s.advance_to_active_step(0, managym::flow::turn::StepKind::Cleanup);
        } else {
            s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
            cast(&mut s, "Dreadwing Scavenger");
            pass_until(&mut s, ActionSpaceKind::Discard);
        }
        select_card(&mut s, liege);
        assert_eq!(zone_of(&s, liege), Some(ZoneType::Graveyard));
    }
}

#[test]
fn wilt_leaf_enters_when_paying_an_opponents_ward_discard() {
    use crate::support::{
        game::move_to_hand,
        inspect::{permanent, zone_of},
        play::{cast, select_card},
    };
    use managym::state::{game_object::Target, zone::ZoneType};
    let mut s = five_color_setup(&["Wilt-Leaf Liege", "Scavenger Regent", "Lightning Bolt"]);
    let dragon = s.force_permanent_on_battlefield(1, "Scavenger Regent");
    let liege = move_to_hand(&mut s, "Wilt-Leaf Liege");
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(dragon)));
    s.pass_priority();
    s.pass_priority();
    select_card(&mut s, liege);
    settle(&mut s);
    assert_eq!(zone_of(&s, liege), Some(ZoneType::Battlefield));
    assert_eq!(permanent(&s, dragon).damage, 3);
}

#[test]
fn dawnglow_infusion_counts_colors_in_the_whole_payment_as_one_life_gain() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{counters, top_spell},
        play::{cast, choose_mode, resolve_top},
    };
    use managym::state::mana::Mana;

    for (pool, life) in [("GGGRR", 24), ("GWWRR", 28)] {
        let mut s = five_color_unfunded_setup(&["Dawnglow Infusion", "Ajani's Pridemate"]);
        let pridemate = s.force_permanent_on_battlefield(0, "Ajani's Pridemate");
        s.set_player_mana_pool(0, pool);
        cast(&mut s, "Dawnglow Infusion");
        choose_mode(&mut s, 4);
        assert_eq!(top_spell(&s).x, 4);
        assert_eq!(top_spell(&s).spent.amounts(), Mana::parse(pool).mana);
        resolve_top(&mut s);
        s.assert_life(0, life);
        settle(&mut s);
        assert_eq!(
            counters(&s, pridemate),
            1,
            "one life-gain trigger for {pool}"
        );
    }
}

#[test]
fn cr_707_10_dawnglow_infusion_copy_spent_no_mana() {
    use crate::support::{
        inspect::counters,
        play::{cast, choose_mode, resolve_top, spend_named},
    };
    use managym::state::stack_object::StackObject;

    let mut s = five_color_setup(&["Dawnglow Infusion", "Fork", "Ajani's Pridemate"]);
    let pridemate = s.force_permanent_on_battlefield(0, "Ajani's Pridemate");
    s.set_player_mana_pool(0, "GW");
    cast(&mut s, "Dawnglow Infusion");
    choose_mode(&mut s, 1);
    if matches!(
        s.game()
            .state
            .suspended_decision
            .as_ref()
            .map(|pending| &pending.decision),
        Some(managym::flow::decision::Decision::ManaSpend { .. })
    ) {
        spend_named(&mut s, |label| label.starts_with("Spend {G}"));
    }
    let original = s.game().state.stack_objects.last().unwrap().as_target();

    s.set_player_mana_pool(0, "RR");
    cast(&mut s, "Fork");
    assert!(s.choose_target(original));
    resolve_top(&mut s);
    let [StackObject::Spell(infusion), StackObject::Spell(copy)] =
        s.game().state.stack_objects.as_slice()
    else {
        panic!("expected Dawnglow Infusion and its copy");
    };
    assert_eq!(infusion.spent.total(), 2);
    assert_eq!(copy.x, 1);
    assert!(copy.spent.mana().is_empty());

    resolve_top(&mut s);
    s.assert_life(0, 20);
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "no life-gain trigger for the copy"
    );
    resolve_top(&mut s);
    s.assert_life(0, 22);
    settle(&mut s);
    assert_eq!(counters(&s, pridemate), 1);
}

#[test]
fn wilt_leaf_lieges_owner_chooses_between_discard_replacements() {
    use crate::support::{
        game::move_from_library,
        inspect::zone_of,
        play::{choose_mode, pass_until, select_card},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{game_object::PlayerId, zone::ZoneType},
    };

    let mut s = five_color_setup(&[
        "Wilt-Leaf Liege",
        "Necrodominance",
        "Tinybones, Bauble Burglar",
    ]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    let tiny = s.force_permanent_on_battlefield(0, "Tinybones, Bauble Burglar");
    clear_summoning_sickness(&mut s, tiny);
    s.force_permanent_on_battlefield(1, "Necrodominance");
    let liege = move_from_library(&mut s, 1, "Wilt-Leaf Liege", ZoneType::Hand);
    activate(&mut s, tiny, 0);
    pass_until(&mut s, ActionSpaceKind::Discard);
    select_card(&mut s, liege);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(s.action_space().actions.len(), 2);
    assert_eq!(zone_of(&s, liege), Some(ZoneType::Hand));

    let destinations = [0, 1].map(|mode| {
        let mut branch = s.clone();
        choose_mode(&mut branch, mode);
        settle(&mut branch);
        zone_of(&branch, liege).unwrap()
    });
    assert!(destinations.contains(&ZoneType::Battlefield));
    assert!(destinations.contains(&ZoneType::Exile));
}

/// Bidding starts with the caster and goes around until everyone passes in a
/// row: paying resets the round, so a player who passed may pay later. Rats
/// arrive only at the end, for every player at once (rulings 4 and 5).
#[test]
fn plague_of_vermin_bids_until_a_full_round_passes() {
    use crate::support::play::{cast, pay_life, resolve_top};

    // (payments in order, controller rats, opponent rats, life lost)
    for (payments, mine, theirs) in [
        (vec![2, 0, 0], 2, 0),
        (vec![0, 3, 4, 0, 0], 4, 3),
        (vec![0, 0], 0, 0),
    ] {
        let mut s = five_color_setup(&["Plague of Vermin"]);
        s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
        cast(&mut s, "Plague of Vermin");
        resolve_top(&mut s);
        for (turn, amount) in payments.iter().enumerate() {
            let bidder = s.action_space().player.unwrap().0;
            assert_eq!(
                bidder,
                [0, 1][turn % 2],
                "bidding alternates from the caster"
            );
            assert_eq!(
                s.battlefield_permanents_named(0, "Rat Token").len()
                    + s.battlefield_permanents_named(1, "Rat Token").len(),
                0,
                "no Rat before the bid ends"
            );
            pay_life(&mut s, *amount);
        }
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, "Rat Token").len(), mine);
        assert_eq!(s.battlefield_permanents_named(1, "Rat Token").len(), theirs);
        let paid = |seat: usize| payments.iter().skip(seat).step_by(2).sum::<u32>() as i32;
        assert_eq!(s.life(0), 20 - paid(0));
        assert_eq!(s.life(1), 20 - paid(1));
    }
}

#[test]
fn plague_of_vermin_cast_with_flash_on_opponents_turn_starts_bidding_with_controller() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        play::{cast_card, castable, pay_life, resolve_top},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::PlayerId, player::ManaPayment},
    };

    let mut s = five_color_unfunded_setup(&["Plague of Vermin", "High Fae Trickster"]);
    let spell = move_to_hand(&mut s, "Plague of Vermin");
    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "6B");
    assert!(!castable(&mut s, spell), "sorcery timing without Trickster");
    s.force_permanent_on_battlefield(0, "High Fae Trickster");
    cast_card(&mut s, spell);
    resolve_top(&mut s);

    for (bidder, amount) in [(0, 2), (1, 3), (0, 0), (1, 0)] {
        assert_eq!(s.active_player(), 1);
        assert_eq!(s.action_space().player, Some(PlayerId(bidder)));
        assert!(s.battlefield_permanents_named(0, "Rat Token").is_empty());
        assert!(s.battlefield_permanents_named(1, "Rat Token").is_empty());
        pay_life(&mut s, amount);
    }
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Rat Token").len(), 2);
    assert_eq!(s.battlefield_permanents_named(1, "Rat Token").len(), 3);
    assert_eq!((s.life(0), s.life(1)), (18, 17));
}

/// CR 119.8: a player whose life total can't change can't pay life, so the
/// only offer is 0; the other player may still pay. A fork taken in the middle
/// of the bid finishes with the same Rats as the original.
#[test]
fn plague_of_vermin_locked_bidder_pays_zero_and_forks_mid_bid() {
    use crate::support::play::{cast, pay_life, resolve_top};
    use managym::state::effect::{Affected, EffectDuration, Modification};
    use managym::state::game_object::PlayerId;

    let mut s = five_color_setup(&["Plague of Vermin"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [Affected::Player(PlayerId(0))],
        Modification::LifeTotalCantChange,
        EffectDuration::UntilYourNextTurn,
    );
    cast(&mut s, "Plague of Vermin");
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let offers = s.game().semantic_decision_frame().unwrap().offers;
    assert!(
        offers
            .iter()
            .all(|o| !o.label.starts_with("Pay") || o.label == "Pay 0 life"),
        "a locked life total offers no payment"
    );
    pay_life(&mut s, 0);
    pay_life(&mut s, 3);

    let mut fork = s.clone();
    for branch in [&mut s, &mut fork] {
        pay_life(branch, 0);
        pay_life(branch, 0);
        settle(branch);
        assert_eq!(branch.battlefield_permanents_named(0, "Rat Token").len(), 0);
        assert_eq!(branch.battlefield_permanents_named(1, "Rat Token").len(), 3);
        assert_eq!((branch.life(0), branch.life(1)), (20, 17));
    }
}

/// A bid may not exceed the bidder's life total (CR 119.4): at 3 life the
/// largest offer is 3, and a bidder who already holds 1 less is offered less.
#[test]
fn plague_of_vermin_bid_is_capped_at_the_bidders_life_total() {
    use crate::support::play::{cast, pay_life, resolve_top};
    use managym::state::game_object::PlayerId;

    let mut s = five_color_setup(&["Plague of Vermin"]);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    s.game_mut().scenario_set_life(PlayerId(0), 3);
    cast(&mut s, "Plague of Vermin");
    resolve_top(&mut s);
    let largest = |s: &crate::support::game::Scenario| {
        s.game()
            .semantic_decision_frame()
            .unwrap()
            .offers
            .iter()
            .filter_map(|o| {
                o.label
                    .strip_prefix("Pay ")?
                    .strip_suffix(" life")?
                    .parse::<u32>()
                    .ok()
            })
            .max()
    };
    assert_eq!(largest(&s), Some(3), "capped at the caster's 3 life");
    pay_life(&mut s, 2);
    pay_life(&mut s, 0);
    assert_eq!(largest(&s), Some(1), "only 1 life left to bid");
}
