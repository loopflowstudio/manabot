//! Tests for cards filed in `src/gpt.rs`, in card order.

use managym::{
    agent::action::{Action, ActionSpaceKind},
    state::game_object::Target,
};

use crate::support::{
    game::five_color_setup,
    play::{cast, choose_mode, pass_until, settle},
};

/// The replicate count is announced like X and limited by red mana (four
/// red: the spell and up to three payments). Paying twice copies the spell
/// twice, each copy taking a new artifact target.
#[test]
fn shattering_spree_replicated_twice_destroys_three_artifacts() {
    let mut s = five_color_setup(&["Shattering Spree", "Sundial of the Infinite"]);
    let sundials: Vec<_> = (0..4)
        .map(|_| s.force_permanent_on_battlefield(1, "Sundial of the Infinite"))
        .collect();
    cast(&mut s, "Shattering Spree");
    let counts: Vec<usize> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::ChooseMode { mode, .. } => Some(*mode),
            _ => None,
        })
        .collect();
    assert_eq!(counts, vec![0, 1, 2, 3]);
    choose_mode(&mut s, 2);
    assert!(s.choose_target(Target::Permanent(sundials[0])));
    for sundial in &sundials[1..3] {
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(*sundial)), "a new target");
    }
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(1, "Sundial of the Infinite"),
        vec![sundials[3]]
    );
    assert_eq!(s.game().state.turn.casts.this_turn[0].len(), 1);
}

#[test]
fn shattering_spree_replicates_even_after_the_original_is_countered() {
    use managym::state::player::ManaPayment;

    let mut s = five_color_setup(&[
        "Shattering Spree",
        "Sundial of the Infinite",
        "Counterspell",
    ]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let first = s.force_permanent_on_battlefield(1, "Sundial of the Infinite");
    let second = s.force_permanent_on_battlefield(1, "Sundial of the Infinite");
    let spree = cast(&mut s, "Shattering Spree");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(first)));
    crate::counter_pending_spell(&mut s, spree, 1);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(second)));
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(1, "Sundial of the Infinite"),
        vec![first]
    );
}

/// Without a replicate payment the spell is not copied.
#[test]
fn shattering_spree_unreplicated_destroys_one_artifact() {
    let mut s = five_color_setup(&["Shattering Spree", "Sundial of the Infinite"]);
    let first = s.force_permanent_on_battlefield(1, "Sundial of the Infinite");
    let second = s.force_permanent_on_battlefield(1, "Sundial of the Infinite");
    cast(&mut s, "Shattering Spree");
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(first)));
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(1, "Sundial of the Infinite"),
        vec![second]
    );
}

#[test]
fn foundations_spell_mortify() {
    use managym::state::zone::ZoneType;
    crate::check_targeted_removal("Mortify", "Gray Ogre", "Sol Ring", ZoneType::Graveyard);
}

#[test]
fn mortify_does_not_lock_in_the_targets_card_type() {
    use crate::support::{
        game::until_end_of_turn,
        inspect::{card_of, zone_of},
    };
    use managym::state::{card::CardType, effect::Modification, zone::ZoneType};
    for (start, end) in [
        ("Gray Ogre", CardType::Enchantment),
        ("Impact Tremors", CardType::Creature),
    ] {
        let mut s = five_color_setup(&["Mortify", start]);
        let target = s.force_permanent_on_battlefield(1, start);
        let card = card_of(&s, target);
        cast(&mut s, "Mortify");
        assert!(s.choose_target(Target::Permanent(target)));
        until_end_of_turn(
            &mut s,
            target,
            Modification::SetTypes {
                types: vec![end],
                subtypes: vec![],
            },
        );
        if end == CardType::Creature {
            until_end_of_turn(
                &mut s,
                target,
                Modification::SetBasePt {
                    power: Some(2.into()),
                    toughness: Some(2.into()),
                },
            );
        }
        settle(&mut s);
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    }
}

/// CR 614.1c: paying 2 life keeps it untapped; declining, or lacking the life,
/// leaves it tapped. Its land types supply both colors.
#[test]
fn shock_lands_enter_untapped_only_for_two_life() {
    for name in ["Godless Shrine", "Stomping Ground"] {
        for (life, pay, tapped) in [(20, true, false), (20, false, true), (1, true, true)] {
            let mut s = crate::support::game::five_color_unfunded_setup(&[name]);
            s.game_mut().state.players[0].life = life;
            let id = crate::support::game::move_to_hand(&mut s, name);
            s.game_mut().scenario_refresh_priority().unwrap();
            crate::support::play::choose(
                &mut s,
                |a| matches!(a, managym::agent::action::Action::PlayLand { object, .. } if *object == id),
            );
            // At 1 life paying is not offered.
            if s.action_space().kind == managym::agent::action::ActionSpaceKind::PayOrNot {
                crate::support::play::choose(&mut s, |a| {
                    (pay && life > 1) == matches!(a, managym::agent::action::Action::PayCost { .. })
                });
            }
            crate::support::play::settle(&mut s);
            let land = s.battlefield_permanents_named(0, name)[0];
            assert_eq!(
                s.game().state.permanents[land].as_ref().unwrap().tapped,
                tapped,
                "{name} {life} {pay}"
            );
            let paid = if tapped { 0 } else { 2 };
            assert_eq!(s.game().state.players[0].life, life - paid, "{name}");
        }
    }
}
