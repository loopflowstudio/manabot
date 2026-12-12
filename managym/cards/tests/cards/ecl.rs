//! Tests for cards filed in `src/ecl.rs`, in card order.

use crate::support::{
    game::{
        clear_hand, clear_summoning_sickness, enter_battlefield, five_color_setup,
        five_color_unfunded_setup, force_new_card_in_hand, move_card, move_from_library,
        pin_library_top, pin_top, plant_in_graveyard, set_counters, until_end_of_turn, Scenario,
    },
    inspect::{
        assert_choice_contract, can_activate, can_cast, card_of, counters_of, hand, has_action,
        library, library_card, library_top, mode_labels, now, object_public_id, offer_labels,
        offered_cards, offered_targets, tap_pays_choice, tapped, top_spell, zone_of,
    },
    play::{
        activate, activate_card, attack_with, attack_with_group, bolt, cast_card, cast_owned,
        castable, choose, choose_entry_value, choose_mode, enter_and_settle, enter_until_target,
        fork_choosing, move_and_settle, pass_until, pay_rest, resolve_everything, resolve_top,
        select_card, settle, spend_colorless, tap_for_mana, target_opponent,
    },
};
use managym::{
    agent::{
        action::{Action, ActionSpaceKind, ActionType},
        observation::Observation,
    },
    flow::{
        game::{CastChoiceStep, PendingChoice},
        turn::StepKind,
    },
    state::{
        card::{Keyword, Keywords, SourceQuality, StaticAbility},
        effect::Modification,
        zone::ZoneType,
    },
    state::{
        game_object::{AttachmentTarget, ObjectId, ObjectKind, PermanentId, PlayerId, Target},
        mana::{Color, Mana},
        payment::{How, Toward},
        permanent::CounterKind,
        player::ManaPayment,
        stack_object::StackObject,
    },
};

fn convokes(s: &Scenario, creature: PermanentId) -> bool {
    has_action(
        s,
        |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == creature),
    )
}

/// Cast Appeal to Eirdu targeting `target` alone, up to its payment.
fn cast_appeal(s: &mut Scenario, target: PermanentId) {
    let appeal = force_new_card_in_hand(s, 0, "Appeal to Eirdu");
    cast_card(s, appeal);
    pass_until(s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(target)));
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        // One target is enough: decline the second.
        choose(s, |a| matches!(a, Action::Decline { .. }));
    }
}

/// Appeal to Eirdu ({3}{W}) with no lands: a white creature pays the {W},
/// any creature pays {1}, and a creature tapped for mana cannot also convoke.
/// With no white mana floating the Lions can only pay the {W}, so no tap-pays
/// choice is published here;
/// `appeal_to_eirdu_can_convoke_a_white_creature_for_generic` checks that
/// choice's modes, focus and Commands.
#[test]
fn appeal_to_eirdu_convokes_for_generic_and_for_white() {
    let mut s = five_color_unfunded_setup(&[
        "Appeal to Eirdu",
        "Savannah Lions",
        "Gray Ogre",
        "Hill Giant",
        "Llanowar Elves",
    ]);
    let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    clear_summoning_sickness(&mut s, elves);
    cast_appeal(&mut s, ogre);

    // Every creature may convoke; mana alone cannot pay.
    for creature in [lions, ogre, giant, elves] {
        assert!(convokes(&s, creature));
    }
    assert!(!has_action(&s, |a| matches!(a, Action::PayCost { .. })));
    let labels = offer_labels(&s);
    assert!(
        labels.contains(&"Tap Savannah Lions to pay {W} (convoke)".to_string())
            && labels.contains(&"Tap Gray Ogre to pay {1} (convoke)".to_string()),
        "{labels:?}"
    );

    // The Elves has two taps of one action type: the shared projection says
    // which pays the cost itself.
    let events = s.drain_events();
    let obs = Observation::new(s.game(), &events);
    let mut taps: Vec<_> = obs
        .action_space
        .actions
        .iter()
        .filter(|action| action.action_type == ActionType::TapForCost)
        .map(|action| action.pays_directly)
        .collect();
    taps.sort();
    assert_eq!(taps, [false, true, true, true, true]);

    // The Elves taps for {G} instead: it then cannot convoke as well.
    tap_for_mana(&mut s, elves);
    assert!(tapped(&s, elves));
    // A fork at the first convoke tap: only the creature chosen is tapped.
    for chosen in [lions, ogre, giant] {
        let fork = fork_choosing(
            &s,
            |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == chosen),
        );
        for creature in [lions, ogre, giant] {
            assert_eq!(tapped(&fork, creature), creature == chosen);
            assert!(!tapped(&s, creature));
        }
    }
    for creature in [lions, ogre, giant] {
        choose(
            &mut s,
            |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == creature),
        );
        if creature == lions {
            // The Elves's mana is still in the pool. Only the chosen
            // convoke creature belongs to the pending receipt.
            let paid: Vec<_> = s
                .game()
                .decision_context(PlayerId(0))
                .unwrap()
                .paid
                .into_iter()
                .map(|paid| paid.phrase)
                .collect();
            assert!(
                matches!(&paid[..], [lions] if lions.contains("Savannah Lions")),
                "{paid:?}"
            );
        }
    }
    let spell = top_spell(&s);
    assert_eq!(spell.spent.total(), 1);
    assert_eq!(spell.spent.amounts()[Color::Green as usize], 1);
    assert_eq!(
        spell
            .spent
            .contributed(How::Tapped, Toward::Convoke)
            .collect::<Vec<_>>(),
        [lions, ogre, giant].map(|creature| card_of(&s, creature))
    );
    let context = s.game().decision_context(PlayerId(0)).unwrap();
    assert!(
        context
            .pending
            .iter()
            .any(|line| line.contains("tapped Savannah Lions to convoke")),
        "{:?}",
        context.pending
    );
    settle(&mut s);
    let view = s.game().characteristics(ogre);
    assert_eq!((view.power, view.toughness), (4, 3));
}

/// A white creature convoking for {3}{W} may pay the {W} or {1}: with {W}
/// already floating, both leave the rest payable, so the payer chooses. Each
/// choice is a native Command of its own, and the one taken is what the
/// receipt keeps.
#[test]
fn appeal_to_eirdu_can_convoke_a_white_creature_for_generic() {
    let mut s = five_color_unfunded_setup(&["Appeal to Eirdu", "Savannah Lions", "Gray Ogre"]);
    s.allow_priority_floats();
    let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Forest");
    s.set_player_mana_pool(0, "W");
    cast_appeal(&mut s, ogre);
    assert!(convokes(&s, lions));
    assert!(
        offer_labels(&s).contains(&"Tap Savannah Lions to pay {W} or {1} (convoke)".to_string()),
        "{:?}",
        offer_labels(&s)
    );
    choose(
        &mut s,
        |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == lions),
    );
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_eq!(
        offer_labels(&s),
        [
            "Savannah Lions pays {W} (convoke)",
            "Savannah Lions pays {1} (convoke)"
        ]
    );
    // The modes name the payments: {W} by convoke is 0, {1} by convoke 5.
    let choice = tap_pays_choice(&s);
    assert_eq!(choice.focus, [object_public_id(&s, lions)]);
    assert_eq!(choice.modes, [0, 5]);
    // Each mode is a native Command: an unoffered one is rejected, both
    // replay to the same witness on an independent clone, and once one
    // commits every Command of the choice is stale.
    assert_choice_contract(&s);
    for (mode, white_spent) in [(0, 0), (5, 1)] {
        let mut fork = fork_choosing(
            &s,
            |a| matches!(a, Action::ChooseMode { mode: m, .. } if *m == mode),
        );
        // The Lions' tap is spent: neither payment is offered again.
        assert!(!has_action(&fork, |a| matches!(
            a,
            Action::ChooseMode { .. }
        )));
        assert!(!convokes(&fork, lions));
        for creature in [ogre, other] {
            choose(
                &mut fork,
                |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == creature),
            );
        }
        pay_rest(&mut fork);
        let spell = top_spell(&fork);
        // Paid {1}, the Lions leave the {W} to the floating white mana.
        assert_eq!(spell.spent.total(), 1);
        assert!(spell.spent.amounts()[Color::White as usize] >= white_spent);
        assert_eq!(
            spell
                .spent
                .contributed(How::Tapped, Toward::Convoke)
                .collect::<Vec<_>>(),
            [lions, ogre, other].map(|creature| card_of(&fork, creature))
        );
    }
}

/// Only a white creature (or white mana) pays the {W}: red creatures alone
/// do not cast it. The automatic payer pays mana with mana: short of mana,
/// the player picks each creature to tap and the payer finishes once the
/// lands cover the rest; with enough lands nothing is asked.
#[test]
fn appeal_to_eirdu_needs_white_and_auto_leaves_convoke_to_the_player() {
    for lands in [1, 4] {
        let mut s = five_color_unfunded_setup(&["Appeal to Eirdu", "Gray Ogre", "Hill Giant"]);
        let ogres = [
            s.force_permanent_on_battlefield(0, "Gray Ogre"),
            s.force_permanent_on_battlefield(0, "Gray Ogre"),
        ];
        let giants = [
            s.force_permanent_on_battlefield(0, "Hill Giant"),
            s.force_permanent_on_battlefield(0, "Hill Giant"),
        ];
        let appeal = force_new_card_in_hand(&mut s, 0, "Appeal to Eirdu");
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(!can_cast(&s, appeal), "four red creatures pay no {{W}}");

        let plains: Vec<_> = (0..lands)
            .map(|_| s.force_permanent_on_battlefield(0, "Plains"))
            .collect();
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(can_cast(&s, appeal));
        cast_card(&mut s, appeal);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(ogres[0])));
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        let picked = [ogres[1], giants[0], giants[1]];
        if lands == 1 {
            // One Plains pays the {W}; three of the four creatures must
            // convoke, and which three is the player's pick.
            for creature in picked {
                assert!(!has_action(&s, |a| matches!(a, Action::PayCost { .. })));
                assert!(convokes(&s, ogres[0]));
                choose(
                    &mut s,
                    |a| matches!(a, Action::WaterbendTap { permanent, .. } if *permanent == creature),
                );
            }
        }
        let spell = top_spell(&s);
        assert_eq!(spell.spent.total(), lands);
        for unit in spell.spent.mana() {
            let source = unit.source.unwrap().object;
            assert!(plains.iter().any(|land| card_of(&s, *land) == source));
        }
        assert_eq!(
            spell
                .spent
                .contributed(How::Tapped, Toward::Convoke)
                .collect::<Vec<_>>(),
            if lands == 1 {
                picked.map(|creature| card_of(&s, creature)).to_vec()
            } else {
                Vec::new()
            }
        );
        assert!(!tapped(&s, ogres[0]));
        for creature in picked {
            assert_eq!(tapped(&s, creature), lands == 1);
        }
    }
}

/// Convoke taps creatures as the layers see them: an earthbent land is a
/// creature and may convoke.
#[test]
fn appeal_to_eirdu_convokes_with_a_land_that_became_a_creature() {
    let mut s = five_color_unfunded_setup(&[
        "Appeal to Eirdu",
        "Earthbending Lesson",
        "Gray Ogre",
        "Hill Giant",
    ]);
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    s.force_permanent_on_battlefield(0, "Plains");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Hill Giant");
    let lesson = force_new_card_in_hand(&mut s, 0, "Earthbending Lesson");
    s.set_player_mana_pool(0, "20WWWWGGGG");
    cast_card(&mut s, lesson);
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert!(s.game().characteristics(forest).is_creature());
    s.set_player_mana_pool(0, "0");
    cast_appeal(&mut s, ogre);
    assert!(convokes(&s, forest));
    assert!(convokes(&s, ogre));
}

/// Cinder Strike's optional blight is paid with the spell: the chosen creature
/// takes the -1/-1 counter and the strike deals 4 instead of 2 (CR 701.68a).
#[test]
fn cinder_strike_blights_a_chosen_creature_to_deal_four() {
    for blight in [false, true] {
        let mut s =
            five_color_setup(&["Cinder Strike", "Hill Giant", "Gray Ogre", "Savannah Lions"]);
        let victim = s.force_permanent_on_battlefield(1, "Hill Giant");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
        let strike = force_new_card_in_hand(&mut s, 0, "Cinder Strike");
        cast_card(&mut s, strike);
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        choose(&mut s, |a| {
            if blight {
                matches!(a, Action::PayCost { .. })
            } else {
                matches!(a, Action::Decline { .. })
            }
        });
        assert!(s.choose_target(Target::Permanent(victim)));
        if blight {
            let [ogre_card, lions_card] = [ogre, lions].map(|id| card_of(&s, id));
            assert_eq!(
                s.action_space().actions.as_slice(),
                [ogre_card, lions_card].map(|object| Action::SelectCard {
                    player: PlayerId(0),
                    object,
                })
            );
            select_card(&mut s, ogre_card);
        }
        spend_colorless(&mut s);
        resolve_everything(&mut s);
        assert_eq!(
            counters_of(&s, ogre, CounterKind::MinusOneMinusOne),
            i32::from(blight)
        );
        assert_eq!(counters_of(&s, lions, CounterKind::MinusOneMinusOne), 0);
        assert_eq!(
            s.game().state.permanents[victim].is_none(),
            blight,
            "4 kills a 3/3, 2 does not"
        );
    }
}

#[test]
fn cinder_strike_can_blight_a_lone_hexproof_creature_even_if_it_dies() {
    for has_druid in [false, true] {
        let mut s = five_color_setup(&["Cinder Strike", "Paradise Druid", "Hill Giant"]);
        let victim = s.force_permanent_on_battlefield(1, "Hill Giant");
        let druid = has_druid.then(|| s.force_permanent_on_battlefield(0, "Paradise Druid"));
        let strike = force_new_card_in_hand(&mut s, 0, "Cinder Strike");
        cast_card(&mut s, strike);
        assert_eq!(
            has_action(&s, |a| matches!(a, Action::PayCost { .. })),
            has_druid
        );
        if has_druid {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        }
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Permanent(victim)));
        }
        if let Some(druid) = druid {
            let object = card_of(&s, druid);
            select_card(&mut s, object);
        }
        spend_colorless(&mut s);
        resolve_everything(&mut s);
        if let Some(druid) = druid {
            assert!(s.game().state.permanents[druid].is_none());
        }
        assert_eq!(s.game().state.permanents[victim].is_none(), has_druid);
    }
}

/// Pyrrhic Strike chooses one mode; paying the optional blight 2 chooses both
/// (CR 601.2b, 700.2).
#[test]
fn pyrrhic_strike_chooses_both_modes_when_blighted() {
    for blight in [false, true] {
        let mut s = five_color_setup(&["Pyrrhic Strike", "Hill Giant", "Sol Ring"]);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
        let ogre = s.force_permanent_on_battlefield(0, "Hill Giant");
        let strike = force_new_card_in_hand(&mut s, 0, "Pyrrhic Strike");
        cast_card(&mut s, strike);
        assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
        choose(&mut s, |a| {
            if blight {
                matches!(a, Action::PayCost { .. })
            } else {
                matches!(a, Action::Decline { .. })
            }
        });
        if blight {
            assert!(s.choose_target(Target::Permanent(ring)));
        } else {
            choose(&mut s, |a| matches!(a, Action::ChooseMode { mode: 1, .. }));
        }
        assert!(s.choose_target(Target::Permanent(giant)));
        if blight {
            let ogre_card = card_of(&s, ogre);
            select_card(&mut s, ogre_card);
        }
        spend_colorless(&mut s);
        resolve_everything(&mut s);
        assert!(s.game().state.permanents[giant].is_none());
        assert_eq!(s.game().state.permanents[ring].is_none(), blight);
        assert_eq!(
            counters_of(&s, ogre, CounterKind::MinusOneMinusOne),
            if blight { 2 } else { 0 }
        );
    }
}

/// Bogslither's Embrace owes "blight 1 or pay {3}": with no creature to blight
/// only the mana branch exists (CR 701.68b).
#[test]
fn bogslithers_embrace_offers_only_the_mana_branch_without_a_creature() {
    let mut s = five_color_setup(&["Bogslither's Embrace", "Hill Giant"]);
    let victim = s.force_permanent_on_battlefield(1, "Hill Giant");
    let embrace = force_new_card_in_hand(&mut s, 0, "Bogslither's Embrace");
    cast_card(&mut s, embrace);
    assert!(s.choose_target(Target::Permanent(victim)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[victim].is_none(), "exiled");
}

/// Chaos Spewer's "if you don't, blight 2" puts both counters on one creature.
#[test]
fn chaos_spewer_blights_two_onto_one_creature_when_the_price_is_declined() {
    let mut s = five_color_setup(&["Chaos Spewer", "Hill Giant", "Savannah Lions"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
    let spewer = force_new_card_in_hand(&mut s, 0, "Chaos Spewer");
    cast_card(&mut s, spewer);
    // The hybrid {B/R} is spent as black.
    choose(&mut s, |a| matches!(a, Action::ChooseMode { .. }));
    spend_colorless(&mut s);
    // The spell resolves, then its entry trigger.
    s.pass_priority();
    s.pass_priority();
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    let giant_card = card_of(&s, giant);
    select_card(&mut s, giant_card);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, giant, CounterKind::MinusOneMinusOne), 2);
    assert_eq!(counters_of(&s, lions, CounterKind::MinusOneMinusOne), 0);
}

/// Sting-Slinger's blight is an activation cost chosen as the ability is
/// announced; the two damage goes to each opponent.
#[test]
fn sting_slinger_blights_to_activate_and_hits_each_opponent() {
    let mut s = five_color_setup(&["Sting-Slinger", "Hill Giant"]);
    let slinger = s.force_permanent_on_battlefield(0, "Sting-Slinger");
    clear_summoning_sickness(&mut s, slinger);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    activate(&mut s, slinger, 0);
    let giant_card = card_of(&s, giant);
    select_card(&mut s, giant_card);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, giant, CounterKind::MinusOneMinusOne), 1);
    s.assert_life(1, 18);
}

/// CR 601.2 / 602.2: blight is paid while the ability is being put on the stack,
/// so no opponent gets priority mid-payment, and a blight that kills its
/// creature is only noticed afterwards (CR 704.3) — the ability still resolves.
#[test]
fn blight_payment_gives_no_priority_and_lethal_blight_still_resolves() {
    let mut s = five_color_setup(&["Sting-Slinger", "Llanowar Elves"]);
    let slinger = s.force_permanent_on_battlefield(0, "Sting-Slinger");
    clear_summoning_sickness(&mut s, slinger);
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    activate(&mut s, slinger, 0);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    let elves_card = card_of(&s, elves);
    select_card(&mut s, elves_card);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    spend_colorless(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    resolve_everything(&mut s);
    assert!(
        s.game().state.permanents[elves].is_none(),
        "a 1/1 with a -1/-1 counter dies once state-based actions run"
    );
    s.assert_life(1, 18);
}

/// Boggart Mischief ruling: when it leaves with Goblins, its trigger fires for
/// each Goblin creature that died with it. Steel Hellkite (X=3) destroys
/// Boggart Mischief and Sting-Slinger together; only the creature counts.
#[test]
fn boggart_mischief_sees_goblin_dying_in_the_same_event() {
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Boggart Mischief", "Sting-Slinger", "Steel Hellkite"]);
    let hellkite = s.force_permanent_on_battlefield(0, "Steel Hellkite");
    s.force_permanent_on_battlefield(1, "Boggart Mischief");
    let slinger = s.force_permanent_on_battlefield(1, "Sting-Slinger");
    clear_summoning_sickness(&mut s, hellkite);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    crate::support::play::attack_with(&mut s, hellkite);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 15);
    s.set_player_mana_pool(0, "3");
    activate(&mut s, hellkite, 1);
    crate::support::play::choose_mode(&mut s, 3);
    settle(&mut s);
    assert!(s.game().state.permanents[slinger].is_none());
    assert_eq!(battlefield_count(&s, 1, "Boggart Mischief"), 0);
    assert!(s.game().state.permanents[hellkite].is_some());
    s.assert_life(0, 19);
    s.assert_life(1, 16);
}

/// Requiting Hex destroys a creature with mana value 2 or less; the optional
/// blight adds two life, and a bigger creature is not a legal target.
#[test]
fn requiting_hex_kills_small_creatures_and_blights_for_life() {
    for blight in [false, true] {
        let mut s =
            five_color_setup(&["Requiting Hex", "Savannah Lions", "Hill Giant", "Gray Ogre"]);
        let lions = s.force_permanent_on_battlefield(1, "Savannah Lions");
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let hex = force_new_card_in_hand(&mut s, 0, "Requiting Hex");
        cast_card(&mut s, hex);
        choose(&mut s, |a| {
            if blight {
                matches!(a, Action::PayCost { .. })
            } else {
                matches!(a, Action::Decline { .. })
            }
        });
        assert!(
            !s.choose_target(Target::Permanent(giant)),
            "mana value 3 is illegal"
        );
        assert!(s.choose_target(Target::Permanent(lions)));
        if blight {
            let ogre_card = card_of(&s, ogre);
            select_card(&mut s, ogre_card);
        }
        spend_colorless(&mut s);
        resolve_everything(&mut s);
        assert!(s.game().state.permanents[lions].is_none());
        assert_eq!(
            counters_of(&s, ogre, CounterKind::MinusOneMinusOne),
            i32::from(blight)
        );
        s.assert_life(0, if blight { 22 } else { 20 });
    }
}

/// Sourbread Auntie's entry trigger creates two Goblins only if the blight is
/// paid.
#[test]
fn sourbread_auntie_blights_for_two_goblins() {
    for blight in [false, true] {
        let mut s = five_color_setup(&["Sourbread Auntie", "Hill Giant"]);
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let auntie = force_new_card_in_hand(&mut s, 0, "Sourbread Auntie");
        cast_card(&mut s, auntie);
        pay_rest(&mut s);
        s.pass_priority();
        s.pass_priority();
        s.pass_priority();
        s.pass_priority();
        // Blight is chosen straight from the creatures, or declined.
        assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
        if blight {
            let giant_card = card_of(&s, giant);
            select_card(&mut s, giant_card);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        resolve_everything(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Goblin Token").len(),
            if blight { 2 } else { 0 }
        );
        assert_eq!(
            counters_of(&s, giant, CounterKind::MinusOneMinusOne),
            if blight { 2 } else { 0 }
        );
    }
}

/// Spiral into Solitude: the Aura's controller blights, sacrifices it and
/// exiles the creature it enchanted; the creature can't attack meanwhile.
#[test]
fn spiral_into_solitude_sacrifices_to_exile_the_enchanted_creature() {
    use crate::support::inspect::permanent_named;
    use crate::support::play::cast;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Spiral into Solitude", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    cast(&mut s, "Spiral into Solitude");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let aura = permanent_named(&s, "Spiral into Solitude");
    activate(&mut s, aura, 0);
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        let giant_card = card_of(&s, giant);
        select_card(&mut s, giant_card);
    }
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(
        s.game().state.permanents[ogre].is_none(),
        "enchanted creature exiled"
    );
    assert!(s.game().state.permanents[aura].is_none(), "Aura sacrificed");
    assert_eq!(s.zone_size(1, ZoneType::Exile), 1);
    assert_eq!(counters_of(&s, giant, CounterKind::MinusOneMinusOne), 1);
}

/// Shadow Urchin exiles as many cards as the dying creature had counters.
#[test]
fn shadow_urchin_exiles_cards_equal_to_the_dead_creatures_counters() {
    use crate::support::game::set_counters;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Shadow Urchin", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Shadow Urchin");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let before = s.zone_size(0, ZoneType::Exile);
    set_counters(&mut s, giant, CounterKind::MinusOneMinusOne, 3);
    s.pass_priority();
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
    assert_eq!(s.zone_size(0, ZoneType::Exile), before + 3);
}

/// Warren Torchmaster's reflexive trigger gives haste only if blight is paid.
#[test]
fn warren_torchmaster_blights_then_grants_haste() {
    let mut s = five_color_setup(&["Warren Torchmaster", "Hill Giant"]);
    let master = s.force_permanent_on_battlefield(0, "Warren Torchmaster");
    clear_summoning_sickness(&mut s, master);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let giant_card = card_of(&s, giant);
    select_card(&mut s, giant_card);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(giant)));
    }
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, giant, CounterKind::MinusOneMinusOne), 1);
    assert!(crate::support::inspect::keywords(&s, giant).has(managym::state::card::Keyword::Haste));
}

/// Burning Curiosity exiles two cards, or three when its blight is paid.
#[test]
fn burning_curiosity_exiles_one_more_card_when_blighted() {
    use managym::state::zone::ZoneType;

    for blight in [false, true] {
        let mut s = five_color_setup(&["Burning Curiosity", "Hill Giant"]);
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let spell = force_new_card_in_hand(&mut s, 0, "Burning Curiosity");
        let before = s.zone_size(0, ZoneType::Exile);
        cast_card(&mut s, spell);
        choose(&mut s, |a| {
            if blight {
                matches!(a, Action::PayCost { .. })
            } else {
                matches!(a, Action::Decline { .. })
            }
        });
        if blight {
            let giant_card = card_of(&s, giant);
            select_card(&mut s, giant_card);
        }
        spend_colorless(&mut s);
        resolve_everything(&mut s);
        assert_eq!(
            s.zone_size(0, ZoneType::Exile),
            before + 2 + usize::from(blight)
        );
        assert_eq!(
            counters_of(&s, giant, CounterKind::MinusOneMinusOne),
            i32::from(blight)
        );
    }
}

/// Evershrike's Gift gives +1/+0 and flying, and returns from the graveyard
/// only while a creature can take the blight.
#[test]
fn evershrikes_gift_enchants_and_can_return_with_blight() {
    use crate::support::game::plant_in_graveyard;
    use crate::support::inspect::{can_activate_card, keywords};
    use crate::support::play::cast;
    use managym::state::card::Keyword;

    let mut s = five_color_setup(&["Evershrike's Gift", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    cast(&mut s, "Evershrike's Gift");
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    resolve_everything(&mut s);
    assert_eq!(s.game().characteristics(giant).power, 4);
    assert!(keywords(&s, giant).has(Keyword::Flying));

    let mut s = five_color_setup(&["Evershrike's Gift", "Hill Giant"]);
    let gift = plant_in_graveyard(&mut s, 0, "Evershrike's Gift");
    s.set_player_mana_pool(0, "1W");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate_card(&s, gift), "no creature to blight");

    let mut s = five_color_setup(&["Evershrike's Gift", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Hill Giant");
    let gift = plant_in_graveyard(&mut s, 0, "Evershrike's Gift");
    s.set_player_mana_pool(0, "1W");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate_card(&s, gift));
}

/// High Perfect Morcant makes each opponent blight 1 as an Elf enters.
#[test]
fn high_perfect_morcant_makes_the_opponent_blight() {
    let mut s = five_color_setup(&["High Perfect Morcant", "Hill Giant"]);
    let victim = s.force_permanent_on_battlefield(1, "Hill Giant");
    let morcant = force_new_card_in_hand(&mut s, 0, "High Perfect Morcant");
    cast_card(&mut s, morcant);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, victim, CounterKind::MinusOneMinusOne), 1);
}

/// Blight Rot puts four counters on its target; Darkness Descends puts two on
/// each creature at once, so the 2/2 dies and the 3/3 survives as a 1/1.
#[test]
fn blight_rot_and_darkness_descends_put_counters_through_one_path() {
    let mut s = five_color_setup(&[
        "Blight Rot",
        "Darkness Descends",
        "Hill Giant",
        "Savannah Lions",
    ]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
    let descends = force_new_card_in_hand(&mut s, 0, "Darkness Descends");
    cast_card(&mut s, descends);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[lions].is_none());
    assert_eq!(counters_of(&s, giant, CounterKind::MinusOneMinusOne), 2);

    let rot = force_new_card_in_hand(&mut s, 0, "Blight Rot");
    cast_card(&mut s, rot);
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
}

/// Bile-Vial Boggart's death trigger may put a counter on a creature.
#[test]
fn bile_vial_boggart_puts_a_counter_on_a_creature_when_it_dies() {
    use crate::support::game::set_counters;

    let mut s = five_color_setup(&["Bile-Vial Boggart", "Hill Giant"]);
    let boggart = s.force_permanent_on_battlefield(0, "Bile-Vial Boggart");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    set_counters(&mut s, boggart, CounterKind::MinusOneMinusOne, 1);
    s.pass_priority();
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(giant)));
    }
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[boggart].is_none());
    assert_eq!(counters_of(&s, giant, CounterKind::MinusOneMinusOne), 1);
}

/// Retched Wretch returns only if it died with a -1/-1 counter (read from last
/// known information), has no counters afterwards, and loses its ability, so
/// the second death is final.
#[test]
fn retched_wretch_returns_once_and_loses_its_ability() {
    use crate::support::game::set_counters;

    let mut s = five_color_setup(&["Retched Wretch"]);
    let wretch = s.force_permanent_on_battlefield(0, "Retched Wretch");
    set_counters(&mut s, wretch, CounterKind::MinusOneMinusOne, 2);
    s.pass_priority();
    resolve_everything(&mut s);
    let again = s.battlefield_permanents_named(0, "Retched Wretch");
    assert_eq!(again.len(), 1, "returns to the battlefield");
    let returned = again[0];
    assert_ne!(returned, wretch);
    assert_eq!(counters_of(&s, returned, CounterKind::MinusOneMinusOne), 0);

    set_counters(&mut s, returned, CounterKind::MinusOneMinusOne, 2);
    s.pass_priority();
    resolve_everything(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Retched Wretch")
        .is_empty());
}

/// Rhys grants persist until end of turn: a creature killed by damage returns
/// once with a -1/-1 counter, and a second death with that counter is final
/// (CR 702.79a). Blight Rot's counters make the creature die with a -1/-1
/// counter, so persist does not trigger at all.
#[test]
fn rhys_grants_persist_that_returns_a_creature_once() {
    for killer in ["Lightning Bolt", "Blight Rot"] {
        let mut s = five_color_setup(&[
            "Rhys, the Evermore",
            "Hill Giant",
            "Lightning Bolt",
            "Blight Rot",
        ]);
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let rhys = force_new_card_in_hand(&mut s, 0, "Rhys, the Evermore");
        cast_card(&mut s, rhys);
        spend_colorless(&mut s);
        resolve_everything(&mut s);

        let kill = force_new_card_in_hand(&mut s, 0, killer);
        cast_card(&mut s, kill);
        assert!(s.choose_target(Target::Permanent(giant)));
        spend_colorless(&mut s);
        resolve_everything(&mut s);
        let again = s.battlefield_permanents_named(0, "Hill Giant");
        if killer == "Blight Rot" {
            assert!(again.is_empty(), "died with counters: no persist");
            continue;
        }
        assert_eq!(again.len(), 1, "persist returns the Giant");
        assert_eq!(counters_of(&s, again[0], CounterKind::MinusOneMinusOne), 1);

        let kill = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        cast_card(&mut s, kill);
        assert!(s.choose_target(Target::Permanent(again[0])));
        spend_colorless(&mut s);
        resolve_everything(&mut s);
        assert!(s.battlefield_permanents_named(0, "Hill Giant").is_empty());
    }
}

/// Mudbutton Cursetosser is cast by beholding a Goblin we control with only
/// {B} in the pool, can't block, and its death destroys a small opposing creature.
#[test]
fn mudbutton_cursetosser_beholds_a_goblin_and_destroys_a_small_creature_on_death() {
    let mut s = five_color_unfunded_setup(&[
        "Mudbutton Cursetosser",
        "Savannah Lions",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let goblin = s.force_permanent_on_battlefield(0, "Mudbutton Cursetosser");
    let lions = s.force_permanent_on_battlefield(1, "Savannah Lions");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let card = force_new_card_in_hand(&mut s, 0, "Mudbutton Cursetosser");
    s.set_player_mana_pool(0, "B");
    cast_card(&mut s, card);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Mudbutton Cursetosser")
            .len(),
        2
    );

    // Death of the first one: only the 2-power creature is a legal target.
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(goblin)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(
        s.game().state.permanents[lions].is_none(),
        "Lions destroyed"
    );
    assert!(
        s.game().state.permanents[giant].is_some(),
        "power 3 is not a target"
    );
}

/// Without a Goblin to behold, only the {2} branch exists.
#[test]
fn silvergill_mentor_pays_two_without_a_merfolk_and_makes_a_merfolk_token() {
    let mut s = five_color_unfunded_setup(&["Silvergill Mentor"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let mentor = force_new_card_in_hand(&mut s, 0, "Silvergill Mentor");
    s.set_player_mana_pool(0, "UUUU");
    cast_card(&mut s, mentor);
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 4);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Merfolk Token").len(), 1);
}

/// Lys Alana Dignitary taps for {G}{G} only while an Elf card is in the graveyard.
#[test]
fn lys_alana_dignitary_needs_an_elf_card_in_the_graveyard() {
    let mut s =
        five_color_unfunded_setup(&["Lys Alana Dignitary", "Heartstring Puller", "Giant Growth"]);
    let lys = s.force_permanent_on_battlefield(0, "Lys Alana Dignitary");
    clear_summoning_sickness(&mut s, lys);
    let growth = force_new_card_in_hand(&mut s, 0, "Giant Growth");
    s.set_player_mana_pool(0, "0");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, growth), "no Elf card in the graveyard");
    crate::support::game::plant_in_graveyard(&mut s, 0, "Heartstring Puller");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, growth), "the GG mana ability is live");
}

/// Morcant's Eyes counts itself: it is in the graveyard once its cost is paid.
#[test]
fn morcants_eyes_counts_itself_among_elf_cards_in_the_graveyard() {
    let mut s = five_color_unfunded_setup(&["Morcant's Eyes"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let eyes = s.force_permanent_on_battlefield(0, "Morcant's Eyes");
    s.set_player_mana_pool(0, "GGGGGG");
    activate(&mut s, eyes, 0);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Elf Token").len(), 1);
}

/// Firdoch Core becomes a 4/4 artifact creature until end of turn.
#[test]
fn firdoch_core_animates_into_a_four_four() {
    let mut s = five_color_unfunded_setup(&["Firdoch Core"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let core = s.force_permanent_on_battlefield(0, "Firdoch Core");
    s.set_player_mana_pool(0, "4");
    activate(&mut s, core, 1);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let c = s.game().characteristics(core);
    assert_eq!((c.power, c.toughness), (4, 4));
}

/// Kinsbaile Aspirant gets +1/+1 for each other creature entering, never for itself.
#[test]
fn kinsbaile_aspirant_pumps_when_another_creature_enters() {
    let mut s = five_color_unfunded_setup(&["Kinsbaile Aspirant", "Savannah Lions"]);
    let aspirant = s.force_permanent_on_battlefield(0, "Kinsbaile Aspirant");
    let size = |s: &Scenario| {
        let c = s.game().characteristics(aspirant);
        (c.power, c.toughness)
    };
    assert_eq!(size(&s), (2, 1));
    crate::support::play::enter_and_settle(&mut s, "Savannah Lions");
    assert_eq!(size(&s), (3, 2));
    crate::support::play::enter_and_settle(&mut s, "Savannah Lions");
    assert_eq!(size(&s), (4, 3));
}

/// Soulbright Seeker's third resolution in a turn adds {R}{R}{R}{R}; earlier ones add nothing.
#[test]
fn soulbright_seeker_adds_four_red_on_the_third_resolution() {
    let mut s = five_color_unfunded_setup(&["Soulbright Seeker"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let seeker = s.force_permanent_on_battlefield(0, "Soulbright Seeker");
    s.set_player_mana_pool(0, "RRR");
    for round in 1..=3 {
        activate(&mut s, seeker, 0);
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Permanent(seeker)));
        }
        spend_colorless(&mut s);
        resolve_everything(&mut s);
        let pool = s.game().state.players[0].mana_pool.total();
        assert_eq!(
            pool,
            if round == 3 { 4 } else { 3 - round },
            "round {round}"
        );
    }
    assert!(s
        .game()
        .characteristics(seeker)
        .keywords
        .has(managym::state::card::Keyword::Trample));
}

/// CR 701.20 / Behold: a Kithkin card in hand (Kindred Clachan Festival) pays
/// the cost, is revealed to the opponent, and stays in hand.
#[test]
fn behold_from_hand_reveals_a_kindred_card_and_keeps_it_in_hand() {
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&[
        "Kinsbaile Aspirant",
        "Clachan Festival",
        "Changeling Wayfinder",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let wayfinder = s.force_permanent_on_battlefield(0, "Changeling Wayfinder");
    let aspirant = force_new_card_in_hand(&mut s, 0, "Kinsbaile Aspirant");
    let festival = force_new_card_in_hand(&mut s, 0, "Clachan Festival");
    let definition = s.game().state[festival].definition_id.0;
    s.set_player_mana_pool(0, "W");
    let other = |s: &Scenario| Observation::for_player(s.game(), PlayerId(1));
    assert!(other(&s).opponent.known_hand.is_empty());
    cast_card(&mut s, aspirant);
    assert_eq!(
        crate::support::inspect::offered_cards(&s),
        [card_of(&s, wayfinder), festival]
    );
    select_card(&mut s, festival);
    spend_colorless(&mut s);
    assert!(
        !s.game().state.stack_objects.is_empty(),
        "the spell is on the stack"
    );
    assert_eq!(other(&s).opponent.known_hand.get(&definition), Some(&1));
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Kinsbaile Aspirant")
            .len(),
        1
    );
    assert!(s
        .game()
        .state
        .zones
        .contains(festival, ZoneType::Hand, PlayerId(0)));
    // The viewer's own hand row for the card is unchanged and still private to others after play.
    assert_eq!(other(&s).opponent.known_hand.get(&definition), Some(&1));
}

/// A Changeling card in hand is every Kithkin and can be beholden for a second spell too.
#[test]
fn behold_accepts_changeling_and_can_reveal_the_same_card_twice() {
    let mut s = five_color_unfunded_setup(&[
        "Kinsbaile Aspirant",
        "Silvergill Mentor",
        "Changeling Wayfinder",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let wayfinder = force_new_card_in_hand(&mut s, 0, "Changeling Wayfinder");
    let definition = s.game().state[wayfinder].definition_id.0;
    for (name, color) in [("Kinsbaile Aspirant", "W"), ("Silvergill Mentor", "UU")] {
        let spell = force_new_card_in_hand(&mut s, 0, name);
        s.set_player_mana_pool(0, color);
        cast_card(&mut s, spell);
        select_card(&mut s, wayfinder);
        spend_colorless(&mut s);
        settle(&mut s);
        assert_eq!(s.battlefield_permanents_named(0, name).len(), 1, "{name}");
    }
    assert_eq!(
        Observation::for_player(s.game(), PlayerId(1))
            .opponent
            .known_hand
            .get(&definition),
        Some(&1)
    );
}

/// Chomping Changeling's trigger may target nothing; Rooftop Percher's exiles up to
/// two graveyard cards and gains 3 even with zero targets.
#[test]
fn rooftop_percher_gains_three_with_no_targets_and_exiles_up_to_two() {
    let mut s = five_color_unfunded_setup(&["Rooftop Percher", "Gray Ogre"]);
    let life = |s: &Scenario| s.game().state.players[0].life;
    let before = life(&s);
    crate::support::play::enter_and_settle(&mut s, "Rooftop Percher");
    assert_eq!(life(&s), before + 3);
    assert_eq!(
        s.battlefield_permanents_named(0, "Rooftop Percher").len(),
        1
    );
    let a = crate::support::game::plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let b = crate::support::game::plant_in_graveyard(&mut s, 1, "Gray Ogre");
    let _ = (a, b);
    let enter = crate::support::play::enter_until_target(&mut s, "Rooftop Percher");
    let _ = enter;
    let mut picked = 0;
    while s.action_space().kind == ActionSpaceKind::ChooseTarget && picked < 2 {
        s.step_action(0);
        picked += 1;
    }
    resolve_everything(&mut s);
    assert!(picked >= 1);
    assert_eq!(life(&s), before + 6);
}

/// Flock Impostor returns another creature you control, or nothing; Chomping Changeling
/// destroys an artifact/enchantment or nothing.
#[test]
fn flock_impostor_and_chomping_changeling_targets_are_optional() {
    let mut s = five_color_unfunded_setup(&["Flock Impostor", "Chomping Changeling", "Gray Ogre"]);
    crate::support::play::enter_and_settle(&mut s, "Flock Impostor");
    assert_eq!(s.battlefield_permanents_named(0, "Flock Impostor").len(), 1);
    crate::support::play::enter_and_settle(&mut s, "Chomping Changeling");
    assert_eq!(
        s.battlefield_permanents_named(0, "Chomping Changeling")
            .len(),
        1
    );
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    crate::support::play::enter_until_target(&mut s, "Flock Impostor");
    let space = s.action_space().clone();
    let targets = space
        .actions
        .iter()
        .filter(|a| matches!(a, Action::ChooseTarget { .. }))
        .count();
    assert!(targets >= 1, "Gray Ogre is a legal target");
}

/// Clachan Festival makes two Kithkin on entering and one more for {4}{W}.
#[test]
fn clachan_festival_makes_two_tokens_then_one_per_activation() {
    let mut s = five_color_unfunded_setup(&["Clachan Festival"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let id = crate::support::play::enter_and_settle(&mut s, "Clachan Festival");
    assert_eq!(s.battlefield_permanents_named(0, "Kithkin Token").len(), 2);
    let festival = s.game().state.permanent_of(id).unwrap();
    s.set_player_mana_pool(0, "4W");
    activate(&mut s, festival, 0);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Kithkin Token").len(), 3);
}

/// The creature chosen for blight need not survive its counters (CR 701.68a):
/// blighting 2 onto a lone 2/2 kills it.
#[test]
fn blight_may_choose_a_creature_the_counters_will_kill() {
    let mut s = five_color_setup(&["Chaos Spewer", "Savannah Lions"]);
    let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
    let spewer = force_new_card_in_hand(&mut s, 0, "Chaos Spewer");
    cast_card(&mut s, spewer);
    choose(&mut s, |a| matches!(a, Action::ChooseMode { .. }));
    spend_colorless(&mut s);
    for _ in 0..4 {
        s.pass_priority();
    }
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    let lions_card = card_of(&s, lions);
    select_card(&mut s, lions_card);
    resolve_everything(&mut s);
    assert!(
        s.game().state.permanents[lions].is_none(),
        "2/2 with two -1/-1 dies"
    );
}

/// CR 704.5q: +1/+1 and -1/-1 counters on one permanent cancel in pairs,
/// leaving only the surplus kind.
#[test]
fn plus_and_minus_counters_cancel_in_pairs() {
    use crate::support::game::set_counters;

    let mut s = five_color_setup(&["Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 3);
    set_counters(&mut s, giant, CounterKind::MinusOneMinusOne, 2);
    s.pass_priority();
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, giant, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, giant, CounterKind::MinusOneMinusOne), 0);
}

/// A persist creature whose -1/-1 counters were cancelled by +1/+1 counters
/// died with none, so persist returns it (the ruling on state-based removal).
#[test]
fn persist_returns_a_creature_whose_minus_counters_were_cancelled() {
    use crate::support::game::set_counters;

    let mut s = five_color_setup(&["Rhys, the Evermore", "Hill Giant", "Lightning Bolt"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let rhys = force_new_card_in_hand(&mut s, 0, "Rhys, the Evermore");
    cast_card(&mut s, rhys);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 1);
    set_counters(&mut s, giant, CounterKind::MinusOneMinusOne, 1);
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let again = s.battlefield_permanents_named(0, "Hill Giant");
    assert_eq!(again.len(), 1, "persist returns it");
    assert_eq!(counters_of(&s, again[0], CounterKind::MinusOneMinusOne), 1);
}

/// A creature that dies holding both kinds of counters is remembered with all
/// of them: Shadow Urchin exiles one card per counter, +1/+1 and -1/-1 alike.
#[test]
fn last_known_information_keeps_plus_and_minus_counters_together() {
    use crate::support::game::set_counters;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Shadow Urchin", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Shadow Urchin");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let before = s.zone_size(0, ZoneType::Exile);
    // Toughness 3 + 1 - 5 is negative, and the pair cancel only as it dies.
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 1);
    set_counters(&mut s, giant, CounterKind::MinusOneMinusOne, 5);
    s.pass_priority();
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
    assert_eq!(s.zone_size(0, ZoneType::Exile), before + 6);
}

/// Kindred is a card type, not a supertype; Morcant's Eyes is an Elf without
/// being a creature, on the battlefield and in the graveyard.
#[test]
fn kindred_is_a_card_type_that_carries_creature_types_in_every_zone() {
    use crate::support::game::plant_in_graveyard;

    let mut s = five_color_setup(&["Morcant's Eyes"]);
    let eyes = s.force_permanent_on_battlefield(0, "Morcant's Eyes");
    let c = s.game().characteristics(eyes);
    assert!(c.has_subtype("Elf"));
    let printed = &s.game().state[card_of(&s, eyes)];
    assert!(printed.types.is_kindred());
    assert!(!printed.types.is_creature());
    assert!(printed.supertypes.is_empty(), "Kindred is not a supertype");
    let grave = plant_in_graveyard(&mut s, 0, "Morcant's Eyes");
    let card = &s.game().state[grave];
    assert!(card.types.is_kindred());
    assert!(card.subtypes.iter().any(|t| t == "Elf"));
    assert!(card.supertypes.is_empty());
}

/// A Changeling is every creature type, Shapeshifter included, and not only
/// the Shapeshifter its type line prints.
#[test]
fn changeling_is_every_creature_type_including_shapeshifter() {
    let mut s = five_color_setup(&["Changeling Wayfinder"]);
    let wayfinder = s.force_permanent_on_battlefield(0, "Changeling Wayfinder");
    let c = s.game().characteristics(wayfinder);
    for ty in ["Shapeshifter", "Kithkin", "Goblin", "Merfolk", "Brushwagg"] {
        assert!(c.has_subtype(ty), "{ty}");
    }
}

/// Requiting Hex does nothing, and gains no life, when its target is gone.
#[test]
fn requiting_hex_does_nothing_against_an_illegal_target() {
    use crate::support::game::move_card;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Requiting Hex", "Savannah Lions", "Gray Ogre"]);
    let lions = s.force_permanent_on_battlefield(1, "Savannah Lions");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let lions_card = card_of(&s, lions);
    let hex = force_new_card_in_hand(&mut s, 0, "Requiting Hex");
    cast_card(&mut s, hex);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert!(s.choose_target(Target::Permanent(lions)));
    let ogre_card = card_of(&s, ogre);
    select_card(&mut s, ogre_card);
    spend_colorless(&mut s);
    move_card(&mut s, lions_card, ZoneType::Hand);
    resolve_everything(&mut s);
    s.assert_life(0, 20);
    assert_eq!(
        counters_of(&s, ogre, CounterKind::MinusOneMinusOne),
        1,
        "the cost stays paid"
    );
}

/// Rooftop Percher's trigger does nothing, and gains no life, when every
/// chosen target is gone by resolution.
#[test]
fn rooftop_percher_does_nothing_when_all_its_targets_become_illegal() {
    use crate::support::game::{move_card, plant_in_graveyard};
    use managym::state::zone::ZoneType;

    let mut s = five_color_unfunded_setup(&["Rooftop Percher", "Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 1, "Gray Ogre");
    crate::support::play::enter_until_target(&mut s, "Rooftop Percher");
    s.step_action(0);
    while s.action_space().kind == ActionSpaceKind::ChooseTarget {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    let before = s.game().state.players[0].life;
    move_card(&mut s, ogre, ZoneType::Hand);
    resolve_everything(&mut s);
    assert_eq!(s.game().state.players[0].life, before);
}

/// Soulbright Seeker's bonus mana comes only on the third resolution in a
/// turn, and its targeted ability uses the stack, so it is no mana ability.
#[test]
fn soulbright_seeker_adds_nothing_on_the_fourth_resolution_and_uses_the_stack() {
    let mut s = five_color_unfunded_setup(&["Soulbright Seeker"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let seeker = s.force_permanent_on_battlefield(0, "Soulbright Seeker");
    s.set_player_mana_pool(0, "RRRR");
    for round in 1..=4 {
        activate(&mut s, seeker, 0);
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Permanent(seeker)));
        }
        spend_colorless(&mut s);
        if round == 1 {
            assert_eq!(
                s.game().state.stack_objects.len(),
                1,
                "it can be responded to"
            );
        }
        resolve_everything(&mut s);
        let pool = s.game().state.players[0].mana_pool.total();
        assert_eq!(pool, [3, 2, 5, 4][round - 1], "round {round}");
    }
}

fn assert_seeker_resolution_count(s: &Scenario, seeker: PermanentId, expected: &[(usize, u32)]) {
    use managym::agent::{
        observation_encoder::ObservationEncoderConfig, observation_layout::configured_arrays,
        observation_rows::PackedRows,
    };

    let viewer = PlayerId(0);
    let view = Observation::for_player(s.game(), viewer);
    let seeker_id = s.game().state.permanents[seeker].as_ref().unwrap().id;
    let permanent = view
        .agent_permanents
        .iter()
        .find(|p| p.id == seeker_id.0 as i32)
        .unwrap();
    assert_eq!(permanent.activation_resolutions, expected);
    assert!(permanent.ability_resolutions.is_empty());

    let config = ObservationEncoderConfig::default();
    let arrays = configured_arrays(&config.layout).unwrap();
    let mut scalar = PackedRows::new(&arrays);
    let mut packed = PackedRows::new(&arrays);
    scalar.append(&view, &config).unwrap();
    packed.append_game(s.game(), viewer, &config).unwrap();
    let (scalar, packed) = (scalar.table("facts"), packed.table("facts"));
    assert_eq!(packed.offsets, scalar.offsets);
    assert_eq!(packed.values, scalar.values);
}

/// A counted activated ability projects its resolution count on its own
/// channel, apart from the triggered-ability counts that share its index.
#[test]
fn soulbright_seeker_resolution_count_is_observed_on_permanent_and_stack() {
    let mut s = five_color_unfunded_setup(&["Soulbright Seeker"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let seeker = s.force_permanent_on_battlefield(0, "Soulbright Seeker");
    s.set_player_mana_pool(0, "RRRR");
    assert_seeker_resolution_count(&s, seeker, &[]);
    for round in 1..=3 {
        activate(&mut s, seeker, 0);
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Permanent(seeker)));
        }
        spend_colorless(&mut s);
        let view = Observation::for_player(s.game(), PlayerId(0));
        assert_eq!(view.stack_objects[0].ability_resolutions, round - 1);
        resolve_everything(&mut s);
        assert_seeker_resolution_count(&s, seeker, &[(0, round)]);
    }
}

/// An activation whose only target is gone does nothing, so it adds nothing
/// to the resolution count; while it waits, the stack object shows the count.
#[test]
fn soulbright_seeker_fizzled_activation_does_not_count() {
    use crate::support::game::move_card;
    use managym::state::zone::ZoneType;

    let mut s = five_color_unfunded_setup(&["Soulbright Seeker", "Hill Giant"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let seeker = s.force_permanent_on_battlefield(0, "Soulbright Seeker");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let giant_card = card_of(&s, giant);
    s.set_player_mana_pool(0, "RR");
    activate(&mut s, seeker, 0);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(seeker)));
    }
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    activate(&mut s, seeker, 0);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(giant)));
    }
    spend_colorless(&mut s);
    let view = Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(view.stack_objects.len(), 1);
    assert_eq!(view.stack_objects[0].ability_resolutions, 1);
    move_card(&mut s, giant_card, ZoneType::Hand);
    resolve_everything(&mut s);
    assert_seeker_resolution_count(&s, seeker, &[(0, 1)]);
}

/// Firdoch Core's base-P/T effect overwrites earlier setters, and pumps apply
/// whatever order they started in.
#[test]
fn firdoch_core_sets_base_stats_beneath_every_pump_and_counter() {
    use crate::support::game::set_counters;

    let mut s = five_color_unfunded_setup(&["Firdoch Core", "Giant Growth"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let core = s.force_permanent_on_battlefield(0, "Firdoch Core");
    s.set_player_mana_pool(0, "4");
    activate(&mut s, core, 1);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let growth = force_new_card_in_hand(&mut s, 0, "Giant Growth");
    s.set_player_mana_pool(0, "G");
    cast_card(&mut s, growth);
    assert!(s.choose_target(Target::Permanent(core)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    set_counters(&mut s, core, CounterKind::PlusOnePlusOne, 1);
    // Animate again after the pump: the base stays 4/4 and the pump persists.
    s.set_player_mana_pool(0, "4");
    activate(&mut s, core, 1);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let c = s.game().characteristics(core);
    assert_eq!((c.power, c.toughness), (8, 8));
}

/// Persist's return trigger does nothing if the card left the graveyard first.
#[test]
fn persist_does_not_return_a_card_that_left_the_graveyard() {
    use crate::support::game::move_card;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Rhys, the Evermore", "Hill Giant", "Lightning Bolt"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let giant_card = card_of(&s, giant);
    let rhys = force_new_card_in_hand(&mut s, 0, "Rhys, the Evermore");
    cast_card(&mut s, rhys);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "the persist trigger waits"
    );
    move_card(&mut s, giant_card, ZoneType::Hand);
    resolve_everything(&mut s);
    assert!(s.battlefield_permanents_named(0, "Hill Giant").is_empty());
}

/// Rise of the Dark Realms returns Morcant and another Elf together, so Morcant's
/// trigger fires for both and each opponent blights twice.
#[test]
fn high_perfect_morcant_triggers_for_other_elves_entering_with_it() {
    use crate::support::game::plant_in_graveyard;

    let mut s = five_color_setup(&[
        "Rise of the Dark Realms",
        "High Perfect Morcant",
        "Heartstring Puller",
        "Hill Giant",
    ]);
    let victim = s.force_permanent_on_battlefield(1, "Hill Giant");
    plant_in_graveyard(&mut s, 0, "High Perfect Morcant");
    plant_in_graveyard(&mut s, 0, "Heartstring Puller");
    let rise = force_new_card_in_hand(&mut s, 0, "Rise of the Dark Realms");
    cast_card(&mut s, rise);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "High Perfect Morcant")
            .len(),
        1
    );
    assert_eq!(
        s.battlefield_permanents_named(0, "Heartstring Puller")
            .len(),
        1
    );
    assert_eq!(counters_of(&s, victim, CounterKind::MinusOneMinusOne), 2);
}

/// "[Subtype] card" means a card with that subtype: Dragon Fodder makes Goblin tokens but is
/// no Goblin card, so Mudbutton Cursetosser can only be cast by paying {2}.
#[test]
fn behold_ignores_a_card_that_only_makes_a_token_of_the_subtype() {
    let mut s = five_color_unfunded_setup(&["Mudbutton Cursetosser", "Dragon Fodder"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let cursetosser = force_new_card_in_hand(&mut s, 0, "Mudbutton Cursetosser");
    force_new_card_in_hand(&mut s, 0, "Dragon Fodder");
    s.set_player_mana_pool(0, "BBB");
    cast_card(&mut s, cursetosser);
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 3);
}

/// Retched Wretch's loss of abilities lasts indefinitely: after the cleanup step and a whole
/// new turn it still has no ability, so a death with a -1/-1 counter is final.
#[test]
fn retched_wretch_stays_without_abilities_across_turns() {
    use crate::support::game::set_counters;

    let mut s = five_color_setup(&["Retched Wretch"]);
    let wretch = s.force_permanent_on_battlefield(0, "Retched Wretch");
    set_counters(&mut s, wretch, CounterKind::MinusOneMinusOne, 2);
    s.pass_priority();
    resolve_everything(&mut s);
    let returned = s.battlefield_permanents_named(0, "Retched Wretch")[0];
    let turn = s.game().state.turn.turn_number;
    for _ in 0..200 {
        if s.game().state.turn.turn_number >= turn + 2 {
            break;
        }
        if s.action_space().kind == ActionSpaceKind::Priority {
            s.pass_priority();
        } else {
            s.step_action(0);
        }
    }
    assert!(
        s.game().state.turn.turn_number >= turn + 2,
        "two turn changes passed"
    );
    assert!(s.game().state.permanents[returned].is_some());
    set_counters(&mut s, returned, CounterKind::MinusOneMinusOne, 2);
    s.pass_priority();
    resolve_everything(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Retched Wretch")
        .is_empty());
}

/// Morcant's proliferate taps three Elves, lets the controller pick only the permanents they
/// want (including an opponent's), and adds one counter of each kind already there.
#[test]
fn high_perfect_morcant_proliferates_only_the_chosen_permanents() {
    use crate::support::{
        game::set_counters, inspect::offered_targets_with_aliases, play::resolve_top,
    };

    let mut s = five_color_unfunded_setup(&[
        "High Perfect Morcant",
        "Heartstring Puller",
        "Chitinous Graspling",
        "Hill Giant",
    ]);
    let morcant = s.force_permanent_on_battlefield(0, "High Perfect Morcant");
    let elves = [
        morcant,
        s.force_permanent_on_battlefield(0, "Heartstring Puller"),
        s.force_permanent_on_battlefield(0, "Chitinous Graspling"),
    ];
    let mine = s.force_permanent_on_battlefield(0, "Hill Giant");
    let theirs = s.force_permanent_on_battlefield(1, "Hill Giant");
    set_counters(&mut s, mine, CounterKind::PlusOnePlusOne, 1);
    set_counters(&mut s, theirs, CounterKind::PlusOnePlusOne, 1);
    set_counters(&mut s, theirs, CounterKind::Fire, 2);
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, morcant, 0);
    for _ in 0..4 {
        if s.action_space().kind != ActionSpaceKind::ChooseTarget {
            if s.game().state.stack_objects.is_empty() {
                s.step_action(0);
            } else {
                resolve_top(&mut s);
            }
        }
    }
    assert!(
        elves.iter().all(|&elf| tapped(&s, elf)),
        "three Elves tapped"
    );
    let offered = offered_targets_with_aliases(&s);
    assert!(
        offered.contains(&Target::Permanent(theirs)),
        "opponent's permanents are eligible"
    );
    assert!(s.choose_target(Target::Permanent(theirs)));
    choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    assert_eq!(counters_of(&s, theirs, CounterKind::PlusOnePlusOne), 2);
    assert_eq!(
        counters_of(&s, theirs, CounterKind::Fire),
        3,
        "each kind present gains one"
    );
    assert_eq!(counters_of(&s, theirs, CounterKind::Stun), 0);
    assert_eq!(
        counters_of(&s, mine, CounterKind::PlusOnePlusOne),
        1,
        "unchosen stays"
    );
}

/// Gristle Glutton draws only if a card was discarded (CR 608.2c): with an empty hand
/// "if you do" is false and nothing is drawn.
#[test]
fn gristle_glutton_draws_only_when_it_discarded_a_card() {
    use crate::support::game::clear_hand;
    use managym::state::zone::ZoneType;

    for hand in [1usize, 0] {
        let mut s = five_color_setup(&["Gristle Glutton", "Hill Giant", "Gray Ogre"]);
        let glutton = s.force_permanent_on_battlefield(0, "Gristle Glutton");
        clear_summoning_sickness(&mut s, glutton);
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        clear_hand(&mut s, 0);
        if hand == 1 {
            force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        }
        activate(&mut s, glutton, 0);
        let giant_card = card_of(&s, giant);
        select_card(&mut s, giant_card);
        resolve_everything(&mut s);
        assert_eq!(counters_of(&s, giant, CounterKind::MinusOneMinusOne), 1);
        // One discard then one draw leaves the hand size; none discarded draws nothing.
        assert_eq!(s.zone_size(0, ZoneType::Hand), hand);
        assert_eq!(s.zone_size(0, ZoneType::Graveyard), hand);
    }
}

/// Dose of Dawnglow blights only when it isn't *your* main phase: in combat it does.
#[test]
fn dose_of_dawnglow_blights_outside_your_own_main_phase() {
    use crate::support::game::plant_in_graveyard;
    use managym::flow::turn::StepKind;

    // Your main phase (no blight), your combat (blight 2), the opponent's main (blight 2).
    for (phase, expected) in [("main", 0), ("combat", 2), ("opponent", 2)] {
        let mut s = five_color_setup(&["Dose of Dawnglow", "Hill Giant", "Serra Angel"]);
        let giant = s.force_permanent_on_battlefield(0, "Serra Angel");
        let ogre = plant_in_graveyard(&mut s, 0, "Hill Giant");
        let dose = force_new_card_in_hand(&mut s, 0, "Dose of Dawnglow");
        match phase {
            "combat" => s.advance_to_step(StepKind::BeginningOfCombat),
            "opponent" => {
                s.advance_to_active_step(1, StepKind::Main);
                // Their priority first; we respond to nothing and hold ours after their pass.
                s.game_mut().scenario_refresh_priority().unwrap();
                s.pass_priority();
            }
            _ => {}
        }
        s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, dose);
        s.step_action(0); // the graveyard's only creature card
        spend_colorless(&mut s);
        resolve_everything(&mut s);
        let blighted = counters_of(&s, giant, CounterKind::MinusOneMinusOne)
            + crate::support::inspect::permanent_of(&s, ogre)
                .map_or(0, |id| counters_of(&s, id, CounterKind::MinusOneMinusOne));
        assert_eq!(blighted, expected, "{phase}");
    }
}

/// Changeling Wayfinder's search is a "may": declining neither searches nor shuffles.
#[test]
fn changeling_wayfinder_may_decline_its_search() {
    use crate::support::play::enter_and_settle;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Changeling Wayfinder", "Forest"]);
    let library = s.zone_size(0, ZoneType::Library);
    let hand = s.zone_size(0, ZoneType::Hand);
    enter_and_settle(&mut s, "Changeling Wayfinder");
    // `settle` takes the decline on the optional search.
    assert_eq!(s.zone_size(0, ZoneType::Library), library - 1);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand);
}

/// A Kindred Elf that isn't a creature is still an Elf you control: Morcant's Eyes
/// entering makes each opponent blight 1.
#[test]
fn high_perfect_morcant_triggers_for_a_noncreature_elf() {
    use crate::support::play::enter_and_settle;

    let mut s = five_color_setup(&["High Perfect Morcant", "Morcant's Eyes", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "High Perfect Morcant");
    let victim = s.force_permanent_on_battlefield(1, "Hill Giant");
    enter_and_settle(&mut s, "Morcant's Eyes");
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, victim, CounterKind::MinusOneMinusOne), 1);
}

/// Blight as a cost is not an effect (CR 614.16): Doubling Season doesn't double it.
#[test]
fn doubling_season_does_not_double_a_blight_cost() {
    let mut s = five_color_setup(&[
        "Doubling Season",
        "Cinder Strike",
        "Hill Giant",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Doubling Season");
    let victim = s.force_permanent_on_battlefield(1, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let strike = force_new_card_in_hand(&mut s, 0, "Cinder Strike");
    cast_card(&mut s, strike);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert!(s.choose_target(Target::Permanent(victim)));
    let ogre_card = card_of(&s, ogre);
    select_card(&mut s, ogre_card);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::MinusOneMinusOne), 1);
}

/// Vivid counts distinct colors among your permanents; colorless lands add none.
#[test]
fn luminollusk_and_shimmercreep_read_colors_among_permanents() {
    let mut s = five_color_unfunded_setup(&["Luminollusk", "Shimmercreep", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Hill Giant");
    let life = |s: &Scenario, p: usize| s.game().state.players[p].life;
    let (mine, theirs) = (life(&s, 0), life(&s, 1));
    // Green Luminollusk + red Hill Giant: two colors.
    crate::support::play::enter_and_settle(&mut s, "Luminollusk");
    assert_eq!(life(&s, 0), mine + 2);
    // Black Shimmercreep makes three.
    crate::support::play::enter_and_settle(&mut s, "Shimmercreep");
    assert_eq!(life(&s, 0), mine + 5);
    assert_eq!(life(&s, 1), theirs - 3);
}

/// A layer-5 color change updates both Squawkroaster's power and Rime Chill's price.
#[test]
fn squawkroaster_and_rime_chill_count_layered_colors() {
    let mut s = five_color_setup(&[
        "Squawkroaster",
        "Hill Giant",
        "Llanowar Elves",
        "Rime Chill",
        "Eaten by Piranhas",
    ]);
    let roaster = s.force_permanent_on_battlefield(0, "Squawkroaster");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    s.force_permanent_on_battlefield(1, "Llanowar Elves");
    let chill = force_new_card_in_hand(&mut s, 0, "Rime Chill");
    s.set_player_mana_pool(0, "UUUU");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(s.game().characteristics(roaster).power, 1);
    assert!(!can_cast(&s, chill));

    crate::support::play::cast(&mut s, "Eaten by Piranhas");
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);
    s.set_player_mana_pool(0, "UUUU");
    s.game_mut().scenario_refresh_priority().unwrap();
    // The blue Aura makes the Giant black, leaving Squawkroaster red.
    assert_eq!(s.game().characteristics(roaster).power, 3);
    assert!(can_cast(&s, chill));
}

/// Prismabasher's target cap is read on entry: two colors, two targets.
#[test]
fn prismabasher_targets_at_most_the_color_count() {
    let mut s = five_color_unfunded_setup(&["Prismabasher", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Hill Giant");
    s.force_permanent_on_battlefield(0, "Hill Giant");
    crate::support::play::enter_until_target(&mut s, "Prismabasher");
    let mut picked = 0;
    while s.action_space().kind == ActionSpaceKind::ChooseTarget {
        s.step_action(0);
        picked += 1;
        assert!(picked <= 3, "cap exceeded");
    }
    assert_eq!(picked, 2);
}

/// Wildvine Pummeler costs {1} less per color; with one color it is still {5}{G}.
#[test]
fn wildvine_pummeler_cost_drops_with_colors() {
    let mut s = five_color_unfunded_setup(&["Wildvine Pummeler", "Hill Giant", "Llanowar Elves"]);
    s.force_permanent_on_battlefield(0, "Hill Giant");
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let pummeler = force_new_card_in_hand(&mut s, 0, "Wildvine Pummeler");
    s.set_player_mana_pool(0, "GGGG");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, pummeler));
    s.set_player_mana_pool(0, "GGGGG");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, pummeler));
}

/// Shinestriker draws one card per color: green Hill-less setup has blue Shinestriker alone.
#[test]
fn shinestriker_draws_the_color_count() {
    use crate::support::play::enter_and_settle;
    use managym::state::zone::ZoneType;

    let mut s = five_color_unfunded_setup(&["Shinestriker", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Hill Giant");
    let hand = s.zone_size(0, ZoneType::Hand);
    enter_and_settle(&mut s, "Shinestriker");
    // Blue Shinestriker + red Hill Giant; the cast card left the hand via the helper.
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 2);
}

/// Kithkeeper makes one Kithkin per color among permanents, counting itself.
#[test]
fn kithkeeper_creates_a_token_per_color() {
    use crate::support::play::enter_and_settle;

    let mut s = five_color_unfunded_setup(&["Kithkeeper", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Hill Giant");
    enter_and_settle(&mut s, "Kithkeeper");
    resolve_everything(&mut s);
    crate::assert_creature_tokens(
        &s,
        "Kithkin",
        2,
        (1, 1),
        &[
            managym::state::mana::Color::Green,
            managym::state::mana::Color::White,
        ],
        &[],
    );
}

/// Kithkeeper's ability taps three untapped creatures as a cost; it pumps +3/+0 and grants flying.
#[test]
fn kithkeeper_taps_three_creatures_for_power_and_flying() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Kithkeeper", "Hill Giant", "Savannah Lions", "Gray Ogre"]);
    let keeper = s.force_permanent_on_battlefield(0, "Kithkeeper");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!crate::support::inspect::can_activate(&s, keeper));
    let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(crate::support::inspect::can_activate(&s, keeper));
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    for p in [keeper, giant, lions, ogre] {
        clear_summoning_sickness(&mut s, p);
    }
    let base = s.game().characteristics(keeper).power;
    activate(&mut s, keeper, 0);
    for p in [giant, lions, ogre] {
        let c = card_of(&s, p);
        select_card(&mut s, c);
    }
    resolve_everything(&mut s);
    assert_eq!(s.game().characteristics(keeper).power, base + 3);
    assert!(keywords(&s, keeper).has(Keyword::Flying));
    assert!(tapped(&s, giant) && tapped(&s, lions) && tapped(&s, ogre));
}

/// Rime Chill's discount reads the colors you control as it is cast.
#[test]
fn rime_chill_costs_less_per_color() {
    let mut s = five_color_unfunded_setup(&["Rime Chill", "Hill Giant", "Llanowar Elves"]);
    s.force_permanent_on_battlefield(0, "Hill Giant");
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let chill = force_new_card_in_hand(&mut s, 0, "Rime Chill");
    s.set_player_mana_pool(0, "UUUU");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, chill));
    s.set_player_mana_pool(0, "UUUUU");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, chill));
}

/// Squawkroaster's power-defining ability works in every zone, not just the battlefield.
#[test]
fn squawkroaster_power_applies_in_every_zone() {
    use managym::state::zone::ZoneType;

    let mut s = five_color_unfunded_setup(&["Squawkroaster", "Llanowar Elves", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    s.force_permanent_on_battlefield(0, "Hill Giant");
    let object = force_new_card_in_hand(&mut s, 0, "Squawkroaster");
    for zone in [
        ZoneType::Library,
        ZoneType::Hand,
        ZoneType::Graveyard,
        ZoneType::Exile,
    ] {
        s.game_mut().state.place_object(object, PlayerId(0), zone);
        assert_eq!(s.game().object_pt(object).0, 2, "{zone:?}");
    }
}

/// Prismatic Undercurrents' extra land play is cumulative: two copies allow three land plays.
#[test]
fn two_prismatic_undercurrents_allow_three_land_plays() {
    use crate::support::play::play_land;
    let mut s = five_color_unfunded_setup(&[
        "Prismatic Undercurrents",
        "Forest",
        "Island",
        "Mountain",
        "Plains",
    ]);
    s.force_permanent_on_battlefield(0, "Prismatic Undercurrents");
    s.force_permanent_on_battlefield(0, "Prismatic Undercurrents");
    for land in ["Forest", "Island", "Mountain"] {
        force_new_card_in_hand(&mut s, 0, land);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(
            has_action(&s, |a| matches!(a, Action::PlayLand { .. })),
            "land play available"
        );
        play_land(&mut s, land);
    }
    force_new_card_in_hand(&mut s, 0, "Plains");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!has_action(&s, |a| matches!(a, Action::PlayLand { .. })));
}

/// Colorless permanents add no color: a Squawkroaster beside a colorless artifact counts one.
#[test]
fn squawkroaster_ignores_colorless_permanents() {
    let mut s = five_color_unfunded_setup(&["Squawkroaster", "Sol Ring", "Steam Vents"]);
    let roaster = s.force_permanent_on_battlefield(0, "Squawkroaster");
    s.force_permanent_on_battlefield(0, "Sol Ring");
    // A land is colorless whatever mana it taps for (CR 105.2c).
    s.force_permanent_on_battlefield(0, "Steam Vents");
    assert_eq!(s.game().characteristics(roaster).power, 1);
}

/// Prismabasher caps its targets when it enters but reads X again on resolution (CR 608.2h).
#[test]
fn prismabasher_rereads_the_color_count_on_resolution() {
    let mut s = five_color_unfunded_setup(&["Prismabasher", "Hill Giant", "Savannah Lions"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    crate::support::play::enter_until_target(&mut s, "Prismabasher");
    assert!(s.choose_target(Target::Permanent(giant)));
    while s.action_space().kind == ActionSpaceKind::ChooseTarget {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    // A third color arrives while the trigger waits: X was 2, is now 3.
    s.force_permanent_on_battlefield(0, "Savannah Lions");
    resolve_everything(&mut s);
    assert_eq!(s.game().characteristics(giant).power, 3 + 3);
    assert_eq!(s.game().characteristics(giant).toughness, 3 + 3);
}

/// Rime Chill whose only target became illegal fizzles, so it draws nothing.
#[test]
fn rime_chill_with_every_target_illegal_draws_no_card() {
    use crate::support::game::move_card;
    use managym::state::zone::ZoneType;

    let mut s = five_color_unfunded_setup(&["Rime Chill", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    let chill = force_new_card_in_hand(&mut s, 0, "Rime Chill");
    s.set_player_mana_pool(0, "UUUUUUU");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, chill);
    assert!(s.choose_target(Target::Permanent(ogre)));
    while s.action_space().kind == ActionSpaceKind::ChooseTarget {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    let hand = s.zone_size(0, ZoneType::Hand);
    move_card(&mut s, ogre_card, ZoneType::Hand);
    resolve_everything(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand);
}

/// Explosive Prodigy deals X damage to the opposing creature: red Prodigy + green Elves + red Giant = 2.
#[test]
fn explosive_prodigy_deals_damage_equal_to_the_color_count() {
    use managym::state::zone::ZoneType;

    let mut s = five_color_unfunded_setup(&["Explosive Prodigy", "Llanowar Elves", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    crate::support::play::enter_until_target(&mut s, "Explosive Prodigy");
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);
    // Gray Ogre is 2/2: two damage (red + green) kills it.
    assert_eq!(s.zone_size(1, ZoneType::Graveyard), 1);
}

/// Glister Bairn's beginning-of-combat trigger pumps another creature by the color count.
#[test]
fn glister_bairn_pumps_another_creature_at_beginning_of_combat() {
    use managym::flow::turn::StepKind;

    let mut s = five_color_unfunded_setup(&["Glister Bairn", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Glister Bairn");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    s.advance_to_step(StepKind::BeginningOfCombat);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(giant)));
    }
    resolve_everything(&mut s);
    // Hybrid {G/U} Bairn is green and blue; with red Hill Giant X = 3.
    let colors = 3;
    assert_eq!(s.game().characteristics(giant).power, 3 + colors);
    assert_eq!(s.game().characteristics(giant).toughness, 3 + colors);
}

/// Prismatic Undercurrents fetches up to X basics (X = colors among permanents) and
/// gives its controller a second land play.
#[test]
fn prismatic_undercurrents_searches_for_color_count_basics_and_grants_a_land_play() {
    use crate::support::{
        game::{move_to_hand, pin_top},
        inspect::{hand, has_action, offered_cards},
        play::play_land,
    };
    let mut s =
        five_color_unfunded_setup(&["Prismatic Undercurrents", "Hill Giant", "Llanowar Elves"]);
    s.force_permanent_on_battlefield(0, "Hill Giant");
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let pinned = pin_top(
        &mut s,
        &["Prismatic Undercurrents", "Forest", "Forest", "Forest"],
    );
    let before = hand(&s, 0).len();
    let spell = pinned[0];
    crate::support::game::move_card(&mut s, spell, managym::state::zone::ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..4 {
        if offered_cards(&s).is_empty() {
            s.pass_priority();
        }
    }
    for _ in 0..4 {
        match offered_cards(&s).first().copied() {
            Some(c) => select_card(&mut s, c),
            None => break,
        }
    }
    resolve_everything(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 2);
    play_land(&mut s, "Forest");
    move_to_hand(&mut s, "Forest");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        has_action(&s, |a| matches!(a, Action::PlayLand { .. })),
        "second land play"
    );
}

/// Bitterbloom Bearer: each of its controller's upkeeps costs 1 life and makes a 1/1 flying Faerie.
#[test]
fn bitterbloom_bearer_pays_life_for_a_flying_faerie_each_upkeep() {
    let mut s = five_color_unfunded_setup(&["Bitterbloom Bearer"]);
    s.force_permanent_on_battlefield(0, "Bitterbloom Bearer");
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.assert_life(0, 19);
    let faeries = s.battlefield_permanents_named(0, "Faerie Token");
    assert_eq!(faeries.len(), 1);
    let c = s.game().characteristics(faeries[0]);
    assert_eq!((c.power, c.toughness), (1, 1));
    assert!(c.keywords.has(managym::state::card::Keyword::Flying));
}

/// Thoughtweft Lieutenant triggers for itself and other Kithkin you control, not other creatures.
#[test]
fn thoughtweft_lieutenant_pumps_when_a_kithkin_enters() {
    let mut s = five_color_unfunded_setup(&[
        "Thoughtweft Lieutenant",
        "Kinsbaile Aspirant",
        "Savannah Lions",
    ]);
    let size = |s: &Scenario, id| {
        let c = s.game().characteristics(id);
        (
            c.power,
            c.toughness,
            c.keywords.has(managym::state::card::Keyword::Trample),
        )
    };
    crate::support::play::enter_and_settle(&mut s, "Thoughtweft Lieutenant");
    let lt = s.battlefield_permanents_named(0, "Thoughtweft Lieutenant")[0];
    assert_eq!(size(&s, lt), (3, 3, true));
    crate::support::play::enter_and_settle(&mut s, "Savannah Lions");
    assert_eq!(size(&s, lt), (3, 3, true), "Lions is not a Kithkin");
    crate::support::play::enter_and_settle(&mut s, "Kinsbaile Aspirant");
    let asp = s.battlefield_permanents_named(0, "Kinsbaile Aspirant")[0];
    let both = [size(&s, lt), size(&s, asp)];
    assert!(
        both.iter().any(|&(_, _, t)| t),
        "a target got trample: {both:?}"
    );
}

fn first_main_with(names: &[&str], on_battlefield: &[&str]) -> (Scenario, Vec<PermanentId>) {
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(names);
    let ids = on_battlefield
        .iter()
        .map(|n| s.force_permanent_on_battlefield(1, n))
        .collect();
    s.advance_to_active_step(1, StepKind::Main);
    (s, ids)
}

/// Take the optional blight prompt: blight `target`, or decline.
fn answer_blight(s: &mut Scenario, target: Option<PermanentId>) {
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    match target {
        Some(creature) => {
            let card = card_of(s, creature);
            select_card(s, card);
        }
        None => choose(s, |a| matches!(a, Action::Decline { .. })),
    }
}

/// Cast `name` for player 0 and pass priority until its entry trigger asks
/// about blight.
fn cast_until_blight_prompt(s: &mut Scenario, name: &str) {
    let card = force_new_card_in_hand(s, 0, name);
    cast_card(s, card);
    spend_colorless(s);
    pass_until(s, ActionSpaceKind::LookAndSelect);
}

fn battlefield_count(s: &Scenario, player: usize, name: &str) -> usize {
    s.battlefield_permanents_named(player, name).len()
}

/// Gutsplitter Gang's first-main trigger: blight 2 spares the life, declining
/// costs 3.
#[test]
fn gutsplitter_gang_blights_two_or_loses_three_life() {
    for blight in [false, true] {
        let (mut s, ids) = first_main_with(&["Gutsplitter Gang"], &["Gutsplitter Gang"]);
        let gang = ids[0];
        s.pass_priority();
        s.pass_priority();
        answer_blight(&mut s, blight.then_some(gang));
        resolve_everything(&mut s);
        assert_eq!(
            counters_of(&s, gang, CounterKind::MinusOneMinusOne),
            if blight { 2 } else { 0 }
        );
        s.assert_life(1, if blight { 20 } else { 17 });
    }
}

/// Scuzzback Scrounger makes a Treasure only if its controller blights 1.
#[test]
fn scuzzback_scrounger_blights_for_a_treasure() {
    for blight in [false, true] {
        let (mut s, ids) = first_main_with(&["Scuzzback Scrounger"], &["Scuzzback Scrounger"]);
        s.pass_priority();
        s.pass_priority();
        answer_blight(&mut s, blight.then_some(ids[0]));
        resolve_everything(&mut s);
        assert_eq!(
            battlefield_count(&s, 1, "Treasure Token"),
            usize::from(blight)
        );
        assert_eq!(
            counters_of(&s, ids[0], CounterKind::MinusOneMinusOne),
            i32::from(blight)
        );
    }
}

/// Dream Seizer's entry blight makes each opponent discard.
#[test]
fn dream_seizer_blights_to_make_the_opponent_discard() {
    use managym::state::zone::ZoneType;
    for blight in [false, true] {
        let mut s = five_color_setup(&["Dream Seizer", "Hill Giant"]);
        force_new_card_in_hand(&mut s, 1, "Hill Giant");
        cast_until_blight_prompt(&mut s, "Dream Seizer");
        let seizer = s.battlefield_permanents_named(0, "Dream Seizer")[0];
        answer_blight(&mut s, blight.then_some(seizer));
        resolve_everything(&mut s);
        assert_eq!(
            counters_of(&s, seizer, CounterKind::MinusOneMinusOne),
            i32::from(blight)
        );
        s.assert_zone_size(1, ZoneType::Hand, usize::from(!blight));
    }
}

/// Blighted Blackthorn: blight 2 on entry draws a card and costs 1 life.
#[test]
fn blighted_blackthorn_blights_two_to_draw_and_lose_one() {
    use managym::state::zone::ZoneType;
    for blight in [false, true] {
        let mut s = five_color_setup(&["Blighted Blackthorn"]);
        let before = s.zone_size(0, ZoneType::Hand);
        cast_until_blight_prompt(&mut s, "Blighted Blackthorn");
        let thorn = s.battlefield_permanents_named(0, "Blighted Blackthorn")[0];
        answer_blight(&mut s, blight.then_some(thorn));
        resolve_everything(&mut s);
        assert_eq!(
            counters_of(&s, thorn, CounterKind::MinusOneMinusOne),
            if blight { 2 } else { 0 }
        );
        s.assert_life(0, if blight { 19 } else { 20 });
        // Casting spent the card from hand; blight draws one back.
        assert_eq!(s.zone_size(0, ZoneType::Hand), before + usize::from(blight));
    }
}

/// Boggart Mischief: blight 1 on entry makes two Goblin tokens.
#[test]
fn boggart_mischief_blights_for_two_goblins() {
    for blight in [false, true] {
        let mut s = five_color_setup(&["Boggart Mischief", "Hill Giant"]);
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        cast_until_blight_prompt(&mut s, "Boggart Mischief");
        answer_blight(&mut s, blight.then_some(giant));
        resolve_everything(&mut s);
        assert_eq!(
            battlefield_count(&s, 0, "Goblin Token"),
            if blight { 2 } else { 0 }
        );
        assert_eq!(
            counters_of(&s, giant, CounterKind::MinusOneMinusOne),
            i32::from(blight)
        );
    }
}

/// Feisty Spikeling has first strike only during its controller's turn.
#[test]
fn feisty_spikeling_has_first_strike_only_on_its_controllers_turn() {
    use managym::state::{card::Keyword, zone::ZoneType};
    let _ = ZoneType::Hand;
    let mut s = five_color_setup(&["Feisty Spikeling"]);
    let id = s.force_permanent_on_battlefield(0, "Feisty Spikeling");
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    assert!(s
        .game()
        .characteristics(id)
        .keywords
        .has(Keyword::FirstStrike));
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    assert!(!s
        .game()
        .characteristics(id)
        .keywords
        .has(Keyword::FirstStrike));
}

/// Flash creatures can be cast on the opponent's turn.
#[test]
fn mischievous_sneakling_and_dawns_light_archer_have_flash() {
    for name in ["Mischievous Sneakling", "Dawn's Light Archer"] {
        let mut s = five_color_setup(&[name]);
        s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
        s.pass_priority();
        assert_eq!(s.active_player(), 1);
        let card = force_new_card_in_hand(&mut s, 0, name);
        s.set_player_mana_pool(0, "UUGGG");
        assert!(
            castable(&mut s, card),
            "{name} is castable on the opponent's turn"
        );
    }
}

/// Wild Unraveling counters a spell, paying either {1} or a blight 2.
#[test]
fn wild_unraveling_counters_a_spell_paying_blight_or_mana() {
    use managym::state::zone::ZoneType;
    for blight in [false, true] {
        let mut s = five_color_setup(&["Wild Unraveling", "Gray Ogre", "Hill Giant"]);
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        cast_card(&mut s, ogre);
        spend_colorless(&mut s);
        let unraveling = force_new_card_in_hand(&mut s, 0, "Wild Unraveling");
        cast_card(&mut s, unraveling);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
        let wanted = if blight { "Blight 2" } else { "Pay {1}" };
        let labels = offer_labels(&s);
        let index = labels.iter().position(|l| l == wanted).expect(wanted);
        s.step_action(index);
        assert!(s.choose_target(Target::StackSpell(
            crate::support::inspect::stack_spell_card(&s, "Gray Ogre")
        )));
        if blight {
            let giant_card = card_of(&s, giant);
            select_card(&mut s, giant_card);
        }
        spend_colorless(&mut s);
        resolve_everything(&mut s);
        assert_eq!(
            counters_of(&s, giant, CounterKind::MinusOneMinusOne),
            if blight { 2 } else { 0 }
        );
        s.assert_zone_size(0, ZoneType::Graveyard, 2);
        assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    }
}

/// Mudbutton Cursetosser can't behold itself from hand: alone in hand it costs full {2}{B}.
#[test]
fn mudbutton_cursetosser_cannot_behold_itself_from_hand() {
    let mut s = five_color_unfunded_setup(&["Mudbutton Cursetosser"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let card = force_new_card_in_hand(&mut s, 0, "Mudbutton Cursetosser");
    s.set_player_mana_pool(0, "BBB");
    cast_card(&mut s, card);
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).spent.total(), 3);
}

/// Persist on a token: it dies, ceases to exist, and nothing returns.
#[test]
fn rhys_persist_on_a_token_returns_nothing() {
    let mut s = five_color_setup(&["Rhys, the Evermore", "Dragon Fodder", "Lightning Bolt"]);
    let fodder = force_new_card_in_hand(&mut s, 0, "Dragon Fodder");
    cast_card(&mut s, fodder);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let token = s.battlefield_permanents_named(0, "Goblin Token")[0];
    let rhys = force_new_card_in_hand(&mut s, 0, "Rhys, the Evermore");
    cast_card(&mut s, rhys);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let kill = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, kill);
    assert!(s.choose_target(Target::Permanent(token)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Goblin Token"), 1);
}

/// Blight chooses a creature on resolution, not a target, so hexproof can't stop
/// the controller from blighting their own creature.
#[test]
fn blight_can_choose_a_hexproof_creature() {
    use managym::state::card::Keyword;

    let mut s = five_color_setup(&["Burning Curiosity", "Blossoming Defense", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let defense = force_new_card_in_hand(&mut s, 0, "Blossoming Defense");
    cast_card(&mut s, defense);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(ogre)));
    }
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(s
        .game()
        .characteristics(ogre)
        .keywords
        .has(Keyword::Hexproof));

    let spell = force_new_card_in_hand(&mut s, 0, "Burning Curiosity");
    cast_card(&mut s, spell);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    let ogre_card = card_of(&s, ogre);
    select_card(&mut s, ogre_card);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::MinusOneMinusOne), 1);
}

/// With no creature to blight, the optional blight is never offered and the
/// spell still resolves without the bonus (CR 701.68b).
#[test]
fn optional_blight_is_not_offered_without_a_creature() {
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Burning Curiosity"]);
    let before = s.zone_size(0, ZoneType::Exile);
    let spell = force_new_card_in_hand(&mut s, 0, "Burning Curiosity");
    cast_card(&mut s, spell);
    assert!(!crate::support::inspect::has_action(&s, |a| {
        matches!(a, Action::PayCost { .. })
    }));
    settle(&mut s);
    resolve_everything(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Exile), before + 2);
}

/// Rhys's {W},{T} ability removes counters from a creature you control.
#[test]
fn rhys_removes_all_counters_from_a_permanent() {
    use crate::support::game::set_counters;

    let mut s = five_color_setup(&["Rhys, the Evermore", "Hill Giant"]);
    let rhys = s.force_permanent_on_battlefield(0, "Rhys, the Evermore");
    clear_summoning_sickness(&mut s, rhys);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 2);
    set_counters(&mut s, giant, CounterKind::Fire, 1);
    s.set_player_mana_pool(0, "W");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, rhys, 0);
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, giant, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(counters_of(&s, giant, CounterKind::Fire), 0);
    assert!(tapped(&s, rhys));
}

/// Persist returns the card under its owner's control (CR 702.79a), even when
/// an opponent controlled it as it died.
#[test]
fn persist_returns_a_stolen_creature_to_its_owner() {
    let mut s = five_color_setup(&[
        "Rhys, the Evermore",
        "Act of Treason",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let treason = force_new_card_in_hand(&mut s, 0, "Act of Treason");
    cast_card(&mut s, treason);
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Hill Giant"), 1);
    let rhys = force_new_card_in_hand(&mut s, 0, "Rhys, the Evermore");
    cast_card(&mut s, rhys);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Hill Giant"), 0);
    assert_eq!(
        battlefield_count(&s, 1, "Hill Giant"),
        1,
        "owner gets it back"
    );
}

/// A Clone of a creature that was granted persist copies only printed
/// characteristics, so the copy has no persist.
#[test]
fn a_clone_does_not_copy_a_granted_persist() {
    use crate::support::play::cast_clone_as;

    let mut s = five_color_setup(&[
        "Rhys, the Evermore",
        "Clone",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let rhys = force_new_card_in_hand(&mut s, 0, "Rhys, the Evermore");
    cast_card(&mut s, rhys);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let copy = cast_clone_as(&mut s, giant);
    let copy = crate::support::inspect::permanent_of(&s, copy).unwrap();
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(copy)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(
        battlefield_count(&s, 0, "Hill Giant"),
        1,
        "only the original"
    );
    assert_eq!(s.game().state.permanents[giant].is_some(), true);
}

/// Morcant's proliferate may choose no permanents at all.
#[test]
fn high_perfect_morcant_proliferate_may_choose_nothing() {
    use crate::support::{game::set_counters, play::resolve_top};

    let mut s = five_color_unfunded_setup(&[
        "High Perfect Morcant",
        "Heartstring Puller",
        "Chitinous Graspling",
        "Hill Giant",
    ]);
    let morcant = s.force_permanent_on_battlefield(0, "High Perfect Morcant");
    s.force_permanent_on_battlefield(0, "Heartstring Puller");
    s.force_permanent_on_battlefield(0, "Chitinous Graspling");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 1);
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, morcant, 0);
    for _ in 0..4 {
        if s.action_space().kind != ActionSpaceKind::ChooseTarget {
            if s.game().state.stack_objects.is_empty() {
                s.step_action(0);
            } else {
                resolve_top(&mut s);
            }
        }
    }
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, giant, CounterKind::PlusOnePlusOne), 1);
}

/// Evershrike's Gift returns from the graveyard to its owner's hand by blighting two.
#[test]
fn evershrikes_gift_graveyard_ability_returns_it_to_hand_and_blights() {
    use crate::support::{game::plant_in_graveyard, play::activate_card};
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Evershrike's Gift", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let gift = plant_in_graveyard(&mut s, 0, "Evershrike's Gift");
    let hand = s.zone_size(0, ZoneType::Hand);
    s.set_player_mana_pool(0, "1W");
    activate_card(&mut s, gift, 0);
    let giant_card = card_of(&s, giant);
    select_card(&mut s, giant_card);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, giant, CounterKind::MinusOneMinusOne), 2);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 0);
}

/// Firdoch Core's base 4/4 and Minsc's base X/X are both layer 7b, so the later one wins.
#[test]
fn firdoch_core_and_minsc_base_stats_apply_in_timestamp_order() {
    for minsc_last in [true, false] {
        let mut s = five_color_unfunded_setup(&["Firdoch Core", "Minsc, Beloved Ranger"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let core = s.force_permanent_on_battlefield(0, "Firdoch Core");
        let minsc = s.force_permanent_on_battlefield(0, "Minsc, Beloved Ranger");
        clear_summoning_sickness(&mut s, minsc);
        let animate = |s: &mut Scenario| {
            s.set_player_mana_pool(0, "4");
            activate(s, core, 1);
            spend_colorless(s);
            resolve_everything(s);
        };
        let shrink = |s: &mut Scenario| {
            s.set_player_mana_pool(0, "2");
            activate(s, minsc, 0);
            choose_mode(s, 2);
            assert!(s.choose_target(Target::Permanent(core)));
            spend_colorless(s);
            resolve_everything(s);
        };
        if minsc_last {
            animate(&mut s);
            shrink(&mut s);
        } else {
            // Minsc can only target a creature, so animate first, then re-animate last.
            animate(&mut s);
            shrink(&mut s);
            animate(&mut s);
        }
        let c = s.game().characteristics(core);
        assert_eq!(c.pt(), if minsc_last { (2, 2) } else { (4, 4) });
    }
}

/// Doubling Season doubles counters a spell's effect puts onto a permanent its
/// controller controls (Blight Rot's four become eight), unlike a blight cost,
/// which it leaves alone.
#[test]
fn doubling_season_doubles_counters_from_an_effect() {
    let mut s = five_color_setup(&["Doubling Season", "Blight Rot", "Gigantosaurus"]);
    s.force_permanent_on_battlefield(0, "Doubling Season");
    let dino = s.force_permanent_on_battlefield(0, "Gigantosaurus");
    let rot = force_new_card_in_hand(&mut s, 0, "Blight Rot");
    cast_card(&mut s, rot);
    assert!(s.choose_target(Target::Permanent(dino)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(
        counters_of(&s, dino, CounterKind::MinusOneMinusOne),
        8,
        "Doubling Season doubles Blight Rot's 4 counters on player 0's creature to 8"
    );
}

/// Cast `name` from hand, answering the evoke offer with `evoke`, then spend
/// the colored mana in `colors` (one per pip, "W" for `{W}`) and generic mana
/// as colorless.
fn cast_incarnation(s: &mut Scenario, name: &str, evoke: bool, colors: &str) {
    let card = force_new_card_in_hand(s, 0, name);
    cast_card(s, card);
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    choose(s, |a| {
        if evoke {
            matches!(a, Action::PayCost { .. })
        } else {
            matches!(a, Action::Decline { .. })
        }
    });
    for color in colors.chars() {
        let label = format!("Spend {{{color}}}");
        crate::support::play::spend_named(s, |l| l.starts_with(&label));
    }
    spend_colorless(s);
}

/// CR 702.74a: an evoked Incarnation enters, triggers its colored abilities
/// from the mana spent on the evoke cost, and is sacrificed.
#[test]
fn catharsis_evoked_with_white_makes_kithkin_then_is_sacrificed() {
    let mut s = five_color_setup(&["Catharsis"]);
    cast_incarnation(&mut s, "Catharsis", true, "WW");
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Kithkin Token").len(), 2);
    assert!(s.battlefield_permanents_named(0, "Catharsis").is_empty());
}

/// CR 707.10, 702.74a: a copy of an evoked spell is evoked too, so the token
/// copy is sacrificed on entry; it was never cast, so no mana was spent on it
/// and neither colored trigger fires.
#[test]
fn a_copy_of_an_evoked_incarnation_is_sacrificed_without_colored_triggers() {
    use crate::support::game::{put_onto_battlefield, set_counters};
    let mut s = five_color_setup(&["Jackal, Genius Geneticist", "Catharsis"]);
    let jackal = put_onto_battlefield(&mut s, 0, "Jackal, Genius Geneticist");
    // Catharsis has mana value 6; Jackal copies creature spells of its power.
    set_counters(&mut s, jackal, CounterKind::PlusOnePlusOne, 5);
    cast_incarnation(&mut s, "Catharsis", true, "WW");
    resolve_everything(&mut s);
    assert!(
        s.battlefield_permanents_named(0, "Catharsis").is_empty(),
        "both copies sacrificed"
    );
    assert_eq!(
        s.battlefield_permanents_named(0, "Kithkin Token").len(),
        2,
        "only the cast spell's {{W}}{{W}} trigger fired; the copy spent no mana"
    );
}

/// Evoke is an alternative cost, so the spell keeps its printed mana value
/// (CR 118.9c) while only the two evoke pips are paid.
#[test]
fn evoked_catharsis_spends_only_the_evoke_cost() {
    let mut s = five_color_setup(&["Catharsis"]);
    let pool_before = s.game().state.players[0].mana_pool.total();
    cast_incarnation(&mut s, "Catharsis", true, "RR");
    assert_eq!(pool_before - s.game().state.players[0].mana_pool.total(), 2);
}

/// CR 702.74a: a creature spell cast from exile through Reckless Impulse's
/// play permission can still be evoked ({W}{W} is all that is affordable).
#[test]
fn catharsis_cast_from_exile_can_be_evoked() {
    use crate::support::{
        game::pin_top,
        inspect::{now, top_spell, zone_of},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Reckless Impulse", "Catharsis"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let catharsis = pin_top(&mut s, &["Catharsis"])[0];
    s.set_player_mana_pool(0, "1R");
    let impulse = force_new_card_in_hand(&mut s, 0, "Reckless Impulse");
    cast_card(&mut s, impulse);
    settle(&mut s);
    assert_eq!(zone_of(&s, catharsis), Some(ZoneType::Exile));
    let catharsis = now(&s, catharsis);
    s.set_player_mana_pool(0, "WW");
    cast_card(&mut s, catharsis);
    assert_eq!(top_spell(&s).cast_from, Some(ZoneType::Exile));
    assert!(s.game().state.players[0].mana_pool.total() == 0);
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Kithkin Token").len(), 2);
    assert!(s.battlefield_permanents_named(0, "Catharsis").is_empty());
}

/// CR 118.9a: an alternative cost can't combine with another alternative cost,
/// so a Catharsis cast free through Omniscience is never offered evoke and
/// stays on the battlefield.
#[test]
fn omniscience_free_cast_declines_evoke() {
    let mut s = five_color_unfunded_setup(&["Omniscience", "Catharsis"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Omniscience");
    s.set_player_mana_pool(0, "");
    let catharsis = force_new_card_in_hand(&mut s, 0, "Catharsis");
    cast_card(&mut s, catharsis);
    assert_ne!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Catharsis").len(), 1);
    assert!(s
        .battlefield_permanents_named(0, "Kithkin Token")
        .is_empty());
}

/// CR 603.4: the white trigger needs {W}{W} among the mana spent; a hybrid
/// cost paid with red and white produces neither.
#[test]
fn catharsis_cast_normally_triggers_only_the_colors_spent() {
    let mut s = five_color_setup(&["Catharsis"]);
    cast_incarnation(&mut s, "Catharsis", false, "WWRR");
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Catharsis").len(), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Kithkin Token").len(), 2);
}

#[test]
fn catharsis_with_mixed_hybrid_payment_triggers_nothing_and_stays() {
    let mut s = five_color_setup(&["Catharsis"]);
    cast_incarnation(&mut s, "Catharsis", false, "WR");
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Catharsis").len(), 1);
    assert!(s
        .battlefield_permanents_named(0, "Kithkin Token")
        .is_empty());
}

/// Vibrance paid with {G}{G} searches and gains life; evoked, it leaves.
#[test]
fn vibrance_evoked_with_green_gains_two_life_and_leaves() {
    let mut s = five_color_setup(&["Vibrance"]);
    let life = s.game().state.players[0].life;
    cast_incarnation(&mut s, "Vibrance", true, "GG");
    resolve_everything(&mut s);
    assert!(s.battlefield_permanents_named(0, "Vibrance").is_empty());
    assert_eq!(s.game().state.players[0].life, life + 2);
}

/// Cast a Champion by exiling `exiled` from hand, paying `pool`.
fn cast_champion(
    s: &mut Scenario,
    name: &str,
    exiled: managym::state::game_object::ObjectId,
    pool: &str,
) {
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let champion = force_new_card_in_hand(s, 0, name);
    s.set_player_mana_pool(0, pool);
    cast_card(s, champion);
    select_card(s, exiled);
    spend_colorless(s);
    settle(s);
}

/// CR 607.2a: the card exiled to cast Champion of the Clachan comes back
/// to its owner's hand when the Champion leaves the battlefield.
#[test]
fn champion_of_the_clachan_exiles_a_kithkin_from_hand_and_returns_it_on_leaving() {
    use crate::support::inspect::{now, zone_of};
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Champion of the Clachan", "Kinsbaile Aspirant"]);
    let aspirant = force_new_card_in_hand(&mut s, 0, "Kinsbaile Aspirant");
    cast_champion(&mut s, "Champion of the Clachan", aspirant, "WWWW");
    assert_eq!(
        s.battlefield_permanents_named(0, "Champion of the Clachan")
            .len(),
        1
    );
    assert_eq!(zone_of(&s, aspirant), Some(ZoneType::Exile));
    assert_eq!(s.game().state.exile_links.len(), 1);
    let champion = s.battlefield_permanents_named(0, "Champion of the Clachan")[0];
    let champion = s.game().state.permanents[champion].as_ref().unwrap().object;
    crate::support::play::move_and_settle(&mut s, champion, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, aspirant), Some(ZoneType::Hand));
    let _ = now;
}

/// CR 701.4 + 607.2a: beholding a Kithkin on the battlefield exiles that
/// permanent for Champion of the Clachan; it returns when the Champion leaves.
#[test]
fn champion_of_the_clachan_exiles_a_battlefield_kithkin_and_returns_it() {
    use crate::support::inspect::zone_of;
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Champion of the Clachan", "Kinsbaile Aspirant"]);
    let aspirant = s.force_permanent_on_battlefield(0, "Kinsbaile Aspirant");
    let aspirant_card = s.game().state.permanents[aspirant].as_ref().unwrap().object;
    cast_champion(&mut s, "Champion of the Clachan", aspirant_card, "WWWW");
    assert!(s.game().state.permanents[aspirant].is_none());
    assert_eq!(zone_of(&s, aspirant_card), Some(ZoneType::Exile));
    let champion = s.battlefield_permanents_named(0, "Champion of the Clachan")[0];
    let champion = s.game().state.permanents[champion].as_ref().unwrap().object;
    crate::support::play::move_and_settle(&mut s, champion, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, aspirant_card), Some(ZoneType::Hand));
}

/// CR 111.7 + 607.2a: a beheld Kithkin token ceases to exist in exile, so
/// nothing returns when the Champion leaves.
#[test]
fn champion_of_the_clachan_exiling_a_token_returns_nothing() {
    use crate::support::inspect::zone_of;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Catharsis", "Champion of the Clachan"]);
    cast_incarnation(&mut s, "Catharsis", true, "WW");
    resolve_everything(&mut s);
    let tokens = s.battlefield_permanents_named(0, "Kithkin Token");
    assert_eq!(tokens.len(), 2);
    let token = tokens[0];
    let token_obj = s.game().state.permanents[token].as_ref().unwrap().object;
    cast_champion(&mut s, "Champion of the Clachan", token_obj, "WWWW");
    assert!(s.game().state.permanents[token].is_none());
    assert_eq!(s.battlefield_permanents_named(0, "Kithkin Token").len(), 1);
    let champion = s.battlefield_permanents_named(0, "Champion of the Clachan")[0];
    let champion = s.game().state.permanents[champion].as_ref().unwrap().object;
    crate::support::play::move_and_settle(&mut s, champion, ZoneType::Graveyard);
    assert_ne!(zone_of(&s, token_obj), Some(ZoneType::Hand));
    assert_eq!(s.battlefield_permanents_named(0, "Kithkin Token").len(), 1);
}

/// CR 707.2 + 607.2a: a Clone of Champion of the Clachan is a new object that
/// exiled nothing, so it leaving returns nothing; only the original does.
#[test]
fn a_clone_of_champion_of_the_clachan_has_no_linked_exiled_card() {
    use crate::support::{
        inspect::zone_of,
        play::{cast_clone_as, move_and_settle},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Champion of the Clachan", "Kinsbaile Aspirant", "Clone"]);
    let aspirant = force_new_card_in_hand(&mut s, 0, "Kinsbaile Aspirant");
    cast_champion(&mut s, "Champion of the Clachan", aspirant, "WWWW");
    let champion = s.battlefield_permanents_named(0, "Champion of the Clachan")[0];
    s.set_player_mana_pool(0, "UUUU");
    let copy = cast_clone_as(&mut s, champion);
    let copy_card = s.game().state.permanents
        [crate::support::inspect::permanent_of(&s, copy).unwrap()]
    .as_ref()
    .unwrap()
    .object;
    move_and_settle(&mut s, copy_card, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, aspirant), Some(ZoneType::Exile));
    let original = s.game().state.permanents[champion].as_ref().unwrap().object;
    move_and_settle(&mut s, original, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, aspirant), Some(ZoneType::Hand));
}

/// CR 400.7 + 607.2a: a Champion that is flickered returns its exiled card
/// when it leaves, and the Champion that comes back is a new object whose
/// later departure returns nothing.
#[test]
fn a_flickered_champion_of_the_clachan_has_no_linked_exiled_card() {
    use crate::support::{inspect::zone_of, play::move_and_settle};
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Champion of the Clachan", "Kinsbaile Aspirant"]);
    let aspirant = force_new_card_in_hand(&mut s, 0, "Kinsbaile Aspirant");
    cast_champion(&mut s, "Champion of the Clachan", aspirant, "WWWW");
    let champion = s.battlefield_permanents_named(0, "Champion of the Clachan")[0];
    let card = s.game().state.permanents[champion].as_ref().unwrap().object;
    move_and_settle(&mut s, card, ZoneType::Exile);
    assert_eq!(zone_of(&s, aspirant), Some(ZoneType::Hand));
    let returned = crate::support::inspect::now(&s, card);
    move_and_settle(&mut s, returned, ZoneType::Battlefield);
    let again = s.battlefield_permanents_named(0, "Champion of the Clachan")[0];
    let again_card = s.game().state.permanents[again].as_ref().unwrap().object;
    assert!(s.game().state.exile_links.is_empty());
    move_and_settle(&mut s, again_card, ZoneType::Graveyard);
    assert_eq!(zone_of(&s, aspirant), Some(ZoneType::Hand));
}

/// A countered Champion never links its exiled card (CR 400.7d): it stays exiled.
#[test]
fn champion_of_the_clachan_countered_leaves_the_beheld_card_exiled() {
    use crate::support::inspect::zone_of;
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Champion of the Clachan", "Kinsbaile Aspirant"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let aspirant = force_new_card_in_hand(&mut s, 0, "Kinsbaile Aspirant");
    let champion = force_new_card_in_hand(&mut s, 0, "Champion of the Clachan");
    s.set_player_mana_pool(0, "WWWW");
    cast_card(&mut s, champion);
    select_card(&mut s, aspirant);
    spend_colorless(&mut s);
    assert_eq!(zone_of(&s, aspirant), Some(ZoneType::Exile));
    // Counter the spell by removing it from the stack.
    let spell = s.game().state.stack_objects.len();
    assert_eq!(spell, 1);
    crate::support::game::move_card(&mut s, champion, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(zone_of(&s, aspirant), Some(ZoneType::Exile));
    assert!(s.game().state.exile_links.is_empty());
}

/// Champion of the Path: another Elemental entering deals damage equal to
/// its power to each opponent.
#[test]
fn champion_of_the_path_deals_the_entering_elementals_power() {
    use crate::support::play::enter_and_settle;
    let mut s = five_color_unfunded_setup(&["Champion of the Path", "Changeling Wayfinder"]);
    s.force_permanent_on_battlefield(0, "Champion of the Path");
    let before = s.game().state.players[1].life;
    let wayfinder = enter_and_settle(&mut s, "Changeling Wayfinder");
    let power = s
        .game()
        .characteristics(s.game().state.permanent_of(wayfinder).unwrap())
        .power;
    assert!(power > 0);
    assert_eq!(s.game().state.players[1].life, before - power);
}

/// The entering Elemental is the damage source (CR 120.3): a lifelink Elemental
/// gains its controller life, and a noncreature Elemental deals 0.
#[test]
fn champion_of_the_path_damage_comes_from_the_entering_elemental() {
    use crate::support::play::enter_and_settle;
    let mut s = five_color_unfunded_setup(&["Champion of the Path", "Prideful Feastling"]);
    s.force_permanent_on_battlefield(0, "Champion of the Path");
    let (mine, theirs) = (
        s.game().state.players[0].life,
        s.game().state.players[1].life,
    );
    enter_and_settle(&mut s, "Prideful Feastling");
    assert_eq!(s.game().state.players[1].life, theirs - 2);
    assert_eq!(
        s.game().state.players[0].life,
        mine + 2,
        "Feastling's lifelink applies"
    );
}

/// Kindle the Inner Flame's flashback needs three distinct Elementals to behold.
#[test]
fn kindle_the_inner_flame_flashback_needs_three_distinct_elementals() {
    use crate::support::game::plant_in_graveyard;
    let mut s = five_color_unfunded_setup(&["Kindle the Inner Flame", "Changeling Wayfinder"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let kindle = plant_in_graveyard(&mut s, 0, "Kindle the Inner Flame");
    s.force_permanent_on_battlefield(0, "Changeling Wayfinder");
    force_new_card_in_hand(&mut s, 0, "Changeling Wayfinder");
    s.set_player_mana_pool(0, "RR");
    assert!(!castable(&mut s, kindle), "only two Elementals to behold");
    force_new_card_in_hand(&mut s, 0, "Changeling Wayfinder");
    assert!(castable(&mut s, kindle), "three distinct Elementals");
}

/// Player 0 flashes in Barbed Bloodletter on `attacker` (it gains wither this
/// turn), attacks with it, and player 1 blocks with `blocker` when given. The
/// scenario stops after combat damage.
fn wither_combat(blocker: Option<&str>) -> (Scenario, PermanentId, Option<PermanentId>) {
    use crate::support::play::attack_with;
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Barbed Bloodletter", "Gray Ogre", "Gigantosaurus"]);
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, attacker);
    let blocker = blocker.map(|name| s.force_permanent_on_battlefield(1, name));
    s.advance_to_active_step(0, StepKind::Main);
    let bloodletter = force_new_card_in_hand(&mut s, 0, "Barbed Bloodletter");
    cast_card(&mut s, bloodletter);
    crate::support::play::spend_named(&mut s, |l| l.starts_with("Spend {B}"));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(attacker)));
    resolve_everything(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, attacker);
    if blocker.is_some() {
        pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
        s.declare_block();
    }
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    (s, attacker, blocker)
}

/// CR 702.80a: damage a wither source deals to a creature is dealt as -1/-1
/// counters, and nothing is marked on it.
#[test]
fn wither_combat_damage_to_a_creature_puts_minus_counters_instead_of_marking_damage() {
    let (s, _, blocker) = wither_combat(Some("Gigantosaurus"));
    let blocker = blocker.unwrap();
    let permanent = s.game().state.permanents[blocker].as_ref().unwrap();
    assert_eq!(permanent.damage, 0, "wither marks no damage");
    // Gray Ogre 2/2 with +1/+2 from the Bloodletter deals 3.
    assert_eq!(counters_of(&s, blocker, CounterKind::MinusOneMinusOne), 3);
}

/// CR 120.3d: wither changes nothing about damage dealt to a player.
#[test]
fn wither_combat_damage_to_a_player_is_ordinary_life_loss() {
    let (s, _, _) = wither_combat(None);
    assert_eq!(s.game().state.players[1].life, 20 - 3);
}

/// Doubling Season doubles counters "an effect" puts; combat damage is not an
/// effect, so wither's counters from it stay as dealt (CR 122.6, 614.16).
#[test]
fn doubling_season_does_not_double_wither_counters_from_combat_damage() {
    use crate::support::play::attack_with;
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&[
        "Barbed Bloodletter",
        "Gray Ogre",
        "Doubling Season",
        "Gigantosaurus",
    ]);
    s.force_permanent_on_battlefield(1, "Doubling Season");
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, attacker);
    let blocker = s.force_permanent_on_battlefield(1, "Gigantosaurus");
    s.advance_to_active_step(0, StepKind::Main);
    let bloodletter = force_new_card_in_hand(&mut s, 0, "Barbed Bloodletter");
    cast_card(&mut s, bloodletter);
    crate::support::play::spend_named(&mut s, |l| l.starts_with("Spend {B}"));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(attacker)));
    resolve_everything(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, attacker);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    s.declare_block();
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(counters_of(&s, blocker, CounterKind::MinusOneMinusOne), 3);
}

/// Reluctant Dounguard enters with two -1/-1 counters and sheds one for each
/// other creature that enters under its controller (only while it has some).
#[test]
fn reluctant_dounguard_sheds_a_counter_per_entering_creature() {
    use crate::support::play::enter_and_settle;
    let mut s = five_color_setup(&["Reluctant Dounguard", "Gray Ogre"]);
    let entered = enter_and_settle(&mut s, "Reluctant Dounguard");
    let dounguard = s.game().state.permanent_of(entered).unwrap();
    assert_eq!(counters_of(&s, dounguard, CounterKind::MinusOneMinusOne), 2);
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(counters_of(&s, dounguard, CounterKind::MinusOneMinusOne), 1);
}

/// Loch Mare spends a counter to draw: its cost accepts any counter kind.
#[test]
fn loch_mare_removes_a_counter_to_draw_a_card() {
    use crate::support::play::enter_and_settle;
    let mut s = five_color_setup(&["Loch Mare", "Gray Ogre"]);
    let entered = enter_and_settle(&mut s, "Loch Mare");
    let mare = s.game().state.permanent_of(entered).unwrap();
    assert_eq!(counters_of(&s, mare, CounterKind::MinusOneMinusOne), 3);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "UU");
    let hand = crate::support::inspect::hand(&s, 0).len();
    activate(&mut s, mare, 0);
    pay_rest(&mut s);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, mare, CounterKind::MinusOneMinusOne), 2);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), hand + 1);
}

/// Put Shimmerwilds Growth on a Forest with `color` chosen (or none).
fn shimmerwilds_forest(s: &mut Scenario, color: Option<Color>) -> PermanentId {
    use managym::state::{game_object::AttachmentTarget, permanent::ValueChoice};
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let host = s.game().state.permanents[forest].as_ref().unwrap().object;
    let aura = s.force_permanent_on_battlefield(0, "Shimmerwilds Growth");
    let aura = s.game_mut().state.permanents[aura].as_mut().unwrap();
    aura.attached_to = Some(AttachmentTarget::Permanent(host));
    aura.chosen = color.map(|c| std::sync::Arc::new(ValueChoice::Color(c)));
    s.game_mut().mana_floats[0] = managym::state::player::ManaFloats::All;
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Upkeep);
    forest
}

/// Shimmerwilds Growth makes the land the chosen color and adds one more
/// mana of it whenever that land is tapped for mana, in the same tap.
#[test]
fn shimmerwilds_growth_recolors_the_land_and_adds_chosen_mana() {
    let mut s = five_color_unfunded_setup(&["Shimmerwilds Growth"]);
    let forest = shimmerwilds_forest(&mut s, Some(Color::Blue));
    assert_eq!(
        s.game().characteristics(forest).colors,
        [Color::Blue].into()
    );
    tap_for_mana(&mut s, forest);
    assert_eq!(
        s.game().state.players[0].mana_pool,
        managym::state::mana::Mana::parse("GU")
    );
}

/// An Aura that entered with no chosen color recolors nothing and adds nothing.
#[test]
fn shimmerwilds_growth_without_a_choice_does_nothing() {
    let mut s = five_color_unfunded_setup(&["Shimmerwilds Growth"]);
    let forest = shimmerwilds_forest(&mut s, None);
    assert!(s.game().characteristics(forest).colors.is_empty());
    tap_for_mana(&mut s, forest);
    assert_eq!(
        s.game().state.players[0].mana_pool,
        managym::state::mana::Mana::parse("G")
    );
}

/// Only the enchanted land triggers it; another land taps for just its own mana.
#[test]
fn shimmerwilds_growth_ignores_other_lands() {
    let mut s = five_color_unfunded_setup(&["Shimmerwilds Growth"]);
    let other = s.force_permanent_on_battlefield(0, "Forest");
    shimmerwilds_forest(&mut s, Some(Color::Blue));
    tap_for_mana(&mut s, other);
    assert_eq!(
        s.game().state.players[0].mana_pool,
        managym::state::mana::Mana::parse("G")
    );
}

/// Puca's Eye draws, then becomes the color its controller chooses.
#[test]
fn pucas_eye_draws_then_becomes_the_chosen_color() {
    use crate::support::play::enter_and_settle;
    let mut s = five_color_setup(&["Puca's Eye"]);
    let hand = crate::support::inspect::hand(&s, 0).len();
    let entered = enter_and_settle(&mut s, "Puca's Eye");
    let eye = s.game().state.permanent_of(entered).unwrap();
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), hand + 1);
    assert_eq!(s.game().characteristics(eye).colors.len(), 1);
}

/// Merrow Skyswimmer's enters trigger makes one 1/1 white and blue Merfolk token.
#[test]
fn merrow_skyswimmer_creates_a_white_blue_merfolk_token() {
    use crate::support::play::enter_and_settle;

    let mut s = five_color_unfunded_setup(&["Merrow Skyswimmer"]);
    enter_and_settle(&mut s, "Merrow Skyswimmer");
    resolve_everything(&mut s);
    crate::assert_creature_tokens(&s, "Merfolk", 1, (1, 1), &[Color::White, Color::Blue], &[]);
}

/// Cast `name` from hand with the floating pool, resolve it, and answer its
/// creature-type choice with `kind`.
fn cast_choosing_type(s: &mut Scenario, name: &str, kind: &str) {
    use crate::support::{
        game::move_to_hand,
        play::{choose_entry_value, resolve_top},
    };
    let spell = move_to_hand(s, name);
    cast_card(s, spell);
    pay_rest(s);
    resolve_top(s);
    choose_entry_value(s, kind);
    settle(s);
}

/// Harmonized Crescendo draws for each permanent of the chosen type, not for
/// other types.
#[test]
fn harmonized_crescendo_draws_for_each_permanent_of_the_chosen_type() {
    let mut s = five_color_setup(&["Harmonized Crescendo", "Llanowar Elves", "Gray Ogre"]);
    for _ in 0..2 {
        s.force_permanent_on_battlefield(0, "Llanowar Elves");
    }
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let hand = crate::support::inspect::hand(&s, 0).len();
    cast_choosing_type(&mut s, "Harmonized Crescendo", "Elf");
    // The cast spell leaves the hand again, and two Elves draw two.
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), hand + 2);
}

/// Bloodline Bidding returns every creature card of the chosen type from its
/// controller's graveyard and leaves other cards there.
#[test]
fn bloodline_bidding_returns_all_chosen_type_creatures_from_the_graveyard() {
    use crate::support::game::plant_in_graveyard;
    let mut s = five_color_setup(&["Bloodline Bidding", "Llanowar Elves", "Gray Ogre"]);
    plant_in_graveyard(&mut s, 0, "Llanowar Elves");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    cast_choosing_type(&mut s, "Bloodline Bidding", "Elf");
    assert_eq!(s.battlefield_permanents_named(0, "Llanowar Elves").len(), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 0);
}

/// Collective Inferno doubles combat damage from its controller's sources of
/// the chosen type only.
#[test]
fn collective_inferno_doubles_damage_from_chosen_type_sources() {
    use crate::support::play::attack_with;
    use managym::flow::turn::StepKind;
    for (kind, expected) in [("Ogre", 20 - 4), ("Elf", 20 - 2)] {
        let mut s = five_color_setup(&["Collective Inferno", "Gray Ogre"]);
        let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, attacker);
        s.advance_to_active_step(0, StepKind::Main);
        cast_choosing_type(&mut s, "Collective Inferno", kind);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, attacker);
        s.advance_to_active_step(0, StepKind::PostcombatMain);
        assert_eq!(s.game().state.players[1].life, expected, "chosen {kind}");
    }
}

/// Flamebraider's two mana come out of one tap in any color combination.
#[test]
fn flamebraider_adds_two_mana_in_any_combination() {
    let mut s = five_color_unfunded_setup(&["Flamebraider"]);
    let braider = s.force_permanent_on_battlefield(0, "Flamebraider");
    clear_summoning_sickness(&mut s, braider);
    s.game_mut().mana_floats[0] = managym::state::player::ManaFloats::All;
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    activate(&mut s, braider, 0);
    let labels = offer_labels(&s);
    assert_eq!(labels.len(), 15, "{labels:?}");
}

/// Lavaleaper gives every creature haste.
#[test]
fn lavaleaper_gives_all_creatures_haste() {
    let mut s = five_color_unfunded_setup(&["Lavaleaper", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Lavaleaper");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert!(crate::support::inspect::keywords(&s, ogre).has(managym::state::card::Keyword::Haste));
}

/// Lavaleaper doubles basic land mana only.
#[test]
fn lavaleaper_doubles_basic_land_mana_but_not_nonbasic() {
    let mut s = five_color_unfunded_setup(&["Lavaleaper", "North Pole Gates"]);
    s.force_permanent_on_battlefield(0, "Lavaleaper");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    s.game_mut().mana_floats[0] = managym::state::player::ManaFloats::All;
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Upkeep);
    tap_for_mana(&mut s, forest);
    assert_eq!(
        s.game().state.players[0].mana_pool,
        managym::state::mana::Mana::parse("GG")
    );
}

/// Mistmeadow Council costs {1} less with a Kithkin on the battlefield.
#[test]
fn mistmeadow_council_costs_one_less_with_a_kithkin() {
    use crate::support::game::move_to_hand;
    for (kithkin, castable_with_four) in [(false, false), (true, true)] {
        let mut s = five_color_unfunded_setup(&["Mistmeadow Council", "Kinsbaile Aspirant"]);
        for _ in 0..4 {
            s.force_permanent_on_battlefield(0, "Forest");
        }
        if kithkin {
            s.force_permanent_on_battlefield(0, "Kinsbaile Aspirant");
        }
        let council = move_to_hand(&mut s, "Mistmeadow Council");
        assert_eq!(
            can_cast(&s, council),
            castable_with_four,
            "kithkin: {kithkin}"
        );
    }
}

/// Sapling Nursery makes a 3/4 reach Treefolk for each land entering under
/// its controller.
#[test]
fn sapling_nursery_landfall_creates_a_reach_treefolk() {
    use crate::support::play::enter_and_settle;
    let mut s = five_color_setup(&["Sapling Nursery", "Forest"]);
    s.force_permanent_on_battlefield(0, "Sapling Nursery");
    enter_and_settle(&mut s, "Forest");
    resolve_everything(&mut s);
    crate::assert_creature_tokens(
        &s,
        "Treefolk",
        1,
        (3, 4),
        &[Color::Green],
        &[managym::state::card::Keyword::Reach],
    );
}

/// Exiling Sapling Nursery makes Treefolk and Forests indestructible, and
/// nothing else.
#[test]
fn sapling_nursery_exile_protects_treefolk_and_forests() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Sapling Nursery", "Gray Ogre"]);
    let nursery = s.force_permanent_on_battlefield(0, "Sapling Nursery");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    activate(&mut s, nursery, 0);
    resolve_everything(&mut s);
    assert!(keywords(&s, forest).has(Keyword::Indestructible));
    assert!(!keywords(&s, ogre).has(Keyword::Indestructible));
}

/// Sunderflock returns every non-Elemental creature when cast, but not when
/// it enters without being cast.
#[test]
fn sunderflock_bounces_non_elementals_only_when_cast() {
    use crate::support::{game::move_to_hand, play::enter_and_settle};
    let setup = || {
        let mut s = five_color_setup(&["Sunderflock", "Gray Ogre", "Flamebraider"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let braider = s.force_permanent_on_battlefield(1, "Flamebraider");
        (s, ogre, braider)
    };
    let (mut s, ogre, braider) = setup();
    let flock = move_to_hand(&mut s, "Sunderflock");
    cast_card(&mut s, flock);
    pay_rest(&mut s);
    resolve_everything(&mut s);
    assert!(s.game().permanent_object(ogre).is_none());
    assert!(s.game().permanent_object(braider).is_some());

    let (mut s, ogre, _) = setup();
    enter_and_settle(&mut s, "Sunderflock");
    resolve_everything(&mut s);
    assert!(s.game().permanent_object(ogre).is_some());
}

/// Selfless Safewright protects only the other permanents of the chosen type.
#[test]
fn selfless_safewright_grants_hexproof_and_indestructible_to_chosen_type() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Selfless Safewright", "Llanowar Elves", "Gray Ogre"]);
    let elf = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let spell = crate::support::game::move_to_hand(&mut s, "Selfless Safewright");
    cast_card(&mut s, spell);
    pay_rest(&mut s);
    crate::support::play::resolve_top(&mut s);
    crate::support::play::resolve_top(&mut s);
    crate::support::play::choose_entry_value(&mut s, "Elf");
    settle(&mut s);
    assert!(keywords(&s, elf).has(Keyword::Hexproof));
    assert!(keywords(&s, elf).has(Keyword::Indestructible));
    assert!(!keywords(&s, ogre).has(Keyword::Hexproof));
}

/// Disruptor of Currents returns a chosen other nonland permanent to hand.
#[test]
fn disruptor_of_currents_bounces_another_nonland_permanent() {
    use crate::support::game::move_to_hand;
    let mut s = five_color_setup(&["Disruptor of Currents", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spell = move_to_hand(&mut s, "Disruptor of Currents");
    cast_card(&mut s, spell);
    pay_rest(&mut s);
    crate::support::play::resolve_top(&mut s);
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(ogre)));
    resolve_everything(&mut s);
    assert!(s.game().permanent_object(ogre).is_none());
}

fn power_of(s: &Scenario, id: PermanentId) -> i32 {
    crate::support::inspect::observed(s, id).power
}

/// Adept Watershaper makes only the other tapped creatures indestructible, the
/// moment they tap or untap.
#[test]
fn adept_watershaper_protects_other_tapped_creatures() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Adept Watershaper", "Gray Ogre"]);
    let shaper = s.force_permanent_on_battlefield(0, "Adept Watershaper");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(!keywords(&s, ogre).has(Keyword::Indestructible));
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    assert!(keywords(&s, ogre).has(Keyword::Indestructible));
    s.game_mut().state.permanents[shaper]
        .as_mut()
        .unwrap()
        .tapped = true;
    assert!(!keywords(&s, shaper).has(Keyword::Indestructible));
}

/// Illusion Spinners has hexproof only while untapped.
#[test]
fn illusion_spinners_has_hexproof_while_untapped() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Illusion Spinners"]);
    let spinners = s.force_permanent_on_battlefield(0, "Illusion Spinners");
    assert!(keywords(&s, spinners).has(Keyword::Hexproof));
    s.game_mut().state.permanents[spinners]
        .as_mut()
        .unwrap()
        .tapped = true;
    assert!(!keywords(&s, spinners).has(Keyword::Hexproof));
}

/// Boneclub Berserker counts only the other Goblins, and the other Goblins
/// are not boosted by it.
#[test]
fn boneclub_berserker_gets_two_power_per_other_goblin() {
    let mut s = five_color_setup(&["Boneclub Berserker", "Warren Torchmaster"]);
    let berserker = s.force_permanent_on_battlefield(0, "Boneclub Berserker");
    assert_eq!(power_of(&s, berserker), 2);
    let goblin = s.force_permanent_on_battlefield(0, "Warren Torchmaster");
    assert_eq!(power_of(&s, berserker), 4);
    assert_eq!(power_of(&s, goblin), 2);
    s.force_permanent_on_battlefield(1, "Warren Torchmaster");
    assert_eq!(power_of(&s, berserker), 4);
}

/// Deepchannel Duelist and Morcant's Loyalist pump only their other tribe members.
#[test]
fn tribal_lords_pump_only_other_members_you_control() {
    let mut s = five_color_setup(&[
        "Deepchannel Duelist",
        "Morcant's Loyalist",
        "Wanderbrine Trapper",
        "Llanowar Elves",
    ]);
    let duelist = s.force_permanent_on_battlefield(0, "Deepchannel Duelist");
    let trapper = s.force_permanent_on_battlefield(0, "Wanderbrine Trapper");
    let loyalist = s.force_permanent_on_battlefield(0, "Morcant's Loyalist");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    assert_eq!(power_of(&s, duelist), 2);
    assert_eq!(power_of(&s, trapper), 3);
    assert_eq!(power_of(&s, loyalist), 3);
    assert_eq!(power_of(&s, elves), 2);
}

/// Boldwyr Aggressor shares double strike with other Giants only.
#[test]
fn boldwyr_aggressor_grants_double_strike_to_other_giants() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Boldwyr Aggressor", "Hill Giant", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Boldwyr Aggressor");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert!(keywords(&s, giant).has(Keyword::DoubleStrike));
    assert!(!keywords(&s, ogre).has(Keyword::DoubleStrike));
}

/// "Tap another untapped creature you control" never taps its own source:
/// Wanderbrine Trapper can't activate alone, and taps its partner when it can.
#[test]
fn wanderbrine_trapper_needs_another_untapped_creature() {
    let mut s = five_color_setup(&["Wanderbrine Trapper", "Gray Ogre", "Hill Giant"]);
    let trapper = s.force_permanent_on_battlefield(0, "Wanderbrine Trapper");
    clear_summoning_sickness(&mut s, trapper);
    let foe = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, trapper));
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate(&s, trapper));
    activate(&mut s, trapper, 0);
    for _ in 0..4 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            assert!(s.choose_target(Target::Permanent(foe)));
        } else if s.action_space().kind == ActionSpaceKind::LookAndSelect {
            let card = card_of(&s, ogre);
            select_card(&mut s, card);
        } else {
            break;
        }
    }
    resolve_everything(&mut s);
    assert!(tapped(&s, trapper));
    assert!(tapped(&s, ogre));
    assert!(tapped(&s, foe));
}

/// Gravelgill Scoundrel's "tap another untapped creature" never taps the
/// vigilant attacker itself: alone it has no payment to offer.
#[test]
fn gravelgill_scoundrel_alone_cannot_pay_its_tap() {
    use crate::support::play::attack_with;
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Gravelgill Scoundrel"]);
    let scoundrel = s.force_permanent_on_battlefield(0, "Gravelgill Scoundrel");
    clear_summoning_sickness(&mut s, scoundrel);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, scoundrel);
    settle(&mut s);
    assert!(!tapped(&s, scoundrel));
    assert!(!offer_labels(&s).iter().any(|label| label.contains("Tap")));
}

/// With a partner, the Scoundrel's controller may tap it to make the attacker unblockable.
#[test]
fn gravelgill_scoundrel_taps_a_partner_to_become_unblockable() {
    use crate::support::play::attack_with;
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Gravelgill Scoundrel", "Gray Ogre"]);
    let scoundrel = s.force_permanent_on_battlefield(0, "Gravelgill Scoundrel");
    let ally = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, scoundrel);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, scoundrel);
    for _ in 0..6 {
        match s.action_space().kind {
            ActionSpaceKind::LookAndSelect => {
                let card = card_of(&s, ally);
                select_card(&mut s, card);
            }
            ActionSpaceKind::Priority => crate::support::play::resolve_top(&mut s),
            _ => choose(&mut s, |a| !matches!(a, Action::Decline { .. })),
        }
    }
    assert!(tapped(&s, ally));
    assert!(!tapped(&s, scoundrel));
}

/// Omni-Changeling enters as a copy of a creature on the battlefield, plus changeling.
#[test]
fn omni_changeling_copies_a_creature_and_keeps_changeling() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Omni-Changeling", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let omni = crate::support::game::move_to_hand(&mut s, "Omni-Changeling");
    cast_card(&mut s, omni);
    pay_rest(&mut s);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let copy =
        crate::support::inspect::permanent_of(&s, omni).expect("the copy stays on the battlefield");
    assert_eq!(power_of(&s, copy), 2);
    assert!(keywords(&s, copy).has(Keyword::Changeling));
}

/// The vanilla-ish Changelings carry their printed bodies and every creature type.
#[test]
fn stompling_and_feastling_are_changelings_with_their_keywords() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Gangly Stompling", "Prideful Feastling"]);
    let stompling = s.force_permanent_on_battlefield(0, "Gangly Stompling");
    let feastling = s.force_permanent_on_battlefield(0, "Prideful Feastling");
    assert_eq!(power_of(&s, stompling), 4);
    assert!(keywords(&s, stompling).has(Keyword::Trample));
    assert_eq!(power_of(&s, feastling), 2);
    assert!(keywords(&s, feastling).has(Keyword::Lifelink));
    for id in [stompling, feastling] {
        assert!(s.game().characteristics(id).has_subtype("Goblin"));
    }
}

/// Sizzling Changeling's death trigger exiles the top card and lets you play it.
#[test]
fn sizzling_changeling_exiles_the_top_card_when_it_dies() {
    use crate::support::play::bolt;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Sizzling Changeling", "Lightning Bolt"]);
    let changeling = s.force_permanent_on_battlefield(0, "Sizzling Changeling");
    let exiled_before = s.zone_size(0, ZoneType::Exile);
    bolt(&mut s, changeling);
    settle(&mut s);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[changeling].is_none());
    assert_eq!(s.zone_size(0, ZoneType::Exile), exiled_before + 1);
}

/// Stalactite Dagger makes a Changeling token and gives its wearer +1/+1 and every type.
#[test]
fn stalactite_dagger_makes_a_token_and_equips_all_creature_types() {
    use crate::support::{
        inspect::permanent_of,
        play::{enter_and_settle, equip_hammer},
    };
    let mut s = five_color_setup(&["Stalactite Dagger", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let dagger = enter_and_settle(&mut s, "Stalactite Dagger");
    assert_eq!(
        s.battlefield_permanents_named(0, "Shapeshifter Token")
            .len()
            + s.battlefield_permanents_named(0, "Shapeshifter Changeling Token")
                .len(),
        1,
        "the entering trigger makes one token"
    );
    let dagger = permanent_of(&s, dagger).unwrap();
    equip_hammer(&mut s, dagger, ogre);
    assert_eq!(power_of(&s, ogre), 3);
    assert!(s.game().characteristics(ogre).has_subtype("Elf"));
}

/// Glamer Gifter sets another creature to base 4/4 with every type until end of turn.
#[test]
fn glamer_gifter_makes_another_creature_a_four_four_with_all_types() {
    use crate::support::play::enter_until_target;
    let mut s = five_color_setup(&["Glamer Gifter", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_until_target(&mut s, "Glamer Gifter");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(power_of(&s, ogre), 4);
    assert!(s.game().characteristics(ogre).has_subtype("Elf"));
}

/// Chronicle of Victory pumps and arms the chosen type and draws on casting one.
#[test]
fn chronicle_of_victory_pumps_chosen_type_and_draws_on_cast() {
    use crate::support::{inspect::keywords, play::cast};
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Chronicle of Victory", "Llanowar Elves", "Gray Ogre"]);
    cast_choosing_type(&mut s, "Chronicle of Victory", "Elf");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    assert_eq!(power_of(&s, elves), 3);
    assert!(keywords(&s, elves).has(Keyword::FirstStrike));
    assert!(keywords(&s, elves).has(Keyword::Trample));
    assert_eq!(power_of(&s, ogre), 2);
    let hand = crate::support::inspect::hand(&s, 0).len();
    cast(&mut s, "Llanowar Elves");
    resolve_everything(&mut s);
    assert_eq!(
        crate::support::inspect::hand(&s, 0).len(),
        hand + 1,
        "casting a chosen-type spell drew"
    );
}

/// Gallant Fowlknight pumps every creature, and only Kithkin gain first strike.
#[test]
fn gallant_fowlknight_pumps_all_and_gives_kithkin_first_strike() {
    use crate::support::{inspect::keywords, play::enter_and_settle};
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Gallant Fowlknight", "Gray Ogre", "Mistmeadow Council"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let council = s.force_permanent_on_battlefield(0, "Mistmeadow Council");
    let council_power = power_of(&s, council);
    let knight = enter_and_settle(&mut s, "Gallant Fowlknight");
    let knight = crate::support::inspect::permanent_of(&s, knight).unwrap();
    assert_eq!(power_of(&s, ogre), 3);
    assert_eq!(power_of(&s, council), council_power + 1);
    assert!(keywords(&s, council).has(Keyword::FirstStrike));
    assert!(keywords(&s, knight).has(Keyword::FirstStrike));
    assert!(!keywords(&s, ogre).has(Keyword::FirstStrike));
}

/// Meanders Guide: tapping another Merfolk on attack returns a small creature card.
#[test]
fn meanders_guide_returns_a_creature_after_tapping_a_merfolk() {
    use crate::support::{game::plant_in_graveyard, play::attack_with};
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Meanders Guide", "Wanderbrine Trapper", "Gray Ogre"]);
    let guide = s.force_permanent_on_battlefield(0, "Meanders Guide");
    let merfolk = s.force_permanent_on_battlefield(0, "Wanderbrine Trapper");
    clear_summoning_sickness(&mut s, guide);
    clear_summoning_sickness(&mut s, merfolk);
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, guide);
    for _ in 0..8 {
        match s.action_space().kind {
            ActionSpaceKind::LookAndSelect => {
                let card = card_of(&s, merfolk);
                select_card(&mut s, card);
            }
            ActionSpaceKind::ChooseTarget => {
                let ogre =
                    crate::support::inspect::find_owned_card_off_battlefield(&s, 0, "Gray Ogre");
                assert!(s.choose_target(Target::GraveyardCard(ogre)));
            }
            ActionSpaceKind::Priority => crate::support::play::resolve_top(&mut s),
            _ => choose(&mut s, |a| !matches!(a, Action::Decline { .. })),
        }
    }
    assert!(tapped(&s, merfolk));
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
}

/// Hexing Squelcher gives its other creatures "Ward—Pay 2 life" but not itself twice.
#[test]
fn hexing_squelcher_grants_ward_to_other_creatures() {
    use managym::state::card::StaticAbility;
    let mut s = five_color_setup(&["Hexing Squelcher", "Gray Ogre"]);
    let squelcher = s.force_permanent_on_battlefield(0, "Hexing Squelcher");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wards = |s: &Scenario, id| {
        s.game()
            .characteristics(id)
            .static_abilities
            .iter()
            .filter(|a| matches!(a, StaticAbility::Ward(_)))
            .count()
    };
    assert_eq!(wards(&s, ogre), 1);
    assert_eq!(wards(&s, squelcher), 1);
}

/// Deepchannel Duelist untaps a Merfolk at the beginning of its controller's end step.
#[test]
fn deepchannel_duelist_untaps_a_merfolk_at_end_step() {
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Deepchannel Duelist"]);
    let duelist = s.force_permanent_on_battlefield(0, "Deepchannel Duelist");
    s.game_mut().state.permanents[duelist]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.advance_to_active_step(0, StepKind::End);
    resolve_everything(&mut s);
    assert!(!tapped(&s, duelist));
}

/// Declining Omni-Changeling's copy leaves a 0/0 that dies.
#[test]
fn omni_changeling_declined_copy_dies_as_a_zero_zero() {
    let mut s = five_color_setup(&["Omni-Changeling", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let omni = crate::support::game::move_to_hand(&mut s, "Omni-Changeling");
    cast_card(&mut s, omni);
    pay_rest(&mut s);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    settle(&mut s);
    assert!(crate::support::inspect::permanent_of(&s, omni).is_none());
}

/// Lofty Dreams draws on entering and gives its creature +2/+2 and flying.
#[test]
fn lofty_dreams_draws_and_enchants_with_flying() {
    use crate::support::{game::move_to_hand, inspect::keywords};
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Lofty Dreams", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let dreams = move_to_hand(&mut s, "Lofty Dreams");
    let hand = crate::support::inspect::hand(&s, 0).len();
    cast_card(&mut s, dreams);
    assert!(s.choose_target(Target::Permanent(ogre)));
    pay_rest(&mut s);
    resolve_everything(&mut s);
    assert_eq!(power_of(&s, ogre), 4);
    assert!(keywords(&s, ogre).has(Keyword::Flying));
    assert_eq!(
        crate::support::inspect::hand(&s, 0).len(),
        hand,
        "cast one, drew one"
    );
}

/// Protective Response destroys an attacking creature.
#[test]
fn protective_response_destroys_an_attacker() {
    use crate::support::{game::move_to_hand, play::attack_with};
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Protective Response", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    while s.action_space().kind == ActionSpaceKind::DeclareBlocker {
        choose(&mut s, |a| {
            matches!(a, Action::DeclareBlocker { attacker: None, .. })
        });
    }
    s.set_player_mana_pool(0, "WWW");
    let spell = move_to_hand(&mut s, "Protective Response");
    assert!(can_cast(&s, spell));
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(ogre)));
    pay_rest(&mut s);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
}

/// Unexpected Assistance draws three then discards one: net two cards.
#[test]
fn unexpected_assistance_loots_three() {
    use crate::support::game::move_to_hand;
    let mut s = five_color_setup(&["Unexpected Assistance"]);
    let spell = move_to_hand(&mut s, "Unexpected Assistance");
    let hand = crate::support::inspect::hand(&s, 0).len();
    cast_card(&mut s, spell);
    pay_rest(&mut s);
    resolve_everything(&mut s);
    while s.action_space().kind == ActionSpaceKind::Discard {
        choose(&mut s, |_| true);
    }
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), hand + 1);
}

/// Sun-Dappled Celebrant is a 5/6 vigilant Treefolk Cleric.
#[test]
fn sun_dappled_celebrant_has_vigilance() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Sun-Dappled Celebrant"]);
    let celebrant = s.force_permanent_on_battlefield(0, "Sun-Dappled Celebrant");
    assert_eq!(power_of(&s, celebrant), 5);
    assert!(keywords(&s, celebrant).has(Keyword::Vigilance));
}

// ---------------------------------------------------------------------------
// Shrunken creatures, Champions and Incarnations (second cohort).

/// Enter `name` for player 0 and return its permanent.
fn enter_shrunken(s: &mut Scenario, name: &str) -> PermanentId {
    let entered = crate::support::play::enter_and_settle(s, name);
    s.game().state.permanent_of(entered).unwrap()
}

/// Activate ability `index` of `source` with the pool paying it, optionally
/// aiming at `target`, and resolve everything.
fn spend_ability(
    s: &mut Scenario,
    source: PermanentId,
    index: usize,
    pool: &str,
    target: Option<Target>,
) {
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, pool);
    clear_summoning_sickness(s, source);
    activate(s, source, index);
    for _ in 0..4 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => match target {
                Some(t) => assert!(s.choose_target(t)),
                None => choose(s, |a| !matches!(a, Action::Decline { .. })),
            },
            ActionSpaceKind::LookAndSelect => {
                let card = card_of(s, source);
                select_card(s, card);
            }
            _ => break,
        }
    }
    spend_colorless(s);
    resolve_everything(s);
}

fn minus(s: &Scenario, id: PermanentId) -> u16 {
    counters_of(s, id, CounterKind::MinusOneMinusOne) as u16
}

/// Brambleback Brute enters shrunken and sheds a counter to stop a blocker.
#[test]
fn brambleback_brute_sheds_a_counter_to_stop_a_blocker() {
    let mut s = five_color_setup(&["Brambleback Brute", "Gray Ogre"]);
    let brute = enter_shrunken(&mut s, "Brambleback Brute");
    assert_eq!(minus(&s, brute), 2);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    spend_ability(&mut s, brute, 0, "RR", Some(Target::Permanent(ogre)));
    assert_eq!(minus(&s, brute), 1);
}

/// Burdened Stoneback grants indestructible by shedding a counter.
#[test]
fn burdened_stoneback_grants_indestructible() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Burdened Stoneback", "Gray Ogre"]);
    let giant = enter_shrunken(&mut s, "Burdened Stoneback");
    assert_eq!(minus(&s, giant), 2);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    spend_ability(&mut s, giant, 0, "WW", Some(Target::Permanent(ogre)));
    assert_eq!(minus(&s, giant), 1);
    assert!(keywords(&s, ogre).has(Keyword::Indestructible));
}

/// "Remove a counter from this creature" with several kinds present asks which
/// kind to remove; removing the Flying counter keeps both -1/-1 counters.
#[test]
fn burdened_stoneback_asks_which_counter_kind_to_remove() {
    use crate::support::game::set_counters;
    let mut s = five_color_setup(&["Burdened Stoneback", "Gray Ogre"]);
    let giant = enter_shrunken(&mut s, "Burdened Stoneback");
    set_counters(&mut s, giant, CounterKind::Flying, 1);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "WW");
    clear_summoning_sickness(&mut s, giant);
    activate(&mut s, giant, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    let card = card_of(&s, giant);
    select_card(&mut s, card);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    let flying = CounterKind::Flying as usize;
    let minus_one = CounterKind::MinusOneMinusOne as usize;
    let modes: Vec<usize> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::ChooseMode { mode, .. } => Some(*mode),
            _ => None,
        })
        .collect();
    assert!(
        modes.contains(&flying) && modes.contains(&minus_one),
        "{modes:?}"
    );
    choose(
        &mut s,
        |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == flying),
    );
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, giant, CounterKind::Flying), 0);
    assert_eq!(minus(&s, giant), 2);
}

/// Gnarlbark Elm removes two counters to give -2/-2, killing a 2/2.
#[test]
fn gnarlbark_elm_spends_two_counters_for_minus_two() {
    let mut s = five_color_setup(&["Gnarlbark Elm", "Gray Ogre"]);
    let elm = enter_shrunken(&mut s, "Gnarlbark Elm");
    assert_eq!(minus(&s, elm), 2);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    spend_ability(&mut s, elm, 0, "BBB", Some(Target::Permanent(ogre)));
    assert_eq!(minus(&s, elm), 0);
    assert!(s.game().state.permanents[ogre].is_none());
}

/// Hovel Hurler boosts and gives flying to another creature you control.
#[test]
fn hovel_hurler_gives_another_creature_flying_and_power() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Hovel Hurler", "Gray Ogre"]);
    let hurler = enter_shrunken(&mut s, "Hovel Hurler");
    assert_eq!(minus(&s, hurler), 2);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    spend_ability(&mut s, hurler, 0, "RR", Some(Target::Permanent(ogre)));
    assert_eq!(minus(&s, hurler), 1);
    assert_eq!(power_of(&s, ogre), 3);
    assert!(keywords(&s, ogre).has(Keyword::Flying));
}

/// Moonlit Lamenter trades its counter for a card.
#[test]
fn moonlit_lamenter_draws_by_removing_its_counter() {
    let mut s = five_color_setup(&["Moonlit Lamenter"]);
    let lamenter = enter_shrunken(&mut s, "Moonlit Lamenter");
    assert_eq!(minus(&s, lamenter), 1);
    let hand = crate::support::inspect::hand(&s, 0).len();
    spend_ability(&mut s, lamenter, 0, "WW", None);
    assert_eq!(minus(&s, lamenter), 0);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), hand + 1);
}

/// Reaping Willow spends both counters to reanimate a small creature.
#[test]
fn reaping_willow_returns_a_small_creature_from_the_graveyard() {
    use crate::support::game::plant_in_graveyard;
    let mut s = five_color_setup(&["Reaping Willow", "Gray Ogre"]);
    let willow = enter_shrunken(&mut s, "Reaping Willow");
    assert_eq!(minus(&s, willow), 2);
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    spend_ability(&mut s, willow, 0, "WB", None);
    assert_eq!(minus(&s, willow), 0);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
}

/// Flitterwing Nuisance enters with one counter and loses it to the ability.
#[test]
fn flitterwing_nuisance_spends_its_counter() {
    let mut s = five_color_setup(&["Flitterwing Nuisance"]);
    let faerie = enter_shrunken(&mut s, "Flitterwing Nuisance");
    assert_eq!(minus(&s, faerie), 1);
    assert_eq!(power_of(&s, faerie), 1);
    spend_ability(&mut s, faerie, 0, "UUU", None);
    assert_eq!(minus(&s, faerie), 0);
    assert_eq!(power_of(&s, faerie), 2);
}

/// Glen Elendra Guardian has flash and flying and enters with one counter.
#[test]
fn glen_elendra_guardian_enters_with_a_counter_and_keywords() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Glen Elendra Guardian"]);
    let guardian = enter_shrunken(&mut s, "Glen Elendra Guardian");
    assert_eq!(minus(&s, guardian), 1);
    assert_eq!(power_of(&s, guardian), 2);
    assert!(keywords(&s, guardian).has(Keyword::Flash));
    assert!(keywords(&s, guardian).has(Keyword::Flying));
}

/// Heirloom Auntie sheds a counter whenever another creature you control dies.
#[test]
fn heirloom_auntie_sheds_a_counter_when_another_creature_dies() {
    use crate::support::play::bolt;
    let mut s = five_color_setup(&["Heirloom Auntie", "Gray Ogre", "Lightning Bolt"]);
    let auntie = enter_shrunken(&mut s, "Heirloom Auntie");
    assert_eq!(minus(&s, auntie), 2);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    bolt(&mut s, ogre);
    settle(&mut s);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert_eq!(minus(&s, auntie), 1);
}

/// Nightmare Sower is a flying lifelinker.
#[test]
fn nightmare_sower_flies_and_gains_life() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Nightmare Sower"]);
    let sower = s.force_permanent_on_battlefield(0, "Nightmare Sower");
    assert!(keywords(&s, sower).has(Keyword::Flying));
    assert!(keywords(&s, sower).has(Keyword::Lifelink));
}

/// Slumbering Walker returns a power-2-or-less creature at the end step,
/// paying one of its counters.
#[test]
fn slumbering_walker_reanimates_at_end_step_for_a_counter() {
    use crate::support::game::plant_in_graveyard;
    let mut s = five_color_setup(&["Slumbering Walker", "Gray Ogre"]);
    let walker = enter_shrunken(&mut s, "Slumbering Walker");
    assert_eq!(minus(&s, walker), 2);
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    s.advance_to_active_step(0, managym::flow::turn::StepKind::End);
    if !s.game().state.stack_objects.is_empty() {
        crate::support::play::resolve_top(&mut s);
    }
    for _ in 0..6 {
        match s.action_space().kind {
            ActionSpaceKind::PayOrNot => choose(&mut s, |a| matches!(a, Action::PayCost { .. })),
            ActionSpaceKind::LookAndSelect => {
                let card = card_of(&s, walker);
                select_card(&mut s, card);
            }
            ActionSpaceKind::ChooseTarget => {
                choose(&mut s, |a| !matches!(a, Action::Decline { .. }))
            }
            _ => break,
        }
    }
    resolve_everything(&mut s);
    assert_eq!(minus(&s, walker), 1);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
}

/// Bristlebane Battler starts as a 1/1 under five counters and sheds one per ally.
#[test]
fn bristlebane_battler_sheds_a_counter_per_entering_ally() {
    let mut s = five_color_setup(&["Bristlebane Battler", "Gray Ogre"]);
    let battler = enter_shrunken(&mut s, "Bristlebane Battler");
    assert_eq!(minus(&s, battler), 5);
    crate::support::play::enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(minus(&s, battler), 4);
}

/// Creakwood Safewright sheds a counter at your end step while an Elf is in your graveyard.
#[test]
fn creakwood_safewright_sheds_a_counter_with_an_elf_in_the_graveyard() {
    use crate::support::game::plant_in_graveyard;
    let mut s = five_color_setup(&["Creakwood Safewright", "Llanowar Elves"]);
    let wright = enter_shrunken(&mut s, "Creakwood Safewright");
    assert_eq!(minus(&s, wright), 3);
    plant_in_graveyard(&mut s, 0, "Llanowar Elves");
    s.advance_to_active_step(0, managym::flow::turn::StepKind::End);
    resolve_everything(&mut s);
    assert_eq!(minus(&s, wright), 2);
}

/// Encumbered Reejerey sheds a counter whenever it becomes tapped.
#[test]
fn encumbered_reejerey_sheds_a_counter_when_it_attacks() {
    let mut s = five_color_setup(&["Encumbered Reejerey"]);
    let reejerey = enter_shrunken(&mut s, "Encumbered Reejerey");
    assert_eq!(minus(&s, reejerey), 3);
    clear_summoning_sickness(&mut s, reejerey);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::DeclareAttackers);
    crate::support::play::attack_with(&mut s, reejerey);
    resolve_everything(&mut s);
    assert_eq!(minus(&s, reejerey), 2);
}

/// Abigale strips another creature's abilities and gives it flying, first strike and lifelink counters.
#[test]
fn abigale_replaces_abilities_with_keyword_counters() {
    use crate::support::inspect::keywords;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Abigale, Eloquent First-Year", "Llanowar Elves"]);
    let elves = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    let abigale = crate::support::game::move_to_hand(&mut s, "Abigale, Eloquent First-Year");
    cast_card(&mut s, abigale);
    pay_rest(&mut s);
    crate::support::play::resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(elves)));
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, elves, CounterKind::Flying), 1);
    assert_eq!(counters_of(&s, elves, CounterKind::FirstStrike), 1);
    assert_eq!(counters_of(&s, elves, CounterKind::Lifelink), 1);
    assert!(keywords(&s, elves).has(Keyword::Flying));
}

/// Cast Champions of the Perfect by exiling an Elf card from hand.
#[test]
fn champions_of_the_perfect_draws_when_you_cast_a_creature() {
    let mut s =
        five_color_unfunded_setup(&["Champions of the Perfect", "Llanowar Elves", "Gray Ogre"]);
    let elf = force_new_card_in_hand(&mut s, 0, "Llanowar Elves");
    cast_champion(&mut s, "Champions of the Perfect", elf, "GGGG");
    assert_eq!(
        s.battlefield_permanents_named(0, "Champions of the Perfect")
            .len(),
        1
    );
    let hand = crate::support::inspect::hand(&s, 0).len();
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.set_player_mana_pool(0, "2R");
    cast_card(&mut s, ogre);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    // The Ogre left the hand; the trigger drew one card.
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), hand + 1);
}

/// Champions of the Shoal taps and stuns a creature when it enters.
#[test]
fn champions_of_the_shoal_taps_and_stuns_on_entering() {
    let mut s =
        five_color_unfunded_setup(&["Champions of the Shoal", "Deepchannel Duelist", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let merfolk = force_new_card_in_hand(&mut s, 0, "Deepchannel Duelist");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let champion = force_new_card_in_hand(&mut s, 0, "Champions of the Shoal");
    s.set_player_mana_pool(0, "UUUU");
    cast_card(&mut s, champion);
    select_card(&mut s, merfolk);
    spend_colorless(&mut s);
    crate::support::play::resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);
    assert!(tapped(&s, ogre));
    assert_eq!(counters_of(&s, ogre, CounterKind::Stun), 1);
}

/// Champion of the Weird beholds a Goblin and exiles it.
#[test]
fn champion_of_the_weird_exiles_a_goblin_from_hand() {
    use crate::support::inspect::zone_of;
    use managym::state::zone::ZoneType;
    let mut s = five_color_unfunded_setup(&["Champion of the Weird", "Sizzling Changeling"]);
    let goblin = force_new_card_in_hand(&mut s, 0, "Sizzling Changeling");
    cast_champion(&mut s, "Champion of the Weird", goblin, "BBBB");
    assert_eq!(
        s.battlefield_permanents_named(0, "Champion of the Weird")
            .len(),
        1
    );
    assert_eq!(zone_of(&s, goblin), Some(ZoneType::Exile));
}

/// Deceit evoked with {U}{U} returns another nonland permanent and is sacrificed.
#[test]
fn deceit_evoked_with_blue_bounces_a_permanent_and_leaves() {
    let mut s = five_color_setup(&["Deceit", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast_incarnation(&mut s, "Deceit", true, "UU");
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(ogre)));
    }
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    assert!(s.battlefield_permanents_named(0, "Deceit").is_empty());
}

/// Emptiness evoked with {W}{W} returns a small creature from the graveyard.
#[test]
fn emptiness_evoked_with_white_reanimates_a_small_creature() {
    use crate::support::game::plant_in_graveyard;
    let mut s = five_color_setup(&["Emptiness", "Gray Ogre"]);
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    cast_incarnation(&mut s, "Emptiness", true, "WW");
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    assert!(s.battlefield_permanents_named(0, "Emptiness").is_empty());
}

/// Wistfulness evoked with {U}{U} loots two.
#[test]
fn wistfulness_evoked_with_blue_draws_two_and_discards_one() {
    let mut s = five_color_setup(&["Wistfulness"]);
    let hand = crate::support::inspect::hand(&s, 0).len();
    cast_incarnation(&mut s, "Wistfulness", true, "UU");
    resolve_everything(&mut s);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), hand + 1);
    assert!(s.battlefield_permanents_named(0, "Wistfulness").is_empty());
}

/// Player 0 casts Lightning Bolt at the opponent and leaves it on the stack,
/// returning its public stack id as a spell target.
fn bolt_on_the_stack(s: &mut Scenario) -> Target {
    s.set_player_mana_pool(0, "R");
    let bolt = force_new_card_in_hand(s, 0, "Lightning Bolt");
    cast_card(s, bolt);
    target_opponent(s);
    Target::StackSpell(top_spell(s).object)
}

/// Activate Glen Elendra Guardian at `spell` with {1}{U} floating, without
/// resolving it.
fn glen_counters(s: &mut Scenario, glen: PermanentId, spell: Target) {
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "UU");
    clear_summoning_sickness(s, glen);
    activate(s, glen, 0);
    for _ in 0..4 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => assert!(s.choose_target(spell)),
            ActionSpaceKind::LookAndSelect => choose(s, |a| matches!(a, Action::SelectCard { .. })),
            _ => break,
        }
    }
    spend_colorless(s);
}

/// CR 608.2b: a counter ability whose only target is already gone does
/// nothing, so its controller does not draw. Two Guardians aim at one Bolt.
#[test]
fn glen_elendra_guardian_fizzled_counter_draws_nothing() {
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Glen Elendra Guardian", "Lightning Bolt"]);
    let first = enter_shrunken(&mut s, "Glen Elendra Guardian");
    let second = enter_shrunken(&mut s, "Glen Elendra Guardian");
    let bolt = bolt_on_the_stack(&mut s);
    glen_counters(&mut s, first, bolt);
    glen_counters(&mut s, second, bolt);
    let opponent_hand = s.zone_size(1, ZoneType::Hand);
    let my_hand = s.zone_size(0, ZoneType::Hand);
    resolve_everything(&mut s);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        my_hand + 1,
        "only the first counter draws"
    );
    assert_eq!(s.zone_size(1, ZoneType::Hand), opponent_hand);
    assert_eq!(s.game().state.players[1].life, 20, "the Bolt was countered");
}

/// CR 101.2: Hexing Squelcher's controller's spells cannot be countered, but
/// Glen Elendra Guardian may still target one, and its controller still draws.
#[test]
fn hexing_squelcher_makes_a_targeted_counter_do_nothing_but_still_draw() {
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&[
        "Glen Elendra Guardian",
        "Hexing Squelcher",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Hexing Squelcher");
    let glen = enter_shrunken(&mut s, "Glen Elendra Guardian");
    let bolt = bolt_on_the_stack(&mut s);
    glen_counters(&mut s, glen, bolt);
    let my_hand = s.zone_size(0, ZoneType::Hand);
    resolve_everything(&mut s);
    assert_eq!(s.game().state.players[1].life, 17, "the Bolt resolved");
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        my_hand + 1,
        "its controller still draws"
    );
}

/// Damage stays marked until cleanup (CR 120.6): a tapped creature kept alive
/// by Adept Watershaper with lethal damage dies when the Watershaper does.
#[test]
fn adept_watershaper_survivor_with_lethal_damage_dies_when_it_leaves() {
    use crate::support::play::bolt;
    let mut s = five_color_setup(&["Adept Watershaper", "Gray Ogre", "Lightning Bolt"]);
    let shaper = s.force_permanent_on_battlefield(0, "Adept Watershaper");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    s.game_mut().state.permanents[ogre].as_mut().unwrap().damage = 2;
    bolt(&mut s, ogre);
    settle(&mut s);
    assert!(
        s.game().state.permanents[ogre].is_some(),
        "indestructible while tapped"
    );
    bolt(&mut s, shaper);
    settle(&mut s);
    bolt(&mut s, shaper);
    settle(&mut s);
    assert!(s.game().state.permanents[shaper].is_none());
    assert!(
        s.game().state.permanents[ogre].is_none(),
        "its marked damage is still lethal"
    );
}

/// A noncreature Elemental still triggers Champion of the Path, and its power
/// is zero, so it deals no damage.
#[test]
fn champion_of_the_path_noncreature_elemental_deals_no_damage() {
    use crate::support::play::enter_and_settle;
    let mut s = five_color_unfunded_setup(&["Champion of the Path", "Stalactite Dagger"]);
    s.force_permanent_on_battlefield(0, "Champion of the Path");
    let before = s.game().state.players[1].life;
    enter_and_settle(&mut s, "Stalactite Dagger");
    resolve_everything(&mut s);
    // Both the Dagger and its 1/1 Changeling token trigger Champion; only the
    // token's power is dealt.
    assert_eq!(s.game().state.players[1].life, before - 1);
}

/// CR 603.3b: an evoked Incarnation's own enters trigger and the evoke
/// sacrifice trigger belong to one controller, who orders them; both orders
/// leave the same board.
#[test]
fn evoked_incarnation_controller_orders_its_enters_and_sacrifice_triggers() {
    use crate::support::play::fork_stepping;
    let mut s = five_color_setup(&["Catharsis"]);
    cast_incarnation(&mut s, "Catharsis", true, "WW");
    pass_until(&mut s, ActionSpaceKind::OrderTriggers);
    assert_eq!(s.action_space().actions.len(), 2);
    for order in 0..2 {
        let mut branch = fork_stepping(&s, order);
        resolve_everything(&mut branch);
        assert!(branch
            .battlefield_permanents_named(0, "Catharsis")
            .is_empty());
        assert_eq!(
            branch
                .battlefield_permanents_named(0, "Kithkin Token")
                .len(),
            2
        );
    }
}

/// CR 603.3b: two landfall triggers from two Sapling Nurseries may be put on
/// the stack in either order.
#[test]
fn two_sapling_nurseries_let_their_controller_order_landfall_triggers() {
    use crate::support::play::{fork_stepping, play_land};
    let mut s = five_color_setup(&["Sapling Nursery", "Forest"]);
    let first = s.force_permanent_on_battlefield(0, "Sapling Nursery");
    let second = s.force_permanent_on_battlefield(0, "Sapling Nursery");
    assert_ne!(first, second);
    play_land(&mut s, "Forest");
    pass_until(&mut s, ActionSpaceKind::OrderTriggers);
    assert_eq!(s.action_space().actions.len(), 2);
    for order in 0..2 {
        let mut branch = fork_stepping(&s, order);
        resolve_everything(&mut branch);
        assert_eq!(
            branch
                .battlefield_permanents_named(0, "Treefolk Token")
                .len(),
            2
        );
    }
}

/// CR 603.10a: Heirloom Auntie looks back at creatures dying with it, so one
/// sweeper that kills her and two other creatures queues a trigger for each.
#[test]
fn heirloom_auntie_triggers_for_each_creature_dying_with_it() {
    use crate::support::play::cast;
    let mut s = five_color_setup(&["Heirloom Auntie", "Gray Ogre", "Day of Judgment"]);
    enter_shrunken(&mut s, "Heirloom Auntie");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Day of Judgment");
    pay_rest(&mut s);
    s.pass_priority();
    s.pass_priority();
    while s.action_space().kind == ActionSpaceKind::OrderTriggers {
        s.step_action(0);
    }
    assert!(s
        .battlefield_permanents_named(0, "Heirloom Auntie")
        .is_empty());
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "only the controller's other creature counts for Auntie"
    );
}

/// Cast Omni-Changeling and answer its copy prompt with `target`.
fn omni_copies(s: &mut Scenario, target: PermanentId) -> PermanentId {
    use crate::support::game::move_to_hand;
    let omni = move_to_hand(s, "Omni-Changeling");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "3UU");
    cast_card(s, omni);
    pay_rest(s);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(target)));
    settle(s);
    crate::support::inspect::permanent_of(s, omni).expect("the copy stays on the battlefield")
}

/// CR 707.2: a copy takes copiable values only: printed characteristics, not
/// counters.
#[test]
fn omni_changeling_copies_printed_values_not_counters() {
    use crate::support::game::set_counters;
    let mut s = five_color_setup(&["Omni-Changeling", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    assert_eq!(power_of(&s, ogre), 4);
    let copy = omni_copies(&mut s, ogre);
    assert_eq!(power_of(&s, copy), 2);
}

/// CR 707.2: copying a token copies what its creating effect set, so the copy
/// is a 1/1 Shapeshifter.
#[test]
fn omni_changeling_copying_a_token_uses_the_tokens_original_characteristics() {
    use crate::support::play::enter_and_settle;
    let mut s = five_color_setup(&["Omni-Changeling", "Stalactite Dagger"]);
    enter_and_settle(&mut s, "Stalactite Dagger");
    resolve_everything(&mut s);
    let token = *s
        .battlefield_permanents_named(0, "Shapeshifter Token")
        .first()
        .expect("the Dagger made a token");
    let copy = omni_copies(&mut s, token);
    assert_eq!(power_of(&s, copy), 1);
    assert!(s.game().characteristics(copy).has_subtype("Shapeshifter"));
}

/// CR 707.2: copying a copy yields the first copy's copiable values.
#[test]
fn omni_changeling_copying_a_copy_yields_the_copied_values() {
    let mut s = five_color_setup(&["Omni-Changeling", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let first = omni_copies(&mut s, ogre);
    let second = omni_copies(&mut s, first);
    assert_eq!(power_of(&s, second), 2);
    assert!(crate::support::inspect::keywords(&s, second)
        .has(managym::state::card::Keyword::Changeling));
}

/// CR 707.2, 614.12: the copy's enters ability triggers because it entered as
/// that creature.
#[test]
fn omni_changeling_copy_triggers_the_copied_enters_ability() {
    let mut s = five_color_setup(&["Omni-Changeling", "Mistmeadow Council"]);
    let council = s.force_permanent_on_battlefield(1, "Mistmeadow Council");
    let hand = crate::support::inspect::hand(&s, 0).len();
    omni_copies(&mut s, council);
    resolve_everything(&mut s);
    // Omni-Changeling came and went; the copied trigger draws one card.
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), hand + 1);
}

/// Cast Kindle the Inner Flame at `target` from hand and resolve it.
fn kindle_copies(s: &mut Scenario, target: PermanentId) {
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "3R");
    let kindle = force_new_card_in_hand(s, 0, "Kindle the Inner Flame");
    cast_card(s, kindle);
    assert!(s.choose_target(Target::Permanent(target)));
    spend_colorless(s);
    resolve_everything(s);
}

/// CR 707.2: the token copies printed values; the original's counters are not copied.
#[test]
fn kindle_the_inner_flame_token_copies_printed_values_not_counters() {
    use crate::support::game::set_counters;
    let mut s = five_color_setup(&["Kindle the Inner Flame", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    kindle_copies(&mut s, ogre);
    let mut powers: Vec<_> = s
        .battlefield_permanents_named(0, "Gray Ogre")
        .into_iter()
        .map(|id| power_of(&s, id))
        .collect();
    powers.sort();
    assert_eq!(powers, [2, 3]);
}

/// CR 707.2: the token copy enters, so the copied enters ability triggers.
#[test]
fn kindle_the_inner_flame_copy_triggers_the_copied_enters_ability() {
    let mut s = five_color_setup(&["Kindle the Inner Flame", "Mistmeadow Council"]);
    let council = s.force_permanent_on_battlefield(0, "Mistmeadow Council");
    let hand = crate::support::inspect::hand(&s, 0).len();
    kindle_copies(&mut s, council);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), hand + 1);
}

/// CR 707.2: copying a token copies what its creating effect set.
#[test]
fn kindle_the_inner_flame_copying_a_token_uses_the_creating_effects_characteristics() {
    use crate::support::play::enter_and_settle;
    let mut s = five_color_setup(&["Kindle the Inner Flame", "Stalactite Dagger"]);
    enter_and_settle(&mut s, "Stalactite Dagger");
    resolve_everything(&mut s);
    let token = s.battlefield_permanents_named(0, "Shapeshifter Token")[0];
    kindle_copies(&mut s, token);
    let tokens = s.battlefield_permanents_named(0, "Shapeshifter Token");
    assert_eq!(tokens.len(), 2);
    assert!(tokens.iter().all(|id| power_of(&s, *id) == 1));
}

/// CR 616.1: when two replacement effects change the same damage, its
/// recipient's controller orders them. Collective Inferno doubles an Ogre's
/// damage and Daunting Defender prevents 1 to a Cleric: 2 doubled then
/// prevented is 3 and kills the 3/3, prevented then doubled is 2.
#[test]
fn collective_inferno_and_damage_prevention_are_ordered_by_the_damaged_players_controller() {
    use crate::support::play::{attack_with, fork_stepping};
    use managym::flow::{decision::Decision, turn::StepKind};
    let mut s = five_color_setup(&["Collective Inferno", "Gray Ogre", "Daunting Defender"]);
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, attacker);
    let cleric = s.force_permanent_on_battlefield(1, "Daunting Defender");
    s.advance_to_active_step(0, StepKind::Main);
    cast_choosing_type(&mut s, "Collective Inferno", "Ogre");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, attacker);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    s.declare_block();
    for _ in 0..20 {
        if matches!(
            s.game()
                .state
                .suspended_decision
                .as_ref()
                .map(|d| &d.decision),
            Some(Decision::OrderReplacement { .. })
        ) {
            break;
        }
        s.advance_default_action();
    }
    assert!(matches!(
        s.game()
            .state
            .suspended_decision
            .as_ref()
            .map(|d| &d.decision),
        Some(Decision::OrderReplacement { .. })
    ));
    assert_eq!(
        s.action_space().player,
        Some(managym::state::game_object::PlayerId(1))
    );
    // The 3/3 Cleric dies to 3 damage and survives 2.
    let mut survives = Vec::new();
    for pick in 0..2 {
        let mut branch = fork_stepping(&s, pick);
        branch.advance_to_active_step(0, StepKind::PostcombatMain);
        survives.push(branch.game().state.permanents[cleric].is_some());
    }
    survives.sort();
    assert_eq!(survives, [false, true]);
}

/// CR 510.4: a Giant that loses double strike after the first-strike damage
/// step deals no regular combat damage.
#[test]
fn boldwyr_aggressor_leaving_after_first_strike_damage_ends_the_giants_second_hit() {
    use crate::support::play::attack_with;
    use managym::flow::turn::StepKind;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Boldwyr Aggressor", "Hill Giant", "Gigantosaurus"]);
    let aggressor = s.force_permanent_on_battlefield(0, "Boldwyr Aggressor");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    clear_summoning_sickness(&mut s, giant);
    let blocker = s.force_permanent_on_battlefield(1, "Gigantosaurus");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, giant);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    s.declare_block();
    s.advance_until(
        |s| {
            s.game().state.permanents[blocker]
                .as_ref()
                .is_some_and(|p| p.damage > 0)
        },
        "first-strike damage is dealt".into(),
    );
    assert_eq!(
        s.game().state.permanents[blocker].as_ref().unwrap().damage,
        3
    );
    let object = s.game().state.permanents[aggressor]
        .as_ref()
        .unwrap()
        .object;
    s.game_mut().move_object(object, ZoneType::Graveyard);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert_eq!(
        s.game().state.permanents[blocker].as_ref().unwrap().damage,
        3
    );
}

/// CR 601.2, 117.1: a card exiled by Sizzling Changeling is played under its
/// normal timing and cost: a creature needs its mana and a main phase of its
/// controller's own turn.
#[test]
fn sizzling_changeling_exiled_card_keeps_its_normal_cost_and_timing() {
    use crate::support::{game::pin_library_top, play::bolt};
    use managym::state::{game_object::PlayerId, zone::ZoneType};
    let mut s = five_color_unfunded_setup(&["Sizzling Changeling", "Lightning Bolt", "Gray Ogre"]);
    let changeling = s.force_permanent_on_battlefield(0, "Sizzling Changeling");
    pin_library_top(&mut s, 0, &["Gray Ogre"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    bolt(&mut s, changeling);
    settle(&mut s);
    resolve_everything(&mut s);
    let exiled = *s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))
        .last()
        .expect("the top card was exiled");
    assert!(!castable(&mut s, exiled), "it still costs {{2}}{{R}}");
    s.set_player_mana_pool(0, "2R");
    assert!(castable(&mut s, exiled));
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "2R");
    assert!(
        !castable(&mut s, exiled),
        "a creature is not castable on the opponent's turn"
    );
}

/// CR 601.2f-h: Sunderflock's cost is fixed when it is announced, so tapping
/// the Elemental that reduced it for mana does not change the price, and the
/// reduction removes generic mana only.
#[test]
fn sunderflock_pays_its_reduced_total_even_by_tapping_the_reducing_elemental() {
    use crate::support::game::move_to_hand;
    let mut s = five_color_unfunded_setup(&["Sunderflock", "Flamebraider"]);
    let braider = s.force_permanent_on_battlefield(0, "Flamebraider");
    clear_summoning_sickness(&mut s, braider);
    for _ in 0..5 {
        s.force_permanent_on_battlefield(0, "Island");
    }
    let flock = move_to_hand(&mut s, "Sunderflock");
    // {7}{U}{U} less Flamebraider's mana value: 5 Islands plus its two mana pay it.
    assert!(can_cast(&s, flock));
    cast_card(&mut s, flock);
    // Payment completed in the cast action: the caster, not the opponent,
    // first receives priority with the fully paid spell on the stack.
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(
        s.action_space().player,
        Some(managym::state::game_object::PlayerId(0))
    );
    assert!(tapped(&s, braider));
    top_spell(&s);
    resolve_everything(&mut s);
    let permanent = crate::support::inspect::permanent_of(&s, flock).expect("Sunderflock entered");
    assert_eq!(
        crate::support::inspect::observed(&s, permanent).mana_value(),
        9
    );
}

/// CR 202.3e: an {X} in the mana cost of a permanent counts as 0, so a
/// battlefield Magma Pummeler ({X}{R}{R}) is an Elemental of mana value 2 and
/// reduces Sunderflock by {2}.
#[test]
fn sunderflock_counts_x_as_zero_for_an_elemental_on_the_battlefield() {
    use crate::support::game::move_to_hand;
    let mut s = five_color_unfunded_setup(&["Sunderflock", "Magma Pummeler"]);
    // Entered with X=0 counters it would die as a 0/0; one counter keeps it alive.
    let pummeler = s.force_permanent_on_battlefield(0, "Magma Pummeler");
    crate::support::game::set_counters(&mut s, pummeler, CounterKind::PlusOnePlusOne, 1);
    // {7}{U}{U} less 2 is 7 mana: six Islands are one short, seven suffice.
    for _ in 0..6 {
        s.force_permanent_on_battlefield(0, "Island");
    }
    let short = move_to_hand(&mut s, "Sunderflock");
    assert!(!can_cast(&s, short));
    s.force_permanent_on_battlefield(0, "Island");
    let flock = move_to_hand(&mut s, "Sunderflock");
    assert!(can_cast(&s, flock));
}

/// CR 510.1c, 616: damage a blocked attacker assigns is divided first and
/// Collective Inferno doubles each assigned amount afterward: a 2-power Ogre
/// kills the 3/3 it is blocked by.
#[test]
fn collective_inferno_doubles_the_damage_a_blocked_attacker_assigned() {
    use crate::support::play::attack_with;
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Collective Inferno", "Gray Ogre", "Hill Giant"]);
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, attacker);
    let blocker = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.advance_to_active_step(0, StepKind::Main);
    cast_choosing_type(&mut s, "Collective Inferno", "Ogre");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, attacker);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    s.declare_block();
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(
        s.game().state.permanents[blocker].is_none(),
        "4 damage kills a 3/3"
    );
}

/// Gray Ogre (with `granted` keywords on top of wither) attacks into `blocker`
/// owned by player 1; stops in the postcombat main.
fn wither_clash(
    granted: &[managym::state::card::Keyword],
    blocker: &str,
    blocker_indestructible: bool,
) -> (Scenario, PermanentId, PermanentId) {
    wither_clash_after(granted, blocker, blocker_indestructible, &[], |_| {})
}

/// `wither_clash` with `extra` catalog cards in the deck and `precombat`
/// run in player 0's precombat main phase.
fn wither_clash_after(
    granted: &[managym::state::card::Keyword],
    blocker: &str,
    blocker_indestructible: bool,
    extra: &[&str],
    precombat: impl FnOnce(&mut Scenario),
) -> (Scenario, PermanentId, PermanentId) {
    use crate::support::{game::until_end_of_turn, play::attack_with};
    use managym::flow::turn::StepKind;
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
    };
    let mut cards = vec!["Gray Ogre", blocker];
    cards.extend_from_slice(extra);
    let mut s = five_color_setup(&cards);
    let attacker = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, attacker);
    let mut keywords = vec![Keyword::Wither];
    keywords.extend_from_slice(granted);
    until_end_of_turn(
        &mut s,
        attacker,
        Modification::AddKeywords(Keywords::of(&keywords)),
    );
    let blocker = s.force_permanent_on_battlefield(1, blocker);
    if blocker_indestructible {
        until_end_of_turn(
            &mut s,
            blocker,
            Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
        );
    }
    s.advance_to_active_step(0, StepKind::Main);
    precombat(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, attacker);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    s.declare_block();
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    (s, attacker, blocker)
}

/// CR 702.2c + 702.80a: wither damage is still damage, so deathtouch destroys
/// a creature that took a single -1/-1 counter's worth.
#[test]
fn wither_with_deathtouch_destroys_the_creature_it_shrinks() {
    use managym::state::card::Keyword;
    let (s, _, blocker) = wither_clash(&[Keyword::Deathtouch], "Gigantosaurus", false);
    assert!(s.game().state.permanents[blocker].is_none());
}

/// CR 702.15b: lifelink gains life equal to the damage dealt even when that
/// damage became -1/-1 counters.
#[test]
fn wither_with_lifelink_gains_life_for_counters_dealt() {
    use managym::state::card::Keyword;
    let (s, _, blocker) = wither_clash(&[Keyword::Lifelink], "Gigantosaurus", false);
    assert_eq!(counters_of(&s, blocker, CounterKind::MinusOneMinusOne), 2);
    assert_eq!(s.game().state.players[0].life, 20 + 2);
}

/// CR 704.5f: toughness 0 or less kills an indestructible creature; wither's
/// counters can take it there where marked damage never would.
#[test]
fn wither_kills_an_indestructible_blocker_at_zero_toughness() {
    let (s, _, blocker) = wither_clash(&[], "Bear Cub", true);
    assert!(s.game().state.permanents[blocker].is_none());
}

/// CR 702.80a + 615: damage prevention applies before wither turns the rest
/// into counters; Daunting Defender prevents 1 of the Ogre's 2.
#[test]
fn wither_damage_is_prevented_before_it_becomes_counters() {
    let (s, _, blocker) = wither_clash_after(&[], "Daunting Defender", false, &[], |_| {});
    assert_eq!(counters_of(&s, blocker, CounterKind::MinusOneMinusOne), 1);
    assert_eq!(
        s.game().state.permanents[blocker].as_ref().unwrap().damage,
        0
    );
}

/// CR 616.1 + 702.80a: Collective Inferno doubles the Ogre's damage, and the
/// doubled amount is what becomes -1/-1 counters.
#[test]
fn wither_damage_doubled_by_collective_inferno_places_doubled_counters() {
    let (s, _, blocker) =
        wither_clash_after(&[], "Gigantosaurus", false, &["Collective Inferno"], |s| {
            cast_choosing_type(s, "Collective Inferno", "Ogre")
        });
    assert_eq!(counters_of(&s, blocker, CounterKind::MinusOneMinusOne), 4);
    assert_eq!(
        s.game().state.permanents[blocker].as_ref().unwrap().damage,
        0
    );
}

/// CR 614.16 + 702.80a: wither counters from noncombat damage are placed by
/// an effect, so Doubling Season doubles them; combat wither damage (a
/// combat-damage event, not an effect) is not doubled.
#[test]
fn noncombat_wither_damage_is_doubled_by_doubling_season() {
    use crate::support::game::until_end_of_turn;
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
    };
    let mut s = five_color_setup(&["Bite Down", "Gray Ogre", "Gigantosaurus", "Doubling Season"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::AddKeywords(Keywords::of(&[Keyword::Wither])),
    );
    let victim = s.force_permanent_on_battlefield(1, "Gigantosaurus");
    s.force_permanent_on_battlefield(1, "Doubling Season");
    let bite = force_new_card_in_hand(&mut s, 0, "Bite Down");
    cast_card(&mut s, bite);
    s.choose_target_named("Gray Ogre");
    s.choose_target_named("Gigantosaurus");
    settle(&mut s);
    assert_eq!(counters_of(&s, victim, CounterKind::MinusOneMinusOne), 4);
    assert_eq!(
        s.game().state.permanents[victim].as_ref().unwrap().damage,
        0
    );
}

#[test]
fn combat_wither_damage_is_not_doubled_by_doubling_season() {
    let (s, _, blocker) =
        wither_clash_after(&[], "Gigantosaurus", false, &["Doubling Season"], |s| {
            s.force_permanent_on_battlefield(1, "Doubling Season");
        });
    assert_eq!(counters_of(&s, blocker, CounterKind::MinusOneMinusOne), 2);
}

/// CR 510.4: a first-strike wither attacker shrinks the blocker before the
/// regular damage step, so the blocker hits back with reduced power.
#[test]
fn first_strike_wither_reduces_the_blockers_power_before_it_deals_damage() {
    use managym::state::card::Keyword;
    let (s, attacker, blocker) = wither_clash(&[Keyword::FirstStrike], "Hill Giant", false);
    assert_eq!(counters_of(&s, blocker, CounterKind::MinusOneMinusOne), 2);
    assert_eq!(
        s.game().state.permanents[attacker].as_ref().unwrap().damage,
        1,
        "the 3/3 giant, shrunk to 1/1, deals only 1 back"
    );
}

/// Abigale's replaced abilities stay lost after Abigale leaves, while
/// abilities the creature gains afterward are kept (CR 613.1f, 611.2c).
#[test]
fn abigale_loss_persists_after_she_leaves_and_later_abilities_are_kept() {
    use crate::support::{game::until_end_of_turn, inspect::keywords};
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
    };
    let mut s = five_color_setup(&["Abigale, Eloquent First-Year", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::AddKeywords(Keywords::of(&[Keyword::Haste])),
    );
    let abigale = crate::support::game::move_to_hand(&mut s, "Abigale, Eloquent First-Year");
    cast_card(&mut s, abigale);
    pay_rest(&mut s);
    crate::support::play::resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);
    assert!(!keywords(&s, ogre).has(Keyword::Haste), "abilities lost");
    let abigale_permanent = s.battlefield_permanents_named(0, "Abigale, Eloquent First-Year")[0];
    let abigale_object = s.game().state.permanents[abigale_permanent]
        .as_ref()
        .unwrap()
        .object;
    crate::support::play::move_and_settle(
        &mut s,
        abigale_object,
        managym::state::zone::ZoneType::Graveyard,
    );
    assert!(
        !keywords(&s, ogre).has(Keyword::Haste),
        "loss outlasts Abigale"
    );
    assert!(keywords(&s, ogre).has(Keyword::Flying), "counters stay");
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
    );
    assert!(keywords(&s, ogre).has(Keyword::Trample), "later gain kept");
}

/// Nightmare Sower shrinks a creature when its controller casts a spell on an
/// opponent's turn, and stays quiet on its controller's own turn.
#[test]
fn nightmare_sower_triggers_only_on_spells_cast_during_an_opponents_turn() {
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Nightmare Sower", "Gigantosaurus", "Lightning Bolt"]);
    s.force_permanent_on_battlefield(0, "Nightmare Sower");
    let ogre = s.force_permanent_on_battlefield(1, "Gigantosaurus");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "R");
    let own_turn = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, own_turn);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::MinusOneMinusOne), 0);

    s.advance_to_active_step(1, StepKind::Main);
    s.pass_priority();
    s.set_player_mana_pool(0, "R");
    let theirs = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, theirs);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::MinusOneMinusOne), 1);
}

/// Flitterwing Nuisance's delayed trigger draws when any creature its
/// controller controls deals combat damage to a player this turn.
#[test]
fn flitterwing_nuisance_draws_when_a_creature_deals_combat_damage_to_a_player() {
    use crate::support::play::attack_with;
    use managym::flow::turn::StepKind;
    let mut s = five_color_setup(&["Flitterwing Nuisance", "Gray Ogre"]);
    let faerie = enter_shrunken(&mut s, "Flitterwing Nuisance");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::Main);
    spend_ability(&mut s, faerie, 0, "UUU", None);
    let hand = crate::support::inspect::hand(&s, 0).len();
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    resolve_everything(&mut s);
    assert_eq!(crate::support::inspect::hand(&s, 0).len(), hand + 1);
}

/// CR 118.9c: an evoked spell keeps its printed mana value (6 for Catharsis),
/// so Spell Snare, which counters a spell of mana value 2, cannot target it
/// even though only two mana was spent.
#[test]
fn evoked_incarnation_keeps_its_printed_mana_value_against_spell_snare() {
    let mut s = five_color_setup(&["Catharsis", "Spell Snare"]);
    cast_incarnation(&mut s, "Catharsis", true, "WW");
    s.set_player_mana_pool(0, "U");
    let snare = crate::support::game::move_to_hand(&mut s, "Spell Snare");
    assert!(!castable(&mut s, snare));
}

/// Flashback's behold cost asks for three picks across hand and battlefield;
/// no object may be chosen twice, and the picks are not exiled (plain behold).
#[test]
fn kindle_the_inner_flame_flashback_beholds_three_distinct_elementals() {
    use crate::support::game::plant_in_graveyard;
    let mut s = five_color_unfunded_setup(&["Kindle the Inner Flame", "Changeling Wayfinder"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let kindle = plant_in_graveyard(&mut s, 0, "Kindle the Inner Flame");
    let board = s.force_permanent_on_battlefield(0, "Changeling Wayfinder");
    let hand_a = force_new_card_in_hand(&mut s, 0, "Changeling Wayfinder");
    let hand_b = force_new_card_in_hand(&mut s, 0, "Changeling Wayfinder");
    s.set_player_mana_pool(0, "RR");
    cast_card(&mut s, kindle);
    let mut picked = Vec::new();
    while picked.len() < 3 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            choose(&mut s, |a| !matches!(a, Action::Decline { .. }));
            continue;
        }
        assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
        let offered = crate::support::inspect::offered_cards(&s);
        assert!(picked.iter().all(|p| !offered.contains(p)), "no repeats");
        let pick = offered[0];
        picked.push(pick);
        select_card(&mut s, pick);
    }
    let _ = (board, hand_a, hand_b);
    assert_eq!(picked.len(), 3);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(
        crate::support::inspect::hand(&s, 0).len(),
        2,
        "beholding exiles nothing"
    );
}

/// Cast Blossombind from player 0's hand onto `target` and resolve its
/// enters trigger.
fn blossombind(s: &mut Scenario, target: PermanentId) {
    let aura = force_new_card_in_hand(s, 0, "Blossombind");
    cast_card(s, aura);
    assert!(s.choose_target(Target::Permanent(target)));
    resolve_everything(s);
}

/// Cast `name` from player 0's hand at `target` and resolve it.
fn cast_at(s: &mut Scenario, name: &str, target: PermanentId) {
    let spell = force_new_card_in_hand(s, 0, name);
    cast_card(s, spell);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(target)));
    }
    resolve_everything(s);
}

/// Blossombind taps on entry, keeps the counters already there, and stops
/// every later counter of any kind (ruling: existing counters remain).
#[test]
fn blossombind_taps_and_prohibits_new_counters() {
    use crate::support::game::set_counters;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Blossombind", "Blight Rot", "Honor", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 1);
    blossombind(&mut s, giant);

    assert!(tapped(&s, giant));
    assert!(s.game().cant_become_untapped(giant));
    cast_at(&mut s, "Blight Rot", giant);
    let hand = s.zone_size(0, ZoneType::Hand);
    cast_at(&mut s, "Honor", giant);
    assert_eq!(counters_of(&s, giant, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(counters_of(&s, giant, CounterKind::MinusOneMinusOne), 0);
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand + 1,
        "Honor still draws"
    );
}

/// CR 614.17c: a prohibited placement is not offered to counter doublers.
#[test]
fn blossombind_leaves_a_counter_doubler_nothing_to_replace() {
    let mut s = five_color_setup(&["Blossombind", "Doubling Season", "Honor", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Doubling Season");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    blossombind(&mut s, giant);
    cast_at(&mut s, "Honor", giant);
    assert_eq!(counters_of(&s, giant, CounterKind::PlusOnePlusOne), 0);
}

/// CR 118.3 ruling: a blight cost can't choose the enchanted creature, so with
/// no other creature the cost can't be paid.
#[test]
fn blossombind_creature_cannot_pay_a_blight_cost() {
    let mut s = five_color_setup(&["Blossombind", "Sting-Slinger", "Hill Giant"]);
    let slinger = s.force_permanent_on_battlefield(0, "Sting-Slinger");
    clear_summoning_sickness(&mut s, slinger);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    blossombind(&mut s, giant);
    assert!(can_activate(&s, slinger), "Sting-Slinger can blight itself");
    activate(&mut s, slinger, 0);
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        assert!(!crate::support::inspect::offered_cards(&s).contains(&card_of(&s, giant)));
        let own = card_of(&s, slinger);
        select_card(&mut s, own);
    }
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, slinger, CounterKind::MinusOneMinusOne), 1);
    assert_eq!(counters_of(&s, giant, CounterKind::MinusOneMinusOne), 0);

    let mut s = five_color_setup(&["Blossombind", "Sting-Slinger"]);
    let slinger = s.force_permanent_on_battlefield(0, "Sting-Slinger");
    clear_summoning_sickness(&mut s, slinger);
    blossombind(&mut s, slinger);
    assert!(!can_activate(&s, slinger));
}

/// CR 122.5: counters that can't be put on the destination stay on the source.
#[test]
fn blossombind_keeps_moved_counters_on_their_source() {
    use crate::support::play::activate_named;

    let mut s = five_color_setup(&["Blossombind", "Costume Closet", "Hill Giant"]);
    let closet = enter_battlefield(&mut s, "Costume Closet");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    blossombind(&mut s, giant);
    let before = counters_of(&s, closet, CounterKind::PlusOnePlusOne);
    assert!(before > 0);
    activate_named(&mut s, "Costume Closet", 0);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(giant)));
    }
    resolve_everything(&mut s);
    assert!(tapped(&s, closet), "the ability was activated");
    assert_eq!(counters_of(&s, closet, CounterKind::PlusOnePlusOne), before);
    assert_eq!(counters_of(&s, giant, CounterKind::PlusOnePlusOne), 0);
}

/// CR 120.3d ruling: wither damage to the enchanted creature is still dealt
/// (lifelink gains life) but places no counters and marks no damage.
#[test]
fn blossombind_takes_wither_damage_without_counters_or_marked_damage() {
    use crate::support::game::until_end_of_turn;
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
    };

    let mut s = five_color_setup(&["Blossombind", "Bite Down", "Hill Giant"]);
    let biter = s.force_permanent_on_battlefield(0, "Hill Giant");
    let bound = s.force_permanent_on_battlefield(1, "Hill Giant");
    blossombind(&mut s, bound);
    until_end_of_turn(
        &mut s,
        biter,
        Modification::AddKeywords(Keywords::of(&[Keyword::Wither, Keyword::Lifelink])),
    );
    let spell = force_new_card_in_hand(&mut s, 0, "Bite Down");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(biter)));
    assert!(s.choose_target(Target::Permanent(bound)));
    resolve_everything(&mut s);

    s.assert_life(0, 23);
    let bound_now = s.game().state.permanents[bound]
        .as_ref()
        .expect("no damage is marked");
    assert_eq!(bound_now.damage, 0);
    assert_eq!(counters_of(&s, bound, CounterKind::MinusOneMinusOne), 0);
}

/// CR 118.3, 606.4: a creature planeswalker that can't have counters put on
/// it can't pay a plus loyalty cost, but still pays a minus one.
#[test]
fn blossombind_creature_planeswalker_cannot_pay_a_plus_loyalty_cost() {
    use managym::state::card::CardType;

    let mut s = five_color_setup(&[
        "Blossombind",
        "Ajani, Caller of the Pride",
        "Savannah Lions",
    ]);
    s.force_permanent_on_battlefield(0, "Savannah Lions");
    let ajani = s.force_permanent_on_battlefield(0, "Ajani, Caller of the Pride");
    set_counters(&mut s, ajani, CounterKind::Loyalty, 4);
    set_counters(&mut s, ajani, CounterKind::PlusOnePlusOne, 2);
    until_end_of_turn(
        &mut s,
        ajani,
        Modification::AddTypes(vec![CardType::Creature]),
    );
    let offered = |s: &Scenario, index| {
        has_action(s, |a| {
            matches!(a, Action::ActivateAbility { permanent, ability_index, .. }
                if *permanent == ajani && *ability_index == index)
        })
    };
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(offered(&s, 0));
    blossombind(&mut s, ajani);
    assert!(!offered(&s, 0), "+1 can't be paid");
    assert!(offered(&s, 1), "−3 can");
}

/// Mornsong Aria stops spell draws and life gain for both players; the rest of
/// the instruction still happens, and an empty library loses nobody the game.
#[test]
fn mornsong_aria_stops_draws_and_life_gain() {
    use crate::support::game::until_end_of_turn;
    use crate::support::play::attack_with;
    use managym::{
        flow::turn::StepKind,
        state::{
            card::{Keyword, Keywords},
            effect::Modification,
            zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&[
        "Mornsong Aria",
        "Divination",
        "Hill Giant",
        "Honor",
        "Eruth, Tormented Prophet",
    ]);
    s.force_permanent_on_battlefield(1, "Mornsong Aria");
    let spell = force_new_card_in_hand(&mut s, 0, "Divination");
    let library = s.zone_size(0, ZoneType::Library);
    cast_card(&mut s, spell);
    resolve_everything(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Library), library);
    assert_eq!(s.zone_size(0, ZoneType::Hand), 0);
    s.game_mut().draw_cards(PlayerId(1), 1);
    assert_eq!(s.zone_size(1, ZoneType::Hand), 0);

    // A draw replacement has no draw to replace (CR 614.17c).
    s.force_permanent_on_battlefield(0, "Eruth, Tormented Prophet");
    let (exiled, library) = (
        s.zone_size(0, ZoneType::Exile),
        s.zone_size(0, ZoneType::Library),
    );
    s.game_mut().draw_cards(PlayerId(0), 1);
    assert_eq!(s.zone_size(0, ZoneType::Exile), exiled);
    assert_eq!(s.zone_size(0, ZoneType::Library), library);

    // The rest of a drawing spell still happens.
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    cast_at(&mut s, "Honor", giant);
    assert_eq!(counters_of(&s, giant, CounterKind::PlusOnePlusOne), 1);
    assert_eq!(s.zone_size(0, ZoneType::Hand), 0);

    // No draw from an empty library, so nobody loses for it (CR 704.5b).
    empty_library(&mut s, 1);
    s.game_mut().draw_cards(PlayerId(1), 1);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    assert!(!s.game().is_game_over());

    // A lifelink attacker still deals its damage and gains nothing.
    let attacker = s.force_permanent_on_battlefield(0, "Hill Giant");
    clear_summoning_sickness(&mut s, attacker);
    until_end_of_turn(
        &mut s,
        attacker,
        Modification::AddKeywords(Keywords::of(&[Keyword::Lifelink])),
    );
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, attacker);
    s.advance_to_step(StepKind::EndOfCombat);
    s.assert_life(1, 17);
    s.assert_life(0, 20);
}

/// CR 603.2, 701.23b: in each draw step that player loses 3 life and must take
/// one card, which the opponent doesn't see; no card is drawn.
#[test]
fn mornsong_aria_searches_in_each_draw_step() {
    use crate::support::inspect::offered_cards;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Mornsong Aria"]);
    s.force_permanent_on_battlefield(0, "Mornsong Aria");
    for player in [1, 0] {
        let hand = s.zone_size(player, ZoneType::Hand);
        let library = s.zone_size(player, ZoneType::Library);
        s.advance_until(
            |s| s.action_space().kind == ActionSpaceKind::LookAndSelect,
            "the draw-step search".to_string(),
        );
        assert_eq!(s.action_space().player, Some(PlayerId(player)));
        assert!(!has_action(&s, |a| matches!(a, Action::Decline { .. })));
        let card = offered_cards(&s)[0];
        select_card(&mut s, card);
        resolve_everything(&mut s);
        assert_eq!(s.zone_size(player, ZoneType::Hand), hand + 1);
        assert_eq!(s.zone_size(player, ZoneType::Library), library - 1);
        s.assert_life(player, 17);
        let seen = Observation::for_player(s.game(), PlayerId(1 - player));
        assert!(seen.opponent.known_hand.is_empty());
        assert!(seen.opponent.known_library.is_empty());
    }

    // An empty library still costs 3 life and loses nobody the game.
    empty_library(&mut s, 1);
    s.advance_to_active_step(1, StepKind::Draw);
    resolve_everything(&mut s);
    s.assert_life(1, 14);
    assert!(!s.game().is_game_over());
}

fn empty_library(s: &mut Scenario, player: usize) {
    for object in library(s, player) {
        s.game_mut().move_object(object, ZoneType::Graveyard);
    }
}

fn pt(s: &Scenario, id: PermanentId) -> (i32, i32) {
    s.game().characteristics(id).pt()
}

/// Finish the current turn's end step triggers, from before that step.
fn resolve_end_step(s: &mut Scenario) {
    s.advance_to_step(StepKind::End);
    resolve_everything(s);
}

/// "Another creature entered": the Outrider's own entry doesn't count, an
/// opponent's creature doesn't either, and a creature of yours still counts
/// after it leaves (CR 400.7).
#[test]
fn bristlebane_outrider_grows_after_another_creature_enters() {
    let mut s = five_color_setup(&["Bristlebane Outrider", "Hill Giant", "Savannah Lions"]);
    let outrider = enter_and_settle(&mut s, "Bristlebane Outrider");
    let outrider = s.game().state.permanent_of(outrider).unwrap();
    assert_eq!(pt(&s, outrider), (3, 5));

    move_from_library(&mut s, 1, "Hill Giant", ZoneType::Battlefield);
    assert_eq!(pt(&s, outrider), (3, 5));

    let lions = enter_battlefield(&mut s, "Savannah Lions");
    assert_eq!(pt(&s, outrider), (5, 5));
    let object = s.game().state.permanents[lions].as_ref().unwrap().object;
    move_and_settle(&mut s, object, ZoneType::Graveyard);
    assert_eq!(pt(&s, outrider), (5, 5));
}

/// Power 2 or less can't block it; a legal blocker stays blocking after its
/// power drops to 2 or less (ruling).
#[test]
fn bristlebane_outrider_stays_blocked_when_the_blocker_shrinks() {
    let mut s = five_color_setup(&["Bristlebane Outrider", "Hill Giant", "Savannah Lions"]);
    let outrider = s.force_permanent_on_battlefield(0, "Bristlebane Outrider");
    clear_summoning_sickness(&mut s, outrider);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let lions = s.force_permanent_on_battlefield(1, "Savannah Lions");
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, outrider);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    let may_block = |s: &Scenario, creature| {
        has_action(
            s,
            |a| matches!(a, Action::DeclareBlocker { blocker, attacker: Some(_), .. } if *blocker == creature),
        )
    };
    let mut blocked = false;
    while s.action_space().kind == ActionSpaceKind::DeclareBlocker {
        assert!(!may_block(&s, lions), "power 2 or less can't block");
        let block = may_block(&s, giant);
        blocked |= block;
        choose(&mut s, |a| match a {
            Action::DeclareBlocker {
                blocker, attacker, ..
            } => attacker.is_some() == (block && *blocker == giant),
            _ => false,
        });
    }
    assert!(blocked);
    until_end_of_turn(
        &mut s,
        giant,
        Modification::ModifyPt {
            power: -2,
            toughness: 0,
        },
    );
    s.advance_to_step(StepKind::EndOfCombat);
    s.assert_life(1, 20);
    assert_eq!(
        s.game().state.permanents[outrider].as_ref().unwrap().damage,
        1
    );
}

/// The intervening-if reads "another creature": the Farmer entering alone
/// does not trigger, and a creature entering during the end step is too late
/// (ruling).
#[test]
fn wary_farmer_surveils_only_if_another_creature_entered_before_the_end_step() {
    for companion in [false, true] {
        let mut s = five_color_setup(&["Wary Farmer", "Hill Giant"]);
        enter_and_settle(&mut s, "Wary Farmer");
        if companion {
            enter_and_settle(&mut s, "Hill Giant");
        }
        s.advance_to_step(StepKind::End);
        assert_eq!(!s.game().state.stack_objects.is_empty(), companion);
        resolve_everything(&mut s);
        if !companion {
            enter_battlefield(&mut s, "Hill Giant");
            assert!(s.game().state.pending_triggers.is_empty());
            assert!(s.game().state.stack_objects.is_empty());
        }
    }
}

/// Three declared Merfolk attackers turn the anthem on for a Navigator that
/// flashes in afterwards, and it untaps the others; a dead attacker still
/// counts. Two attackers are not enough.
#[test]
fn deepway_navigator_counts_merfolk_that_attacked_this_turn() {
    for attacking in [2, 3] {
        let mut s = five_color_setup(&["Deepway Navigator", "Adept Watershaper"]);
        let merfolk: Vec<_> = (0..attacking)
            .map(|_| enter_battlefield(&mut s, "Adept Watershaper"))
            .collect();
        for &creature in &merfolk {
            clear_summoning_sickness(&mut s, creature);
        }
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with_group(&mut s, &merfolk);
        assert!(merfolk.iter().all(|&id| tapped(&s, id)));
        pass_until(&mut s, ActionSpaceKind::Priority);

        let navigator = enter_and_settle(&mut s, "Deepway Navigator");
        let navigator = s.game().state.permanent_of(navigator).unwrap();
        assert!(merfolk.iter().all(|&id| !tapped(&s, id)));
        let bonus = i32::from(attacking == 3);
        assert_eq!(pt(&s, navigator), (2 + bonus, 2));
        assert_eq!(pt(&s, merfolk[0]), (3 + bonus, 4));

        let dead = s.game().state.permanents[merfolk[1]]
            .as_ref()
            .unwrap()
            .object;
        move_and_settle(&mut s, dead, ZoneType::Graveyard);
        assert_eq!(pt(&s, navigator), (2 + bonus, 2));
    }
}

/// Any counter you put on a creature counts at either player's end step,
/// including counters it entered with. The opponent's counters, a counter on
/// a planeswalker, and one put during the end step itself don't (ruling).
#[test]
fn lasting_tarfire_burns_after_you_put_a_counter_on_a_creature() {
    let deck = [
        "Lasting Tarfire",
        "Brambleback Brute",
        "Chandra, Torch of Defiance",
    ];
    let setup = || {
        let mut s = five_color_setup(&deck);
        s.force_permanent_on_battlefield(0, "Lasting Tarfire");
        s
    };

    let mut s = setup();
    enter_and_settle(&mut s, "Brambleback Brute");
    resolve_end_step(&mut s);
    s.assert_life(1, 18);
    // The next turn has no counter yet.
    s.advance_to_step(StepKind::Upkeep);
    resolve_end_step(&mut s);
    s.assert_life(1, 18);
    // A counter put during the opponent's turn burns at their end step.
    s.advance_to_step(StepKind::Upkeep);
    s.advance_to_step(StepKind::Upkeep);
    enter_and_settle(&mut s, "Brambleback Brute");
    resolve_end_step(&mut s);
    s.assert_life(1, 16);

    let mut s = setup();
    move_from_library(&mut s, 1, "Brambleback Brute", ZoneType::Battlefield);
    enter_and_settle(&mut s, "Chandra, Torch of Defiance");
    resolve_end_step(&mut s);
    s.assert_life(1, 20);

    let mut s = setup();
    s.advance_to_step(StepKind::End);
    enter_and_settle(&mut s, "Brambleback Brute");
    resolve_everything(&mut s);
    s.assert_life(1, 20);
}

/// A counter Blossombind forbids was never put.
#[test]
fn lasting_tarfire_ignores_a_prohibited_counter() {
    let mut s = five_color_setup(&["Lasting Tarfire", "Blossombind", "Honor", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Lasting Tarfire");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    blossombind(&mut s, giant);
    let honor = force_new_card_in_hand(&mut s, 0, "Honor");
    cast_card(&mut s, honor);
    assert!(s.choose_target(Target::Permanent(giant)));
    resolve_everything(&mut s);
    resolve_end_step(&mut s);
    s.assert_life(1, 20);
}

/// X grows with each creature that entered this turn, keeps counting ones
/// that left, and starts over next turn; combat makes a Kithkin on your turn.
#[test]
fn kinbinding_counts_creatures_that_entered_this_turn() {
    let mut s = five_color_setup(&["Kinbinding", "Hill Giant", "Savannah Lions"]);
    let old = s.force_permanent_on_battlefield(0, "Hill Giant");
    s.force_permanent_on_battlefield(0, "Kinbinding");
    assert_eq!(pt(&s, old), (3, 3));
    let lions = enter_battlefield(&mut s, "Savannah Lions");
    assert_eq!(pt(&s, old), (4, 4));
    assert_eq!(pt(&s, lions), (3, 2));
    let object = s.game().state.permanents[lions].as_ref().unwrap().object;
    move_and_settle(&mut s, object, ZoneType::Graveyard);
    assert_eq!(pt(&s, old), (4, 4));

    s.advance_to_step(StepKind::BeginningOfCombat);
    resolve_everything(&mut s);
    let tokens = s.battlefield_permanents_named(0, "Kithkin Token");
    assert_eq!(tokens.len(), 1);
    // Lions and the token.
    assert_eq!(pt(&s, old), (5, 5));
    assert_eq!(pt(&s, tokens[0]), (3, 3));

    s.advance_to_step(StepKind::Upkeep);
    assert_eq!(pt(&s, old), (3, 3));
}

/// Six -1/-1 counters; each batch of permanent cards reaching your graveyard
/// removes one, instants remove none, and without a counter nothing triggers.
#[test]
fn moonshadow_loses_one_counter_per_batch_of_permanent_cards() {
    let mut s = five_color_setup(&[
        "Moonshadow",
        "Hill Giant",
        "Savannah Lions",
        "Day of Judgment",
        "Lightning Bolt",
        "Kinbinding",
    ]);
    let shadow = enter_and_settle(&mut s, "Moonshadow");
    let shadow = s.game().state.permanent_of(shadow).unwrap();
    let counters = |s: &Scenario| counters_of(s, shadow, CounterKind::MinusOneMinusOne);
    assert_eq!(counters(&s), 6);
    assert_eq!(pt(&s, shadow), (1, 1));

    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    resolve_everything(&mut s);
    assert_eq!(counters(&s), 6);

    // Indestructible keeps the Shadow through the wrath; the two other
    // creature cards arrive as one batch.
    until_end_of_turn(
        &mut s,
        shadow,
        Modification::AddKeywords(Keywords::of(&[Keyword::Indestructible])),
    );
    s.force_permanent_on_battlefield(0, "Hill Giant");
    s.force_permanent_on_battlefield(0, "Savannah Lions");
    let wrath = force_new_card_in_hand(&mut s, 0, "Day of Judgment");
    cast_card(&mut s, wrath);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(counters(&s), 5);

    // A token is not a card.
    s.force_permanent_on_battlefield(0, "Kinbinding");
    s.advance_to_step(StepKind::BeginningOfCombat);
    resolve_everything(&mut s);
    let token = s.battlefield_permanents_named(0, "Kithkin Token")[0];
    let token = s.game().state.permanents[token].as_ref().unwrap().object;
    move_and_settle(&mut s, token, ZoneType::Graveyard);
    assert_eq!(counters(&s), 5);

    set_counters(&mut s, shadow, CounterKind::MinusOneMinusOne, 0);
    move_from_library(&mut s, 0, "Hill Giant", ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(s.game().state.pending_triggers.is_empty());
}

/// The card is drawn only if a creature entered under your control this turn,
/// and not at all when the target is gone (ruling: illegal target).
#[test]
fn thoughtweft_charge_draws_only_after_a_creature_entered() {
    for entered in [false, true] {
        let mut s = five_color_setup(&["Thoughtweft Charge", "Hill Giant", "Savannah Lions"]);
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        if entered {
            enter_battlefield(&mut s, "Savannah Lions");
        }
        let charge = force_new_card_in_hand(&mut s, 0, "Thoughtweft Charge");
        let library = s.zone_size(0, ZoneType::Library);
        cast_card(&mut s, charge);
        assert!(s.choose_target(Target::Permanent(giant)));
        resolve_everything(&mut s);
        assert_eq!(pt(&s, giant), (6, 6));
        assert_eq!(
            s.zone_size(0, ZoneType::Library),
            library - usize::from(entered)
        );
    }
}

#[test]
fn thoughtweft_charge_with_a_lost_target_draws_nothing() {
    let mut s = five_color_setup(&["Thoughtweft Charge", "Savannah Lions"]);
    let lions = enter_battlefield(&mut s, "Savannah Lions");
    let charge = force_new_card_in_hand(&mut s, 0, "Thoughtweft Charge");
    let library = s.zone_size(0, ZoneType::Library);
    cast_card(&mut s, charge);
    assert!(s.choose_target(Target::Permanent(lions)));
    let object = s.game().state.permanents[lions].as_ref().unwrap().object;
    move_card(&mut s, object, ZoneType::Graveyard);
    resolve_everything(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Library), library);
}

/// A lone attacker gets +X/+X for your Kithkin, locked in at resolution; two
/// attackers get nothing (ruling: X is determined once).
#[test]
fn thoughtweft_imbuer_pumps_a_lone_attacker_once() {
    for lone in [true, false] {
        let mut s = five_color_setup(&["Thoughtweft Imbuer", "Wary Farmer", "Hill Giant"]);
        s.force_permanent_on_battlefield(0, "Thoughtweft Imbuer");
        let farmer = s.force_permanent_on_battlefield(0, "Wary Farmer");
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        clear_summoning_sickness(&mut s, giant);
        clear_summoning_sickness(&mut s, farmer);
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        if lone {
            attack_with(&mut s, giant);
        } else {
            attack_with_group(&mut s, &[giant, farmer]);
        }
        pass_until(&mut s, ActionSpaceKind::Priority);
        resolve_everything(&mut s);
        assert_eq!(pt(&s, giant), if lone { (5, 5) } else { (3, 3) });

        let object = s.game().state.permanents[farmer].as_ref().unwrap().object;
        move_and_settle(&mut s, object, ZoneType::Graveyard);
        assert_eq!(pt(&s, giant), if lone { (5, 5) } else { (3, 3) });
    }
}

/// Another Elemental's trigger happens twice; a non-Elemental's does not.
#[test]
fn twinflame_travelers_doubles_other_elementals_triggers() {
    let mut s = five_color_setup(&[
        "Twinflame Travelers",
        "Moonshadow",
        "Kinbinding",
        "Hill Giant",
    ]);
    s.force_permanent_on_battlefield(0, "Twinflame Travelers");
    let shadow = enter_and_settle(&mut s, "Moonshadow");
    let shadow = s.game().state.permanent_of(shadow).unwrap();
    s.force_permanent_on_battlefield(0, "Kinbinding");
    move_from_library(&mut s, 0, "Hill Giant", ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, shadow, CounterKind::MinusOneMinusOne), 4);

    s.advance_to_step(StepKind::BeginningOfCombat);
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Kithkin Token").len(), 1);
}

/// Player 0 holds priority with `pool` and a new "Swat Away" in hand.
fn swat_in_hand(s: &mut Scenario, pool: &str) -> ObjectId {
    let swat = force_new_card_in_hand(s, 0, "Swat Away");
    s.set_player_mana_pool(0, pool);
    s.game_mut().scenario_refresh_priority().unwrap();
    swat
}

#[test]
fn swat_away_leaves_the_end_of_the_library_to_the_creatures_owner() {
    let mut s = five_color_unfunded_setup(&["Swat Away", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = card_of(&s, ogre);
    let swat = swat_in_hand(&mut s, "UUUU");
    cast_card(&mut s, swat);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let mut bottom = s.clone();
    choose_mode(&mut s, 0);
    choose_mode(&mut bottom, 1);
    assert_eq!(library_top(&s, 1), now(&s, card));
    assert_eq!(library(&bottom, 1)[0], now(&bottom, card));
}

/// Moving a spell off the stack is not countering it (CR 701.6a), so a spell
/// that can't be countered is still put away and never resolves.
#[test]
fn swat_away_removes_a_spell_that_cannot_be_countered() {
    let mut s = five_color_unfunded_setup(&["Swat Away", "Eject", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let eject = force_new_card_in_hand(&mut s, 0, "Eject");
    s.set_player_mana_pool(0, "UUUU");
    cast_card(&mut s, eject);
    assert!(s.choose_target(Target::Permanent(ogre)));
    let spell = top_spell(&s).object;
    let swat = swat_in_hand(&mut s, "UUUU");
    cast_card(&mut s, swat);
    assert!(s.choose_target(Target::StackSpell(spell)));
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    choose_mode(&mut s, 1);
    assert_eq!(library(&s, 0)[0], now(&s, spell));
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre"), [ogre]);
}

#[test]
fn swat_away_makes_a_spell_copy_cease_to_exist() {
    let mut s = five_color_unfunded_setup(&["Swat Away", "Burst Lightning", "Fork"]);
    let bolt = force_new_card_in_hand(&mut s, 0, "Burst Lightning");
    let fork = force_new_card_in_hand(&mut s, 0, "Fork");
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let original = top_spell(&s).object;
    s.set_player_mana_pool(0, "RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, fork);
    assert!(s.choose_target(Target::StackSpell(original)));
    resolve_top(&mut s);
    // Keep the copy's targets if the engine asks.
    while s.action_space().kind != ActionSpaceKind::Priority {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    let copy = top_spell(&s).object;
    assert_ne!(copy, original);
    let swat = swat_in_hand(&mut s, "UUUU");
    let size = library(&s, 0).len();
    cast_card(&mut s, swat);
    assert!(s.choose_target(Target::StackSpell(copy)));
    resolve_top(&mut s);
    choose_mode(&mut s, 0);
    assert_eq!(library(&s, 0).len(), size);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    resolve_everything(&mut s);
    s.assert_life(1, 18);
}

/// Only a creature attacking you earns the discount: one attacking your
/// planeswalker does not (CR 506.3).
#[test]
fn swat_away_is_cheaper_only_while_a_creature_is_attacking_you() {
    use managym::flow::combat::AttackTarget;
    let setup = || {
        let mut s =
            five_color_unfunded_setup(&["Swat Away", "Gray Ogre", "Ajani, Caller of the Pride"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        clear_summoning_sickness(&mut s, ogre);
        let ajani = s.force_permanent_on_battlefield(0, "Ajani, Caller of the Pride");
        set_counters(&mut s, ajani, CounterKind::Loyalty, 4);
        let swat = force_new_card_in_hand(&mut s, 0, "Swat Away");
        (s, ogre, ajani, swat)
    };

    let (mut quiet, _, _, swat) = setup();
    quiet.set_player_mana_pool(0, "UU");
    assert!(!castable(&mut quiet, swat));

    for at_player in [true, false] {
        let (mut s, ogre, ajani, swat) = setup();
        let defender = if at_player {
            AttackTarget::Player(PlayerId(0))
        } else {
            AttackTarget::Permanent(s.game().permanent_object(ajani).unwrap())
        };
        s.advance_to_active_step(1, StepKind::DeclareAttackers);
        while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
            choose(&mut s, |a| {
                matches!(a, Action::DeclareAttacker { permanent, attack, .. }
                    if *permanent == ogre && *attack == Some(defender))
            });
        }
        s.pass_priority();
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        s.set_player_mana_pool(0, "UU");
        assert_eq!(castable(&mut s, swat), at_player);
        if at_player {
            // An attacker that leaves stops attacking you (CR 506.4).
            let object = s.game().state.permanents[ogre].as_ref().unwrap().object;
            move_and_settle(&mut s, object, ZoneType::Graveyard);
            s.set_player_mana_pool(0, "UU");
            s.game_mut().scenario_refresh_priority().unwrap();
            assert!(!castable(&mut s, swat));
        }
    }
}

// ---- Transforming Lorwyn/Shadowmoor legends -------------------------------

/// Advance to player 0's next first main phase, where the face's "you may pay"
/// trigger (and any "transforms at your first main" companion) waits.
fn next_first_main(s: &mut Scenario) {
    s.advance_to_active_step(1, StepKind::Main);
    resolve_everything(s);
    s.advance_to_active_step(0, StepKind::Main);
}

/// Resolve the top trigger and pay its offered `pool`.
fn pay_to_transform(s: &mut Scenario, pool: &str) {
    s.set_player_mana_pool(0, pool);
    pass_until(s, ActionSpaceKind::PayOrNot);
    choose(s, |a| matches!(a, Action::PayCost { .. }));
    spend_colorless(s);
}

/// Resolve the stack, answering each "you may pay" from the floating mana or
/// declining it. Mana added on the way stays floating.
fn answer_payments(s: &mut Scenario, pay: bool) {
    for _ in 0..60 {
        match s.action_space().kind {
            ActionSpaceKind::PayOrNot if pay => {
                choose(s, |a| matches!(a, Action::PayCost { .. }));
                spend_colorless(s);
            }
            ActionSpaceKind::PayOrNot => choose(s, |a| matches!(a, Action::Decline { .. })),
            ActionSpaceKind::Priority if s.game().state.stack_objects.is_empty() => return,
            ActionSpaceKind::Priority => s.pass_priority(),
            _ => s.advance_default_action(),
        }
    }
    panic!("the stack did not empty");
}

fn name_of(s: &Scenario, id: PermanentId) -> String {
    s.game().characteristics(id).name.clone()
}

/// Force `name` onto the battlefield and transform it through its own
/// first-main payment.
fn transformed(s: &mut Scenario, name: &str, pool: &str) -> PermanentId {
    let permanent = s.force_permanent_on_battlefield(0, name);
    next_first_main(s);
    pay_to_transform(s, pool);
    resolve_everything(s);
    permanent
}

fn pool_total(s: &Scenario) -> usize {
    s.game().state.players[0].mana_pool.total() as usize
}

/// Entering loots only if a card is discarded; Rimebound's two mana pays for
/// nothing with mana value under 4.
#[test]
fn ashling_rekindled_loots_and_rimebound_adds_restricted_mana() {
    let mut s = five_color_unfunded_setup(&["Ashling, Rekindled", "Gray Ogre", "Hill Giant"]);
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let hand = s.zone_size(0, ZoneType::Hand);
    let ashling = enter_and_settle(&mut s, "Ashling, Rekindled");
    let ashling = s.game().state.permanent_of(ashling).unwrap();
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand, "declined the discard");

    next_first_main(&mut s);
    pay_to_transform(&mut s, "U");
    // The "transforms into" trigger.
    resolve_everything(&mut s);
    assert_eq!(name_of(&s, ashling), "Ashling, Rimebound");
    assert_eq!(pool_total(&s), 2);
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, ogre), "mana value 3 can't use it");
    s.set_player_mana_pool(0, "RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, giant));
}

/// The chosen X counts toward the spell's mana value, so the restricted mana
/// opens up at X=3 and X=2 stays unpayable between two payable values.
#[test]
fn ashling_rekindled_restricted_mana_counts_the_chosen_x() {
    let mut s =
        five_color_unfunded_setup(&["Ashling, Rekindled", "Pedal to the Metal", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    transformed(&mut s, "Ashling, Rekindled", "U");
    next_first_main(&mut s);
    answer_payments(&mut s, false);
    // Two restricted red from Rimebound beside two unrestricted red.
    let mut pool = s.game().state.players[0].mana_pool.clone();
    assert_eq!(pool.total(), 2);
    pool.add(&Mana::parse("RR"), None);
    s.game_mut().state.players[0].mana_pool = pool;
    let pedal = force_new_card_in_hand(&mut s, 0, "Pedal to the Metal");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, pedal);
    let labels = mode_labels(&s);
    assert_eq!(labels.len(), 3, "X of 0, 1 and 3: {labels:?}");
    choose_mode(&mut s, 3);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(pt(&s, ogre), (5, 2));
}

/// Rimebound mana alone can't pay X=0, but the cast is still offered at the
/// one X that reaches mana value 4 (CR 106.6).
#[test]
fn ashling_rimebound_mana_alone_casts_an_x_spell() {
    let mut s =
        five_color_unfunded_setup(&["Ashling, Rekindled", "Pedal to the Metal", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    transformed(&mut s, "Ashling, Rekindled", "U");
    next_first_main(&mut s);
    answer_payments(&mut s, false);
    // Four red under Rimebound's own restriction, and nothing unrestricted.
    let produced = &s.game().state.players[0].mana_pool;
    let restriction = produced.mana().classes()[0]
        .0
        .restriction
        .clone()
        .expect("a spend restriction");
    let mut pool = managym::state::mana::ManaPool::default();
    pool.add(&Mana::restricted_to(restriction, [0, 0, 0, 4, 0, 0]), None);
    s.game_mut().state.players[0].mana_pool = pool;
    let pedal = force_new_card_in_hand(&mut s, 0, "Pedal to the Metal");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, pedal));
    cast_card(&mut s, pedal);
    if s.action_space().kind == ActionSpaceKind::Modal {
        assert_eq!(mode_labels(&s).len(), 1, "only X of 3");
        choose_mode(&mut s, 3);
    }
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(pt(&s, ogre), (5, 2));
}

/// With Twinflame Travelers both payments trigger; the second finds Ashling
/// already turned over since it was put on the stack and leaves it (CR 701.27f).
#[test]
fn ashling_rekindled_does_not_transform_back_from_a_second_trigger() {
    let mut s = five_color_unfunded_setup(&["Ashling, Rekindled", "Twinflame Travelers"]);
    s.force_permanent_on_battlefield(0, "Twinflame Travelers");
    let ashling = s.force_permanent_on_battlefield(0, "Ashling, Rekindled");
    next_first_main(&mut s);
    pay_to_transform(&mut s, "UU");
    answer_payments(&mut s, true);
    assert_eq!(name_of(&s, ashling), "Ashling, Rimebound");
}

#[test]
fn brigid_clachans_heart_makes_a_kithkin_and_adds_mana_per_other_creature() {
    let mut s =
        five_color_unfunded_setup(&["Brigid, Clachan's Heart", "Gray Ogre", "Llanowar Elves"]);
    let brigid = enter_and_settle(&mut s, "Brigid, Clachan's Heart");
    let brigid = s.game().state.permanent_of(brigid).unwrap();
    assert_eq!(s.battlefield_permanents_named(0, "Kithkin Token").len(), 1);
    s.force_permanent_on_battlefield(0, "Gray Ogre");

    next_first_main(&mut s);
    pay_to_transform(&mut s, "G");
    resolve_everything(&mut s);
    assert_eq!(name_of(&s, brigid), "Brigid, Doun's Mind");

    // Two other creatures: {G}{G}, one of which pays for the Elves.
    let elves = force_new_card_in_hand(&mut s, 0, "Llanowar Elves");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, elves);
    pay_rest(&mut s);
    assert!(tapped(&s, brigid));
    assert_eq!(pool_total(&s), 1);
}

#[test]
fn eirdu_carrier_of_dawn_grants_convoke_to_creature_spells_only() {
    let mut s = five_color_unfunded_setup(&[
        "Eirdu, Carrier of Dawn",
        "Savannah Lions",
        "Appeal to Eirdu",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    // Summoning-sick creatures convoke (ruling).
    let eirdu = s.force_permanent_on_battlefield(0, "Eirdu, Carrier of Dawn");
    let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
    let ogre_a = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, bolt), "an instant has no convoke");

    // {W} from Eirdu or the Lions.
    let spell = force_new_card_in_hand(&mut s, 0, "Savannah Lions");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    for creature in [eirdu, lions] {
        assert!(convokes(&s, creature));
    }
    assert!(!convokes(&s, ogre_a), "red can't pay {{W}}");
}

#[test]
fn eirdu_carrier_of_dawn_turns_into_isilu_which_grants_persist() {
    let mut s = five_color_unfunded_setup(&[
        "Eirdu, Carrier of Dawn",
        "Gray Ogre",
        "Lightning Bolt",
        "Merrow Skyswimmer",
    ]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let token_maker = enter_and_settle(&mut s, "Merrow Skyswimmer");
    let _ = token_maker;
    let isilu = transformed(&mut s, "Eirdu, Carrier of Dawn", "B");
    assert_eq!(name_of(&s, isilu), "Isilu, Carrier of Twilight");

    for (name, returns) in [("Gray Ogre", true), ("Merfolk Token", false)] {
        let victim = s.battlefield_permanents_named(0, name)[0];
        bolt(&mut s, victim);
        resolve_everything(&mut s);
        let again = s.battlefield_permanents_named(0, name);
        assert_eq!(again.len(), usize::from(returns), "{name}");
        if returns {
            assert_eq!(counters_of(&s, again[0], CounterKind::MinusOneMinusOne), 1);
        }
    }
}

#[test]
fn grub_storied_matriarch_returns_a_goblin_card() {
    let mut s = five_color_setup(&["Grub, Storied Matriarch", "Sting-Slinger", "Gray Ogre"]);
    plant_in_graveyard(&mut s, 0, "Sting-Slinger");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let hand = s.zone_size(0, ZoneType::Hand);
    enter_until_target(&mut s, "Grub, Storied Matriarch");
    assert_eq!(offered_targets(&s).len(), 1, "only the Goblin card");
    let target = offered_targets(&s)[0];
    assert!(s.choose_target(target));
    resolve_everything(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}

/// Grub on its back face, attacking, with its blight question open.
fn grub_attacking(partner: &str) -> (Scenario, PermanentId, PermanentId) {
    let mut s = five_color_unfunded_setup(&["Grub, Storied Matriarch", partner]);
    let partner = s.force_permanent_on_battlefield(0, partner);
    let grub = transformed(&mut s, "Grub, Storied Matriarch", "R");
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, grub);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    (s, grub, partner)
}

/// Blighting the 1/1 to death still copies it: state-based actions wait for the
/// ability to finish (CR 704.3), and the copy takes no counters.
#[test]
fn grub_storied_matriarch_copies_the_creature_it_blighted_to_death() {
    let (mut s, _, elves) = grub_attacking("Llanowar Elves");
    let original = card_of(&s, elves);
    answer_blight(&mut s, Some(elves));
    let copies = s.battlefield_permanents_named(0, "Llanowar Elves");
    assert_eq!(copies.len(), 1, "the original died, the token remains");
    let token = copies[0];
    assert_ne!(card_of(&s, token), original);
    assert!(tapped(&s, token));
    assert_eq!(pt(&s, token), (1, 1));
    s.advance_to_step(StepKind::End);
    resolve_everything(&mut s);
    assert!(s
        .battlefield_permanents_named(0, "Llanowar Elves")
        .is_empty());
}

#[test]
fn grub_storied_matriarch_makes_no_copy_without_the_blight() {
    let (mut s, _, ogre) = grub_attacking("Gray Ogre");
    answer_blight(&mut s, None);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre"), [ogre]);
    assert_eq!(counters_of(&s, ogre, CounterKind::MinusOneMinusOne), 0);
}

#[test]
fn sygg_wanderwine_wisdom_lets_a_creature_draw_on_combat_damage() {
    let mut s = five_color_setup(&["Sygg, Wanderwine Wisdom", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    enter_until_target(&mut s, "Sygg, Wanderwine Wisdom");
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);
    let hand = s.zone_size(0, ZoneType::Hand);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_step(StepKind::PostcombatMain);
    resolve_everything(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
}

/// Protection from each color is from all five, so even its controller's red
/// spell can't target the creature; colorless is not a color.
#[test]
fn sygg_wanderwine_wisdom_back_face_protects_from_each_color() {
    let mut s = five_color_unfunded_setup(&["Sygg, Wanderwine Wisdom", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let sygg = s.force_permanent_on_battlefield(0, "Sygg, Wanderwine Wisdom");
    next_first_main(&mut s);
    pay_to_transform(&mut s, "W");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);
    assert_eq!(name_of(&s, sygg), "Sygg, Wanderbrine Shield");
    let protections = s
        .game()
        .characteristics(ogre)
        .static_abilities
        .iter()
        .filter(|ability| matches!(ability, StaticAbility::Protection(SourceQuality::Color(_))))
        .count();
    assert_eq!(protections, 5);
}

#[test]
fn trystan_callous_cultivator_mills_then_drains_by_exiling_an_elf() {
    let mut s = five_color_unfunded_setup(&["Trystan, Callous Cultivator", "Llanowar Elves"]);
    plant_in_graveyard(&mut s, 0, "Llanowar Elves");
    let graveyard = s.zone_size(0, ZoneType::Graveyard);
    let trystan = enter_and_settle(&mut s, "Trystan, Callous Cultivator");
    let trystan = s.game().state.permanent_of(trystan).unwrap();
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), graveyard + 3);
    s.assert_life(0, 22);

    next_first_main(&mut s);
    pay_to_transform(&mut s, "B");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let elf = offered_cards(&s)[0];
    select_card(&mut s, elf);
    resolve_everything(&mut s);
    assert_eq!(name_of(&s, trystan), "Trystan, Penitent Culler");
    s.assert_life(1, 18);
}

/// Each added instance makes its own choice on resolution (ruling): one loot
/// accepted, the other declined.
#[test]
fn twinflame_travelers_instances_choose_separately() {
    let mut s =
        five_color_unfunded_setup(&["Twinflame Travelers", "Ashling, Rekindled", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Twinflame Travelers");
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let hand = s.zone_size(0, ZoneType::Hand);
    let graveyard = s.zone_size(0, ZoneType::Graveyard);
    enter_battlefield(&mut s, "Ashling, Rekindled");
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::Discard);
    select_card(&mut s, ogre);
    pass_until(&mut s, ActionSpaceKind::Discard);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    resolve_everything(&mut s);

    assert_eq!(s.zone_size(0, ZoneType::Hand), hand, "one loot");
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), graveyard + 1);
}

/// "Enters with counters" is a replacement effect, so Travelers adds nothing
/// to it (rulings).
#[test]
fn twinflame_travelers_leaves_entering_replacements_alone() {
    let mut s = five_color_setup(&["Twinflame Travelers", "Moonshadow"]);
    s.force_permanent_on_battlefield(0, "Twinflame Travelers");
    let shadow = enter_and_settle(&mut s, "Moonshadow");
    let shadow = s.game().state.permanent_of(shadow).unwrap();
    assert_eq!(counters_of(&s, shadow, CounterKind::MinusOneMinusOne), 6);
}

// Kindred Commands and Mirrorform.

/// Cast a "choose two" Command: both bullets, then each target in printed
/// order, then its payment. Nothing resolves yet.
fn command(s: &mut Scenario, name: &str, modes: [usize; 2], targets: &[Target]) {
    let card = force_new_card_in_hand(s, 0, name);
    cast_card(s, card);
    for mode in modes {
        choose_mode(s, mode);
    }
    for &target in targets {
        assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
        if !s.choose_target(target) {
            // The next clause follows an unused "one or two" target.
            choose(s, |a| matches!(a, Action::Decline { .. }));
            assert!(s.choose_target(target), "{name}: {target:?} is not offered");
        }
    }
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        // An unused "one or two" target.
        choose(s, |a| matches!(a, Action::Decline { .. }));
    }
    spend_colorless(s);
}

fn you() -> Target {
    Target::Player(PlayerId(0))
}

fn opponent() -> Target {
    Target::Player(PlayerId(1))
}

fn has(s: &Scenario, id: PermanentId, keyword: Keyword) -> bool {
    crate::support::inspect::keywords(s, id).has(keyword)
}

fn hand_size(s: &Scenario, player: usize) -> usize {
    s.zone_size(player, ZoneType::Hand)
}

/// Each Command, a creature of its type, and a second bullet aimed at the
/// opponent that leaves that creature's side alone.
const COPYING_COMMANDS: [(&str, &str, usize); 5] = [
    ("Ashling's Command", "Flamebraider", 1),
    ("Brigid's Command", "Mistmeadow Council", 1),
    ("Grub's Command", "Gristle Glutton", 1),
    ("Sygg's Command", "Silvergill Adept", 2),
    ("Trystan's Command", "Llanowar Elves", 3),
];

/// CR 707.2: the first bullet's token copies printed values, not counters or
/// tapped state.
#[test]
fn every_command_copies_printed_values_only() {
    for (name, creature, other) in COPYING_COMMANDS {
        let mut s = five_color_setup(&[name, creature]);
        let original = s.force_permanent_on_battlefield(0, creature);
        let printed = pt(&s, original);
        set_counters(&mut s, original, CounterKind::PlusOnePlusOne, 2);
        command(
            &mut s,
            name,
            [0, other],
            &[Target::Permanent(original), opponent()],
        );
        resolve_everything(&mut s);
        let copies: Vec<_> = s
            .battlefield_permanents_named(0, creature)
            .into_iter()
            .filter(|&id| id != original)
            .collect();
        assert_eq!(copies.len(), 1, "{name}");
        assert_eq!(pt(&s, copies[0]), printed, "{name}");
        assert_eq!(counters_of(&s, copies[0], CounterKind::PlusOnePlusOne), 0);
        assert!(!tapped(&s, copies[0]));
    }
}

/// CR 608.2b: with every target illegal a Command does nothing. Ashling's
/// Command aims its other bullets at players, who can't leave.
#[test]
fn every_command_does_nothing_when_all_targets_are_illegal() {
    // Both bullets aim at the one creature, which leaves in response.
    for (name, creature, modes) in [
        ("Brigid's Command", "Mistmeadow Council", [0, 2]),
        ("Grub's Command", "Gristle Glutton", [0, 2]),
        ("Sygg's Command", "Silvergill Adept", [0, 3]),
        ("Trystan's Command", "Llanowar Elves", [0, 2]),
    ] {
        let mut s = five_color_setup(&[name, creature, "Lightning Bolt"]);
        let original = s.force_permanent_on_battlefield(0, creature);
        let targets = [Target::Permanent(original), Target::Permanent(original)];
        command(&mut s, name, modes, &targets);
        bolt(&mut s, original);
        resolve_everything(&mut s);
        assert!(
            s.battlefield_permanents_named(0, creature).is_empty(),
            "{name}"
        );
    }
}

/// CR 608.2b: one illegal target leaves the other bullet to resolve.
#[test]
fn every_command_resolves_what_it_can_with_one_illegal_target() {
    for (name, creature, other) in COPYING_COMMANDS {
        let mut s = five_color_setup(&[name, creature, "Lightning Bolt"]);
        let original = s.force_permanent_on_battlefield(0, creature);
        let bear = s.force_permanent_on_battlefield(1, creature);
        let hand = hand_size(&s, 1);
        command(
            &mut s,
            name,
            [0, other],
            &[Target::Permanent(original), opponent()],
        );
        bolt(&mut s, original);
        resolve_everything(&mut s);
        assert!(
            s.battlefield_permanents_named(0, creature).is_empty(),
            "{name}"
        );
        match name {
            "Ashling's Command" => assert_eq!(hand_size(&s, 1), hand + 2),
            "Sygg's Command" => assert_eq!(hand_size(&s, 1), hand + 1),
            "Brigid's Command" => {
                assert_eq!(s.battlefield_permanents_named(1, "Kithkin Token").len(), 1)
            }
            "Grub's Command" => assert!(has(&s, bear, Keyword::Haste)),
            _ => assert_eq!(pt(&s, bear), (4, 4)),
        }
    }
}

#[test]
fn ashlings_command_damages_one_players_creatures_and_gives_treasures() {
    let mut s = five_color_setup(&["Ashling's Command", "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    command(&mut s, "Ashling's Command", [2, 3], &[opponent(), you()]);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[theirs].is_none());
    assert!(s.game().state.permanents[mine].is_some());
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 2);
    assert!(s
        .battlefield_permanents_named(1, "Treasure Token")
        .is_empty());
}

/// CR 608.2c: the pump applies before the fight, in printed order.
#[test]
fn brigids_command_pumps_then_fights() {
    let mut s = five_color_setup(&["Brigid's Command", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.force_permanent_on_battlefield(0, "Hill Giant");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    command(
        &mut s,
        "Brigid's Command",
        [2, 3],
        &[
            Target::Permanent(ogre),
            Target::Permanent(ogre),
            Target::Permanent(giant),
        ],
    );
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[giant].is_none());
    assert_eq!(pt(&s, ogre), (5, 5));
}

#[test]
fn brigids_command_gives_the_target_player_a_kithkin() {
    let mut s = five_color_setup(&["Brigid's Command", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    command(
        &mut s,
        "Brigid's Command",
        [1, 2],
        &[opponent(), Target::Permanent(ogre)],
    );
    resolve_everything(&mut s);
    assert_eq!(s.battlefield_permanents_named(1, "Kithkin Token").len(), 1);
    assert_eq!(pt(&s, ogre), (5, 5));
}

/// "Milled this way" is the mill alone: a Goblin the same spell destroyed
/// first stays in the graveyard.
#[test]
fn grubs_command_returns_only_the_goblins_it_milled() {
    let mut s = five_color_setup(&["Grub's Command", "Gristle Glutton", "Boldwyr Aggressor"]);
    let goblin = s.force_permanent_on_battlefield(0, "Gristle Glutton");
    s.force_permanent_on_battlefield(1, "Gristle Glutton");
    let goblin_cards = |s: &Scenario, zone: ZoneType| {
        s.game()
            .state
            .zones
            .zone_objects(zone, PlayerId(0))
            .iter()
            .filter(|&&card| s.game().state[card].name == "Gristle Glutton")
            .count()
    };
    let milled = library(&s, 0)
        .iter()
        .rev()
        .take(5)
        .filter(|&&card| s.game().state[card].name == "Gristle Glutton")
        .count();
    let in_hand = goblin_cards(&s, ZoneType::Hand);
    command(
        &mut s,
        "Grub's Command",
        [2, 3],
        &[Target::Permanent(goblin), you()],
    );
    resolve_everything(&mut s);
    assert_eq!(goblin_cards(&s, ZoneType::Hand), in_hand + milled);
    assert_eq!(goblin_cards(&s, ZoneType::Graveyard), 1);
}

/// The token is copied first, so the team bonus includes it.
#[test]
fn grubs_command_pumps_the_token_it_just_made() {
    let mut s = five_color_setup(&["Grub's Command", "Gristle Glutton"]);
    let goblin = s.force_permanent_on_battlefield(0, "Gristle Glutton");
    let (power, toughness) = pt(&s, goblin);
    command(
        &mut s,
        "Grub's Command",
        [0, 1],
        &[Target::Permanent(goblin), you()],
    );
    resolve_everything(&mut s);
    let goblins = s.battlefield_permanents_named(0, "Gristle Glutton");
    assert_eq!(goblins.len(), 2);
    for id in goblins {
        assert_eq!(pt(&s, id), (power + 1, toughness + 1));
        assert!(has(&s, id, Keyword::Haste));
    }
}

#[test]
fn syggs_command_grants_lifelink_and_draws() {
    let mut s = five_color_setup(&["Sygg's Command", "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let hand = hand_size(&s, 1);
    command(&mut s, "Sygg's Command", [1, 2], &[you(), opponent()]);
    resolve_everything(&mut s);
    assert!(has(&s, mine, Keyword::Lifelink));
    assert!(!has(&s, theirs, Keyword::Lifelink));
    assert_eq!(hand_size(&s, 1), hand + 1);
}

/// CR 122.1d: the stun counter is spent instead of the next untap.
#[test]
fn syggs_command_taps_and_stuns() {
    let mut s = five_color_setup(&["Sygg's Command", "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    command(
        &mut s,
        "Sygg's Command",
        [2, 3],
        &[you(), Target::Permanent(theirs)],
    );
    resolve_everything(&mut s);
    assert!(tapped(&s, theirs));
    assert_eq!(counters_of(&s, theirs, CounterKind::Stun), 1);
    next_first_main(&mut s);
    assert!(tapped(&s, theirs));
    assert_eq!(counters_of(&s, theirs, CounterKind::Stun), 0);
}

#[test]
fn trystans_command_returns_two_cards_and_destroys_an_enchantment() {
    let mut s = five_color_setup(&["Trystan's Command", "Gray Ogre", "Hill Giant", "Kinbinding"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let giant = plant_in_graveyard(&mut s, 0, "Hill Giant");
    let anthem = s.force_permanent_on_battlefield(1, "Kinbinding");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let hand = hand_size(&s, 0);
    command(
        &mut s,
        "Trystan's Command",
        [1, 2],
        &[
            Target::GraveyardCard(ogre),
            Target::GraveyardCard(giant),
            Target::Permanent(anthem),
        ],
    );
    resolve_everything(&mut s);
    assert_eq!(hand_size(&s, 0), hand + 2);
    assert!(s.game().state.permanents[anthem].is_none());
}

#[test]
fn trystans_command_pumps_and_untaps_one_players_creatures() {
    let mut s = five_color_setup(&["Trystan's Command", "Gray Ogre", "Hill Giant"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    plant_in_graveyard(&mut s, 0, "Hill Giant");
    let giant = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    for id in [mine, theirs] {
        s.game_mut().state.permanents[id].as_mut().unwrap().tapped = true;
    }
    command(
        &mut s,
        "Trystan's Command",
        [1, 3],
        &[Target::GraveyardCard(giant), you()],
    );
    resolve_everything(&mut s);
    assert_eq!(pt(&s, mine), (5, 5));
    assert!(!tapped(&s, mine));
    assert_eq!(pt(&s, theirs), (2, 2));
    assert!(tapped(&s, theirs));
}

/// Cast Mirrorform at `target` and resolve it.
fn mirrorform(s: &mut Scenario, target: PermanentId) {
    let card = force_new_card_in_hand(s, 0, "Mirrorform");
    cast_card(s, card);
    assert!(s.choose_target(Target::Permanent(target)));
    spend_colorless(s);
    resolve_everything(s);
}

/// CR 707.2, 707.4: each nonland permanent takes the target's copiable values
/// without entering, keeps its own counters and tapped state, and stays a
/// copy after the turn ends.
#[test]
fn mirrorform_turns_your_nonland_permanents_into_the_target() {
    let mut s = five_color_setup(&[
        "Mirrorform",
        "Mistmeadow Council",
        "Gray Ogre",
        "Sol Ring",
        "Forest",
    ]);
    let council = s.force_permanent_on_battlefield(1, "Mistmeadow Council");
    set_counters(&mut s, council, CounterKind::PlusOnePlusOne, 3);
    let printed = {
        let (power, toughness) = pt(&s, council);
        (power - 3, toughness - 3)
    };
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    s.game_mut().state.permanents[ring].as_mut().unwrap().tapped = true;
    let hand = hand_size(&s, 0);
    mirrorform(&mut s, council);
    // Nothing entered, so the Council's draw never triggered.
    assert_eq!(hand_size(&s, 0), hand);
    assert_eq!(name_of(&s, ogre), "Mistmeadow Council");
    assert_eq!(name_of(&s, ring), "Mistmeadow Council");
    assert_eq!(name_of(&s, forest), "Forest");
    assert_eq!(name_of(&s, theirs), "Gray Ogre");
    assert_eq!(pt(&s, ogre), (printed.0 + 1, printed.1 + 1));
    assert_eq!(pt(&s, ring), printed);
    assert!(tapped(&s, ring));
    next_first_main(&mut s);
    assert_eq!(name_of(&s, ring), "Mistmeadow Council");
}

/// CR 707.2: copying a copy takes what that permanent is copying.
#[test]
fn mirrorform_copies_what_the_target_is_copying() {
    let mut s = five_color_setup(&["Mirrorform", "Gray Ogre", "Sol Ring"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let first = s.force_permanent_on_battlefield(0, "Sol Ring");
    mirrorform(&mut s, ogre);
    assert_eq!(name_of(&s, first), "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Sol Ring");
    mirrorform(&mut s, first);
    assert_eq!(name_of(&s, second), "Gray Ogre");
    assert_eq!(pt(&s, second), (2, 2));
}

// Continuous characteristics and object lifetimes

fn add_flying(s: &mut Scenario, id: PermanentId) {
    until_end_of_turn(
        s,
        id,
        Modification::AddKeywords(Keywords::of(&[Keyword::Flying])),
    );
}

fn set_base(s: &mut Scenario, id: PermanentId, size: i32) {
    until_end_of_turn(
        s,
        id,
        Modification::SetBasePt {
            power: Some(size),
            toughness: Some(size),
        },
    );
}

fn pump(s: &mut Scenario, id: PermanentId) {
    until_end_of_turn(
        s,
        id,
        Modification::ModifyPt {
            power: 2,
            toughness: 1,
        },
    );
}

fn subtypes(s: &Scenario, id: PermanentId) -> Vec<String> {
    s.game().characteristics(id).subtypes.to_vec()
}

fn on_battlefield(s: &Scenario, player: usize, name: &str) -> usize {
    s.battlefield_permanents_named(player, name).len()
}

/// Declare `attacker`, then return the creatures that may block it.
fn offered_blockers(s: &mut Scenario, attacker: PermanentId) -> Vec<PermanentId> {
    clear_summoning_sickness(s, attacker);
    pass_until(s, ActionSpaceKind::DeclareAttacker);
    attack_with(s, attacker);
    s.advance_until(
        |s| {
            s.action_space().kind == ActionSpaceKind::DeclareBlocker
                || s.current_step() == StepKind::CombatDamage
                || s.current_step() == StepKind::EndOfCombat
        },
        "blocks or damage".to_string(),
    );
    if s.action_space().kind != ActionSpaceKind::DeclareBlocker {
        return Vec::new();
    }
    s.action_space()
        .actions
        .iter()
        .filter_map(|a| match a {
            Action::DeclareBlocker {
                blocker,
                attacker: Some(_),
                ..
            } => Some(*blocker),
            _ => None,
        })
        .collect()
}

/// Bark of Doran changes how much combat damage is assigned, never power.
#[test]
fn bark_of_doran_assigns_toughness_in_combat_but_leaves_power_alone() {
    let mut s = five_color_setup(&["Bark of Doran", "Gray Ogre", "Bite Down", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let bark = s.force_permanent_on_battlefield(0, "Bark of Doran");
    activate(&mut s, bark, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(pt(&s, ogre), (2, 3));

    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let mut bitten = five_color_setup(&["Bark of Doran", "Gray Ogre", "Bite Down", "Hill Giant"]);
    std::mem::swap(&mut bitten, &mut s);
    let mut s = bitten;
    cast_owned(&mut s, "Bite Down");
    s.choose_target(Target::Permanent(ogre));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    s.choose_target(Target::Permanent(giant));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(on_battlefield(&s, 1, "Hill Giant"), 1, "power is still 2");

    assert_eq!(offered_blockers(&mut s, ogre).len(), 1);
    choose(&mut s, |a| {
        matches!(a, Action::DeclareBlocker { attacker: None, .. })
    });
    s.advance_to_step(StepKind::EndOfCombat);
    s.assert_life(1, 17);
}

/// Curious Colossus's effects are fixed to the creatures the opponent has as it
/// resolves, last indefinitely, and yield to later setters and abilities.
#[test]
fn curious_colossus_shrinks_the_opponents_creatures_for_good() {
    let mut s = five_color_setup(&["Curious Colossus", "Wind Drake", "Gray Ogre"]);
    let drake = s.force_permanent_on_battlefield(1, "Wind Drake");
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, drake, CounterKind::PlusOnePlusOne, 1);
    set_base(&mut s, drake, 5);
    pump(&mut s, drake);
    let colossus = enter_and_settle(&mut s, "Curious Colossus");
    // The earlier setter is overwritten; the modifier and counter still apply.
    assert_eq!(pt(&s, drake), (4, 3));
    assert!(!has(&s, drake, Keyword::Flying));
    assert_eq!(subtypes(&s, drake), ["Drake", "Coward"]);
    assert_eq!(pt(&s, mine), (2, 2));
    add_flying(&mut s, drake);
    assert!(has(&s, drake, Keyword::Flying), "a later ability is kept");
    set_base(&mut s, drake, 6);
    assert_eq!(pt(&s, drake), (9, 8), "a later setter overwrites it");
    let later = s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert_eq!(pt(&s, later), (2, 2));
    let colossus = s.game().state.permanent_of(colossus).unwrap();
    let card = card_of(&s, colossus);
    move_card(&mut s, card, ZoneType::Graveyard);
    next_first_main(&mut s);
    assert_eq!(pt(&s, drake), (2, 2));
    assert_eq!(subtypes(&s, drake), ["Drake", "Coward"]);
}

fn grow(s: &mut Scenario, figure: PermanentId, step: usize) {
    s.set_player_mana_pool(0, "20WWWWGGGG");
    activate(s, figure, step);
    pay_rest(s);
    resolve_everything(s);
}

/// Every ability may be activated at any time but checks the creature type as
/// it resolves; each form replaces the last one's types and base size for good.
#[test]
fn figure_of_fable_climbs_from_scout_to_avatar_in_order() {
    let mut s = five_color_setup(&["Figure of Fable"]);
    let figure = s.force_permanent_on_battlefield(0, "Figure of Fable");
    grow(&mut s, figure, 1);
    grow(&mut s, figure, 2);
    assert_eq!(pt(&s, figure), (1, 1), "neither did anything");
    assert_eq!(subtypes(&s, figure), ["Kithkin"]);
    set_counters(&mut s, figure, CounterKind::PlusOnePlusOne, 1);
    set_base(&mut s, figure, 9);
    grow(&mut s, figure, 0);
    assert_eq!(pt(&s, figure), (3, 4), "overwrites the earlier setter");
    assert_eq!(subtypes(&s, figure), ["Kithkin", "Scout"]);
    grow(&mut s, figure, 1);
    assert_eq!(pt(&s, figure), (5, 6));
    assert_eq!(subtypes(&s, figure), ["Kithkin", "Soldier"]);
    grow(&mut s, figure, 2);
    next_first_main(&mut s);
    assert_eq!(pt(&s, figure), (8, 9));
    assert_eq!(subtypes(&s, figure), ["Kithkin", "Avatar"]);
}

/// "Protection from each of your opponents" (CR 702.16k): an opponent can't
/// target or block it, while its controller still can target it.
#[test]
fn figure_of_fable_avatar_has_protection_from_opponents_only() {
    let mut s = five_color_setup(&["Figure of Fable", "Lightning Bolt", "Gray Ogre"]);
    let figure = s.force_permanent_on_battlefield(0, "Figure of Fable");
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    for step in 0..3 {
        grow(&mut s, figure, step);
    }
    for (caster, legal) in [(0, true), (1, false)] {
        s.set_player_mana_pool(caster, "R");
        let spell = force_new_card_in_hand(&mut s, caster, "Lightning Bolt");
        if caster == 1 {
            s.pass_priority();
        } else {
            s.game_mut().scenario_refresh_priority().unwrap();
        }
        let mut probe = fork_choosing(
            &s,
            |a| matches!(a, Action::CastSpell { object, .. } if *object == spell),
        );
        pass_until(&mut probe, ActionSpaceKind::ChooseTarget);
        assert_eq!(
            offered_targets(&probe).contains(&Target::Permanent(figure)),
            legal
        );
    }
    assert!(offered_blockers(&mut s, figure).is_empty(), "{blocker:?}");
}

/// Damage from an opponent's creature is prevented (CR 702.16e).
#[test]
fn figure_of_fable_avatar_takes_no_damage_from_an_opponents_creature() {
    let mut s = five_color_setup(&["Figure of Fable", "Gray Ogre"]);
    let figure = s.force_permanent_on_battlefield(0, "Figure of Fable");
    let attacker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    for step in 0..3 {
        grow(&mut s, figure, step);
    }
    clear_summoning_sickness(&mut s, attacker);
    s.advance_to_active_step(1, StepKind::Main);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, attacker);
    s.advance_until(
        |s| s.action_space().kind == ActionSpaceKind::DeclareBlocker,
        "blocks".to_string(),
    );
    choose(&mut s, |a| {
        matches!(
            a,
            Action::DeclareBlocker {
                attacker: Some(_),
                ..
            }
        )
    });
    s.advance_to_step(StepKind::EndOfCombat);
    assert_eq!(
        s.game().state.permanents[figure].as_ref().unwrap().damage,
        0
    );
    s.assert_life(0, 20);
}

/// Moon-Vigil Adherents counts creatures and graveyard creature cards live, so
/// marked damage turns lethal when the count falls.
#[test]
fn moon_vigil_adherents_dies_to_marked_damage_when_the_count_drops() {
    let mut s = five_color_setup(&["Moon-Vigil Adherents", "Gray Ogre", "Lightning Bolt"]);
    let adherents = s.force_permanent_on_battlefield(0, "Moon-Vigil Adherents");
    assert_eq!(pt(&s, adherents), (1, 1));
    let ogres: Vec<_> = (0..2)
        .map(|_| s.force_permanent_on_battlefield(0, "Gray Ogre"))
        .collect();
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    plant_in_graveyard(&mut s, 1, "Gray Ogre");
    assert_eq!(pt(&s, adherents), (4, 4));
    assert!(has(&s, adherents, Keyword::Trample));
    bolt(&mut s, adherents);
    assert_eq!(on_battlefield(&s, 0, "Moon-Vigil Adherents"), 1);
    // The Ogre moves to hand: one fewer creature, no new graveyard card.
    let card = card_of(&s, ogres[0]);
    move_card(&mut s, card, ZoneType::Hand);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    assert_eq!(on_battlefield(&s, 0, "Moon-Vigil Adherents"), 0);
}

/// Noggle the Mind leaves a colorless 1/1 Noggle with no abilities; counters
/// and modifiers still apply and a later setter overwrites the 1/1.
#[test]
fn noggle_the_mind_strips_abilities_colors_and_creature_types() {
    for name in ["Wind Drake", "Chomping Changeling"] {
        let mut s = five_color_setup(&["Noggle the Mind", name]);
        let theirs = s.force_permanent_on_battlefield(1, name);
        set_counters(&mut s, theirs, CounterKind::PlusOnePlusOne, 1);
        set_base(&mut s, theirs, 5);
        pump(&mut s, theirs);
        cast_owned(&mut s, "Noggle the Mind");
        s.choose_target(Target::Permanent(theirs));
        spend_colorless(&mut s);
        resolve_everything(&mut s);
        let characteristics = s.game().characteristics(theirs);
        assert!(characteristics.colors.is_empty(), "{name}");
        assert!(!characteristics.has_subtype("Goblin"), "{name}");
        assert_eq!(subtypes(&s, theirs), ["Noggle"], "{name}");
        assert!(!has(&s, theirs, Keyword::Flying), "{name}");
        assert_eq!(pt(&s, theirs), (4, 3), "{name}");
        set_base(&mut s, theirs, 6);
        assert_eq!(pt(&s, theirs), (9, 8), "{name}");
    }
}

/// One creature may block Safewright Cavalry; with menace none can.
#[test]
fn safewright_cavalry_with_menace_cannot_be_blocked() {
    for menace in [false, true] {
        let mut s = five_color_setup(&["Safewright Cavalry", "Gray Ogre"]);
        let cavalry = s.force_permanent_on_battlefield(0, "Safewright Cavalry");
        for _ in 0..2 {
            s.force_permanent_on_battlefield(1, "Gray Ogre");
        }
        if menace {
            until_end_of_turn(
                &mut s,
                cavalry,
                Modification::AddKeywords(Keywords::of(&[Keyword::Menace])),
            );
        }
        let blockers = offered_blockers(&mut s, cavalry);
        assert_eq!(blockers.is_empty(), menace);
        if !menace {
            choose(&mut s, |a| {
                matches!(
                    a,
                    Action::DeclareBlocker {
                        attacker: Some(_),
                        ..
                    }
                )
            });
            s.advance_to_step(StepKind::EndOfCombat);
            s.assert_life(1, 20);
        }
    }
}

#[test]
fn safewright_cavalry_pumps_only_an_elf_you_control() {
    let mut s = five_color_setup(&["Safewright Cavalry", "Gray Ogre"]);
    let cavalry = s.force_permanent_on_battlefield(0, "Safewright Cavalry");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    activate(&mut s, cavalry, 0);
    assert!(s.choose_target(Target::Permanent(cavalry)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(pt(&s, cavalry), (6, 6));
}

#[test]
fn vinebred_brawler_must_be_blocked_and_pumps_another_elf() {
    let mut s = five_color_setup(&["Vinebred Brawler", "Llanowar Elves", "Gray Ogre"]);
    let brawler = s.force_permanent_on_battlefield(0, "Vinebred Brawler");
    let elf = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let blockers = offered_blockers(&mut s, brawler);
    assert_eq!(blockers.len(), 1);
    assert_eq!(pt(&s, elf), (3, 2));
    assert_eq!(pt(&s, brawler), (4, 2));
    assert!(
        !has_action(&s, |a| matches!(
            a,
            Action::DeclareBlocker { attacker: None, .. }
        )),
        "it must block"
    );
}

/// Feed the Flames exiles the creature if it dies this turn for any reason.
#[test]
fn feed_the_flames_exiles_a_creature_that_dies_later_this_turn() {
    let mut s = five_color_setup(&[
        "Feed the Flames",
        "Craw Wurm",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let wurm = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, wurm, CounterKind::PlusOnePlusOne, 3);
    cast_owned(&mut s, "Feed the Flames");
    s.choose_target(Target::Permanent(wurm));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(on_battlefield(&s, 1, "Craw Wurm"), 1);
    // Zero toughness is not damage.
    set_counters(&mut s, wurm, CounterKind::PlusOnePlusOne, 0);
    set_counters(&mut s, wurm, CounterKind::MinusOneMinusOne, 4);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    assert_eq!(s.zone_size(1, ZoneType::Exile), 1);
    assert_eq!(s.zone_size(1, ZoneType::Graveyard), 0);
    s.pass_priority();
    bolt(&mut s, ogre);
    assert_eq!(s.zone_size(1, ZoneType::Graveyard), 1);
}

/// Exiled creatures lose their Auras, Equipment and counters and return tapped
/// at the next end step; tokens never do. The caster takes no damage until
/// their next turn, and the sorcery exiles itself.
#[test]
fn morningtides_light_exiles_and_returns_creatures_tapped() {
    let mut s = five_color_setup(&[
        "Morningtide's Light",
        "Gray Ogre",
        "Bark of Doran",
        "Noggle the Mind",
        "Clachan Festival",
        "Lightning Bolt",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    let bark = s.force_permanent_on_battlefield(0, "Bark of Doran");
    activate(&mut s, bark, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    cast_owned(&mut s, "Noggle the Mind");
    s.choose_target(Target::Permanent(ogre));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    enter_and_settle(&mut s, "Clachan Festival");
    let tokens: Vec<_> = (0..s.game().state.permanents.len())
        .map(PermanentId)
        .filter(|&id| {
            s.game().state.permanents[id].is_some()
                && s.game().characteristics(id).has_subtype("Kithkin")
                && s.game().characteristics(id).types.is_creature()
        })
        .collect();
    assert_eq!(tokens.len(), 2);
    cast_owned(&mut s, "Morningtide's Light");
    s.choose_target(Target::Permanent(ogre));
    for token in &tokens {
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        s.choose_target(Target::Permanent(*token));
    }
    resolve_everything(&mut s);
    assert_eq!(on_battlefield(&s, 0, "Gray Ogre"), 0);
    assert_eq!(on_battlefield(&s, 0, "Bark of Doran"), 1);
    assert_eq!(on_battlefield(&s, 0, "Noggle the Mind"), 0);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 1, "the Aura");
    assert_eq!(s.zone_size(0, ZoneType::Exile), 2, "Ogre and sorcery");
    let spell = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, spell);
    s.choose_target(you());
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    s.assert_life(0, 20);
    resolve_end_step(&mut s);
    let ogre = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    assert!(tapped(&s, ogre));
    assert_eq!(pt(&s, ogre), (2, 2));
    assert!(tokens
        .iter()
        .all(|&id| s.game().state.permanents[id].is_none()));
}

#[test]
fn morningtides_light_returns_an_opponents_creature_to_its_owner() {
    let mut s = five_color_setup(&["Morningtide's Light", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast_owned(&mut s, "Morningtide's Light");
    s.choose_target(Target::Permanent(ogre));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    resolve_end_step(&mut s);
    assert_eq!(on_battlefield(&s, 0, "Gray Ogre"), 0);
    assert_eq!(on_battlefield(&s, 1, "Gray Ogre"), 1);
}

#[test]
fn scarblades_malice_replaces_a_creature_that_dies_this_turn_with_an_elf() {
    let mut s = five_color_setup(&["Scarblade's Malice", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast_owned(&mut s, "Scarblade's Malice");
    s.choose_target(Target::Permanent(ogre));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(has(&s, ogre, Keyword::Deathtouch) && has(&s, ogre, Keyword::Lifelink));
    bolt(&mut s, ogre);
    resolve_everything(&mut s);
    assert_eq!(on_battlefield(&s, 0, "Elf Token"), 1);
}

// ---- Eclipsed Scouts, selection, results and costs ----

fn own(s: &mut Scenario, name: &str) -> PermanentId {
    s.force_permanent_on_battlefield(0, name)
}

fn theirs(s: &mut Scenario, name: &str) -> PermanentId {
    s.force_permanent_on_battlefield(1, name)
}

fn card_name(s: &Scenario, object: ObjectId) -> String {
    s.game().state[now(s, object)].name.to_string()
}

fn zone_names(s: &Scenario, player: usize, zone: ZoneType) -> Vec<String> {
    let mut names: Vec<String> = s
        .game()
        .state
        .zones
        .zone_objects(zone, PlayerId(player))
        .iter()
        .map(|&object| card_name(s, object))
        .collect();
    names.sort();
    names
}

/// Pass priority until the resolving effect asks something.
fn to_choice(s: &mut Scenario) {
    for _ in 0..4 {
        if s.action_space().kind != ActionSpaceKind::Priority {
            return;
        }
        s.pass_priority();
    }
    panic!("no choice was asked");
}

fn aim(s: &mut Scenario, target: PermanentId) {
    pass_until(s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(target)));
}

fn decline(s: &mut Scenario) {
    choose(s, |a| matches!(a, Action::Decline { .. }));
}

/// Finish paying a cast or activation in a funded fixture and resolve it.
fn pay_and_resolve(s: &mut Scenario) {
    spend_colorless(s);
    resolve_everything(s);
}

/// Each Scout looks at four, may take its creature subtype or either land
/// type, and bottoms the rest.
#[test]
fn eclipsed_scouts_take_a_kinsman_or_a_land_of_their_types() {
    for (scout, kin, land) in [
        ("Eclipsed Boggart", "Sting-Slinger", "Swamp"),
        ("Eclipsed Elf", "Llanowar Elves", "Forest"),
        ("Eclipsed Flamekin", "Flamebraider", "Island"),
        ("Eclipsed Kithkin", "Figure of Fable", "Plains"),
        ("Eclipsed Merrow", "Adept Watershaper", "Island"),
    ] {
        for take in [kin, land] {
            let mut s = five_color_setup(&[scout, kin, "Hill Giant"]);
            let top = pin_top(&mut s, &[take, "Hill Giant", "Hill Giant", "Hill Giant"]);
            let size = library(&s, 0).len();
            enter_battlefield(&mut s, scout);
            to_choice(&mut s);
            assert_eq!(offered_cards(&s).len(), 1, "{scout} {take}");
            select_card(&mut s, top[0]);
            resolve_everything(&mut s);
            assert!(zone_names(&s, 0, ZoneType::Hand).contains(&take.to_string()));
            assert_eq!(
                library(&s, 0).len(),
                size - 2,
                "the Scout and one card left"
            );
            assert_ne!(card_name(&s, library_top(&s, 0)), "Hill Giant");
        }
    }
}

/// With an illegal opposing target the creature still gets +1/+0 but deals
/// nothing; the second target is optional.
#[test]
fn assert_perfection_pumps_then_bites() {
    for opposing_leaves in [false, true] {
        let mut s = five_color_setup(&["Assert Perfection", "Hill Giant"]);
        let mine = own(&mut s, "Hill Giant");
        let other = theirs(&mut s, "Hill Giant");
        cast_owned(&mut s, "Assert Perfection");
        aim(&mut s, mine);
        aim(&mut s, other);
        spend_colorless(&mut s);
        if opposing_leaves {
            let object = s.game().state.permanents[other].as_ref().unwrap().object;
            move_card(&mut s, object.into(), ZoneType::Graveyard);
        }
        resolve_everything(&mut s);
        assert_eq!(pt(&s, mine), (4, 3));
        assert_eq!(s.game().state.permanents[other].is_some(), false);
    }
    // If your own creature leaves, no damage is dealt (ruling).
    let mut s = five_color_setup(&["Assert Perfection", "Hill Giant", "Gray Ogre"]);
    let mine = own(&mut s, "Hill Giant");
    let other = theirs(&mut s, "Gray Ogre");
    cast_owned(&mut s, "Assert Perfection");
    aim(&mut s, mine);
    aim(&mut s, other);
    spend_colorless(&mut s);
    let object = s.game().state.permanents[mine].as_ref().unwrap().object;
    move_card(&mut s, object.into(), ZoneType::Graveyard);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[other].is_some());
}

#[test]
fn aunties_sentence_discards_a_nonland_permanent_or_shrinks() {
    let mut s = five_color_setup(&["Auntie's Sentence", "Hill Giant", "Divination"]);
    clear_hand(&mut s, 1);
    let giant = force_new_card_in_hand(&mut s, 1, "Hill Giant");
    force_new_card_in_hand(&mut s, 1, "Divination");
    force_new_card_in_hand(&mut s, 1, "Forest");
    cast_owned(&mut s, "Auntie's Sentence");
    choose_mode(&mut s, 0);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    target_opponent(&mut s);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(offered_cards(&s), [now(&s, giant)]);
    select_card(&mut s, giant);
    resolve_everything(&mut s);
    assert_eq!(zone_names(&s, 1, ZoneType::Graveyard), ["Hill Giant"]);

    let mut s = five_color_setup(&["Auntie's Sentence", "Gray Ogre"]);
    let ogre = theirs(&mut s, "Gray Ogre");
    cast_owned(&mut s, "Auntie's Sentence");
    choose_mode(&mut s, 1);
    aim(&mut s, ogre);
    pay_and_resolve(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
}

#[test]
fn boulder_dash_splits_damage_between_two_different_targets() {
    let mut s = five_color_setup(&["Boulder Dash", "Gray Ogre"]);
    let ogre = theirs(&mut s, "Gray Ogre");
    cast_owned(&mut s, "Boulder Dash");
    aim(&mut s, ogre);
    assert!(!offered_targets(&s).contains(&Target::Permanent(ogre)));
    target_opponent(&mut s);
    pay_and_resolve(&mut s);
    assert!(s.game().state.permanents[ogre].is_none());
    s.assert_life(1, 19);
}

/// Three creatures are needed both as it triggers and as it resolves.
#[test]
fn dundoolin_weaver_needs_three_creatures_twice() {
    for (others, survive) in [(1, true), (2, true), (2, false)] {
        let mut s = five_color_setup(&["Dundoolin Weaver", "Gray Ogre", "Hill Giant"]);
        let bodies: Vec<_> = ["Gray Ogre", "Hill Giant"][..others]
            .iter()
            .map(|name| own(&mut s, name))
            .collect();
        let card = plant_in_graveyard(&mut s, 0, "Forest");
        let weaver = enter_battlefield(&mut s, "Dundoolin Weaver");
        let _ = weaver;
        if others < 2 {
            assert!(s.game().state.pending_triggers.is_empty());
            continue;
        }
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        choose(&mut s, |a| matches!(a, Action::ChooseTarget { .. }));
        if !survive {
            let object = s.game().state.permanents[bodies[0]]
                .as_ref()
                .unwrap()
                .object;
            move_card(&mut s, object.into(), ZoneType::Graveyard);
        }
        resolve_everything(&mut s);
        let returned = s.game().state.zones.zone_of(now(&s, card)) == Some(ZoneType::Hand);
        assert_eq!(returned, survive);
    }
}

#[test]
fn formidable_speaker_trades_a_card_for_a_creature_and_untaps() {
    let mut s = five_color_setup(&["Formidable Speaker", "Hill Giant"]);
    clear_hand(&mut s, 0);
    let fodder = force_new_card_in_hand(&mut s, 0, "Forest");
    let speaker = enter_battlefield(&mut s, "Formidable Speaker");
    to_choice(&mut s);
    select_card(&mut s, fodder);
    let wanted = library_card(&s, 0, "Hill Giant");
    select_card(&mut s, wanted);
    resolve_everything(&mut s);
    assert_eq!(zone_names(&s, 0, ZoneType::Hand), ["Hill Giant"]);

    clear_summoning_sickness(&mut s, speaker);
    let land = own(&mut s, "Forest");
    s.game_mut().state.permanents[land].as_mut().unwrap().tapped = true;
    activate(&mut s, speaker, 0);
    assert!(!offered_targets(&s).contains(&Target::Permanent(speaker)));
    aim(&mut s, land);
    pay_and_resolve(&mut s);
    assert!(!tapped(&s, land));
}

#[test]
fn giantfall_bites_or_destroys_an_artifact() {
    for own_leaves in [false, true] {
        let mut s = five_color_setup(&["Giantfall", "Hill Giant"]);
        let mine = own(&mut s, "Hill Giant");
        let other = theirs(&mut s, "Hill Giant");
        cast_owned(&mut s, "Giantfall");
        choose_mode(&mut s, 0);
        aim(&mut s, mine);
        aim(&mut s, other);
        spend_colorless(&mut s);
        if own_leaves {
            let object = s.game().state.permanents[mine].as_ref().unwrap().object;
            move_card(&mut s, object.into(), ZoneType::Graveyard);
        }
        resolve_everything(&mut s);
        assert_eq!(s.game().state.permanents[other].is_some(), own_leaves);
    }
    let mut s = five_color_setup(&["Giantfall", "Sol Ring"]);
    let ring = theirs(&mut s, "Sol Ring");
    cast_owned(&mut s, "Giantfall");
    choose_mode(&mut s, 1);
    aim(&mut s, ring);
    pay_and_resolve(&mut s);
    assert!(s.game().state.permanents[ring].is_none());
}

/// X counts your Elves and Elf cards in your graveyard once, as it resolves.
#[test]
fn gloom_ripper_counts_elves_once() {
    let mut s = five_color_setup(&["Gloom Ripper", "Llanowar Elves", "Hill Giant"]);
    let giant = theirs(&mut s, "Hill Giant");
    plant_in_graveyard(&mut s, 0, "Llanowar Elves");
    let ripper = enter_battlefield(&mut s, "Gloom Ripper");
    aim(&mut s, ripper);
    aim(&mut s, giant);
    resolve_everything(&mut s);
    // The Ripper itself and the Elves card: X = 2.
    assert_eq!(pt(&s, ripper), (6, 4));
    assert_eq!(pt(&s, giant), (3, 1));
    own(&mut s, "Llanowar Elves");
    assert_eq!(pt(&s, ripper), (6, 4));
}

/// The put creature enters tapped and attacking without having attacked, and
/// doesn't count for Deepway Navigator (CR 508.4).
#[test]
fn kinscaer_sentry_puts_a_creature_into_the_attack() {
    let mut s = five_color_setup(&["Kinscaer Sentry", "Llanowar Elves", "Hill Giant"]);
    let sentry = own(&mut s, "Kinscaer Sentry");
    clear_summoning_sickness(&mut s, sentry);
    clear_hand(&mut s, 0);
    let elves = force_new_card_in_hand(&mut s, 0, "Llanowar Elves");
    force_new_card_in_hand(&mut s, 0, "Hill Giant");
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, sentry);
    pass_until(&mut s, ActionSpaceKind::Priority);
    resolve_top(&mut s);
    // One attacker: only mana value 1 or less.
    assert_eq!(offered_cards(&s), [now(&s, elves)]);
    select_card(&mut s, elves);
    let put = s.battlefield_permanents_named(0, "Llanowar Elves")[0];
    assert!(tapped(&s, put));
    assert!(s
        .game()
        .state
        .combat
        .as_ref()
        .unwrap()
        .attackers()
        .any(|a| a == put));
    assert_eq!(s.game().state.turn.attacks_this_turn.len(), 1);
}

#[test]
fn lluwen_stacks_a_milled_card_and_grows_worms() {
    let mut s = five_color_setup(&["Lluwen, Imperfect Naturalist", "Hill Giant"]);
    let top = pin_top(&mut s, &["Hill Giant", "Forest", "Forest", "Forest"]);
    let lluwen = enter_battlefield(&mut s, "Lluwen, Imperfect Naturalist");
    to_choice(&mut s);
    assert_eq!(offered_cards(&s).len(), 4);
    select_card(&mut s, top[0]);
    resolve_everything(&mut s);
    assert_eq!(card_name(&s, library_top(&s, 0)), "Hill Giant");

    clear_summoning_sickness(&mut s, lluwen);
    clear_hand(&mut s, 0);
    let land = force_new_card_in_hand(&mut s, 0, "Swamp");
    activate(&mut s, lluwen, 0);
    select_card(&mut s, land);
    pay_rest(&mut s);
    resolve_everything(&mut s);
    // Three milled Forests and the discarded Swamp.
    assert_eq!(s.battlefield_permanents_named(0, "Worm Token").len(), 4);
}

/// Only milled cards can be returned.
#[test]
fn midnight_tilling_returns_a_milled_permanent() {
    let mut s = five_color_setup(&["Midnight Tilling", "Hill Giant", "Divination"]);
    let old = plant_in_graveyard(&mut s, 0, "Hill Giant");
    let top = pin_top(
        &mut s,
        &["Forest", "Divination", "Divination", "Divination"],
    );
    cast_owned(&mut s, "Midnight Tilling");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(offered_cards(&s), [now(&s, top[0])]);
    assert!(!offered_cards(&s).contains(&now(&s, old)));
    select_card(&mut s, top[0]);
    assert!(zone_names(&s, 0, ZoneType::Hand).contains(&"Forest".to_string()));
}

#[test]
fn perfect_intimidation_does_one_or_both() {
    let mut s = five_color_setup(&["Perfect Intimidation", "Hill Giant"]);
    let giant = theirs(&mut s, "Hill Giant");
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 2);
    clear_hand(&mut s, 1);
    let first = force_new_card_in_hand(&mut s, 1, "Forest");
    let second = force_new_card_in_hand(&mut s, 1, "Swamp");
    force_new_card_in_hand(&mut s, 1, "Hill Giant");
    cast_owned(&mut s, "Perfect Intimidation");
    choose_mode(&mut s, 0);
    choose_mode(&mut s, 1);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    target_opponent(&mut s);
    aim(&mut s, giant);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    select_card(&mut s, first);
    select_card(&mut s, second);
    resolve_everything(&mut s);
    assert_eq!(zone_names(&s, 1, ZoneType::Hand), ["Hill Giant"]);
    assert_eq!(counters_of(&s, giant, CounterKind::PlusOnePlusOne), 0);
}

#[test]
fn pummeler_for_hire_gains_the_greatest_giant_power() {
    let mut s = five_color_setup(&["Pummeler for Hire", "Hill Giant", "Gray Ogre"]);
    own(&mut s, "Gray Ogre");
    let giant = own(&mut s, "Hill Giant");
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 3);
    enter_battlefield(&mut s, "Pummeler for Hire");
    resolve_everything(&mut s);
    // Hill Giant is 6/6; the Pummeler is 4/4.
    s.assert_life(0, 26);
}

/// Lands and Treefolk are counted together, each object once.
#[test]
fn tend_the_sprigs_makes_a_treefolk_at_seven() {
    for lands in [5, 6] {
        let mut s = five_color_setup(&["Tend the Sprigs"]);
        s.set_player_mana_pool(0, "2G");
        for _ in 0..lands {
            s.force_permanent_on_battlefield(0, ["Plains", "Island", "Swamp", "Mountain"][0]);
        }
        let fetched = library_card(&s, 0, "Forest");
        cast_owned(&mut s, "Tend the Sprigs");
        spend_colorless(&mut s);
        resolve_top(&mut s);
        select_card(&mut s, fetched);
        resolve_everything(&mut s);
        let held = s.battlefield_permanents_named(0, "Plains").len() + 1;
        assert_eq!(
            s.battlefield_permanents_named(0, "Treefolk Token").len(),
            usize::from(held >= 7)
        );
    }
}

#[test]
fn thirst_for_identity_discards_a_creature_instead_of_two_cards() {
    for creature in [true, false] {
        let mut s = five_color_setup(&["Thirst for Identity", "Hill Giant"]);
        clear_hand(&mut s, 0);
        pin_top(&mut s, &["Forest", "Forest", "Forest"]);
        let giant = creature.then(|| force_new_card_in_hand(&mut s, 0, "Hill Giant"));
        cast_owned(&mut s, "Thirst for Identity");
        spend_colorless(&mut s);
        resolve_top(&mut s);
        match giant {
            Some(giant) => {
                select_card(&mut s, giant);
                resolve_everything(&mut s);
                assert_eq!(zone_names(&s, 0, ZoneType::Hand).len(), 3);
            }
            None => {
                decline(&mut s);
                for _ in 0..2 {
                    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
                }
                resolve_everything(&mut s);
                assert_eq!(zone_names(&s, 0, ZoneType::Hand).len(), 1);
            }
        }
    }
}

/// The two cards must share a creature type; when one leaves, the other still
/// returns (ruling).
#[test]
fn unbury_returns_kin_even_if_one_leaves() {
    for leaves in [false, true] {
        let mut s = five_color_setup(&["Unbury", "Hill Giant", "Gray Ogre", "Llanowar Elves"]);
        let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
        let elves = plant_in_graveyard(&mut s, 0, "Llanowar Elves");
        let first = plant_in_graveyard(&mut s, 0, "Hill Giant");
        let second = plant_in_graveyard(&mut s, 0, "Hill Giant");
        cast_owned(&mut s, "Unbury");
        choose_mode(&mut s, 1);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::GraveyardCard(now(&s, first))));
        let offered = offered_targets(&s);
        assert!(!offered.contains(&Target::GraveyardCard(now(&s, elves))));
        assert!(!offered.contains(&Target::GraveyardCard(now(&s, ogre))));
        assert!(s.choose_target(Target::GraveyardCard(now(&s, second))));
        spend_colorless(&mut s);
        if leaves {
            move_card(&mut s, first, ZoneType::Exile);
        }
        resolve_everything(&mut s);
        assert_eq!(
            zone_names(&s, 0, ZoneType::Hand)
                .iter()
                .filter(|name| *name == "Hill Giant")
                .count(),
            if leaves { 1 } else { 2 }
        );
    }
}

/// Only spells cast on the opponent's turn count.
#[test]
fn unwelcome_sprite_and_voracious_tome_skimmer_reward_off_turn_spells() {
    for (creature, off_turn) in [
        ("Unwelcome Sprite", true),
        ("Unwelcome Sprite", false),
        ("Voracious Tome-Skimmer", true),
    ] {
        let mut s = five_color_setup(&[creature, "Lightning Bolt"]);
        own(&mut s, creature);
        if off_turn {
            s.advance_to_active_step(1, StepKind::Main);
            s.pass_priority();
        }
        s.set_player_mana_pool(0, "RR");
        let before = zone_names(&s, 0, ZoneType::Hand).len();
        let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        cast_card(&mut s, bolt);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        target_opponent(&mut s);
        spend_colorless(&mut s);
        assert_eq!(
            s.game().state.stack_objects.len() + s.game().state.pending_triggers.len(),
            if off_turn { 2 } else { 1 }
        );
        if creature == "Voracious Tome-Skimmer" {
            resolve_top(&mut s);
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
            assert_eq!(zone_names(&s, 0, ZoneType::Hand).len(), before + 1);
            s.assert_life(0, 19);
        }
    }
}

/// A Merfolk gets you a token for each permanent that reached a hand,
/// including a token that then ceases to exist.
#[test]
fn wanderwine_farewell_replaces_returned_permanents_with_merfolk() {
    for merfolk in [true, false] {
        let mut s = five_color_setup(&["Wanderwine Farewell", "Hill Giant", "Adept Watershaper"]);
        if merfolk {
            own(&mut s, "Adept Watershaper");
        }
        let first = theirs(&mut s, "Hill Giant");
        let second = theirs(&mut s, "Hill Giant");
        cast_owned(&mut s, "Wanderwine Farewell");
        aim(&mut s, first);
        aim(&mut s, second);
        pay_rest(&mut s);
        resolve_everything(&mut s);
        assert!(s.game().state.permanents[first].is_none());
        assert_eq!(
            s.battlefield_permanents_named(0, "Merfolk Token").len(),
            if merfolk { 2 } else { 0 }
        );
    }
}

/// Activatable while tapped (ruling).
#[test]
fn iron_shield_elf_discards_to_become_indestructible() {
    use crate::support::inspect::keywords;
    let mut s = five_color_setup(&["Iron-Shield Elf"]);
    let elf = own(&mut s, "Iron-Shield Elf");
    s.game_mut().state.permanents[elf].as_mut().unwrap().tapped = true;
    clear_hand(&mut s, 0);
    let fodder = force_new_card_in_hand(&mut s, 0, "Forest");
    activate(&mut s, elf, 0);
    select_card(&mut s, fodder);
    resolve_everything(&mut s);
    assert!(keywords(&s, elf).has(Keyword::Indestructible));
    assert!(tapped(&s, elf));
    assert!(zone_names(&s, 0, ZoneType::Hand).is_empty());
}

/// The exiled card follows normal timing and costs.
#[test]
fn kulrath_zealot_lends_the_top_card_through_next_turn() {
    let mut s = five_color_setup(&["Kulrath Zealot", "Hill Giant"]);
    let top = pin_top(&mut s, &["Hill Giant"]);
    enter_and_settle(&mut s, "Kulrath Zealot");
    resolve_everything(&mut s);
    assert_eq!(
        s.game().state.zones.zone_of(now(&s, top[0])),
        Some(ZoneType::Exile)
    );
    assert!(castable(&mut s, top[0]));

    let mut s = five_color_setup(&["Kulrath Zealot"]);
    clear_hand(&mut s, 0);
    let zealot = force_new_card_in_hand(&mut s, 0, "Kulrath Zealot");
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::ActivateCardAbility { object, .. } if *object == zealot),
    );
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let wanted = library_card(&s, 0, "Swamp");
    select_card(&mut s, wanted);
    resolve_everything(&mut s);
    assert_eq!(zone_names(&s, 0, ZoneType::Hand), ["Swamp"]);
}

/// The token is a tapped Mutavault that animates into every creature type and
/// stays a land. Changeling works in all zones.
#[test]
fn mutable_explorer_makes_a_tapped_mutavault() {
    let mut s = five_color_setup(&["Mutable Explorer"]);
    enter_and_settle(&mut s, "Mutable Explorer");
    resolve_everything(&mut s);
    let vault = s.battlefield_permanents_named(0, "Mutavault")[0];
    assert!(tapped(&s, vault));
    s.game_mut().state.permanents[vault]
        .as_mut()
        .unwrap()
        .tapped = false;
    activate(&mut s, vault, 0);
    pay_and_resolve(&mut s);
    assert_eq!(pt(&s, vault), (2, 2));
    let types = s.game().characteristics(vault);
    assert!(types.types.is_creature() && types.types.is_land());
}

// ---- Oracle ruling witnesses ------------------------------------------------

/// Only the face that's up is considered, and Doun's Mind's mana ability uses
/// no stack (CR 712.8, 605.3b).
#[test]
fn brigid_back_face_has_its_own_characteristics_and_a_stackless_mana_ability() {
    let mut s =
        five_color_unfunded_setup(&["Brigid, Clachan's Heart", "Gray Ogre", "Llanowar Elves"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let brigid = transformed(&mut s, "Brigid, Clachan's Heart", "G");
    let face = s.game().characteristics(brigid);
    assert_eq!(face.name, "Brigid, Doun's Mind");
    assert!(face.has_subtype("Soldier") && !face.has_subtype("Warrior"));
    assert!(face.colors.contains(&Color::Green));
    assert!(!face.colors.contains(&Color::White));
    let spell = force_new_card_in_hand(&mut s, 0, "Llanowar Elves");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, spell);
    pay_rest(&mut s);
    // Only the spell: the mana arrived without an ability on the stack.
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert!(tapped(&s, brigid));
}

/// Persist returns a new object: attachments and other counters stay behind
/// (CR 400.7).
#[test]
fn isilu_persist_returns_a_new_object_without_attachments_or_counters() {
    let mut s = five_color_setup(&[
        "Eirdu, Carrier of Dawn",
        "Gray Ogre",
        "Bark of Doran",
        "Lightning Bolt",
    ]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    transformed(&mut s, "Eirdu, Carrier of Dawn", "B");
    next_first_main(&mut s);
    answer_payments(&mut s, false);
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    let bark = s.force_permanent_on_battlefield(0, "Bark of Doran");
    s.set_player_mana_pool(0, "20");
    activate(&mut s, bark, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    for _ in 0..2 {
        if let Some(&victim) = s.battlefield_permanents_named(0, "Gray Ogre").first() {
            s.set_player_mana_pool(0, "R");
            bolt(&mut s, victim);
            resolve_everything(&mut s);
        }
        if let Some(&again) = s.battlefield_permanents_named(0, "Gray Ogre").first() {
            if counters_of(&s, again, CounterKind::MinusOneMinusOne) == 1 {
                break;
            }
        }
    }
    let again = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    assert_eq!(counters_of(&s, again, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(counters_of(&s, again, CounterKind::MinusOneMinusOne), 1);
    assert_eq!(pt(&s, again), (1, 1), "the Bark stayed unattached");
    assert_eq!(on_battlefield(&s, 0, "Bark of Doran"), 1);
}

/// Sacrificing Eirdu to a mana ability while casting takes convoke with it
/// before the costs are paid (CR 601.2g-h).
#[test]
fn sacrificing_eirdu_while_casting_removes_convoke() {
    let mut s = five_color_unfunded_setup(&[
        "Eirdu, Carrier of Dawn",
        "Bolg's Company",
        "Hill Giant",
        "Gray Ogre",
    ]);
    let eirdu = s.force_permanent_on_battlefield(0, "Eirdu, Carrier of Dawn");
    until_end_of_turn(
        &mut s,
        eirdu,
        Modification::AddSubtypes(vec!["Goblin".to_string()]),
    );
    let company = s.force_permanent_on_battlefield(0, "Bolg's Company");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    s.set_player_mana_pool(0, "RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, giant);
    assert!(convokes(&s, ogre));
    tap_for_mana(&mut s, company);
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        let fodder = card_of(&s, eirdu);
        select_card(&mut s, fodder);
    }
    assert!(s.game().state.permanents[eirdu].is_none());
    assert!(!convokes(&s, ogre));
}

/// A prevention effect may still apply to the enchanted creature; it just
/// gets no counters (CR 614.17c).
#[test]
fn blossombind_lets_anti_venom_prevent_damage_without_counters() {
    let mut s = five_color_setup(&[
        "Blossombind",
        "Anti-Venom, Horrifying Healer",
        "Lightning Bolt",
    ]);
    let venom = s.force_permanent_on_battlefield(0, "Anti-Venom, Horrifying Healer");
    blossombind(&mut s, venom);
    bolt(&mut s, venom);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, venom, CounterKind::PlusOnePlusOne), 0);
    assert_eq!(s.game().state.permanents[venom].as_ref().unwrap().damage, 0);
}

/// A token that is itself a copy is copied for what it copies (CR 707.3).
#[test]
fn every_command_copying_a_token_copy_yields_the_original_values() {
    for (name, creature, other) in COPYING_COMMANDS {
        let mut s = five_color_setup(&[name, creature]);
        let original = s.force_permanent_on_battlefield(0, creature);
        let printed = pt(&s, original);
        let copy_of = |s: &mut Scenario, target: PermanentId| {
            let before = s.battlefield_permanents_named(0, creature);
            command(
                s,
                name,
                [0, other],
                &[Target::Permanent(target), opponent()],
            );
            resolve_everything(s);
            let after = s.battlefield_permanents_named(0, creature);
            *after.iter().find(|id| !before.contains(id)).unwrap()
        };
        let token = copy_of(&mut s, original);
        set_counters(&mut s, token, CounterKind::PlusOnePlusOne, 2);
        s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
        let second = copy_of(&mut s, token);
        assert_eq!(pt(&s, second), printed, "{name}");
        assert_eq!(counters_of(&s, second, CounterKind::PlusOnePlusOne), 0);
    }
}

/// The token's enters abilities trigger and its "enters with" abilities apply.
#[test]
fn every_command_copy_enters_with_abilities() {
    for (name, _, other) in COPYING_COMMANDS {
        let mut s = five_color_setup(&[name, "Changeling Wayfinder"]);
        let original = s.force_permanent_on_battlefield(0, "Changeling Wayfinder");
        command(
            &mut s,
            name,
            [0, other],
            &[Target::Permanent(original), opponent()],
        );
        s.advance_until(
            |s| s.action_space().kind == ActionSpaceKind::LookAndSelect,
            "the copied search".to_string(),
        );
        assert_eq!(on_battlefield(&s, 0, "Changeling Wayfinder"), 2, "{name}");
    }
    let mut s = five_color_setup(&["Ashling's Command", "Moonshadow"]);
    let original = s.force_permanent_on_battlefield(0, "Moonshadow");
    command(
        &mut s,
        "Ashling's Command",
        [0, 1],
        &[Target::Permanent(original), opponent()],
    );
    resolve_everything(&mut s);
    let token = s
        .battlefield_permanents_named(0, "Moonshadow")
        .into_iter()
        .find(|&id| id != original)
        .unwrap();
    assert_eq!(counters_of(&s, token, CounterKind::MinusOneMinusOne), 6);
}

/// Grub's copy of a token, or of a creature copying something else, takes the
/// values that creature has (CR 707.3).
#[test]
fn grub_storied_matriarch_copies_a_token_and_a_copy() {
    let mut s = five_color_unfunded_setup(&["Grub, Storied Matriarch", "Clachan Festival"]);
    enter_and_settle(&mut s, "Clachan Festival");
    let kithkin = s.battlefield_permanents_named(0, "Kithkin Token");
    let grub = transformed(&mut s, "Grub, Storied Matriarch", "R");
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, grub);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    answer_blight(&mut s, Some(kithkin[0]));
    let tokens = s.battlefield_permanents_named(0, "Kithkin Token");
    assert_eq!(tokens.len(), 2, "one died, one was made");
    let made = *tokens.iter().find(|id| !kithkin.contains(id)).unwrap();
    assert_eq!(pt(&s, made), (1, 1));
    assert!(tapped(&s, made));

    let mut s = five_color_unfunded_setup(&[
        "Grub, Storied Matriarch",
        "Mirrorform",
        "Gray Ogre",
        "Sol Ring",
    ]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    s.set_player_mana_pool(0, "20UUUU");
    mirrorform(&mut s, ogre);
    let grub = transformed(&mut s, "Grub, Storied Matriarch", "R");
    assert_eq!(name_of(&s, grub), "Grub, Notorious Auntie");
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, grub);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    answer_blight(&mut s, Some(ring));
    let ogres = s.battlefield_permanents_named(0, "Gray Ogre");
    assert_eq!(
        ogres.len(),
        2,
        "the Ring and a token copy of what it copies"
    );
}

/// X counts attackers as the ability resolves; the creature put onto the
/// battlefield was never declared, so its attack trigger stays quiet, and its
/// controller picks whom it attacks (CR 508.4).
#[test]
fn kinscaer_sentry_chooses_the_defender_and_triggers_no_attack_abilities() {
    let mut s = five_color_setup(&["Kinscaer Sentry", "Gray Ogre", "Ajani, Caller of the Pride"]);
    let sentry = own(&mut s, "Kinscaer Sentry");
    let ogre = own(&mut s, "Gray Ogre");
    clear_summoning_sickness(&mut s, sentry);
    clear_summoning_sickness(&mut s, ogre);
    let ajani = theirs(&mut s, "Ajani, Caller of the Pride");
    set_counters(&mut s, ajani, CounterKind::Loyalty, 4);
    clear_hand(&mut s, 0);
    let second = force_new_card_in_hand(&mut s, 0, "Kinscaer Sentry");
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with_group(&mut s, &[sentry, ogre]);
    pass_until(&mut s, ActionSpaceKind::Priority);
    resolve_top(&mut s);
    assert_eq!(offered_cards(&s), [now(&s, second)], "X is two");
    select_card(&mut s, second);
    // The attack's other Sentry has an attack trigger, and the new one is
    // free to attack the planeswalker.
    assert!(s.choose_target(Target::Permanent(ajani)));
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.game().state.pending_triggers.is_empty());
}

/// A setter that starts later wins over Figure of Fable's, an earlier one was
/// overwritten, modifiers and counters always apply, and switching comes last
/// (CR 613.4).
#[test]
fn figure_of_fable_and_noggle_order_setters_modifiers_and_switches() {
    let mut s = five_color_setup(&["Figure of Fable", "Noggle the Mind"]);
    let figure = s.force_permanent_on_battlefield(0, "Figure of Fable");
    until_end_of_turn(&mut s, figure, Modification::SwitchPt);
    set_base(&mut s, figure, 9);
    grow(&mut s, figure, 0);
    pump(&mut s, figure);
    assert_eq!(pt(&s, figure), (4, 4), "2/3 plus +2/+1, switched");
    set_base(&mut s, figure, 6);
    assert_eq!(pt(&s, figure), (7, 8));

    s.set_player_mana_pool(0, "20UUUU");
    cast_owned(&mut s, "Noggle the Mind");
    assert!(s.choose_target(Target::Permanent(figure)));
    pay_and_resolve(&mut s);
    assert_eq!(pt(&s, figure), (2, 3), "1/1 plus +2/+1, switched");
}

/// Deepway Navigator's pump counts declared Merfolk attackers only, not one
/// put onto the battlefield attacking (CR 508.4).
#[test]
fn deepway_navigator_ignores_a_merfolk_put_into_the_attack() {
    let mut s = five_color_setup(&[
        "Deepway Navigator",
        "Adept Watershaper",
        "Kinscaer Sentry",
        "Encumbered Reejerey",
    ]);
    let navigator = own(&mut s, "Deepway Navigator");
    let sentry = own(&mut s, "Kinscaer Sentry");
    let merfolk = own(&mut s, "Adept Watershaper");
    for id in [navigator, sentry, merfolk] {
        clear_summoning_sickness(&mut s, id);
    }
    clear_hand(&mut s, 0);
    let put = force_new_card_in_hand(&mut s, 0, "Encumbered Reejerey");
    s.advance_to_step(StepKind::DeclareAttackers);
    // Two Merfolk attack, and a third arrives attacking.
    attack_with_group(&mut s, &[navigator, merfolk, sentry]);
    pass_until(&mut s, ActionSpaceKind::Priority);
    resolve_top(&mut s);
    select_card(&mut s, put);
    resolve_everything(&mut s);
    assert_eq!(on_battlefield(&s, 0, "Encumbered Reejerey"), 1);
    assert_eq!(pt(&s, navigator), (2, 2));
}

/// The opponent learns the card a Scout takes, and nothing about the rest.
#[test]
fn eclipsed_scout_shows_the_opponent_only_the_card_it_takes() {
    let mut s = five_color_setup(&["Eclipsed Elf", "Llanowar Elves", "Forest", "Hill Giant"]);
    let top = pin_top(
        &mut s,
        &["Llanowar Elves", "Forest", "Hill Giant", "Hill Giant"],
    );
    let definition = |s: &Scenario, object| s.game().state[now(s, object)].definition_id.0;
    let taken = definition(&s, top[0]);
    let looked = [definition(&s, top[1]), definition(&s, top[2])];
    enter_battlefield(&mut s, "Eclipsed Elf");
    to_choice(&mut s);
    let before = Observation::for_player(s.game(), PlayerId(1));
    assert!(before.opponent.known_library.is_empty());
    assert!(before
        .opponent_cards
        .iter()
        .all(|card| !looked.contains(&(card.registry_key as u32))));
    select_card(&mut s, top[0]);
    resolve_everything(&mut s);
    let seen = Observation::for_player(s.game(), PlayerId(1));
    assert_eq!(seen.opponent.known_hand.get(&taken), Some(&1));
    assert!(looked
        .iter()
        .all(|id| !seen.opponent.known_hand.contains_key(id)));
    assert!(seen.opponent.known_library.is_empty());
}

fn offers_pay_cost(s: &Scenario) -> bool {
    has_action(s, |a| matches!(a, Action::PayCost { .. }))
        && has_action(s, |a| matches!(a, Action::Decline { .. }))
}

fn asked_to_conspire(s: &Scenario) -> bool {
    s.game().pending_choice.as_ref().is_some_and(|choice| {
        matches!(
            choice,
            PendingChoice::CastCostChoice {
                step: CastChoiceStep::Conspire,
                ..
            }
        )
    })
}

/// Bolt the opponent with `creatures` beside `schemes` copies of Raiding
/// Schemes, answering yes to `pay` conspire offers.
fn conspire_a_bolt(creatures: &[&str], schemes: usize, pay: usize) -> (Scenario, Vec<PermanentId>) {
    let mut deck = vec!["Raiding Schemes", "Lightning Bolt"];
    deck.extend_from_slice(creatures);
    let mut s = five_color_unfunded_setup(&deck);
    for _ in 0..schemes {
        s.force_permanent_on_battlefield(0, "Raiding Schemes");
    }
    let creatures: Vec<_> = creatures
        .iter()
        .map(|name| s.force_permanent_on_battlefield(0, name))
        .collect();
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, bolt);
    for _ in 0..pay {
        assert!(asked_to_conspire(&s) && offers_pay_cost(&s));
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    if asked_to_conspire(&s) {
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    target_opponent(&mut s);
    // The taps are chosen as the cost is paid.
    for _ in 0..8 {
        if s.game().pending_choice.is_none() {
            break;
        }
        choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    }
    (s, creatures)
}

fn tapped_count(s: &Scenario, creatures: &[PermanentId]) -> usize {
    creatures.iter().filter(|&&id| tapped(s, id)).count()
}

#[test]
fn raiding_schemes_conspire_taps_two_sharing_a_color_and_copies_once() {
    // Summoning-sick creatures can conspire: it is not a {T} cost.
    let (mut s, creatures) = conspire_a_bolt(&["Gray Ogre", "Hill Giant"], 1, 1);
    assert_eq!(tapped_count(&s, &creatures), 2);
    resolve_everything_keeping_targets(&mut s);
    assert_eq!(s.game().state.players[1].life, 14);
}

#[test]
fn raiding_schemes_conspire_can_be_declined() {
    let (mut s, creatures) = conspire_a_bolt(&["Gray Ogre", "Hill Giant"], 1, 0);
    assert_eq!(tapped_count(&s, &creatures), 0);
    resolve_everything_keeping_targets(&mut s);
    assert_eq!(s.game().state.players[1].life, 17);
}

#[test]
fn raiding_schemes_conspire_needs_two_creatures_sharing_a_color() {
    for creatures in [&["Gray Ogre", "Savannah Lions"][..], &["Gray Ogre"][..]] {
        let (mut s, creatures) = conspire_a_bolt(creatures, 1, 0);
        assert_eq!(tapped_count(&s, &creatures), 0);
        resolve_everything_keeping_targets(&mut s);
        assert_eq!(s.game().state.players[1].life, 17);
    }
}

/// A colorless noncreature spell shares no color with anything (CR 702.78a), until
/// Painter's Servant makes it the chosen color (CR 105.2) and the Ogre and
/// Giant, both red, can conspire it.
#[test]
fn raiding_schemes_conspires_a_colorless_spell_only_once_painted() {
    use managym::state::{mana::Color, permanent::ValueChoice};
    for painted in [false, true] {
        let mut s = five_color_unfunded_setup(&[
            "Raiding Schemes",
            "Painter's Servant",
            "Sol Ring",
            "Gray Ogre",
            "Hill Giant",
        ]);
        s.force_permanent_on_battlefield(0, "Raiding Schemes");
        s.force_permanent_on_battlefield(0, "Gray Ogre");
        s.force_permanent_on_battlefield(0, "Hill Giant");
        if painted {
            let servant = s.force_permanent_on_battlefield(0, "Painter's Servant");
            s.game_mut().state.permanents[servant]
                .as_mut()
                .unwrap()
                .chosen = Some(std::sync::Arc::new(ValueChoice::Color(Color::Red)));
            s.game_mut().scenario_refresh_priority().unwrap();
        }
        let spell = force_new_card_in_hand(&mut s, 0, "Sol Ring");
        s.set_player_mana_pool(0, "1");
        cast_card(&mut s, spell);
        assert_eq!(asked_to_conspire(&s), painted, "painted = {painted}");
    }
}

/// CR 702.78b: each instance is paid and triggers separately.
#[test]
fn raiding_schemes_two_instances_pay_and_copy_separately() {
    let four = ["Gray Ogre", "Hill Giant", "Gray Ogre", "Hill Giant"];
    let (mut s, creatures) = conspire_a_bolt(&four, 2, 2);
    assert_eq!(tapped_count(&s, &creatures), 4);
    resolve_everything_keeping_targets(&mut s);
    assert_eq!(s.game().state.players[1].life, 11);

    // Three creatures pay only one of the two.
    let (mut s, creatures) = conspire_a_bolt(&four[..3], 2, 1);
    assert_eq!(tapped_count(&s, &creatures), 2);
    resolve_everything_keeping_targets(&mut s);
    assert_eq!(s.game().state.players[1].life, 14);
}

/// A creature that must tap for the spell's mana can't also conspire.
#[test]
fn raiding_schemes_conspire_is_not_offered_when_it_would_strand_the_mana() {
    let mut s = five_color_unfunded_setup(&[
        "Raiding Schemes",
        "Giant Growth",
        "Llanowar Elves",
        "Giant Spider",
    ]);
    s.force_permanent_on_battlefield(0, "Raiding Schemes");
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    clear_summoning_sickness(&mut s, elves);
    s.force_permanent_on_battlefield(0, "Giant Spider");
    let growth = force_new_card_in_hand(&mut s, 0, "Giant Growth");
    cast_card(&mut s, growth);
    assert!(!asked_to_conspire(&s));
}

/// Keep each copy's targets and drain the stack.
fn resolve_everything_keeping_targets(s: &mut Scenario) {
    for _ in 0..24 {
        if s.game().state.stack_objects.is_empty()
            && s.game().state.pending_triggers.is_empty()
            && s.game().state.suspended_decision.is_none()
        {
            return;
        }
        if s.action_space().kind == ActionSpaceKind::OrderTriggers {
            s.step_action(0);
        } else if s.action_space().kind == ActionSpaceKind::Priority {
            s.pass_priority();
        } else if has_action(s, |a| matches!(a, Action::Decline { .. })) {
            choose(s, |a| matches!(a, Action::Decline { .. }));
        } else {
            target_opponent(s);
        }
    }
    panic!("stack did not drain: {:?}", s.action_space());
}

/// A copy of a permanent spell becomes a token as it resolves (CR 608.3f).
#[test]
fn raiding_schemes_copy_of_a_permanent_spell_becomes_a_token() {
    let mut s = five_color_unfunded_setup(&["Raiding Schemes", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Raiding Schemes");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = force_new_card_in_hand(&mut s, 0, "Raiding Schemes");
    s.set_player_mana_pool(0, "RGGGG");
    cast_card(&mut s, second);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    for _ in 0..4 {
        if s.game().pending_choice.is_none() {
            break;
        }
        choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    }
    resolve_everything_keeping_targets(&mut s);
    let schemes = s.battlefield_permanents_named(0, "Raiding Schemes");
    let tokens = schemes
        .iter()
        .filter(|&&id| {
            let object = s.game().state.permanents[id].as_ref().unwrap().object;
            s.game().state[object].kind() == ObjectKind::Token
        })
        .count();
    assert_eq!((schemes.len(), tokens), (3, 1));
}

fn pt_of(s: &Scenario, id: PermanentId) -> (i32, i32) {
    s.game().characteristics(id).pt()
}

fn has_keyword(s: &Scenario, id: PermanentId, keyword: Keyword) -> bool {
    s.game().characteristics(id).keywords.has(keyword)
}

/// Attack with `attacker`, funding player 0 once the declare step has emptied
/// the pool.
fn tap_by_attacking(s: &mut Scenario, attacker: PermanentId) {
    clear_summoning_sickness(s, attacker);
    pass_until(s, ActionSpaceKind::DeclareAttacker);
    attack_with(s, attacker);
}

#[test]
fn aquitects_defenses_pumps_and_hexproofs_until_end_of_turn() {
    let mut s = five_color_setup(&["Aquitect's Defenses", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let aura = force_new_card_in_hand(&mut s, 0, "Aquitect's Defenses");
    cast_card(&mut s, aura);
    assert!(!s.choose_target(Target::Permanent(theirs)), "you control");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(pt_of(&s, ogre), (3, 4));
    assert!(has_keyword(&s, ogre, Keyword::Hexproof));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!has_keyword(&s, ogre, Keyword::Hexproof));
    assert_eq!(pt_of(&s, ogre), (3, 4));
}

/// Ruling: Cursecrafter sees other Goblins that die at the same time it does.
#[test]
fn boggart_cursecrafter_sees_goblins_dying_beside_it() {
    let mut s = five_color_setup(&["Boggart Cursecrafter", "Raging Goblin", "Day of Judgment"]);
    s.force_permanent_on_battlefield(0, "Boggart Cursecrafter");
    s.force_permanent_on_battlefield(0, "Raging Goblin");
    s.force_permanent_on_battlefield(0, "Raging Goblin");
    s.force_permanent_on_battlefield(1, "Raging Goblin");
    cast_owned(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    s.assert_life(1, 18);
    s.assert_life(0, 20);
}

#[test]
fn boggart_prankster_pumps_an_attacking_goblin() {
    let mut s = five_color_setup(&["Boggart Prankster", "Raging Goblin"]);
    s.force_permanent_on_battlefield(0, "Boggart Prankster");
    let goblin = s.force_permanent_on_battlefield(0, "Raging Goblin");
    tap_by_attacking(&mut s, goblin);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(goblin)));
    resolve_everything(&mut s);
    assert_eq!(pt_of(&s, goblin), (2, 1));
}

#[test]
fn dawnhand_eulogist_drains_only_with_an_elf_card_in_the_graveyard() {
    for (top, drained) in [("Llanowar Elves", true), ("Gray Ogre", false)] {
        let mut s = five_color_setup(&["Dawnhand Eulogist", "Llanowar Elves", "Gray Ogre"]);
        pin_top(&mut s, &[top, "Gray Ogre", "Gray Ogre"]);
        let size = library(&s, 0).len();
        enter_and_settle(&mut s, "Dawnhand Eulogist");
        // The Eulogist itself left the library too.
        assert!(library(&s, 0).len() <= size - 3);
        s.assert_life(0, if drained { 22 } else { 20 });
        s.assert_life(1, if drained { 18 } else { 20 });
    }
}

#[test]
fn glamermite_taps_or_untaps_a_creature() {
    for mode in [0, 1] {
        let mut s = five_color_setup(&["Glamermite", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = mode == 1;
        let id = library_card(&s, 0, "Glamermite");
        move_card(&mut s, id, ZoneType::Battlefield);
        s.game_mut().scenario_refresh_priority().unwrap();
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, mode);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(ogre)));
        resolve_everything(&mut s);
        assert_eq!(tapped(&s, ogre), mode == 0);
    }
}

#[test]
fn goldmeadow_nomad_exiles_itself_for_a_kithkin_as_a_sorcery() {
    let mut s = five_color_setup(&["Goldmeadow Nomad"]);
    let card = move_from_library(&mut s, 0, "Goldmeadow Nomad", ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    activate_card(&mut s, card, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(battlefield_count(&s, 0, "Kithkin Token"), 1);
}

#[test]
fn keep_out_damages_a_tapped_creature_or_destroys_an_enchantment() {
    for mode in [0, 1] {
        let mut s = five_color_setup(&["Keep Out", "Hill Giant", "Raiding Schemes"]);
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let untapped = s.force_permanent_on_battlefield(1, "Hill Giant");
        s.game_mut().state.permanents[giant]
            .as_mut()
            .unwrap()
            .tapped = true;
        let schemes = s.force_permanent_on_battlefield(1, "Raiding Schemes");
        let spell = force_new_card_in_hand(&mut s, 0, "Keep Out");
        cast_card(&mut s, spell);
        choose(
            &mut s,
            |a| matches!(a, Action::ChooseMode { mode: m, .. } if *m == mode),
        );
        let victim = if mode == 0 { giant } else { schemes };
        assert!(!s.choose_target(Target::Permanent(untapped)));
        assert!(s.choose_target(Target::Permanent(victim)));
        spend_colorless(&mut s);
        resolve_everything(&mut s);
        assert!(s.game().state.permanents[victim].is_none());
    }
}

/// Rulings: the exiled card returns when Liminal Hold leaves; if the Hold has
/// already left as its trigger resolves, nothing is exiled and you still gain
/// 2 life.
#[test]
fn liminal_hold_exiles_until_it_leaves_and_gains_two_life() {
    for hold_leaves_first in [false, true] {
        let mut s = five_color_setup(&["Liminal Hold", "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let ogre_card = card_of(&s, ogre);
        let hold = enter_until_target(&mut s, "Liminal Hold");
        assert!(s.choose_target(Target::Permanent(ogre)));
        if hold_leaves_first {
            move_card(&mut s, hold, ZoneType::Graveyard);
        }
        resolve_everything(&mut s);
        s.assert_life(0, 22);
        assert_eq!(
            battlefield_count(&s, 1, "Gray Ogre"),
            usize::from(hold_leaves_first)
        );
        if !hold_leaves_first {
            assert_eq!(zone_of(&s, now(&s, ogre_card)), Some(ZoneType::Exile));
            move_and_settle(&mut s, hold, ZoneType::Graveyard);
            assert_eq!(battlefield_count(&s, 1, "Gray Ogre"), 1);
        }
    }
}

#[test]
fn moonglove_extractor_draws_and_loses_a_life_on_attack() {
    let mut s = five_color_setup(&["Moonglove Extractor"]);
    let extractor = s.force_permanent_on_battlefield(0, "Moonglove Extractor");
    let size = library(&s, 0).len();
    tap_by_attacking(&mut s, extractor);
    resolve_everything(&mut s);
    assert_eq!(library(&s, 0).len(), size - 1);
    s.assert_life(0, 19);
}

/// Rulings: the returned creature is a new object without counters, and a
/// token does not return. Either way you get a changeling Shapeshifter.
#[test]
fn personify_flickers_a_creature_and_makes_a_shapeshifter() {
    let mut s = five_color_setup(&["Personify", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    let spell = force_new_card_in_hand(&mut s, 0, "Personify");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let returned = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    assert_eq!(pt_of(&s, returned), (2, 2));
    let token = s.battlefield_permanents_named(0, "Shapeshifter Token")[0];

    let spell = force_new_card_in_hand(&mut s, 0, "Personify");
    s.set_player_mana_pool(0, "WW");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(token)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert!(s.game().state.permanents[token].is_none());
    assert_eq!(battlefield_count(&s, 0, "Shapeshifter Token"), 1);
}

#[test]
fn pestered_wellguard_makes_a_faerie_when_it_becomes_tapped() {
    let mut s = five_color_setup(&["Pestered Wellguard"]);
    let wellguard = s.force_permanent_on_battlefield(0, "Pestered Wellguard");
    tap_by_attacking(&mut s, wellguard);
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Faerie Token"), 1);
}

/// Rimefire Torque counts permanents of the chosen type, then spends three
/// counters to copy the next instant or sorcery.
#[test]
fn rimefire_torque_charges_on_the_chosen_type_and_copies_the_next_spell() {
    let mut s = five_color_setup(&[
        "Rimefire Torque",
        "Raging Goblin",
        "Gray Ogre",
        "Divination",
    ]);
    cast_owned(&mut s, "Rimefire Torque");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Goblin");
    let torque = s.battlefield_permanents_named(0, "Rimefire Torque")[0];
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(counters_of(&s, torque, CounterKind::Charge), 0);
    for _ in 0..3 {
        enter_and_settle(&mut s, "Raging Goblin");
    }
    assert_eq!(counters_of(&s, torque, CounterKind::Charge), 3);
    activate(&mut s, torque, 0);
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, torque, CounterKind::Charge), 0);
    let size = library(&s, 0).len();
    cast_owned(&mut s, "Divination");
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    // Divination and its copy draw two each.
    assert!(library(&s, 0).len() <= size - 4);
}

#[test]
fn rimekin_recluse_returns_another_creature_or_none() {
    let mut s = five_color_setup(&["Rimekin Recluse", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_until_target(&mut s, "Rimekin Recluse");
    let recluse = s.battlefield_permanents_named(0, "Rimekin Recluse")[0];
    assert!(!s.choose_target(Target::Permanent(recluse)), "another");
    assert!(has_action(&s, |a| matches!(a, Action::Decline { .. })));
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 1, "Gray Ogre"), 0);
}

#[test]
fn riverguards_reflexes_pumps_grants_first_strike_and_untaps() {
    let mut s = five_color_setup(&["Riverguard's Reflexes", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    let spell = force_new_card_in_hand(&mut s, 0, "Riverguard's Reflexes");
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(pt_of(&s, ogre), (4, 4));
    assert!(has_keyword(&s, ogre, Keyword::FirstStrike));
    assert!(!tapped(&s, ogre));
}

#[test]
fn scarblade_scout_mills_two_and_shore_lurker_surveils_one() {
    let mut s = five_color_setup(&["Scarblade Scout", "Shore Lurker", "Gray Ogre"]);
    let top = pin_top(&mut s, &["Gray Ogre", "Gray Ogre"]);
    enter_and_settle(&mut s, "Scarblade Scout");
    for card in top {
        assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Graveyard));
    }
    let top = pin_top(&mut s, &["Gray Ogre"])[0];
    let id = library_card(&s, 0, "Shore Lurker");
    move_card(&mut s, id, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, top);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, now(&s, top)), Some(ZoneType::Graveyard));
}

#[test]
fn silvergill_peddler_loots_when_it_becomes_tapped() {
    let mut s = five_color_setup(&["Silvergill Peddler"]);
    let peddler = s.force_permanent_on_battlefield(0, "Silvergill Peddler");
    clear_hand(&mut s, 0);
    let size = library(&s, 0).len();
    tap_by_attacking(&mut s, peddler);
    resolve_everything(&mut s);
    assert_eq!(library(&s, 0).len(), size - 1);
}

#[test]
fn stratosoarer_grants_flying_and_landcycles_for_a_basic() {
    let mut s = five_color_setup(&["Stratosoarer", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    enter_until_target(&mut s, "Stratosoarer");
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);
    assert!(has_keyword(&s, ogre, Keyword::Flying));

    let card = force_new_card_in_hand(&mut s, 0, "Stratosoarer");
    s.set_player_mana_pool(0, "1U");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate_card(&mut s, card, 0);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, now(&s, card)), Some(ZoneType::Graveyard));
    let found = offered_cards(&s)[0];
    select_card(&mut s, found);
    assert_eq!(zone_of(&s, now(&s, found)), Some(ZoneType::Hand));
}

#[test]
fn summit_sentinel_draws_when_it_dies() {
    let mut s = five_color_setup(&["Summit Sentinel"]);
    let sentinel = s.force_permanent_on_battlefield(0, "Summit Sentinel");
    let size = library(&s, 0).len();
    let card = card_of(&s, sentinel);
    move_and_settle(&mut s, card, ZoneType::Graveyard);
    resolve_everything(&mut s);
    assert_eq!(library(&s, 0).len(), size - 1);
}

#[test]
fn tanufel_rimespeaker_draws_for_mana_value_four_or_greater() {
    for (spell, draws) in [("Gray Ogre", 0), ("Hill Giant", 1)] {
        let mut s = five_color_setup(&["Tanufel Rimespeaker", "Gray Ogre", "Hill Giant"]);
        s.force_permanent_on_battlefield(0, "Tanufel Rimespeaker");
        let card = force_new_card_in_hand(&mut s, 0, spell);
        let size = library(&s, 0).len();
        cast_card(&mut s, card);
        spend_colorless(&mut s);
        resolve_everything(&mut s);
        assert_eq!(library(&s, 0).len(), size - draws);
    }
}

#[test]
fn timid_shieldbearer_pumps_your_creatures_only() {
    let mut s = five_color_setup(&["Timid Shieldbearer", "Gray Ogre"]);
    let bearer = s.force_permanent_on_battlefield(0, "Timid Shieldbearer");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    activate(&mut s, bearer, 0);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(pt_of(&s, bearer), (3, 3));
    assert_eq!(pt_of(&s, theirs), (2, 2));
}

#[test]
fn tributary_vaulter_pumps_another_merfolk_when_tapped() {
    let mut s = five_color_setup(&["Tributary Vaulter", "Silvergill Peddler"]);
    let vaulter = s.force_permanent_on_battlefield(0, "Tributary Vaulter");
    let merfolk = s.force_permanent_on_battlefield(0, "Silvergill Peddler");
    tap_by_attacking(&mut s, vaulter);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(!s.choose_target(Target::Permanent(vaulter)), "another");
    assert!(s.choose_target(Target::Permanent(merfolk)));
    resolve_everything(&mut s);
    assert_eq!(pt_of(&s, merfolk), (4, 3));
}

/// Cast player 0's `name` from hand at `target` and resolve everything.
fn cast_at_and_resolve(s: &mut Scenario, name: &str, target: Target) {
    let card = force_new_card_in_hand(s, 0, name);
    cast_card(s, card);
    assert!(s.choose_target(target));
    spend_colorless(s);
    resolve_everything(s);
}

#[test]
fn crossroads_watcher_and_virulent_emissary_see_another_creature_enter() {
    let mut s = five_color_setup(&["Crossroads Watcher", "Virulent Emissary", "Gray Ogre"]);
    let watcher = s.force_permanent_on_battlefield(0, "Crossroads Watcher");
    enter_and_settle(&mut s, "Virulent Emissary");
    assert_eq!(
        pt_of(&s, watcher),
        (4, 3),
        "the Emissary is another creature"
    );
    s.assert_life(0, 20);
    enter_and_settle(&mut s, "Gray Ogre");
    assert_eq!(pt_of(&s, watcher), (5, 3));
    s.assert_life(0, 21);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(pt_of(&s, watcher), (3, 3));
}

#[test]
fn elder_auntie_and_flamekin_gildweaver_make_their_tokens() {
    let mut s = five_color_setup(&["Elder Auntie", "Flamekin Gildweaver"]);
    enter_and_settle(&mut s, "Elder Auntie");
    enter_and_settle(&mut s, "Flamekin Gildweaver");
    assert_eq!(battlefield_count(&s, 0, "Goblin Token"), 1);
    assert_eq!(battlefield_count(&s, 0, "Treasure Token"), 1);
}

/// Enraged Flamecaster and Kulrath Mystic care only about mana value 4 or
/// greater.
#[test]
fn big_spells_trigger_flamecaster_and_mystic() {
    for (spell, big) in [("Gray Ogre", false), ("Hill Giant", true)] {
        let mut s = five_color_setup(&[
            "Enraged Flamecaster",
            "Kulrath Mystic",
            "Gray Ogre",
            "Hill Giant",
        ]);
        s.force_permanent_on_battlefield(0, "Enraged Flamecaster");
        let mystic = s.force_permanent_on_battlefield(0, "Kulrath Mystic");
        cast_owned(&mut s, spell);
        spend_colorless(&mut s);
        resolve_everything(&mut s);
        s.assert_life(1, if big { 18 } else { 20 });
        assert_eq!(pt_of(&s, mystic), if big { (4, 4) } else { (2, 4) });
        assert_eq!(has_keyword(&s, mystic, Keyword::Vigilance), big);
    }
}

#[test]
fn flame_chain_mauler_pump_and_menace_end_at_cleanup() {
    let mut s = five_color_setup(&["Flame-Chain Mauler"]);
    let mauler = s.force_permanent_on_battlefield(0, "Flame-Chain Mauler");
    activate(&mut s, mauler, 0);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(pt_of(&s, mauler), (3, 2));
    assert!(has_keyword(&s, mauler, Keyword::Menace));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(pt_of(&s, mauler), (2, 2));
    assert!(!has_keyword(&s, mauler, Keyword::Menace));
}

#[test]
fn flaring_cinder_may_discard_to_draw() {
    for discard in [false, true] {
        let mut s = five_color_setup(&["Flaring Cinder", "Gray Ogre"]);
        clear_hand(&mut s, 0);
        let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
        let size = library(&s, 0).len();
        let id = library_card(&s, 0, "Flaring Cinder");
        move_card(&mut s, id, ZoneType::Battlefield);
        s.game_mut().scenario_refresh_priority().unwrap();
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        if discard {
            select_card(&mut s, ogre);
        } else {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
        resolve_everything(&mut s);
        // The Cinder came out of the library either way.
        assert_eq!(library(&s, 0).len(), size - 1 - usize::from(discard));
    }
}

#[test]
fn gilt_leafs_embrace_grants_indestructible_only_this_turn() {
    let mut s = five_color_setup(&["Gilt-Leaf's Embrace", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast_at_and_resolve(&mut s, "Gilt-Leaf's Embrace", Target::Permanent(ogre));
    assert_eq!(pt_of(&s, ogre), (4, 2));
    assert!(has_keyword(&s, ogre, Keyword::Indestructible));
    assert!(has_keyword(&s, ogre, Keyword::Trample));
    s.advance_to_active_step(1, StepKind::Main);
    assert!(!has_keyword(&s, ogre, Keyword::Indestructible));
    assert_eq!(pt_of(&s, ogre), (4, 2));
}

#[test]
fn great_forest_druid_adds_one_mana_of_any_color() {
    let mut s = five_color_unfunded_setup(&["Great Forest Druid"]);
    s.allow_priority_floats();
    let druid = s.force_permanent_on_battlefield(0, "Great Forest Druid");
    clear_summoning_sickness(&mut s, druid);
    activate(&mut s, druid, 0);
    choose_mode(&mut s, 2);
    assert!(tapped(&s, druid));
    let pool = &s.game().state.players[0].mana_pool;
    assert_eq!(pool.total(), 1);
}

/// Impolite Entrance, Reckless Ransacking and Tweeze: an illegal target
/// fizzles the whole spell, so nothing else happens either.
#[test]
fn spells_with_one_illegal_target_do_nothing() {
    for name in ["Impolite Entrance", "Reckless Ransacking", "Tweeze"] {
        let mut s = five_color_setup(&[name, "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let spell = force_new_card_in_hand(&mut s, 0, name);
        let size = library(&s, 0).len();
        cast_card(&mut s, spell);
        assert!(s.choose_target(Target::Permanent(ogre)));
        spend_colorless(&mut s);
        let card = card_of(&s, ogre);
        move_card(&mut s, card, ZoneType::Graveyard);
        resolve_everything(&mut s);
        assert_eq!(library(&s, 0).len(), size, "{name}");
        assert_eq!(battlefield_count(&s, 0, "Treasure Token"), 0, "{name}");
    }
}

#[test]
fn impolite_entrance_and_reckless_ransacking_resolve() {
    let mut s = five_color_setup(&["Impolite Entrance", "Reckless Ransacking", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let size = library(&s, 0).len();
    cast_at_and_resolve(&mut s, "Impolite Entrance", Target::Permanent(ogre));
    assert!(has_keyword(&s, ogre, Keyword::Haste));
    assert!(has_keyword(&s, ogre, Keyword::Trample));
    // One card left the library to be cast and one was drawn.
    assert_eq!(library(&s, 0).len(), size - 2);
    cast_at_and_resolve(&mut s, "Reckless Ransacking", Target::Permanent(ogre));
    assert_eq!(pt_of(&s, ogre), (5, 4));
    assert_eq!(battlefield_count(&s, 0, "Treasure Token"), 1);
}

/// Lys Alana Informant surveils and Noggle Robber makes a Treasure both when
/// they enter and when they die.
#[test]
fn informant_and_robber_trigger_on_entry_and_death() {
    let mut s = five_color_setup(&["Lys Alana Informant", "Noggle Robber", "Gray Ogre"]);
    let robber = enter_and_settle(&mut s, "Noggle Robber");
    move_and_settle(&mut s, robber, ZoneType::Graveyard);
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Treasure Token"), 2);

    let top = pin_top(&mut s, &["Gray Ogre"])[0];
    let id = library_card(&s, 0, "Lys Alana Informant");
    let informant = move_card(&mut s, id, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, top);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, now(&s, top)), Some(ZoneType::Graveyard));
    let top = pin_top(&mut s, &["Gray Ogre"])[0];
    move_card(&mut s, informant, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, top);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, now(&s, top)), Some(ZoneType::Graveyard));
}

#[test]
fn pitiless_fists_pumps_then_fights() {
    let mut s = five_color_setup(&["Pitiless Fists", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let aura = force_new_card_in_hand(&mut s, 0, "Pitiless Fists");
    cast_card(&mut s, aura);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(giant)));
    resolve_everything(&mut s);
    // 4/4 after the Aura: the Giant dies, the Ogre survives 3 damage.
    assert!(s.game().state.permanents[giant].is_none());
    assert_eq!(pt_of(&s, ogre), (4, 4));
}

#[test]
fn sear_deals_four_damage() {
    let mut s = five_color_setup(&["Sear", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    cast_at_and_resolve(&mut s, "Sear", Target::Permanent(giant));
    assert!(s.game().state.permanents[giant].is_none());
}

#[test]
fn stoic_grove_guide_exiles_itself_for_an_elf() {
    let mut s = five_color_setup(&["Stoic Grove-Guide"]);
    let card = move_from_library(&mut s, 0, "Stoic Grove-Guide", ZoneType::Graveyard);
    s.set_player_mana_pool(0, "1B");
    s.game_mut().scenario_refresh_priority().unwrap();
    activate_card(&mut s, card, 0);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert_eq!(battlefield_count(&s, 0, "Elf Token"), 1);
}

#[test]
fn surly_farrier_pumps_only_at_sorcery_speed() {
    let mut s = five_color_setup(&["Surly Farrier", "Gray Ogre"]);
    let farrier = s.force_permanent_on_battlefield(0, "Surly Farrier");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, farrier);
    activate(&mut s, farrier, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);
    assert_eq!(pt_of(&s, ogre), (3, 3));
    assert!(has_keyword(&s, ogre, Keyword::Vigilance));
    s.advance_to_active_step(0, StepKind::End);
    s.game_mut().state.permanents[farrier]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, farrier));
}

#[test]
fn tweeze_hits_a_player_and_may_loot() {
    let mut s = five_color_setup(&["Tweeze", "Gray Ogre"]);
    clear_hand(&mut s, 0);
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let tweeze = force_new_card_in_hand(&mut s, 0, "Tweeze");
    let size = library(&s, 0).len();
    cast_card(&mut s, tweeze);
    target_opponent(&mut s);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, ogre);
    resolve_everything(&mut s);
    s.assert_life(1, 17);
    assert_eq!(library(&s, 0).len(), size - 1);
}

#[test]
fn unforgiving_aim_has_three_modes() {
    for mode in [0, 1, 2] {
        let mut s = five_color_setup(&["Unforgiving Aim", "Wind Drake", "Raiding Schemes"]);
        let drake = s.force_permanent_on_battlefield(1, "Wind Drake");
        let schemes = s.force_permanent_on_battlefield(1, "Raiding Schemes");
        let spell = force_new_card_in_hand(&mut s, 0, "Unforgiving Aim");
        cast_card(&mut s, spell);
        choose(
            &mut s,
            |a| matches!(a, Action::ChooseMode { mode: m, .. } if *m == mode),
        );
        if mode < 2 {
            assert!(s.choose_target(Target::Permanent([drake, schemes][mode])));
        }
        spend_colorless(&mut s);
        resolve_everything(&mut s);
        assert_eq!(s.game().state.permanents[drake].is_none(), mode == 0);
        assert_eq!(s.game().state.permanents[schemes].is_none(), mode == 1);
        assert_eq!(
            battlefield_count(&s, 0, "Elf Token"),
            usize::from(mode == 2)
        );
    }
}

#[test]
fn wanderbrine_preacher_gains_two_and_distracter_shrinks_when_tapped() {
    let mut s = five_color_setup(&[
        "Wanderbrine Preacher",
        "Wanderwine Distracter",
        "Hill Giant",
    ]);
    let preacher = s.force_permanent_on_battlefield(0, "Wanderbrine Preacher");
    let distracter = s.force_permanent_on_battlefield(0, "Wanderwine Distracter");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    clear_summoning_sickness(&mut s, preacher);
    clear_summoning_sickness(&mut s, distracter);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with_group(&mut s, &[preacher, distracter]);
    for _ in 0..4 {
        match s.action_space().kind {
            ActionSpaceKind::OrderTriggers => s.step_action(0),
            ActionSpaceKind::ChooseTarget => {
                assert!(s.choose_target(Target::Permanent(giant)))
            }
            _ => break,
        }
    }
    resolve_everything(&mut s);
    s.assert_life(0, 22);
    assert_eq!(pt_of(&s, giant), (0, 3));
}

/// Activate Mirrormind Crown's equip onto `host` and let it resolve.
fn equip_crown(s: &mut Scenario, crown: PermanentId, host: PermanentId) {
    activate(s, crown, 0);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(host)));
    }
    spend_colorless(s);
    resolve_everything(s);
}

/// Cast a Dragon Fodder (two 1/1 Goblins) and resolve until it asks about a
/// replacement, or until it is done.
fn cast_fodder(s: &mut Scenario) {
    let fodder = force_new_card_in_hand(s, 0, "Dragon Fodder");
    cast_card(s, fodder);
    spend_colorless(s);
    pass_until(s, ActionSpaceKind::Priority);
    resolve_top(s);
}

fn offers_decline(s: &Scenario) -> bool {
    has_action(s, |a| matches!(a, Action::Decline { .. }))
}

fn apply_replacement(s: &mut Scenario, mode: usize) {
    choose(
        s,
        |a| matches!(a, Action::ChooseMode { mode: m, .. } if *m == mode),
    );
}

fn crown_scene(extra: &[&str]) -> (Scenario, PermanentId, PermanentId) {
    let mut names = vec!["Mirrormind Crown", "Hill Giant", "Dragon Fodder"];
    names.extend(extra);
    let mut s = five_color_setup(&names);
    let crown = s.force_permanent_on_battlefield(0, "Mirrormind Crown");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    (s, crown, giant)
}

#[test]
fn mirrormind_crown_copies_the_equipped_creature_the_first_time_each_turn() {
    let (mut s, crown, giant) = crown_scene(&[]);
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 2);
    equip_crown(&mut s, crown, giant);

    cast_fodder(&mut s);
    assert!(offers_decline(&s));
    apply_replacement(&mut s, 0);
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Goblin Token"), 0);
    let giants = s.battlefield_permanents_named(0, "Hill Giant");
    assert_eq!(giants.len(), 3);
    // Copiable values only: the counters stay on the original.
    for copy in giants.into_iter().filter(|&id| id != giant) {
        assert_eq!(pt_of(&s, copy), (3, 3));
    }

    cast_fodder(&mut s);
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Goblin Token"), 2);
    assert_eq!(battlefield_count(&s, 0, "Hill Giant"), 3);
}

#[test]
fn mirrormind_crown_declined_creation_was_still_the_first_one() {
    let (mut s, crown, giant) = crown_scene(&[]);
    equip_crown(&mut s, crown, giant);

    cast_fodder(&mut s);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Goblin Token"), 2);

    cast_fodder(&mut s);
    assert!(!offers_decline(&s));
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Goblin Token"), 4);
    assert_eq!(battlefield_count(&s, 0, "Hill Giant"), 1);
}

#[test]
fn mirrormind_crown_ignores_tokens_made_before_it_was_attached() {
    let (mut s, crown, giant) = crown_scene(&[]);
    // Unattached, it replaces nothing.
    cast_fodder(&mut s);
    assert!(!offers_decline(&s));
    resolve_everything(&mut s);

    equip_crown(&mut s, crown, giant);
    cast_fodder(&mut s);
    assert!(!offers_decline(&s));
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Goblin Token"), 4);
}

#[test]
fn mirrormind_crown_and_doubling_season_apply_in_either_order() {
    for crown_first in [true, false] {
        let (mut s, crown, giant) = crown_scene(&["Doubling Season"]);
        s.force_permanent_on_battlefield(0, "Doubling Season");
        equip_crown(&mut s, crown, giant);

        cast_fodder(&mut s);
        let labels = mode_labels(&s);
        let copy = labels
            .iter()
            .position(|label| label.contains("copies of"))
            .unwrap();
        apply_replacement(&mut s, if crown_first { copy } else { 1 - copy });
        if !crown_first {
            // Doubled first; the Crown is then the only one left, and optional.
            assert!(offers_decline(&s));
            apply_replacement(&mut s, 0);
        }
        resolve_everything(&mut s);
        assert_eq!(battlefield_count(&s, 0, "Hill Giant"), 5);
        assert_eq!(battlefield_count(&s, 0, "Goblin Token"), 0);
    }
}

#[test]
fn mirrormind_crown_copies_have_the_creatures_enters_ability() {
    let mut s = five_color_setup(&["Mirrormind Crown", "Elder Auntie", "Dragon Fodder"]);
    let crown = s.force_permanent_on_battlefield(0, "Mirrormind Crown");
    let auntie = s.force_permanent_on_battlefield(0, "Elder Auntie");
    equip_crown(&mut s, crown, auntie);

    cast_fodder(&mut s);
    apply_replacement(&mut s, 0);
    for _ in 0..4 {
        if s.action_space().kind != ActionSpaceKind::OrderTriggers {
            break;
        }
        s.step_action(0);
    }
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Elder Auntie"), 3);
    // Each copy's own entry trigger made one Goblin.
    assert_eq!(battlefield_count(&s, 0, "Goblin Token"), 2);
}

#[test]
fn tam_gives_other_creatures_hexproof_from_their_own_colors() {
    let mut s = five_color_setup(&[
        "Tam, Mindful First-Year",
        "Hill Giant",
        "Wind Drake",
        "Lightning Bolt",
    ]);
    let tam = s.force_permanent_on_battlefield(1, "Tam, Mindful First-Year");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let drake = s.force_permanent_on_battlefield(1, "Wind Drake");
    assert!(!has_keyword(&s, tam, Keyword::Hexproof));
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    let targets = offered_targets(&s);
    assert!(!targets.contains(&Target::Permanent(giant)), "red from red");
    assert!(
        targets.contains(&Target::Permanent(drake)),
        "blue not from red"
    );
    assert!(targets.contains(&Target::Permanent(tam)), "only others");
}

#[test]
fn tam_makes_a_creature_all_colors_and_so_hexproof_from_each() {
    let mut s = five_color_setup(&[
        "Tam, Mindful First-Year",
        "Savannah Lions",
        "Lightning Bolt",
    ]);
    let tam = s.force_permanent_on_battlefield(0, "Tam, Mindful First-Year");
    let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
    clear_summoning_sickness(&mut s, tam);
    activate(&mut s, tam, 0);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(lions)));
    }
    resolve_everything(&mut s);
    assert_eq!(s.game().characteristics(lions).colors.len(), 5);

    s.pass_priority();
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    cast_card(&mut s, bolt);
    let targets = offered_targets(&s);
    assert!(!targets.contains(&Target::Permanent(lions)), "{targets:?}");
    assert!(targets.contains(&Target::Permanent(tam)));
}

#[test]
fn doran_discounts_tall_toughness_and_pumps_by_the_difference() {
    let mut s = five_color_unfunded_setup(&[
        "Doran, Besieged by Time",
        "Wall of Stone",
        "Hill Giant",
        "Savannah Lions",
    ]);
    let doran = s.force_permanent_on_battlefield(0, "Doran, Besieged by Time");
    let wall = force_new_card_in_hand(&mut s, 0, "Wall of Stone");
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    s.set_player_mana_pool(0, "RRR");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, giant), "3/3 pays full price");
    s.set_player_mana_pool(0, "RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, wall));

    let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
    clear_summoning_sickness(&mut s, doran);
    clear_summoning_sickness(&mut s, lions);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with_group(&mut s, &[doran, lions]);
    for _ in 0..4 {
        if s.action_space().kind != ActionSpaceKind::OrderTriggers {
            break;
        }
        s.step_action(0);
    }
    resolve_everything(&mut s);
    assert_eq!(pt_of(&s, doran), (5, 10));
    assert_eq!(pt_of(&s, lions), (3, 2));
}

#[test]
fn meek_attack_drops_a_small_creature_for_the_turn() {
    let mut s = five_color_setup(&["Meek Attack", "Savannah Lions", "Hill Giant"]);
    let meek = s.force_permanent_on_battlefield(0, "Meek Attack");
    let lions = force_new_card_in_hand(&mut s, 0, "Savannah Lions");
    let giant = force_new_card_in_hand(&mut s, 0, "Hill Giant");
    activate(&mut s, meek, 0);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Priority);
    resolve_top(&mut s);
    let offered = offered_cards(&s);
    assert!(offered.contains(&lions) && !offered.contains(&giant));
    select_card(&mut s, lions);
    resolve_everything(&mut s);
    let entered = s.battlefield_permanents_named(0, "Savannah Lions")[0];
    assert!(has_keyword(&s, entered, Keyword::Haste));
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with_group(&mut s, &[]);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(battlefield_count(&s, 0, "Savannah Lions"), 0);
}

/// CR 604.3: Tarmogoyf's characteristic-defining toughness applies in hand,
/// so a 2/3 is "toughness greater than power" for Doran.
#[test]
fn doran_reads_a_cda_toughness_off_the_battlefield() {
    let mut s = five_color_unfunded_setup(&[
        "Doran, Besieged by Time",
        "Tarmogoyf",
        "Traxos, Academy Guardian",
    ]);
    s.force_permanent_on_battlefield(0, "Doran, Besieged by Time");
    let goyf = force_new_card_in_hand(&mut s, 0, "Tarmogoyf");
    // Two card types make it 2/3; reading only its power would say 2/1.
    plant_in_graveyard(&mut s, 0, "Traxos, Academy Guardian");
    s.set_player_mana_pool(0, "G");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, goyf), "2/3 is discounted to {{G}}");
}

/// Meek Attack totals a Tarmogoyf's characteristic-defining power and
/// toughness (CR 604.3), not the printed placeholders.
#[test]
fn meek_attack_totals_cda_power_and_toughness_in_hand() {
    for large in [false, true] {
        let mut s = five_color_setup(&[
            "Meek Attack",
            "Tarmogoyf",
            "Traxos, Academy Guardian",
            "Lightning Bolt",
            "Mountain",
            "Savannah Lions",
        ]);
        let meek = s.force_permanent_on_battlefield(0, "Meek Attack");
        let goyf = force_new_card_in_hand(&mut s, 0, "Tarmogoyf");
        let lions = force_new_card_in_hand(&mut s, 0, "Savannah Lions");
        plant_in_graveyard(&mut s, 0, "Traxos, Academy Guardian");
        if large {
            plant_in_graveyard(&mut s, 0, "Lightning Bolt");
            plant_in_graveyard(&mut s, 1, "Mountain");
        }
        activate(&mut s, meek, 0);
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::Priority);
        resolve_top(&mut s);
        let offered = offered_cards(&s);
        assert!(offered.contains(&lions));
        assert_eq!(offered.contains(&goyf), !large, "large: {large}");
    }
}

#[test]
fn spry_and_mighty_draws_and_pumps_by_the_power_difference() {
    for creatures in [1, 3] {
        let mut s = five_color_setup(&["Spry and Mighty", "Hill Giant", "Savannah Lions"]);
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let lions: Vec<_> = (1..creatures)
            .map(|_| s.force_permanent_on_battlefield(0, "Savannah Lions"))
            .collect();
        let spell = force_new_card_in_hand(&mut s, 0, "Spry and Mighty");
        let size = library(&s, 0).len();
        cast_card(&mut s, spell);
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::Priority);
        resolve_top(&mut s);
        if let Some(&first) = lions.first() {
            let chosen = [card_of(&s, giant), card_of(&s, first)];
            for card in chosen {
                select_card(&mut s, card);
            }
        }
        resolve_everything(&mut s);
        if let Some(&first) = lions.first() {
            assert_eq!(library(&s, 0).len(), size - 1);
            assert_eq!(pt_of(&s, giant), (4, 4));
            assert_eq!(pt_of(&s, first), (3, 2));
            assert!(has_keyword(&s, first, Keyword::Trample));
            assert_eq!(pt_of(&s, lions[1]), (2, 1));
        } else {
            assert_eq!(library(&s, 0).len(), size);
            assert_eq!(pt_of(&s, giant), (3, 3));
        }
    }
}

/// You choose for both players; types are compared within one controller, and
/// a Changeling shares with any typed choice.
#[test]
fn winnowing_keeps_each_players_chosen_creature_and_its_kin() {
    let mut s = five_color_setup(&[
        "Winnowing",
        "Hill Giant",
        "Savannah Lions",
        "Changeling Wayfinder",
    ]);
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    s.force_permanent_on_battlefield(0, "Savannah Lions");
    s.force_permanent_on_battlefield(0, "Savannah Lions");
    s.force_permanent_on_battlefield(1, "Hill Giant");
    let theirs = s.force_permanent_on_battlefield(1, "Savannah Lions");
    s.force_permanent_on_battlefield(1, "Changeling Wayfinder");
    let spell = force_new_card_in_hand(&mut s, 0, "Winnowing");
    cast_card(&mut s, spell);
    pay_rest(&mut s);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Priority);
    resolve_top(&mut s);
    for chosen in [giant, theirs] {
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        let card = card_of(&s, chosen);
        select_card(&mut s, card);
    }
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Hill Giant"), 1);
    assert_eq!(battlefield_count(&s, 0, "Savannah Lions"), 0);
    assert_eq!(battlefield_count(&s, 1, "Hill Giant"), 0);
    assert_eq!(battlefield_count(&s, 1, "Savannah Lions"), 1);
    assert_eq!(battlefield_count(&s, 1, "Changeling Wayfinder"), 1);
}

/// Gain 2 with a lifelinked attacker, then let Bre's end step exile `top`.
fn bre_end_step(top: &str) -> (Scenario, ObjectId) {
    let mut s = five_color_setup(&["Bre of Clan Stoutarm", "Savannah Lions", "Hill Giant"]);
    let bre = s.force_permanent_on_battlefield(0, "Bre of Clan Stoutarm");
    let lions = s.force_permanent_on_battlefield(0, "Savannah Lions");
    clear_summoning_sickness(&mut s, bre);
    clear_summoning_sickness(&mut s, lions);
    activate(&mut s, bre, 0);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(lions)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    let card = pin_top(&mut s, &[top])[0];
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with_group(&mut s, &[lions]);
    s.advance_to_active_step(0, StepKind::End);
    resolve_top(&mut s);
    (s, card)
}

#[test]
fn bre_casts_a_spell_within_the_life_gained_and_keeps_a_bigger_one() {
    let (mut s, lions) = bre_end_step("Savannah Lions");
    select_card(&mut s, lions);
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Savannah Lions"), 2);

    let (mut s, giant) = bre_end_step("Hill Giant");
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, now(&s, giant)), Some(ZoneType::Hand));
}

#[test]
fn end_blaze_epiphany_exiles_cards_equal_to_the_dead_creatures_power() {
    let mut s = five_color_setup(&["End-Blaze Epiphany", "Hill Giant", "Savannah Lions"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let spell = force_new_card_in_hand(&mut s, 0, "End-Blaze Epiphany");
    let before = library(&s, 0).len();
    cast_card(&mut s, spell);
    choose_mode(&mut s, 3);
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Priority);
    resolve_top(&mut s);
    resolve_top(&mut s);
    assert_eq!(library(&s, 0).len(), before - 3);
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 3);
    select_card(&mut s, offered[0]);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, offered[0]), Some(ZoneType::Exile));
}

/// The opponent picks which X cards to reveal; you pick one of those. An
/// instant exiled this way is castable by you with any mana.
#[test]
fn taster_of_wares_takes_a_revealed_instant() {
    let mut s = five_color_setup(&["Taster of Wares", "Lightning Bolt", "Hill Giant"]);
    clear_hand(&mut s, 1);
    let bolt_card = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    force_new_card_in_hand(&mut s, 1, "Hill Giant");
    enter_until_target(&mut s, "Taster of Wares");
    target_opponent(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    select_card(&mut s, bolt_card);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(offered_cards(&s), vec![bolt_card]);
    select_card(&mut s, bolt_card);
    resolve_everything(&mut s);
    let exiled = now(&s, bolt_card);
    assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile));
    s.set_player_mana_pool(0, "G");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, exiled), "green mana pays the red cost");
}

#[test]
fn twilight_diviner_copies_a_creature_that_came_from_a_graveyard_once_a_turn() {
    let mut s = five_color_setup(&["Twilight Diviner", "Savannah Lions", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Twilight Diviner");
    let from_hand = force_new_card_in_hand(&mut s, 0, "Savannah Lions");
    move_and_settle(&mut s, from_hand, ZoneType::Battlefield);
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Savannah Lions"), 1);
    let giant = plant_in_graveyard(&mut s, 0, "Hill Giant");
    move_and_settle(&mut s, giant, ZoneType::Battlefield);
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Hill Giant"), 2);
    let again = plant_in_graveyard(&mut s, 0, "Savannah Lions");
    move_and_settle(&mut s, again, ZoneType::Battlefield);
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Savannah Lions"), 2);
}

/// Cast the creature Dawnhand Dissident exiled, paying three counters; an
/// opponent's exiled creature is never offered.
#[test]
fn dawnhand_dissident_casts_only_your_exiled_creatures_for_counters() {
    let mut s = five_color_setup(&["Dawnhand Dissident", "Wall of Stone", "Savannah Lions"]);
    let dissident = s.force_permanent_on_battlefield(0, "Dawnhand Dissident");
    let wall = s.force_permanent_on_battlefield(0, "Wall of Stone");
    clear_summoning_sickness(&mut s, dissident);
    let mine = plant_in_graveyard(&mut s, 0, "Savannah Lions");
    let theirs = plant_in_graveyard(&mut s, 1, "Savannah Lions");
    for card in [mine, theirs] {
        activate(&mut s, dissident, 1);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::GraveyardCard(card)));
        let holder = card_of(&s, wall);
        select_card(&mut s, holder);
        resolve_everything(&mut s);
        s.game_mut().state.permanents[dissident]
            .as_mut()
            .unwrap()
            .tapped = false;
    }
    let (mine, theirs) = (now(&s, mine), now(&s, theirs));
    assert_eq!(zone_of(&s, mine), Some(ZoneType::Exile));
    // Two blight 2 costs left four counters on creatures you control.
    assert!(castable(&mut s, mine));
    assert!(!can_cast(&s, theirs));
    cast_card(&mut s, mine);
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Savannah Lions"), 1);
    assert_eq!(counters_of(&s, wall, CounterKind::MinusOneMinusOne), 1);
}

#[test]
fn maralen_casts_one_spell_from_this_turns_exile_within_her_count() {
    let mut s = five_color_setup(&[
        "Maralen, Fae Ascendant",
        "Savannah Lions",
        "Gray Ogre",
        "Hill Giant",
    ]);
    let top = pin_library_top(&mut s, 1, &["Savannah Lions", "Hill Giant"]);
    enter_until_target(&mut s, "Maralen, Fae Ascendant");
    target_opponent(&mut s);
    resolve_everything(&mut s);
    let (cheap, dear) = (now(&s, top[0]), now(&s, top[1]));
    assert_eq!(zone_of(&s, cheap), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, dear), Some(ZoneType::Exile));
    // One Elf Faerie counts once: mana value 1 fits, 4 does not.
    assert!(castable(&mut s, cheap));
    assert!(!can_cast(&s, dear));
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(!castable(&mut s, cheap), "exiled on an earlier turn");
}

/// Choose `target` for the pending targeting clause and finish paying.
fn choose_and_pay(s: &mut Scenario, target: Target) {
    pass_until(s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(target), "{:?}", offered_targets(s));
    spend_colorless(s);
}

/// Dawn-Blessed Pennant offers the eight Lorwyn types, and "the chosen type"
/// still reads after the Pennant sacrificed itself (CR 608.2h).
#[test]
fn dawn_blessed_pennant_returns_a_chosen_type_card_after_it_is_sacrificed() {
    let mut s = five_color_setup(&["Dawn-Blessed Pennant", "Llanowar Elves", "Gray Ogre"]);
    let pennant = force_new_card_in_hand(&mut s, 0, "Dawn-Blessed Pennant");
    cast_card(&mut s, pennant);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(offer_labels(&s).len(), 8, "{:?}", offer_labels(&s));
    choose_entry_value(&mut s, "Elf");
    settle(&mut s);

    let life = s.life(0);
    enter_and_settle(&mut s, "Llanowar Elves");
    resolve_everything(&mut s);
    enter_and_settle(&mut s, "Gray Ogre");
    resolve_everything(&mut s);
    assert_eq!(s.life(0), life + 1, "only the Elf");

    let elf = plant_in_graveyard(&mut s, 0, "Llanowar Elves");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let pennant = now(&s, pennant);
    let pennant = s.game().state.permanent_of(pennant).unwrap();
    s.set_player_mana_pool(0, "CC");
    activate(&mut s, pennant, 0);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert_eq!(offered_targets(&s).len(), 1, "only the Elf card");
    let target = offered_targets(&s)[0];
    choose_and_pay(&mut s, target);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, elf), Some(ZoneType::Hand));
}

/// Eclipsed Realms' colored mana casts any spell of the chosen type and
/// nothing else.
#[test]
fn eclipsed_realms_mana_casts_only_spells_of_the_chosen_type() {
    let mut s = five_color_unfunded_setup(&["Eclipsed Realms", "Llanowar Elves", "Savannah Lions"]);
    let elf = force_new_card_in_hand(&mut s, 0, "Llanowar Elves");
    let bird = force_new_card_in_hand(&mut s, 0, "Savannah Lions");
    let realms = force_new_card_in_hand(&mut s, 0, "Eclipsed Realms");
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == realms),
    );
    choose_entry_value(&mut s, "Elf");
    settle(&mut s);
    assert!(can_cast(&s, elf));
    assert!(!can_cast(&s, bird));
}

/// Gathering Stone discounts the chosen type and takes a matching top card to
/// hand; otherwise the looked-at card may go to the graveyard.
#[test]
fn gathering_stone_draws_the_chosen_type_or_may_bin_the_card() {
    let mut s = five_color_setup(&["Gathering Stone", "Llanowar Elves", "Gray Ogre"]);
    let top = pin_top(&mut s, &["Llanowar Elves"])[0];
    let stone = force_new_card_in_hand(&mut s, 0, "Gathering Stone");
    cast_card(&mut s, stone);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Elf");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(offered_cards(&s), [top]);
    select_card(&mut s, top);
    settle(&mut s);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Hand));

    // An Ogre is not an Elf: the only choice left is the graveyard.
    let mut s = five_color_setup(&["Gathering Stone", "Gray Ogre"]);
    let top = pin_top(&mut s, &["Gray Ogre"])[0];
    let stone = force_new_card_in_hand(&mut s, 0, "Gathering Stone");
    cast_card(&mut s, stone);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Elf");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, top);
    settle(&mut s);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Graveyard));
}

/// Ajani's +1 makes a Kithkin and its −8 puts the small nonland permanents
/// from the top (life total) cards onto the battlefield.
#[test]
fn ajani_outland_chaperone_makes_a_kithkin_and_deploys_small_permanents() {
    let mut s = five_color_setup(&["Ajani, Outland Chaperone", "Gray Ogre", "Hill Giant"]);
    let ajani = s.force_permanent_on_battlefield(0, "Ajani, Outland Chaperone");
    activate(&mut s, ajani, 0);
    resolve_everything(&mut s);
    crate::assert_creature_tokens(&s, "Kithkin", 1, (1, 1), &[Color::White, Color::Green], &[]);

    let mut s = five_color_setup(&["Ajani, Outland Chaperone", "Gray Ogre", "Hill Giant"]);
    let ajani = s.force_permanent_on_battlefield(0, "Ajani, Outland Chaperone");
    set_counters(&mut s, ajani, CounterKind::Loyalty, 8);
    let top = pin_top(&mut s, &["Gray Ogre", "Hill Giant"]);
    activate(&mut s, ajani, 2);
    resolve_top(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert!(offered_cards(&s).contains(&top[0]), "mana value 3");
    assert!(!offered_cards(&s).contains(&top[1]), "mana value 4");
    select_card(&mut s, top[0]);
    resolve_everything(&mut s);
    assert!(s.game().state.permanent_of(now(&s, top[0])).is_some());
}

/// Oko's +2 grants every creature type past the turn.
#[test]
fn oko_lorwyn_liege_grants_all_creature_types_indefinitely() {
    let mut s = five_color_setup(&["Oko, Lorwyn Liege", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let oko = s.force_permanent_on_battlefield(0, "Oko, Lorwyn Liege");
    activate(&mut s, oko, 0);
    choose_and_pay(&mut s, Target::Permanent(ogre));
    resolve_everything(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(s
        .game()
        .characteristics(ogre)
        .creature_types
        .contains("Elf"));
}

/// Oko, Shadowmoor Scion makes Elks, and the −6 emblem buffs only creatures
/// of the chosen type, including ones that arrive later.
#[test]
fn oko_shadowmoor_scion_emblem_buffs_the_chosen_type() {
    let mut s = five_color_unfunded_setup(&["Oko, Lorwyn Liege", "Gray Ogre", "Llanowar Elves"]);
    let oko = enter_and_settle(&mut s, "Oko, Lorwyn Liege");
    let oko = s.game().state.permanent_of(oko).unwrap();
    next_first_main(&mut s);
    pay_to_transform(&mut s, "G");
    resolve_everything(&mut s);
    assert_eq!(name_of(&s, oko), "Oko, Shadowmoor Scion");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, oko, CounterKind::Loyalty, 6);
    activate(&mut s, oko, 2);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Elf");
    settle(&mut s);

    let elf = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let view = s.game().characteristics(elf);
    assert_eq!((view.power, view.toughness), (4, 4));
    assert!(view.keywords.has(Keyword::Hexproof));
    assert!(view.keywords.has(Keyword::Vigilance));
    assert_eq!(s.game().characteristics(ogre).power, 2);
    let observation = Observation::new(s.game(), []);
    assert!(observation
        .agent_cards
        .iter()
        .any(|card| card.chosen_creature_type.as_deref() == Some("Elf")));
}

/// Aurora Awakener reveals as many permanent cards as the colors among its
/// controller's permanents and puts any number onto the battlefield.
#[test]
fn aurora_awakener_puts_one_permanent_per_color_onto_the_battlefield() {
    let mut s = five_color_setup(&[
        "Aurora Awakener",
        "Savannah Lions",
        "Gray Ogre",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Savannah Lions");
    let top = pin_top(
        &mut s,
        &["Gray Ogre", "Lightning Bolt", "Hill Giant", "Hill Giant"],
    );
    let aurora = library_card(&s, 0, "Aurora Awakener");
    crate::support::game::move_card(&mut s, aurora, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(offered_cards(&s), [top[0], top[2]], "green and white");
    select_card(&mut s, top[0]);
    select_card(&mut s, top[2]);
    resolve_everything(&mut s);
    for card in [top[0], top[2]] {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    }
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Library));
}

/// Sanar exiles at most one card of each color among its controller's
/// permanents, and those may be cast this turn.
#[test]
fn sanar_innovative_first_year_exiles_a_card_of_each_color() {
    let mut s = five_color_setup(&[
        "Sanar, Innovative First-Year",
        "Savannah Lions",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Sanar, Innovative First-Year");
    next_first_main(&mut s);
    let top = pin_top(&mut s, &["Savannah Lions", "Lightning Bolt"]);
    resolve_top(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(
        offered_cards(&s),
        [top[1]],
        "white is not among blue and red"
    );
    select_card(&mut s, top[1]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Library));
    s.set_player_mana_pool(0, "R");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, top[1]));
}

/// Dream Harvest stops exiling at total mana value 5 and lets its controller
/// cast those cards for free.
#[test]
fn dream_harvest_exiles_to_total_mana_value_five_and_casts_free() {
    let mut s = five_color_setup(&["Dream Harvest", "Gray Ogre"]);
    let top = pin_library_top(&mut s, 1, &["Gray Ogre", "Gray Ogre", "Gray Ogre"]);
    let harvest = force_new_card_in_hand(&mut s, 0, "Dream Harvest");
    cast_card(&mut s, harvest);
    pay_rest(&mut s);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, top[2]), Some(ZoneType::Library));
    s.set_player_mana_pool(0, "");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, top[0]) || can_cast(&s, top[1]));
}

/// Glen Elendra's Answer counters the opponent's spells and abilities, not an
/// uncounterable one, and makes a Faerie for each actually countered.
#[test]
fn glen_elendras_answer_counts_only_what_it_counters() {
    let mut s = five_color_setup(&[
        "Glen Elendra's Answer",
        "Lightning Bolt",
        "Arcanis the Omnipotent",
    ]);
    let pinger = s.force_permanent_on_battlefield(0, "Arcanis the Omnipotent");
    clear_summoning_sickness(&mut s, pinger);
    let theirs = force_new_card_in_hand(&mut s, 0, "Glen Elendra's Answer");
    cast_card(&mut s, theirs);
    pay_rest(&mut s);
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    pay_rest(&mut s);
    activate(&mut s, pinger, 0);
    assert_eq!(s.game().state.stack_objects.len(), 3);

    let answer = force_new_card_in_hand(&mut s, 1, "Glen Elendra's Answer");
    s.pass_priority();
    cast_card(&mut s, answer);
    pay_rest(&mut s);
    resolve_top(&mut s);
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "their Answer can't be countered"
    );
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
    let faeries = s
        .game()
        .state
        .permanents
        .iter()
        .flatten()
        .filter(|permanent| permanent.controller == PlayerId(1))
        .count();
    assert_eq!(faeries, 2);
    let cards = hand(&s, 0).len();
    resolve_everything(&mut s);
    assert_eq!(s.game().state.players[1].life, 20);
    assert_eq!(hand(&s, 0).len(), cards);
}

/// Spinerock Tyrant copies a single-target instant, and both the original and
/// the copy gain wither.
#[test]
fn spinerock_tyrant_copy_and_original_both_gain_wither() {
    let mut s = five_color_setup(&["Spinerock Tyrant", "Lightning Bolt"]);
    let mine = s.force_permanent_on_battlefield(0, "Spinerock Tyrant");
    let theirs = s.force_permanent_on_battlefield(1, "Spinerock Tyrant");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(mine)));
    pay_rest(&mut s);
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    assert!(
        s.choose_target(Target::Permanent(theirs)),
        "{:?}",
        s.action_space()
    );
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, mine, CounterKind::MinusOneMinusOne), 3);
    assert_eq!(counters_of(&s, theirs, CounterKind::MinusOneMinusOne), 3);
}

/// Kirol copies its controller's triggered ability, once each turn.
#[test]
fn kirol_copies_a_triggered_ability_once_each_turn() {
    let mut s = five_color_setup(&["Kirol, Attentive First-Year", "Wall of Omens", "Gray Ogre"]);
    let kirol = s.force_permanent_on_battlefield(0, "Kirol, Attentive First-Year");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let visionary = force_new_card_in_hand(&mut s, 0, "Wall of Omens");
    cast_card(&mut s, visionary);
    pay_rest(&mut s);
    resolve_top(&mut s);
    let cards = hand(&s, 0).len();
    activate(&mut s, kirol, 0);
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards + 2);
    assert!(!can_activate(&s, kirol));
}

/// Soul Immolation announces X up to the greatest toughness, blights one
/// creature that need not survive, and deals X to each opponent.
#[test]
fn soul_immolation_blights_x_up_to_the_greatest_toughness() {
    let mut s = five_color_setup(&["Soul Immolation", "Gray Ogre", "Llanowar Elves"]);
    let soul = force_new_card_in_hand(&mut s, 0, "Soul Immolation");
    assert!(!castable(&mut s, soul), "no creature to blight");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, soul);
    assert_eq!(offer_labels(&s), ["X = 0", "X = 1", "X = 2"]);
    choose_mode(&mut s, 2);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    pay_rest(&mut s);
    resolve_everything(&mut s);
    assert_eq!(s.game().state.players[1].life, 18);
    assert!(s.game().state.permanents[theirs].is_none());
}

/// Celestial Reunion offers each shared creature type, and puts a
/// found creature of that type onto the battlefield.
#[test]
fn celestial_reunion_puts_a_creature_of_the_chosen_type_onto_the_battlefield() {
    let mut s = five_color_setup(&["Celestial Reunion", "Llanowar Elves", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let reunion = force_new_card_in_hand(&mut s, 0, "Celestial Reunion");
    let found = library_card(&s, 0, "Llanowar Elves");
    cast_card(&mut s, reunion);
    choose_mode(&mut s, 1);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    let labels = offer_labels(&s);
    assert_eq!(labels.len(), 2, "Druid or Elf: {labels:?}");
    let elf = labels
        .iter()
        .position(|label| label.contains("Elf"))
        .unwrap();
    choose_mode(&mut s, elf);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    pay_rest(&mut s);
    assert_eq!(top_spell(&s).spent.creature_type(), Some("Elf"));
    resolve_top(&mut s);
    select_card(&mut s, found);
    settle(&mut s);
    assert_eq!(zone_of(&s, found), Some(ZoneType::Battlefield));
}

/// Without the behold, Celestial Reunion puts the found creature into hand.
#[test]
fn celestial_reunion_unpaid_puts_the_creature_into_hand() {
    let mut s = five_color_setup(&["Celestial Reunion", "Llanowar Elves"]);
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let reunion = force_new_card_in_hand(&mut s, 0, "Celestial Reunion");
    let found = library_card(&s, 0, "Llanowar Elves");
    cast_card(&mut s, reunion);
    choose_mode(&mut s, 1);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    pay_rest(&mut s);
    resolve_top(&mut s);
    select_card(&mut s, found);
    settle(&mut s);
    assert_eq!(zone_of(&s, found), Some(ZoneType::Hand));
}

/// A resolved instant cast from hand is exiled with a dream counter, and
/// Goliath Daydreamer's attack casts it for free; that cast is not from hand,
/// so it goes to the graveyard.
#[test]
fn goliath_daydreamer_exiles_a_resolved_spell_and_recasts_it() {
    let mut s = five_color_setup(&["Goliath Daydreamer", "Lightning Bolt"]);
    let giant = s.force_permanent_on_battlefield(0, "Goliath Daydreamer");
    clear_summoning_sickness(&mut s, giant);
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    pay_rest(&mut s);
    resolve_everything(&mut s);
    assert_eq!(s.game().state.players[1].life, 17);
    let exile = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Exile, PlayerId(0))
        .to_vec();
    let [exiled] = exile[..] else {
        panic!("expected the Bolt in exile, got {exile:?}");
    };
    assert_eq!(
        s.game().state.object_counters[&exiled].get(CounterKind::Dream),
        1
    );

    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, giant);
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    target_opponent(&mut s);
    resolve_everything(&mut s);
    assert_eq!(s.game().state.players[1].life, 14);
    let graveyard = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Graveyard, PlayerId(0))
        .to_vec();
    assert_eq!(graveyard.len(), 1, "cast from exile, not from hand");
}

/// A countered spell gets no dream counter.
#[test]
fn goliath_daydreamer_leaves_a_countered_spell_in_the_graveyard() {
    let mut s = five_color_setup(&["Goliath Daydreamer", "Lightning Bolt", "Counterspell"]);
    s.force_permanent_on_battlefield(0, "Goliath Daydreamer");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    pay_rest(&mut s);
    resolve_top(&mut s);
    let bolt_spell = top_spell(&s).object;
    let counter = force_new_card_in_hand(&mut s, 0, "Counterspell");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, counter);
    assert!(
        s.choose_target(Target::StackSpell(bolt_spell)),
        "{:?}",
        offered_targets(&s)
    );
    pay_rest(&mut s);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
}

/// Foraging Wickermaw's mana ability makes it the color of the mana it added
/// (CR 608.2c, 605.3b), once each turn, until cleanup.
#[test]
fn foraging_wickermaw_becomes_the_color_of_the_mana_it_added() {
    let mut s = five_color_unfunded_setup(&["Foraging Wickermaw"]);
    let wickermaw = s.force_permanent_on_battlefield(0, "Foraging Wickermaw");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    s.allow_priority_floats();
    assert!(s.game().characteristics(wickermaw).colors.is_empty());

    activate(&mut s, wickermaw, 0);
    // The Forest pays {1}.
    choose(
        &mut s,
        |a| matches!(a, Action::TapForMana { permanent, .. } if *permanent == forest),
    );
    // {R}, the fourth of W, U, B, R, G.
    choose_mode(&mut s, 3);

    assert_eq!(
        s.game().state.players[0].mana_pool.mana[Color::Red as usize],
        1
    );
    assert_eq!(
        s.game().characteristics(wickermaw).colors,
        [Color::Red].into()
    );
    assert!(!can_activate(&s, wickermaw), "once each turn");

    s.advance_to_active_step(1, StepKind::Main);
    assert!(s.game().characteristics(wickermaw).colors.is_empty());
}

/// The ability is a mana ability, so it filters mana while a spell is paid.
#[test]
fn foraging_wickermaw_filters_mana_for_a_spell() {
    let mut s = five_color_unfunded_setup(&["Foraging Wickermaw", "Lightning Bolt"]);
    let wickermaw = s.force_permanent_on_battlefield(0, "Foraging Wickermaw");
    s.force_permanent_on_battlefield(0, "Forest");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");

    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    pay_rest(&mut s);
    resolve_everything(&mut s);

    assert_eq!(s.game().state.players[1].life, 17);
    assert_eq!(
        s.game().characteristics(wickermaw).colors,
        [Color::Red].into()
    );
}

// ── Oracle rulings ────────────────────────────────────────────────────────────

fn cast_new(s: &mut Scenario, player: usize, name: &str) -> ObjectId {
    let card = force_new_card_in_hand(s, player, name);
    cast_card(s, card);
    card
}

/// Move `name` onto player 0's battlefield and stop at its first card choice.
fn enter_until_selection(s: &mut Scenario, name: &str) {
    let card = library_card(s, 0, name);
    move_card(s, card, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    pass_until(s, ActionSpaceKind::LookAndSelect);
}

/// A card in a library with {X} in its cost has X = 0 for its mana value.
#[test]
fn x_is_zero_in_a_library_cards_mana_value() {
    let mut s = five_color_setup(&["Ajani, Outland Chaperone", "Triceraton Commander"]);
    let ajani = s.force_permanent_on_battlefield(0, "Ajani, Outland Chaperone");
    set_counters(&mut s, ajani, CounterKind::Loyalty, 8);
    let top = pin_top(&mut s, &["Triceraton Commander"])[0];
    activate(&mut s, ajani, 2);
    resolve_top(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    // {X}{X}{W}{W} is mana value 2.
    assert!(offered_cards(&s).contains(&top));
}

/// An Aura entering this way chooses its host without targeting, so hexproof
/// doesn't protect, and nothing entering beside it can be chosen.
#[test]
fn aurora_auras_enchant_only_what_is_already_there() {
    let mut s = five_color_setup(&["Aurora Awakener", "Pacifism", "Gray Ogre", "Savannah Lions"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    until_end_of_turn(
        &mut s,
        theirs,
        Modification::AddKeywords(Keywords::of(&[Keyword::Hexproof])),
    );
    s.force_permanent_on_battlefield(0, "Savannah Lions");
    let top = pin_top(&mut s, &["Pacifism", "Gray Ogre"]);
    enter_until_selection(&mut s, "Aurora Awakener");
    select_card(&mut s, top[0]);
    select_card(&mut s, top[1]);
    // Their hexproof Ogre, the Lions and Aurora; not the entering Ogre.
    assert_eq!(offered_targets(&s).len(), 3);
    assert!(s.choose_target(Target::Permanent(theirs)));
    resolve_everything(&mut s);
    let aura = s.battlefield_permanents_named(0, "Pacifism")[0];
    let host = s.game().state.permanents[aura]
        .as_ref()
        .unwrap()
        .attached_to;
    let ogre = card_of(&s, theirs);
    assert!(matches!(host, Some(AttachmentTarget::Permanent(id)) if id == ogre));
}

/// X is read once, as Aurora's trigger resolves: a new color arriving with a
/// revealed permanent reveals nothing more.
#[test]
fn aurora_reads_its_color_count_once() {
    let mut s = five_color_setup(&["Aurora Awakener", "Savannah Lions", "Gray Ogre"]);
    let top = pin_top(&mut s, &["Savannah Lions", "Gray Ogre"]);
    enter_until_selection(&mut s, "Aurora Awakener");
    assert_eq!(offered_cards(&s), [top[0]], "green alone reveals one");
    select_card(&mut s, top[0]);
    resolve_everything(&mut s);
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Library));
}

/// A free cast through a dream counter can still pay a kicker.
#[test]
fn a_free_cast_may_still_pay_additional_costs() {
    let mut s = five_color_unfunded_setup(&["Goliath Daydreamer", "Burst Lightning"]);
    let giant = s.force_permanent_on_battlefield(0, "Goliath Daydreamer");
    clear_summoning_sickness(&mut s, giant);
    let burst = force_new_card_in_hand(&mut s, 0, "Burst Lightning");
    s.set_player_mana_pool(0, "R");
    cast_card(&mut s, burst);
    target_opponent(&mut s);
    pay_rest(&mut s);
    resolve_everything(&mut s);
    assert_eq!(s.game().state.players[1].life, 18);

    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, giant);
    s.set_player_mana_pool(0, "RRRR");
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    target_opponent(&mut s);
    pay_rest(&mut s);
    resolve_everything(&mut s);
    assert_eq!(s.game().state.players[1].life, 14, "kicked for four");
}

/// An {X} spell cast without paying its mana cost has X = 0.
#[test]
fn a_free_cast_chooses_zero_for_x() {
    let mut s = five_color_setup(&[
        "Maralen, Fae Ascendant",
        "Goblin Negotiation",
        "Gray Ogre",
        "Llanowar Elves",
    ]);
    let top = pin_library_top(&mut s, 1, &["Goblin Negotiation", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    enter_until_target(&mut s, "Maralen, Fae Ascendant");
    target_opponent(&mut s);
    resolve_everything(&mut s);
    // {X}{R}{R} is mana value 2 in exile; Maralen alone allows only 1.
    let spell = now(&s, top[0]);
    assert!(!castable(&mut s, spell));
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let spell = now(&s, top[0]);
    assert!(castable(&mut s, spell));
    cast_card(&mut s, spell);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert!(
        !offer_labels(&s)
            .iter()
            .any(|label| label.starts_with("X =")),
        "no X to choose"
    );
    resolve_everything(&mut s);
    assert_eq!(s.game().state.permanents[ogre].as_ref().unwrap().damage, 0);
}

/// Bre's intervening "if": without life gained as the end step starts, nothing
/// triggers.
#[test]
fn bre_does_not_trigger_without_life_gained() {
    let mut s = five_color_setup(&["Bre of Clan Stoutarm", "Savannah Lions"]);
    s.force_permanent_on_battlefield(0, "Bre of Clan Stoutarm");
    let size = library(&s, 0).len();
    s.advance_to_step(StepKind::End);
    assert_eq!(s.game().state.stack_objects.len(), 0);
    assert!(s.game().state.pending_triggers.is_empty());
    assert_eq!(library(&s, 0).len(), size);
}

/// Behold two works with one creature chosen and one card revealed, or two
/// revealed cards.
#[test]
fn celestial_reunion_beholds_from_hand_and_battlefield() {
    for in_play in [0, 1] {
        let mut s = five_color_setup(&["Celestial Reunion", "Llanowar Elves"]);
        if in_play == 1 {
            s.force_permanent_on_battlefield(0, "Llanowar Elves");
        }
        for _ in in_play..2 {
            force_new_card_in_hand(&mut s, 0, "Llanowar Elves");
        }
        cast_new(&mut s, 0, "Celestial Reunion");
        choose_mode(&mut s, 0);
        assert_eq!(
            offer_labels(&s)[0],
            "Behold 2 creatures of a type you choose"
        );
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        let elf = offer_labels(&s)
            .iter()
            .position(|label| label.contains("Elf"))
            .unwrap();
        choose_mode(&mut s, elf);
        choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
        choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
        pay_rest(&mut s);
        assert_eq!(top_spell(&s).spent.creature_type(), Some("Elf"));
    }
}

/// Celestial Reunion beholds creatures only: Kindred cards don't count.
#[test]
fn celestial_reunion_cannot_behold_kindred() {
    let mut s = five_color_setup(&["Celestial Reunion", "Clachan Festival", "Boggart Mischief"]);
    force_new_card_in_hand(&mut s, 0, "Boggart Mischief");
    force_new_card_in_hand(&mut s, 0, "Boggart Mischief");
    s.force_permanent_on_battlefield(0, "Clachan Festival");
    s.force_permanent_on_battlefield(0, "Clachan Festival");
    cast_new(&mut s, 0, "Celestial Reunion");
    choose_mode(&mut s, 0);
    assert!(!has_action(&s, |a| matches!(a, Action::PayCost { .. })));
}

/// The creature spell resolves even if Dawnhand Dissident leaves after the
/// casting starts, and it keeps creature timing.
#[test]
fn dawnhand_dissident_spells_keep_their_timing_and_survive_it_leaving() {
    let mut s = five_color_setup(&["Dawnhand Dissident", "Wall of Stone", "Savannah Lions"]);
    let dissident = s.force_permanent_on_battlefield(0, "Dawnhand Dissident");
    let wall = s.force_permanent_on_battlefield(0, "Wall of Stone");
    clear_summoning_sickness(&mut s, dissident);
    let mine = plant_in_graveyard(&mut s, 0, "Savannah Lions");
    activate(&mut s, dissident, 1);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::GraveyardCard(mine)));
    let holder = card_of(&s, wall);
    select_card(&mut s, holder);
    resolve_everything(&mut s);
    set_counters(&mut s, wall, CounterKind::Charge, 3);
    let mine = now(&s, mine);

    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(0, "W");
    assert!(!castable(&mut s, mine), "not on an opponent's turn");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "W");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, mine);
    spend_colorless(&mut s);
    let dissident_card = card_of(&s, dissident);
    move_card(&mut s, dissident_card, ZoneType::Graveyard);
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Savannah Lions"), 1);
}

/// Cost reductions never change a spell's mana value, and generic reductions
/// leave colored mana to be paid.
#[test]
fn doran_reduces_only_generic_and_keeps_the_mana_value() {
    let mut s = five_color_unfunded_setup(&["Doran, Besieged by Time", "Wall of Stone"]);
    s.force_permanent_on_battlefield(0, "Doran, Besieged by Time");
    let wall = force_new_card_in_hand(&mut s, 0, "Wall of Stone");
    s.set_player_mana_pool(0, "R");
    assert!(!castable(&mut s, wall), "{{R}}{{R}} is still owed");
    s.set_player_mana_pool(0, "RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, wall);
    pay_rest(&mut s);
    resolve_everything(&mut s);
    let wall = s.battlefield_permanents_named(0, "Wall of Stone")[0];
    assert_eq!(crate::support::inspect::observed(&s, wall).mana_value(), 3);
}

/// Doran's X is fixed as the ability resolves.
#[test]
fn doran_reads_the_difference_once() {
    let mut s = five_color_setup(&["Doran, Besieged by Time", "Reckless Ransacking"]);
    let doran = s.force_permanent_on_battlefield(0, "Doran, Besieged by Time");
    clear_summoning_sickness(&mut s, doran);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, doran);
    resolve_everything(&mut s);
    assert_eq!(pt_of(&s, doran), (5, 10));
    // A later change to the difference leaves the bonus alone.
    s.set_player_mana_pool(0, "RR");
    cast_at_and_resolve(&mut s, "Reckless Ransacking", Target::Permanent(doran));
    assert_eq!(pt_of(&s, doran), (8, 12));
}

/// Dream Harvest's free casts may still pay a kicker.
#[test]
fn dream_harvest_casts_may_pay_additional_costs() {
    let mut s = five_color_unfunded_setup(&["Dream Harvest", "Burst Lightning", "Hill Giant"]);
    let top = pin_library_top(&mut s, 1, &["Burst Lightning", "Hill Giant", "Hill Giant"]);
    let harvest = force_new_card_in_hand(&mut s, 0, "Dream Harvest");
    s.set_player_mana_pool(0, "UUUUUUU");
    cast_card(&mut s, harvest);
    pay_rest(&mut s);
    resolve_everything(&mut s);
    s.set_player_mana_pool(0, "RRRR");
    let burst = now(&s, top[0]);
    assert!(castable(&mut s, burst));
    cast_card(&mut s, burst);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    target_opponent(&mut s);
    pay_rest(&mut s);
    resolve_everything(&mut s);
    assert_eq!(s.game().state.players[1].life, 16);
}

/// Eclipsed Realms' mana activates abilities of chosen-type cards in the
/// graveyard.
#[test]
fn eclipsed_realms_mana_activates_a_kinsmans_graveyard_ability() {
    let mut s = five_color_unfunded_setup(&["Eclipsed Realms", "Stoic Grove-Guide"]);
    let guide = plant_in_graveyard(&mut s, 0, "Stoic Grove-Guide");
    let realms = force_new_card_in_hand(&mut s, 0, "Eclipsed Realms");
    s.force_permanent_on_battlefield(0, "Forest");
    s.game_mut().scenario_refresh_priority().unwrap();
    choose(
        &mut s,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == realms),
    );
    choose_entry_value(&mut s, "Elf");
    settle(&mut s);
    // {1}{B/G}: the Realms must supply one of them.
    activate_card(&mut s, guide, 0);
    pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Elf Token"), 1);
}

/// A land exiled by End-Blaze Epiphany is played only with ordinary land
/// timing.
#[test]
fn end_blaze_epiphany_cards_keep_their_timing() {
    let mut s = five_color_setup(&["End-Blaze Epiphany", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let top = pin_top(&mut s, &["Forest", "Forest", "Forest"]);
    cast_new(&mut s, 0, "End-Blaze Epiphany");
    choose_mode(&mut s, 3);
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Priority);
    resolve_top(&mut s);
    resolve_top(&mut s);
    select_card(&mut s, top[0]);
    resolve_everything(&mut s);
    let land = now(&s, top[0]);
    assert!(crate::support::inspect::can_play_land(&s, land));
    s.advance_to_step(StepKind::BeginningOfCombat);
    assert!(!crate::support::inspect::can_play_land(&s, land));
}

/// Gathering Stone's reveal is optional even for a chosen-type card, and the
/// card may then go to the graveyard.
#[test]
fn gathering_stone_may_bin_a_chosen_type_card_unrevealed() {
    let mut s = five_color_setup(&["Gathering Stone", "Llanowar Elves"]);
    let top = pin_top(&mut s, &["Llanowar Elves"])[0];
    cast_new(&mut s, 0, "Gathering Stone");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Elf");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    select_card(&mut s, top);
    settle(&mut s);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Graveyard));
}

/// Gathering Stone discounts only generic mana.
#[test]
fn gathering_stone_discounts_only_generic_mana() {
    let mut s = five_color_unfunded_setup(&["Gathering Stone", "Llanowar Elves", "Gray Ogre"]);
    s.set_player_mana_pool(0, "CCCC");
    cast_new(&mut s, 0, "Gathering Stone");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Elf");
    settle(&mut s);
    let elf = force_new_card_in_hand(&mut s, 0, "Llanowar Elves");
    s.set_player_mana_pool(0, "");
    assert!(!castable(&mut s, elf), "{{G}} is still owed");
}

/// Glen Elendra's Answer leaves mana abilities and later spells alone.
#[test]
fn glen_elendras_answer_stops_nothing_that_comes_later() {
    let mut s = five_color_setup(&["Glen Elendra's Answer", "Lightning Bolt", "Llanowar Elves"]);
    let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    clear_summoning_sickness(&mut s, elves);
    // A mana ability never reaches the stack, so there is nothing to target.
    s.allow_priority_floats();
    tap_for_mana(&mut s, elves);
    assert!(tapped(&s, elves));
    assert_eq!(s.game().state.stack_objects.len(), 0);
    cast_new(&mut s, 0, "Glen Elendra's Answer");
    pay_rest(&mut s);
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Faerie Token"), 0);
    cast_new(&mut s, 0, "Lightning Bolt");
    target_opponent(&mut s);
    pay_rest(&mut s);
    resolve_everything(&mut s);
    assert_eq!(s.game().state.players[1].life, 17);
}

/// An opponent's triggered ability is countered.
#[test]
fn glen_elendras_answer_counters_a_triggered_ability() {
    let mut s = five_color_setup(&["Glen Elendra's Answer", "Wall of Omens"]);
    cast_new(&mut s, 0, "Wall of Omens");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 1, "the entry trigger");
    let cards = hand(&s, 0).len();
    let answer = force_new_card_in_hand(&mut s, 1, "Glen Elendra's Answer");
    s.pass_priority();
    cast_card(&mut s, answer);
    pay_rest(&mut s);
    resolve_everything(&mut s);
    assert_eq!(hand(&s, 0).len(), cards);
}

/// A counterspell may target Glen Elendra's Answer: it isn't countered, and
/// the counterspell's other effects happen.
#[test]
fn countering_glen_elendras_answer_still_does_the_rest() {
    let mut s = five_color_setup(&["Glen Elendra's Answer", "Refute"]);
    cast_new(&mut s, 0, "Glen Elendra's Answer");
    pay_rest(&mut s);
    let answer = top_spell(&s).object;
    let refute = force_new_card_in_hand(&mut s, 0, "Refute");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, refute);
    assert!(s.choose_target(Target::StackSpell(answer)));
    pay_rest(&mut s);
    resolve_top(&mut s);
    assert!(
        s.game().state.suspended_decision.is_some(),
        "Refute still draws and discards"
    );
    s.step_action(0);
    assert_eq!(
        s.game().state.stack_objects.len(),
        1,
        "the Answer is still there"
    );
}

/// The dream-counter cast happens during the attack trigger, ignoring sorcery
/// timing.
#[test]
fn goliath_daydreamer_casts_a_sorcery_while_attacking() {
    let mut s = five_color_setup(&["Goliath Daydreamer", "Divination"]);
    let giant = s.force_permanent_on_battlefield(0, "Goliath Daydreamer");
    clear_summoning_sickness(&mut s, giant);
    cast_new(&mut s, 0, "Divination");
    pay_rest(&mut s);
    resolve_everything(&mut s);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, giant);
    let size = library(&s, 0).len();
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    resolve_everything(&mut s);
    assert_eq!(library(&s, 0).len(), size - 2);
    assert_eq!(s.current_step(), StepKind::DeclareAttackers);
}

/// A spell that exiles itself gets no dream counter.
#[test]
fn goliath_daydreamer_ignores_a_self_exiling_spell() {
    let mut s = five_color_setup(&["Goliath Daydreamer", "Retrieve"]);
    s.force_permanent_on_battlefield(0, "Goliath Daydreamer");
    let retrieve = cast_new(&mut s, 0, "Retrieve");
    for _ in 0..2 {
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        }
    }
    pay_rest(&mut s);
    resolve_everything(&mut s);
    let exiled = now(&s, retrieve);
    assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile));
    assert!(s
        .game()
        .state
        .object_counters
        .get(&exiled)
        .is_none_or(|counters| counters.get(CounterKind::Dream) == 0));
}

/// Tap Kirol's two helpers and copy the one triggered ability on the stack.
fn kirol_scene(extra: &[&str]) -> (Scenario, PermanentId) {
    let mut names = vec!["Kirol, Attentive First-Year", "Gray Ogre"];
    names.extend(extra);
    let mut s = five_color_setup(&names);
    let kirol = s.force_permanent_on_battlefield(0, "Kirol, Attentive First-Year");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    (s, kirol)
}

/// A trigger placed as player 0 passed leaves the opponent with priority.
fn give_back_priority(s: &mut Scenario) {
    if s.action_space().player == Some(PlayerId(1)) {
        s.pass_priority();
    }
}

/// Activate Kirol, tapping whichever two creatures are offered first.
fn copy_with_kirol(s: &mut Scenario, kirol: PermanentId) {
    activate(s, kirol, 0);
    // The one triggered ability on the stack.
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        s.step_action(0);
    }
    for _ in 0..4 {
        if s.game().pending_choice.is_none() {
            break;
        }
        choose(s, |a| matches!(a, Action::SelectCard { .. }));
    }
}

/// Both a triggered ability and Kirol's copy of it are linked to the leaves
/// ability: every exiled card returns.
#[test]
fn kirol_copies_stay_linked() {
    let (mut s, kirol) = kirol_scene(&["Liminal Hold", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let hold = enter_until_target(&mut s, "Liminal Hold");
    assert!(s.choose_target(Target::Permanent(ogre)));
    give_back_priority(&mut s);
    copy_with_kirol(&mut s, kirol);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(giant)), "new target");
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 1, "Gray Ogre"), 0);
    assert_eq!(battlefield_count(&s, 1, "Hill Giant"), 0);
    move_and_settle(&mut s, hold, ZoneType::Graveyard);
    assert_eq!(battlefield_count(&s, 1, "Gray Ogre"), 1);
    assert_eq!(battlefield_count(&s, 1, "Hill Giant"), 1);
}

/// A copy of a modal trigger keeps the mode.
#[test]
fn kirol_copies_keep_the_mode() {
    let (mut s, kirol) = kirol_scene(&["Glamermite", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let card = library_card(&s, 0, "Glamermite");
    move_card(&mut s, card, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_mode(&mut s, 0);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(giant)));
    give_back_priority(&mut s);
    copy_with_kirol(&mut s, kirol);
    resolve_top(&mut s);
    assert_ne!(s.action_space().kind, ActionSpaceKind::Modal);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_everything(&mut s);
    assert!(tapped(&s, giant) && tapped(&s, ogre), "both tap");
}

/// A copy makes its own resolution-time choices.
#[test]
fn kirol_copies_choose_again_as_they_resolve() {
    let (mut s, kirol) = kirol_scene(&["Silvergill Peddler"]);
    let peddler = s.force_permanent_on_battlefield(0, "Silvergill Peddler");
    clear_hand(&mut s, 0);
    tap_by_attacking(&mut s, peddler);
    copy_with_kirol(&mut s, kirol);
    resolve_top(&mut s);
    let hand_before = hand(&s, 0).len();
    let graveyard = s.zone_size(0, ZoneType::Graveyard);
    resolve_everything(&mut s);
    assert_eq!(hand(&s, 0).len(), hand_before);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), graveyard + 2);
}

/// A copied divided-damage trigger keeps its division and number of targets.
#[test]
fn kirol_copies_keep_the_division() {
    let (mut s, kirol) = kirol_scene(&["Gandalf, Spark Starter"]);
    enter_until_target(&mut s, "Gandalf, Spark Starter");
    target_opponent(&mut s);
    while s.action_space().kind != ActionSpaceKind::Priority {
        if has_action(&s, |a| matches!(a, Action::Decline { .. })) {
            choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        } else {
            s.step_action(s.action_space().actions.len() - 1);
        }
    }
    give_back_priority(&mut s);
    copy_with_kirol(&mut s, kirol);
    resolve_top(&mut s);
    resolve_everything_keeping_targets(&mut s);
    assert_eq!(s.game().state.players[1].life, 14);
}

/// The copy of a triggered ability has the same source.
#[test]
fn kirol_copies_keep_the_source() {
    let (mut s, kirol) = kirol_scene(&["Wall of Omens"]);
    cast_new(&mut s, 0, "Wall of Omens");
    pay_rest(&mut s);
    resolve_top(&mut s);
    let source = |s: &Scenario, index: usize| match &s.game().state.stack_objects[index] {
        managym::state::stack_object::StackObject::TriggeredAbility(ability) => {
            ability.source_object()
        }
        other => panic!("expected a triggered ability, got {other:?}"),
    };
    let original = source(&s, 0);
    copy_with_kirol(&mut s, kirol);
    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    assert_eq!(source(&s, 1), original);
}

/// Maralen entering beside other Elves and Faeries triggers for each.
#[test]
fn maralen_triggers_for_each_kinsman_entering_with_her() {
    let mut s = five_color_setup(&[
        "Rise of the Dark Realms",
        "Maralen, Fae Ascendant",
        "Llanowar Elves",
    ]);
    plant_in_graveyard(&mut s, 0, "Maralen, Fae Ascendant");
    plant_in_graveyard(&mut s, 0, "Llanowar Elves");
    let size = library(&s, 1).len();
    cast_new(&mut s, 0, "Rise of the Dark Realms");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    for _ in 0..8 {
        match s.action_space().kind {
            ActionSpaceKind::ChooseTarget => target_opponent(&mut s),
            ActionSpaceKind::OrderTriggers => s.step_action(0),
            _ if !s.game().state.stack_objects.is_empty() => s.pass_priority(),
            _ if !s.game().state.pending_triggers.is_empty() => s.pass_priority(),
            _ => break,
        }
    }
    assert_eq!(library(&s, 1).len(), size - 4);
}

/// Meek Attack's delayed sacrifice ignores a creature that left and came back.
#[test]
fn meek_attack_does_not_sacrifice_a_returned_creature() {
    let mut s = five_color_setup(&["Meek Attack", "Savannah Lions"]);
    let meek = s.force_permanent_on_battlefield(0, "Meek Attack");
    let lions = force_new_card_in_hand(&mut s, 0, "Savannah Lions");
    activate(&mut s, meek, 0);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::Priority);
    resolve_top(&mut s);
    select_card(&mut s, lions);
    resolve_everything(&mut s);
    let lions = now(&s, lions);
    let graveyard = move_card(&mut s, lions, ZoneType::Graveyard);
    move_and_settle(&mut s, graveyard, ZoneType::Battlefield);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(battlefield_count(&s, 0, "Savannah Lions"), 1);
}

/// Copying a creature token copies what the token was created with.
#[test]
fn mirrormind_crown_copies_a_token() {
    let (mut s, crown, _) = crown_scene(&[]);
    cast_fodder(&mut s);
    resolve_everything(&mut s);
    let goblin = s.battlefield_permanents_named(0, "Goblin Token")[0];
    set_counters(&mut s, goblin, CounterKind::PlusOnePlusOne, 2);
    equip_crown(&mut s, crown, goblin);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "RR");
    cast_fodder(&mut s);
    apply_replacement(&mut s, 0);
    resolve_everything(&mut s);
    let goblins = s.battlefield_permanents_named(0, "Goblin Token");
    assert_eq!(goblins.len(), 4);
    for copy in goblins.into_iter().filter(|&id| id != goblin) {
        assert_eq!(pt_of(&s, copy), (1, 1));
    }
}

/// Copying a creature that is itself a copy makes what it copied.
#[test]
fn mirrormind_crown_copies_what_a_clone_copied() {
    let (mut s, crown, giant) = crown_scene(&["Clone"]);
    let clone = crate::support::play::cast_clone_as(&mut s, giant);
    let clone = now(&s, clone);
    let clone = s.game().state.permanent_of(clone).unwrap();
    equip_crown(&mut s, crown, clone);
    cast_fodder(&mut s);
    apply_replacement(&mut s, 0);
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Hill Giant"), 4);
}

/// Oko's grant outlasts Oko.
#[test]
fn oko_grant_outlasts_oko() {
    let mut s = five_color_setup(&["Oko, Lorwyn Liege", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let oko = s.force_permanent_on_battlefield(0, "Oko, Lorwyn Liege");
    activate(&mut s, oko, 0);
    choose_and_pay(&mut s, Target::Permanent(ogre));
    resolve_everything(&mut s);
    let card = card_of(&s, oko);
    move_and_settle(&mut s, card, ZoneType::Graveyard);
    s.advance_to_active_step(1, StepKind::Main);
    assert!(s
        .game()
        .characteristics(ogre)
        .creature_types
        .contains("Elf"));
}

/// Personify drops Auras into the graveyard, leaves Equipment behind, and
/// removes counters.
#[test]
fn personify_sheds_auras_equipment_and_counters() {
    let mut s = five_color_setup(&["Personify", "Gray Ogre", "Mirrormind Crown", "Pacifism"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let crown = s.force_permanent_on_battlefield(0, "Mirrormind Crown");
    equip_crown(&mut s, crown, ogre);
    cast_new(&mut s, 0, "Pacifism");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 2);
    cast_new(&mut s, 0, "Personify");
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Pacifism"), 0);
    assert_eq!(battlefield_count(&s, 0, "Mirrormind Crown"), 1);
    assert_eq!(
        s.game().state.permanents[crown]
            .as_ref()
            .unwrap()
            .attached_to,
        None
    );
    let returned = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    assert_eq!(pt_of(&s, returned), (2, 2));
}

/// A spell copy isn't cast: Guttersnipe sees only the original.
#[test]
fn a_spell_copy_is_not_cast() {
    let (mut s, _) = conspire_a_bolt(&["Guttersnipe", "Gray Ogre"], 1, 1);
    resolve_everything_keeping_targets(&mut s);
    // Two from Guttersnipe once, three from each Bolt.
    assert_eq!(s.game().state.players[1].life, 12);
}

/// Sanar's exiled sorcery keeps sorcery timing.
#[test]
fn sanar_exiled_cards_keep_their_timing() {
    let mut s = five_color_setup(&["Sanar, Innovative First-Year", "Divination"]);
    s.force_permanent_on_battlefield(0, "Sanar, Innovative First-Year");
    next_first_main(&mut s);
    let top = pin_top(&mut s, &["Divination"])[0];
    resolve_top(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, top);
    settle(&mut s);
    s.set_player_mana_pool(0, "UUU");
    let card = now(&s, top);
    assert!(castable(&mut s, card));
    s.advance_to_step(StepKind::BeginningOfCombat);
    s.set_player_mana_pool(0, "UUU");
    assert!(!castable(&mut s, card));
}

/// Sanar counts colors once: casting an exiled card of a new color reveals
/// nothing more.
#[test]
fn sanar_reads_its_color_count_once() {
    let mut s = five_color_setup(&[
        "Sanar, Innovative First-Year",
        "Lightning Bolt",
        "Savannah Lions",
    ]);
    s.force_permanent_on_battlefield(0, "Sanar, Innovative First-Year");
    next_first_main(&mut s);
    let top = pin_top(
        &mut s,
        &["Lightning Bolt", "Savannah Lions", "Lightning Bolt"],
    );
    resolve_top(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, top[0]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[2]), Some(ZoneType::Library));
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Library));
}

/// A Spinerock copy keeps the original target unless a new one is chosen.
#[test]
fn spinerock_tyrant_copy_may_keep_the_target() {
    let mut s = five_color_setup(&["Spinerock Tyrant", "Lightning Bolt"]);
    let mine = s.force_permanent_on_battlefield(0, "Spinerock Tyrant");
    cast_new(&mut s, 0, "Lightning Bolt");
    target_opponent(&mut s);
    pay_rest(&mut s);
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    resolve_everything(&mut s);
    assert_eq!(s.game().state.players[1].life, 14);
    assert!(s.game().state.permanents[mine].is_some());
}

/// Taster's X is fixed as the trigger resolves: losing a Goblin mid-resolution
/// doesn't change how many cards are revealed.
#[test]
fn taster_of_wares_reads_x_once() {
    let mut s = five_color_setup(&["Taster of Wares", "Raging Goblin", "Gray Ogre"]);
    clear_hand(&mut s, 1);
    let cards: Vec<_> = (0..3)
        .map(|_| force_new_card_in_hand(&mut s, 1, "Gray Ogre"))
        .collect();
    let goblin = s.force_permanent_on_battlefield(0, "Raging Goblin");
    enter_until_target(&mut s, "Taster of Wares");
    target_opponent(&mut s);
    resolve_top(&mut s);
    select_card(&mut s, cards[0]);
    let goblin = card_of(&s, goblin);
    move_card(&mut s, goblin, ZoneType::Graveyard);
    select_card(&mut s, cards[1]);
    assert_eq!(offered_cards(&s).len(), 2);
}

/// A sorcery exiled by Taster of Wares keeps sorcery timing.
#[test]
fn taster_of_wares_cards_keep_their_timing() {
    let mut s = five_color_setup(&["Taster of Wares", "Divination"]);
    clear_hand(&mut s, 1);
    let card = force_new_card_in_hand(&mut s, 1, "Divination");
    enter_until_target(&mut s, "Taster of Wares");
    target_opponent(&mut s);
    resolve_top(&mut s);
    select_card(&mut s, card);
    select_card(&mut s, card);
    resolve_everything(&mut s);
    let card = now(&s, card);
    s.set_player_mana_pool(0, "UUU");
    assert!(castable(&mut s, card));
    s.advance_to_step(StepKind::BeginningOfCombat);
    s.set_player_mana_pool(0, "UUU");
    assert!(!castable(&mut s, card));
}

/// Colorless is not a color: a colorless creature gets no hexproof.
#[test]
fn tam_gives_colorless_creatures_nothing() {
    let mut s = five_color_setup(&[
        "Tam, Mindful First-Year",
        "Foraging Wickermaw",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(1, "Tam, Mindful First-Year");
    let wickermaw = s.force_permanent_on_battlefield(1, "Foraging Wickermaw");
    cast_new(&mut s, 0, "Lightning Bolt");
    assert!(offered_targets(&s).contains(&Target::Permanent(wickermaw)));
}

/// Twilight Diviner's token copies the card, not the counters it had gained.
#[test]
fn twilight_diviner_copies_printed_values_only() {
    let mut s = five_color_setup(&["Twilight Diviner", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Twilight Diviner");
    let giant = plant_in_graveyard(&mut s, 0, "Hill Giant");
    let giant = move_card(&mut s, giant, ZoneType::Battlefield);
    let original = s.game().state.permanent_of(giant).unwrap();
    set_counters(&mut s, original, CounterKind::PlusOnePlusOne, 2);
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    resolve_everything(&mut s);
    let giants = s.battlefield_permanents_named(0, "Hill Giant");
    assert_eq!(giants.len(), 2);
    for copy in giants.into_iter().filter(|&id| id != original) {
        assert_eq!(pt_of(&s, copy), (3, 3));
    }
}

/// The entrant left before the trigger resolved: it is still the one copied,
/// from last known information (CR 608.2h).
#[test]
#[ignore = "2c4d12: a departed entrant is not offered to copy"]
fn twilight_diviner_copies_a_creature_that_left_before_resolution() {
    let mut s = five_color_setup(&["Twilight Diviner", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Twilight Diviner");
    let giant = plant_in_graveyard(&mut s, 0, "Hill Giant");
    let giant = move_card(&mut s, giant, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!s.game().state.stack_objects.is_empty());
    move_card(&mut s, giant, ZoneType::Exile);
    s.pass_priority();
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Hill Giant"), 1);
}

/// The token's own enters ability triggers.
#[test]
fn twilight_diviner_token_has_the_enters_ability() {
    let mut s = five_color_setup(&["Twilight Diviner", "Elder Auntie"]);
    s.force_permanent_on_battlefield(0, "Twilight Diviner");
    let auntie = plant_in_graveyard(&mut s, 0, "Elder Auntie");
    move_card(&mut s, auntie, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    for _ in 0..4 {
        if s.action_space().kind == ActionSpaceKind::OrderTriggers {
            s.step_action(0);
        }
    }
    s.pass_priority();
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Elder Auntie"), 2);
    assert_eq!(battlefield_count(&s, 0, "Goblin Token"), 2);
}

/// With Changelings every creature type is payable (CR 702.73a); the choice is
/// grouped so no prompt outgrows the action space.
#[test]
fn celestial_reunion_pages_every_creature_type() {
    let mut s = five_color_setup(&["Celestial Reunion", "Changeling Wayfinder"]);
    for _ in 0..2 {
        force_new_card_in_hand(&mut s, 0, "Changeling Wayfinder");
    }
    cast_new(&mut s, 0, "Celestial Reunion");
    choose_mode(&mut s, 0);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    let pages = offer_labels(&s);
    assert!(pages.len() > 1 && pages.len() <= 64, "{pages:?}");
    let page = pages
        .iter()
        .position(|label| {
            let (first, last) = label
                .strip_prefix("Types ")
                .and_then(|range| range.split_once(" through "))
                .unwrap_or_else(|| panic!("not a page: {label}"));
            first <= "Ogre" && "Ogre" <= last
        })
        .expect("a page holds Ogre");
    choose_mode(&mut s, page);
    let types = offer_labels(&s);
    assert!(types.len() <= 64, "{types:?}");
    let ogre = types
        .iter()
        .position(|label| label == "Choose Ogre")
        .unwrap();
    choose_mode(&mut s, ogre);
    for _ in 0..2 {
        choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    }
    pay_rest(&mut s);
    assert_eq!(top_spell(&s).spent.creature_type(), Some("Ogre"));
}

/// CR 707.10: a copy keeps the paid behold and the chosen type.
#[test]
fn celestial_reunion_copy_keeps_the_chosen_type() {
    let mut s = five_color_setup(&["Celestial Reunion", "Llanowar Elves", "Raiding Schemes"]);
    s.force_permanent_on_battlefield(0, "Raiding Schemes");
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    cast_new(&mut s, 0, "Celestial Reunion");
    choose_mode(&mut s, 1);
    for _ in 0..12 {
        if s.game().pending_choice.is_none() {
            break;
        }
        let labels = offer_labels(&s);
        if let Some(elf) = labels.iter().position(|label| label == "Choose Elf") {
            choose_mode(&mut s, elf);
        } else if has_action(&s, |a| matches!(a, Action::PayCost { .. })) {
            choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        } else {
            choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
        }
    }
    pay_rest(&mut s);
    // The conspire trigger.
    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 2, "the copy");
    assert_eq!(top_spell(&s).spent.creature_type(), Some("Elf"));
}

/// CR 105.2, 702.78a: each tapped creature shares one of the spell's colors,
/// and the copy of a permanent spell is not a created token (CR 608.3f).
#[test]
fn raiding_schemes_multicolor_copy_is_not_created() {
    let mut s = five_color_unfunded_setup(&["Raiding Schemes", "Gray Ogre", "Llanowar Elves"]);
    s.force_permanent_on_battlefield(0, "Raiding Schemes");
    let red = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let green = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let second = force_new_card_in_hand(&mut s, 0, "Raiding Schemes");
    s.set_player_mana_pool(0, "RGGGG");
    cast_card(&mut s, second);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    for _ in 0..4 {
        if s.game().pending_choice.is_none() {
            break;
        }
        choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    }
    assert!(tapped(&s, red) && tapped(&s, green));
    resolve_everything_keeping_targets(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Raiding Schemes"), 3);
    assert_eq!(s.game().state.turn.history[0].tokens_created, 0);
}

#[test]
fn raiding_schemes_gives_colorless_spells_nothing_to_share() {
    let mut s = five_color_setup(&["Raiding Schemes", "Mirrormind Crown", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Raiding Schemes");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast_new(&mut s, 0, "Mirrormind Crown");
    assert!(!asked_to_conspire(&s));
}

/// A creature tapped to conspire can't also convoke.
#[test]
fn raiding_schemes_conspire_and_convoke_tap_different_creatures() {
    for lions in [2, 3] {
        let mut s = five_color_unfunded_setup(&["Raiding Schemes", "Winnowing", "Savannah Lions"]);
        s.force_permanent_on_battlefield(0, "Raiding Schemes");
        let lions: Vec<_> = (0..lions)
            .map(|_| s.force_permanent_on_battlefield(0, "Savannah Lions"))
            .collect();
        let winnowing = force_new_card_in_hand(&mut s, 0, "Winnowing");
        // Five of the six mana: one creature must convoke.
        s.set_player_mana_pool(0, "WWWWW");
        cast_card(&mut s, winnowing);
        assert_eq!(asked_to_conspire(&s), lions.len() == 3);
        if lions.len() == 2 {
            continue;
        }
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
        for _ in 0..8 {
            if s.game().pending_choice.is_none() {
                break;
            }
            if has_action(&s, |a| matches!(a, Action::SelectCard { .. })) {
                choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
            } else {
                pay_rest(&mut s);
            }
        }
        assert_eq!(tapped_count(&s, &lions), 3);
    }
}

/// Vivid's per-color slots are matched as a whole: a hybrid blue-red card and a
/// red card are both exiled, whichever is picked first.
#[test]
fn sanar_assigns_multicolored_cards_to_either_color() {
    for first in [0, 1] {
        let mut s = five_color_setup(&["Sanar, Innovative First-Year", "Lightning Bolt"]);
        s.force_permanent_on_battlefield(0, "Sanar, Innovative First-Year");
        next_first_main(&mut s);
        let top = pin_top(&mut s, &["Sanar, Innovative First-Year", "Lightning Bolt"]);
        resolve_top(&mut s);
        pass_until(&mut s, ActionSpaceKind::LookAndSelect);
        select_card(&mut s, top[first]);
        assert_eq!(offered_cards(&s), [top[1 - first]]);
        select_card(&mut s, top[1 - first]);
        settle(&mut s);
        for card in top {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
        }
    }
}

/// CR 115.9a counts each time anything became a target: none, two objects,
/// or one player twice is not "a single target".
#[test]
fn spinerock_tyrant_ignores_spells_without_a_single_target() {
    for name in ["Divination", "Arc Trail", "Ashling's Command"] {
        let mut s = five_color_setup(&["Spinerock Tyrant", name]);
        s.force_permanent_on_battlefield(0, "Spinerock Tyrant");
        cast_new(&mut s, 0, name);
        if name == "Ashling's Command" {
            // "Target player draws two cards" and "... creates two Treasures".
            choose_mode(&mut s, 1);
            choose_mode(&mut s, 2);
        }
        for _ in 0..4 {
            if s.action_space().kind != ActionSpaceKind::ChooseTarget {
                break;
            }
            let target = match name {
                "Arc Trail" => offered_targets(&s)[0],
                _ => Target::Player(PlayerId(0)),
            };
            assert!(s.choose_target(target), "{:?}", s.action_space());
        }
        pay_rest(&mut s);
        assert_eq!(s.game().state.stack_objects.len(), 1, "{name}");
        assert!(s.game().state.pending_triggers.is_empty(), "{name}");
    }
}

/// The copy is made from last known information when the original is gone.
#[test]
fn spinerock_tyrant_copies_a_countered_spell_with_wither() {
    let mut s = five_color_setup(&["Spinerock Tyrant", "Lightning Bolt", "Counterspell"]);
    s.force_permanent_on_battlefield(0, "Spinerock Tyrant");
    let theirs = s.force_permanent_on_battlefield(1, "Spinerock Tyrant");
    let bolt = cast_new(&mut s, 0, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(theirs)));
    pay_rest(&mut s);
    let spell = s
        .game()
        .state
        .stack_objects
        .iter()
        .find_map(|item| match item {
            StackObject::Spell(spell) => Some(spell.object),
            _ => None,
        })
        .expect("the Bolt is on the stack");
    let counter = force_new_card_in_hand(&mut s, 0, "Counterspell");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(spell)));
    pay_rest(&mut s);
    // Counterspell has a single target too: decline that trigger, then
    // resolve the counter.
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    resolve_top(&mut s);
    let bolt = now(&s, bolt);
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
    resolve_top(&mut s);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    resolve_everything(&mut s);
    assert_eq!(counters_of(&s, theirs, CounterKind::MinusOneMinusOne), 3);
}

/// The three counters may come from several creatures and be of several kinds.
#[test]
fn dawnhand_dissident_removes_mixed_counters_from_several_creatures() {
    let mut s = five_color_setup(&[
        "Dawnhand Dissident",
        "Wall of Stone",
        "Hill Giant",
        "Savannah Lions",
    ]);
    let dissident = s.force_permanent_on_battlefield(0, "Dawnhand Dissident");
    let wall = s.force_permanent_on_battlefield(0, "Wall of Stone");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    clear_summoning_sickness(&mut s, dissident);
    let lions = plant_in_graveyard(&mut s, 0, "Savannah Lions");
    activate(&mut s, dissident, 1);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::GraveyardCard(lions)));
    let holder = card_of(&s, wall);
    select_card(&mut s, holder);
    resolve_everything(&mut s);
    set_counters(&mut s, giant, CounterKind::PlusOnePlusOne, 1);
    let lions = now(&s, lions);
    assert!(castable(&mut s, lions));
    cast_card(&mut s, lions);
    spend_colorless(&mut s);
    for _ in 0..8 {
        if s.game().pending_choice.is_none() {
            break;
        }
        if has_action(&s, |a| matches!(a, Action::SelectCard { .. })) {
            choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
        } else {
            choose_mode(&mut s, 0);
        }
        spend_colorless(&mut s);
    }
    resolve_everything(&mut s);
    assert_eq!(battlefield_count(&s, 0, "Savannah Lions"), 1);
    assert_eq!(counters_of(&s, wall, CounterKind::MinusOneMinusOne), 0);
    assert_eq!(counters_of(&s, giant, CounterKind::PlusOnePlusOne), 0);
}

/// A spell whose only target is gone doesn't resolve (CR 608.2b), so it is
/// put into the graveyard with no dream counter.
#[test]
fn goliath_daydreamer_leaves_a_fizzled_spell_in_the_graveyard() {
    let mut s = five_color_setup(&["Goliath Daydreamer", "Lightning Bolt", "Llanowar Elves"]);
    s.force_permanent_on_battlefield(0, "Goliath Daydreamer");
    let elves = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    let first = cast_new(&mut s, 0, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(elves)));
    pay_rest(&mut s);
    resolve_top(&mut s);
    cast_new(&mut s, 0, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(elves)));
    pay_rest(&mut s);
    resolve_everything(&mut s);
    let first = now(&s, first);
    assert_eq!(zone_of(&s, first), Some(ZoneType::Graveyard));
}

/// Two creatures returning together trigger once; its controller picks which
/// to copy.
#[test]
fn twilight_diviner_copies_one_of_two_simultaneous_entrants() {
    let mut s = five_color_setup(&[
        "Twilight Diviner",
        "Bloodline Bidding",
        "Llanowar Elves",
        "Dawnhand Eulogist",
    ]);
    s.force_permanent_on_battlefield(0, "Twilight Diviner");
    plant_in_graveyard(&mut s, 0, "Llanowar Elves");
    plant_in_graveyard(&mut s, 0, "Dawnhand Eulogist");
    cast_new(&mut s, 0, "Bloodline Bidding");
    pay_rest(&mut s);
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Elf");
    for _ in 0..4 {
        if s.action_space().kind == ActionSpaceKind::OrderTriggers {
            s.step_action(0);
        }
    }
    resolve_top(&mut s);
    for _ in 0..4 {
        if s.action_space().kind == ActionSpaceKind::OrderTriggers {
            s.step_action(0);
        }
    }
    if s.action_space().kind == ActionSpaceKind::Priority {
        resolve_top(&mut s);
    }
    assert_eq!(offered_cards(&s).len(), 2, "{:?}", s.action_space());
    let pick = offered_cards(&s)[0];
    select_card(&mut s, pick);
    resolve_everything(&mut s);
    let copies =
        battlefield_count(&s, 0, "Llanowar Elves") + battlefield_count(&s, 0, "Dawnhand Eulogist");
    assert_eq!(copies, 3);
}

/// The color it adds is the color it can then convoke with: the Island pays
/// the activation, so a blue Wickermaw covers the second {U}.
#[test]
fn foraging_wickermaw_offers_the_color_it_will_convoke_with() {
    let mut s = five_color_unfunded_setup(&["Foraging Wickermaw", "Disruptor of Currents"]);
    let wickermaw = s.force_permanent_on_battlefield(0, "Foraging Wickermaw");
    for land in ["Island", "Mountain", "Swamp", "Forest"] {
        s.force_permanent_on_battlefield(0, land);
    }
    let spell = force_new_card_in_hand(&mut s, 0, "Disruptor of Currents");

    cast_card(&mut s, spell);
    activate(&mut s, wickermaw, 0);

    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert!(!s.action_space().actions.is_empty());
}

/// A host exiled to pay a cost leaves nothing for its Equipment to name, even
/// before state-based actions unattach it (CR 400.7).
#[test]
fn equipment_names_no_host_while_the_host_is_a_paid_cost() {
    let mut s = five_color_unfunded_setup(&[
        "Champions of the Perfect",
        "Llanowar Elves",
        "Stalactite Dagger",
        "Forest",
    ]);
    // The Dagger's changeling token is an Elf that ceases to exist in exile.
    let entered = enter_and_settle(&mut s, "Stalactite Dagger");
    let dagger = s.game().state.permanent_of(entered).unwrap();
    let elf = s.battlefield_permanents_named(0, "Shapeshifter Token")[0];
    let host = s.game().state.permanents[elf].as_ref().unwrap().object;
    s.game_mut().state.permanents[dagger]
        .as_mut()
        .unwrap()
        .attached_to = Some(managym::state::game_object::AttachmentTarget::Permanent(
        host,
    ));
    let champion = force_new_card_in_hand(&mut s, 0, "Champions of the Perfect");
    // Distinct lands keep the mana payment a choice, so it stays pending.
    for land in ["Forest", "Forest", "Island", "Mountain", "Swamp", "Plains"] {
        s.force_permanent_on_battlefield(0, land);
    }
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Manual;

    cast_card(&mut s, champion);
    let beheld = card_of(&s, elf);
    select_card(&mut s, beheld);
    assert!(s.game().state.permanents[elf].is_none());

    let view = Observation::for_player(s.game(), PlayerId(0));
    assert!(view
        .agent_permanents
        .iter()
        .all(|p| p.attached_to.is_none()));
}
