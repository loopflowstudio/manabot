//! Tests for cards filed in `src/ori.rs`, in card order.
use crate::support::inspect::card_of;
use crate::support::play::settle;
use managym::flow::turn::StepKind;
use managym::state::card::Restriction;

use crate::support::{
    game::{five_color_setup, Scenario},
    play::enter_and_settle,
};
use managym::state::{
    game_object::{ObjectId, PlayerId},
    zone::ZoneType,
};

#[test]
fn elemental_bond_draws_for_a_creature_with_power_three_or_more() {
    let mut s = five_color_setup(&[
        "Elemental Bond",
        "Gray Ogre",
        "Craw Wurm",
        "Anthem of Champions",
    ]);
    s.force_permanent_on_battlefield(0, "Elemental Bond");
    s.game_mut().scenario_refresh_priority().unwrap();
    let hand = s.zone_size(0, ZoneType::Hand);
    enter_and_settle(&mut s, "Gray Ogre");
    s.assert_zone_size(0, ZoneType::Hand, hand);
    enter_and_settle(&mut s, "Craw Wurm");
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
    s.force_permanent_on_battlefield(0, "Anthem of Champions");
    enter_and_settle(&mut s, "Gray Ogre");
    s.assert_zone_size(0, ZoneType::Hand, hand + 2);
}

/// Pyromancer's Goggles copies a red instant its mana paid for, once, with
/// the copy trigger above the spell; mana tapped at priority first carries
/// the rider through the pool.
#[test]
fn pyromancers_goggles_copies_a_red_instant_its_mana_paid_for() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::card_of,
        play::{cast_card, settle, tap_for_mana, target_opponent},
    };
    use managym::state::{
        game_object::PlayerId, mana::SpendEffect, player::ManaPayment, stack_object::StackObject,
    };

    for (auto, floated) in [(false, false), (true, false), (false, true), (true, true)] {
        let mut s = five_color_unfunded_setup(&["Pyromancer's Goggles", "Lightning Bolt"]);
        let goggles = s.force_permanent_on_battlefield(0, "Pyromancer's Goggles");
        if auto {
            s.game_mut().mana_payment[0] = ManaPayment::Auto;
        }
        let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        if floated {
            s.allow_priority_floats();
            tap_for_mana(&mut s, goggles);
        }
        cast_card(&mut s, bolt);
        target_opponent(&mut s);
        let case = format!("auto={auto} floated={floated}");
        // The trigger is the Goggles's, above the spell it will copy.
        let [StackObject::Spell(spell), StackObject::TriggeredAbility(trigger)] =
            &s.game().state.stack_objects[..]
        else {
            panic!("{case}: {:?}", s.game().state.stack_objects)
        };
        let [unit] = spell.spent.mana() else {
            panic!("one mana was spent, {case}")
        };
        assert_eq!(unit.source.unwrap().object, card_of(&s, goggles), "{case}");
        assert!(matches!(unit.effect, Some(SpendEffect::CopySpell { .. })));
        assert_eq!(trigger.controller, PlayerId(0));
        assert_eq!(
            trigger.source_identity.unwrap().object(),
            card_of(&s, goggles),
            "{case}"
        );
        let context = s.game().decision_context(PlayerId(0)).unwrap();
        assert!(
            context
                .pending
                .iter()
                .any(|line| line.contains("that mana copies it 1 time(s)")),
            "{case}: {:?}",
            context.pending
        );
        // The copy keeps its target unless a new one is chosen.
        settle(&mut s);
        s.assert_life(1, 14);
    }
}

#[test]
fn pyromancers_goggles_does_not_copy_other_spells_or_without_its_mana() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::{card_of, tapped, top_spell},
        play::{cast_card, pay_rest, settle_targeting_opponent, tap_for_mana, target_opponent},
    };
    use managym::state::player::ManaPayment;

    for auto in [false, true] {
        // A blue instant paid for with the Goggles's red: no trigger.
        let mut s = five_color_unfunded_setup(&["Pyromancer's Goggles", "Dramatic Reversal"]);
        let goggles = s.force_permanent_on_battlefield(0, "Pyromancer's Goggles");
        s.force_permanent_on_battlefield(0, "Island");
        if auto {
            s.game_mut().mana_payment[0] = ManaPayment::Auto;
        }
        let reversal = force_new_card_in_hand(&mut s, 0, "Dramatic Reversal");
        cast_card(&mut s, reversal);
        if !auto && s.game().state.stack_objects.is_empty() {
            tap_for_mana(&mut s, goggles);
            pay_rest(&mut s);
        }
        assert!(tapped(&s, goggles), "auto={auto}");
        assert_eq!(s.game().state.stack_objects.len(), 1, "auto={auto}");
        assert!(top_spell(&s)
            .spent
            .mana()
            .iter()
            .all(|unit| unit.effect.is_none()));
    }

    // The Goggles's unit floats; a Mountain pays for the Bolt instead. The
    // unit stays in the pool and nothing is copied.
    let mut s = five_color_unfunded_setup(&["Pyromancer's Goggles", "Lightning Bolt"]);
    let goggles = s.force_permanent_on_battlefield(0, "Pyromancer's Goggles");
    let mountain = s.force_permanent_on_battlefield(0, "Mountain");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.allow_priority_floats();
    tap_for_mana(&mut s, goggles);
    cast_card(&mut s, bolt);
    target_opponent(&mut s);
    tap_for_mana(&mut s, mountain);
    while s.game().state.turn.casts.this_turn[0].is_empty() {
        let frame = s.game().semantic_decision_frame().unwrap();
        let plain = frame
            .offers
            .iter()
            .position(|offer| offer.label.starts_with("Spend") && !offer.label.contains("copy"))
            .unwrap_or_else(|| panic!("the Mountain's red is offered: {:?}", frame.offers));
        s.step_action(plain);
    }
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(
        top_spell(&s).spent.mana()[0].source.unwrap().object,
        card_of(&s, mountain)
    );
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
    settle_targeting_opponent(&mut s);
    s.assert_life(1, 17);

    // Both units float before the cast, or the Mountain's floats and the
    // Goggles are tapped while paying: either way the payment asks which to
    // spend, and the Goggles's unit is not committed as it is made. A fork
    // at that choice: the Goggles's unit copies, the Mountain's does not.
    for goggles_first in [true, false] {
        let mut s = five_color_unfunded_setup(&["Pyromancer's Goggles", "Lightning Bolt"]);
        let goggles = s.force_permanent_on_battlefield(0, "Pyromancer's Goggles");
        let mountain = s.force_permanent_on_battlefield(0, "Mountain");
        let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
        s.allow_priority_floats();
        if goggles_first {
            tap_for_mana(&mut s, goggles);
        }
        tap_for_mana(&mut s, mountain);
        cast_card(&mut s, bolt);
        target_opponent(&mut s);
        if !goggles_first {
            tap_for_mana(&mut s, goggles);
            // Neither unit was committed; with no source left the payment
            // goes on to spending.
        }
        let frame = s.game().semantic_decision_frame().unwrap();
        for (copies, source) in [(true, goggles), (false, mountain)] {
            let spend = frame
                .offers
                .iter()
                .position(|offer| {
                    offer.label.starts_with("Spend") && offer.label.contains("copy") == copies
                })
                .unwrap_or_else(|| panic!("both units are offered: {:?}", frame.offers));
            let fork = crate::support::play::fork_stepping(&s, spend);
            assert_eq!(
                fork.game().state.stack_objects.len(),
                1 + usize::from(copies)
            );
            assert_eq!(
                top_spell(&fork).spent.mana()[0].source.unwrap().object,
                card_of(&fork, source)
            );
            assert_eq!(fork.game().state.players[0].mana_pool.total(), 1);
        }
        // The announced Bolt is on the stack (CR 601.2a) but not yet cast.
        assert_eq!(s.game().state.stack_objects.len(), 1);
        assert!(s.game().state.turn.casts.this_turn[0].is_empty());
    }
}

#[test]
fn printed_creature_skyraker_giant() {
    use managym::state::card::Keyword;
    crate::printed_creature_combat("Skyraker Giant", 4, 3, &[Keyword::Reach]);
}

#[test]
fn demonic_pact_loss_can_be_answered_with_herald() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{cast_card, command, settle},
    };
    use managym::{agent::action::Action, flow::turn::StepKind};

    let mut s = five_color_setup(&["Demonic Pact", "Herald of Eternal Dawn"]);
    s.force_permanent_on_battlefield(0, "Demonic Pact");
    let herald = force_new_card_in_hand(&mut s, 0, "Herald of Eternal Dawn");
    s.advance_to_active_step(0, StepKind::Upkeep);
    s.set_player_mana_pool(0, "4WWW");
    assert_eq!(s.action_space().actions.len(), 4);
    let root = s.game().clone();
    for protected in [false, true] {
        *s.game_mut() = root.clone();
        command(&mut s, |action| {
            matches!(action, Action::ChooseMode { mode: 3, .. })
        });
        assert_eq!(s.game().state.stack_objects.len(), 1);
        if protected {
            cast_card(&mut s, herald);
            settle(&mut s);
            let permanent = s.battlefield_permanents_named(0, "Herald of Eternal Dawn")[0];
            let object = s.game().state.permanents[permanent]
                .as_ref()
                .unwrap()
                .object;
            s.game_mut().move_object(object, ZoneType::Exile);
            s.pass_priority();
            assert!(!s.game().is_game_over());
            s.advance_to_active_step(1, StepKind::Upkeep);
            s.advance_to_active_step(0, StepKind::Upkeep);
            assert_eq!(s.action_space().actions.len(), 3);
            assert!(!s
                .action_space()
                .actions
                .iter()
                .any(|action| matches!(action, Action::ChooseMode { mode: 3, .. })));
        } else {
            s.pass_priority();
            s.pass_priority();
            s.assert_winner(1);
            assert!(s.game().state.loss(0).unwrap().instructed);
        }
    }
}

#[test]
fn demonic_pact_resolves_each_resource_mode() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{command, settle, target_opponent},
    };
    use managym::{agent::action::Action, flow::turn::StepKind};

    for mode in 0..3 {
        let mut s = five_color_setup(&["Demonic Pact"]);
        s.force_permanent_on_battlefield(0, "Demonic Pact");
        s.advance_to_active_step(0, StepKind::Upkeep);
        for name in ["Forest", "Swamp", "Island"] {
            force_new_card_in_hand(&mut s, 1, name);
        }
        let hands = [0, 1].map(|seat| s.zone_size(seat, ZoneType::Hand));
        command(
            &mut s,
            |a| matches!(a, Action::ChooseMode {mode: choice, ..} if *choice == mode),
        );
        if mode != 2 {
            target_opponent(&mut s);
        }
        settle(&mut s);
        s.assert_life(0, if mode == 0 { 24 } else { 20 });
        s.assert_life(1, if mode == 0 { 16 } else { 20 });
        s.assert_zone_size(0, ZoneType::Hand, hands[0] + if mode == 2 { 2 } else { 0 });
        s.assert_zone_size(1, ZoneType::Hand, hands[1] - if mode == 1 { 2 } else { 0 });
    }
}

#[test]
fn demonic_pact_uses_three_different_modes_on_successive_upkeeps() {
    use crate::support::{
        game::combat_priority_setup,
        play::{cast, choose_mode, settle, spend_colorless, target_opponent},
    };
    use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind};

    let mut s = combat_priority_setup(&["Demonic Pact"]);
    cast(&mut s, "Demonic Pact");
    spend_colorless(&mut s);
    settle(&mut s);
    for (turn, mode) in [2, 1, 0].into_iter().enumerate() {
        s.advance_to_active_step(0, StepKind::Upkeep);
        assert_eq!(s.action_space().actions.len(), 4 - turn);
        choose_mode(&mut s, mode);
        if s.action_space().kind == ActionSpaceKind::ChooseTarget {
            target_opponent(&mut s);
        }
        settle(&mut s);
        s.advance_to_active_step(0, StepKind::Main);
    }
    assert_eq!(s.battlefield_permanents_named(0, "Demonic Pact").len(), 1);
    s.assert_life(0, 24);
    s.assert_life(1, 16);
    s.assert_zone_size(0, ZoneType::Hand, 5);
    s.assert_zone_size(1, ZoneType::Hand, 1);
}

#[test]
fn exhausted_pact_keeps_its_history_until_it_leaves() {
    use crate::support::{
        inspect::card_of,
        play::{choose_mode, settle, target_opponent},
    };
    use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind};

    let mut s = five_color_setup(&["Demonic Pact", "Herald of Eternal Dawn"]);
    let original = s.force_permanent_on_battlefield(0, "Demonic Pact");
    let object = card_of(&s, original);
    s.force_permanent_on_battlefield(0, "Herald of Eternal Dawn");
    for mode in 0..4 {
        s.advance_to_active_step(0, StepKind::Upkeep);
        assert_eq!(s.action_space().actions.len(), 4 - mode);
        if mode == 3 {
            assert!(matches!(
                s.action_space().actions.as_slice(),
                [managym::agent::action::Action::ChooseMode { mode: 3, .. }]
            ));
        }
        choose_mode(&mut s, mode);
        if mode < 2 {
            target_opponent(&mut s);
        }
        settle(&mut s);
        s.advance_to_active_step(1, StepKind::Upkeep);
    }
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.stack_objects.is_empty());

    let exhausted = s.game().clone();
    for blink in [false, true] {
        *s.game_mut() = exhausted.clone();
        if blink {
            let exiled = s.game_mut().move_object(object, ZoneType::Exile);
            s.game_mut().move_object(exiled, ZoneType::Battlefield);
        } else {
            let second = s.force_permanent_on_battlefield(0, "Demonic Pact");
            assert_ne!(original, second);
        }
        s.advance_to_active_step(1, StepKind::Upkeep);
        s.advance_to_active_step(0, StepKind::Upkeep);
        s.advance_until(
            |s| s.action_space().kind == ActionSpaceKind::Modal,
            "fresh Pact has no modes".into(),
        );
        assert_eq!(s.action_space().actions.len(), 4);
    }
}

#[test]
fn countered_pact_mode_stays_used_when_the_permanent_is_stolen() {
    use crate::support::{
        game::force_new_card_in_hand,
        play::{
            cast_card, choose_mode, counter_stacked_ability, resolve_top, settle, target_opponent,
        },
    };
    use managym::{
        agent::action::Action,
        flow::turn::StepKind,
        state::{
            game_object::{PlayerId, Target},
            player::ManaPayment,
        },
    };

    let mut s = five_color_setup(&[
        "Demonic Pact",
        "Gray Ogre",
        "Agent of Treachery",
        "Crystal Barricade",
    ]);
    let pact = s.force_permanent_on_battlefield(0, "Demonic Pact");
    s.advance_to_active_step(0, StepKind::Upkeep);
    let mut target_lost = s.clone();
    choose_mode(&mut target_lost, 1);
    target_opponent(&mut target_lost);
    force_new_card_in_hand(&mut target_lost, 1, "Forest");
    let wall = target_lost.force_permanent_on_battlefield(1, "Crystal Barricade");
    let wall = card_of(&target_lost, wall);
    let hand = target_lost.zone_size(1, ZoneType::Hand);
    settle(&mut target_lost);
    target_lost.assert_zone_size(1, ZoneType::Hand, hand);
    target_lost
        .game_mut()
        .move_object(wall, ZoneType::Graveyard);
    target_lost.advance_to_active_step(1, StepKind::Upkeep);
    target_lost.advance_to_active_step(0, StepKind::Upkeep);
    assert_eq!(target_lost.action_space().actions.len(), 3);
    assert!(!target_lost
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::ChooseMode { mode: 1, .. })));

    choose_mode(&mut s, 2);
    let hand = s.zone_size(0, ZoneType::Hand);
    s.pass_priority();
    counter_stacked_ability(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand);

    s.advance_to_active_step(1, StepKind::Main);
    let agent = force_new_card_in_hand(&mut s, 1, "Agent of Treachery");
    s.game_mut().mana_payment[1] = ManaPayment::Auto;
    s.set_player_mana_pool(1, "5UU");
    cast_card(&mut s, agent);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(pact)));
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let modes: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::ChooseMode { mode, .. } => Some(*mode),
            _ => None,
        })
        .collect();
    assert_eq!(modes, [0, 1, 3]);
}

/// Dwynen's Elite makes an Elf Warrior only if its controller controls
/// another Elf; an opponent's Elf does not count.
#[test]
fn dwynens_elite_makes_an_elf_warrior_with_another_elf() {
    use crate::support::{
        game::{five_color_setup, move_to_hand},
        inspect::zone_of,
        play::{cast_card, enter_and_settle, resolve_top},
    };
    use managym::state::player::ManaPayment;
    let mut s = five_color_setup(&["Dwynen's Elite", "Llanowar Elves"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(1, "Llanowar Elves");
    enter_and_settle(&mut s, "Dwynen's Elite");
    assert!(s
        .battlefield_permanents_named(0, "Elf Warrior Token")
        .is_empty());
    let first = s.battlefield_permanents_named(0, "Dwynen's Elite")[0];
    let first_card = card_of(&s, first);
    let second = move_to_hand(&mut s, "Dwynen's Elite");
    cast_card(&mut s, second);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, second), Some(ZoneType::Battlefield));
    assert_eq!(s.game().state.stack_objects.len(), 1);
    for keep in [true, false] {
        let mut branch = s.clone();
        if !keep {
            branch
                .game_mut()
                .move_object(first_card, ZoneType::Graveyard);
        }
        settle(&mut branch);
        assert_eq!(
            branch
                .battlefield_permanents_named(0, "Elf Warrior Token")
                .len(),
            usize::from(keep)
        );
    }
}

/// Each offered prefix must extend to an optimum. With three attackers and
/// two blockers every pair of distinct attackers is a possible declaration.
#[test]
fn joraga_invocation_offers_every_maximal_declaration() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{cast, choose, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
    };
    let mut s = five_color_setup(&["Joraga Invocation", "Gray Ogre", "Vampire Soulcaller"]);
    for _ in 0..3 {
        let a = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, a);
    }
    for _ in 0..2 {
        s.force_permanent_on_battlefield(1, "Gray Ogre");
    }
    let vampire = s.force_permanent_on_battlefield(1, "Vampire Soulcaller");
    cast(&mut s, "Joraga Invocation");
    settle(&mut s);
    let attackers = s.battlefield_permanents_named(0, "Gray Ogre");
    for &a in &attackers {
        assert_eq!(s.game().characteristics(a).pt(), (5, 5));
    }
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        choose(&mut s, |action| {
            matches!(
                action,
                Action::DeclareAttacker {
                    attack: Some(_),
                    ..
                }
            )
        });
    }
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    assert_eq!(s.action_space().actions.len(), 3);
    for first in &attackers {
        let mut line = s.clone();
        choose(
            &mut line,
            |a| matches!(a, Action::DeclareBlocker {attacker: Some(id), blocker,..} if id == first && *blocker != vampire),
        );
        assert_eq!(line.action_space().actions.len(), 2);
        for second in attackers.iter().filter(|&id| id != first) {
            let mut done = line.clone();
            choose(
                &mut done,
                |a| matches!(a, Action::DeclareBlocker {attacker: Some(id), blocker,..} if id == second && *blocker != vampire),
            );
            assert_ne!(done.action_space().kind, ActionSpaceKind::DeclareBlocker);
            let blocks = &done
                .game()
                .state
                .combat
                .as_ref()
                .unwrap()
                .attacker_to_blockers;
            assert_eq!((blocks[first].len(), blocks[second].len()), (1, 1));
        }
    }
}

/// The Spider can block either attacker, but the Ogre can block only the Ogre.
/// A lure on the ground attacker makes piling both blockers onto it equally good.
#[test]
fn joraga_invocation_counts_overlapping_lure_and_flying_requirements() {
    use crate::support::{
        game::{clear_summoning_sickness, until_end_of_turn},
        play::{cast, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::effect::Modification,
    };
    let mut s = five_color_setup(&[
        "Joraga Invocation",
        "Wind Drake",
        "Gray Ogre",
        "Giant Spider",
    ]);
    let flier = s.force_permanent_on_battlefield(0, "Wind Drake");
    let ground = s.force_permanent_on_battlefield(0, "Gray Ogre");
    for a in [flier, ground] {
        clear_summoning_sickness(&mut s, a);
    }
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let spider = s.force_permanent_on_battlefield(1, "Giant Spider");
    cast(&mut s, "Joraga Invocation");
    settle(&mut s);
    for lure in [false, true] {
        let mut line = s.clone();
        if lure {
            until_end_of_turn(
                &mut line,
                ground,
                Modification::Restriction(Restriction::MustBeBlockedByAllAble),
            );
        }
        line.advance_to_active_step(0, StepKind::DeclareAttackers);
        while line.action_space().kind == ActionSpaceKind::DeclareAttacker {
            line.declare_attack();
        }
        line.advance_to_active_step(0, StepKind::DeclareBlockers);
        // In either declaration order the ground blocker has one assignment.
        while line.action_space().kind == ActionSpaceKind::DeclareBlocker {
            let actions = &line.action_space().actions;
            if matches!(actions[0],Action::DeclareBlocker {blocker,..} if blocker==spider) {
                assert!(actions.iter().any(
                    |a| matches!(a,Action::DeclareBlocker{attacker:Some(id),..} if *id==flier)
                ));
                assert_eq!(
                    actions.iter().any(
                        |a| matches!(a,Action::DeclareBlocker{attacker:Some(id),..} if *id==ground)
                    ),
                    lure
                );
                assert_eq!(actions.len(), 1 + usize::from(lure));
            } else {
                assert!(
                    matches!(actions.as_slice(), [Action::DeclareBlocker{attacker:Some(id),..}] if *id==ground)
                );
            }
            line.step_action(0);
        }
    }
}

#[test]
fn dwynen_counts_attacking_elves_including_a_changeling() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{attack_with_group, pass_until, settle},
    };
    use managym::agent::action::ActionSpaceKind;
    let mut s = five_color_setup(&["Dwynen, Gilt-Leaf Daen", "Taurean Mauler", "Llanowar Elves"]);
    let dwynen = s.force_permanent_on_battlefield(0, "Dwynen, Gilt-Leaf Daen");
    let mauler = s.force_permanent_on_battlefield(0, "Taurean Mauler");
    s.force_permanent_on_battlefield(0, "Llanowar Elves");
    assert_eq!(s.game().characteristics(mauler).pt(), (3, 3));
    assert_eq!(s.game().characteristics(dwynen).pt(), (3, 4));
    for id in [dwynen, mauler] {
        clear_summoning_sickness(&mut s, id);
    }
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with_group(&mut s, &[dwynen, mauler]);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    let mut fewer_attackers = s.clone();
    fewer_attackers
        .game_mut()
        .move_object(card_of(&s, mauler), ZoneType::Graveyard);
    settle(&mut fewer_attackers);
    fewer_attackers.assert_life(0, 21);
    settle(&mut s);
    s.assert_life(0, 22);
}

#[test]
fn joraga_invocation_requires_crystal_barricade_to_block() {
    use crate::support::{
        game::clear_summoning_sickness,
        inspect::{card_of, zone_of},
        play::{attack_with, cast, settle},
    };
    use managym::{agent::action::Action, flow::turn::StepKind};

    let mut s = five_color_setup(&["Joraga Invocation", "Gray Ogre", "Crystal Barricade"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wall = s.force_permanent_on_battlefield(1, "Crystal Barricade");
    let card = card_of(&s, wall);
    cast(&mut s, "Joraga Invocation");
    settle(&mut s);
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    assert!(
        matches!(s.action_space().actions.as_slice(), [Action::DeclareBlocker {
        blocker, attacker: Some(attacker), ..
    }] if *blocker == wall && *attacker == ogre)
    );
    s.declare_block();
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 20);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

fn tutelage_opponent_top(s: &mut Scenario, names: &[&str]) -> Vec<ObjectId> {
    let player = PlayerId(1);
    let state = &mut s.game_mut().state;
    let mut top = Vec::new();
    for name in names {
        let object = state
            .zones
            .zone_objects(ZoneType::Library, player)
            .iter()
            .copied()
            .find(|object| state[*object].name == *name && !top.contains(object))
            .unwrap_or_else(|| panic!("no remaining library copy of {name}"));
        top.push(object);
    }
    state.players[player.0].known_library.forget_order();
    for &object in top.iter().rev() {
        state
            .zones
            .reposition(ZoneType::Library, player, object, usize::MAX);
    }
    top
}

#[test]
fn sphinx_s_tutelage_draw_step_mills_only_while_nonlands_share_a_color() {
    use crate::support::{
        game::pin_top,
        inspect::zone_of,
        play::{cast, settle, target_opponent},
    };
    use managym::{flow::turn::StepKind, state::mana::Color};

    for (stop, skip_trivial) in [
        (["Island", "Counterspell"], false),
        (["Gray Ogre", "Counterspell"], true),
        (["Meteor Golem", "Solemn Simulacrum"], false),
    ] {
        let top = [
            "Lightning Bolt",
            "Burst Lightning",
            "Trygon Predator",
            "Dreadwing Scavenger",
            stop[0],
            stop[1],
            "Plains",
        ];
        let names = [&["Sphinx's Tutelage"][..], &top].concat();
        let mut s = five_color_setup(&names);
        cast(&mut s, "Sphinx's Tutelage");
        settle(&mut s);
        s.advance_to_active_step(0, StepKind::Upkeep);
        let cards = tutelage_opponent_top(&mut s, &top);
        if stop[0] == "Island" {
            // A colored land still fails the nonland check (as Dryad Arbor would).
            s.game_mut().state[cards[4]].color_override = Some([Color::Blue].into());
        }
        if skip_trivial {
            // A land drop guarantees a stop after automatic draw-step decisions.
            pin_top(&mut s, &["Island"]);
            s.game_mut().skip_trivial = true;
            s.advance_to_active_step(0, StepKind::Main);
        } else {
            s.advance_to_active_step(0, StepKind::Draw);
            target_opponent(&mut s);
            settle(&mut s);
        }
        for &card in &cards[..6] {
            assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard), "{stop:?}");
        }
        assert_eq!(zone_of(&s, cards[6]), Some(ZoneType::Library), "{stop:?}");
    }
}

#[test]
fn sphinx_s_tutelage_finishes_discarding_before_its_draw_trigger() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::zone_of,
        play::{activate, resolve_top, select_card, settle, target_opponent},
    };
    use managym::{agent::action::ActionSpaceKind, state::stack_object::StackObject};

    let mut s = five_color_setup(&["Sphinx's Tutelage", "Gray Ogre", "Progenitus"]);
    let source = s.force_permanent_on_battlefield(0, "Sphinx's Tutelage");
    let discard = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let cards = tutelage_opponent_top(&mut s, &["Progenitus", "Gray Ogre", "Gray Ogre"]);
    s.set_player_mana_pool(0, "5U");
    activate(&mut s, source, 0);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    assert!(s
        .game()
        .state
        .stack_objects
        .iter()
        .all(|entry| !matches!(entry, StackObject::TriggeredAbility(_))));
    s.assert_zone_size(0, ZoneType::Hand, 2);
    select_card(&mut s, discard);
    assert_eq!(zone_of(&s, discard), Some(ZoneType::Graveyard));
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, cards[0]), Some(ZoneType::Library));
    assert_eq!(zone_of(&s, cards[1]), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, cards[2]), Some(ZoneType::Library));
    s.assert_zone_size(1, ZoneType::Graveyard, 1);
}

#[test]
fn sphinx_s_tutelage_repeats_after_mill_to_exile_and_resumes_exactly() {
    use crate::support::{
        inspect::zone_of,
        play::{cast, command, pass_until, resolve_top, target_opponent},
    };
    use managym::{
        agent::{
            action::{Action, ActionSpaceKind, ActionType},
            observation::Observation,
        },
        state::player::DecklistDisclosure,
    };

    let mut s = five_color_setup(&[
        "Sphinx's Tutelage",
        "Dryad Militant",
        "Opt",
        "Lightning Bolt",
        "Burst Lightning",
        "Gray Ogre",
        "Meteor Golem",
    ]);
    s.game_mut().state.disclosure = DecklistDisclosure::Closed;
    for player in 0..2 {
        s.force_permanent_on_battlefield(player, "Dryad Militant");
    }
    s.force_permanent_on_battlefield(0, "Sphinx's Tutelage");
    let cards = tutelage_opponent_top(
        &mut s,
        &[
            "Lightning Bolt",
            "Burst Lightning",
            "Mountain",
            "Gray Ogre",
            "Meteor Golem",
        ],
    );
    cast(&mut s, "Opt");
    resolve_top(&mut s);
    assert!(s.take_action_by_type(ActionType::ScryKeep));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    // The caster orders replacement for Opt, then puts Tutelage's trigger on the stack.
    s.step_action(0);
    target_opponent(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let before = Observation::for_player(s.game(), PlayerId(0));
    assert!(before.opponent_cards.is_empty());
    assert!(before.action_space.actions.is_empty());
    assert!(cards
        .iter()
        .all(|card| zone_of(&s, *card) == Some(ZoneType::Library)));
    command(&mut s, |action| {
        matches!(action, Action::ChooseMode { mode: 0, .. })
    });
    let (fork, _) = command(&mut s, |action| {
        matches!(action, Action::ChooseMode { mode: 1, .. })
    });
    for branch in [&s, &fork] {
        let view = Observation::for_player(branch.game(), PlayerId(0));
        let visible: Vec<_> = view
            .opponent_cards
            .iter()
            .map(|card| (card.characteristics.name.as_str(), card.zone))
            .collect();
        for name in ["Lightning Bolt", "Burst Lightning"] {
            assert!(visible.contains(&(name, ZoneType::Exile)));
        }
        for name in ["Mountain", "Gray Ogre"] {
            assert!(visible.contains(&(name, ZoneType::Graveyard)));
        }
        assert_eq!(visible.len(), 4);
        assert_eq!(zone_of(branch, cards[4]), Some(ZoneType::Library));
    }
}

#[test]
fn sphinx_s_tutelage_stops_at_a_short_library() {
    use crate::support::{
        game::deck,
        play::{activate, resolve_top, settle, target_opponent},
    };
    use managym::flow::turn::StepKind;

    for remaining in [0, 1, 2, 3] {
        let mut s = Scenario::new(
            deck(&[("Island", 24), ("Sphinx's Tutelage", 4)]),
            deck(&[("Gray Ogre", 7 + remaining)]),
            161,
        );
        s.advance_to_active_step(0, StepKind::Main);
        s.assert_zone_size(1, ZoneType::Library, remaining);
        let source = s.force_permanent_on_battlefield(0, "Sphinx's Tutelage");
        s.set_player_mana_pool(0, "5U");
        activate(&mut s, source, 0);
        resolve_top(&mut s);
        s.step_action(0); // Discard a card from the resolving activation.
        target_opponent(&mut s);
        settle(&mut s);
        s.assert_zone_size(1, ZoneType::Library, 0);
        s.assert_zone_size(1, ZoneType::Graveyard, remaining);
        assert!(!s.game().is_game_over());
    }
}

/// A resolving effect supplies the timing of its casts (CR 608.2g), so Etali's
/// free combat cast of Harbinger owes no flash surcharge even with {2} open.
#[test]
fn harbinger_cast_by_a_resolving_effect_owes_no_flash_surcharge() {
    use crate::support::{
        game::{five_color_unfunded_setup, pin_top},
        inspect::{now, top_spell},
        play::{attack_with, choose, pass_until},
    };
    use managym::agent::action::{Action, ActionSpaceKind};
    let mut s = five_color_unfunded_setup(&["Etali, Primal Storm", "Harbinger of the Tides"]);
    let etali = s
        .game_mut()
        .scenario_force_battlefield(PlayerId(0), "Etali, Primal Storm", true)
        .unwrap();
    let harbinger = pin_top(&mut s, &["Harbinger of the Tides"])[0];
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, etali);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    s.set_player_mana_pool(0, "2");
    let harbinger = now(&s, harbinger);
    choose(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == harbinger),
    );
    assert_ne!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert_eq!(top_spell(&s).object, now(&s, harbinger));
    assert_eq!(top_spell(&s).spent.total(), 0);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 2);
}

#[test]
fn harbinger_requires_its_surcharge_only_for_its_own_flash_permission() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library},
        inspect::{can_cast, top_spell, zone_of},
        play::{cast_profile, choose, fork_choosing, pass_until, select_card},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::cast_permission::PlayRoute,
        state::{card::SpellProfile, game_object::Target},
    };
    let mut root = five_color_unfunded_setup(&[
        "Harbinger of the Tides",
        "Gray Ogre",
        "Omniscience",
        "High Fae Trickster",
    ]);
    root.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    root.advance_to_active_step(0, StepKind::Upkeep);
    let ogre = root.force_permanent_on_battlefield(1, "Gray Ogre");
    let other = root.force_permanent_on_battlefield(1, "Gray Ogre");
    root.game_mut().state.permanents[ogre]
        .as_mut()
        .unwrap()
        .tapped = true;
    let target = card_of(&root, ogre);
    let card = move_from_library(&mut root, 0, "Harbinger of the Tides", ZoneType::Hand);
    root.set_player_mana_pool(0, "UU");
    root.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&root, card));
    root.set_player_mana_pool(0, "2UU");
    let mut paid = root.clone();
    cast_profile(&mut paid, card, SpellProfile::Front);
    assert_eq!(top_spell(&paid).spent.total(), 4);
    pass_until(&mut paid, ActionSpaceKind::ChooseTarget);
    assert!(!paid.choose_target(Target::Permanent(other)));
    assert!(paid.choose_target(Target::Permanent(ogre)));
    crate::support::play::resolve_top(&mut paid);
    let mut declined = paid.clone();
    choose(&mut declined, |a| matches!(a, Action::Decline { .. }));
    settle(&mut declined);
    assert_eq!(zone_of(&declined, target), Some(ZoneType::Battlefield));
    select_card(&mut paid, target);
    settle(&mut paid);
    assert_eq!(zone_of(&paid, target), Some(ZoneType::Hand));

    root.force_permanent_on_battlefield(0, "Omniscience");
    root.set_player_mana_pool(0, "2");
    root.game_mut().scenario_refresh_priority().unwrap();
    let free = |a: &Action| matches!(a,Action::CastSpell{object,route:Some(PlayRoute::Static { kind: None, .. }),..} if *object==card);
    let forced = fork_choosing(&root, free);
    assert_eq!(top_spell(&forced).spent.total(), 2);

    // With another flash permission the player can choose either price.
    root.force_permanent_on_battlefield(0, "High Fae Trickster");
    root.game_mut().scenario_refresh_priority().unwrap();
    let optional = fork_choosing(&root, free);
    for (pay, price) in [(true, 2), (false, 0)] {
        let branch = fork_choosing(&optional, |a| {
            if pay {
                matches!(a, Action::PayCost { .. })
            } else {
                matches!(a, Action::Decline { .. })
            }
        });
        assert_eq!(top_spell(&branch).spent.total(), price);
        assert!(!top_spell(&branch).kicked);
    }
}

/// Boggart Brute's menace means a lone creature cannot block it, but two can.
#[test]
fn boggart_brute_needs_two_blockers() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{attack_with, pass_until},
    };
    use managym::agent::action::{Action, ActionSpaceKind};
    for blockers in [1, 2] {
        let mut s = five_color_setup(&["Boggart Brute", "Gray Ogre"]);
        let brute = s.force_permanent_on_battlefield(0, "Boggart Brute");
        clear_summoning_sickness(&mut s, brute);
        for _ in 0..blockers {
            s.force_permanent_on_battlefield(1, "Gray Ogre");
        }
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, brute);
        s.advance_to_active_step(0, StepKind::DeclareBlockers);
        let offered = s.action_space().actions.iter().any(|a| {
            matches!(
                a,
                Action::DeclareBlocker {
                    attacker: Some(_),
                    ..
                }
            )
        });
        if blockers == 1 {
            assert!(!offered || s.action_space().kind != ActionSpaceKind::DeclareBlocker);
        } else {
            assert!(offered);
        }
    }
}

#[test]
fn pyromancers_goggles_copies_each_spent_unit_and_keeps_x_after_departures() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{permanent, top_spell, zone_of},
        play::{cast, choose_mode, resolve_top, tap_for_mana},
    };
    use managym::{
        agent::action::ActionType,
        state::{game_object::Target, player::ManaPayment},
    };

    let mut s = five_color_unfunded_setup(&[
        "Pyromancer's Goggles",
        "Emerald Charm",
        "Rolling Thunder",
        "Counterspell",
        "Disenchant",
        "Hill Giant",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "3G");
    let goggles = s.force_permanent_on_battlefield(0, "Pyromancer's Goggles");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.allow_priority_floats();
    tap_for_mana(&mut s, goggles);
    cast(&mut s, "Emerald Charm");
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(goggles)));
    resolve_top(&mut s);
    tap_for_mana(&mut s, goggles);

    let thunder = cast(&mut s, "Rolling Thunder");
    let player = Target::Player(PlayerId(1));
    let creature = Target::Permanent(giant);
    choose_mode(&mut s, 3);
    assert!(s.choose_target(player));
    assert!(s.choose_target(creature));
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    choose_mode(&mut s, 2);
    // Skip the trigger-order decision, preserving the response window above both triggers.
    while s.action_space().kind == managym::agent::action::ActionSpaceKind::OrderTriggers {
        s.step_action(0);
    }
    assert_eq!(s.game().state.stack_objects.len(), 3);
    let original = top_spell(&s).object;
    for counter in [false, true] {
        let mut branch = s.clone();
        // The artifact can leave before either copy trigger resolves.
        branch.set_player_mana_pool(0, "1W");
        cast(&mut branch, "Disenchant");
        assert!(branch.choose_target(Target::Permanent(goggles)));
        resolve_top(&mut branch);
        assert!(branch.game().state.permanents[goggles].is_none());
        if counter {
            branch.set_player_mana_pool(0, "UU");
            cast(&mut branch, "Counterspell");
            assert!(branch.choose_target(Target::StackSpell(original)));
            resolve_top(&mut branch);
            assert_eq!(zone_of(&branch, thunder), Some(ZoneType::Graveyard));
        }
        for i in 1..=2 {
            resolve_top(&mut branch);
            // Keep one slot and change the other. Its assigned share stays fixed.
            assert!(branch.choose_target(Target::Player(PlayerId(0))));
            assert!(branch.take_action_by_type(ActionType::DeclineChoice));
            assert_eq!(top_spell(&branch).x, 3);
            assert_eq!(top_spell(&branch).answers.divisions, [2, 1]);
            resolve_top(&mut branch);
            assert_eq!(branch.life(0), 20 - 2 * i);
            assert_eq!(permanent(&branch, giant).damage, i);
            assert_eq!(branch.life(1), 20);
        }
        settle(&mut branch);
        assert_eq!(branch.life(1), if counter { 20 } else { 18 });
    }
}

#[test]
fn pyromancers_goggles_copies_a_targetless_spell() {
    use crate::support::{
        game::five_color_unfunded_setup,
        play::{cast, resolve_top, tap_for_mana},
    };
    use managym::state::player::ManaPayment;

    let mut s = five_color_unfunded_setup(&["Pyromancer's Goggles", "Brass's Bounty"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.set_player_mana_pool(0, "6");
    let goggles = s.force_permanent_on_battlefield(0, "Pyromancer's Goggles");
    s.force_permanent_on_battlefield(0, "Island");
    s.allow_priority_floats();
    tap_for_mana(&mut s, goggles);
    cast(&mut s, "Brass's Bounty");
    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    resolve_top(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
    resolve_top(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 2);
}

#[test]
fn pact_omits_a_mode_with_no_legal_target_and_removes_the_trigger_if_none_remain() {
    use crate::support::play::{choose_mode, target_opponent};
    use managym::agent::action::{Action, ActionSpaceKind};
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&[
        "Demonic Pact",
        "Crystal Barricade",
        "Herald of Eternal Dawn",
    ]);
    s.force_permanent_on_battlefield(0, "Demonic Pact");
    s.force_permanent_on_battlefield(0, "Herald of Eternal Dawn");
    let wall = s.force_permanent_on_battlefield(1, "Crystal Barricade");
    for mode in [0, 2, 3] {
        s.advance_to_active_step(0, StepKind::Upkeep);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
        assert!(!s
            .action_space()
            .actions
            .iter()
            .any(|a| matches!(a, Action::ChooseMode { mode: 1, .. })));
        choose_mode(&mut s, mode);
        if mode == 0 {
            assert!(s.choose_target(Target::Player(PlayerId(0))));
        }
        settle(&mut s);
        s.advance_to_active_step(1, StepKind::Upkeep);
    }
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.stack_objects.is_empty());

    // When targeting the opponent is legal again, the unchosen mode is required.
    let wall = card_of(&s, wall);
    s.game_mut().move_object(wall, ZoneType::Graveyard);
    s.advance_to_active_step(1, StepKind::Upkeep);
    s.advance_to_active_step(0, StepKind::Upkeep);
    choose_mode(&mut s, 1);
    target_opponent(&mut s);
    settle(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn menace_stays_blocked_when_both_declared_blockers_leave_combat() {
    use crate::support::{
        game::{clear_summoning_sickness, move_card},
        inspect::card_of,
        play::attack_with,
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Boggart Brute", "Gray Ogre", "Hill Giant"]);
    let brute = s.force_permanent_on_battlefield(0, "Boggart Brute");
    let blockers =
        ["Gray Ogre", "Hill Giant"].map(|name| s.force_permanent_on_battlefield(1, name));
    clear_summoning_sickness(&mut s, brute);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, brute);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.declare_block();
    for blocker in blockers {
        let object = card_of(&s, blocker);
        move_card(&mut s, object, ZoneType::Hand);
    }
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    s.assert_life(1, 20);
}

/// Chandra's Ignition: the chosen creature is the damage source, hits every
/// other creature and each opponent, and spares itself.
#[test]
fn chandras_ignition_damages_each_other_creature_and_opponent_by_power() {
    use crate::support::play::{cast, settle, spend_colorless};
    let mut s = five_color_setup(&["Chandra's Ignition", "Gray Ogre", "Llanowar Elves"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let mine = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Chandra's Ignition");
    spend_colorless(&mut s);
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(ogre)));
    settle(&mut s);
    assert!(s.game().state.permanents[ogre].is_some(), "source spared");
    assert!(s.game().state.permanents[mine].is_none());
    assert!(s.game().state.permanents[theirs].is_none());
    s.assert_life(1, 20 - 2);
    s.assert_life(0, 20);
}

/// 2025-02-07: if the chosen creature is gone when Chandra's Ignition tries to
/// resolve, the spell fizzles and nothing else is damaged.
#[test]
fn chandras_ignition_fizzles_when_its_target_has_left_the_battlefield() {
    use crate::support::{
        game::move_card,
        inspect::card_of,
        play::{cast, settle, spend_colorless},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Chandra's Ignition", "Gray Ogre", "Llanowar Elves"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let mine = s.force_permanent_on_battlefield(0, "Llanowar Elves");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Chandra's Ignition");
    spend_colorless(&mut s);
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(ogre)));
    let object = card_of(&s, ogre);
    move_card(&mut s, object, ZoneType::Graveyard);
    settle(&mut s);
    assert!(s.game().state.permanents[mine].is_some());
    assert!(s.game().state.permanents[theirs].is_some());
    s.assert_life(1, 20);
}

/// 2025-02-07: the chosen creature is the damage source, not Chandra's
/// Ignition, so its lifelink gains life for each damage it deals.
#[test]
fn chandras_ignition_damage_is_dealt_by_the_chosen_creature_with_its_lifelink() {
    use crate::support::play::{cast, settle, spend_colorless};
    let mut s = five_color_setup(&["Chandra's Ignition", "Bishop's Soldier", "Gray Ogre"]);
    let soldier = s.force_permanent_on_battlefield(0, "Bishop's Soldier");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Chandra's Ignition");
    spend_colorless(&mut s);
    assert!(s.choose_target(managym::state::game_object::Target::Permanent(soldier)));
    settle(&mut s);
    s.assert_life(1, 20 - 2);
    s.assert_life(0, 20 + 4);
}
