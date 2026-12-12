//! Tests for cards filed in `src/rna.rs`, in card order.

use crate::support::{
    game::{clear_summoning_sickness, five_color_setup},
    inspect::hand,
    play::{attack_with, enter_and_settle, pass_until},
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    flow::turn::StepKind,
};

/// Gateway Sneak's two triggers are separate: a Gate entering under its
/// controller's control makes it unblockable this turn, and combat damage to
/// a player draws a card whether or not a Gate entered. A blocked Sneak
/// deals no damage to a player and draws nothing.
#[test]
fn gateway_sneak_slips_past_blockers_after_a_gate_and_draws_on_combat_damage() {
    for (gate, block) in [(false, true), (false, false), (true, true)] {
        let mut s = five_color_setup(&["Gateway Sneak", "Azorius Guildgate", "Hill Giant"]);
        let sneak = s.force_permanent_on_battlefield(0, "Gateway Sneak");
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        clear_summoning_sickness(&mut s, sneak);
        if gate {
            enter_and_settle(&mut s, "Azorius Guildgate");
        }
        let cards = hand(&s, 0).len();
        pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
        attack_with(&mut s, sneak);
        let mut offered = false;
        s.advance_until(
            |s| {
                s.action_space().kind == ActionSpaceKind::DeclareBlocker
                    || s.current_step() == StepKind::PostcombatMain
            },
            "blocks or the second main phase".into(),
        );
        if s.action_space().kind == ActionSpaceKind::DeclareBlocker {
            offered = s.action_space().actions.iter().any(|action| {
                matches!(action, Action::DeclareBlocker { blocker, attacker: Some(attacker), .. }
                    if *blocker == giant && *attacker == sneak)
            });
            if offered && block {
                let index = s
                    .action_space()
                    .actions
                    .iter()
                    .position(|action| {
                        matches!(
                            action,
                            Action::DeclareBlocker {
                                attacker: Some(_),
                                ..
                            }
                        )
                    })
                    .unwrap();
                s.step_action(index);
            }
        }
        assert_eq!(offered, !gate, "gate {gate}");
        s.advance_to_active_step(0, StepKind::PostcombatMain);
        let unblocked = gate || !block;
        s.assert_life(1, if unblocked { 19 } else { 20 });
        assert_eq!(
            hand(&s, 0).len(),
            cards + usize::from(unblocked),
            "gate {gate}, block {block}"
        );
    }
}

/// Archway Angel gains two life for each Gate as one life gain (CR 119.9):
/// three Gates make one gain of six.
#[test]
fn archway_angel_gains_two_life_per_gate_in_one_event() {
    use crate::support::game::force_lands;
    let mut s = five_color_setup(&["Archway Angel", "Azorius Guildgate"]);
    force_lands(&mut s, 0, "Azorius Guildgate", 3);
    force_lands(&mut s, 1, "Azorius Guildgate", 1);
    enter_and_settle(&mut s, "Archway Angel");
    s.assert_life(0, 26);
    assert_eq!(s.game().state.turn.history[0].life_gains, 1);
}

#[test]
fn biogenic_upgrade_announces_shares_and_loses_only_an_illegal_targets_share() {
    use crate::support::{
        game::{move_card, set_counters},
        inspect::{card_of, counters, mode_labels, top_spell},
        play::{cast, choose_mode, settle},
    };
    use managym::{
        agent::action::ActionType,
        state::{game_object::Target, permanent::CounterKind, player::ManaPayment, zone::ZoneType},
    };
    for (shares, remove) in [
        (&[3][..], false),
        (&[2, 1], false),
        (&[1, 2], true),
        (&[1, 1, 1], false),
    ] {
        let mut s = five_color_setup(&["Gray Ogre", "Hill Giant", "Biogenic Upgrade"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let creatures = [
            s.force_permanent_on_battlefield(0, "Gray Ogre"),
            s.force_permanent_on_battlefield(1, "Hill Giant"),
            s.force_permanent_on_battlefield(0, "Hill Giant"),
        ];
        for (i, &id) in creatures.iter().enumerate() {
            set_counters(&mut s, id, CounterKind::PlusOnePlusOne, i as i32 + 1);
        }
        cast(&mut s, "Biogenic Upgrade");
        for id in &creatures[..shares.len()] {
            assert!(s.choose_target(Target::Permanent(*id)));
        }
        if shares.len() < 3 {
            assert!(s.take_action_by_type(ActionType::DeclineChoice));
        }
        if shares.len() == 2 {
            let labels = mode_labels(&s);
            assert_eq!(labels.len(), 2);
            for share in [1, 2] {
                assert!(labels.iter().any(
                    |label| label.contains(&format!("Assign {share} to Gray Ogre (target 1,"))
                ));
            }
            choose_mode(&mut s, shares[0] as usize);
        }
        assert_eq!(
            s.action_space().kind,
            ActionSpaceKind::Priority,
            "forced amounts need no offer"
        );
        for viewer in [0, 1] {
            let observation = managym::agent::observation::Observation::for_player(
                s.game(),
                managym::state::game_object::PlayerId(viewer),
            );
            let label = observation.stack_objects[0].description.as_deref().unwrap();
            for (i, share) in shares.iter().enumerate() {
                let name = if i == 0 { "Gray Ogre" } else { "Hill Giant" };
                assert!(label.contains(&format!("{share} assigned to {name}")));
            }
        }
        assert_eq!(top_spell(&s).answers.divisions, shares);
        if remove {
            let gone = card_of(&s, creatures[0]);
            move_card(&mut s, gone, ZoneType::Hand);
        }
        settle(&mut s);
        for (i, share) in shares.iter().enumerate().skip(usize::from(remove)) {
            assert_eq!(counters(&s, creatures[i]), 2 * (*share + i as i32 + 1));
        }
    }
}

#[test]
fn biogenic_upgrade_copy_keeps_the_division_when_retargeted() {
    use crate::support::{
        inspect::{counters, top_spell},
        play::{cast, choose_mode, settle},
    };
    use managym::{
        agent::action::ActionType,
        state::{game_object::Target, player::ManaPayment},
    };
    let mut s = five_color_setup(&[
        "Gray Ogre",
        "Hill Giant",
        "Biogenic Upgrade",
        "Teach by Example",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let a = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let b = s.force_permanent_on_battlefield(0, "Hill Giant");
    let c = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Teach by Example");
    settle(&mut s);
    cast(&mut s, "Biogenic Upgrade");
    for id in [a, b] {
        assert!(s.choose_target(Target::Permanent(id)));
    }
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    choose_mode(&mut s, 2);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(c)));
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    assert_eq!(top_spell(&s).answers.divisions, [2, 1]);
    settle(&mut s);
    assert_eq!([a, b, c].map(|id| counters(&s, id)), [4, 6, 4]);
}

#[test]
fn retarget_projects_earlier_chosen_targets_before_final_commit() {
    use crate::support::{
        inspect::top_spell,
        play::{cast, choose_mode, settle},
    };
    use managym::{
        agent::{
            action::ActionType, observation::Observation,
            observation_encoder::ObservationEncoderConfig, observation_rows::InputRows,
        },
        state::{
            game_object::{PlayerId, Target},
            player::ManaPayment,
        },
    };
    let mut s = five_color_setup(&[
        "Gray Ogre",
        "Hill Giant",
        "Wind Drake",
        "Biogenic Upgrade",
        "Teach by Example",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let a = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let b = s.force_permanent_on_battlefield(0, "Hill Giant");
    let c = s.force_permanent_on_battlefield(1, "Wind Drake");
    let d = s.force_permanent_on_battlefield(1, "Gray Ogre");
    cast(&mut s, "Teach by Example");
    settle(&mut s);
    cast(&mut s, "Biogenic Upgrade");
    for id in [a, b] {
        assert!(s.choose_target(Target::Permanent(id)));
    }
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    choose_mode(&mut s, 2);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);

    let mut fork_c = s.clone();
    let mut fork_d = s.clone();
    assert!(fork_c.choose_target(Target::Permanent(c)));
    assert!(fork_d.choose_target(Target::Permanent(d)));

    // Whole-assignment retargeting keeps the stack object's original targets until slot 1 commits.
    let expected_original = vec![Target::Permanent(a), Target::Permanent(b)];
    assert_eq!(top_spell(&fork_c).answers.chosen, expected_original);
    assert_eq!(top_spell(&fork_d).answers.chosen, expected_original);

    let obs_c = Observation::for_player(fork_c.game(), PlayerId(0));
    let obs_d = Observation::for_player(fork_d.game(), PlayerId(0));
    let enc_c = InputRows::read(&obs_c, &ObservationEncoderConfig::default()).unwrap();
    let enc_d = InputRows::read(&obs_d, &ObservationEncoderConfig::default()).unwrap();
    assert_ne!(
        (enc_c.rows("facts"), enc_c.rows("relations")),
        (enc_d.rows("facts"), enc_d.rows("relations")),
        "slot 1 encoded observations must distinguish earlier retarget choices"
    );

    let ctx_c = fork_c.game().decision_context(PlayerId(0)).unwrap();
    let ctx_d = fork_d.game().decision_context(PlayerId(0)).unwrap();
    assert!(
        ctx_c.pending.iter().any(|line| line.contains("Wind Drake")),
        "expected slot-0 new target in pending summary: {:?}",
        ctx_c.pending
    );
    assert!(
        ctx_d.pending.iter().any(|line| line.contains("Gray Ogre")),
        "expected slot-0 new target in pending summary: {:?}",
        ctx_d.pending
    );
    assert_ne!(ctx_c.pending, ctx_d.pending);

    let capture_c = fork_c.game().capture_decision(PlayerId(0), 0).unwrap();
    assert!(
        capture_c.frames.iter().any(|frame| frame
            .effect_execution_description
            .as_deref()
            .is_some_and(|desc| desc.contains("new target:"))),
        "expected 'new target:' in effect_execution_description: {:?}",
        capture_c
            .frames
            .iter()
            .filter_map(|frame| frame.effect_execution_description.as_deref())
            .collect::<Vec<_>>()
    );
}

#[test]
fn gate_colossus_affinity_evasion_and_graveyard_gate_trigger() {
    use crate::support::{
        game::{force_lands, plant_in_graveyard},
        inspect::{library_top, now, top_spell, zone_of},
        play::{cast, choose, settle},
    };
    use managym::state::{player::ManaPayment, zone::ZoneType};

    // Affinity for Gates + evasion against power <= 2.
    let mut s = five_color_setup(&[
        "Gate Colossus",
        "Azorius Guildgate",
        "Gray Ogre",
        "Hill Giant",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    force_lands(&mut s, 0, "Azorius Guildgate", 2);
    cast(&mut s, "Gate Colossus");
    assert_eq!(top_spell(&s).spent.total(), 6);
    settle(&mut s);

    let colossus = s.battlefield_permanents_named(0, "Gate Colossus")[0];
    let small = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let big = s.force_permanent_on_battlefield(1, "Hill Giant");
    clear_summoning_sickness(&mut s, colossus);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, colossus);
    pass_until(&mut s, ActionSpaceKind::DeclareBlocker);
    let can_block = |blocker| {
        s.action_space().actions.iter().any(|a| {
            matches!(a, Action::DeclareBlocker { blocker: b, attacker: Some(atk), .. } if *b == blocker && *atk == colossus)
        })
    };
    assert!(!can_block(small));
    assert!(can_block(big));
    s.declare_block();
    crate::support::game::until_end_of_turn(
        &mut s,
        big,
        managym::state::effect::Modification::pump(-1, 0),
    );
    assert_eq!(s.game().characteristics(big).power, 2);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    s.assert_life(1, 20);
    assert!(s.game().state.permanents[big].is_none());

    // Graveyard trigger on Gate entry puts Gate Colossus on top of library.
    let mut s = five_color_setup(&["Gate Colossus", "Azorius Guildgate"]);
    let colossus = plant_in_graveyard(&mut s, 0, "Gate Colossus");
    crate::support::game::enters_battlefield_with_triggers(&mut s, 0, "Azorius Guildgate");
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert_eq!(zone_of(&s, colossus), Some(ZoneType::Library));
    assert_eq!(library_top(&s, 0), now(&s, colossus));
}

#[test]
fn biogenic_upgrade_doubles_by_placing_another_batch_of_counters() {
    use crate::support::{
        game::set_counters,
        inspect::counters,
        play::{cast, settle},
    };
    use managym::{
        agent::action::ActionType,
        state::{game_object::Target, permanent::CounterKind, player::ManaPayment},
    };

    let mut s = five_color_setup(&["Biogenic Upgrade", "Gray Ogre", "Doubling Season"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Doubling Season");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
    cast(&mut s, "Biogenic Upgrade");
    assert!(s.choose_target(Target::Permanent(ogre)));
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.take_action_by_type(ActionType::DeclineChoice));
    }
    settle(&mut s);
    // The first placement adds six to one. The second adds fourteen to seven.
    assert_eq!(counters(&s, ogre), 21);
}

/// CR 702.136a: a nontoken creature entering under Rhythm of the Wild chooses
/// a +1/+1 counter or haste; the choice is asked as it enters, and the
/// creature spell cannot be countered.
#[test]
fn rhythm_of_the_wild_gives_nontoken_creatures_riot() {
    use crate::support::{
        inspect::{counters, keywords, permanent_named},
        play::{cast, choose_mode, settle},
    };
    use managym::state::{card::Keyword, player::ManaPayment};

    for (choice, expect_counter) in [(0, true), (1, false)] {
        let mut s = five_color_setup(&["Rhythm of the Wild", "Gray Ogre"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.force_permanent_on_battlefield(0, "Rhythm of the Wild");
        cast(&mut s, "Gray Ogre");
        s.pass_priority();
        s.pass_priority();
        choose_mode(&mut s, choice);
        settle(&mut s);
        let ogre = permanent_named(&s, "Gray Ogre");
        assert_eq!(counters(&s, ogre), i32::from(expect_counter));
        assert_eq!(keywords(&s, ogre).has(Keyword::Haste), !expect_counter);
    }
}

/// Riot looks at the characteristics the permanent has as it enters: Copy
/// Artifact (an artifact card) entering as a copy of an artifact creature is a
/// creature, so Rhythm's riot offers the counter-or-haste choice.
#[test]
fn rhythm_of_the_wild_riot_applies_to_a_copy_artifact_entering_as_a_creature() {
    use crate::support::{
        inspect::{counters, keywords, permanent_of},
        play::{cast, choose_mode, resolve_top, settle, spend_colorless},
    };
    use managym::state::{card::Keyword, game_object::Target, player::ManaPayment};

    for (choice, expect_counter) in [(0, true), (1, false)] {
        let mut s = five_color_setup(&["Rhythm of the Wild", "Copy Artifact", "Juggernaut"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.force_permanent_on_battlefield(0, "Rhythm of the Wild");
        let juggernaut = s.force_permanent_on_battlefield(1, "Juggernaut");
        let copy = cast(&mut s, "Copy Artifact");
        spend_colorless(&mut s);
        resolve_top(&mut s);
        assert!(s.choose_target(Target::Permanent(juggernaut)));
        choose_mode(&mut s, choice);
        settle(&mut s);
        let copy = permanent_of(&s, copy).unwrap();
        assert_eq!(s.game().characteristics(copy).name, "Juggernaut");
        assert_eq!(counters(&s, copy), i32::from(expect_counter));
        assert_eq!(keywords(&s, copy).has(Keyword::Haste), !expect_counter);
    }
}

/// Each Riot instance is its own choice (XMage RiotRhythmOfTheWildDoubleBoost):
/// two Rhythms allow two counters, one counter and haste, or double haste.
#[test]
fn two_rhythms_of_the_wild_offer_two_riot_choices() {
    use crate::support::{
        inspect::{counters, keywords, permanent_named},
        play::{cast, choose_mode, settle},
    };
    use managym::state::{card::Keyword, player::ManaPayment};

    for expected in 0..=2 {
        let mut s = five_color_setup(&["Rhythm of the Wild", "Gray Ogre"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.force_permanent_on_battlefield(0, "Rhythm of the Wild");
        s.force_permanent_on_battlefield(0, "Rhythm of the Wild");
        cast(&mut s, "Gray Ogre");
        s.pass_priority();
        s.pass_priority();
        for instance in 0..2 {
            choose_mode(&mut s, usize::from(instance >= expected));
        }
        settle(&mut s);
        let ogre = permanent_named(&s, "Gray Ogre");
        assert_eq!(counters(&s, ogre), expected);
        assert_eq!(keywords(&s, ogre).has(Keyword::Haste), expected < 2);
    }
}

/// CR 702.136a + 614.1: Riot's counter is part of the entry, so Doubling
/// Season doubles it (ruling: the +1/+1 counter is placed as the creature enters).
#[test]
fn doubling_season_doubles_the_riot_counter() {
    use crate::support::{
        inspect::{counters, keywords, permanent_named},
        play::{cast, choose_mode, settle},
    };
    use managym::state::{card::Keyword, player::ManaPayment};

    for (choice, expected) in [(0, 2), (1, 0)] {
        let mut s = five_color_setup(&["Rhythm of the Wild", "Doubling Season", "Gray Ogre"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        s.force_permanent_on_battlefield(0, "Rhythm of the Wild");
        s.force_permanent_on_battlefield(0, "Doubling Season");
        cast(&mut s, "Gray Ogre");
        s.pass_priority();
        s.pass_priority();
        choose_mode(&mut s, choice);
        settle(&mut s);
        let ogre = permanent_named(&s, "Gray Ogre");
        assert_eq!(counters(&s, ogre), expected);
        assert_eq!(keywords(&s, ogre).has(Keyword::Haste), expected == 0);
    }
}

/// Riot's counter or haste is permanent once chosen: it survives the end of
/// the turn and Rhythm of the Wild leaving the battlefield.
#[test]
fn rhythm_of_the_wild_riot_results_persist_after_riot_is_lost() {
    use crate::support::{
        game::move_card,
        inspect::{card_of, counters, keywords, permanent_named},
        play::{cast, choose_mode, settle},
    };
    use managym::state::{card::Keyword, player::ManaPayment, zone::ZoneType};

    for (choice, expect_counter) in [(0, true), (1, false)] {
        let mut s = five_color_setup(&["Rhythm of the Wild", "Gray Ogre"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let rhythm = s.force_permanent_on_battlefield(0, "Rhythm of the Wild");
        cast(&mut s, "Gray Ogre");
        s.pass_priority();
        s.pass_priority();
        choose_mode(&mut s, choice);
        settle(&mut s);
        let ogre = permanent_named(&s, "Gray Ogre");

        let rhythm_card = card_of(&s, rhythm);
        move_card(&mut s, rhythm_card, ZoneType::Graveyard);
        s.advance_to_active_step(1, managym::flow::turn::StepKind::Upkeep);
        s.advance_to_active_step(0, managym::flow::turn::StepKind::Upkeep);

        assert_eq!(counters(&s, ogre), i32::from(expect_counter));
        assert_eq!(keywords(&s, ogre).has(Keyword::Haste), !expect_counter);
    }
}

/// Riot reads the permanent as it enters (CR 702.136a): a Vehicle that is
/// crewed into a creature afterward entered as a noncreature and missed it.
#[test]
fn rhythm_of_the_wild_riot_misses_a_vehicle_crewed_after_it_entered() {
    use crate::support::{
        inspect::{card_of, counters, keywords, permanent_named},
        play::{activate, cast, select_card, settle},
    };
    use managym::state::{card::Keyword, player::ManaPayment};

    let mut s = five_color_setup(&["Rhythm of the Wild", "Cultivator's Caravan", "Hill Giant"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Rhythm of the Wild");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    cast(&mut s, "Cultivator's Caravan");
    settle(&mut s);
    let caravan = permanent_named(&s, "Cultivator's Caravan");
    activate(&mut s, caravan, 1);
    let giant_card = card_of(&s, giant);
    select_card(&mut s, giant_card);
    settle(&mut s);
    assert!(crate::support::inspect::tapped(&s, giant), "crewed");
    assert_eq!(counters(&s, caravan), 0);
    assert!(!keywords(&s, caravan).has(Keyword::Haste));
}

/// A counterspell may target a creature spell that can't be countered; its
/// other instructions still happen (CR 701.6b).
#[test]
fn rhythm_of_the_wild_protected_creature_spell_can_still_be_targeted_by_a_counterspell() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::{hand, permanent_named, top_spell},
        play::{cast, cast_card, choose_mode, settle},
    };
    use managym::state::{game_object::Target, player::ManaPayment};

    let mut s = five_color_setup(&["Rhythm of the Wild", "Gray Ogre", "School Daze"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Rhythm of the Wild");
    cast(&mut s, "Gray Ogre");
    let ogre_spell = top_spell(&s).object;
    let daze = force_new_card_in_hand(&mut s, 0, "School Daze");
    s.set_player_mana_pool(0, "3UU");
    cast_card(&mut s, daze);
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::StackSpell(ogre_spell)));
    let cards = hand(&s, 0).len();
    settle(&mut s);
    assert_eq!(hand(&s, 0).len(), cards + 1, "Fight Crime still draws");
    permanent_named(&s, "Gray Ogre");
}

/// Light Up the Stage exiles two cards and lets you play them.
#[test]
fn light_up_the_stage_exiles_the_top_two_cards_and_grants_play() {
    use crate::support::{
        game::{five_color_setup, pin_library_top},
        inspect::{can_play_land, zone_of},
        play::{cast, settle, spend_colorless},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Light Up the Stage", "Forest"]);
    let top = pin_library_top(&mut s, 0, &["Forest", "Forest"]);
    cast(&mut s, "Light Up the Stage");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Exile));
    assert!(can_play_land(&s, top[0]));
}

/// Spectacle (CR 702.137a): Light Up the Stage costs {R} once an opponent
/// lost life this turn, and not before.
#[test]
fn light_up_the_stage_spectacle_needs_an_opponent_to_have_lost_life() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        play::{cast_card, castable, settle},
    };
    use managym::state::game_object::{PlayerId, Target};
    let mut s = five_color_unfunded_setup(&["Light Up the Stage", "Lightning Bolt"]);
    let light = force_new_card_in_hand(&mut s, 0, "Light Up the Stage");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Main);
    s.set_player_mana_pool(0, "R");
    assert!(
        !castable(&mut s, light),
        "{{R}} alone is not enough before the Bolt"
    );
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(s.life(1), 17);
    s.set_player_mana_pool(0, "R");
    assert!(
        castable(&mut s, light),
        "spectacle {{R}} after the opponent lost life"
    );
}

/// CR 601.2f: the total cost starts from the spectacle cost, then adds cost
/// increases (Thalia taxes noncreature spells {1}). Spectacle also leaves the
/// timing alone: Light Up the Stage is a sorcery even once an opponent lost life.
#[test]
fn light_up_the_stage_spectacle_total_cost_and_timing() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        play::{cast_card, castable, castable_with_pool, settle},
    };
    use managym::flow::turn::StepKind;
    use managym::state::game_object::{PlayerId, Target};
    let mut s = five_color_unfunded_setup(&[
        "Light Up the Stage",
        "Lightning Bolt",
        "Thalia, Guardian of Thraben",
    ]);
    s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    let light = force_new_card_in_hand(&mut s, 0, "Light Up the Stage");
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "1R");
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(s.life(1), 17);
    assert!(
        !castable_with_pool(&mut s, "R", light),
        "spectacle {{R}} plus Thalia's {{1}} is {{1}}{{R}}"
    );
    assert!(castable_with_pool(&mut s, "1R", light));
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    s.set_player_mana_pool(0, "1R");
    assert!(
        !castable(&mut s, light),
        "a sorcery stays sorcery-speed with spectacle"
    );
}
