//! Tests for cards filed in `src/blb.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    inspect::permanent_named,
    play::{cast, settle, spend_colorless},
};
use managym::{agent::action::Action, state::game_object::Target};

#[test]
fn savor_makes_food_with_a_real_tap_cost_and_cindermaw_prevents_its_life_gain() {
    for blocked in [false, true] {
        let mut s = five_color_setup(&["Savor", "Gnarled Professor", "Giant Cindermaw"]);
        let target = s.force_permanent_on_battlefield(1, "Gnarled Professor");
        if blocked {
            s.force_permanent_on_battlefield(1, "Giant Cindermaw");
        }
        cast(&mut s, "Savor");
        assert!(s.choose_target(Target::Permanent(target)));
        settle(&mut s);
        assert_eq!(s.game().characteristics(target).toughness, 2);
        let food = permanent_named(&s, "Food Token");
        s.game_mut().state.permanents[food].as_mut().unwrap().tapped = true;
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(!s
            .action_space()
            .actions
            .iter()
            .any(|a| matches!(a,Action::ActivateAbility{permanent,..} if *permanent==food)));
        s.game_mut().state.permanents[food].as_mut().unwrap().tapped = false;
        s.game_mut().scenario_refresh_priority().unwrap();
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a,Action::ActivateAbility{permanent,..} if *permanent==food))
            .unwrap();
        let life = s.life(0);
        s.step_action(index);
        spend_colorless(&mut s);
        assert!(s.game().state.permanents[food].is_none());
        settle(&mut s);
        assert_eq!(s.life(0), life + if blocked { 0 } else { 3 });
    }
}

#[test]
fn diresight_surveils_two_draws_two_and_loses_two_life() {
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Diresight"]);
    cast(&mut s, "Diresight");
    spend_colorless(&mut s);
    let hand = s.zone_size(0, ZoneType::Hand);
    let library = s.zone_size(0, ZoneType::Library);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, hand + 2);
    let milled = s.zone_size(0, ZoneType::Graveyard) - 1;
    assert!(milled <= 2);
    s.assert_zone_size(0, ZoneType::Library, library - 2 - milled);
    s.assert_life(0, 18);
}

/// Feed the Cycle ({1}{B}) costs a forage or {B} more. The caster picks
/// as the cost is paid: sacrifice a Food, exile three graveyard cards
/// (the first commits to three), or pay {B}; the receipt says which. The
/// automatic payer leaves that choice to the player and pays only the mana.
#[test]
fn feed_the_cycle_forages_with_a_food_or_three_cards_or_pays_black() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, plant_in_graveyard},
        inspect::{can_cast, has_action, now, offer_labels, offered_cards, top_spell},
        play::{
            cast_card, choose, close_mana_window, fork_choosing, fork_selecting, pass_until,
            pay_rest, select_card, settle,
        },
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{
            game_object::{PlayerId, Target},
            payment::{How, Toward},
            player::ManaPayment,
            zone::ZoneType,
        },
    };
    for auto in [false, true] {
        for branch in ["food", "cards", "mana"] {
            let mut s = five_color_unfunded_setup(&["Feed the Cycle", "Gray Ogre", "Hill Giant"]);
            let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
            s.force_permanent_on_battlefield(0, "Swamp");
            s.force_permanent_on_battlefield(0, "Mountain");
            if auto {
                s.game_mut().mana_payment[0] = ManaPayment::Auto;
            }
            let feed = force_new_card_in_hand(&mut s, 0, "Feed the Cycle");
            // No Food, an empty graveyard and no third land: neither half.
            s.game_mut().scenario_refresh_priority().unwrap();
            assert!(!can_cast(&s, feed));

            s.force_permanent_on_battlefield(0, "Swamp");
            let food = s
                .game_mut()
                .create_token("token.food", PlayerId(0))
                .unwrap();
            let food = s.game().state.permanents[food].as_ref().unwrap().object;
            let cards: Vec<_> = (0..3)
                .map(|_| {
                    let card = plant_in_graveyard(&mut s, 0, "Hill Giant");
                    now(&s, card)
                })
                .collect();
            cast_card(&mut s, feed);
            pass_until(&mut s, ActionSpaceKind::ChooseTarget);
            assert!(s.choose_target(Target::Permanent(victim)));

            // Forage or pay {B} is chosen before the mana-ability window,
            // since it fixes the mana owed (CR 601.2f-g).
            assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
            let labels = offer_labels(&s);
            for label in ["Forage rather than pay {B}", "Pay {B} instead of foraging"] {
                assert!(labels.iter().any(|offer| offer == label), "{labels:?}");
            }
            let mut forage = fork_choosing(&s, |a| matches!(a, Action::Decline { .. }));
            close_mana_window(&mut forage);
            assert_eq!(forage.action_space().kind, ActionSpaceKind::LookAndSelect);
            assert_eq!(offered_cards(&forage).len(), 2);
            let mut offered = crate::support::inspect::offered_cards_with_aliases(&forage);
            offered.sort();
            let mut expected = cards.clone();
            expected.push(food);
            expected.sort();
            assert_eq!(offered, expected);
            // No state trigger could tell the orders apart, so the mana is
            // spent after the forage, unasked.
            assert!(!has_action(&forage, |a| matches!(
                a,
                Action::PayCost { .. }
            )));
            let labels = offer_labels(&forage);
            for label in ["Sacrifice Food Token (forage)", "Exile Hill Giant (forage)"] {
                assert!(labels.iter().any(|offer| offer == label), "{labels:?}");
            }

            // A fork at the forage choice: each way to pay is its own line.
            let finished = |mut fork: crate::support::game::Scenario| {
                if fork.action_space().kind == ActionSpaceKind::PayOrNot {
                    pay_rest(&mut fork);
                }
                (
                    fork.game().state.permanent_of(food).is_some(),
                    fork.zone_size(0, ZoneType::Exile),
                )
            };
            assert_eq!(finished(fork_selecting(&forage, food)), (false, 0));
            let mut fork = fork_selecting(&forage, cards[0]);
            select_card(&mut fork, cards[1]);
            select_card(&mut fork, cards[2]);
            assert_eq!(finished(fork), (true, 3));
            let pay = |a: &Action| matches!(a, Action::PayCost { .. });
            assert_eq!(finished(fork_choosing(&s, pay)), (true, 0));
            assert!(s.game().state.permanent_of(food).is_some());
            assert_eq!(s.zone_size(0, ZoneType::Exile), 0);

            if branch != "mana" {
                s = forage;
            }
            match branch {
                "food" => select_card(&mut s, food),
                "cards" => {
                    select_card(&mut s, cards[0]);
                    // Committed: two more identical cards (1 offer + 1 alias), and nothing else.
                    assert_eq!(offered_cards(&s).len(), 1);
                    assert_eq!(
                        crate::support::inspect::offered_cards_with_aliases(&s).len(),
                        2
                    );
                    assert!(!has_action(&s, |a| matches!(a, Action::PayCost { .. })));
                    select_card(&mut s, cards[1]);
                    // Chosen cards stay until the third: the cost exiles
                    // all three at once (CR 601.2h).
                    assert_eq!(s.zone_size(0, ZoneType::Exile), 0);
                    select_card(&mut s, cards[2]);
                }
                _ => choose(&mut s, |a| matches!(a, Action::PayCost { .. })),
            }
            if s.action_space().kind == ActionSpaceKind::PayOrNot {
                pay_rest(&mut s);
            }
            let spell = top_spell(&s);
            assert_eq!(
                spell.spent.total(),
                if branch == "mana" { 3 } else { 2 },
                "auto={auto} {branch}"
            );
            assert_eq!(
                spell
                    .spent
                    .contributed(How::Sacrificed, Toward::Forage)
                    .collect::<Vec<_>>(),
                if branch == "food" { vec![food] } else { vec![] }
            );
            assert_eq!(
                spell.spent.contributed(How::Exiled, Toward::Forage).count(),
                if branch == "cards" { 3 } else { 0 }
            );
            assert_eq!(
                s.zone_size(0, ZoneType::Exile),
                if branch == "cards" { 3 } else { 0 }
            );
            assert_eq!(
                s.battlefield_permanents_named(0, "Food Token").len(),
                usize::from(branch != "food")
            );
            settle(&mut s);
            assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
        }
    }
}

/// The preview of "Pay {B} instead of foraging" pays what that choice
/// leaves: {1}{B}{B} from both Swamps and the Mountain, the Food kept.
#[test]
fn feed_the_cycle_previews_paying_black_instead_of_foraging() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        play::{cast_card, choose, pass_until},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };
    let mut s = five_color_unfunded_setup(&["Feed the Cycle", "Gray Ogre"]);
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    for land in ["Swamp", "Swamp", "Mountain"] {
        s.force_permanent_on_battlefield(0, land);
    }
    s.game_mut()
        .create_token("token.food", PlayerId(0))
        .unwrap();
    let feed = force_new_card_in_hand(&mut s, 0, "Feed the Cycle");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, feed);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(victim)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    let index = s
        .action_space()
        .actions
        .iter()
        .position(|a| matches!(a, Action::PayCost { .. }))
        .unwrap();
    let frame = s.game().semantic_decision_frame().unwrap();
    let preview = s
        .game()
        .payment_preview(PlayerId(0), frame.revision, &frame.fingerprint, index)
        .unwrap();
    let preview = serde_json::to_value(&preview).unwrap();
    assert_eq!(preview["state"], "exact", "{preview}");
    assert_eq!(preview["cost"], "{1}{B}{B}", "{preview}");
    assert_eq!(preview["sources"].as_array().unwrap().len(), 3, "{preview}");
    assert_eq!(
        preview["pool_after_spending"]["amounts"],
        serde_json::json!([0, 0, 0, 0, 0, 0]),
        "{preview}"
    );

    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    while s.action_space().kind == ActionSpaceKind::PayOrNot {
        choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    }
    assert_eq!(crate::support::inspect::top_spell(&s).spent.total(), 3);
    assert_eq!(s.battlefield_permanents_named(0, "Food Token").len(), 1);
    assert_eq!(s.zone_size(0, ZoneType::Exile), 0);
}

/// Foraging with cards exiles all three together once the third is chosen
/// (CR 601.2h, 701.61a): a state trigger watching for exactly two creature
/// cards in the graveyard never sees a partly paid cost (CR 603.8).
#[test]
fn feed_the_cycle_exiles_its_three_forage_cards_at_once() {
    use crate::support::{
        game::{
            five_color_unfunded_setup, force_new_card_in_hand, inject_ability, plant_in_graveyard,
        },
        inspect::{card_of, now},
        play::{cast_card, close_mana_window, pass_until, pay_rest, select_card, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            ability::{Ability, CompareOp, Condition, Effect, EffectValue, TriggerCondition},
            game_object::Target,
            predicate::CardPredicate,
            zone::ZoneType,
        },
    };
    let mut s =
        five_color_unfunded_setup(&["Feed the Cycle", "Gray Ogre", "Hill Giant", "Sol Ring"]);
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Swamp");
    s.force_permanent_on_battlefield(0, "Mountain");
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    let feed = force_new_card_in_hand(&mut s, 0, "Feed the Cycle");
    let cards: Vec<_> = (0..3)
        .map(|_| {
            let card = plant_in_graveyard(&mut s, 0, "Hill Giant");
            now(&s, card)
        })
        .collect();
    let ring_object = card_of(&s, ring);
    inject_ability(
        &mut s,
        ring_object,
        Ability::Triggered {
            condition: TriggerCondition::State(Condition::compare(
                EffectValue::GraveyardMatching {
                    base: 0,
                    predicate: CardPredicate::creature(),
                },
                CompareOp::Eq,
                2,
            )),
            intervening_if: None,
            effects: vec![Effect::gain_life(1)],
        },
    );
    cast_card(&mut s, feed);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(victim)));
    // Only foraging is payable; the window comes first.
    close_mana_window(&mut s);
    for (picked, card) in cards.iter().enumerate() {
        assert_eq!(
            s.zone_size(0, ZoneType::Graveyard),
            3,
            "after {picked} picks"
        );
        select_card(&mut s, *card);
    }
    assert_eq!(s.zone_size(0, ZoneType::Exile), 3);
    if s.action_space().kind == ActionSpaceKind::PayOrNot {
        pay_rest(&mut s);
    }
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Gray Ogre").is_empty());
    assert_eq!(s.life(0), 20);
}

/// A forage's Food is sacrificed as it is chosen (CR 601.2h), and the payer
/// pays the forage and the mana in either order. Hill Giant watches for no
/// Food while mana is unspent (CR 603.8): sacrificing first shows it that
/// state, spending first never does.
#[test]
fn feed_the_cycle_sacrifices_its_food_when_chosen() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, inject_ability},
        inspect::{card_of, has_action},
        play::{cast_card, choose, fork_choosing, fork_selecting, pass_until, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{
            ability::{Ability, Condition, Effect, TriggerCondition},
            game_object::{PlayerId, Target},
            predicate::CardPredicate,
        },
    };
    let mut s = five_color_unfunded_setup(&["Feed the Cycle", "Gray Ogre", "Hill Giant"]);
    let victim = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let food = s
        .game_mut()
        .create_token("token.food", PlayerId(0))
        .unwrap();
    let food = s.game().state.permanents[food].as_ref().unwrap().object;
    let giant_object = card_of(&s, giant);
    inject_ability(
        &mut s,
        giant_object,
        Ability::Triggered {
            condition: TriggerCondition::State(Condition::AllOf(vec![
                Condition::Not(Box::new(Condition::ControlsAtLeast {
                    distinct_names: false,
                    count: 1,
                    predicate: CardPredicate {
                        subtype: Some("Food".into()),
                        ..Default::default()
                    },
                })),
                Condition::UnspentManaAtLeast { count: 1 },
            ])),
            intervening_if: None,
            effects: vec![Effect::gain_life(1)],
        },
    );
    s.set_player_mana_pool(0, "1B");
    let feed = force_new_card_in_hand(&mut s, 0, "Feed the Cycle");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, feed);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(victim)));
    // Only foraging is payable, and the pool pays the window: the Food and
    // the spend are offered side by side.
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert!(has_action(&s, |a| matches!(a, Action::PayCost { .. })));

    let mut food_first = fork_selecting(&s, food);
    assert!(food_first.game().state.permanent_of(food).is_none());
    settle(&mut food_first);
    assert!(food_first
        .battlefield_permanents_named(1, "Gray Ogre")
        .is_empty());
    assert_eq!(food_first.life(0), 21);

    let mut spend_first = fork_choosing(&s, |a| matches!(a, Action::PayCost { .. }));
    assert_eq!(spend_first.game().state.players[0].mana_pool.total(), 0);
    choose(
        &mut spend_first,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == food),
    );
    settle(&mut spend_first);
    assert!(spend_first
        .battlefield_permanents_named(1, "Gray Ogre")
        .is_empty());
    assert_eq!(spend_first.life(0), 20);
}

/// Targets are declared before costs are paid (CR 601.2c, h). While the
/// Food is chosen, Feed the Cycle already names Cackling Prowler for both
/// viewers, and the Prowler's ward, triggered by becoming a target, waits
/// until the cast finishes (CR 702.21a); a fork at that choice carries
/// both, and paying puts ward above the spell. Gray Ogre has no ward.
#[test]
fn feed_the_cycle_names_its_target_and_ward_waits_while_it_forages() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand, Scenario},
        inspect::top_spell,
        play::{cast_card, fork_selecting, pass_until, pay_rest, select_card},
    };
    use managym::{
        agent::{action::ActionSpaceKind, observation::Observation},
        state::{game_object::PlayerId, stack_object::StackObject},
    };
    for name in ["Cackling Prowler", "Gray Ogre"] {
        let warded = name == "Cackling Prowler";
        let mut s = five_color_unfunded_setup(&["Feed the Cycle", "Cackling Prowler", "Gray Ogre"]);
        let victim = s.force_permanent_on_battlefield(1, name);
        s.force_permanent_on_battlefield(0, "Swamp");
        s.force_permanent_on_battlefield(0, "Swamp");
        let food = s
            .game_mut()
            .create_token("token.food", PlayerId(0))
            .unwrap();
        let food = s.game().state.permanents[food].as_ref().unwrap().object;
        let feed = force_new_card_in_hand(&mut s, 0, "Feed the Cycle");
        cast_card(&mut s, feed);
        pass_until(&mut s, ActionSpaceKind::ChooseTarget);
        assert!(s.choose_target(Target::Permanent(victim)));
        assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);

        let announced = |s: &Scenario| {
            assert_eq!(top_spell(s).targets, vec![Target::Permanent(victim)]);
            for viewer in [PlayerId(0), PlayerId(1)] {
                let observation = Observation::for_player(s.game(), viewer);
                assert_eq!(observation.stack_objects.len(), 1);
                assert_eq!(observation.stack_objects[0].targets.len(), 1, "{viewer:?}");
            }
            assert_eq!(s.game().state.pending_triggers.len(), usize::from(warded));
        };
        announced(&s);
        let finish = |mut s: Scenario| {
            if s.action_space().kind == ActionSpaceKind::PayOrNot {
                pay_rest(&mut s);
            }
            assert!(s.game().state.pending_triggers.is_empty());
            let stack: Vec<bool> = s
                .game()
                .state
                .stack_objects
                .iter()
                .map(|item| matches!(item, StackObject::Spell(_)))
                .collect();
            assert_eq!(
                stack,
                if warded {
                    vec![true, false]
                } else {
                    vec![true]
                },
                "{name}: ward goes above the spell"
            );
            s
        };
        let mut fork = fork_selecting(&s, food);
        if fork.action_space().kind == ActionSpaceKind::PayOrNot {
            announced(&fork);
        }
        fork = finish(fork);
        select_card(&mut s, food);
        let s = finish(s);
        assert_eq!(
            s.game().state.stack_objects.len(),
            fork.game().state.stack_objects.len()
        );
    }
}

fn convocation_draw(s: &mut crate::support::game::Scenario) {
    use crate::support::play::activate_named;
    use managym::state::zone::ZoneType;
    let hand = s.zone_size(0, ZoneType::Hand);
    let life = s.life(0);
    activate_named(s, "Lunar Convocation", 0);
    spend_colorless(s);
    s.assert_life(0, life - 2);
    settle(s);
    s.assert_zone_size(0, ZoneType::Hand, hand + 1);
}

fn collector_food(s: &mut crate::support::game::Scenario) {
    use crate::support::play::{activate_first, enter_and_settle};
    enter_and_settle(s, "Cat Collector");
    let food = permanent_named(s, "Food Token");
    activate_first(s, food);
    spend_colorless(s);
    settle(s);
}

#[test]
fn lunar_convocation_checks_life_history_when_the_end_step_begins() {
    use crate::support::play::{fork_stepping, play_and_settle};
    use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind, search_state::witness};

    let mut s = five_color_setup(&["Lunar Convocation", "Cat Collector"]);
    collector_food(&mut s);
    play_and_settle(&mut s, "Lunar Convocation");
    let root = s.game().clone();
    let root_witness = witness(&root);
    let frame = |s: &crate::support::game::Scenario| {
        serde_json::to_value(s.game().semantic_decision_frame().unwrap()).unwrap()
    };
    let root_frame = frame(&s);
    let restore = |s: &mut crate::support::game::Scenario| {
        *s.game_mut() = root.clone();
        assert_eq!(frame(s), root_frame);
        assert_eq!(witness(s.game()), root_witness);
    };

    restore(&mut s);
    convocation_draw(&mut s);
    s.advance_to_step(StepKind::End);
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    assert_eq!(s.action_space().actions.len(), 2);
    for order in 0..2 {
        let mut branch = fork_stepping(&s, order);
        settle(&mut branch);
        branch.assert_life(1, 19);
        assert_eq!(branch.battlefield_permanents_named(0, "Bat Token").len(), 1);
    }

    restore(&mut s);
    s.advance_to_step(StepKind::End);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    s.set_player_mana_pool(0, "1B");
    convocation_draw(&mut s);
    s.assert_life(1, 19);
    assert!(s.battlefield_permanents_named(0, "Bat Token").is_empty());
    assert_eq!(witness(&root), root_witness);
}

#[test]
fn lunar_convocation_counts_equal_gain_and_loss_then_resets() {
    use crate::support::play::play_and_settle;
    use managym::flow::turn::StepKind;
    for gained in [false, true] {
        let mut s = five_color_setup(&["Lunar Convocation", "Cat Collector"]);
        if gained {
            collector_food(&mut s);
            collector_food(&mut s);
        }
        play_and_settle(&mut s, "Lunar Convocation");
        for _ in 0..3 {
            convocation_draw(&mut s);
        }
        s.assert_life(0, if gained { 20 } else { 14 });
        s.advance_to_step(StepKind::End);
        settle(&mut s);
        let bats = usize::from(gained);
        let opponent_life = if gained { 19 } else { 20 };
        for active in [1, 0] {
            s.assert_life(1, opponent_life);
            assert_eq!(s.battlefield_permanents_named(0, "Bat Token").len(), bats);
            s.advance_to_active_step(active, StepKind::End);
            assert!(s.game().state.stack_objects.is_empty());
            assert_eq!(s.game().state.turn.history[0].life_gains, 0);
            assert_eq!(s.game().state.turn.history[0].life_lost, 0);
        }
    }
}

#[test]
fn bakersbane_duo_triggers_once_per_listener_at_committed_spell_payment() {
    use crate::support::{
        game::{force_new_card_in_hand, plant_in_graveyard},
        inspect::top_spell,
        play::{activate_first, cast_card, enter_and_settle, pass_until, play_and_settle},
    };
    use managym::{
        agent::{action::ActionSpaceKind, observation::Observation},
        flow::turn::StepKind,
        state::{game_object::PlayerId, player::ManaPayment},
    };

    let mut s = five_color_setup(&[
        "Bakersbane Duo",
        "Gray Ogre",
        "Hill Giant",
        "Tolarian Terror",
        "Consider",
        "Counterspell",
    ]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let first = enter_and_settle(&mut s, "Bakersbane Duo");
    let second = enter_and_settle(&mut s, "Bakersbane Duo");
    let counter = force_new_card_in_hand(&mut s, 1, "Counterspell");
    play_and_settle(&mut s, "Gray Ogre");
    assert_eq!(s.game().state.turn.history[0].mana_spent_casting, 3);

    let food = permanent_named(&s, "Food Token");
    activate_first(&mut s, food);
    settle(&mut s);
    s.assert_life(0, 23);
    assert_eq!(s.game().state.turn.history[0].mana_spent_casting, 3);

    plant_in_graveyard(&mut s, 0, "Counterspell");
    for _ in 0..4 {
        plant_in_graveyard(&mut s, 0, "Consider");
    }
    cast(&mut s, "Tolarian Terror");
    assert_eq!(top_spell(&s).spent.total(), 2);
    let target = top_spell(&s).object;
    pass_until(&mut s, ActionSpaceKind::Priority);
    assert_eq!(s.game().state.stack_objects.len(), 3);
    let pending = s.game().clone();
    for countered in [false, true] {
        *s.game_mut() = pending.clone();
        if countered {
            s.pass_priority();
            cast_card(&mut s, counter);
            assert!(s.choose_target(Target::StackSpell(target)));
        }
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(0, "Tolarian Terror").len(),
            usize::from(!countered)
        );
        for viewer in [PlayerId(0), PlayerId(1)] {
            let obs = Observation::for_player(s.game(), viewer);
            let (payer, opponent) = if viewer.0 == 0 {
                (&obs.agent, &obs.opponent)
            } else {
                (&obs.opponent, &obs.agent)
            };
            assert_eq!(payer.turn_history.mana_spent_casting, 5);
            assert_eq!(
                opponent.turn_history.mana_spent_casting,
                if countered { 2 } else { 0 }
            );
        }
        let late = play_and_settle(&mut s, "Bakersbane Duo");
        assert_eq!(s.game().state.turn.history[0].mana_spent_casting, 7);
        // A full four spent with the late listener present cannot cross four again.
        play_and_settle(&mut s, "Hill Giant");
        assert_eq!(s.game().state.turn.history[0].mana_spent_casting, 11);
        for (source, power) in [(first, 3), (second, 3), (late, 2)] {
            let permanent = s.game().state.permanent_of(source).unwrap();
            assert_eq!(s.game().characteristics(permanent).power, power);
        }
        s.advance_to_active_step(1, StepKind::Main);
        assert!(s
            .game()
            .state
            .turn
            .history
            .iter()
            .all(|history| history.mana_spent_casting == 0));
        for permanent in s.battlefield_permanents_named(0, "Bakersbane Duo") {
            assert_eq!(s.game().characteristics(permanent).power, 2);
        }
    }
}

#[test]
fn three_tree_mascot_changeling_and_once_per_turn_mana() {
    use crate::support::game::{five_color_unfunded_setup, move_to_hand};
    use crate::support::inspect::{can_cast, permanent_of};
    use crate::support::play::{
        cast_card, choose_entry_value, choose_mode, offers_ability, pass_until, pay_rest, settle,
    };
    use managym::agent::action::ActionSpaceKind;
    use managym::flow::turn::StepKind;
    use managym::state::mana::{Mana, ManaRestriction};

    let mut s = five_color_unfunded_setup(&[
        "Three Tree Mascot",
        "Adaptive Automaton",
        "Secluded Courtyard",
        "Ballyrush Banneret",
    ]);
    s.allow_priority_floats();

    // Ballyrush Banneret discounts Three Tree Mascot by {1} (Kithkin/Soldier via Changeling).
    s.force_permanent_on_battlefield(0, "Ballyrush Banneret");
    // Secluded Courtyard naming Elf produces restricted Elf creature-spell / ability mana.
    let courtyard_card = move_to_hand(&mut s, "Secluded Courtyard");
    crate::support::play::choose(
        &mut s,
        |a| matches!(a, managym::agent::action::Action::PlayLand { object, .. } if *object == courtyard_card),
    );
    choose_entry_value(&mut s, "Elf");
    settle(&mut s);
    let courtyard = permanent_of(&s, courtyard_card).unwrap();

    // Cast Three Tree Mascot for {1} using Courtyard's Elf-only mana!
    let mascot_card = move_to_hand(&mut s, "Three Tree Mascot");
    s.game_mut().state.players[0].mana_pool =
        Mana::restricted_to(ManaRestriction::only(["Elf"], ["Elf"]), [0, 0, 0, 0, 1, 0]).into();
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, mascot_card));
    cast_card(&mut s, mascot_card);
    settle(&mut s);
    let mascot = permanent_of(&s, mascot_card).unwrap();
    assert!(s.game().characteristics(mascot).has_subtype("Elf"));
    assert!(s.game().characteristics(mascot).has_subtype("Kithkin"));

    // Adaptive Automaton naming Elf buffs Three Tree Mascot (+1/+1 -> 3/2).
    s.set_player_mana_pool(0, "3");
    let auto = move_to_hand(&mut s, "Adaptive Automaton");
    cast_card(&mut s, auto);
    pay_rest(&mut s);
    pass_until(&mut s, ActionSpaceKind::Modal);
    choose_entry_value(&mut s, "Elf");
    settle(&mut s);
    assert_eq!(s.game().characteristics(mascot).pt(), (3, 2));

    // Mana ability {1}: Add one mana of any color works once per turn.
    let _ = courtyard;
    s.set_player_mana_pool(0, "2");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(offers_ability(&mut s, mascot, 0));
    crate::support::play::activate(&mut s, mascot, 0);
    choose_mode(&mut s, 0); // White
    assert_eq!(
        s.game().state.players[0].mana_pool.unrestricted_colors()[0],
        1
    );
    assert!(!offers_ability(&mut s, mascot, 0));

    // Available again next turn.
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(offers_ability(&mut s, mascot, 0));
}
