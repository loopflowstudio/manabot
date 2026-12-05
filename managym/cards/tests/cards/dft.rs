//! Caradora's optional search and counter predicate use the shared rules paths.
use crate::support::inspect::{current_object, zone_of};
use crate::support::{
    game::{five_color_setup, put_onto_battlefield},
    inspect::offered_cards,
    play::{choose_mode, pass_until, select_card, settle},
};
use managym::{
    agent::action::ActionSpaceKind,
    flow::event::GameEvent,
    state::{game_object::PlayerId, zone::ZoneType},
};

#[test]
fn caradora_search_reveals_a_vehicle_and_declining_does_not_shuffle() {
    for search in [false, true] {
        let mut s = five_color_setup(&["Caradora, Heart of Alacria", "Phoenix Fleet Airship"]);
        let before = s
            .game()
            .state
            .zones
            .zone_objects(ZoneType::Library, PlayerId(0))
            .to_vec();
        put_onto_battlefield(&mut s, 0, "Caradora, Heart of Alacria");
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, if search { 0 } else { 1 });
        if search {
            assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
            let offered = offered_cards(&s);
            assert!(!offered.is_empty());
            assert!(offered
                .iter()
                .all(|object| s.game().state[*object].name == "Phoenix Fleet Airship"));
            let selected = offered[0];
            select_card(&mut s, selected);
            settle(&mut s);
            assert_eq!(zone_of(&s, selected), Some(ZoneType::Hand));
            let definition = current_object(&s, selected).definition_id;
            assert!(s.game().state.events.iter().any(|event| matches!(event,
                GameEvent::CardRevealed { owner: PlayerId(0), definition: shown } if *shown == definition
            )));
            assert_eq!(
                s.game().state.players[0].known_hand.get(&definition),
                Some(&1)
            );
        } else {
            settle(&mut s);
            // The entry helper can take Caradora out of the library; every
            // remaining member keeps its order when the optional search is declined.
            let after = s
                .game()
                .state
                .zones
                .zone_objects(ZoneType::Library, PlayerId(0));
            let retained: Vec<_> = before
                .into_iter()
                .filter(|object| after.contains(*object))
                .collect();
            assert_eq!(retained, after.to_vec());
        }
    }
}

/// Saddle 1 taps other creatures with total power 1 or more, at sorcery
/// speed, and the ability's receipt names them. The Jaguar gets +2/+2 only
/// when it attacks while saddled. The automatic payer leaves the choice of
/// creatures to the player.
#[test]
fn alacrian_jaguar_gets_plus_two_only_when_it_attacks_saddled() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup},
        inspect::{card_of, has_action, tapped, top_activation},
        play::{activate, attack_with, choose, fork_selecting},
    };
    use managym::{
        agent::action::Action,
        flow::turn::StepKind,
        state::{
            payment::{How, Toward},
            player::ManaPayment,
        },
    };
    for (saddled, auto) in [(false, false), (true, false), (true, true)] {
        let mut s = five_color_unfunded_setup(&["Alacrian Jaguar", "Llanowar Elves", "Gray Ogre"]);
        if auto {
            s.game_mut().mana_payment[0] = ManaPayment::Auto;
        }
        let jaguar = s.force_permanent_on_battlefield(0, "Alacrian Jaguar");
        let elves = s.force_permanent_on_battlefield(0, "Llanowar Elves");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        clear_summoning_sickness(&mut s, jaguar);
        let saddles = |a: &Action| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == jaguar);
        if saddled {
            activate(&mut s, jaguar, 0);
            let mut offered = offered_cards(&s);
            offered.sort();
            let mut expected = vec![card_of(&s, elves), card_of(&s, ogre)];
            expected.sort();
            assert_eq!(
                offered, expected,
                "the Jaguar cannot saddle itself, auto={auto}"
            );
            let frame = s.game().semantic_decision_frame().unwrap();
            assert!(
                frame
                    .offers
                    .iter()
                    .any(|offer| offer.label == "Tap Llanowar Elves to saddle"),
                "{:?}",
                frame.offers
            );
            let context = s.game().decision_context(PlayerId(0)).unwrap();
            assert!(
                context.instruction.contains("to saddle"),
                "{}",
                context.instruction
            );
            let rider = card_of(&s, elves);
            // Either creature saddles, each in its own line of play.
            for chosen in [rider, card_of(&s, ogre)] {
                let mut fork = fork_selecting(&s, chosen);
                choose(&mut fork, |action| matches!(action, Action::PayCost { .. }));
                let ability = top_activation(&fork);
                assert_eq!(
                    ability
                        .paid
                        .contributed(How::Tapped, Toward::Saddle)
                        .collect::<Vec<_>>(),
                    [chosen]
                );
            }
            select_card(&mut s, rider);
            assert!(s
                .game()
                .semantic_decision_frame()
                .unwrap()
                .offers
                .iter()
                .any(|offer| offer.label == "Finish saddling"));
            choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
            let ability = top_activation(&s);
            assert_eq!(
                ability
                    .paid
                    .contributed(How::Tapped, Toward::Saddle)
                    .collect::<Vec<_>>(),
                [rider]
            );
            settle(&mut s);
            assert!(tapped(&s, elves) && !tapped(&s, ogre) && !tapped(&s, jaguar));
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, jaguar);
        s.advance_until(
            |sc| sc.game().state.stack_objects.is_empty(),
            "the attack trigger resolves".into(),
        );
        // Saddle only as a sorcery: not during combat.
        assert!(!has_action(&s, saddles));
        let view = s.game().characteristics(jaguar);
        let expected = if saddled { (6, 6) } else { (4, 4) };
        assert_eq!((view.power, view.toughness), expected, "saddled={saddled}");
    }
}

/// CR 702.177b. Starting Refueler's second exhaust activation would close
/// the permission Loot needs to activate its previously used mana ability.
#[test]
fn cr_702_177b_refueler_cannot_reuse_loots_mana_during_exhaust_payment() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{counters_of, has_action, tapped},
        play::{activate, offers_ability},
    };
    use managym::{
        agent::{action::Action, observation::Observation},
        flow::turn::StepKind,
        state::{permanent::CounterKind, player::ManaPayment},
    };

    for payment in [ManaPayment::Manual, ManaPayment::Auto] {
        let mut s = five_color_unfunded_setup(&["Elvish Refueler", "Loot, the Pathfinder"]);
        let refueler = s.force_permanent_on_battlefield(0, "Elvish Refueler");
        let loot = s.force_permanent_on_battlefield(0, "Loot, the Pathfinder");
        s.game_mut().mana_payment[0] = payment;
        s.allow_priority_floats();
        s.set_player_mana_pool(0, "G");
        activate(&mut s, loot, 0);
        settle(&mut s);
        s.set_player_mana_pool(0, "1G");
        activate(&mut s, refueler, 0);
        settle(&mut s);
        assert_eq!(counters_of(&s, refueler, CounterKind::PlusOnePlusOne), 1);

        s.advance_to_active_step(1, StepKind::Main);
        s.advance_to_active_step(0, StepKind::Main);
        s.set_player_mana_pool(0, "G");
        assert!(
            offers_ability(&mut s, loot, 0),
            "Loot may be reused on its own"
        );
        assert!(
            !offers_ability(&mut s, refueler, 0),
            "Loot cannot fund Refueler"
        );

        // The same activation is legal with a Treasure to pay the generic pip.
        // While the costs are still open, the announcement has closed reuse.
        let treasure = s
            .game_mut()
            .create_token("token.treasure", PlayerId(0))
            .unwrap();
        assert!(offers_ability(&mut s, refueler, 0));
        activate(&mut s, refueler, 0);
        let uses = |source| {
            move |action: &Action| {
                matches!(
                    action, Action::ActivateAbility { permanent, .. } if *permanent == source
                )
            }
        };
        if payment == ManaPayment::Manual {
            assert!(has_action(&s, uses(treasure)), "{:?}", s.action_space());
            assert!(!has_action(&s, uses(loot)));
        }
        for viewer in [PlayerId(0), PlayerId(1)] {
            let obs = Observation::for_player(s.game(), viewer);
            let controller = if viewer == PlayerId(0) {
                obs.agent
            } else {
                obs.opponent
            };
            assert_eq!(controller.turn_history.exhaust_abilities_activated, 1);
        }
        if payment == ManaPayment::Manual {
            activate(&mut s, treasure, 0);
        }
        settle(&mut s);
        assert!(s.game().state.permanents[treasure].is_none());
        assert!(!tapped(&s, loot));
        assert_eq!(counters_of(&s, refueler, CounterKind::PlusOnePlusOne), 2);
        s.set_player_mana_pool(0, "1G");
        assert!(!offers_ability(&mut s, loot, 0));
        assert!(!offers_ability(&mut s, refueler, 0));
        assert_eq!(
            s.game().state.permanents[refueler]
                .as_ref()
                .unwrap()
                .spent_abilities
                .as_ref(),
            [0]
        );
    }
}

/// Elvish Refueler lets a used exhaust ability activate again only on its
/// controller's turn before any exhaust activation that turn (CR 702.177b).
#[test]
fn elvish_refueler_reopens_one_exhaust_each_of_its_controllers_turns() {
    use crate::support::{
        game::five_color_unfunded_setup,
        play::{activate, offers_ability},
    };
    use managym::flow::turn::StepKind;

    let mut s = five_color_unfunded_setup(&["Elvish Refueler"]);
    s.allow_priority_floats();
    let first = s.force_permanent_on_battlefield(0, "Elvish Refueler");
    s.set_player_mana_pool(0, "1G");
    assert!(offers_ability(&mut s, first, 0));
    activate(&mut s, first, 0);
    settle(&mut s);
    s.set_player_mana_pool(0, "1G");
    assert!(!offers_ability(&mut s, first, 0));
    let second = s.force_permanent_on_battlefield(0, "Elvish Refueler");
    assert!(offers_ability(&mut s, second, 0));
    activate(&mut s, second, 0);
    settle(&mut s);
    s.set_player_mana_pool(0, "1G");
    assert!(!offers_ability(&mut s, first, 0));
    assert!(!offers_ability(&mut s, second, 0));

    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(0, "1G");
    assert!(!offers_ability(&mut s, first, 0));

    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "1G");
    assert!(offers_ability(&mut s, first, 0));
    assert!(offers_ability(&mut s, second, 0));
    activate(&mut s, first, 0);
    settle(&mut s);
    s.set_player_mana_pool(0, "1G");
    assert!(!offers_ability(&mut s, first, 0));
    assert!(!offers_ability(&mut s, second, 0));
}

/// Activating Loot's exhaust mana ability counts as this turn's exhaust
/// activation, so Elvish Refueler's own used exhaust ability, reopened at
/// the start of the turn, closes again (CR 702.177b, 605.1a).
#[test]
fn loots_exhaust_mana_ability_closes_refuelers_reopened_exhaust() {
    use crate::support::{
        game::five_color_unfunded_setup,
        play::{activate, choose_mode, offers_ability},
    };
    use managym::flow::turn::StepKind;

    let mut s = five_color_unfunded_setup(&["Elvish Refueler", "Loot, the Pathfinder"]);
    let refueler = s.force_permanent_on_battlefield(0, "Elvish Refueler");
    let loot = s.force_permanent_on_battlefield(0, "Loot, the Pathfinder");
    s.allow_priority_floats();
    s.set_player_mana_pool(0, "1G");
    activate(&mut s, refueler, 0);
    settle(&mut s);

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "1G");
    assert!(offers_ability(&mut s, refueler, 0), "reopened");
    s.set_player_mana_pool(0, "G");
    activate(&mut s, loot, 0);
    if crate::support::inspect::has_action(&s, |a| {
        matches!(a, managym::agent::action::Action::ChooseMode { .. })
    }) {
        choose_mode(&mut s, 4);
    }
    assert_eq!(s.game().state.players[0].mana_pool.total(), 3);
    assert!(!offers_ability(&mut s, refueler, 0), "closed by Loot");
}
